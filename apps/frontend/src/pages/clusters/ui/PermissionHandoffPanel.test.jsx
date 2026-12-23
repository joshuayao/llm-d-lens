import assert from 'node:assert/strict';
import fs from 'node:fs';
import test from 'node:test';
import React from 'react';
import { renderToStaticMarkup } from 'react-dom/server';
import { clusterOverviewRequestKey, isClusterStatusLoading } from './clusterPlan.js';
import { CleanupHandoffPanel, PermissionHandoffPanel, autoGenerateKey, autoGenerateState, shouldAutoGenerate } from './PermissionHandoffPanel.jsx';
import { ClusterDeleteDialogBody } from './OptimizationClusterOverview.jsx';
import { MonitoringAdminScriptPanel } from './ClusterMonitoringStack/ClusterStackOperationProgress.jsx';

const RECHECK_BUTTON_RE = /<button\b[^>]*>(?:(?!<\/button>).)*Re-check<\/button>/g;
const DOWNLOAD_BUTTON_RE = /<button\b[^>]*>(?:(?!<\/button>).)*Download<\/button>/g;

const nextStepSectionHtml = (html) => (
    html.match(/<section aria-label="Next step"[\s\S]*?<\/section>/) || ['']
)[0];

// Returns the full markup of the first <div> matching openTag, tracking nested
// <div> depth so inner wrappers cannot truncate it; '' when the tag is absent.
const divElementHtml = (html, openTag) => {
    const start = html.indexOf(openTag);
    if (start === -1) return '';
    const tagRe = /<\/?div\b/g;
    tagRe.lastIndex = start + openTag.length;
    let depth = 1;
    let match;
    while ((match = tagRe.exec(html))) {
        depth += match[0] === '</div' ? -1 : 1;
        if (depth === 0) return html.slice(start, match.index + match[0].length);
    }
    return '';
};

const actionRowHtml = (html) => divElementHtml(
    nextStepSectionHtml(html),
    '<div class="flex flex-wrap items-center gap-2">',
);

const statusBlockHtml = (html) => divElementHtml(
    nextStepSectionHtml(html),
    '<div class="flex flex-col gap-1">',
);

const REPORT = {
    status: 'admin_required',
    sufficient: false,
    planHash: 'plan-hash',
    userOperations: [{ id: 'storage.pvc', title: 'Create the storage claim' }],
    adminOperations: [
        { id: 'gateway.namespace', title: 'Create the gateway namespace' },
        {
            id: 'gateway.manifests',
            title: 'Apply the shared inference Gateway',
            missing: [
                {
                    reason: "Your kubeconfig can't see cluster-wide components.",
                    scope: 'namespace',
                },
            ],
        },
    ],
    lensOperations: [{ id: 'gateway.exposure', title: 'Expose the gateway' }],
    blockedOperations: [],
    missing: [{ operationId: 'gateway.manifests', verb: 'create', resource: 'gateways' }],
    marker: { namespace: 'lens-edit', name: 'lens-admin-handoff-plan', status: 'missing', verified: false, operations: [] },
};

test('handoff panel renders admin operations, script, marker and verify actions', () => {
    const html = renderToStaticMarkup(
        <PermissionHandoffPanel
            report={REPORT}
            handoff={{ status: 'partial', adminOperations: ['gateway.namespace', 'gateway.manifests'], remainingOperations: ['gateway.manifests'], marker: { ...REPORT.marker, status: 'partial', operations: ['gateway.namespace'] } }}
            script={'#!/usr/bin/env bash\nkubectl apply -f -'}
            filename="lens-admin-operations.sh"
            instructions="Send this to your Orchestration administrator."
            onLoadScript={() => {}}
            onRecheck={() => {}}
        />,
    );
    assert.doesNotMatch(html, /Orchestration administrator operations/);
    assert.match(html, /checks each component first and installs only what is missing/);
    assert.match(html, /Your kubeconfig can&#x27;t see cluster-wide components\./);
    assert.match(html, /Create the gateway namespace/);
    assert.match(html, /Apply the shared inference Gateway/);
    assert.match(html, /Remaining/);
    assert.match(html, /aria-label="Done"/);
    assert.match(html, /aria-label="Remaining"/);
    assert.match(html, /Download/);
    assert.match(html, /Copy/);
    assert.doesNotMatch(html, /Verify completion/);
    assert.equal((html.match(RECHECK_BUTTON_RE) || []).length, 1);
    assert.doesNotMatch(html, /Completion marker/);
    assert.doesNotMatch(html, /lens-admin-handoff-plan/);
    assert.doesNotMatch(html, /Upload kubeconfig/);
    assert.doesNotMatch(html, /Send this to your Orchestration administrator\./);
    // The panel announces its state and reports errors to assistive technology.
    assert.match(html, /role="status"/);
    assert.match(html, /aria-live="polite"/);
});

test('blocked operations stay user-fixable and never show an admin script', () => {
    const html = renderToStaticMarkup(
        <PermissionHandoffPanel
            report={{
                ...REPORT,
                status: 'blocked',
                adminOperations: [],
                blockedOperations: [{ id: 'cache.hf-secret', title: 'Write the HF token Secret' }],
            }}
            script="SHOULD NOT RENDER"
            onLoadScript={() => {}}
            onRecheck={() => {}}
        />,
    );
    assert.doesNotMatch(html, /Your access needs attention/);
    assert.match(html, /Write the HF token Secret/);
    assert.doesNotMatch(html, /create gateways/);
    assert.doesNotMatch(html, /SHOULD NOT RENDER/);
    assert.doesNotMatch(html, /Verify completion/);
    assert.equal((html.match(RECHECK_BUTTON_RE) || []).length, 1);
    // With no administrator operations there is no live export, so Re-check is
    // the one saturated control.
    assert.equal((html.match(DOWNLOAD_BUTTON_RE) || []).length, 0);
    assert.match((html.match(RECHECK_BUTTON_RE) || [])[0], /bg-sky-500/);
    assert.doesNotMatch(html, />Orchestration administrator script</);
});

test('admin operations are unknown until the handoff status loads', () => {
    const html = renderToStaticMarkup(
        <PermissionHandoffPanel report={REPORT} script="script" onLoadScript={() => {}} onRecheck={() => {}} />,
    );
    assert.match(html, /Not verified/);
    assert.doesNotMatch(html, />Done</);
});

test('a complete marker without a session token asks the user to verify', () => {
    const html = renderToStaticMarkup(
        <PermissionHandoffPanel
            report={{ ...REPORT, status: 'admin_required', marker: { ...REPORT.marker, status: 'complete', verified: true } }}
            handoff={{ status: 'complete', adminOperations: ['gateway.namespace', 'gateway.manifests'], remainingOperations: [], marker: { ...REPORT.marker, status: 'complete', verified: true } }}
            hasToken={false}
            onRecheck={() => {}}
        />,
    );
    assert.match(html, /execution token/);
    assert.match(html, /Waiting for verification/);
});

test('the panel can generate a script before one is loaded', () => {
    const html = renderToStaticMarkup(
        <PermissionHandoffPanel report={REPORT} onLoadScript={() => {}} onRecheck={() => {}} />,
    );
    assert.match(html, /Generate script/);
    assert.doesNotMatch(html, /Download/);
});

test('autoGenerate reports the request instead of offering the Generate button', () => {
    const html = renderToStaticMarkup(
        <PermissionHandoffPanel
            report={REPORT}
            autoGenerate
            onLoadScript={() => {}}
            onRecheck={() => {}}
        />,
    );
    // The button is the retry path only; while the request is expected the row
    // says so once, through the next-step sentence and its own spinner label.
    assert.doesNotMatch(html, /Generate script/);
    assert.match(html, /Generating script…/);
    assert.match(html, /Generating the Orchestration administrator script\./);
    assert.doesNotMatch(html, /<Download/);
    assert.equal((html.match(/role="status"/g) || []).length, 1);
    // The busy status lives after the action row, not inside it.
    const section = nextStepSectionHtml(html);
    assert.match(actionRowHtml(html), /Re-check<\/button>/);
    assert.match(statusBlockHtml(html), /Generating script…/);
    assert.doesNotMatch(actionRowHtml(html), /Generating script…/);
    assert.doesNotMatch(statusBlockHtml(html), /<button\b/);
    const actionRowStart = section.indexOf('flex flex-wrap items-center gap-2');
    assert.ok(actionRowStart >= 0, 'expected an action row above the status line');
    assert.ok(actionRowStart < section.indexOf('Generating script…'));
});

test('a failed auto-generation falls back to the Generate button and one alert', () => {
    const html = renderToStaticMarkup(
        <PermissionHandoffPanel
            report={REPORT}
            autoGenerate
            error="Could not generate the administrator script"
            onLoadScript={() => {}}
            onRecheck={() => {}}
        />,
    );
    // The failure retries through the button, never through the effect.
    assert.match(html, /Generate script/);
    assert.doesNotMatch(html, /Generating script…/);
    assert.match(html, /Could not generate the administrator script/);
    assert.equal((html.match(/role="alert"/g) || []).length, 1);
});

test('errors render once as an alert', () => {
    const html = renderToStaticMarkup(
        <PermissionHandoffPanel report={REPORT} error="Could not verify the completion marker" onRecheck={() => {}} />,
    );
    assert.match(html, /Could not verify the completion marker/);
    assert.equal((html.match(/role="alert"/g) || []).length, 1);
});

test('blocked reports with admin operations explain the blocked Secret and still show the script', () => {
    const html = renderToStaticMarkup(
        <PermissionHandoffPanel
            report={{
                ...REPORT,
                status: 'blocked',
                blockedOperations: [{ id: 'cache.hf-secret', title: 'Write the HF token Secret', namespace: 'team-a' }],
                adminOperations: [{ id: 'gateway.namespace', title: 'Create the gateway namespace' }],
                missing: [{ operationId: 'cache.hf-secret', verb: 'create', resource: 'secrets', namespace: 'team-a' }],
            }}
            script="#!/usr/bin/env bash\nkubectl apply -f -"
            onLoadScript={() => {}}
            onRecheck={() => {}}
        />,
    );
    assert.doesNotMatch(html, /Your access needs attention/);
    assert.match(html, /Create the gateway namespace/);
    assert.match(html, /Lens needs secrets access in team-a to write the HF token Secret\./);
    // The admin script stays available even while a Secret is blocked.
    assert.match(html, /Download/);
    assert.match(html, /Copy/);
    assert.doesNotMatch(html, /Verify completion/);
    assert.equal((html.match(RECHECK_BUTTON_RE) || []).length, 1);
    // Download is the live work, so it carries the only saturated style.
    assert.match((html.match(DOWNLOAD_BUTTON_RE) || [])[0], /bg-sky-500/);
    assert.doesNotMatch((html.match(RECHECK_BUTTON_RE) || [])[0], /bg-sky-500/);
    assert.doesNotMatch(html, /outside the plan/);
    assert.doesNotMatch(html, /Secret value itself is never included in the script/);
});

test('blocked HF access explains the edit ServiceAccount without offering a token script', () => {
    const html = renderToStaticMarkup(
        <PermissionHandoffPanel
            report={{
                ...REPORT,
                status: 'blocked',
                adminOperations: [],
                blockedOperations: [{ id: 'cache.hf-secret', title: 'Write the HF token Secret', namespace: 'team-b' }],
                missing: [{ operationId: 'cache.hf-secret', verb: 'create', resource: 'secrets', namespace: 'team-b' }],
            }}
            script="SHOULD NOT RENDER"
            onRecheck={() => {}}
        />,
    );
    assert.match(html, /Lens needs secrets access in team-b to write the HF token Secret\./);
    assert.match(html, /team-b/);
    assert.doesNotMatch(html, /choose an existing namespace/);
    assert.doesNotMatch(html, /Download/);
    assert.doesNotMatch(html, /SHOULD NOT RENDER/);
    assert.match((html.match(RECHECK_BUTTON_RE) || [])[0], /bg-sky-500/);
    assert.doesNotMatch(html, />Orchestration administrator script</);
});


test('a lens-namespace Secret waiting for the administrator grant is a post-admin user step, not a blocker', () => {
    const html = renderToStaticMarkup(
        <PermissionHandoffPanel
            report={{
                ...REPORT,
                status: 'admin_required',
                plan: { lensNamespace: 'lens-system-josh1' },
                adminOperations: [{ id: 'gateway.namespace', title: 'Create the gateway namespace' }],
                userOperations: [
                    { id: 'storage.pvc', title: 'Create the storage claim' },
                    {
                        id: 'cache.hf-secret',
                        title: 'Write the HF token Secret',
                        awaitingAdmin: true,
                        userOwnedSecrets: ['hf-token-1234'],
                        missing: [{ operationId: 'cache.hf-secret', verb: 'create', resource: 'secrets', namespace: 'lens-system-josh1' }],
                    },
                ],
                blockedOperations: [],
            }}
            script="script"
            onRecheck={() => {}}
        />,
    );
    assert.doesNotMatch(html, /Your access needs attention/);
    assert.match(html, /after the Orchestration administrator script grants/);
    assert.match(html, /After administrator/);
    assert.doesNotMatch(html, /choose an existing namespace/);
    assert.doesNotMatch(html, /aria-label="Blocked"/);
});

test('a lens-namespace Secret that cannot be auto-bound stays blocked with binding advice', () => {
    const html = renderToStaticMarkup(
        <PermissionHandoffPanel
            report={{
                ...REPORT,
                status: 'blocked',
                plan: { lensNamespace: 'lens-system-josh1' },
                adminOperations: [],
                blockedOperations: [{ id: 'cache.hf-secret', title: 'Write the HF token Secret', namespace: 'lens-system-josh1' }],
                missing: [{ operationId: 'cache.hf-secret', verb: 'create', resource: 'secrets', namespace: 'lens-system-josh1' }],
            }}
            onRecheck={() => {}}
        />,
    );
    assert.doesNotMatch(html, /Your access needs attention/);
    assert.match(html, /An administrator must bind the lens-namespace-operator Role to your edit ServiceAccount\./);
    assert.doesNotMatch(html, /choose an existing namespace/);
    assert.doesNotMatch(html, /Change secret namespace/);
    // No administrator operations and no script: nothing can be exported, so
    // Re-check must be the saturated control.
    assert.equal((html.match(DOWNLOAD_BUTTON_RE) || []).length, 0);
    assert.match((html.match(RECHECK_BUTTON_RE) || [])[0], /bg-sky-500/);
});

test('a verified marker without the grant blocks the Secret and asks for the latest script', () => {
    const html = renderToStaticMarkup(
        <PermissionHandoffPanel
            report={{
                ...REPORT,
                status: 'blocked',
                plan: { lensNamespace: 'lens-system-josh1' },
                adminOperations: [],
                blockedOperations: [{
                    id: 'cache.hf-secret',
                    title: 'Write the HF token Secret',
                    namespace: 'lens-system-josh1',
                    blockedReason: 'admin_grant_missing',
                }],
                missing: [{ operationId: 'cache.hf-secret', verb: 'create', resource: 'secrets', namespace: 'lens-system-josh1' }],
            }}
            onRecheck={() => {}}
        />,
    );
    assert.match(html, /The administrator script did not grant secrets access in lens-system-josh1\./);
    assert.match(html, /Regenerate and re-run it, then Re-check\./);
    assert.doesNotMatch(html, /could not auto-detect/);
});

test('admin section comes first, the next-step line precedes admin rows, and user section follows', () => {
    const html = renderToStaticMarkup(
        <PermissionHandoffPanel
            report={REPORT}
            handoff={{ status: 'partial', adminOperations: ['gateway.namespace', 'gateway.manifests'], remainingOperations: ['gateway.manifests'], marker: { ...REPORT.marker, status: 'partial' } }}
            script="script"
            hasToken={false}
            onRecheck={() => {}}
        />,
    );
    assert.ok(html.indexOf('Orchestration administrator steps') < html.indexOf('Your operations'));
    assert.ok(html.indexOf('aria-label="Next step"') < html.indexOf('Apply the shared inference Gateway'));
    assert.match(html, /Waiting for Orchestration administrator/);
});

test('remaining and done rows default closed, and both expose status icons', () => {
    const html = renderToStaticMarkup(
        <PermissionHandoffPanel
            report={{
                ...REPORT,
                status: 'blocked',
                adminOperations: [
                    { id: 'gateway.namespace', title: 'Create the gateway namespace' },
                    { id: 'gateway.manifests', title: 'Apply the shared inference Gateway' },
                ],
                blockedOperations: [{ id: 'cache.hf-secret', title: 'Write the HF token Secret', namespace: 'team-a' }],
                userOperations: [{ id: 'storage.pvc', title: 'Create the storage claim' }],
            }}
            handoff={{ status: 'partial', adminOperations: ['gateway.namespace', 'gateway.manifests'], remainingOperations: ['gateway.manifests'], marker: { ...REPORT.marker, status: 'partial' } }}
            onRecheck={() => {}}
        />,
    );
    assert.match(html, /aria-label="Remaining"/);
    assert.match(html, /aria-label="Done"/);
    assert.match(html, /aria-label="Blocked"/);
    assert.match(html, /aria-label="Ready"/);
    assert.match(html, /Blocked/);
    assert.match(html, /Ready/);
    assert.match(html, /data-permission-handoff=""/);
    assert.match(html, /<details class="group\/details[^"]*" open="">/);
    assert.doesNotMatch(html, /<details class="group"/);
    assert.doesNotMatch(html, /<details class="group\/handoff-op"[^>]*open/);
    assert.match(html, /<details class="group\/handoff-op">/);
    assert.match(html, /group-open\/handoff-op:rotate-90/);
    assert.match(html, /Expand for details/);
    assert.match(html, /Create the storage claim/);
});

test('verified admin plus token opens the user gate without a wait message', () => {
    const html = renderToStaticMarkup(
        <PermissionHandoffPanel
            report={{ ...REPORT, status: 'admin_required', marker: { ...REPORT.marker, status: 'complete', verified: true } }}
            handoff={{ status: 'complete', adminOperations: ['gateway.namespace', 'gateway.manifests'], remainingOperations: [], marker: { ...REPORT.marker, status: 'complete', verified: true } }}
            hasToken
            onRecheck={() => {}}
        />,
    );
    assert.doesNotMatch(html, /Wait for the Orchestration administrator marker/);
    assert.match(html, />Ready</);
});

test('an empty report renders one short empty state, not empty cards', () => {
    const html = renderToStaticMarkup(
        <PermissionHandoffPanel report={{ status: 'ready', adminOperations: [], userOperations: [], blockedOperations: [] }} />,
    );
    assert.match(html, /No operations required/);
    assert.doesNotMatch(html, />Orchestration administrator script</);
    assert.doesNotMatch(html, /Your operations/);
});


test('marker.verified and a token do not bypass remaining admin operations', () => {
    const html = renderToStaticMarkup(
        <PermissionHandoffPanel
            report={{ ...REPORT, status: 'admin_required', marker: { ...REPORT.marker, status: 'complete', verified: true } }}
            handoff={{
                status: 'partial',
                adminOperations: ['gateway.namespace', 'gateway.manifests'],
                remainingOperations: ['gateway.manifests'],
                marker: { ...REPORT.marker, status: 'complete', verified: true },
            }}
            hasToken
            onRecheck={() => {}}
        />,
    );
    assert.doesNotMatch(html, /Your operations<\/h3><span[^>]*>Ready/);
    assert.match(html, /Waiting for Orchestration administrator/);
    // No script is available here, so the marker row must not name one to send.
    assert.match(html, /Re-check to regenerate the Orchestration administrator script\./);
});

test('progressive disclosure keeps a partial handoff collapsed with isolated group and per-row count list', () => {
    const html = renderToStaticMarkup(
        <PermissionHandoffPanel
            report={REPORT}
            handoff={{
                status: 'partial',
                adminOperations: ['gateway.namespace', 'gateway.manifests'],
                remainingOperations: ['gateway.manifests'],
                marker: { ...REPORT.marker, status: 'partial', operations: ['gateway.namespace'] },
            }}
            script="script"
            onRecheck={() => {}}
        />,
    );
    // Only blocked or failed handoffs auto-expand; a partial marker stays closed.
    assert.doesNotMatch(html, /<details class="group\/details[^"]*" open="">/);
    assert.doesNotMatch(html, /<details class="group"/);
    assert.doesNotMatch(html, /<details class="group\/handoff-op"[^>]*open/);
    assert.match(html, /<details class="group\/details /);
    assert.match(html, /group-open\/details:rotate-90/);
    assert.match(html, /<details class="group\/handoff-op">/);
    assert.match(html, /group-open\/handoff-op:rotate-90/);
    assert.match(html, /View operation details/);
    assert.match(html, /Administrator steps: <span[^>]*>1 of 2 done/);
    assert.match(html, /Your steps: <span[^>]*>1</);
});

const summaryRow = (html, key) => (
    html.match(new RegExp(`<li[^>]*data-summary-row="${key}"[\\s\\S]*?</li>`)) || ['']
)[0];

test('summary rows carry a shape-coded state icon', () => {
    const html = renderToStaticMarkup(
        <PermissionHandoffPanel
            report={REPORT}
            handoff={{
                status: 'partial',
                adminOperations: ['gateway.namespace', 'gateway.manifests'],
                remainingOperations: ['gateway.manifests'],
                marker: { ...REPORT.marker, status: 'partial', operations: ['gateway.namespace'] },
            }}
            script="script"
            onRecheck={() => {}}
        />,
    );
    const admin = summaryRow(html, 'admin-steps');
    assert.match(admin, /<svg[^>]*aria-hidden="true"/);
    assert.doesNotMatch(admin, /aria-label=/);
    assert.match(summaryRow(html, 'user-steps'), /<svg[^>]*aria-hidden="true"/);
    assert.equal((html.match(/role="status"/g) || []).length, 1);
    assert.doesNotMatch(html, /role="alert"/);
});

test('unconfirmed administrator steps keep the warning tone', () => {
    const html = renderToStaticMarkup(
        <PermissionHandoffPanel
            report={REPORT}
            handoff={{
                status: 'unconfirmed',
                adminOperations: ['gateway.namespace', 'gateway.manifests'],
                remainingOperations: ['gateway.namespace', 'gateway.manifests'],
                marker: { namespace: 'default', name: 'lens-admin-handoff-abc', status: 'unconfirmed', verified: false, operations: [], readerRole: 'lens-marker-reader-1234abcd' },
            }}
            script="script"
            onRecheck={() => {}}
        />,
    );
    assert.match(summaryRow(html, 'admin-steps'), /text-orange-600/);
});

test('the gated Your steps row names its state for screen readers only when needed', () => {
    const gatedHtml = renderToStaticMarkup(
        <PermissionHandoffPanel report={REPORT} script="script" onLoadScript={() => {}} onRecheck={() => {}} />,
    );
    assert.match(
        summaryRow(gatedHtml, 'user-steps'),
        /<span class="sr-only">Waiting for Orchestration administrator\.<\/span>/,
    );
    // The qualifier follows the count, so a copied selection does not glue
    // screen-reader text in front of the visible row.
    assert.match(summaryRow(gatedHtml, 'user-steps'), /<\/span> <span class="sr-only">/);

    const readyHtml = renderToStaticMarkup(
        <PermissionHandoffPanel
            report={{ ...REPORT, status: 'admin_required', marker: { ...REPORT.marker, status: 'complete', verified: true } }}
            handoff={{ status: 'complete', adminOperations: ['gateway.namespace', 'gateway.manifests'], remainingOperations: [], marker: { ...REPORT.marker, status: 'complete', verified: true } }}
            hasToken
            onRecheck={() => {}}
        />,
    );
    assert.doesNotMatch(summaryRow(readyHtml, 'user-steps'), /sr-only/);
});

test('unconfirmed marker renders orange Unconfirmed state and pending administrator guidance', () => {
    const html = renderToStaticMarkup(
        <PermissionHandoffPanel
            report={REPORT}
            handoff={{
                status: 'unconfirmed',
                adminOperations: ['gateway.namespace', 'gateway.manifests'],
                remainingOperations: ['gateway.namespace', 'gateway.manifests'],
                marker: { namespace: 'default', name: 'lens-admin-handoff-abc', status: 'unconfirmed', verified: false, operations: [], readerRole: 'lens-marker-reader-1234abcd' },
            }}
            script="script"
            onRecheck={() => {}}
        />,
    );
    assert.match(html, /Unconfirmed/);
    assert.match(html, /aria-label="Unconfirmed"/);
    assert.doesNotMatch(html, /aria-label="Remaining"/);
    assert.match(html, /default/);
    assert.match(html, /Run the latest administrator script/);
    assert.doesNotMatch(html, /403 Forbidden/);
    assert.doesNotMatch(html, /Use a readable namespace/);
    assert.match(html, /Administrator steps: <span[^>]*>2 unconfirmed/);
    assert.match(html, /Your steps: <span[^>]*>1</);
    assert.doesNotMatch(html, /Completion marker/);
});

test('blocked report with verified admin operations shows verified admin summary, Done admin rows, and Change secret namespace', () => {
    const html = renderToStaticMarkup(
        <PermissionHandoffPanel
            report={{
                ...REPORT,
                status: 'blocked',
                blockedOperations: [{ id: 'cache.hf-secret', title: 'Write the HF token Secret', namespace: 'llm-d-bench-storage-123' }],
                missing: [{ operationId: 'cache.hf-secret', verb: 'create', resource: 'secrets', namespace: 'llm-d-bench-storage-123' }],
            }}
            handoff={{
                status: 'complete',
                adminOperations: ['gateway.namespace', 'gateway.manifests'],
                remainingOperations: [],
                marker: { namespace: 'lens-edit', name: 'lens-admin-handoff-plan', status: 'complete', verified: true, operations: ['gateway.namespace', 'gateway.manifests'] },
            }}
            hasToken
            script="SHOULD BE HIDDEN ONCE VERIFIED"
            onEditSecretNamespace={() => {}}
            onRecheck={() => {}}
        />,
    );
    assert.doesNotMatch(html, /Your access needs attention/);
    assert.match(html, /Change secret namespace/);
    assert.match(html, /aria-label="Done"/);
    assert.match(html, /aria-label="Blocked"/);
    assert.match(html, /Administrator steps: <span[^>]*>all 2 done/);
    assert.match(html, /Blocked: <span[^>]*>1</);
    assert.match(html, /Your steps: <span[^>]*>1 ready/);
    assert.doesNotMatch(html, />Orchestration administrator script</);
    assert.doesNotMatch(html, /Verify completion/);
    assert.equal((html.match(RECHECK_BUTTON_RE) || []).length, 1);
});

test('stale marker renders danger Stale state and calm stale guidance inside status', () => {
    const html = renderToStaticMarkup(
        <PermissionHandoffPanel
            report={REPORT}
            handoff={{
                status: 'stale',
                adminOperations: ['gateway.namespace', 'gateway.manifests'],
                remainingOperations: ['gateway.namespace', 'gateway.manifests'],
                marker: { ...REPORT.marker, status: 'stale', verified: false },
            }}
            script="script"
            onRecheck={() => {}}
        />,
    );
    assert.match(html, /text-rose-700[^>]*>Stale<\/span>/);
    assert.match(html, /role="status"[^>]*>Send the script to an Orchestration administrator and have them run it with bash/);
    assert.doesNotMatch(html, /role="alert"/);
});

test('partial handoff renders calm progress guidance inside status without alert', () => {
    const html = renderToStaticMarkup(
        <PermissionHandoffPanel
            report={REPORT}
            handoff={{
                status: 'partial',
                adminOperations: ['gateway.namespace', 'gateway.manifests'],
                remainingOperations: ['gateway.manifests'],
                marker: { ...REPORT.marker, status: 'partial', operations: ['gateway.namespace'] },
            }}
            script="script"
            onRecheck={() => {}}
        />,
    );
    assert.match(html, /role="status"[^>]*>Send the script to an Orchestration administrator and have them run it with bash/);
    assert.doesNotMatch(html, /role="alert"/);
});

test('complete marker with remaining operations uses warning tone, not verified', () => {
    const html = renderToStaticMarkup(
        <PermissionHandoffPanel
            report={{ ...REPORT, status: 'admin_required', marker: { ...REPORT.marker, status: 'complete', verified: true } }}
            handoff={{
                status: 'complete',
                adminOperations: ['gateway.namespace', 'gateway.manifests'],
                remainingOperations: ['gateway.manifests'],
                marker: { ...REPORT.marker, status: 'complete', verified: true },
            }}
            hasToken
            onRecheck={() => {}}
        />,
    );
    assert.match(html, /border-l-orange-500/);
    assert.doesNotMatch(html, /border-l-emerald-500/);
    assert.doesNotMatch(html, /Orchestration administrator marker verified/);
});

test('verified state with token keeps a single ghost Re-check button', () => {
    // Deliberate exception to "a passed check hides Re-check": the verified
    // marker rows still tell the user to refresh the user-operation grants.
    const html = renderToStaticMarkup(
        <PermissionHandoffPanel
            report={{ ...REPORT, status: 'admin_required', marker: { ...REPORT.marker, status: 'complete', verified: true } }}
            handoff={{
                status: 'complete',
                adminOperations: ['gateway.namespace', 'gateway.manifests'],
                remainingOperations: [],
                marker: { ...REPORT.marker, status: 'complete', verified: true },
            }}
            hasToken
            onRecheck={() => {}}
        />,
    );
    const buttons = html.match(RECHECK_BUTTON_RE) || [];
    assert.equal(buttons.length, 1);
    assert.match(buttons[0], /bg-transparent/);
    assert.doesNotMatch(buttons[0], /bg-sky-500/);
});

test('busy state disables Re-check, renders Working…, and avoids animate-spin on Re-check', () => {
    const html = renderToStaticMarkup(
        <PermissionHandoffPanel
            report={REPORT}
            script="script"
            busy
            onRecheck={() => {}}
        />,
    );
    const buttons = html.match(RECHECK_BUTTON_RE) || [];
    assert.equal(buttons.length, 1);
    assert.match(buttons[0], /disabled=""/);
    assert.doesNotMatch(buttons[0], /animate-spin/);
    assert.match(html, /Working…/);
    const section = nextStepSectionHtml(html);
    assert.match(statusBlockHtml(html), /Working…/);
    assert.match(actionRowHtml(html), /Re-check<\/button>/);
    assert.doesNotMatch(actionRowHtml(html), /Working…/);
    assert.doesNotMatch(statusBlockHtml(html), /<button\b/);
    assert.ok(section.indexOf('flex flex-wrap items-center gap-2') < section.indexOf('Working…'));
});

test('busy status lines render on their own line below the action buttons', () => {
    const busyHtml = renderToStaticMarkup(
        <PermissionHandoffPanel report={REPORT} script="script" busy onRecheck={() => {}} />,
    );
    const busySection = nextStepSectionHtml(busyHtml);
    assert.match(actionRowHtml(busyHtml), /Re-check<\/button>/);
    assert.doesNotMatch(actionRowHtml(busyHtml), /Working…/);
    assert.match(statusBlockHtml(busyHtml), /class="flex flex-col gap-1"/);
    assert.match(statusBlockHtml(busyHtml), /class="flex items-center gap-1\.5 text-xs text-theme-muted"/);
    assert.match(statusBlockHtml(busyHtml), /Working…/);
    assert.doesNotMatch(statusBlockHtml(busyHtml), /<button\b/);
    assert.ok(busySection.indexOf('flex flex-wrap items-center gap-2') < busySection.indexOf('Working…'));

    const generatingHtml = renderToStaticMarkup(
        <PermissionHandoffPanel report={REPORT} autoGenerate onLoadScript={() => {}} onRecheck={() => {}} />,
    );
    assert.match(actionRowHtml(generatingHtml), /Re-check<\/button>/);
    assert.doesNotMatch(actionRowHtml(generatingHtml), /Generating script…/);
    assert.match(statusBlockHtml(generatingHtml), /class="flex flex-col gap-1"/);
    assert.match(statusBlockHtml(generatingHtml), /class="flex items-center gap-1\.5 text-xs text-theme-muted"/);
    assert.match(statusBlockHtml(generatingHtml), /Generating script…/);
    assert.doesNotMatch(statusBlockHtml(generatingHtml), /<button\b/);
    // The script-generation path never shows both statuses at once.
    assert.doesNotMatch(nextStepSectionHtml(generatingHtml), /Working…/);
});

test('a status line can render without a button row, and an empty action row is never rendered', () => {
    const statusOnlyHtml = renderToStaticMarkup(
        <PermissionHandoffPanel
            report={{
                ...REPORT,
                status: 'ready',
                sufficient: true,
                adminOperations: [],
                userOperations: [{ id: 'storage.pvc', title: 'Create the storage claim' }],
                blockedOperations: [],
            }}
            busy
        />,
    );
    const statusOnlySection = nextStepSectionHtml(statusOnlyHtml);
    assert.match(statusOnlySection, /Working…/);
    assert.match(statusBlockHtml(statusOnlyHtml), /Working…/);
    assert.doesNotMatch(statusOnlySection, /flex flex-wrap items-center gap-2/);
    assert.doesNotMatch(statusOnlySection, /<button\b/);

    const emptyHtml = renderToStaticMarkup(
        <PermissionHandoffPanel report={{ status: 'ready', adminOperations: [], userOperations: [], blockedOperations: [] }} />,
    );
    const emptySection = nextStepSectionHtml(emptyHtml);
    assert.match(emptySection, /No operations required\./);
    assert.doesNotMatch(emptySection, /flex flex-wrap items-center gap-2/);
    assert.doesNotMatch(emptySection, /flex flex-col gap-1/);
    assert.doesNotMatch(emptySection, /Working…|Generating script…/);
    assert.equal(statusBlockHtml(emptyHtml), '');
});

test('blockedHfNamespace uses cache.hf-secret missing rule namespace instead of earlier gateway secrets rule', () => {
    const missing = [
        { operationId: 'gateway.provider.0', verb: 'create', resource: 'secrets', namespace: 'istio-system' },
        { operationId: 'cache.hf-secret', verb: 'create', resource: 'secrets', namespace: 'llm-d-bench-storage-3eaa4a9c' },
    ];
    const html = renderToStaticMarkup(
        <PermissionHandoffPanel
            report={{
                ...REPORT,
                status: 'blocked',
                adminOperations: [{ id: 'gateway.provider.0', title: 'Install gateway provider' }],
                blockedOperations: [
                    {
                        id: 'cache.hf-secret',
                        title: 'Write the HF token Secret',
                        missing: [missing[1]],
                    },
                ],
                missing,
            }}
            onRecheck={() => {}}
        />,
    );
    assert.match(html, /secrets access in llm-d-bench-storage-3eaa4a9c/);
    assert.doesNotMatch(html, /secrets access in istio-system/);
});

test('blockedHfNamespace resolves synthetic operation_blocked reports by cache.hf-secret operationId', () => {
    const missing = [
        { operationId: 'gateway.provider.0', verb: 'create', resource: 'secrets', namespace: 'istio-system' },
        { operationId: 'cache.hf-secret', verb: 'create', resource: 'secrets', namespace: 'llm-d-bench-storage-3eaa4a9c' },
    ];
    const html = renderToStaticMarkup(
        <PermissionHandoffPanel
            report={{
                ...REPORT,
                status: 'blocked',
                adminOperations: [{ id: 'gateway.provider.0', title: 'Install gateway provider' }],
                blockedOperations: [{ id: 'cache.hf-secret', title: 'Write the HF token Secret' }],
                missing,
            }}
            onRecheck={() => {}}
        />,
    );
    assert.match(html, /secrets access in llm-d-bench-storage-3eaa4a9c/);
    assert.doesNotMatch(html, /secrets access in istio-system/);
});

test('blockedHfNamespace falls back to the target namespace when cache.hf-secret has no namespace rule', () => {
    const html = renderToStaticMarkup(
        <PermissionHandoffPanel
            report={{
                ...REPORT,
                status: 'blocked',
                adminOperations: [{ id: 'gateway.provider.0', title: 'Install gateway provider' }],
                blockedOperations: [{ id: 'cache.hf-secret', title: 'Write the HF token Secret' }],
                missing: [
                    { operationId: 'gateway.provider.0', verb: 'create', resource: 'secrets', namespace: 'istio-system' },
                    { operationId: 'cache.hf-secret', verb: 'create', resource: 'secrets' },
                ],
            }}
            onRecheck={() => {}}
        />,
    );
    assert.match(html, /secrets access in the target namespace/);
    assert.doesNotMatch(html, /secrets access in istio-system/);
});

test('canExecute controls the Click Execute below to continue banner guidance and verified state omits Completion marker', () => {
    const verifiedReport = {
        ...REPORT,
        status: 'admin_required',
        marker: { ...REPORT.marker, status: 'complete', verified: true },
    };
    const verifiedHandoff = {
        status: 'complete',
        adminOperations: ['gateway.namespace', 'gateway.manifests'],
        remainingOperations: [],
        marker: { ...REPORT.marker, status: 'complete', verified: true },
    };

    const defaultHtml = renderToStaticMarkup(
        <PermissionHandoffPanel
            report={verifiedReport}
            handoff={verifiedHandoff}
            hasToken
            onRecheck={() => {}}
        />,
    );
    assert.match(defaultHtml, /Orchestration administrator marker verified \(2\/2 done\) and execution token ready\./);
    assert.match(defaultHtml, /Click Execute below to continue\./);
    assert.doesNotMatch(defaultHtml, /Completion marker/);
    assert.doesNotMatch(defaultHtml, /lens-admin-handoff-plan/);

    const allowedHtml = renderToStaticMarkup(
        <PermissionHandoffPanel
            report={verifiedReport}
            handoff={verifiedHandoff}
            hasToken
            canExecute
            onRecheck={() => {}}
        />,
    );
    assert.match(allowedHtml, /Orchestration administrator marker verified \(2\/2 done\) and execution token ready\./);
    assert.match(allowedHtml, /Click Execute below to continue\./);
    assert.doesNotMatch(allowedHtml, /Completion marker/);
    assert.doesNotMatch(allowedHtml, /lens-admin-handoff-plan/);

    const blockedExecuteHtml = renderToStaticMarkup(
        <PermissionHandoffPanel
            report={verifiedReport}
            handoff={verifiedHandoff}
            hasToken
            canExecute={false}
            onRecheck={() => {}}
        />,
    );
    assert.match(blockedExecuteHtml, /Orchestration administrator marker verified \(2\/2 done\) and execution token ready\./);
    assert.doesNotMatch(blockedExecuteHtml, /Click .*Execute.* below to continue/);
    assert.doesNotMatch(blockedExecuteHtml, /Completion marker/);
    assert.doesNotMatch(blockedExecuteHtml, /lens-admin-handoff-plan/);
});

const CLEANUP_HANDOFF = {
    code: 'cluster_admin_cleanup_required',
    clusterId: '1234abcd',
    detail: 'Edit kubeconfig lacks permission to delete namespace lens-gateway-1234abcd.',
    cleanupDigest: 'digest-1234',
    operations: [
        { id: 'gateway.namespace', title: 'Delete gateway namespace', kind: 'namespace', name: 'lens-gateway-1234abcd', namespace: null, required: true },
    ],
    completedOperations: [
        { id: 'hf-secret.secret', title: 'Delete HF token secret', kind: 'secret', name: 'hf-token-1234abcd', namespace: 'lens-edit', required: true },
    ],
    script: '#!/usr/bin/env bash\nkubectl delete ns lens-gateway-1234abcd --ignore-not-found=true',
    scriptFilename: 'lens-admin-cleanup-1234abcd.sh',
    instructions: 'Ask an Orchestration administrator to run this cleanup script once, then click Re-check & Delete.',
    marker: { namespace: 'lens-edit', name: 'lens-admin-cleanup-1234abcd', status: 'missing', verified: false, operations: [] },
    canVerifyMarker: true,
    confirmRequired: false,
    unreachable: false,
    warnings: ['Shared namespace preserved.'],
};

test('CleanupHandoffPanel renders awaiting-admin script, expanded details, Step A completed ops, and hides force-confirm', () => {
    const html = renderToStaticMarkup(
        <CleanupHandoffPanel handoff={CLEANUP_HANDOFF} />,
    );
    assert.match(html, /Orchestration administrator cleanup required/);
    assert.match(html, />Awaiting Orchestration administrator</);
    assert.match(html, /Shared namespace preserved\./);
    assert.match(html, /Download/);
    assert.match(html, /Copy/);
    assert.match(html, /data-permission-handoff=""/);
    assert.match(html, /<details class="group\/details[^"]*" open="">/);
    assert.doesNotMatch(html, /<details class="group"/);
    assert.doesNotMatch(html, /<details class="group\/handoff-op"[^>]*open/);
    assert.match(html, /<details class="group\/handoff-op">/);
    assert.match(html, /group-open\/handoff-op:rotate-90/);
    assert.match(html, /View cleanup operations &amp; script/);
    assert.match(html, /1 remaining · 1 cleaned/);
    assert.match(html, /Delete gateway namespace/);
    assert.match(html, /Delete HF token secret/);
    assert.match(html, /aria-label="Done"/);
    assert.match(html, /Cleaned/);
    assert.match(html, /lens-admin-cleanup-1234abcd/);
    assert.match(html, /<pre[^>]*>.*kubectl delete ns lens-gateway-1234abcd/s);
    assert.doesNotMatch(html, /Confirm &amp; Delete Record/);
    assert.doesNotMatch(html, /type="checkbox"/);
});

test('CleanupHandoffPanel renders stale, partial, and still_present states with matching badges', () => {
    const staleHtml = renderToStaticMarkup(
        <CleanupHandoffPanel
            handoff={{
                ...CLEANUP_HANDOFF,
                marker: { ...CLEANUP_HANDOFF.marker, status: 'stale' },
            }}
        />,
    );
    assert.match(staleHtml, /bg-red-500\/10[^>]*>Stale<\/span>/);
    assert.match(staleHtml, /outdated cleanup inventory/);
    assert.doesNotMatch(staleHtml, /Confirm &amp; Delete Record/);

    const partialHtml = renderToStaticMarkup(
        <CleanupHandoffPanel
            handoff={{
                ...CLEANUP_HANDOFF,
                marker: { ...CLEANUP_HANDOFF.marker, status: 'partial' },
            }}
        />,
    );
    assert.match(partialHtml, /bg-orange-500\/10[^>]*>Partial<\/span>/);
    assert.match(partialHtml, /Orchestration administrator cleanup is partial/);
    assert.doesNotMatch(partialHtml, /Confirm &amp; Delete Record/);

    const stillPresentHtml = renderToStaticMarkup(
        <CleanupHandoffPanel
            handoff={{
                ...CLEANUP_HANDOFF,
                marker: { ...CLEANUP_HANDOFF.marker, status: 'still_present' },
            }}
        />,
    );
    assert.match(stillPresentHtml, /bg-orange-500\/10[^>]*>Still present<\/span>/);
    assert.match(stillPresentHtml, /Target cluster resources are still present/);
    assert.doesNotMatch(stillPresentHtml, /Confirm &amp; Delete Record/);
});

test('CleanupHandoffPanel renders explicit confirmation checkbox and gated danger CTA for unconfirmed and unreachable', () => {
    const unconfirmedDisabled = renderToStaticMarkup(
        <CleanupHandoffPanel
            handoff={{
                ...CLEANUP_HANDOFF,
                canVerifyMarker: false,
                confirmRequired: true,
                marker: { namespace: 'default', name: 'lens-admin-cleanup-1234abcd', status: 'unconfirmed', verified: false, operations: [] },
            }}
            confirmed={false}
        />,
    );
    assert.match(unconfirmedDisabled, />Unconfirmed</);
    assert.match(unconfirmedDisabled, /403 Forbidden/);
    assert.match(unconfirmedDisabled, /type="checkbox"/);
    assert.match(unconfirmedDisabled, /<button[^>]*disabled=""[^>]*>Confirm &amp; Delete Record<\/button>/);

    const unreachableEnabled = renderToStaticMarkup(
        <CleanupHandoffPanel
            handoff={{
                ...CLEANUP_HANDOFF,
                code: 'cluster_gateway_cleanup_failed',
                canVerifyMarker: false,
                confirmRequired: true,
                unreachable: true,
                marker: null,
            }}
            confirmed
            error="Cluster still unreachable"
        />,
    );
    assert.match(unreachableEnabled, /Cluster unreachable during cleanup/);
    assert.match(unreachableEnabled, /bg-red-500\/10[^>]*>Unreachable<\/span>/);
    assert.match(unreachableEnabled, /type="checkbox"[^>]*checked=""/);
    assert.doesNotMatch(unreachableEnabled, /<button[^>]*disabled=""[^>]*>Confirm &amp; Delete Record<\/button>/);
    assert.match(unreachableEnabled, /Confirm &amp; Delete Record/);
    assert.equal((unreachableEnabled.match(/role="alert"/g) || []).length, 1);
    assert.match(unreachableEnabled, /Cluster still unreachable/);

    const unreachableBusy = renderToStaticMarkup(
        <CleanupHandoffPanel
            handoff={{
                ...CLEANUP_HANDOFF,
                code: 'cluster_gateway_cleanup_failed',
                confirmRequired: true,
                unreachable: true,
            }}
            confirmed
            busy
        />,
    );
    assert.match(unreachableBusy, /<button[^>]*disabled=""[^>]*>Confirm &amp; Delete Record<\/button>/);

    const nullMarkerUnconfirmed = renderToStaticMarkup(
        <CleanupHandoffPanel
            handoff={{
                ...CLEANUP_HANDOFF,
                canVerifyMarker: false,
                confirmRequired: true,
                marker: null,
            }}
        />,
    );
    assert.match(nullMarkerUnconfirmed, />Unconfirmed</);
    assert.doesNotMatch(nullMarkerUnconfirmed, />Awaiting Orchestration administrator</);
    assert.doesNotMatch(nullMarkerUnconfirmed, /403 Forbidden/);
    assert.doesNotMatch(nullMarkerUnconfirmed, /in namespace <span[^>]*>default<\/span>/);
    assert.match(nullMarkerUnconfirmed, /type="checkbox"/);
    assert.match(nullMarkerUnconfirmed, /Confirm &amp; Delete Record/);

    const nullNsMarkerUnconfirmed = renderToStaticMarkup(
        <CleanupHandoffPanel
            handoff={{
                ...CLEANUP_HANDOFF,
                canVerifyMarker: false,
                confirmRequired: true,
                marker: { namespace: null, name: null, status: 'unconfirmed', verified: false, operations: [] },
            }}
        />,
    );
    assert.match(nullNsMarkerUnconfirmed, />Unconfirmed</);
    assert.doesNotMatch(nullNsMarkerUnconfirmed, /403 Forbidden/);
    assert.doesNotMatch(nullNsMarkerUnconfirmed, /in namespace <span[^>]*>default<\/span>/);
    assert.match(nullNsMarkerUnconfirmed, /confirm deletion below once cleanup is complete/);
});

test('blocked Lens operations show Lens Complete guidance instead of user-owned secret copy', () => {
    const standaloneHtml = renderToStaticMarkup(
        <PermissionHandoffPanel
            report={{
                ...REPORT,
                status: 'blocked',
                adminOperations: [],
                blockedOperations: [
                    { id: 'gateway.exposure', title: 'Expose the gateway', executor: 'lens', namespace: 'lens-gateway' },
                ],
                missing: [
                    { operationId: 'gateway.exposure', verb: 'create', resource: 'pods/portforward', namespace: 'lens-gateway' },
                ],
            }}
            script="SHOULD NOT RENDER"
            onRecheck={() => {}}
        />,
    );
    assert.match(standaloneHtml, /Fix the 1 blocked operation\(s\) or adjust the plan, then Re-check\./);
    assert.match(standaloneHtml, /It cannot be run in the Orchestration administrator script\./);
    assert.match(standaloneHtml, /Lens runs this operation with your kubeconfig during Complete\. Grant the required access \(or adjust the plan\), then re-check\. It cannot be run in the Orchestration administrator script\./);
    assert.doesNotMatch(standaloneHtml, /user-owned access/);
    assert.doesNotMatch(standaloneHtml, /Do not send secret operations to an Orchestration administrator/);
    assert.doesNotMatch(standaloneHtml, /SHOULD NOT RENDER/);

    const combinedAdminReadyHtml = renderToStaticMarkup(
        <PermissionHandoffPanel
            report={{
                ...REPORT,
                status: 'blocked',
                blockedOperations: [
                    { id: 'gateway.exposure', title: 'Expose the gateway', executor: 'lens', namespace: 'lens-gateway' },
                ],
                missing: [
                    { operationId: 'gateway.exposure', verb: 'create', resource: 'pods/portforward', namespace: 'lens-gateway' },
                ],
            }}
            handoff={{
                status: 'complete',
                adminOperations: ['gateway.namespace', 'gateway.manifests'],
                remainingOperations: [],
                marker: { namespace: 'lens-edit', name: 'lens-admin-handoff-plan', status: 'complete', verified: true, operations: ['gateway.namespace', 'gateway.manifests'] },
            }}
            hasToken
            onRecheck={() => {}}
        />,
    );
    assert.match(combinedAdminReadyHtml, /Administrator steps: <span[^>]*>all 2 done/);
    assert.match(combinedAdminReadyHtml, /Blocked: <span[^>]*>1</);
    assert.doesNotMatch(combinedAdminReadyHtml, /user-owned secret access below still needs attention/);
    assert.match(combinedAdminReadyHtml, /Lens runs this operation with your kubeconfig during Complete\. Grant the required access \(or adjust the plan\), then re-check\. It cannot be run in the Orchestration administrator script\./);
});

test('PermissionHandoffPanel renders monitoring endpoints badge, URLs, and handoff warnings', () => {
    const healthyHtml = renderToStaticMarkup(
        <PermissionHandoffPanel
            report={REPORT}
            handoff={{
                status: 'complete',
                adminOperations: ['gateway.namespace', 'gateway.manifests'],
                remainingOperations: [],
                marker: { ...REPORT.marker, status: 'complete', verified: true },
                monitoring: {
                    prometheusUrl: 'http://10.0.0.5:30900',
                    grafanaUrl: 'http://10.0.0.5:30300',
                    prometheusNodePort: 30900,
                    grafanaNodePort: 30300,
                    host: '10.0.0.5',
                    checked: true,
                    healthy: true,
                },
                warnings: [],
            }}
            hasToken
            onRecheck={() => {}}
        />,
    );
    assert.match(healthyHtml, /Monitoring endpoints/);
    assert.match(healthyHtml, />Healthy</);
    assert.match(healthyHtml, /http:\/\/10\.0\.0\.5:30900/);
    assert.match(healthyHtml, /http:\/\/10\.0\.0\.5:30300/);

    const unreachableHtml = renderToStaticMarkup(
        <PermissionHandoffPanel
            report={REPORT}
            handoff={{
                status: 'complete',
                adminOperations: ['gateway.namespace', 'gateway.manifests'],
                remainingOperations: [],
                marker: { ...REPORT.marker, status: 'complete', verified: true },
                monitoring: {
                    prometheusUrl: 'http://10.0.0.5:30900',
                    grafanaUrl: null,
                    prometheusNodePort: 30900,
                    grafanaNodePort: null,
                    host: '10.0.0.5',
                    checked: true,
                    healthy: false,
                },
                warnings: [
                    'Prometheus at http://10.0.0.5:30900 is not reachable yet; verify NodePort/firewall connectivity and click Re-check before Complete.',
                ],
            }}
            warning="Duplicate warning check"
            hasToken
            onRecheck={() => {}}
        />,
    );
    assert.match(unreachableHtml, /Monitoring endpoints/);
    assert.match(unreachableHtml, />Unreachable</);
    assert.match(unreachableHtml, /http:\/\/10\.0\.0\.5:30900/);
    assert.match(unreachableHtml, /Not reported/);
    assert.match(unreachableHtml, /Prometheus at http:\/\/10\.0\.0\.5:30900 is not reachable yet/);

    const discoveredOnlyHtml = renderToStaticMarkup(
        <PermissionHandoffPanel
            report={REPORT}
            handoff={{
                status: 'complete',
                adminOperations: ['gateway.namespace', 'gateway.manifests'],
                remainingOperations: [],
                marker: { ...REPORT.marker, status: 'complete', verified: true },
                monitoring: {
                    prometheusNodePort: 31900,
                    grafanaNodePort: 31300,
                    host: '10.0.0.8',
                    checked: false,
                    healthy: null,
                },
            }}
            onRecheck={() => {}}
        />,
    );
    assert.match(discoveredOnlyHtml, />Discovered</);
    assert.match(discoveredOnlyHtml, /NodePort 31900/);
    assert.match(discoveredOnlyHtml, /NodePort 31300/);
    assert.match(discoveredOnlyHtml, /10\.0\.0\.8/);

    const uncheckedUnhealthyHtml = renderToStaticMarkup(
        <PermissionHandoffPanel
            report={REPORT}
            handoff={{
                status: 'complete',
                adminOperations: ['gateway.namespace', 'gateway.manifests'],
                remainingOperations: [],
                marker: { ...REPORT.marker, status: 'complete', verified: true },
                monitoring: {
                    checked: false,
                    healthy: false,
                },
                warnings: [
                    "No usable Prometheus endpoint was reported in the completion marker. Lens could not discover a Prometheus Service in 'monitoring' and no NodePort was reported; grant Lens access to that namespace or configure monitoring endpoints.",
                ],
            }}
            hasToken
            onRecheck={() => {}}
        />,
    );
    assert.match(uncheckedUnhealthyHtml, /Monitoring endpoints/);
    assert.match(uncheckedUnhealthyHtml, />Unreachable</);
    assert.match(uncheckedUnhealthyHtml, /Not reported/);
    assert.match(uncheckedUnhealthyHtml, /No usable Prometheus endpoint was reported/);

    const clusterIpHtml = renderToStaticMarkup(
        <PermissionHandoffPanel
            report={REPORT}
            handoff={{
                status: 'complete',
                adminOperations: ['gateway.namespace', 'gateway.manifests'],
                remainingOperations: [],
                marker: { ...REPORT.marker, status: 'complete', verified: true },
                monitoring: {
                    prometheusService: {
                        namespace: 'monitoring',
                        service: 'monitoring-kube-prometheus-prometheus',
                        port: 9090,
                    },
                    grafanaUrl: 'http://10.0.0.5:30300',
                    checked: true,
                    healthy: true,
                },
                warnings: [],
            }}
            hasToken
            onRecheck={() => {}}
        />,
    );
    assert.match(clusterIpHtml, /Service monitoring\/monitoring-kube-prometheus-prometheus:9090 \(port-forward\)/);

    for (const nonCompleteStatus of ['missing', 'partial']) {
        const suppressedWarningsHtml = renderToStaticMarkup(
            <PermissionHandoffPanel
                report={REPORT}
                handoff={{
                    status: nonCompleteStatus,
                    adminOperations: ['gateway.namespace', 'gateway.manifests'],
                    remainingOperations: ['gateway.manifests'],
                    marker: { ...REPORT.marker, status: nonCompleteStatus, verified: false },
                    warnings: ['Should not render while handoff is incomplete'],
                }}
                warning="Active panel warning"
                onRecheck={() => {}}
            />,
        );
        assert.doesNotMatch(suppressedWarningsHtml, /Should not render while handoff is incomplete/);
        assert.match(suppressedWarningsHtml, /Active panel warning/);
    }
});

test('PermissionHandoffPanel auto-expands outer details only for blocked or failed handoffs', () => {
    const openCases = [
        {
            name: 'blocked only',
            props: {
                report: {
                    ...REPORT,
                    status: 'blocked',
                    adminOperations: [],
                    blockedOperations: [{ id: 'cache.hf-secret', title: 'Write the HF token Secret' }],
                },
            },
        },
        {
            name: 'blocked with verified admin and token',
            props: {
                report: {
                    ...REPORT,
                    status: 'blocked',
                    blockedOperations: [{ id: 'cache.hf-secret', title: 'Write the HF token Secret' }],
                },
                handoff: {
                    status: 'complete',
                    adminOperations: ['gateway.namespace', 'gateway.manifests'],
                    remainingOperations: [],
                    marker: { ...REPORT.marker, status: 'complete', verified: true },
                },
                hasToken: true,
            },
        },
        {
            name: 'failed marker',
            props: {
                report: REPORT,
                handoff: {
                    status: 'failed',
                    adminOperations: ['gateway.namespace', 'gateway.manifests'],
                    remainingOperations: ['gateway.manifests'],
                    marker: {
                        ...REPORT.marker,
                        status: 'failed',
                        operations: ['gateway.namespace'],
                        operationStates: {
                            'gateway.manifests': { state: 'failed', detail: 'command failed' },
                        },
                    },
                },
            },
        },
    ];

    for (const { name, props } of openCases) {
        const html = renderToStaticMarkup(
            <PermissionHandoffPanel {...props} onRecheck={() => {}} />,
        );
        assert.match(html, /<details class="group\/details[^"]*" open="">/, `${name}: expected outer details open`);
        assert.doesNotMatch(html, /<details class="group"/, `${name}: expected no bare details.group`);
        assert.doesNotMatch(html, /<details class="group\/handoff-op"[^>]*open/, `${name}: expected inner rows closed`);
        assert.match(html, /<details class="group\/handoff-op">/, `${name}: expected inner OperationRow details`);
    }

    const verifiedHandoff = {
        status: 'complete',
        adminOperations: ['gateway.namespace', 'gateway.manifests'],
        remainingOperations: [],
        marker: { ...REPORT.marker, status: 'complete', verified: true },
    };

    const collapsedCases = [
        {
            name: 'awaiting admin without handoff',
            props: {
                report: REPORT,
            },
        },
        {
            name: 'unconfirmed marker',
            props: {
                report: REPORT,
                handoff: {
                    status: 'unconfirmed',
                    adminOperations: ['gateway.namespace', 'gateway.manifests'],
                    remainingOperations: ['gateway.namespace', 'gateway.manifests'],
                    marker: { ...REPORT.marker, status: 'unconfirmed', verified: false },
                },
            },
        },
        {
            name: 'stale marker',
            props: {
                report: REPORT,
                handoff: {
                    status: 'stale',
                    adminOperations: ['gateway.namespace', 'gateway.manifests'],
                    remainingOperations: ['gateway.namespace', 'gateway.manifests'],
                    marker: { ...REPORT.marker, status: 'stale', verified: false },
                },
            },
        },
        {
            name: 'adminReady without token',
            props: {
                report: REPORT,
                handoff: {
                    status: 'complete',
                    adminOperations: ['gateway.namespace', 'gateway.manifests'],
                    remainingOperations: [],
                    marker: { ...REPORT.marker, status: 'complete', verified: true },
                },
                hasToken: false,
            },
        },
        {
            name: 'verified with token and default canExecute',
            props: {
                report: { ...REPORT, status: 'admin_required', marker: { ...REPORT.marker, status: 'complete', verified: true } },
                handoff: verifiedHandoff,
                hasToken: true,
            },
        },
        {
            name: 'verified with token and canExecute=false',
            props: {
                report: { ...REPORT, status: 'admin_required', marker: { ...REPORT.marker, status: 'complete', verified: true } },
                handoff: verifiedHandoff,
                hasToken: true,
                canExecute: false,
            },
        },
        {
            name: 'user-ops-only ready report',
            props: {
                report: {
                    status: 'ready',
                    sufficient: true,
                    adminOperations: [],
                    userOperations: [{ id: 'storage.pvc', title: 'Create the storage claim' }],
                    blockedOperations: [],
                },
            },
        },
    ];

    for (const { name, props } of collapsedCases) {
        const html = renderToStaticMarkup(
            <PermissionHandoffPanel {...props} onRecheck={() => {}} />,
        );
        assert.match(html, /<details class="group\/details /, `${name}: expected outer details rendered`);
        assert.doesNotMatch(html, /<details[^>]*open/, `${name}: expected outer details collapsed`);
    }
});

test('MonitoringAdminScriptPanel auto-expands operation details when script is present and omits details when empty', () => {
    const withScriptHtml = renderToStaticMarkup(
        <MonitoringAdminScriptPanel
            script={'#!/usr/bin/env bash\necho ok'}
            filename="lens-monitoring-admin.sh"
            onRecheck={() => {}}
        />,
    );
    assert.match(withScriptHtml, /data-permission-handoff=""/);
    assert.match(withScriptHtml, /<details class="group\/script[^"]*" open="">/);
    assert.match(withScriptHtml, /View operation details &amp; script preview/);

    const emptyScriptHtml = renderToStaticMarkup(
        <MonitoringAdminScriptPanel
            script=""
            onGenerate={() => {}}
            onRecheck={() => {}}
        />,
    );
    assert.match(emptyScriptHtml, /data-permission-handoff=""/);
    assert.doesNotMatch(emptyScriptHtml, /<details/);
});

test('isClusterStatusLoading covers initial load, cluster switch, explicit refresh, silent polling, errors, and empty list', () => {
    // Initial cluster list load.
    assert.equal(isClusterStatusLoading({
        clustersLoading: true,
        clustersRefreshing: false,
        selectedId: '',
        overviewGeneration: 0,
        settledOverviewKey: '',
    }), true);

    // Zero 1-frame flicker when cluster list finishes and selects a cluster before overview settles.
    assert.equal(isClusterStatusLoading({
        clustersLoading: false,
        clustersRefreshing: false,
        selectedId: 'cluster-1',
        overviewGeneration: 0,
        settledOverviewKey: '',
    }), true);

    // Overview settled for selected cluster -> interactive.
    const settledKey = clusterOverviewRequestKey('cluster-1', 0);
    assert.equal(isClusterStatusLoading({
        clustersLoading: false,
        clustersRefreshing: false,
        selectedId: 'cluster-1',
        overviewGeneration: 0,
        settledOverviewKey: settledKey,
    }), false);

    // Silent background polling keeps clustersRefreshing false and generation unchanged.
    assert.equal(isClusterStatusLoading({
        clustersLoading: false,
        clustersRefreshing: false,
        selectedId: 'cluster-1',
        overviewGeneration: 0,
        settledOverviewKey: settledKey,
    }), false);

    // Switching selected cluster immediately enters loading until new overview settles.
    assert.equal(isClusterStatusLoading({
        clustersLoading: false,
        clustersRefreshing: false,
        selectedId: 'cluster-2',
        overviewGeneration: 0,
        settledOverviewKey: settledKey,
    }), true);
    assert.equal(isClusterStatusLoading({
        clustersLoading: false,
        clustersRefreshing: false,
        selectedId: 'cluster-2',
        overviewGeneration: 0,
        settledOverviewKey: clusterOverviewRequestKey('cluster-2', 0),
    }), false);

    // Explicit refresh blocks during cluster list reload AND during same-cluster overview reload.
    assert.equal(isClusterStatusLoading({
        clustersLoading: false,
        clustersRefreshing: true,
        selectedId: 'cluster-2',
        overviewGeneration: 0,
        settledOverviewKey: clusterOverviewRequestKey('cluster-2', 0),
    }), true);
    assert.equal(isClusterStatusLoading({
        clustersLoading: false,
        clustersRefreshing: false,
        selectedId: 'cluster-2',
        overviewGeneration: 1,
        settledOverviewKey: clusterOverviewRequestKey('cluster-2', 0),
    }), true);
    assert.equal(isClusterStatusLoading({
        clustersLoading: false,
        clustersRefreshing: false,
        selectedId: 'cluster-2',
        overviewGeneration: 1,
        settledOverviewKey: clusterOverviewRequestKey('cluster-2', 1),
    }), false);

    // Aborted switch c1 -> c2 (clears settledOverviewKey) -> c1 remains loading until c1 settles again.
    assert.equal(isClusterStatusLoading({
        clustersLoading: false,
        clustersRefreshing: false,
        selectedId: 'cluster-1',
        overviewGeneration: 0,
        settledOverviewKey: '',
    }), true);

    // Error settlement and empty cluster list never trap the user.
    assert.equal(isClusterStatusLoading({
        clustersLoading: false,
        clustersRefreshing: false,
        selectedId: '',
        overviewGeneration: 0,
        settledOverviewKey: '',
    }), false);
    assert.equal(isClusterStatusLoading({
        clustersLoading: false,
        clustersRefreshing: false,
        selectedId: 'cluster-missing',
        overviewGeneration: 0,
        settledOverviewKey: clusterOverviewRequestKey('cluster-missing', 0),
    }), false);
});

test('OptimizationClusterOverview wires ModulePage loading, silent polling, and keeps modals outside ModulePage', () => {
    const source = fs.readFileSync(new URL('./OptimizationClusterOverview.jsx', import.meta.url), 'utf8');
    assert.match(source, /<ModulePage className="cluster-page" loading=\{clusterStatusLoading\} loadingLabel="Loading cluster status…" contentClassName="flex min-h-\[var\(--workspace-height,100dvh\)\] flex-col">/);
    assert.match(source, /usePolling\(\(\) => refreshClusters\(\{ quiet: true \}\)\)/);
    assert.match(source, /if \(clusterStatusLoading\) setOpenActions\(null\);/);
    assert.match(source, /setSettledOverviewKey\(''\);/);
    assert.match(source, /\{!clusterStatusLoading && openActions\?\.id === cluster\.id && createPortal\(/);

    const modulePageClose = source.indexOf('</ModulePage>');
    const createWizardUse = source.indexOf('<CreateClusterWizard');
    const editModalUse = source.indexOf('<EditClusterModal');
    const deleteModalUse = source.indexOf('isOpen={!!deleteTarget}');
    const maintenanceModalUse = source.indexOf('isOpen={!!maintenanceConfirm}');
    assert.ok(modulePageClose !== -1);
    assert.ok(createWizardUse > modulePageClose);
    assert.ok(editModalUse > modulePageClose);
    assert.ok(deleteModalUse > modulePageClose);
    assert.ok(maintenanceModalUse > modulePageClose);
});

test('OptimizationClusterOverview shows one compact empty state instead of the split layout when no clusters exist', () => {
    const source = fs.readFileSync(new URL('./OptimizationClusterOverview.jsx', import.meta.url), 'utf8');
    assert.match(source, /const clustersEmpty = !clusters\.length && !clustersLoading;/);
    const emptyBranchStart = source.indexOf('{clustersEmpty ? (');
    const splitLayoutStart = source.indexOf('\n                ) : (\n', emptyBranchStart);
    assert.ok(emptyBranchStart !== -1);
    assert.ok(splitLayoutStart > emptyBranchStart);
    const emptyBranch = source.slice(emptyBranchStart, splitLayoutStart);
    assert.match(emptyBranch, /<div className="flex flex-1 flex-col gap-4">/);
    assert.match(emptyBranch, /<ClusterErrorAlert message=\{clusterListError \|\| error\} \/>/);
    assert.doesNotMatch(emptyBranch, /<Panel\b/);
    assert.match(emptyBranch, /<EmptyState\s+className="flex-1 px-4 py-8 sm:px-6 sm:py-12"\s+icon=\{<Network size=\{28\} \/>\}\s+iconClassName="border-transparent bg-sky-500 not-dark:bg-\[var\(--brand-accent\)\] text-white"/);
    assert.doesNotMatch(emptyBranch, /icon=\{<Server/);
    assert.match(emptyBranch, /onClick=\{openCreate\}/);
    assert.match(emptyBranch, /<Plus size=\{14\} \/>Add a llm-d cluster</);
    assert.equal((emptyBranch.match(/<Button\b/g) || []).length, 1);
    assert.doesNotMatch(emptyBranch, /Search clusters by name|Target cluster|lg:grid-cols-\[18rem_minmax\(0,1fr\)\]|Deploy a model/);

    const splitLayout = source.slice(splitLayoutStart, source.indexOf('</ModulePage>'));
    assert.match(splitLayout, /lg:grid-cols-\[18rem_minmax\(0,1fr\)\]/);
    assert.match(splitLayout, /Target cluster/);
    assert.match(splitLayout, /Search clusters by name/);
    assert.equal((splitLayout.match(/onClick=\{openCreate\}/g) || []).length, 1);
    assert.match(splitLayout, /<Button variant="sky" size="sm" className="shrink-0" onClick=\{openCreate\}><Plus size=\{14\} \/>Add<\/Button>/);
    assert.doesNotMatch(splitLayout, /title="No clusters yet"/);
});

test('OptimizationClusterOverview carries the selected cluster to Model Catalog through the navigation param', () => {
    const source = fs.readFileSync(new URL('./OptimizationClusterOverview.jsx', import.meta.url), 'utf8');
    assert.match(source, /onClick=\{\(\) => onNavigate\?\.\('model-market', \{ clusterId: selectedId \}\)\}/);
    assert.doesNotMatch(source, /storePendingModelMarketCluster/);
});

test('advisory-only reports render a neutral optional section with download and copy controls without a token', () => {
    const advisoryReport = {
        status: 'ready',
        sufficient: true,
        planHash: 'plan-hash',
        adminOperations: [],
        blockedOperations: [],
        userOperations: [{ id: 'storage.pvc', title: 'Create the storage claim' }],
        advisoryOperations: [
            {
                id: 'gateway.crds',
                title: 'Upgrade Gateway API CRDs',
                executor: 'admin',
                advisoryReason: 'version-unverified',
                adminActionable: true,
                missing: [],
            },
            {
                id: 'llm-d.router.crds',
                title: 'Upgrade llm-d Router CRDs',
                executor: 'admin',
                advisoryReason: 'version-unverified',
                adminActionable: true,
                missing: [],
            },
        ],
    };
    const html = renderToStaticMarkup(
        <PermissionHandoffPanel
            report={advisoryReport}
            script="#!/usr/bin/env bash\nkubectl apply -f -"
            onLoadScript={() => {}}
            onRecheck={() => {}}
        />,
    );
    assert.doesNotMatch(html, /Optional prerequisite upgrades/);
    assert.match(html, /Optional: download the upgrade script and have an Orchestration administrator run it\. You can also continue without upgrading\./);
    assert.match(html, /Skipping these upgrades does not block execution\./);
    assert.equal((html.match(/Skipping these upgrades does not block execution\./g) || []).length, 1);
    assert.match(html, /Include these upgrades in the administrator script/);
    assert.match(html, /data-advisory-inclusion="included"/);
    assert.doesNotMatch(html, /click Execute/i);
    assert.match(html, /Upgrade Gateway API CRDs/);
    assert.match(html, /Upgrade llm-d Router CRDs/);
    assert.match(html, /Download/);
    assert.match(html, /Copy/);
    assert.equal((html.match(RECHECK_BUTTON_RE) || []).length, 0, 'a passed check offers no Re-check');
    assert.doesNotMatch(html, /Awaiting Orchestration administrator/);
    assert.doesNotMatch(html, /execution token/);
    assert.doesNotMatch(html, /text-(?:amber|orange)-|bg-(?:amber|orange)-|border-(?:amber|orange)-/);
    assert.doesNotMatch(html, /Needs admin/);

    const generateHtml = renderToStaticMarkup(
        <PermissionHandoffPanel
            report={advisoryReport}
            onLoadScript={() => {}}
            onRecheck={() => {}}
        />,
    );
    assert.match(generateHtml, /Generate script/);
    assert.doesNotMatch(generateHtml, /Download/);
    assert.doesNotMatch(generateHtml, /Awaiting Orchestration administrator/);

    const excludedHtml = renderToStaticMarkup(
        <PermissionHandoffPanel
            report={advisoryReport}
            includeAdvisory={false}
            onIncludeAdvisoryChange={() => {}}
            onLoadScript={() => {}}
            onRecheck={() => {}}
        />,
    );
    assert.match(excludedHtml, /Skipping these upgrades does not block execution\./);
    assert.equal((excludedHtml.match(/Skipping these upgrades does not block execution\./g) || []).length, 1);
    assert.match(excludedHtml, /data-advisory-inclusion="excluded"/);
    assert.doesNotMatch(excludedHtml, /Generate script/);
    assert.doesNotMatch(excludedHtml, /Download/);
    assert.equal((excludedHtml.match(RECHECK_BUTTON_RE) || []).length, 0, 'a passed check offers no Re-check');
});

test('mixed blocking and advisory reports keep advisory entries neutral and do not change the admin gate', () => {
    const mixedReport = {
        ...REPORT,
        status: 'admin_required',
        sufficient: false,
        adminOperations: [{ id: 'gateway.namespace', title: 'Create the gateway namespace' }],
        advisoryOperations: [{
            id: 'gateway.crds',
            title: 'Upgrade Gateway API CRDs',
            executor: 'admin',
            advisoryReason: 'version-unverified',
            adminActionable: true,
            missing: [],
        }],
    };
    const html = renderToStaticMarkup(
        <PermissionHandoffPanel
            report={mixedReport}
            script="#!/usr/bin/env bash\nkubectl apply -f -"
            onLoadScript={() => {}}
            onRecheck={() => {}}
        />,
    );
    assert.doesNotMatch(html, /Orchestration administrator operations/);
    assert.match(html, /Not verified/);
    assert.match(html, /Optional prerequisite upgrades/);
    assert.match(html, /Upgrade Gateway API CRDs/);
    assert.match(html, /Skipping these upgrades does not block execution\./);
    assert.match(html, /Create the gateway namespace/);
    assert.doesNotMatch(html, /Optional prerequisite upgrade script/);
    // The blocking admin script card is first, so there is one Download control.
    assert.equal((html.match(/Download<\/button>/g) || []).length, 1);

    const excludedHtml = renderToStaticMarkup(
        <PermissionHandoffPanel
            report={mixedReport}
            script="#!/usr/bin/env bash\nkubectl apply -f -"
            includeAdvisory={false}
            onIncludeAdvisoryChange={() => {}}
            onLoadScript={() => {}}
            onRecheck={() => {}}
        />,
    );
    assert.match(excludedHtml, /Skipping these upgrades does not block execution\./);
    assert.match(excludedHtml, /data-advisory-inclusion="excluded"/);
    assert.equal((excludedHtml.match(DOWNLOAD_BUTTON_RE) || []).length, 1);

    // Advisory IDs in remainingOperations never keep the administrator gate closed.
    const gateHtml = renderToStaticMarkup(
        <PermissionHandoffPanel
            report={{
                ...mixedReport,
                marker: { ...REPORT.marker, status: 'complete', verified: true },
            }}
            handoff={{
                status: 'complete',
                adminOperations: ['gateway.namespace', 'gateway.crds'],
                remainingOperations: ['gateway.crds'],
                marker: { ...REPORT.marker, status: 'complete', verified: true },
            }}
            hasToken
            onRecheck={() => {}}
        />,
    );
    assert.match(gateHtml, /Orchestration administrator marker verified \(1\/1 done\) and execution token ready\./);
    assert.doesNotMatch(gateHtml, /Awaiting Orchestration administrator/);
    assert.match(gateHtml, /Optional prerequisite upgrades/);
    assert.match(gateHtml, /Upgrade Gateway API CRDs/);
});

test('the panel wires the advisory toggle, an icon-free Generate button, and a gated Working span', () => {
    const source = fs.readFileSync(new URL('./PermissionHandoffPanel.jsx', import.meta.url), 'utf8');
    assert.match(source, /onChange=\{\(event\) => onIncludeAdvisoryChange\?\.\(event\.target\.checked\)\}/);
    assert.match(source, /busy && !loadingScript/);
    assert.match(source, /label="Include these upgrades in the administrator script"/);
    assert.match(source, /className="accent-\[var\(--brand-accent\)\] focus-visible:ring-\[var\(--brand-accent\)\]\/40"/);
    // One gate decides both the action row and the Generate button, and it is
    // only true for the manual/retry states the button handles.
    assert.match(source, /const showGenerateAction = showExportControls && \['manual', 'retry'\]\.includes\(generateState\);/);
    assert.match(source, /const showActionRow = showDownload \|\| showGenerateAction \|\| showCopy \|\| showChangeNamespace \|\| nextStep\.showRecheck;/);
    const generateStart = source.indexOf('{showGenerateAction && (');
    assert.ok(generateStart !== -1);
    const generateEnd = source.indexOf('</Button>', generateStart);
    assert.ok(generateEnd > generateStart);
    const generateBranch = source.slice(generateStart, generateEnd);
    assert.match(generateBranch, /Generate script/);
    assert.doesNotMatch(generateBranch, /<Download/);
});

test('auto-generation fetches once per plan and inclusion choice and never suppresses a key it already loaded', () => {
    const planHash = REPORT.planHash;
    const withKey = autoGenerateKey({ planHash, includeAdvisory: true });
    const withoutKey = autoGenerateKey({ planHash, includeAdvisory: false });
    assert.equal(withKey, 'plan-hash:with-advisory');
    assert.equal(withoutKey, 'plan-hash:without-advisory');
    // Both render inputs the server needs are part of the identity.
    assert.notEqual(autoGenerateKey({ planHash: 'other-plan', includeAdvisory: true }), withKey);

    // Mirrors the panel wiring: it owns the attempt record, the exported helpers
    // own the whole decision, and every started request is counted so a round trip
    // can be checked for its exact number of fetches.
    const attempts = new Set();
    const requests = [];
    const render = ({
        includeAdvisory = true,
        script = '',
        error = '',
        loadingScript = false,
        busy = false,
    } = {}) => {
        const key = autoGenerateKey({ planHash, includeAdvisory });
        const generateState = autoGenerateState({
            exportAction: script ? 'download' : 'generate',
            autoGenerate: true,
            error,
            loadingScript,
            busy,
            attempted: attempts.has(key),
        });
        if (shouldAutoGenerate({ generateState, generationKey: key, attemptedKeys: attempts })) {
            attempts.add(key); // the effect records the attempt before requesting
            requests.push(key);
        }
        return { key, generateState };
    };
    const loaded = (key) => attempts.delete(key); // a script for that key arrived

    // 1. First mount with nothing held: one automatic request.
    assert.equal(render().generateState, 'running');
    assert.deepEqual(requests, [withKey]);
    // 2. While that request is in flight the row still reports 'running', but the
    //    recorded attempt keeps it to a single fetch.
    assert.equal(render({ loadingScript: true, busy: true }).generateState, 'running');
    assert.deepEqual(requests, [withKey]);
    // 3. The script arrives: the row exports it and asks for nothing.
    loaded(withKey);
    assert.equal(render({ script: '#!/usr/bin/env bash' }).generateState, 'none');
    assert.deepEqual(requests, [withKey]);

    // 4. Unchecking the box drops the held script, so the other key fetches.
    assert.equal(render({ includeAdvisory: false }).generateState, 'running');
    assert.deepEqual(requests, [withKey, withoutKey]);
    loaded(withoutKey);
    assert.equal(render({ includeAdvisory: false, script: '#!/usr/bin/env bash' }).generateState, 'none');

    // 5. Re-checking it returns to the key that fetched first. Its script was
    //    dropped, so it must fetch again: a successful key is never suppressed
    //    for the rest of the mount (the finding this test replaces).
    assert.equal(render({ includeAdvisory: true }).generateState, 'running');
    assert.deepEqual(requests, [withKey, withoutKey, withKey]);
    loaded(withKey);
    // 6. And the next flip fetches its key exactly once as well.
    assert.equal(render({ includeAdvisory: false }).generateState, 'running');
    assert.deepEqual(requests, [withKey, withoutKey, withKey, withoutKey]);
    loaded(withoutKey);
    assert.equal(render({ includeAdvisory: true }).generateState, 'running');
    assert.deepEqual(requests, [withKey, withoutKey, withKey, withoutKey, withKey]);
});

test('a failed auto-generation key retries through the button, not through the effect', () => {
    const planHash = REPORT.planHash;
    const key = autoGenerateKey({ planHash, includeAdvisory: true });
    const attempts = new Set();
    const requests = [];
    const render = ({ script = '', error = '', loadingScript = false, busy = false } = {}) => {
        const generateState = autoGenerateState({
            exportAction: script ? 'download' : 'generate',
            autoGenerate: true,
            error,
            loadingScript,
            busy,
            attempted: attempts.has(key),
        });
        if (shouldAutoGenerate({ generateState, generationKey: key, attemptedKeys: attempts })) {
            attempts.add(key);
            requests.push(key);
        }
        return generateState;
    };

    // The first automatic attempt runs once and then fails.
    assert.equal(render(), 'running');
    assert.equal(render({ error: 'Could not generate the Orchestration administrator script' }), 'retry');
    assert.deepEqual(requests, [key]);

    // Clicking Generate records the attempt before the request. The wizard clears
    // its error as the first action of that request, so the click's own render
    // must fall back to 'retry' rather than 'running': 'running' is the only state
    // the effect fetches from, so this is what keeps one click to one request.
    assert.equal(render(), 'retry');
    assert.equal(render({ loadingScript: true, busy: true }), 'running');
    assert.deepEqual(requests, [key]);

    // A retry that succeeds releases the key with the script.
    attempts.delete(key);
    assert.equal(render({ script: '#!/usr/bin/env bash' }), 'none');
});

test('auto-generation waits for the handoff load instead of racing it', () => {
    const key = autoGenerateKey({ planHash: REPORT.planHash, includeAdvisory: true });
    const attempts = new Set();
    const requests = [];
    const render = ({ busy = false, loadingScript = false } = {}) => {
        const generateState = autoGenerateState({
            exportAction: 'generate',
            autoGenerate: true,
            error: '',
            loadingScript,
            busy,
            attempted: attempts.has(key),
        });
        if (shouldAutoGenerate({ generateState, generationKey: key, attemptedKeys: attempts })) {
            attempts.add(key);
            requests.push(key);
        }
        return generateState;
    };

    // A permission check renders the panel while the handoff status/verify call is
    // still running: busy is true but no script request is in flight. The effect
    // must hold instead of firing into the shared request.
    assert.equal(render({ busy: true, loadingScript: false }), 'waiting');
    assert.deepEqual(requests, []);
    assert.equal(render({ busy: true, loadingScript: false }), 'waiting');
    assert.deepEqual(requests, []);

    // Only the script request's own flag starts the automatic fetch, and the
    // attempt is still recorded once so an in-flight reload cannot start a second.
    assert.equal(render({ busy: true, loadingScript: true }), 'running');
    assert.deepEqual(requests, [key]);
    assert.equal(render({ busy: true, loadingScript: true }), 'running');
    assert.deepEqual(requests, [key]);
});

test('the panel defers the auto-generation decision to the exported helpers', () => {
    const source = fs.readFileSync(new URL('./PermissionHandoffPanel.jsx', import.meta.url), 'utf8');
    // No permanent per-mount suppression: the attempt set is released when the
    // matching script arrives.
    assert.doesNotMatch(source, /autoAttemptedKeysRef/);
    assert.match(source, /if \(!shouldAutoGenerate\(\{ generateState, generationKey, attemptedKeys: attemptedKeysRef\.current \}\)\) return;/);
    assert.match(source, /if \(script\) releaseAttempt\(generationKey\);/);
    // The Generate control records its attempt before it requests the script, so
    // the effect cannot fire a second request for the same click.
    assert.match(source, /recordAttempt\(generationKey\);\s*\n\s*onLoadScript\?\.\(\);/);
    // The visibility decision the export controls render from also gates
    // auto-generation, so a report with no renderable control is never requested.
    assert.match(source, /canExport: showExportControls/);
});

test('non-actionable advisory entries render as informational without a script download expectation', () => {
    const html = renderToStaticMarkup(
        <PermissionHandoffPanel
            report={{
                status: 'ready',
                sufficient: true,
                adminOperations: [],
                blockedOperations: [],
                advisory_operations: [{
                    id: 'gateway.crds',
                    title: 'Gateway API CRDs',
                    executor: 'admin',
                    advisory_reason: 'version-unverified-no-admin-action',
                    admin_actionable: false,
                    missing: [],
                }],
            }}
            autoGenerate
            onLoadScript={() => {}}
            onRecheck={() => {}}
        />,
    );
    assert.doesNotMatch(html, /Optional prerequisite upgrades/);
    assert.match(html, /Gateway API CRDs/);
    assert.match(html, /Informational/);
    assert.match(html, /No administrator action is required for these checks/);
    // The per-row explanation is gone; a non-actionable advisory offers no
    // inclusion toggle, so its note never appears.
    assert.doesNotMatch(html, /Skipping these upgrades does not block execution\./);
    assert.equal((html.match(RECHECK_BUTTON_RE) || []).length, 0, 'a passed check offers no Re-check');
    assert.doesNotMatch(html, /Generate script/);
    assert.doesNotMatch(html, /Download/);
    assert.doesNotMatch(html, /Generating script/);
    assert.doesNotMatch(html, /Include these upgrades in the administrator script/);
    assert.doesNotMatch(html, /data-advisory-inclusion/);
    assert.doesNotMatch(html, /Awaiting Orchestration administrator/);
    assert.doesNotMatch(html, /text-(?:amber|orange)-|bg-(?:amber|orange)-|border-(?:amber|orange)-/);
    // No export control renders, so there is nothing to auto-generate: the
    // helper reports 'none' for the visibility decision the controls use, which
    // is also what keeps a generation failure alert out of this panel.
    assert.doesNotMatch(html, /role="alert"/);
    assert.doesNotMatch(html, /Could not generate/);
    const visibilityState = autoGenerateState({
        exportAction: 'generate',
        autoGenerate: true,
        error: '',
        loadingScript: false,
        busy: false,
        attempted: false,
        canExport: false,
    });
    assert.equal(visibilityState, 'none');
    assert.equal(shouldAutoGenerate({
        generateState: visibilityState,
        generationKey: autoGenerateKey({ includeAdvisory: true }),
        attemptedKeys: new Set(),
    }), false);

    const mixedActionabilityHtml = renderToStaticMarkup(
        <PermissionHandoffPanel
            report={{
                status: 'ready',
                sufficient: true,
                adminOperations: [],
                blockedOperations: [],
                advisoryOperations: [
                    {
                        id: 'gateway.crds',
                        title: 'Gateway API CRDs',
                        executor: 'admin',
                        advisoryReason: 'version-unverified',
                        adminActionable: true,
                    },
                    {
                        id: 'lws',
                        title: 'LeaderWorkerSet controller',
                        executor: 'admin',
                        advisoryReason: 'version-unverified-no-admin-action',
                        adminActionable: false,
                    },
                ],
            }}
            onLoadScript={() => {}}
            onRecheck={() => {}}
        />,
    );
    assert.match(mixedActionabilityHtml, /Gateway API CRDs/);
    assert.match(mixedActionabilityHtml, /LeaderWorkerSet controller/);
    assert.match(mixedActionabilityHtml, /Informational/);
    assert.match(mixedActionabilityHtml, /Generate script/);
    assert.doesNotMatch(mixedActionabilityHtml, /text-(?:amber|orange)-|bg-(?:amber|orange)-|border-(?:amber|orange)-/);
});

test('a failed administrator step is reported per operation', () => {
    const html = renderToStaticMarkup(
        <PermissionHandoffPanel
            report={{ ...REPORT, status: 'admin_required' }}
            handoff={{
                status: 'failed',
                adminOperations: ['gateway.namespace', 'gateway.manifests'],
                remainingOperations: ['gateway.manifests'],
                marker: {
                    ...REPORT.marker,
                    status: 'failed',
                    operations: ['gateway.namespace'],
                    operationStates: {
                        'gateway.namespace': { state: 'done' },
                        'gateway.manifests': { state: 'failed', detail: 'command failed: kubectl apply' },
                    },
                },
            }}
            onRecheck={() => {}}
        />,
    );
    // No script is loaded, so the sentence must not tell the user to send one.
    assert.match(html, /Re-check to regenerate the Orchestration administrator script\./);
    assert.match(html, /aria-label="Failed"/);
    assert.match(html, /command failed: kubectl apply/);
    assert.match((html.match(RECHECK_BUTTON_RE) || [])[0], /bg-sky-500/);
});

test('every next-step state exposes Re-check only while an action needs refreshing', () => {
    const cases = [
        {
            name: 'blocked',
            rechecks: 1,
            accented: 1,
            props: {
                report: {
                    ...REPORT,
                    status: 'blocked',
                    blockedOperations: [{ id: 'cache.hf-secret', title: 'Write the HF token Secret' }],
                },
            },
        },
        {
            name: 'awaiting export',
            rechecks: 1,
            accented: 1,
            props: { report: REPORT, script: '#!/usr/bin/env bash', onLoadScript: () => {} },
        },
        {
            name: 'unconfirmed marker',
            rechecks: 1,
            accented: 1,
            props: {
                report: REPORT,
                handoff: {
                    status: 'unconfirmed',
                    adminOperations: ['gateway.namespace', 'gateway.manifests'],
                    remainingOperations: ['gateway.namespace', 'gateway.manifests'],
                    marker: { ...REPORT.marker, status: 'unconfirmed', verified: false },
                },
                script: 'script',
            },
        },
        {
            name: 'registered marker still asks for a refresh',
            rechecks: 1,
            accented: 1,
            props: {
                report: { ...REPORT, status: 'admin_required', marker: { ...REPORT.marker, status: 'complete', verified: true } },
                handoff: {
                    status: 'complete',
                    adminOperations: ['gateway.namespace', 'gateway.manifests'],
                    remainingOperations: [],
                    marker: { ...REPORT.marker, status: 'complete', verified: true },
                },
            },
        },
        {
            name: 'registered marker with token still asks for a refresh',
            rechecks: 1,
            accented: 0,
            props: {
                report: { ...REPORT, status: 'admin_required', marker: { ...REPORT.marker, status: 'complete', verified: true } },
                handoff: {
                    status: 'complete',
                    adminOperations: ['gateway.namespace', 'gateway.manifests'],
                    remainingOperations: [],
                    marker: { ...REPORT.marker, status: 'complete', verified: true },
                },
                hasToken: true,
            },
        },
        {
            name: 'ready user operations',
            rechecks: 0,
            accented: 0,
            sentence: /Permissions are ready for this plan\./,
            props: {
                report: {
                    ...REPORT,
                    status: 'ready',
                    sufficient: true,
                    adminOperations: [],
                    userOperations: [{ id: 'storage.pvc', title: 'Create the storage claim' }],
                    blockedOperations: [],
                },
            },
        },
        {
            name: 'no operations',
            rechecks: 0,
            accented: 0,
            sentence: /No operations required\./,
            props: {
                report: {
                    status: 'ready',
                    sufficient: true,
                    adminOperations: [],
                    blockedOperations: [],
                    userOperations: [],
                },
            },
        },
        {
            name: 'advisory only',
            rechecks: 0,
            accented: 1,
            sentence: /Optional: download the upgrade script and have an Orchestration administrator run it\./,
            props: {
                report: {
                    status: 'ready',
                    sufficient: true,
                    adminOperations: [],
                    blockedOperations: [],
                    advisoryOperations: [{
                        id: 'gateway.crds',
                        title: 'Upgrade Gateway API CRDs',
                        executor: 'admin',
                        advisoryReason: 'version-unverified',
                        adminActionable: true,
                    }],
                },
                script: 'script',
            },
        },
    ];
    for (const { name, props, accented, rechecks: expected, sentence } of cases) {
        const html = renderToStaticMarkup(
            <PermissionHandoffPanel {...props} onRecheck={() => {}} />,
        );
        const rechecks = html.match(RECHECK_BUTTON_RE) || [];
        const downloads = html.match(DOWNLOAD_BUTTON_RE) || [];
        assert.equal(rechecks.length, expected, `${name}: expected ${expected} Re-check action(s)`);
        const saturated = rechecks.filter((button) => /bg-sky-500/.test(button)).length
            + downloads.filter((button) => /bg-sky-500/.test(button)).length;
        assert.equal(saturated, accented, `${name}: expected ${accented} saturated control(s)`);
        if (sentence) assert.match(html, sentence, `${name}: the state must still describe itself in text`);
    }
});

test('the next-step sentence precedes the operation details block', () => {
    const html = renderToStaticMarkup(
        <PermissionHandoffPanel report={REPORT} script="script" onRecheck={() => {}} />,
    );
    const sentence = html.indexOf('Send the script to an Orchestration administrator');
    const details = html.indexOf('View operation details');
    const firstRow = html.indexOf('Create the gateway namespace');
    assert.ok(sentence >= 0, 'expected the next-step sentence');
    assert.ok(sentence < details, 'expected the sentence before the details summary');
    assert.ok(details < firstRow, 'expected the details summary before the operation rows');
});

test('monitoring endpoints stay visible while the operation details are collapsed', () => {
    const html = renderToStaticMarkup(
        <PermissionHandoffPanel
            report={REPORT}
            handoff={{
                status: 'complete',
                adminOperations: ['gateway.namespace', 'gateway.manifests'],
                remainingOperations: [],
                marker: { ...REPORT.marker, status: 'complete', verified: true },
                monitoring: {
                    prometheusUrl: 'http://10.0.0.5:30900',
                    prometheusNodePort: 30900,
                    checked: true,
                    healthy: true,
                },
            }}
            hasToken
            onRecheck={() => {}}
        />,
    );
    // A verified handoff with a token keeps the details block closed.
    assert.doesNotMatch(html, /<details[^>]*\sopen/);
    assert.match(html, /Monitoring endpoints/);
    assert.ok(html.indexOf('Monitoring endpoints') < html.indexOf('View operation details'));
});

// The delete-cluster dialog body lives in OptimizationClusterOverview.jsx; it is
// rendered here because this file is the existing home of the dialog's handoff half.
const NO_OPTIONS = { cleanDeployments: false, deleteLensNamespace: false, deleteGatewayNamespace: false, deleteCrds: false };
const DELETE_DIALOG_BASE = {
    clusterName: 'prod', deleteOptions: NO_OPTIONS, onToggleOption: () => {}, deleting: false,
    deletePreview: null, deletePreviewLoading: false, deletePreviewError: '', deleteError: '',
    deleteLensNamespaceName: 'lens-system', deleteGatewayNamespaceName: 'envoy-gateway-system',
    showDeleteGatewayNamespace: true,
};
const EMPTY_DELETE_PREVIEW = {
    operations: [], notDeleted: [], crdsNotDeleted: [], crds: [], deployments: [], deploymentNamespaces: [],
    modelServices: [], warnings: [],
};
const FULL_DELETE_PREVIEW = {
    deployments: [
        { executionId: 'exec-a', namespace: 'pool-a', displayName: 'run-a', modelServices: ['Service One'] },
        { executionId: 'exec-b', namespace: 'pool-b', displayName: 'run-b', modelServices: [] },
    ],
    deploymentNamespaces: ['pool-a', 'pool-b'],
    operations: [
        { id: 'gateway.namespace', title: 'Delete gateway namespace', namespace: 'lens-gw-1', name: 'lens-gw-1' },
        { id: 'hf-secret.secret', title: 'Delete HF token secret', namespace: 'lens-edit', name: 'hf-token-1' },
    ],
    notDeleted: [{ name: 'monitoring', component: 'Monitoring', reason: 'Lens has no ownership evidence for Monitoring; it is not deleted' }],
    crdsNotDeleted: [{ name: 'inferencepools.inference.networking.k8s.io', component: 'Gateway API', reason: 'Lens has no creation record for this CRD' }],
    crds: [],
    modelServices: [
        { id: 'svc-1', name: 'Service One', members: [{ id: 'm1', executionId: 'exec-a', namespace: 'pool-a' }] },
        { id: 'svc-2', name: 'Service Two', members: [{ id: 'm2', executionId: 'exec-b', namespace: 'pool-b' }, { id: 'm3', executionId: 'exec-c', namespace: 'pool-c' }] },
    ],
    warnings: [],
};

test('delete dialog defaults to no cleanup selected and states the record removal', () => {
    const html = renderToStaticMarkup(<ClusterDeleteDialogBody {...DELETE_DIALOG_BASE} />);
    assert.match(html, /none selected/);
    assert.match(html, /Kubernetes cleanup/);
    assert.match(html, /are removed permanently/);
    assert.match(html, /deleted only where you select them/);
    assert.doesNotMatch(html, /checked=""/);
});

test('an empty delete preview hides the Preview disclosure and the model-service section', () => {
    const html = renderToStaticMarkup(
        <ClusterDeleteDialogBody {...DELETE_DIALOG_BASE} deletePreview={EMPTY_DELETE_PREVIEW} />,
    );
    assert.doesNotMatch(html, /Preview/);
    assert.match(html, /No deployments on this cluster/);
    assert.doesNotMatch(html, /Model services affected/);
});

test('delete dialog lists each fact once: one Kept list and one empty-model-service sentence', () => {
    const html = renderToStaticMarkup(
        <ClusterDeleteDialogBody
            {...DELETE_DIALOG_BASE}
            deleteOptions={{ ...NO_OPTIONS, cleanDeployments: true }}
            deletePreview={FULL_DELETE_PREVIEW}
        />,
    );
    // keptEntries = 1 notDeleted + 1 crdsNotDeleted = 2 kept; operations = 2 to delete.
    assert.match(html, /2 to delete · 2 kept/);
    assert.equal((html.match(/>Kept<\/h3>/g) || []).length, 1);
    assert.doesNotMatch(html, /The model services stay\. Any left without providers remain as empty model services\./);
    assert.equal((html.match(/any left without providers remain empty/g) || []).length, 1);
});

test('delete dialog states kept namespaces instead of hiding them in prose', () => {
    const lensHtml = renderToStaticMarkup(
        <ClusterDeleteDialogBody
            {...DELETE_DIALOG_BASE}
            deleteOptions={{ ...NO_OPTIONS, deleteLensNamespace: true }}
            deletePreview={{ ...EMPTY_DELETE_PREVIEW, warnings: [{ code: 'lens_namespace_preexisting', message: 'm' }] }}
        />,
    );
    assert.match(lensHtml, /lens-system<\/span> will be kept; Lens-owned/);

    const gatewayHtml = renderToStaticMarkup(
        <ClusterDeleteDialogBody
            {...DELETE_DIALOG_BASE}
            deleteOptions={{ ...NO_OPTIONS, deleteGatewayNamespace: true }}
            deletePreview={{ ...EMPTY_DELETE_PREVIEW, warnings: [{ code: 'gateway_namespace_protected', message: 'm' }] }}
        />,
    );
    assert.match(gatewayHtml, /envoy-gateway-system<\/span> will be kept/);
});

test('delete dialog hides the Gateway option when the namespaces are shared', () => {
    const html = renderToStaticMarkup(
        <ClusterDeleteDialogBody
            {...DELETE_DIALOG_BASE}
            showDeleteGatewayNamespace={false}
            deleteOptions={{ ...NO_OPTIONS, cleanDeployments: true }}
        />,
    );
    assert.doesNotMatch(html, /Delete Gateway namespace resources/);
    assert.match(html, /1 of 3 selected/);
});

test('delete dialog reports CRD ownership state instead of listing CRDs twice', () => {
    const noneHtml = renderToStaticMarkup(
        <ClusterDeleteDialogBody
            {...DELETE_DIALOG_BASE}
            deleteOptions={{ ...NO_OPTIONS, deleteCrds: true }}
            deletePreview={EMPTY_DELETE_PREVIEW}
        />,
    );
    assert.match(noneHtml, /No CRDs are provably Lens-installed/);

    const loadingHtml = renderToStaticMarkup(
        <ClusterDeleteDialogBody
            {...DELETE_DIALOG_BASE}
            deleteOptions={{ ...NO_OPTIONS, deleteCrds: true }}
            deletePreviewLoading
        />,
    );
    assert.match(loadingHtml, /Checking CRD ownership…/);
});

test('delete dialog keeps every warning message verbatim behind a counted, focusable affordance', () => {
    const first = 'Keeping deployments while deleting the Lens namespace removes their shared Gateway.';
    const second = 'The Gateway namespace was not created by Lens, so it will be kept.';
    const html = renderToStaticMarkup(
        <ClusterDeleteDialogBody
            {...DELETE_DIALOG_BASE}
            deletePreview={{
                ...EMPTY_DELETE_PREVIEW,
                warnings: [
                    { code: 'deployments_kept_lens_namespace', message: first },
                    { code: 'gateway_namespace_preexisting', message: second },
                ],
            }}
        />,
    );
    // The affordance is visible, labelled and focusable; the old panel is gone.
    assert.match(html, /<button[^>]*type="button"[^>]*aria-label="2 risk warnings"[^>]*aria-describedby="/);
    assert.match(html, />2 risk warnings</);
    assert.match(html, /role="tooltip"/);
    assert.doesNotMatch(html, /Risk warnings \(\d\)/);
    // Every backend message is still rendered verbatim (inside the tooltip body).
    assert.match(html, new RegExp(first.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')));
    assert.match(html, new RegExp(second.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')));
});

test('delete dialog counts a single warning without an affordance when there are none', () => {
    const one = renderToStaticMarkup(
        <ClusterDeleteDialogBody
            {...DELETE_DIALOG_BASE}
            deletePreview={{ ...EMPTY_DELETE_PREVIEW, warnings: [{ code: 'deployments_kept', message: 'm' }] }}
        />,
    );
    assert.match(one, /aria-label="1 risk warning"/);
    assert.doesNotMatch(one, /1 risk warnings/);

    const none = renderToStaticMarkup(
        <ClusterDeleteDialogBody {...DELETE_DIALOG_BASE} deletePreview={EMPTY_DELETE_PREVIEW} />,
    );
    assert.doesNotMatch(none, /risk warning/i);
});

test('delete dialog states the model-service consequence even when the warning is present', () => {
    const html = renderToStaticMarkup(
        <ClusterDeleteDialogBody
            {...DELETE_DIALOG_BASE}
            deletePreview={{
                ...FULL_DELETE_PREVIEW,
                warnings: [{ code: 'model_services_lose_providers', message: 'Providers from this cluster will be removed from: Service One.' }],
            }}
        />,
    );
    assert.match(html, /2 model services keep running/);
    assert.match(html, /aria-label="1 risk warning"/);
});
