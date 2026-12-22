// Orchestration administrator operation handoff for the Create Cluster wizard and day-2
// recovery. The panel consumes OperationReport and AdminHandoffStatusResponse,
// shows only the Orchestration administrator operation script/marker, and never uploads a kubeconfig.
// With autoGenerate the panel fetches the script itself instead of asking for a click.
// See docs/design/cluster-permission-preflight-design.md sections 4.5/4.6/8.

import React, { useCallback, useEffect, useRef, useState } from 'react';
import {
    AlertTriangle,
    Check,
    CheckCircle2,
    ChevronRight,
    ClipboardCopy,
    Download,
    Info,
    RefreshCw,
    ShieldAlert,
    XCircle,
} from 'lucide-react';
import { Badge, Button, Checkbox, Panel, Spinner } from '../../../shared/ui';
import { FormError } from '../../../shared/ui/FormError';
import { cn } from '../../../shared/lib/cn';
import { PASTE_SAFE_SCRIPT_HINT, copyText, wrapScriptForClipboard } from '../../../shared/lib/clipboard';
import { downloadBlob } from '../../../shared/lib/download';
import {
    advisoryOperationActionable,
    blockingAdminEntries,
    blockingAdminOperations,
    blockingBlockedOperations,
    blockingUserOperations,
    isAdvisoryOperation,
    permissionNextStep,
    reportAdvisoryOperations,
} from './clusterWizardState';

// One icon per next-step tone; the panel renders it decoratively beside the
// single action sentence so every state has the same reading order.
const NEXT_STEP_ICONS = {
    danger: XCircle,
    warning: AlertTriangle,
    info: Info,
    success: CheckCircle2,
    neutral: Info,
};

const NEXT_STEP_ICON_TONES = {
    danger: 'text-rose-600 dark:text-rose-400',
    warning: 'text-orange-600 dark:text-amber-400',
    info: 'text-sky-600 dark:text-sky-400',
    success: 'text-emerald-600 dark:text-emerald-400',
    neutral: 'text-slate-500 dark:text-slate-400',
};

// Local warning tint: the shared Badge amber reads brown on the light card.
const WARNING_BADGE_CLASS = 'bg-orange-500/10 dark:bg-amber-500/20 text-orange-700 dark:text-amber-300 border-orange-500/30 dark:border-amber-500/40';

function ruleLabel(rule = {}) {
    const verb = rule.verb || 'use';
    const resource = rule.resource || rule.path || rule.nonResourceURL || 'resource';
    const group = rule.apiGroup || rule.group;
    const target = group ? `${resource}.${group}` : resource;
    const subresource = rule.subresource ? `/${rule.subresource}` : '';
    const scope = rule.namespace ? ` in ${rule.namespace}` : '';
    return `${verb} ${target}${subresource}${scope}`.trim();
}

function operationId(entry) {
    return typeof entry === 'string' ? entry : entry?.id;
}

function operationTitle(entry) {
    if (typeof entry === 'string') return entry;
    return entry?.title || entry?.id || 'Operation';
}

function MissingRules({ rules }) {
    if (!rules.length) return null;
    return (
        <ul className="mt-1.5 space-y-1" aria-label="Missing Kubernetes permissions">
            {rules.map((rule, index) => (
                <li key={`${rule.operationId || rule.resource || 'rule'}-${index}`} className="break-all font-mono text-[11px] text-theme-muted">
                    {ruleLabel(rule)}
                    {rule.reason ? (
                        <span className="mt-0.5 block font-sans text-[11px] leading-relaxed text-theme-muted">
                            {rule.reason}
                        </span>
                    ) : null}
                </li>
            ))}
        </ul>
    );
}

function OperationRow({ entry, done = false, tone, statusLabel, ariaLabel, rules, children }) {
    const id = operationId(entry);
    const title = operationTitle(entry);
    const resolvedTone = tone || (done ? 'success' : 'danger');
    const Icon = resolvedTone === 'success'
        ? CheckCircle2
        : resolvedTone === 'warning'
            ? AlertTriangle
            : resolvedTone === 'neutral'
                ? Info
                : XCircle;
    return (
        <li className={cn(
            'border-l-2 pl-3',
            resolvedTone === 'success'
                ? 'border-emerald-500/70'
                : resolvedTone === 'warning'
                    ? 'border-orange-500/80'
                    : resolvedTone === 'neutral'
                        ? 'border-slate-400/70 dark:border-slate-500'
                        : 'border-rose-500/80',
        )}>
            <details className="group/handoff-op">
                <summary
                    title="Expand for details"
                    className="-ml-3 flex cursor-pointer list-none items-start gap-2 py-1 pl-3 pr-1 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-sky-500/60 [&::-webkit-details-marker]:hidden"
                >
                    <Icon
                        size={14}
                        role="img"
                        aria-label={ariaLabel}
                        className={cn(
                            'mt-0.5 shrink-0',
                            resolvedTone === 'success'
                                ? 'text-emerald-600 dark:text-emerald-400'
                                : resolvedTone === 'warning'
                                    ? 'text-orange-600 dark:text-amber-400'
                                    : resolvedTone === 'neutral'
                                        ? 'text-slate-500 dark:text-slate-400'
                                        : 'text-rose-600 dark:text-rose-400',
                        )}
                    />
                    <span className="min-w-0 flex-1">
                        <span className="block text-xs font-medium text-theme-text">{title}</span>
                        <span className="block break-all font-mono text-[11px] text-theme-muted">{id}</span>
                    </span>
                    <span className={cn(
                        'shrink-0 text-[11px] font-medium',
                        resolvedTone === 'success'
                            ? 'text-emerald-700 dark:text-emerald-300'
                            : resolvedTone === 'warning'
                                ? 'text-orange-700 dark:text-amber-300'
                                : resolvedTone === 'neutral'
                                    ? 'text-theme-muted'
                                    : 'text-rose-700 dark:text-rose-300',
                    )}>
                        {statusLabel}
                    </span>
                    <ChevronRight
                        size={13}
                        aria-hidden="true"
                        className="mt-0.5 shrink-0 text-theme-muted transition-transform motion-reduce:transition-none group-open/handoff-op:rotate-90"
                    />
                </summary>
                <div className="pb-2">
                    <MissingRules rules={rules} />
                    {children}
                </div>
            </details>
        </li>
    );
}

// The details summary compresses the panel's state into one tile per fact: a
// tone icon (shape + colour, same vocabulary as the next-step sentence) and the
// exact numbers as text. Each tile is a bordered box so a 1-5 item summary
// reads as a band of counts instead of a wall of lines; the grid columns come
// from the available width, not the viewport. Every cue is decorative and the
// text carries the meaning, so no second live region and no extra labels are
// introduced.
function SummaryStateIcon({ tone }) {
    const Icon = NEXT_STEP_ICONS[tone] || Info;
    return (
        <Icon
            size={12}
            aria-hidden="true"
            className={cn('mt-0.5 shrink-0', NEXT_STEP_ICON_TONES[tone] || NEXT_STEP_ICON_TONES.neutral)}
        />
    );
}

function useScriptActions({ script, filename, defaultFilename, onDownloadScript, onCopyScript }) {
    const [copied, setCopied] = useState(false);
    const [localError, setLocalError] = useState('');

    const downloadScript = () => {
        try {
            setLocalError('');
            if (onDownloadScript) onDownloadScript(script, filename);
            else downloadBlob(new Blob([script], { type: 'text/x-shellscript' }), filename || defaultFilename);
        } catch {
            setLocalError('Could not download the script. Copy it instead.');
        }
    };

    const copyScript = async () => {
        setLocalError('');
        try {
            const pasteSafe = wrapScriptForClipboard(script);
            if (onCopyScript) await onCopyScript(pasteSafe);
            else await copyText(pasteSafe);
            setCopied(true);
            setTimeout(() => setCopied(false), 1500);
        } catch {
            setLocalError('Could not copy the script. Download it instead.');
        }
    };

    return { copied, localError, downloadScript, copyScript };
}

/**
 * Identity of one auto-generation attempt. The server renders both the plan and
 * the advisory-inclusion flag into the script, so a change to either makes the
 * held copy wrong rather than merely outdated.
 */
// eslint-disable-next-line react-refresh/only-export-components
export function autoGenerateKey({ planHash, includeAdvisory }) {
    return `${planHash || ''}:${includeAdvisory ? 'with-advisory' : 'without-advisory'}`;
}

/**
 * Which export control the row shows. 'none' has no export path for this report,
 * 'manual' is a caller that did not opt into auto-generation, 'retry' is a key
 * whose request already ran without producing a script (or a reported error),
 * 'running' is a request in flight or the effect about to start one, and
 * 'waiting' leaves the row to the shared Working span while another operation
 * owns the panel. `canExport` is the same visibility decision the export controls
 * render from, so a report with no renderable control also gets 'none' and never
 * requests a script.
 */
// eslint-disable-next-line react-refresh/only-export-components
export function autoGenerateState({
    exportAction,
    autoGenerate,
    error,
    loadingScript,
    busy,
    attempted,
    canExport = true,
}) {
    if (exportAction !== 'generate') return 'none';
    if (!canExport) return 'none';
    if (!autoGenerate) return 'manual';
    // An attempted key never reports 'running' again once its request is over,
    // so the row cannot sit on the spinner without a control: it offers the
    // Generate button instead.
    if (!loadingScript && (Boolean(error) || Boolean(attempted))) return 'retry';
    if (loadingScript || !busy) return 'running';
    return 'waiting';
}

/**
 * Whether the effect should request the script for the current key. Exactly one
 * automatic request per key: the panel records the attempt before requesting it
 * and releases it only when a script for that key arrives, so a failure cannot
 * loop, a click cannot race the effect, and a dropped script is fetched again.
 */
// eslint-disable-next-line react-refresh/only-export-components
export function shouldAutoGenerate({ generateState, generationKey, attemptedKeys }) {
    if (generateState !== 'running') return false;
    return !attemptedKeys.has(generationKey);
}

export function PermissionHandoffPanel({
    report,
    handoff,
    advisoryOperations: advisoryOperationsProp,
    advisoryOnly,
    autoGenerate = false,
    script = '',
    filename,
    includeAdvisory = true,
    instructions,
    loadingScript = false,
    warning,
    onLoadScript,
    onDownloadScript,
    onCopyScript,
    onRecheck,
    onEditSecretNamespace,
    onIncludeAdvisoryChange,
    busy = false,
    error,
    hasToken = false,
    canExecute,
}) {
    const { copied, localError, downloadScript, copyScript } = useScriptActions({
        script,
        filename,
        defaultFilename: 'lens-admin-operations.sh',
        onDownloadScript,
        onCopyScript,
    });

    const status = handoff?.status || report?.status || 'admin_required';
    const advisoryMap = new Map();
    for (const entry of [
        ...(Array.isArray(advisoryOperationsProp) ? advisoryOperationsProp : []),
        ...reportAdvisoryOperations(report),
    ]) {
        const id = operationId(entry);
        if (id) advisoryMap.set(id, entry);
        else advisoryMap.set(`__advisory_${advisoryMap.size}`, entry);
    }
    const advisoryOperations = [...advisoryMap.values()];
    const advisoryIds = new Set(advisoryOperations.map(operationId).filter(Boolean));
    const blockedOperations = blockingBlockedOperations(report);
    const blocked = status === 'blocked' || blockedOperations.length > 0;
    const reportAdminById = new Map(blockingAdminOperations(report).map((entry) => [operationId(entry), entry]));
    const handoffAdminOperations = blockingAdminEntries(handoff?.adminOperations)
        .filter((entry) => !isAdvisoryOperation(entry) && !advisoryIds.has(operationId(entry)));
    const adminOperations = handoffAdminOperations.length
        ? handoffAdminOperations.map((entry) => reportAdminById.get(operationId(entry)) || entry)
        : blockingAdminOperations(report);
    const userOperations = blockingUserOperations(report);
    const awaitingAdminOperations = userOperations.filter((entry) => entry?.awaitingAdmin);
    const readyUserOperations = userOperations.filter((entry) => !entry?.awaitingAdmin);
    const showAdmin = adminOperations.length > 0;
    const showAdvisory = advisoryOperations.length > 0;
    const actionableAdvisoryOperations = advisoryOperations.filter(advisoryOperationActionable);
    const hasActionableAdvisory = actionableAdvisoryOperations.length > 0;
    const derivedAdvisoryOnly = showAdvisory && !showAdmin && !blocked && blockedOperations.length === 0;
    const advisoryOnlyMode = advisoryOnly !== undefined ? Boolean(advisoryOnly) : derivedAdvisoryOnly;
    const hasHandoff = Boolean(handoff);
    const remaining = new Set((handoff?.remainingOperations || []).filter((id) => !advisoryIds.has(id)));
    const marker = handoff?.marker || report?.marker || {};
    const adminReady = hasHandoff && status === 'complete' && remaining.size === 0;
    const markerUnconfirmed = !adminReady && (marker.status === 'unconfirmed' || status === 'unconfirmed');
    const markerStale = !adminReady && (marker.status === 'stale' || status === 'stale');
    const markerPartial = hasHandoff && !adminReady && !markerUnconfirmed && !markerStale && (status === 'partial' || marker.status === 'partial');
    const markerFailed = hasHandoff && !adminReady && !markerUnconfirmed && !markerStale && !markerPartial && (status === 'failed' || marker.status === 'failed');
    const markerRunning = hasHandoff && !adminReady && !markerUnconfirmed && !markerStale && !markerPartial && !markerFailed && (status === 'in-progress' || marker.status === 'in-progress');
    const operationStates = !markerUnconfirmed && !markerStale && marker.operationStates && typeof marker.operationStates === 'object'
        ? marker.operationStates
        : {};
    const missing = Array.isArray(report?.missing) ? report.missing : [];
    const userGateOpen = adminReady && hasToken;
    const executeAllowed = canExecute === undefined ? (userGateOpen && !blocked) : Boolean(canExecute);
    const adminDoneCount = hasHandoff
        ? adminOperations.filter((entry) => !remaining.has(operationId(entry))).length
        : 0;
    const blockedHf = blockedOperations.find((entry) => operationId(entry) === 'cache.hf-secret');
    const blockedHfReason = blockedHf?.blockedReason || null;
    const blockedHfMissing = Array.isArray(blockedHf?.missing) ? blockedHf.missing : [];
    const blockedHfNamespace = blockedHf?.namespace
        || blockedHfMissing.find((rule) => rule?.resource === 'secrets' && rule?.namespace)?.namespace
        || blockedHfMissing.find((rule) => rule?.namespace)?.namespace
        || missing.find((rule) => rule?.operationId === 'cache.hf-secret' && rule?.resource === 'secrets' && rule?.namespace)?.namespace
        || missing.find((rule) => rule?.operationId === 'cache.hf-secret' && rule?.namespace)?.namespace
        || 'the target namespace';
    const planLensNamespace = report?.plan?.lensNamespace || report?.plan?.lens_namespace || '';
    const blockedHfInLensNamespace = Boolean(planLensNamespace) && blockedHfNamespace === planLensNamespace;
    const hasBlockedLens = blockedOperations.some((entry) => entry?.executor === 'lens');
    const hasDetailOperations = showAdmin || userOperations.length > 0 || blockedOperations.length > 0;
    const shouldExpandDetails = blocked || markerFailed;
    const [detailsOpen, setDetailsOpen] = useState(shouldExpandDetails);
    useEffect(() => {
        setDetailsOpen(shouldExpandDetails);
    }, [shouldExpandDetails]);
    const handleDetailsToggle = (event) => {
        if (event.target !== event.currentTarget) return;
        setDetailsOpen(event.currentTarget.open);
    };
    const handoffWarnings = adminReady && Array.isArray(handoff?.warnings)
        ? handoff.warnings.filter((item) => Boolean(item) && item !== warning)
        : [];
    const monitoring = handoff?.monitoring && typeof handoff.monitoring === 'object'
        ? handoff.monitoring
        : null;
    const monitoringPrometheusUrl = monitoring?.prometheusUrl ?? monitoring?.prometheus_url ?? null;
    const monitoringGrafanaUrl = monitoring?.grafanaUrl ?? monitoring?.grafana_url ?? null;
    const monitoringPrometheusNodePort = monitoring?.prometheusNodePort ?? monitoring?.prometheus_node_port ?? null;
    const monitoringGrafanaNodePort = monitoring?.grafanaNodePort ?? monitoring?.grafana_node_port ?? null;
    const monitoringHost = monitoring?.host ?? monitoring?.monitoringHost ?? null;
    const monitoringPrometheusService = monitoring?.prometheusService ?? monitoring?.prometheus_service ?? null;
    const monitoringGrafanaService = monitoring?.grafanaService ?? monitoring?.grafana_service ?? null;
    const serviceReferenceLabel = (service) => {
        if (!service || typeof service !== 'object' || !service.namespace || !service.service) return null;
        const port = service.port ? `:${service.port}` : '';
        return `Service ${service.namespace}/${service.service}${port} (port-forward)`;
    };
    const monitoringPrometheusServiceLabel = serviceReferenceLabel(monitoringPrometheusService);
    const monitoringGrafanaServiceLabel = serviceReferenceLabel(monitoringGrafanaService);
    const showMonitoringEndpoints = Boolean(
        monitoring
        && (
            monitoringPrometheusUrl
            || monitoringGrafanaUrl
            || monitoringPrometheusNodePort
            || monitoringGrafanaNodePort
            || monitoringPrometheusServiceLabel
            || monitoringGrafanaServiceLabel
            || monitoringHost
            || monitoring.checked
            || typeof monitoring.healthy === 'boolean'
        ),
    );
    const monitoringBadge = monitoring?.healthy === true
        ? { tone: 'success', label: 'Healthy' }
        : monitoring?.healthy === false
            ? { tone: 'warning', label: 'Unreachable' }
            : { tone: 'info', label: 'Discovered' };
    const rulesFor = (id) => missing.filter((rule) => !rule.operationId || rule.operationId === id);

    const detailSummaryRows = [];
    if (showAdmin) {
        const adminTotal = adminOperations.length;
        const row = { key: 'admin-steps', label: 'Administrator steps', value: String(adminTotal), tone: 'warning' };
        if (markerUnconfirmed) {
            row.value = `${adminTotal} unconfirmed`;
        } else if (adminReady) {
            row.value = `all ${adminTotal} done`;
            row.tone = 'success';
        } else if (hasHandoff) {
            row.value = `${adminDoneCount} of ${adminTotal} done`;
            row.tone = markerStale || markerFailed ? 'danger' : 'warning';
            row.srLabel = markerStale ? 'Stale.' : (markerFailed ? 'Failed.' : null);
        } else {
            row.srLabel = 'Not verified.';
        }
        detailSummaryRows.push(row);
    }
    if (blockedOperations.length > 0) {
        detailSummaryRows.push({
            key: 'blocked', label: 'Blocked', value: String(blockedOperations.length), tone: 'danger',
        });
    }
    if (awaitingAdminOperations.length > 0 && !adminReady) {
        detailSummaryRows.push({
            key: 'awaiting-admin', label: 'Waiting on the administrator', value: String(awaitingAdminOperations.length), tone: 'warning',
        });
    }
    if (showAdvisory) {
        detailSummaryRows.push({
            key: 'advisory', label: 'Optional checks', value: String(advisoryOperations.length), tone: 'neutral',
        });
    }
    if (userOperations.length > 0) {
        const userReady = userGateOpen || (!showAdmin && !blocked);
        detailSummaryRows.push({
            key: 'user-steps',
            label: 'Your steps',
            value: userReady ? `${userOperations.length} ready` : String(userOperations.length),
            tone: userReady ? 'success' : 'warning',
            srLabel: userReady ? null : 'Waiting for Orchestration administrator.',
        });
    }

    const advisoryScriptAvailable = showAdmin || includeAdvisory;
    const exportAction = script ? 'download' : (onLoadScript && advisoryScriptAvailable ? 'generate' : null);

    // One automatic request per (plan, inclusion choice). The attempt record is a
    // ref because the effect must see its own write immediately: StrictMode runs
    // the effect twice before any state update flushes. The state copy exists so
    // a key that was already asked for renders the Generate button instead of the
    // spinner.
    const generationKey = autoGenerateKey({ planHash: report?.planHash, includeAdvisory });
    const attemptedKeysRef = useRef(new Set());
    const [attemptedKeys, setAttemptedKeys] = useState(() => new Set());
    const recordAttempt = useCallback((key) => {
        if (attemptedKeysRef.current.has(key)) return;
        const next = new Set(attemptedKeysRef.current);
        next.add(key);
        attemptedKeysRef.current = next;
        setAttemptedKeys(next);
    }, []);
    // A script for the current key releases its attempt, so flipping the inclusion
    // choice back to an earlier value fetches again instead of stranding the row
    // on 'Generating script…'.
    const releaseAttempt = useCallback((key) => {
        if (!attemptedKeysRef.current.has(key)) return;
        const next = new Set(attemptedKeysRef.current);
        next.delete(key);
        attemptedKeysRef.current = next;
        setAttemptedKeys(next);
    }, []);

    // canExport never depends on generatingScript, so read the visibility
    // decision from the same builder the export controls render from. A report
    // whose controls cannot render (informational advisory checks, adminReady or
    // an open user gate) must not request a script just to fail in a panel that
    // says no administrator action is required.
    const nextStepInput = {
        blocked,
        blockedHf: Boolean(blockedHf),
        blockedHfReason,
        blockedHfInLensNamespace,
        blockedCount: blockedOperations.length,
        hasBlockedLens,
        hasHandoff,
        adminReady,
        markerUnconfirmed,
        markerStale,
        markerPartial,
        markerFailed,
        markerRunning,
        hasToken: Boolean(hasToken),
        userGateOpen,
        executeAllowed,
        hasScript: Boolean(script),
        canLoadScript: Boolean(onLoadScript),
        hasAdminOps: showAdmin,
        hasAdvisoryOps: showAdvisory,
        hasActionableAdvisory,
        includeAdvisory,
        adminDoneCount,
        adminTotal: adminOperations.length,
        userOperationCount: userOperations.length,
        hfNamespace: blockedHfNamespace,
        advisoryOnlyMode,
        exportAction,
        instructions,
    };
    const showExportControls = permissionNextStep({ ...nextStepInput, generatingScript: false }).canExport
        && exportAction !== null;

    const generateState = autoGenerateState({
        exportAction,
        autoGenerate,
        error,
        loadingScript,
        busy,
        attempted: attemptedKeys.has(generationKey),
        canExport: showExportControls,
    });

    const loadScriptRef = useRef(onLoadScript);
    // Kept current through an effect: refs must not be written during render.
    useEffect(() => {
        loadScriptRef.current = onLoadScript;
    }, [onLoadScript]);
    useEffect(() => {
        if (!loadScriptRef.current) return;
        if (!shouldAutoGenerate({ generateState, generationKey, attemptedKeys: attemptedKeysRef.current })) return;
        // Recorded before the request so neither a click nor the StrictMode
        // remount can start it twice, and a failure cannot loop; the panel offers
        // the Generate button instead.
        recordAttempt(generationKey);
        loadScriptRef.current();
    }, [generateState, generationKey, recordAttempt]);
    useEffect(() => {
        if (script) releaseAttempt(generationKey);
    }, [script, generationKey, releaseAttempt]);

    // Every control that asks for the script goes through here: the attempt is
    // recorded before the request flips the row to 'running', so the effect above
    // cannot fire a second request for the same click.
    const requestScript = () => {
        recordAttempt(generationKey);
        onLoadScript?.();
    };

    const nextStep = permissionNextStep({
        ...nextStepInput,
        generatingScript: generateState === 'running',
    });

    const showDownload = showExportControls && exportAction === 'download';
    const showGenerateAction = showExportControls && ['manual', 'retry'].includes(generateState);
    const showCopy = showExportControls && nextStep.secondary.includes('copy');
    const showChangeNamespace = nextStep.secondary.includes('edit-namespace') && Boolean(onEditSecretNamespace);
    const showActionRow = showDownload || showGenerateAction || showCopy || showChangeNamespace || nextStep.showRecheck;
    const showGeneratingScript = showExportControls && generateState === 'running';
    const showWorking = busy && !loadingScript;
    const showStatusLines = showGeneratingScript || showWorking;

    return (
        <Panel
            padding="sm"
            data-permission-handoff=""
            className={cn(
                'border-l-4 shadow-none',
                advisoryOnlyMode
                    ? 'border-l-slate-400/70 dark:border-l-slate-500'
                    : blocked
                        ? 'border-l-rose-500'
                        : userGateOpen
                            ? 'border-l-emerald-500'
                            : 'border-l-orange-500',
            )}
        >
            <div className="space-y-4">
                <section aria-label="Next step" className="flex flex-col gap-3">
                    <p role="status" aria-live="polite" className="min-w-0 text-sm leading-relaxed text-theme-text [overflow-wrap:anywhere]">
                        {nextStep.sentence}
                    </p>
                    {warning && <p className="break-words text-sm text-orange-700 [overflow-wrap:anywhere]">{warning}</p>}
                    {handoffWarnings.map((item, index) => (
                        <p key={`${index}-${item}`} className="break-words text-sm text-orange-700 [overflow-wrap:anywhere]">{item}</p>
                    ))}
                    {showActionRow && (
                        <div className="flex flex-wrap items-center gap-2">
                            {showDownload && (
                                <Button variant={nextStep.emphasis === 'export' ? 'sky' : 'outline'} size="sm" className="min-w-[8.5rem]" onClick={downloadScript} disabled={busy}>
                                    <Download size={13} aria-hidden="true" /> Download
                                </Button>
                            )}
                            {showGenerateAction && (
                                <Button
                                    variant={nextStep.emphasis === 'export' ? 'sky' : 'outline'}
                                    size="sm"
                                    className="min-w-[8.5rem]"
                                    onClick={requestScript}
                                    isLoading={busy && Boolean(onLoadScript)}
                                    disabled={!onLoadScript || busy}
                                >
                                    Generate script
                                </Button>
                            )}
                            {showCopy && (
                                <Button variant="outline" size="sm" className="min-w-[8.5rem]" onClick={copyScript} disabled={busy}>
                                    {copied
                                        ? <Check size={13} className="text-emerald-600 dark:text-emerald-400" aria-hidden="true" />
                                        : <ClipboardCopy size={13} aria-hidden="true" />}
                                    {copied ? 'Copied' : 'Copy'}
                                </Button>
                            )}
                            {showChangeNamespace && (
                                <Button variant="outline" size="sm" onClick={onEditSecretNamespace} disabled={busy}>
                                    Change secret namespace
                                </Button>
                            )}
                            {nextStep.showRecheck && (
                                <Button
                                    variant={nextStep.emphasis === 'recheck'
                                        ? 'sky'
                                        : (nextStep.emphasis === 'export' ? 'outline' : 'ghost')}
                                    size="sm"
                                    className="min-w-[8.5rem]"
                                    onClick={onRecheck}
                                    disabled={busy || !onRecheck || nextStep.primary === null}
                                >
                                    <RefreshCw size={13} aria-hidden="true" /> Re-check
                                </Button>
                            )}
                        </div>
                    )}
                    {showStatusLines && (
                        <div className="flex flex-col gap-1">
                            {showGeneratingScript && (
                                <span className="flex items-center gap-1.5 text-xs text-theme-muted">
                                    <Spinner size="xs" />Generating script…
                                </span>
                            )}
                            {showWorking && (
                                <span className="flex items-center gap-1.5 text-xs text-theme-muted">
                                    <Spinner size="xs" />Working…
                                </span>
                            )}
                        </div>
                    )}
                </section>

                <FormError message={error || localError} />

                {showAdvisory && (
                    <section aria-labelledby={advisoryOnlyMode ? undefined : 'handoff-advisory-heading'}>
                        {!advisoryOnlyMode && (
                            <h4 id="handoff-advisory-heading" className="mb-2 flex flex-wrap items-center gap-2 text-[13px] font-semibold text-theme-text">
                                Optional prerequisite upgrades
                            </h4>
                        )}
                        {hasActionableAdvisory && (
                            <div className="mb-2 flex min-w-0 flex-col gap-1">
                                <Checkbox
                                    id="handoff-advisory-include"
                                    className="accent-[var(--brand-accent)] focus-visible:ring-[var(--brand-accent)]/40"
                                    checked={includeAdvisory}
                                    onChange={(event) => onIncludeAdvisoryChange?.(event.target.checked)}
                                    disabled={busy || !onIncludeAdvisoryChange}
                                    label="Include these upgrades in the administrator script"
                                    aria-describedby="handoff-advisory-include-note"
                                    data-advisory-inclusion={includeAdvisory ? 'included' : 'excluded'}
                                />
                                <p id="handoff-advisory-include-note" className="pl-6 text-xs leading-relaxed text-theme-muted">
                                    Skipping these upgrades does not block execution.
                                </p>
                            </div>
                        )}
                        {!hasActionableAdvisory && (
                            <p className="mb-2 text-xs text-theme-muted">
                                No administrator action is required for these checks; they are informational only.
                            </p>
                        )}
                        <ul className="space-y-2">
                            {advisoryOperations.map((entry, index) => {
                                const id = operationId(entry);
                                const actionable = advisoryOperationActionable(entry);
                                return (
                                    <OperationRow
                                        key={`${id || index}-advisory`}
                                        entry={entry}
                                        done={false}
                                        tone="neutral"
                                        statusLabel={actionable ? 'Optional' : 'Informational'}
                                        ariaLabel={actionable ? 'Optional' : 'Informational'}
                                        rules={[
                                            ...(Array.isArray(entry?.missing) ? entry.missing : []),
                                            ...rulesFor(id),
                                        ]}
                                    />
                                );
                            })}
                        </ul>
                    </section>
                )}

                {showMonitoringEndpoints && (
                    <div className="flex flex-wrap items-center gap-x-3 gap-y-1 border-t border-theme-border pt-3 text-xs text-theme-muted">
                        <span className="font-medium text-theme-text">Monitoring endpoints</span>
                        <Badge
                            tone={monitoringBadge.tone}
                            size="xs"
                            className={monitoringBadge.tone === 'warning' ? WARNING_BADGE_CLASS : undefined}
                        >
                            {monitoringBadge.label}
                        </Badge>
                        <span>
                            Prometheus{' '}
                            <span className="break-all font-mono text-theme-text">
                                {monitoringPrometheusUrl
                                    || (monitoringPrometheusNodePort
                                        ? `NodePort ${monitoringPrometheusNodePort}`
                                        : monitoringPrometheusServiceLabel || 'Not reported')}
                            </span>
                        </span>
                        <span>
                            Grafana{' '}
                            <span className="break-all font-mono text-theme-text">
                                {monitoringGrafanaUrl
                                    || (monitoringGrafanaNodePort
                                        ? `NodePort ${monitoringGrafanaNodePort}`
                                        : monitoringGrafanaServiceLabel || 'Not reported')}
                            </span>
                        </span>
                        {monitoringHost && (
                            <span>
                                Host{' '}
                                <span className="break-all font-mono text-theme-text">{monitoringHost}</span>
                            </span>
                        )}
                    </div>
                )}

                {hasDetailOperations && (
                    <details
                        className="group/details border-t border-theme-border pt-4"
                        open={detailsOpen}
                        onToggle={handleDetailsToggle}
                    >
                        <summary className="flex cursor-pointer list-none items-center gap-2 py-1 text-xs font-semibold text-theme-text focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-sky-500/60 [&::-webkit-details-marker]:hidden">
                            View operation details
                            <ChevronRight
                                size={13}
                                aria-hidden="true"
                                className="shrink-0 transition-transform motion-reduce:transition-none group-open/details:rotate-90"
                            />
                        </summary>

                        {detailSummaryRows.length > 0 && (
                            <ul className="mt-2 grid grid-cols-[repeat(auto-fit,minmax(min(100%,15rem),1fr))] gap-2 text-xs text-theme-muted">
                                {detailSummaryRows.map((row) => (
                                    <li
                                        key={row.key}
                                        data-summary-row={row.key}
                                        className="flex min-w-0 items-start gap-2 rounded-lg border border-theme-border bg-theme-bg/60 px-3 py-2"
                                    >
                                        <SummaryStateIcon tone={row.tone} />
                                        <span className="min-w-0 flex-1">
                                            {row.label}: <span className="font-medium tabular-nums text-theme-text">{row.value}</span>
                                            {row.srLabel && <>{' '}<span className="sr-only">{row.srLabel}</span></>}
                                        </span>
                                    </li>
                                ))}
                            </ul>
                        )}

                        <div className="mt-3 space-y-4">
                            {showAdmin && (
                                <section className="space-y-3" aria-labelledby="handoff-admin-heading">
                                    <div className="mt-1 mb-2 flex flex-wrap items-baseline justify-between gap-2">
                                        <h4 id="handoff-admin-heading" className="text-[13px] font-semibold text-theme-text">Orchestration administrator steps</h4>
                                        <span className={cn(
                                            'text-[11px] font-medium',
                                            adminReady
                                                ? 'text-emerald-700 dark:text-emerald-300'
                                                : markerUnconfirmed
                                                    ? 'text-orange-700 dark:text-amber-300'
                                                    : 'text-rose-700 dark:text-rose-300',
                                        )}>
                                            {adminReady
                                                ? 'Verified'
                                                : markerUnconfirmed
                                                    ? 'Unconfirmed'
                                                    : markerStale
                                                        ? 'Stale'
                                                        : hasHandoff
                                                            ? 'Waiting for marker'
                                                            : 'Not verified'}
                                        </span>
                                    </div>

                                    <p className="text-xs leading-relaxed text-theme-muted">
                                        The script checks each component first and installs only what is missing; existing
                                        installations are reused.
                                    </p>

                                    <ul className="space-y-1">
                                        {adminOperations.map((entry, index) => {
                                            const id = operationId(entry);
                                            const waiting = !hasHandoff || remaining.has(id);
                                            const rowUnconfirmed = !adminReady && markerUnconfirmed;
                                            const stepState = operationStates[id];
                                            const stepFailed = !rowUnconfirmed && stepState?.state === 'failed';
                                            return (
                                                <OperationRow
                                                    key={`${id || index}-admin`}
                                                    entry={entry}
                                                    done={!rowUnconfirmed && !waiting && !stepFailed}
                                                    tone={rowUnconfirmed ? 'warning' : (stepFailed ? 'danger' : (!waiting ? 'success' : 'danger'))}
                                                    statusLabel={
                                                        rowUnconfirmed
                                                            ? 'Unconfirmed'
                                                            : stepFailed
                                                                ? 'Failed'
                                                                : !hasHandoff
                                                                    ? 'Not verified'
                                                                    : waiting
                                                                        ? 'Remaining'
                                                                        : 'Done'
                                                    }
                                                    ariaLabel={
                                                        rowUnconfirmed
                                                            ? 'Unconfirmed'
                                                            : stepFailed
                                                                ? 'Failed'
                                                                : !hasHandoff
                                                                    ? 'Needs attention'
                                                                    : waiting
                                                                        ? 'Remaining'
                                                                        : 'Done'
                                                    }
                                                    rules={[
                                                        ...(Array.isArray(entry?.missing) ? entry.missing : []),
                                                        ...rulesFor(id),
                                                    ]}
                                                >
                                                    <p className="text-xs leading-relaxed text-theme-muted">
                                                        {rowUnconfirmed
                                                            ? `Completion cannot be confirmed yet because your edit identity cannot read the marker ConfigMap in ${marker.namespace || 'default'}. Run the latest administrator script (it grants that exact ConfigMap), then Re-check.`
                                                            : stepFailed
                                                                ? (stepState?.detail || 'The administrator script reported this step failed. Rerun the script to retry it.')
                                                                : waiting
                                                                    ? 'Run the Orchestration administrator script, then click Re-check to verify completion.'
                                                                    : 'Completed by the Orchestration administrator.'}
                                                    </p>
                                                </OperationRow>
                                            );
                                        })}
                                    </ul>
                                </section>
                            )}

                            {(userOperations.length > 0 || blockedOperations.length > 0) && (
                                <section className="space-y-3" aria-labelledby="handoff-user-heading">
                                    <div className="mt-1 mb-2 flex flex-wrap items-baseline justify-between gap-2">
                                        <h4 id="handoff-user-heading" className="text-[13px] font-semibold text-theme-text">Your operations</h4>
                                        <span className={cn(
                                            'text-[11px] font-medium',
                                            blocked
                                                ? 'text-rose-700 dark:text-rose-300'
                                                : userGateOpen || !showAdmin
                                                    ? 'text-emerald-700 dark:text-emerald-300'
                                                    : 'text-orange-700 dark:text-amber-300',
                                        )}>
                                            {blocked
                                                ? 'Blocked'
                                                : userGateOpen || !showAdmin
                                                    ? 'Ready'
                                                    : adminReady
                                                        ? 'Waiting for verification'
                                                        : 'Waiting for Orchestration administrator'}
                                        </span>
                                    </div>

                                    <ul className="space-y-1">
                                        {blockedOperations.map((entry, index) => {
                                            const id = operationId(entry);
                                            return (
                                                <OperationRow
                                                    key={`${id || index}-blocked`}
                                                    entry={entry}
                                                    done={false}
                                                    statusLabel="Blocked"
                                                    ariaLabel="Blocked"
                                                    rules={rulesFor(id)}
                                                >
                                                    <p className="text-xs leading-relaxed text-theme-muted">
                                                        {entry?.executor === 'lens'
                                                            ? 'Lens runs this operation with your kubeconfig during Complete. Grant the required access (or adjust the plan), then re-check. It cannot be run in the Orchestration administrator script.'
                                                            : 'Fix this user-owned access, then re-check. Do not send it to an Orchestration administrator.'}
                                                    </p>
                                                </OperationRow>
                                            );
                                        })}
                                        {awaitingAdminOperations.map((entry, index) => {
                                            const id = operationId(entry);
                                            return (
                                                <OperationRow
                                                    key={`${id || index}-awaiting-admin`}
                                                    entry={entry}
                                                    done={false}
                                                    tone="warning"
                                                    statusLabel={adminReady ? 'Re-check required' : 'After administrator'}
                                                    ariaLabel="Waiting for administrator"
                                                    rules={rulesFor(id)}
                                                >
                                                    <p className="text-xs leading-relaxed text-theme-muted">
                                                        {adminReady
                                                            ? 'The administrator marker is verified. Click Re-check so Lens can confirm this grant before running the operation.'
                                                            : 'Lens runs this with your edit identity after the Orchestration administrator script grants access. Run the script, then click Re-check.'}
                                                    </p>
                                                </OperationRow>
                                            );
                                        })}
                                        {readyUserOperations.map((entry, index) => {
                                            const id = operationId(entry);
                                            return (
                                                <OperationRow
                                                    key={`${id || index}-user`}
                                                    entry={entry}
                                                    done
                                                    statusLabel="Ready"
                                                    ariaLabel="Ready"
                                                    rules={rulesFor(id)}
                                                >
                                                    <p className="text-xs leading-relaxed text-theme-muted">
                                                        Your edit identity can run this operation.
                                                    </p>
                                                </OperationRow>
                                            );
                                        })}
                                    </ul>
                                </section>
                            )}
                        </div>
                    </details>
                )}
            </div>

        </Panel>
    );
}

function cleanupStatusMeta(unreachable, markerStatus) {
    if (unreachable) return { badge: 'Unreachable', tone: 'danger' };
    switch (markerStatus) {
        case 'unconfirmed':
            return { badge: 'Unconfirmed', tone: 'warning' };
        case 'stale':
            return { badge: 'Stale', tone: 'danger' };
        case 'partial':
            return { badge: 'Partial', tone: 'warning' };
        case 'still_present':
            return { badge: 'Still present', tone: 'warning' };
        default:
            return { badge: 'Awaiting Orchestration administrator', tone: 'warning' };
    }
}

function cleanupTargetLabel(entry = {}) {
    const kind = entry.kind || 'resource';
    const target = entry.namespace ? `${entry.namespace}/${entry.name}` : entry.name;
    return target ? `${kind}: ${target}` : kind;
}

export function CleanupHandoffPanel({
    handoff,
    confirmed = false,
    onConfirmChange,
    onConfirmDelete,
    onDownloadScript,
    onCopyScript,
    busy = false,
    error = '',
}) {
    const script = typeof handoff?.script === 'string' ? handoff.script : '';
    const filename = handoff?.scriptFilename || 'lens-admin-cleanup.sh';
    const { copied, localError, downloadScript, copyScript } = useScriptActions({
        script,
        filename,
        defaultFilename: 'lens-admin-cleanup.sh',
        onDownloadScript,
        onCopyScript,
    });

    const marker = handoff?.marker || {};
    const unreachable = Boolean(handoff?.unreachable);
    const confirmRequired = Boolean(handoff?.confirmRequired || unreachable);
    const canVerifyMarker = Boolean(handoff?.canVerifyMarker);
    const markerStatus = marker.status || (!unreachable && confirmRequired && !canVerifyMarker ? 'unconfirmed' : 'missing');
    const operations = Array.isArray(handoff?.operations) ? handoff.operations : [];
    const completedOperations = Array.isArray(handoff?.completedOperations) ? handoff.completedOperations : [];
    const warnings = Array.isArray(handoff?.warnings) ? handoff.warnings : [];
    const statusMeta = cleanupStatusMeta(unreachable, markerStatus);
    const isDanger = unreachable || markerStatus === 'stale';
    const detailParts = [`${operations.length} remaining`];
    if (completedOperations.length > 0) detailParts.push(`${completedOperations.length} cleaned`);
    const detailSummaryLabel = detailParts.join(' · ');
    const [detailsOpen, setDetailsOpen] = useState(true);
    const handleDetailsToggle = (event) => {
        if (event.target !== event.currentTarget) return;
        setDetailsOpen(event.currentTarget.open);
    };

    return (
        <Panel
            padding="sm"
            tone="soft"
            data-permission-handoff=""
            className={cn(
                'border-l-4 shadow-none',
                isDanger ? 'border-l-rose-500' : 'border-l-orange-500',
            )}
            title={(
                <span className="flex items-center gap-2">
                    <ShieldAlert
                        size={15}
                        className={cn(
                            isDanger
                                ? 'text-rose-600 dark:text-rose-400'
                                : 'text-orange-600 dark:text-amber-400',
                        )}
                        aria-hidden="true"
                    />
                    {unreachable ? 'Cluster unreachable during cleanup' : 'Orchestration administrator cleanup required'}
                </span>
            )}
            actions={(
                <Badge
                    tone={statusMeta.tone}
                    size="xs"
                    className={statusMeta.tone === 'warning' ? WARNING_BADGE_CLASS : undefined}
                >
                    {statusMeta.badge}
                </Badge>
            )}
        >
            <div className="space-y-3" role="status" aria-live="polite">
                {unreachable ? (
                    <p className="border-l-2 border-rose-500 bg-rose-500/10 px-3 py-2 text-xs leading-relaxed text-rose-800 dark:text-rose-200">
                        {handoff?.detail || 'Lens could not reach the cluster to finish cleanup.'} Run the offline script below when cluster access is available, or confirm below to delete only the Lens registration record.
                    </p>
                ) : markerStatus === 'unconfirmed' ? (
                    <p className="flex items-start gap-2 border-l-2 border-orange-500 bg-orange-500/10 px-3 py-2 text-xs leading-relaxed text-orange-800 dark:text-amber-200">
                        <AlertTriangle size={13} className="mt-0.5 shrink-0" aria-hidden="true" />
                        <span className="min-w-0 flex-1">
                            {marker.namespace ? (
                                <>
                                    Lens received <span className="font-mono">403 Forbidden</span> reading cleanup marker ConfigMap <span className="font-mono">{marker.name || 'lens-admin-cleanup'}</span> in namespace <span className="font-mono">{marker.namespace}</span> with your edit kubeconfig, so Orchestration administrator cleanup cannot be confirmed automatically. Run the script below or confirm deletion once cleanup is complete.
                                </>
                            ) : (
                                <>
                                    {handoff?.detail || 'No readable marker namespace is available to confirm Orchestration administrator cleanup automatically.'} Ask an Orchestration administrator to run the script below, then confirm deletion below once cleanup is complete.
                                </>
                            )}
                        </span>
                    </p>
                ) : markerStatus === 'stale' ? (
                    <p className="flex items-start gap-2 border-l-2 border-rose-500 bg-rose-500/10 px-3 py-2 text-xs leading-relaxed text-rose-800 dark:text-rose-200">
                        <AlertTriangle size={13} className="mt-0.5 shrink-0" aria-hidden="true" />
                        <span className="min-w-0 flex-1">
                            The cleanup marker belongs to an outdated cleanup inventory. Ask an Orchestration administrator to run the updated script below, then click <span className="font-semibold">Re-check &amp; Delete</span>.
                        </span>
                    </p>
                ) : markerStatus === 'partial' ? (
                    <p className="flex items-start gap-2 border-l-2 border-orange-500 bg-orange-500/10 px-3 py-2 text-xs leading-relaxed text-orange-800 dark:text-amber-200">
                        <AlertTriangle size={13} className="mt-0.5 shrink-0" aria-hidden="true" />
                        <span className="min-w-0 flex-1">
                            Orchestration administrator cleanup is partial. Re-run the cleanup script below for the remaining resource(s), then click <span className="font-semibold">Re-check &amp; Delete</span>.
                        </span>
                    </p>
                ) : markerStatus === 'still_present' ? (
                    <p className="flex items-start gap-2 border-l-2 border-orange-500 bg-orange-500/10 px-3 py-2 text-xs leading-relaxed text-orange-800 dark:text-amber-200">
                        <AlertTriangle size={13} className="mt-0.5 shrink-0" aria-hidden="true" />
                        <span className="min-w-0 flex-1">
                            Target cluster resources are still present. Ask an Orchestration administrator to run the cleanup script below, then click <span className="font-semibold">Re-check &amp; Delete</span>.
                        </span>
                    </p>
                ) : (
                    <p className="max-w-[68ch] text-xs leading-relaxed text-theme-muted">
                        {handoff?.detail || 'Your edit kubeconfig cannot delete the remaining cluster resources. Ask an Orchestration administrator to run the cleanup script below once, then click Re-check & Delete.'}
                    </p>
                )}

                {warnings.map((item, index) => (
                    <p
                        key={`${index}-${item}`}
                        className="flex items-start gap-2 border-l-2 border-orange-500 bg-orange-500/10 px-3 py-2 text-xs text-orange-800 dark:text-amber-200"
                    >
                        <AlertTriangle size={13} className="mt-0.5 shrink-0" aria-hidden="true" />
                        <span className="min-w-0 flex-1">{item}</span>
                    </p>
                ))}

                {script && (
                    <div className="space-y-2 rounded-lg border border-theme-border bg-theme-bg/40 px-3 py-2.5">
                        <p className="text-xs font-semibold text-theme-text">Orchestration administrator cleanup script</p>
                        <p className="max-w-[68ch] text-xs leading-relaxed text-theme-muted">
                            {handoff?.instructions || 'Ask an Orchestration administrator to run this idempotent cleanup script once, then click Re-check & Delete.'}
                        </p>
                        <div className="flex flex-wrap gap-2">
                            <Button variant="outline" size="sm" onClick={downloadScript} disabled={busy}>
                                <Download size={13} aria-hidden="true" /> Download
                            </Button>
                            <Button variant="outline" size="sm" onClick={copyScript} disabled={busy}>
                                {copied
                                    ? <Check size={13} className="text-emerald-600 dark:text-emerald-400" aria-hidden="true" />
                                    : <ClipboardCopy size={13} aria-hidden="true" />}
                                {copied ? 'Copied' : 'Copy'}
                            </Button>
                        </div>
                        <p className="text-[11px] text-theme-muted">{PASTE_SAFE_SCRIPT_HINT}</p>
                    </div>
                )}

                <FormError message={error || localError} />

                {confirmRequired && (
                    <div className="space-y-2.5 rounded-lg border border-rose-500/30 bg-rose-500/5 px-3 py-2.5">
                        <Checkbox
                            checked={Boolean(confirmed)}
                            onChange={(event) => onConfirmChange?.(event.target.checked)}
                            disabled={busy}
                            label="I confirm Orchestration administrator cleanup has been run (or accept leaving cluster resources behind) and want to delete the Lens cluster record."
                        />
                        <div className="flex flex-wrap gap-2">
                            <Button
                                variant="danger"
                                size="sm"
                                onClick={onConfirmDelete}
                                disabled={!confirmed || busy}
                            >
                                Confirm &amp; Delete Record
                            </Button>
                        </div>
                    </div>
                )}

                {(operations.length > 0 || completedOperations.length > 0 || script || marker.name || marker.namespace) && (
                    <details
                        className="group/details border-t border-theme-border pt-3"
                        open={detailsOpen}
                        onToggle={handleDetailsToggle}
                    >
                        <summary className="flex cursor-pointer list-none items-center justify-between gap-2 text-xs font-medium text-theme-muted hover:text-theme-text focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-sky-500/60 [&::-webkit-details-marker]:hidden">
                            <span className="flex items-center gap-1.5">
                                <ChevronRight
                                    size={13}
                                    aria-hidden="true"
                                    className="shrink-0 transition-transform motion-reduce:transition-none group-open/details:rotate-90"
                                />
                                View cleanup operations &amp; script
                            </span>
                            <span className="font-mono text-[11px]">{detailSummaryLabel}</span>
                        </summary>

                        <div className="mt-3 space-y-4">
                            {operations.length > 0 && (
                                <section className="space-y-2" aria-labelledby="cleanup-remaining-heading">
                                    <h3 id="cleanup-remaining-heading" className="text-xs font-semibold text-theme-text">
                                        Remaining Orchestration administrator operations
                                    </h3>
                                    <ul className="space-y-1">
                                        {operations.map((entry, index) => (
                                            <OperationRow
                                                key={`${operationId(entry) || index}-cleanup-remaining`}
                                                entry={entry}
                                                done={false}
                                                tone={markerStatus === 'unconfirmed' ? 'warning' : 'danger'}
                                                statusLabel={markerStatus === 'unconfirmed' ? 'Unconfirmed' : entry.required === false ? 'Best-effort' : 'Remaining'}
                                                ariaLabel={markerStatus === 'unconfirmed' ? 'Unconfirmed' : 'Remaining'}
                                                rules={[]}
                                            >
                                                <p className="break-all font-mono text-[11px] text-theme-muted">
                                                    {cleanupTargetLabel(entry)}
                                                </p>
                                            </OperationRow>
                                        ))}
                                    </ul>
                                </section>
                            )}

                            {completedOperations.length > 0 && (
                                <section className="space-y-2" aria-labelledby="cleanup-completed-heading">
                                    <h3 id="cleanup-completed-heading" className="text-xs font-semibold text-theme-text">
                                        Cleaned with edit kubeconfig
                                    </h3>
                                    <ul className="space-y-1">
                                        {completedOperations.map((entry, index) => (
                                            <OperationRow
                                                key={`${operationId(entry) || index}-cleanup-done`}
                                                entry={entry}
                                                done
                                                tone="success"
                                                statusLabel="Cleaned"
                                                ariaLabel="Done"
                                                rules={[]}
                                            >
                                                <p className="break-all font-mono text-[11px] text-theme-muted">
                                                    {cleanupTargetLabel(entry)}
                                                </p>
                                            </OperationRow>
                                        ))}
                                    </ul>
                                </section>
                            )}

                            <div className="space-y-1 border-t border-theme-border pt-3">
                                <p className="text-xs font-semibold text-theme-text">Completion marker</p>
                                <dl className="grid gap-1 text-[11px] text-theme-muted sm:grid-cols-[8rem_1fr]">
                                    <dt>Namespace</dt><dd className="break-all font-mono">{marker.namespace || 'not available'}</dd>
                                    <dt>ConfigMap</dt><dd className="break-all font-mono">{marker.name || 'not available'}</dd>
                                    <dt>Status</dt><dd>{marker.status || (unreachable ? 'unreachable' : markerStatus)}{marker.verified ? ' · verified' : ''}</dd>
                                </dl>
                            </div>

                            {script && (
                                <div className="space-y-1.5 border-t border-theme-border pt-3">
                                    <p className="text-xs font-semibold text-theme-text">Script preview</p>
                                    <pre className="max-h-60 overflow-auto rounded-lg border border-theme-border bg-theme-bg/70 p-3 font-mono text-[11px] leading-relaxed text-theme-text">
                                        {script}
                                    </pre>
                                </div>
                            )}
                        </div>
                    </details>
                )}
            </div>
        </Panel>
    );
}

export default PermissionHandoffPanel;
