// Pure helpers for the configuration-first Create Cluster wizard.
//
// The wizard saves a provisioning plan on every configuration step, then runs a
// plan-scoped permission check before any target-cluster mutation. These
// helpers keep the plan <-> wizard field mapping, the resume key and the step
// order/enable conditions out of the component so they can be tested without a
// DOM. See docs/design/cluster-permission-preflight-design.md sections 4.4,
// 4.6 and 8.

import {
    MONITORING_NAMESPACE_PREFIX,
    buildPlan,
    defaultMonitoringNamespace,
    validateContainerImageRef,
} from './clusterPlan.js';

export { MONITORING_NAMESPACE_PREFIX, defaultMonitoringNamespace, validateContainerImageRef };

// The fixed HF_TOKEN Secret name Lens uses when it creates the Secret itself.
// Keeping it stable per Lens namespace means a reused namespace keeps the same
// namespace-level Role grant, so no administrator is needed.
export const LENS_HF_SECRET_NAME = 'lens-hf-token';

// Order of the wizard steps. `review` previews the saved plan and `execute`
// runs the permission preflight check and guarded plan steps; everything
// before them only writes Lens state.
export const WIZARD_STEP_IDS = [
    'basics',
    'onboard',
    'gateway',
    'accelerator',
    'versions',
    'storage',
    'review',
    'execute',
];

// Express mode condenses the configuration steps into a single setup step
// before the shared Review and Execute steps. Custom mode keeps the original
// eight-step sequence above.
export const EXPRESS_STEP_IDS = ['express', 'review', 'execute'];

export const EXPRESS_STEPS = [
    { id: 'express', label: 'Express setup' },
    { id: 'review', label: 'Review' },
    { id: 'execute', label: 'Execute' },
];

// Labels for the custom wizard steps, matching `STEPS` in the wizard component.
const WIZARD_STEP_LABELS = {
    basics: 'General Settings',
    onboard: 'Onboard cluster',
    gateway: 'Gateway',
    accelerator: 'Accelerator',
    versions: 'llm-d stack',
    storage: 'Model Storage',
    review: 'Review',
    execute: 'Execute',
};

/** Ordered step ids for the selected create mode. */
export function activeStepIds(mode) {
    return mode === 'express' ? [...EXPRESS_STEP_IDS] : [...WIZARD_STEP_IDS];
}

/** Previous step id in the active mode, or null at the first step/unknown id. */
export function previousStepId(mode, stepId) {
    const ids = activeStepIds(mode);
    const index = ids.indexOf(stepId);
    return index > 0 ? ids[index - 1] : null;
}

/** Next step id in the active mode, or null at the last step/unknown id. */
export function nextStepId(mode, stepId) {
    const ids = activeStepIds(mode);
    const index = ids.indexOf(stepId);
    return index >= 0 && index < ids.length - 1 ? ids[index + 1] : null;
}

/** Human label for a step id; unknown ids are returned unchanged as text. */
export function stepLabel(stepId) {
    const express = EXPRESS_STEPS.find((step) => step.id === stepId);
    return express?.label || WIZARD_STEP_LABELS[stepId] || String(stepId ?? '');
}

// Target-cluster providers offered on the onboard step. Only providers that
// are not disabled can be selected; future providers plug in through this list.
export const ONBOARD_PROVIDERS = [
    { id: 'kubernetes', label: 'Kubernetes', disabled: false },
    { id: 'openshift', label: 'OpenShift', disabled: true, comingSoon: true },
];

// Shared Gateway providers offered on the gateway step. Only providers that
// are not disabled can be selected for a fresh install; reuse and resumed
// plans may still carry a disabled provider, so validation never rejects them.
export const GATEWAY_PROVIDERS = [
    { id: 'istio', label: 'Istio', disabled: false },
    { id: 'envoy-ai-gateway', label: 'Envoy AI Gateway', disabled: true },
    { id: 'agentgateway', label: 'agentgateway', disabled: true },
    { id: 'gke', label: 'GKE Gateway', disabled: true },
];

// Model servers offered on the llm-d stack step. Only vLLM is supported for
// cluster installation today; vLLM-omni and SGLang are visible but disabled.
export const MODEL_SERVERS = [
    { id: 'vllm', label: 'vLLM', disabled: false },
    { id: 'vllm-omni', label: 'vLLM-omni', disabled: true },
    { id: 'sglang', label: 'SGLang', disabled: true },
];
export const DEFAULT_MODEL_SERVER = 'vllm';

export const DEFAULT_ONBOARD_PROVIDER = 'kubernetes';

export function onboardProviderEnabled(providerId) {
    const id = text(providerId) || DEFAULT_ONBOARD_PROVIDER;
    const provider = ONBOARD_PROVIDERS.find((entry) => entry.id === id);
    return Boolean(provider && !provider.disabled);
}

// The last configuration step; advancing from it saves the plan and opens
// the read-only Review preview.
export const LAST_CONFIGURATION_STEP = 'storage';

export const RESUME_STORAGE_KEY = 'lens.createCluster.draftId';
export const RESUME_STEP_KEY = 'lens.createCluster.step';
export const RESUME_MODE_KEY = 'lens.createCluster.mode';
export const EXECUTION_TOKEN_KEY_PREFIX = 'lens.createCluster.executionToken.';

// The current UI has no inputs for the gateway namespace/name, while the plan
// model requires them. These match the backend gateway defaults used by
// `GatewayOpsService.install_inference_gateway` (the installer still scopes the
// namespace to the cluster id).
export const GATEWAY_DEFAULTS = {
    namespace: 'lens-gateway',
    name: 'lens-inference-gateway',
    namespaceMode: 'create',
};

// Legacy namespace defaults retained for backward compatibility and default HF_TOKEN secrets.
export const STORAGE_NAMESPACE = 'llm-d-bench-storage';
export const STORAGE_NAMESPACE_PREFIX = 'lens-storage';
export const MONITORING_NAMESPACE = 'llm-d-monitoring';
export const LENS_NAMESPACE_PREFIX = 'lens-system';

export const CAPACITY_PATTERN = /^\d+(Gi|Mi|Ti)$/;
// Every planned volume needs a capacity; an auto-adopted claim that does not
// report its size records the same nominal value the backend uses. Local to the
// reuse mapping so it is never mistaken for a user-facing default.
const STORAGE_DEFAULT_CAPACITY = '100Gi';
export const REPO_ID_PATTERN = /^[\w.-]+\/[\w.-]+$/;
export const LENS_NAMESPACE_POOL_PREFIX = 'lens-deploy-';
export const PROTECTED_LENS_NAMESPACES = new Set([
    'default',
    'kube-system',
    'kube-public',
    'kube-node-lease',
    'istio-system',
    'envoy-gateway-system',
    'envoy-ai-gateway-system',
    'agentgateway-system',
]);
const DNS1123_LABEL_PATTERN = /^[a-z0-9]([-a-z0-9]*[a-z0-9])?$/;

export function defaultStorageNamespace(clusterId) {
    const raw = text(clusterId).toLowerCase();
    const maxSuffixLength = 63 - STORAGE_NAMESPACE_PREFIX.length - 1;
    const cleaned = raw
        .replace(/[^a-z0-9]+/g, '-')
        .replace(/^-+|-+$/g, '')
        .slice(0, maxSuffixLength)
        .replace(/-+$/g, '');
    return cleaned ? `${STORAGE_NAMESPACE_PREFIX}-${cleaned}` : STORAGE_NAMESPACE_PREFIX;
}

export function storageNamespaceValid(namespace) {
    const value = text(namespace);
    if (!value) return true;
    return value.length <= 63 && DNS1123_LABEL_PATTERN.test(value);
}

/** Default unified Lens namespace: ``lens-system-<short uuid>``. */
export function defaultLensNamespace(clusterId) {
    const raw = text(clusterId).toLowerCase();
    const maxSuffixLength = 63 - LENS_NAMESPACE_PREFIX.length - 1;
    const cleaned = raw
        .replace(/[^a-z0-9]+/g, '-')
        .replace(/^-+|-+$/g, '')
        .slice(0, maxSuffixLength)
        .replace(/-+$/g, '');
    return cleaned ? `${LENS_NAMESPACE_PREFIX}-${cleaned}` : LENS_NAMESPACE_PREFIX;
}

export function lensNamespaceValidationError(namespace, { kubeconfigNamespace = '' } = {}) {
    const value = text(namespace);
    if (!value) return 'Lens namespace is required.';
    if (value.length > 63 || !DNS1123_LABEL_PATTERN.test(value)) {
        return 'Lens namespace must be a valid DNS-1123 label (lowercase letters, numbers, and hyphens, max 63 characters).';
    }
    if (value.startsWith(LENS_NAMESPACE_POOL_PREFIX)) {
        return `${LENS_NAMESPACE_POOL_PREFIX}* namespaces are reserved for Lens deployments. Choose another Lens namespace.`;
    }
    if (PROTECTED_LENS_NAMESPACES.has(value) && value !== text(kubeconfigNamespace)) {
        return `${value} is a protected cluster namespace. Choose another Lens namespace.`;
    }
    return '';
}

export function lensNamespaceValid(namespace, options = {}) {
    return Boolean(text(namespace)) && !lensNamespaceValidationError(namespace, options);
}

/** Field-level validation for the optional Gateway namespace (empty follows the Lens namespace). */
export function gatewayNamespaceValidationError(
    state = {},
    { allowProtectedReuse = false } = {},
) {
    const source = typeof state === 'string' ? { gatewayNamespace: state } : (state || {});
    const value = text(source.gatewayNamespace);
    if (!value) return '';
    const lensNamespace = text(source.lensNamespace);
    if (lensNamespace && value === lensNamespace) {
        return lensNamespaceValidationError(value, { kubeconfigNamespace: source.kubeconfigNamespace });
    }
    if (value.length > 63 || !DNS1123_LABEL_PATTERN.test(value)) {
        return 'Gateway namespace must be a valid DNS-1123 label (lowercase letters, numbers, and hyphens, max 63 characters).';
    }
    if (value.startsWith(LENS_NAMESPACE_POOL_PREFIX)) {
        return `${LENS_NAMESPACE_POOL_PREFIX}* namespaces are reserved for Lens deployments. Choose another Gateway namespace.`;
    }
    if (
        PROTECTED_LENS_NAMESPACES.has(value)
        && source.gatewayNamespaceMode !== 'existing'
        && value !== text(source.kubeconfigNamespace)
    ) {
        if (allowProtectedReuse) return '';
        return `${value} is a protected cluster namespace. Choose another Gateway namespace or reuse it as an existing namespace.`;
    }
    return '';
}

/**
 * True when a protected Gateway namespace could still become valid through
 * reuse inspection. The wizard keeps Next available until inspection proves
 * whether the namespace exists; only absence leaves it invalid in create mode.
 */
export function gatewayNamespaceNeedsReuseInspection(state = {}) {
    return Boolean(gatewayNamespaceValidationError(state))
        && !gatewayNamespaceValidationError(state, { allowProtectedReuse: true });
}

/** Field-level validation for the independent monitoring namespace. */
export function monitoringNamespaceValidationError(namespace) {
    const value = text(namespace);
    if (!value) return '';
    if (value.length > 63 || !DNS1123_LABEL_PATTERN.test(value)) {
        return 'Monitoring namespace must be a valid DNS-1123 label (lowercase letters, numbers, and hyphens, max 63 characters).';
    }
    if (value.startsWith(LENS_NAMESPACE_POOL_PREFIX)) {
        return `${LENS_NAMESPACE_POOL_PREFIX}* namespaces are reserved for Lens deployments. Choose another monitoring namespace.`;
    }
    return '';
}

/**
 * The effective Lens namespace on resume: the namespace recorded on the draft
 * cluster is authoritative because the plan may not exist yet or may predate
 * the unified namespace field. Fall back to the stored plan and finally to the
 * per-cluster default.
 */
export function resolveLensNamespace({ cluster, plan } = {}) {
    return text(cluster?.lensNamespace)
        || text(plan?.lensNamespace ?? plan?.lens_namespace)
        || defaultLensNamespace(cluster?.id);
}

/**
 * Namespace state after discarding an unusable draft. An auto-generated default
 * belongs to the deleted draft and must be cleared so the next draft generates
 * its own; an explicitly entered namespace is retained.
 */
export function namespaceStateAfterDraftDiscard({
    lensNamespace,
    lensNamespaceTouched = false,
    draftId = null,
} = {}) {
    const value = text(lensNamespace);
    const generated = draftId ? defaultLensNamespace(draftId) : '';
    if (!lensNamespaceTouched || (generated && value === generated)) {
        return { lensNamespace: '', lensNamespaceTouched: false };
    }
    return { lensNamespace, lensNamespaceTouched };
}

function text(value) {
    return String(value ?? '').trim();
}

/**
 * Seed the wizard's proxy fields from the resumed cluster record. A resumed
 * draft must keep its saved proxy instead of falling back to the default
 * "auto" mode.
 */
export function proxyFieldsFromCluster(cluster) {
    const proxy = cluster?.proxy || {};
    return {
        proxyMode: proxy.mode === 'custom' ? 'custom' : 'auto',
        httpProxy: proxy.httpProxy || '',
        httpsProxy: proxy.httpsProxy || '',
        noProxy: proxy.noProxy || '',
    };
}

/** True when the General step's Proxy tab has valid settings. */
export function proxyStepValid(state = {}) {
    const mode = state.proxyMode || 'auto';
    if (mode === 'auto') return true;
    return mode === 'custom'
        && Boolean(text(state.httpProxy) || text(state.httpsProxy) || text(state.noProxy));
}

/**
 * True when Basic substeps 1 (Cluster) and 2 (Namespaces) are configured,
 * independent of the reuse-satisfied substeps 3-6 and hardware profiles.
 */
export function expressReuseReady(state = {}) {
    const base = state && typeof state === 'object' ? state : {};
    return Boolean(text(base.name))
        && (Boolean(base.file) || Boolean(base.clusterId))
        && lensNamespaceValid(base.lensNamespace, { kubeconfigNamespace: base.kubeconfigNamespace })
        && (!gatewayNamespaceValidationError(base) || gatewayNamespaceNeedsReuseInspection(base))
        && monitoringStepValid(base)
        && proxyStepValid(base);
}

/** Build the cluster proxy PATCH/POST payload from the wizard's proxy fields. */
export function proxyPayloadFromState(state = {}) {
    if (state.proxyMode !== 'custom') return { mode: 'auto' };
    return {
        mode: 'custom',
        httpProxy: text(state.httpProxy) || null,
        httpsProxy: text(state.httpsProxy) || null,
        noProxy: text(state.noProxy) || null,
    };
}

/** True when the wizard's proxy settings differ from the saved cluster record. */
export function proxySettingsChanged(cluster, payload) {
    const saved = proxyPayloadFromState(proxyFieldsFromCluster(cluster));
    return saved.mode !== payload?.mode
        || (saved.mode === 'custom' && (
            saved.httpProxy !== (payload?.httpProxy ?? null)
            || saved.httpsProxy !== (payload?.httpsProxy ?? null)
            || saved.noProxy !== (payload?.noProxy ?? null)
        ));
}

/**
 * Latest-request gate for the resume effect. StrictMode mounts the effect twice;
 * the second load must win and only it may clear the loading flag.
 */
export function createResumeGate() {
    let latest = 0;
    return {
        begin: () => {
            latest += 1;
            return latest;
        },
        isCurrent: (loadId) => loadId === latest,
    };
}

/** True when an operation entry itself is an advisory-only, non-blocking item. */
export function isAdvisoryOperation(entry) {
    return entry?.status === 'advisory' || entry?.state === 'advisory';
}

export function advisoryOperationsFromReport(report) {
    const raw = report?.advisoryOperations ?? report?.advisory_operations;
    return Array.isArray(raw) ? raw : [];
}

export function blockingAdminEntries(entries) {
    return (Array.isArray(entries) ? entries : []).filter((entry) => !isAdvisoryOperation(entry));
}

export function blockingAdminOperations(report) {
    return blockingAdminEntries(report?.adminOperations);
}

export function blockingBlockedOperations(report) {
    return blockingAdminEntries(report?.blockedOperations);
}

export function blockingUserOperations(report) {
    return blockingAdminEntries(report?.userOperations);
}

/**
 * Advisory operations are optional maintenance for unverifiable versioned
 * prerequisites. Accept both camelCase and snake_case report shapes, and fold
 * in legacy entries marked with an explicit `"advisory"` status so they never
 * get treated as blocking administrator work.
 */
export function reportAdvisoryOperations(report) {
    const explicit = advisoryOperationsFromReport(report);
    const inline = [
        ...(report?.adminOperations || []),
        ...(report?.blockedOperations || []),
        ...(report?.userOperations || []),
    ].filter(isAdvisoryOperation);
    const seen = new Set();
    const result = [];
    for (const entry of [...explicit, ...inline]) {
        const id = typeof entry === 'string' ? entry : entry?.id;
        if (id) {
            if (seen.has(id)) continue;
            seen.add(id);
        }
        result.push(entry);
    }
    return result;
}

/** Whether an advisory entry has an administrator runnable maintenance step. */
export function advisoryOperationActionable(entry) {
    if (typeof entry?.adminActionable === 'boolean') return entry.adminActionable;
    if (typeof entry?.admin_actionable === 'boolean') return entry.admin_actionable;
    const reason = entry?.advisoryReason ?? entry?.advisory_reason;
    return reason !== 'version-unverified-no-admin-action';
}

/** True when a report has advisory work and nothing blocking the user. */
export function permissionAdvisoryOnly(report) {
    return Boolean(
        report
        && report.status === 'ready'
        && report.sufficient !== false
        && reportAdvisoryOperations(report).length > 0
        && blockingAdminOperations(report).length === 0
        && blockingBlockedOperations(report).length === 0
    );
}

/** Return true when the permission handoff/blocker panel will mount for a report. */
export function permissionPanelVisible(report) {
    return Boolean(
        report
        && (
            report.status === 'admin_required'
            || report.status === 'blocked'
            || blockingAdminOperations(report).length > 0
            || blockingBlockedOperations(report).length > 0
            || reportAdvisoryOperations(report).length > 0
        ),
    );
}

/** A blocked report still needs the handoff when it has administrator operations. */
export function shouldLoadHandoff(report) {
    const status = report?.status;
    if (status !== 'admin_required' && status !== 'blocked') return false;
    return blockingAdminOperations(report).length > 0;
}

/**
 * A failed resume only drops the stored draft id when the draft no longer
 * exists or is not readable. A network/timeout/500 failure keeps the key so a
 * later visit can retry the same draft.
 */
export function shouldClearResumeOnLoadError(error) {
    return error?.status === 404 || error?.status === 403;
}

/** A run can execute only when the split is ready or admin-verified with a token. */
export function canExecuteOperationRun({
    reportStatus,
    adminVerified = false,
    hasToken = false,
    busy = false,
} = {}) {
    if (busy) return false;
    if (reportStatus === 'blocked') return false;
    if (reportStatus === 'ready') return true;
    return reportStatus === 'admin_required' && Boolean(adminVerified) && Boolean(hasToken);
}

export function operationDone(ledger, operationId) {
    return ['user_done', 'admin_done', 'lens_done', 'lens_warning', 'satisfied_detection', 'advisory'].includes(ledger?.[operationId]);
}

/** Whether the report progress or ledger already proves an operation complete. */
export function operationSatisfied({ ledger = {}, statuses = [], operationId } = {}) {
    if (operationDone(ledger, operationId)) return true;
    return (statuses || []).some(
        (row) => row?.key === operationId && (row?.state === 'done' || row?.state === 'advisory'),
    );
}

/** Whether the current run should skip an operation already proven complete. */
export function operationSkipped({
    ledger = {},
    statuses = [],
    notRequiredSkips = null,
    operationId,
} = {}) {
    if (notRequiredSkips?.has?.(operationId)) return true;
    return operationSatisfied({ ledger, statuses, operationId });
}

/** Drop in-memory not_required skips that a manual Re-check lists as required again. */
export function reconcileNotRequiredSkips(skips, report) {
    const required = new Set(
        blockingUserOperations(report)
            .map((entry) => (typeof entry === 'string' ? entry : entry?.id))
            .filter(Boolean),
    );
    return new Set([...(skips || [])].filter((id) => !required.has(id)));
}

/** Progress rows for the admin and user operations, using an explicitly supplied ledger. */
export function operationProgressForLedger(report, ledger = {}, marker = null) {
    const markerStates = marker && marker.status !== 'stale' && marker.status !== 'unconfirmed'
        && marker.operationStates && typeof marker.operationStates === 'object'
        ? marker.operationStates
        : {};
    const seen = new Set();
    const combined = [];
    for (const entry of [...blockingAdminOperations(report), ...blockingUserOperations(report)]) {
        const operation = typeof entry === 'string' ? { id: entry } : entry;
        if (!operation?.id || seen.has(operation.id)) continue;
        seen.add(operation.id);
        combined.push(operation);
    }
    return combined.map((operation) => {
        const status = ledger?.[operation.id];
        const step = markerStates[operation.id];
        const stepDone = step?.state === 'done' || step?.state === 'skipped-existing' || step?.state === 'advisory';
        const stepFailed = step?.state === 'failed';
        return {
            key: operation.id,
            label: operation.title || operation.id,
            state: status === 'lens_warning'
                ? 'warning'
                : ['user_done', 'admin_done', 'lens_done', 'satisfied_detection', 'advisory'].includes(status)
                    ? 'done'
                    : stepFailed
                        ? 'failed'
                        : stepDone
                            ? 'done'
                            : 'pending',
            detail: status === 'failed'
                ? 'The last attempt failed. Retry this operation.'
                : status === 'lens_warning'
                    ? 'Lens completed this step with a warning; see the operation log.'
                    : stepFailed
                        ? (step?.detail || 'The administrator script reported this step failed.')
                        : stepDone
                            ? 'Reported complete by the administrator script.'
                            : undefined,
        };
    });
}

/** Only an unfinished Execute step auto-runs the permission check on resume; Review and config steps do not. */
export function shouldAutoCheckResumedPlan({ hasPlan = false, finished = false, resumeStep = null } = {}) {
    return Boolean(hasPlan && !finished && resumeStep === 'execute');
}

/** Back from Execute to Review is enabled whenever no check, verification, cancel or run is active. */
export function canNavigateBackFromExecute({
    finished = false,
    finishing = false,
    cancelling = false,
    permissionBusy = false,
    handoffBusy = false,
    executionBlocked = false,
} = {}) {
    return Boolean(
        !finished
        && !finishing
        && !cancelling
        && !permissionBusy
        && !handoffBusy
        && !executionBlocked
    );
}

/** A changed plan invalidates an earlier completion. */
export function nextExecutionCompleted(completed, previousHash, nextHash) {
    return Boolean(completed) && !planInvalidatesRun(previousHash, nextHash);
}

/** Preflight is an explicit Review action and needs a saved plan, no active run and a token. */
export function canRunPreflight({
    hasCluster = false,
    planHash = null,
    permissionBusy = false,
    handoffBusy = false,
    resumeBusy = false,
    finishing = false,
    executionBlocked = false,
    hasSecretInput = false,
} = {}) {
    return Boolean(
        hasCluster
        && planHash
        && !permissionBusy
        && !handoffBusy
        && !resumeBusy
        && !finishing
        && !executionBlocked
        && hasSecretInput
    );
}

/** Administrator handoff is verified only with a complete marker and no remaining admin work. */
export function adminVerificationReady(handoff) {
    return handoff?.status === 'complete' && (handoff?.remainingOperations || []).length === 0;
}

/** Auto-verify on Re-check/Preflight/resume when the marker is complete and forced or missing token/admin_done ledger. */
export function shouldAutoVerifyHandoff(handoff, { hasToken = false, ledger = {}, force = false } = {}) {
    if (!adminVerificationReady(handoff)) return false;
    if (force || !hasToken) return true;
    const adminIds = blockingAdminEntries(handoff?.adminOperations)
        .map((entry) => (typeof entry === 'string' ? entry : entry?.id))
        .filter(Boolean);
    return adminIds.some((id) => ledger?.[id] !== 'admin_done');
}

const VERIFY_ERROR_STATUS = {
    admin_handoff_stale: 'stale',
    admin_handoff_unconfirmed: 'unconfirmed',
    admin_handoff_unknown: 'unknown',
    admin_handoff_incomplete: 'partial',
};

/** Map a verify-error problem payload to a non-complete handoff so stale Verified state clears immediately. */
export function handoffFallbackFromVerifyError(verifyError, status = null, details = {}) {
    const nextStatus = VERIFY_ERROR_STATUS[verifyError?.code] || 'unknown';
    const adminOperations = details?.adminOperations?.length
        ? details.adminOperations
        : (status?.adminOperations || []);
    const remainingOperations = details?.remainingOperations?.length
        ? details.remainingOperations
        : (status?.remainingOperations || []);
    const baseMarker = details?.marker || status?.marker || null;
    const marker = details?.marker && details.marker.status !== 'complete'
        ? details.marker
        : baseMarker
            ? { ...baseMarker, status: nextStatus, verified: false }
            : { status: nextStatus, verified: false };
    return {
        ...(status || {}),
        status: nextStatus,
        adminOperations,
        remainingOperations,
        marker,
    };
}

/** A completed run counts only when its completion hash matches the current plan. */
export function executionCompletedForPlan(detail) {
    const planHash = detail?.planHash;
    return Boolean(
        detail?.executionCompletedAt
        && planHash
        && detail?.executionCompletedPlanHash === planHash
    );
}

/** A new verify token starts a new run; the same token preserves a 403 re-split ledger. */
export function verifyRefreshesOperationLedger(previousToken, nextToken) {
    return Boolean(nextToken) && (!previousToken || previousToken !== nextToken);
}

/** Reuse the local operation ledger only for the same live run token. */
export function operationLedgerForRun(ledger, { hasToken = false } = {}) {
    return hasToken && ledger && typeof ledger === 'object' ? { ...ledger } : {};
}

/** A verify attempt that hits a live run waits instead of clearing state. */
export function verificationBlocksRun(error) {
    return error?.code === 'execution_in_progress';
}

export function verificationFailureAction(error) {
    if (verificationBlocksRun(error)) {
        return { blocked: true, retainRun: true, refreshHandoff: false };
    }
    const refreshHandoff = [
        'admin_handoff_incomplete',
        'admin_handoff_unknown',
        'admin_handoff_stale',
        'admin_handoff_unconfirmed',
    ].includes(error?.code);
    return { blocked: false, retainRun: true, refreshHandoff };
}

export function executionFailureAction(error) {
    if (verificationBlocksRun(error)) {
        return { blocked: true, markFailed: false, clearRun: false, reclass: false, refreshSplit: false, reloadLedger: false, reason: 'in_progress' };
    }
    if (error?.status === 403 || error?.code === 'kubernetes_permission_denied' || error?.code === 'operation_blocked') {
        return { blocked: false, markFailed: true, clearRun: false, reclass: true, refreshSplit: false, reloadLedger: false, reason: 'reclass' };
    }
    if (error?.code === 'user_secret_required') {
        return { blocked: false, markFailed: true, clearRun: false, reclass: false, refreshSplit: false, reloadLedger: false, reason: 'secret_required' };
    }
    if (error?.code === 'operation_not_required') {
        return { blocked: false, markFailed: false, clearRun: false, reclass: false, refreshSplit: false, reloadLedger: false, reason: 'not_required' };
    }
    if (error?.status === 401) {
        return { blocked: false, markFailed: true, clearRun: true, reclass: false, refreshSplit: false, reloadLedger: false, reason: 'unauthorized' };
    }
    if (error?.status === 504 || error?.code === 'operation_wait_failed') {
        return { blocked: false, markFailed: true, clearRun: true, reclass: false, refreshSplit: false, reloadLedger: false, reason: 'wait' };
    }
    if (error?.code === 'execution_token_invalid') {
        return { blocked: false, markFailed: true, clearRun: true, reclass: false, refreshSplit: false, reloadLedger: true, reason: 'token' };
    }
    if (error?.code === 'permission_check_stale') {
        return { blocked: false, markFailed: true, clearRun: true, reclass: false, refreshSplit: true, reloadLedger: false, reason: 'stale' };
    }
    return { blocked: false, markFailed: true, clearRun: true, reclass: false, refreshSplit: false, reloadLedger: false, reason: 'failed' };
}

/**
 * Decide what to do after a lost operation wait or a 409 operation_not_required.
 * ``recovered`` is the result of recoverExecutionRun: the cluster ledger, the
 * live token (when exposed) and the progress record. A transient missing
 * progress record must never cancel a healthy run.
 */
export function planExecutionRecovery({
    waitResult = null,
    recovered = null,
    mounted = true,
    idleRetried = false,
    notRequired = false,
    currentToken = null,
} = {}) {
    if (!mounted) return { action: 'show-error', reason: 'unmounted', retryable: false };
    if (waitResult) return { action: 'resume', result: waitResult };
    const progress = recovered?.progress || null;
    const token = recovered?.token || currentToken || null;
    const ledger = recovered?.ledger || null;
    if (notRequired && token) {
        return { action: 'resume', token, ledger };
    }
    if (progress?.status === 'running') {
        return { action: 'retry', progress, token, ledger };
    }
    if (notRequired && (progress?.status === 'succeeded' || progress?.status === 'failed')) {
        // A terminal record with no recoverable token (and none held locally)
        // cannot continue the run; reset it instead of trying the next
        // operation token-less.
        return { action: 'cancel', reason: `${progress.status}_without_token` };
    }
    if (progress?.status === 'succeeded') {
        return { action: 'resume', result: progress.result || {}, token, ledger };
    }
    if (progress?.status === 'failed') {
        return { action: 'show-error', error: progress.error, token, ledger };
    }
    if (progress?.status === 'idle') {
        if (token) {
            // We still hold a run token; an idle record is not proof that the
            // run ended, so never cancel a healthy live run.
            return { action: 'show-error', retryable: true, token, ledger, reason: 'idle_with_token' };
        }
        // Give the backend one short retry to publish the record before
        // concluding that no run is active.
        return idleRetried
            ? { action: 'cancel', reason: 'idle' }
            : { action: 'retry', progress, token, ledger, revalidate: true };
    }
    return { action: 'show-error', retryable: true, token, ledger };
}

export function completeFailureAction(error) {
    if (
        error?.status === 403
        || error?.code === 'kubernetes_permission_denied'
        || error?.code === 'operation_blocked'
    ) {
        return { markFailed: true, clearRun: false, reclass: true, refreshSplit: false, reason: 'reclass' };
    }
    if (error?.code === 'execution_incomplete') {
        return { markFailed: true, clearRun: false, reclass: false, refreshSplit: false, reason: 'incomplete' };
    }
    if (
        error?.status === 504
        || error?.code === 'lens_operation_failed'
        || error?.code === 'operation_wait_failed'
    ) {
        return { markFailed: true, clearRun: false, reclass: false, refreshSplit: false, reason: 'lens_failed' };
    }
    if (typeof error?.code === 'string' && error.code.startsWith('monitoring_')) {
        return { markFailed: true, clearRun: false, reclass: false, refreshSplit: false, reason: 'monitoring_failed' };
    }
    if (error?.status === 401 || error?.code === 'kubeconfig_unauthorized') {
        return { markFailed: true, clearRun: true, reclass: false, refreshSplit: false, reason: 'unauthorized' };
    }
    if (error?.code === 'execution_token_invalid') {
        return { markFailed: false, clearRun: true, reclass: false, refreshSplit: false, reason: 'token' };
    }
    if (error?.code === 'permission_check_stale') {
        return { markFailed: true, clearRun: true, reclass: false, refreshSplit: true, reason: 'stale' };
    }
    return { markFailed: true, clearRun: false, reclass: false, refreshSplit: false, reason: 'failed' };
}

/** Resume is available only for a fresh, non-busy, executable split. */
export function canResumeOperationRun({
    hasFailedOperation = false,
    executionBlocked = false,
    cancelling = false,
    permissionsSufficient = false,
    permissionsFresh = true,
    hasSecretInput = false,
    hasPermissionError = false,
    finishing = false,
    busy = false,
} = {}) {
    return Boolean(
        hasFailedOperation
        && !executionBlocked
        && !cancelling
        && permissionsSufficient
        && permissionsFresh
        && hasSecretInput
        && !hasPermissionError
        && !finishing
        && !busy
    );
}

/** A changed plan hash invalidates the old run; saving the same plan does not. */
export function planInvalidatesRun(previousHash, nextHash) {
    return Boolean(previousHash) && previousHash !== nextHash;
}

/**
 * A `forbidden` version read during configuration is a warning (the plan-scoped
 * permission check covers it); an invalid credential, a blocked target or an
 * unreachable API server blocks the step.
 */
export function versionCheckBlocks(check) {
    if (!check) return false;
    if (check.reason === 'forbidden') return false;
    return check.reachable === false || check.supported === false;
}

/** Actionable inline text for a failed connectivity/version check. */
export function versionCheckMessage(check) {
    if (check?.message) return check.message;
    if (check?.reason === 'unauthorized') return 'The kubeconfig credentials are invalid or expired.';
    if (check?.reason === 'timeout') return 'Timed out reaching the Kubernetes API.';
    if (check?.reason === 'egress_blocked') return 'The kubeconfig points at a blocked address.';
    if (check?.reachable === false) return 'Could not reach the Kubernetes API with the uploaded kubeconfig.';
    if (check?.supported === false) {
        return `Kubernetes ${check.version} is below the required minimum ${check.min_k8s_version}.`;
    }
    return 'The Kubernetes connectivity check failed.';
}

/**
 * The storage service auto-names an unnamed local-disk/NFS volume with this
 * convention. Using it in the plan makes the plan and the created volume agree
 * instead of inventing an unrelated "model-cache" reference.
 */
export function defaultStorageVolumeName(kind) {
    return kind === 'local-disk' || kind === 'nfs' ? `storage-${kind}` : null;
}

/** The actual volume name a plan-owned storage volume will be created with. */
export function plannedStorageVolumeName(state = {}) {
    return text(state.storageName)
        || text(state.storageVolumeRef)
        || text(state.storageAdoptExisting?.storageName)
        || defaultStorageVolumeName(state.storageKind);
}

function defaultResumeStorage() {
    try {
        return typeof globalThis !== 'undefined' ? globalThis.localStorage : undefined;
    } catch {
        return undefined;
    }
}

/** Read the persisted draft id, tolerating disabled/unavailable storage. */
export function loadResumeDraftId(storage = defaultResumeStorage()) {
    try {
        const value = storage?.getItem?.(RESUME_STORAGE_KEY);
        return value && value.trim() ? value : null;
    } catch {
        return null;
    }
}

/** Persist the draft id so a refresh or a later visit resumes the same draft. */
export function saveResumeDraftId(draftId, storage = defaultResumeStorage()) {
    if (!draftId) return;
    try {
        storage?.setItem?.(RESUME_STORAGE_KEY, String(draftId));
    } catch {
        // Storage can be disabled (private mode); resume is then unavailable
        // but the wizard itself still works.
    }
}

/** Clear the resume key after finalize or an explicit discard. */
export function clearResumeDraftId(storage = defaultResumeStorage()) {
    try {
        storage?.removeItem?.(RESUME_STORAGE_KEY);
    } catch {
        // Nothing to clean up when storage is unavailable.
    }
}

/** Read the persisted create mode, tolerating disabled/unavailable storage. */
export function loadResumeMode(storage = defaultResumeStorage()) {
    try {
        const value = storage?.getItem?.(RESUME_MODE_KEY);
        const normalized = typeof value === 'string' ? value.trim() : '';
        return normalized === 'express' || normalized === 'custom' ? normalized : null;
    } catch {
        return null;
    }
}

/** Persist the create mode so a refresh or later visit keeps the same wizard. */
export function saveResumeMode(mode, storage = defaultResumeStorage()) {
    if (mode !== 'express' && mode !== 'custom') return;
    try {
        storage?.setItem?.(RESUME_MODE_KEY, mode);
    } catch {
        // Resume is unavailable when storage is disabled.
    }
}

/** Clear the remembered create mode after finalize or discard. */
export function clearResumeMode(storage = defaultResumeStorage()) {
    try {
        storage?.removeItem?.(RESUME_MODE_KEY);
    } catch {
        // Nothing to clean up when storage is unavailable.
    }
}

function isResumeStepId(stepId) {
    return WIZARD_STEP_IDS.includes(stepId) || EXPRESS_STEP_IDS.includes(stepId);
}

/** Read the last configuration step the user was on. */
export function loadResumeStep(storage = defaultResumeStorage()) {
    try {
        const value = storage?.getItem?.(RESUME_STEP_KEY);
        // Older drafts stored the separate Model Cache step before Storage.
        const normalized = value === 'modelCache' ? 'storage' : value;
        return normalized && isResumeStepId(normalized) ? normalized : null;
    } catch {
        return null;
    }
}

/** Persist the step the wizard should reopen on the next visit. */
export function saveResumeStep(stepId, storage = defaultResumeStorage()) {
    if (!stepId || !isResumeStepId(stepId)) return;
    try {
        storage?.setItem?.(RESUME_STEP_KEY, String(stepId));
    } catch {
        // Resume is unavailable when storage is disabled.
    }
}

/** Clear the draft id, remembered step and create mode (finalize/discard). */
export function clearResumeState(storage = defaultResumeStorage()) {
    clearResumeDraftId(storage);
    clearResumeMode(storage);
    try {
        storage?.removeItem?.(RESUME_STEP_KEY);
    } catch {
        // Nothing to clean up when storage is unavailable.
    }
}

export const REUSE_OPT_OUT_KEY = 'lens.createCluster.reuseOptOut';
export const REUSE_OPT_OUT_LIMIT = 16;

/** True when the namespace pair was explicitly opted out of reuse defaults. */
export function isReuseOptedOut(keys = [], key) {
    const target = text(key);
    if (!target) return false;
    return (Array.isArray(keys) ? keys : []).some((entry) => text(entry) === target);
}

/**
 * Record an opt-out for one namespace pair. Duplicates and falsy keys are
 * dropped, and the cap keeps the newest entries after the target.
 */
export function addReuseOptOutKey(keys = [], key, limit = REUSE_OPT_OUT_LIMIT) {
    const target = text(key);
    const current = (Array.isArray(keys) ? keys : [])
        .map((entry) => text(entry))
        .filter((entry) => entry && entry !== target);
    if (!target) return current;
    const max = Number.isInteger(limit) && limit > 0 ? limit : REUSE_OPT_OUT_LIMIT;
    return [...current, target].slice(-max);
}

/** Forget one opt-out; unknown keys are ignored. */
export function removeReuseOptOutKey(keys = [], key) {
    const target = text(key);
    return (Array.isArray(keys) ? keys : [])
        .map((entry) => text(entry))
        .filter((entry) => entry && entry !== target);
}

/** Read persisted opt-out keys, tolerating disabled or unreadable storage. */
export function loadReuseOptOuts(storage = defaultResumeStorage()) {
    try {
        const raw = storage?.getItem?.(REUSE_OPT_OUT_KEY);
        if (!raw) return [];
        const parsed = JSON.parse(raw);
        if (!Array.isArray(parsed)) return [];
        return parsed.reduce((keys, entry) => addReuseOptOutKey(keys, entry), []);
    } catch {
        return [];
    }
}

/** Persist opt-out keys; an empty list removes the storage key entirely. */
export function saveReuseOptOuts(keys = [], storage = defaultResumeStorage()) {
    try {
        const next = (Array.isArray(keys) ? keys : [])
            .map((entry) => text(entry))
            .filter(Boolean);
        if (!next.length) {
            storage?.removeItem?.(REUSE_OPT_OUT_KEY);
            return;
        }
        storage?.setItem?.(REUSE_OPT_OUT_KEY, JSON.stringify(next));
    } catch {
        // Storage can be disabled (private mode); reuse still works for this visit.
    }
}

function defaultExecutionTokenStorage() {
    // sessionStorage survives a page refresh in the same tab, so a run that is
    // still live keeps its token; closing the tab drops it (the lock then
    // expires normally).
    try {
        return typeof globalThis !== 'undefined' ? globalThis.sessionStorage : undefined;
    } catch {
        return undefined;
    }
}

function executionTokenKey(clusterId) {
    return `${EXECUTION_TOKEN_KEY_PREFIX}${clusterId}`;
}

/** Remember the live execution token so a page refresh can resume the run. */
export function saveExecutionToken(clusterId, token, storage = defaultExecutionTokenStorage()) {
    if (!clusterId || !token) return;
    try {
        storage?.setItem?.(executionTokenKey(clusterId), String(token));
    } catch {
        // Resume is unavailable when storage is disabled; the run still works
        // in the current page.
    }
}

/** Read the execution token stored for a draft, if any. */
export function loadExecutionToken(clusterId, storage = defaultExecutionTokenStorage()) {
    if (!clusterId) return null;
    try {
        const value = storage?.getItem?.(executionTokenKey(clusterId));
        return value && value.trim() ? value : null;
    } catch {
        return null;
    }
}

/** Forget a finished/cancelled run's token. */
export function clearExecutionToken(clusterId, storage = defaultExecutionTokenStorage()) {
    if (!clusterId) return;
    try {
        storage?.removeItem?.(executionTokenKey(clusterId));
    } catch {
        // Nothing to clean up when storage is unavailable.
    }
}

/**
 * Map a stored provisioning plan back onto the wizard's flat field state.
 * Uses `undefined` for absent fields so the caller can keep its defaults.
 * The HF token is never part of the plan and is therefore not restored.
 */
export function planToWizardFields(plan = {}) {
    if (!plan || typeof plan !== 'object') return {};
    const gateway = plan.gateway || {};
    const runtime = plan.runtime || {};
    const storage = plan.storage || {};
    const cache = plan.modelCache || plan.model_cache || {};
    const secret = plan.hfTokenSecret || plan.hf_token_secret || {};
    const handoff = plan.handoff || {};
    const stack = plan.stack || {};
    const monitoring = plan.monitoring || {};
    const accelerators = Array.isArray(plan.accelerators) ? plan.accelerators : [];
    const autoDiscovered = new Set(
        Array.isArray(monitoring.autoDiscovered ?? monitoring.auto_discovered)
            ? (monitoring.autoDiscovered ?? monitoring.auto_discovered)
            : [],
    );
    const rawPromUrl = monitoring.prometheusUrl ?? monitoring.prometheus_url;
    const rawGrafanaUrl = monitoring.grafanaUrl ?? monitoring.grafana_url;
    const rawPromNodePort = monitoring.prometheusNodePort ?? monitoring.prometheus_node_port;
    const rawGrafanaNodePort = monitoring.grafanaNodePort ?? monitoring.grafana_node_port;
    const rawInstallExporters = monitoring.installAcceleratorExporters ?? monitoring.install_accelerator_exporters;

    const storageKind = storage.kind && storage.kind !== 'none' ? storage.kind : undefined;
    const storageVolumeRef = text(cache.storageVolumeRef ?? cache.storage_volume_ref);
    let storageName;
    if (!storageKind || !storageVolumeRef) {
        storageName = undefined;
    } else if (storageVolumeRef === defaultStorageVolumeName(storageKind)) {
        storageName = '';
    } else {
        storageName = storageVolumeRef;
    }

    // The wizard selects one access mode per accelerator; a persisted plan with
    // several modes for one vendor restores only the first one.
    const selectedAccelerators = {};
    for (const accelerator of accelerators) {
        const vendor = accelerator?.vendor;
        if (!vendor || selectedAccelerators[vendor]) continue;
        selectedAccelerators[vendor] = [accelerator.mode || 'plugin'];
    }

    const lensNamespace = text(plan.lensNamespace ?? plan.lens_namespace);
    const gatewayNamespace = text(gateway.namespace);
    const lensNamespaceMode = text(plan.lensNamespaceMode ?? plan.lens_namespace_mode);
    let lensNamespaceReused;
    if (lensNamespaceMode) {
        lensNamespaceReused = lensNamespaceMode === 'existing';
    } else if (lensNamespace) {
        // Legacy equal-namespace plans derive the Lens namespace mode from the
        // Gateway namespace mode.
        lensNamespaceReused = gatewayNamespace === lensNamespace
            ? gateway.namespaceMode === 'existing'
            : false;
    }

    return {
        lensNamespace: lensNamespace || undefined,
        gatewayProvider: gateway.provider || undefined,
        gatewayServiceType: gateway.serviceType ?? undefined,
        gatewayNamespace: gatewayNamespace || undefined,
        gatewayNamespaceMode: gateway.namespaceMode ?? undefined,
        lensNamespaceReused,
        gatewayName: gateway.name || undefined,
        gatewayClassName: gateway.gatewayClassName ?? undefined,
        gatewayPort: gateway.port === null || gateway.port === undefined ? undefined : String(gateway.port),
        gatewayPublicUrl: gateway.publicUrl ?? undefined,
        gatewayAuthzHost: gateway.authzHost ?? undefined,
        inotifyMaxUserInstances: runtime.inotifyLimit === null || runtime.inotifyLimit === undefined
            ? undefined
            : String(runtime.inotifyLimit),
        selectedAccelerators: accelerators.length ? selectedAccelerators : undefined,
        routerVersion: stack.routerVersion ?? undefined,
        gieVersion: stack.gieVersion ?? undefined,
        ippVersion: stack.ippVersion ?? undefined,
        lwsVersion: stack.lwsVersion ?? undefined,
        imagePrepullEnabled: stack.imagePrepullEnabled ?? stack.image_prepull_enabled,
        vllmImage: (stack.vllmImage ?? stack.vllm_image) ?? undefined,
        monitoringMode: monitoring.mode || undefined,
        monitoringNamespace: text(monitoring.namespace) || undefined,
        grafanaNamespace: text(monitoring.grafanaNamespace ?? monitoring.grafana_namespace) || undefined,
        prometheusUrl: autoDiscovered.has('prometheusUrl') || autoDiscovered.has('prometheus_url')
            ? undefined
            : (rawPromUrl ?? undefined),
        grafanaUrl: autoDiscovered.has('grafanaUrl') || autoDiscovered.has('grafana_url')
            ? undefined
            : (rawGrafanaUrl ?? undefined),
        prometheusNodePort: autoDiscovered.has('prometheusNodePort') || autoDiscovered.has('prometheus_node_port')
            ? undefined
            : (rawPromNodePort === null || rawPromNodePort === undefined ? undefined : String(rawPromNodePort)),
        grafanaNodePort: autoDiscovered.has('grafanaNodePort') || autoDiscovered.has('grafana_node_port')
            ? undefined
            : (rawGrafanaNodePort === null || rawGrafanaNodePort === undefined ? undefined : String(rawGrafanaNodePort)),
        monitoringHost: autoDiscovered.has('host')
            ? undefined
            : (monitoring.host ?? undefined),
        installAcceleratorExporters: rawInstallExporters === undefined || rawInstallExporters === null
            ? undefined
            : Boolean(rawInstallExporters),
        storageKind,
        storageVolumeId: storage.volumeId ?? undefined,
        storageNamespace: storageKind ? (storage.namespace || undefined) : undefined,
        storageNamespaceMode: storageKind ? ((storage.namespaceMode ?? storage.namespace_mode) || undefined) : undefined,
        storageCapacity: storage.capacity ?? undefined,
        // Restore custom storage names; leave auto-named volumes blank so they
        // do not lock in a type-specific default (e.g. storage-local-disk).
        storageName,
        hostPath: storage.hostPath ?? undefined,
        nfsServer: storage.nfsServer ?? undefined,
        nfsPath: storage.nfsPath ?? undefined,
        storageAdoptExisting: storage.adoptExisting ?? undefined,
        storageAdoptSourceUnknown: storage.adoptExisting?.sourceSupplied === true ? true : undefined,
        storageAdoptSourceOrigin: storage.adoptExisting?.sourceOrigin ?? undefined,
        storageAdoptSourceVerified: storage.adoptExisting?.sourceVerified ?? undefined,
        secretNamespace: secret.secretNamespace || undefined,
        secretNamespaceMode: secret.secretNamespaceMode || undefined,
        secretName: secret.secretName || undefined,
        hfTokenExternal: text(secret.tokenSource).startsWith('existing-secret:')
            ? true
            : (text(secret.tokenSource) ? false : undefined),
        handoffNamespace: handoff.namespace || undefined,
        prewarmEnabled: cache.enabled === true,
        modelCacheEntryId: cache.entryId ?? undefined,
        repoId: cache.repoId ?? undefined,
        revision: cache.revision ?? undefined,
    };
}

/**
 * Where a resumed draft should reopen. A finished cluster shows the completed
 * Execute step; a plan whose Storage step was saved goes to Review. An early
 * partial plan (no storage yet) returns to the remembered configuration step,
 * never to Review, so the wizard cannot skip configuration. Committing a plan
 * on every step means "a plan exists" is not enough to infer "configured".
 * A draft remembered past onboarding without a plan reopens Onboard so its
 * namespace inspection and initial plan are saved before Gateway.
 */
export function resumeStepForPlan(plan, { finished = false, lastStep = null } = {}) {
    if (finished) return 'execute';
    const storageReady = Boolean(plan?.storage?.kind && plan.storage.kind !== 'none');
    if (plan && storageReady) return 'review';
    if (lastStep === 'basics') return 'basics';
    if (lastStep === 'onboard') return 'onboard';
    // The Model Cache step was merged into Storage; resume older drafts there.
    const normalized = lastStep === 'modelCache' ? 'storage' : lastStep;
    if (normalized && ['gateway', 'accelerator', 'versions', 'storage'].includes(normalized)) {
        return plan ? normalized : 'onboard';
    }
    return 'basics';
}

function hasNonEmptyPlan(plan) {
    return Boolean(plan && typeof plan === 'object' && Object.keys(plan).length > 0);
}

/**
 * True when an express plan has enough configured state to open Review.
 * A partial early plan (no storage, accelerators or HF source, or missing
 * namespace/monitoring sections) returns to the Basic step instead.
 */
export function expressPlanReadyForReview(plan, { draftHfTokenSaved = false } = {}) {
    if (!hasNonEmptyPlan(plan)) return false;
    const storage = plan.storage && typeof plan.storage === 'object' ? plan.storage : {};
    const storageKind = text(storage.kind);
    if (!storageKind || storageKind === 'none') return false;
    const accelerators = Array.isArray(plan.accelerators) ? plan.accelerators : [];
    if (accelerators.length === 0) return false;
    const secret = plan.hfTokenSecret || plan.hf_token_secret || {};
    const tokenSource = text(secret.tokenSource ?? secret.token_source);
    const existingSecret = tokenSource.startsWith('existing-secret:')
        && Boolean(text(tokenSource.slice('existing-secret:'.length)));
    if (!existingSecret && draftHfTokenSaved !== true) return false;
    const lensNamespace = text(plan.lensNamespace ?? plan.lens_namespace);
    const gateway = plan.gateway;
    const monitoring = plan.monitoring;
    if (!lensNamespace) return false;
    if (!gateway || typeof gateway !== 'object' || Object.keys(gateway).length === 0) return false;
    if (!monitoring || typeof monitoring !== 'object' || Object.keys(monitoring).length === 0) return false;
    return true;
}

/**
 * Resolve the mode and step a resumed wizard should open on. A finished cluster
 * always opens Execute in its remembered mode. Express opens Review only when
 * the saved plan is complete enough for review; partial early plans return to
 * the Basic step. Custom keeps the plan/step heuristic from `resumeStepForPlan`.
 */
export function resolveResumeSession({
    mode,
    step,
    plan,
    finished,
    draftHfTokenSaved = false,
} = {}) {
    const resumeMode = mode === 'express' ? 'express' : 'custom';
    if (finished) return { mode: resumeMode, step: 'execute' };
    if (resumeMode === 'express') {
        return {
            mode: 'express',
            step: expressPlanReadyForReview(plan, { draftHfTokenSaved }) ? 'review' : 'express',
        };
    }
    return {
        mode: 'custom',
        step: resumeStepForPlan(plan, { lastStep: step }),
    };
}

export function storageSpecValid(state = {}) {
    const namespace = text(state.lensNamespace) || text(state.storageNamespace);
    if (!storageNamespaceValid(namespace)) return false;
    // A retained Lens PVC/PV already has its source; an unreadable PV leaves the
    // source unknown, so the operator must supply the hostPath/NFS coordinates
    // before Model Cache serving Pods can mount the storage inline.
    if (text(state.storageAdoptExisting?.pvcName)) {
        if (!state.storageAdoptSourceUnknown) return true;
        if (state.storageKind === 'local-disk') return text(state.hostPath).startsWith('/');
        if (state.storageKind === 'nfs') {
            return Boolean(text(state.nfsServer) && text(state.nfsPath).startsWith('/'));
        }
        return false;
    }
    if (state.storageKind === 'local-disk') return text(state.hostPath).startsWith('/');
    if (state.storageKind === 'nfs') {
        return Boolean(text(state.nfsServer) && text(state.nfsPath).startsWith('/'));
    }
    return false;
}

/** Component states that prove an existing component can be reused as-is. */
export const REUSED_COMPONENT_STATES = new Set(['skipped-existing', 'running', 'installed']);

/**
 * True when the inspection proves the named component already exists and can be
 * reused. This is a component-wide check with no bundle context, so a versioned
 * CRD component whose overall verification is incomplete stays non-reusable here;
 * per-bundle reuse uses `reuseComponentLabel(..., { bundle })` instead.
 */
export function componentReused(inspection, componentKey) {
    const component = (inspection?.components || []).find((entry) => entry?.key === componentKey);
    if (component?.metadata?.versionVerified === false) return false;
    return Boolean(component && REUSED_COMPONENT_STATES.has(component.state));
}

/** Normalized Gateway candidates from an inspection (live list, chosen item, or legacy single Gateway). */
export function gatewayCandidatesFromInspection(inspection = {}) {
    const namespace = text(inspection.gatewayNamespace) || text(inspection.lensNamespace);
    const source = Array.isArray(inspection.gatewayCandidates) && inspection.gatewayCandidates.length
        ? inspection.gatewayCandidates
        : (Array.isArray(inspection.gateway?.candidates)
            ? inspection.gateway.candidates
            : (inspection.gateway ? [inspection.gateway] : []));
    return source
        .map((candidate) => ({
            name: text(candidate?.name),
            gatewayClassName: text(candidate?.gatewayClassName),
            provider: text(candidate?.provider),
            namespace: text(candidate?.namespace) || namespace,
            healthy: candidate?.healthy !== false,
        }))
        .filter((candidate) => candidate.name);
}

/** First healthy candidate whose controller maps to a known provider; never empty when candidates exist. */
export function preferredGatewayCandidate(candidates = []) {
    return candidates.find((candidate) => candidate.healthy && candidate.provider)
        || candidates.find((candidate) => candidate.provider)
        || candidates[0]
        || null;
}

const CAPACITY_UNIT_POWER = { K: 1, M: 2, G: 3, T: 4, P: 5, E: 6 };

/** Rough capacity rank matching the backend's candidate ordering (50Gi -> bytes). */
function capacityOrder(capacity) {
    const match = /^([0-9]+(?:\.[0-9]+)?)([KMGTPE])(i)?$/.exec(text(capacity));
    if (!match) return 0;
    const power = CAPACITY_UNIT_POWER[match[2]];
    const base = match[3] ? 1024 : 1000;
    return Math.trunc(Number(match[1]) * (base ** power));
}

/**
 * Unlabelled PVCs shown in the Storage picker. Unsuitable or unbound volumes
 * stay selectable but are never preselected.
 */
export function adoptableStorageCandidates(inspection = {}) {
    return (inspection.storageCandidates || [])
        .filter((candidate) => text(candidate?.pvcName) && !text(candidate?.ownerId))
        .map((candidate) => ({
            pvcName: text(candidate.pvcName),
            pvName: text(candidate.pvName),
            ownerId: text(candidate.ownerId),
            storageName: text(candidate.storageName) || text(candidate.pvcName),
            kind: text(candidate.kind),
            capacity: text(candidate.capacity),
            accessMode: text(candidate.accessMode),
            hostPath: text(candidate.hostPath),
            nfsServer: text(candidate.nfsServer),
            nfsPath: text(candidate.nfsPath),
            source: text(candidate.source) || 'unknown',
            sourceVerified: candidate.sourceVerified === true,
            sourceUnknown: !text(candidate.kind),
            readWriteMany: text(candidate.accessMode) === 'ReadWriteMany',
            modelCacheSuitable: candidate.modelCacheSuitable !== false,
            bound: candidate.bound !== false,
            createdAt: text(candidate.createdAt),
        }))
        // Backend order: ReadWriteMany first, then largest capacity.
        .sort((left, right) => Number(right.readWriteMany) - Number(left.readWriteMany)
            || capacityOrder(right.capacity) - capacityOrder(left.capacity)
            || String(left.createdAt).localeCompare(String(right.createdAt)));
}

/** The candidate the Storage step adopts unless the operator creates a new volume. */
export function preferredStorageCandidate(inspection = {}) {
    const candidates = adoptableStorageCandidates(inspection);
    // The backend already picked the best candidate (Lens-owned first, then the
    // best administrator-provided model-cache volume); it is the single source
    // of truth when present.
    const suggestion = inspection.suggestions?.storage?.adoptExisting;
    // The response also exposes the chosen storage candidate at top level;
    // fall back to it when an older/adjusted response omits the suggestion.
    const adopted = text(suggestion?.pvcName)
        ? suggestion
        : (text(inspection.storage?.pvcName) ? inspection.storage : null);
    if (text(adopted?.pvcName)) {
        const matching = candidates.find((candidate) => candidate.pvcName === adopted.pvcName);
        if (matching) return matching;
        const source = inspection.storage || {};
        const kind = text(source.kind) || text(adopted.kind);
        return {
            pvcName: text(adopted.pvcName),
            pvName: text(adopted.pvName),
            ownerId: text(adopted.ownerId),
            storageName: text(adopted.storageName) || text(adopted.pvcName),
            kind,
            capacity: text(adopted.capacity) || text(source.capacity),
            accessMode: text(adopted.accessMode) || text(source.accessMode),
            hostPath: text(source.hostPath),
            nfsServer: text(source.nfsServer),
            nfsPath: text(source.nfsPath),
            source: text(source.source) || 'unknown',
            sourceVerified: source.sourceVerified === true,
            sourceUnknown: !kind,
            readWriteMany: text(adopted.accessMode) === 'ReadWriteMany',
            modelCacheSuitable: true,
            bound: true,
            createdAt: text(adopted.createdAt),
        };
    }
    return candidates.find((candidate) => candidate.modelCacheSuitable && candidate.bound) || null;
}

// A matching CRD bundle is reusable even when the component as a whole also has
// outdated bundles; error, absent and unknown component states are not reusable.
const CRD_BUNDLE_REUSABLE_COMPONENT_STATES = new Set([
    'skipped-existing',
    'running',
    'installed',
    'outdated',
]);

/** Find the component carrying metadata for a CRD bundle, preferring the row's key. */
function crdBundleComponent(components, componentKey, bundle) {
    const preferred = components.find((entry) => entry?.key === componentKey) || null;
    if (!bundle) return { component: preferred, bundle: null };
    const ordered = [preferred, ...components.filter((entry) => entry !== preferred)];
    for (const entry of ordered) {
        if (!entry) continue;
        const info = entry.metadata?.bundles?.[bundle];
        if (info) return { component: entry, bundle: info };
    }
    return { component: preferred, bundle: null };
}

/** A short Stack-step label for a component the inspection proved already exists. */
export function reuseComponentLabel(inspection, componentKey, { bundle } = {}) {
    const components = inspection?.components || [];
    const { component, bundle: bundleInfo } = crdBundleComponent(components, componentKey, bundle);
    if (!component) return null;
    const metadata = component.metadata || {};
    if (bundleInfo) {
        if (bundleInfo.status !== 'match') return null;
        if (!CRD_BUNDLE_REUSABLE_COMPONENT_STATES.has(component.state)) return null;
    } else if (metadata.versionVerified === false || !REUSED_COMPONENT_STATES.has(component.state)) {
        return null;
    }
    const source = component.source || metadata.source;
    const verified = text(component.verifiedAt || metadata.verifiedAt).slice(0, 10);
    if (source === 'legacy-marker') {
        return verified ? `Reused (earlier admin handoff on ${verified})` : 'Reused (earlier admin handoff)';
    }
    if (source === 'admin-record') {
        return verified ? `Reused (verified by administrator on ${verified})` : 'Reused (verified by administrator)';
    }
    return 'Reused';
}

/**
 * Gateway-scoped reuse defaults. Only touches fields owned by the Gateway
 * namespace (mode, reused provider/name/class and ext_authz host); never
 * returns Lens-scoped monitoring, storage, HF, accelerator or inotify fields.
 */
export function applyGatewayNamespaceReuseDefaults(first = {}, second = undefined) {
    // Accept both (inspection) and the shared (state, inspection) form.
    const inspection = second === undefined ? first : second;
    if (!inspection || typeof inspection !== 'object') return {};
    const suggestions = inspection.suggestions || {};
    const gateway = suggestions.gateway || {};
    const lensExists = inspection.exists === true;
    const gatewayExists = typeof inspection.gatewayExists === 'boolean'
        ? inspection.gatewayExists
        : lensExists;
    const fields = { gatewayNamespaceMode: gatewayExists ? 'existing' : 'create' };
    if (gatewayExists) {
        // Several Gateways: preselect the first healthy one whose controller
        // maps to a known provider, so the operator never starts from an empty
        // picker.
        const gatewayCandidates = gatewayCandidatesFromInspection(inspection);
        const preferredGateway = gatewayCandidates.length > 1
            ? preferredGatewayCandidate(gatewayCandidates)
            : null;
        const gatewayProvider = preferredGateway?.provider || gateway.provider;
        const gatewayName = preferredGateway?.name || gateway.name;
        const gatewayClassName = preferredGateway?.gatewayClassName || gateway.gatewayClassName;
        if (gatewayProvider) fields.gatewayProvider = gatewayProvider;
        if (gatewayName) fields.gatewayName = gatewayName;
        if (gatewayClassName) fields.gatewayClassName = gatewayClassName;
    }
    // Mirror the namespace's Gateway: keep an authz host only when the
    // ext_authz Service already exists; otherwise clear the cluster default so
    // the reuse plan does not re-request the administrator-only install.
    // ``null`` means the inspection could not verify the object (for example a
    // 403). Only a proven true/false may change the current choice, so an
    // unreadable namespace never silently disables a component.
    if (gateway.authzPresent === true) {
        if (text(gateway.authzHost)) fields.gatewayAuthzHost = gateway.authzHost;
    } else if (gateway.authzPresent === false) {
        fields.gatewayAuthzHost = '';
    }
    return fields;
}

/**
 * Wizard fields for adopting one existing claim. This is the single writer of
 * the adopt field set, shared by automatic inspection defaults and the explicit
 * storage picker. `storageAdoptExisting.capacity` carries only a size the claim
 * reported; `storageCapacity` always records the size the plan applies (the
 * reported size when usable, otherwise the nominal default). Fields the claim
 * does not provide stay absent so callers decide whether to keep or clear them.
 */
export function storageReuseFields(candidate = {}, { lensNamespace = '' } = {}) {
    const pvcName = text(candidate?.pvcName);
    if (!pvcName) return {};
    const kind = text(candidate.kind);
    const reportedCapacity = text(candidate.capacity);
    const storageName = text(candidate.storageName);
    return {
        storageAdoptExisting: {
            pvcName,
            ...(text(candidate.pvName) ? { pvName: text(candidate.pvName) } : {}),
            ...(text(candidate.ownerId) ? { ownerId: text(candidate.ownerId) } : {}),
            ...(storageName ? { storageName } : {}),
            ...(reportedCapacity ? { capacity: reportedCapacity } : {}),
            ...(text(candidate.accessMode) ? { accessMode: text(candidate.accessMode) } : {}),
        },
        // The PV source is unreadable when the inspection could not determine
        // the kind/hostPath; the Storage step then asks the operator for it.
        storageAdoptSourceUnknown: !kind,
        storageAdoptSourceOrigin: text(candidate.source) || 'unknown',
        storageAdoptSourceVerified: candidate.sourceVerified === true,
        storageKind: kind || 'local-disk',
        storageNamespace: text(lensNamespace),
        storageNamespaceMode: 'existing',
        // The backend requires a capacity for every planned volume; an
        // auto-adopted claim whose size is unreadable still records the
        // nominal default, and a valid measured size always wins.
        storageCapacity: CAPACITY_PATTERN.test(reportedCapacity)
            ? reportedCapacity
            : STORAGE_DEFAULT_CAPACITY,
        ...(storageName ? { storageName } : {}),
        ...(text(candidate.hostPath) ? { hostPath: text(candidate.hostPath) } : {}),
        ...(text(candidate.nfsServer) ? { nfsServer: text(candidate.nfsServer) } : {}),
        ...(text(candidate.nfsPath) ? { nfsPath: text(candidate.nfsPath) } : {}),
    };
}

/**
 * Map an inspection response to wizard fields. Only proven values are applied;
 * the user can still change any of them afterwards. Lens-scoped fields follow
 * the Lens namespace evidence, while Gateway-scoped fields follow the Gateway
 * namespace evidence.
 */
export function applyReuseDefaults(state = {}, inspection = {}) {
    if (!inspection || typeof inspection !== 'object') return {};
    const lensExists = inspection.exists === true;
    const gatewayExists = typeof inspection.gatewayExists === 'boolean'
        ? inspection.gatewayExists
        : lensExists;
    if (!lensExists && !gatewayExists) return {};
    const suggestions = inspection.suggestions || {};
    const monitoring = suggestions.monitoring || {};
    const hf = suggestions.hfTokenSecret || {};
    const lensNamespace = text(state.lensNamespace);
    const fields = {};
    if (lensExists) {
        // The inspected Lens namespace existed before Lens; the plan must never
        // create or overwrite it.
        fields.lensNamespaceReused = true;
        // The wizard selects one access mode per accelerator; keep the first
        // suggested mode when an inspection lists several for one vendor.
        const selected = {};
        for (const accelerator of suggestions.accelerators || []) {
            if (!accelerator?.vendor || !accelerator?.mode || selected[accelerator.vendor]) continue;
            selected[accelerator.vendor] = [accelerator.mode];
        }
        if (suggestions.imagePrepullEnabled === true || suggestions.imagePrepullEnabled === false) {
            fields.imagePrepullEnabled = suggestions.imagePrepullEnabled;
        }
        if (monitoring.mode) fields.monitoringMode = monitoring.mode;
        if (monitoring.namespace) {
            fields.monitoringNamespace = monitoring.namespace === lensNamespace ? '' : monitoring.namespace;
        }
        if (monitoring.grafanaNamespace) {
            const parent = monitoring.namespace || lensNamespace;
            fields.grafanaNamespace = monitoring.grafanaNamespace === parent ? '' : monitoring.grafanaNamespace;
        }
        // No stack in the literal "monitoring" namespace but a readable Prometheus
        // exists elsewhere: preselect that existing stack instead of installing a
        // new managed one. The operator can still change the namespace or opt out.
        if (!monitoring.mode) {
            const rawCandidates = (inspection.monitoringCandidates || [])
                .map((candidate) => ({
                    namespace: text(candidate?.namespace),
                    name: text(candidate?.name),
                    source: text(candidate?.source),
                }))
                .filter((candidate) => candidate.namespace);
            const defaultMonitoringPresent = rawCandidates.some((candidate) => candidate.namespace === 'monitoring');
            const elsewhere = rawCandidates.find((candidate) => candidate.namespace !== 'monitoring');
            if (!defaultMonitoringPresent && elsewhere) {
                fields.monitoringMode = 'existing';
                fields.monitoringNamespace = elsewhere.namespace === lensNamespace ? '' : elsewhere.namespace;
            }
        }
        if (Object.keys(selected).length) fields.selectedAccelerators = selected;
        const tokenSource = text(hf.tokenSource);
        const tokenName = tokenSource.startsWith('existing-secret:')
            ? tokenSource.slice('existing-secret:'.length)
            : '';
        const detectedSecretName = text(hf.secretName) || tokenName || text(inspection.hfSecret?.name);
        const hasExistingSecret = tokenSource.startsWith('existing-secret:') || Boolean(text(inspection.hfSecret?.name));
        if (hasExistingSecret && detectedSecretName) {
            fields.hfTokenExternal = true;
            fields.secretName = detectedSecretName;
            fields.secretNamespace = text(hf.secretNamespace)
                || text(inspection.hfSecret?.namespace)
                || lensNamespace;
            fields.secretNamespaceMode = 'existing';
        }
        // The backend suggestion is the single source of truth; otherwise adopt the
        // best suitable unlabelled PVC. An unreadable PV source still defaults to
        // adoption, with the hostPath/NFS prompt left visible.
        const storageCandidate = preferredStorageCandidate(inspection);
        if (storageCandidate) {
            Object.assign(fields, storageReuseFields(storageCandidate, { lensNamespace }));
        }
    }
    return {
        ...fields,
        ...applyGatewayNamespaceReuseDefaults(inspection),
    };
}

const STORAGE_REUSE_FIELD_KEYS = Object.freeze([
    'storageAdoptExisting',
    'storageAdoptSourceUnknown',
    'storageAdoptSourceOrigin',
    'storageAdoptSourceVerified',
    'storageKind',
    'storageNamespace',
    'storageNamespaceMode',
    'storageCapacity',
    'storageName',
    'hostPath',
    'nfsServer',
    'nfsPath',
]);

/** True when the resumed plan has no configured storage volume yet. */
export function resumedStorageUnconfigured(fields = {}) {
    return !text(fields.storageKind) && !text(fields.storageAdoptExisting?.pvcName);
}

/**
 * Storage-only reuse defaults for a resumed draft. Saved plan values for
 * gateway/monitoring/HF/accelerators are never replaced.
 */
export function missingStorageReuseFields(resumedFields = {}, inspection = {}, { lensNamespace = '' } = {}) {
    if (!resumedStorageUnconfigured(resumedFields)) return {};
    if (!inspection || inspection.exists !== true) return {};
    if (!text(lensNamespace)) return {};
    const fields = applyReuseDefaults({ lensNamespace }, inspection);
    if (!fields.storageAdoptExisting) return {};
    const picked = {};
    for (const key of STORAGE_REUSE_FIELD_KEYS) {
        if (fields[key] !== undefined) picked[key] = fields[key];
    }
    return picked;
}

const HF_REUSE_FIELD_KEYS = Object.freeze([
    'hfTokenExternal',
    'secretName',
    'secretNamespace',
    'secretNamespaceMode',
]);

const MONITORING_REUSE_FIELD_KEYS = Object.freeze([
    'monitoringMode',
    'monitoringNamespace',
    'grafanaNamespace',
    'prometheusUrl',
    'grafanaUrl',
    'prometheusNodePort',
    'grafanaNodePort',
    'monitoringHost',
    'installAcceleratorExporters',
]);

function scopeFlag(scopes, name) {
    if (!scopes) return false;
    if (Array.isArray(scopes)) return scopes.includes(name);
    if (scopes instanceof Set) return scopes.has(name);
    if (typeof scopes === 'object') return scopes[name] === true;
    return false;
}

function acceleratorSelectionExplicit(state = {}) {
    const source = text(state.acceleratorSelectionSource);
    if (source) return source === 'user' || source === 'resume';
    return state.acceleratorSelectionTouched === true
        || state.selectedAcceleratorsTouched === true;
}

function hfManualOverride(state = {}) {
    return state.hfTokenManual === true || Boolean(text(state.hfToken));
}

function hasExplicitStorageInput(state = {}) {
    if (!state || typeof state !== 'object') return false;
    return state.storageEdited === true || state.storageTouched === true;
}

function expressReuseKeyApplicable(state = {}, key) {
    const base = state && typeof state === 'object' ? state : {};
    if (key === 'gatewayAuthzHost') return true;
    if (MONITORING_REUSE_FIELD_KEYS.includes(key)) {
        if (scopeFlag(base.reuseScopeOverrides, 'monitoring')) return false;
        if (key === 'monitoringNamespace' && base.monitoringNamespaceEdited === true) return false;
        if (key === 'grafanaNamespace' && base.grafanaNamespaceEdited === true) return false;
        if (key === 'monitoringMode' && base.monitoringModeEdited === true) return false;
        return true;
    }
    if (key === 'selectedAccelerators') {
        return !scopeFlag(base.reuseScopeOverrides, 'accelerators')
            && !acceleratorSelectionExplicit(base);
    }
    if (HF_REUSE_FIELD_KEYS.includes(key)) {
        return !scopeFlag(base.reuseScopeOverrides, 'hfSecret')
            && !hfManualOverride(base);
    }
    if (STORAGE_REUSE_FIELD_KEYS.includes(key)) {
        return !scopeFlag(base.reuseScopeOverrides, 'storage')
            && !hasExplicitStorageInput(base);
    }
    return true;
}

/**
 * Merge inspection reuse fields into an express wizard state. Express mode keeps
 * explicit user edits per value flag/scope override while gateway
 * identity/authz, HF Secret reuse, Lens namespace reuse and auto-supported
 * scopes follow the inspection like
 * `applyReuseDefaults`/`applyGatewayNamespaceReuseDefaults`. An empty
 * `gatewayAuthzHost` always applies (reusing a namespace without ext_authz
 * explicitly clears the cluster default). Storage fields already touched by the
 * operator are preserved as a group. Unknown applied keys pass through.
 */
export function mergeExpressAppliedFields(state = {}, appliedFields = {}) {
    const base = state && typeof state === 'object' ? state : {};
    const applied = appliedFields && typeof appliedFields === 'object' ? appliedFields : {};
    const merged = { ...base };
    for (const [key, value] of Object.entries(applied)) {
        if (value === undefined) continue;
        if (!expressReuseKeyApplicable(base, key)) continue;
        merged[key] = value;
    }
    return merged;
}

/**
 * Resolve the express Gateway ext_authz host without issuing a request: an
 * applied inspection value (including an explicit empty string), then the
 * current state, then the cluster record, then the first discovered host.
 */
export function resolveExpressAuthzHost({
    currentState,
    appliedFields,
    cluster,
    listHosts,
} = {}) {
    if (
        appliedFields
        && typeof appliedFields === 'object'
        && Object.prototype.hasOwnProperty.call(appliedFields, 'gatewayAuthzHost')
        && appliedFields.gatewayAuthzHost !== undefined
    ) {
        return String(appliedFields.gatewayAuthzHost ?? '');
    }
    const stateHost = text(currentState?.gatewayAuthzHost);
    if (stateHost) return stateHost;
    const clusterHost = text(cluster?.gatewayAuthzHost);
    if (clusterHost) return clusterHost;
    const firstHost = Array.isArray(listHosts) ? text(listHosts[0]) : '';
    return firstHost || '';
}

/**
 * Mode switching is always allowed before a cluster draft exists. With a draft
 * it stays available only while the draft is unfinished, not finalizing, and
 * execution is not blocked.
 */
export function canSwitchMode({
    hasCluster = false,
    draft,
    finishing = false,
    executionBlocked = false,
} = {}) {
    if (!hasCluster) return true;
    return draft !== false && !finishing && !executionBlocked;
}

const EXPRESS_HIDDEN_CUSTOM_FIELD_CHECKS = Object.freeze([
    ['description', (state) => Boolean(text(state.description))],
    ['proxyMode', (state) => {
        const mode = text(state.proxyMode);
        return Boolean(mode) && mode !== 'auto';
    }],
    ['httpProxy', (state) => Boolean(text(state.httpProxy))],
    ['httpsProxy', (state) => Boolean(text(state.httpsProxy))],
    ['noProxy', (state) => Boolean(text(state.noProxy))],
    ['monitoringMode', (state) => Boolean(text(state.monitoringMode))],
    ['gatewayProvider', (state) => Boolean(text(state.gatewayProvider))],
    ['gatewayName', (state) => Boolean(text(state.gatewayName))],
    ['gatewayClassName', (state) => Boolean(text(state.gatewayClassName))],
    ['gatewayPort', (state) => Boolean(text(state.gatewayPort))],
    ['gatewayServiceType', (state) => Boolean(text(state.gatewayServiceType))],
    ['gatewayPublicUrl', (state) => Boolean(text(state.gatewayPublicUrl))],
    ['gatewayAuthzHost', (state) => Boolean(text(state.gatewayAuthzHost))],
    ['vllmImage', (state) => Boolean(text(state.vllmImage))],
    ['prewarmEnabled', (state) => state.prewarmEnabled === true],
    ['repoId', (state) => Boolean(text(state.repoId))],
]);

/**
 * Summarize a mode switch for the confirmation dialog.
 *
 * `kept` lists non-empty state field keys that the target mode preserves but
 * does not display (custom -> express hides custom-only controls such as the
 * description, a non-auto proxy, monitoring mode, gateway identity and image
 * overrides). `reset` lists the extra target-mode step ids the operator will be
 * asked to edit (express -> custom expands Gateway, Accelerator, llm-d stack and
 * Model Storage again). Same-mode or unknown transitions return empty lists.
 */
export function modeSwitchDiff(fromMode, toMode, state = {}) {
    if (fromMode === toMode) return { kept: [], reset: [] };
    const source = state && typeof state === 'object' ? state : {};
    if (toMode === 'express') {
        return {
            kept: EXPRESS_HIDDEN_CUSTOM_FIELD_CHECKS
                .filter(([, isPresent]) => isPresent(source))
                .map(([key]) => key),
            reset: [],
        };
    }
    if (fromMode === 'express' && toMode === 'custom') {
        // Steps that custom mode asks for in addition to the shared basics,
        // onboard, review and execute steps.
        return {
            kept: [],
            reset: ['gateway', 'accelerator', 'versions', 'storage'],
        };
    }
    return { kept: [], reset: [] };
}

/**
 * HF token Secret reuse defaults for a resumed draft that still plans to create
 * its Secret and has no saved draft token. Saved gateway/monitoring/storage/
 * accelerator fields are never replaced.
 */
export function missingHfSecretReuseFields(
    resumedFields = {},
    inspection = {},
    { lensNamespace = '', draftHfTokenSaved = false } = {},
) {
    if (resumedFields.hfTokenExternal === true) return {};
    if (draftHfTokenSaved) return {};
    if (!inspection || inspection.exists !== true) return {};
    if (!text(lensNamespace)) return {};
    const fields = applyReuseDefaults({ lensNamespace }, inspection);
    if (fields.hfTokenExternal !== true || !text(fields.secretName)) return {};
    const picked = {};
    for (const key of HF_REUSE_FIELD_KEYS) {
        if (fields[key] !== undefined) picked[key] = fields[key];
    }
    return picked;
}

/**
 * Whether a fresh inspection should discard previously applied reuse fields.
 * A namespace that never proved reuse must not wipe inputs the operator filled
 * in; only losing earlier reuse evidence invalidates them.
 */
export function shouldResetReuseForInspection(previousInspection, inspection) {
    return inspection?.exists !== true && previousInspection?.exists === true;
}

/**
 * Identity of one namespace inspection (cluster + trimmed Lens namespace +
 * effective Gateway namespace). The wizard caches it so Back -> Next does not
 * re-run the inspection or overwrite later-step edits or an explicit reuse
 * opt-out for the same namespaces.
 */
export function reuseInspectionKey(clusterId, lensNamespace, gatewayNamespace = '') {
    const id = text(clusterId);
    const lensTarget = text(lensNamespace);
    if (!id || !lensTarget) return null;
    const gatewayTarget = text(gatewayNamespace) || lensTarget;
    return `${id}\u0000${lensTarget}\u0000${gatewayTarget}`;
}

/**
 * Namespace facts to keep when the operator opts out of reuse defaults. The
 * namespaces still predate Lens, so the plan must never try to create them,
 * but their reusable contents are not adopted.
 */
export function reuseNamespaceFactFields(inspection) {
    if (!inspection || typeof inspection !== 'object') return {};
    const lensExists = inspection.exists === true;
    const gatewayKnown = typeof inspection.gatewayExists === 'boolean';
    if (typeof inspection.exists !== 'boolean' && !gatewayKnown) return {};
    const gatewayExists = gatewayKnown ? inspection.gatewayExists : lensExists;
    const fields = { gatewayNamespaceMode: gatewayExists ? 'existing' : 'create' };
    if (lensExists) fields.lensNamespaceReused = true;
    return fields;
}

/** Steps whose inputs reuse defaults filled in, in wizard order. */
export function reuseAffectedScopes(reuse = {}) {
    if (!reuse || typeof reuse !== 'object') return [];
    const scopes = [];
    if (reuse.gateway || reuse.authz) scopes.push('Gateway');
    if (reuse.accelerators) scopes.push('Accelerator');
    if (reuse.monitoring) scopes.push('Monitoring');
    if (reuse.hfSecret) scopes.push('HF token');
    if (reuse.storage) scopes.push('Model Storage');
    return scopes;
}

/** True when the deletion preview warns that Lens did not create the Lens namespace. */
export function deletionKeepsLensNamespace(preview) {
    return (preview?.warnings || []).some(
        (warning) => warning?.code === 'lens_namespace_preexisting',
    );
}

/**
 * True when the deletion preview warns that the Gateway namespace is kept:
 * it predates Lens or is a protected cluster namespace.
 */
export function deletionKeepsGatewayNamespace(preview) {
    return (preview?.warnings || []).some(
        (warning) => warning?.code === 'gateway_namespace_preexisting'
            || warning?.code === 'gateway_namespace_protected',
    );
}

/**
 * Empty reuse summaries: every scope is either not proven reusable (`null`),
 * has no candidates (`[]`) or no known provider (`false`).
 */
export function emptyReuseSummaries() {
    return {
        gateway: null,
        gatewayCandidates: [],
        gatewayProviderKnown: false,
        authz: null,
        inotify: null,
        accelerators: null,
        monitoring: null,
        monitoringCandidates: [],
        hfSecret: null,
        storage: null,
        storageCandidates: [],
    };
}

/**
 * What a namespace inspection proves the wizard can reuse, and therefore show
 * as a compact read-only summary instead of its inputs. An item is null when it
 * is not proven reusable (missing, unhealthy, or unverifiable) and the wizard
 * must keep asking for it.
 */
export function reuseSummaries(inspection = {}) {
    if (!inspection || typeof inspection !== 'object') return emptyReuseSummaries();
    const lensExists = inspection.exists === true;
    const gatewayExists = typeof inspection.gatewayExists === 'boolean'
        ? inspection.gatewayExists
        : lensExists;
    if (!lensExists && !gatewayExists) return emptyReuseSummaries();
    const suggestions = inspection.suggestions || {};
    const namespace = text(inspection.lensNamespace);
    const gatewayNamespace = text(inspection.gatewayNamespace) || namespace;
    const gatewaySuggestion = suggestions.gateway || {};

    const candidateList = gatewayExists ? gatewayCandidatesFromInspection(inspection) : [];
    const gatewayProviderKnown = gatewayExists
        && gatewaySuggestion.providerKnown !== false
        && Boolean(text(gatewaySuggestion.provider));
    const reusableCandidate = gatewayProviderKnown && candidateList.length === 1 ? candidateList[0] : null;
    const suggestedProvider = text(gatewaySuggestion.provider);
    const gatewayClassName = reusableCandidate?.gatewayClassName || text(gatewaySuggestion.gatewayClassName);
    // A single healthy Gateway with a known provider is reused as-is; several
    // candidates or an unknown controller keep the picker/manual inputs.
    const gateway = gatewayExists
        && reusableCandidate
        && componentReused(inspection, `gateway:${suggestedProvider}`)
        ? {
            provider: suggestedProvider,
            name: reusableCandidate.name || text(gatewaySuggestion.name),
            namespace: reusableCandidate.namespace,
            ...(gatewayClassName ? { gatewayClassName } : {}),
        }
        : null;

    const authz = gatewayExists && componentReused(inspection, 'gateway.authz')
        ? { namespace: gatewayNamespace, host: text(gatewaySuggestion.authzHost) }
        : null;

    const inotify = lensExists && componentReused(inspection, 'inotify')
        ? { namespace }
        : null;

    const acceleratorItems = lensExists
        ? (suggestions.accelerators || [])
            .filter((entry) => text(entry?.vendor) && text(entry?.mode))
            .map((entry) => ({ vendor: entry.vendor, mode: entry.mode }))
        : [];
    const accelerators = acceleratorItems.length > 0 && acceleratorItems.every(
        (entry) => componentReused(inspection, `accelerator:${entry.vendor}:${entry.mode}`),
    )
        ? { namespace, items: acceleratorItems }
        : null;

    const monitoringSuggestion = suggestions.monitoring || {};
    const monitoring = lensExists
        && monitoringSuggestion.mode === 'existing'
        && componentReused(inspection, 'monitoring')
        ? {
            namespace: text(monitoringSuggestion.namespace) || namespace,
            grafanaNamespace: text(monitoringSuggestion.grafanaNamespace)
                || text(monitoringSuggestion.namespace)
                || namespace,
            grafanaReused: componentReused(inspection, 'monitoring.grafana'),
        }
        : null;
    // The default "monitoring" namespace needs no suggestion; offer the others.
    const monitoringCandidates = lensExists
        ? (inspection.monitoringCandidates || [])
            .map((candidate) => ({
                namespace: text(candidate?.namespace),
                name: text(candidate?.name),
                source: text(candidate?.source),
            }))
            .filter((candidate) => candidate.namespace && candidate.namespace !== 'monitoring')
        : [];

    const hfTokenSuggestion = suggestions.hfTokenSecret || {};
    const hfTokenSource = text(hfTokenSuggestion.tokenSource);
    const hfExisting = lensExists
        && (
            hfTokenSource.startsWith('existing-secret:')
            || Boolean(text(inspection.hfSecret?.name))
        );
    const hfName = text(hfTokenSuggestion.secretName)
        || (hfTokenSource.startsWith('existing-secret:') ? hfTokenSource.slice('existing-secret:'.length) : '')
        || text(inspection.hfSecret?.name);
    const hfSecret = hfExisting && hfName
        ? {
            name: hfName,
            namespace: text(inspection.hfSecret?.namespace)
                || text(hfTokenSuggestion.secretNamespace)
                || namespace,
        }
        : null;

    const adopt = suggestions.storage?.adoptExisting
        || (text(inspection.storage?.pvcName) ? inspection.storage : null);
    const storageSource = inspection.storage || {};
    const storageCapacity = text(adopt?.capacity) || text(storageSource.capacity);
    // Only a readable source is required: a claim that reports no size is still
    // adopted, and the summary prints "size unknown" plus the recorded nominal.
    const storage = lensExists
        && text(adopt?.pvcName)
        && text(storageSource.kind)
        ? {
            pvcName: adopt.pvcName,
            kind: storageSource.kind,
            capacity: storageCapacity,
            namespace,
            storageName: text(adopt.storageName),
            sourceVerified: storageSource.sourceVerified === true,
            sourceOrigin: text(storageSource.source),
        }
        : null;
    // Unlabelled PVCs are adopted by default; an unreadable PV source still
    // defaults to adoption and keeps the hostPath/NFS prompt.
    const storageCandidates = lensExists ? adoptableStorageCandidates(inspection) : [];

    return {
        gateway,
        gatewayCandidates: candidateList,
        gatewayProviderKnown,
        authz,
        inotify,
        accelerators,
        monitoring,
        monitoringCandidates,
        hfSecret,
        storage,
        storageCandidates,
    };
}

// Reuse summaries are grouped by the namespace scope that produced them. The
// Gateway group is identified by the full namespace pair; the Lens namespace
// group by the Lens-namespace key. Within the Lens group, each reusable item
// also has its own applied marker so a scope can be overridden or cleared
// without hiding the other scopes.
const REUSE_GATEWAY_SCOPE_FIELDS = Object.freeze([
    'gateway',
    'gatewayCandidates',
    'gatewayProviderKnown',
    'authz',
]);
const REUSE_SCOPE_FIELDS = Object.freeze({
    inotify: Object.freeze(['inotify']),
    accelerators: Object.freeze(['accelerators']),
    monitoring: Object.freeze(['monitoring', 'monitoringCandidates']),
    hfSecret: Object.freeze(['hfSecret']),
    storage: Object.freeze(['storage', 'storageCandidates']),
});
const REUSE_LENS_SCOPE_FIELDS = Object.freeze(
    Object.values(REUSE_SCOPE_FIELDS).flat(),
);

/**
 * Hide the summary groups whose defaults are no longer applied, restoring that
 * group's empty values so every `.length`, truthiness and `?.` call site keeps
 * working. Applied groups are returned as inspected. Per-item flags default to
 * the Lens namespace flag for backwards compatibility with callers that only
 * track the Lens/Gateway namespace markers.
 */
export function reuseSummariesForAppliedScopes(
    summaries = {},
    {
        gateway = false,
        lens = false,
        inotify,
        accelerators,
        monitoring,
        hfSecret,
        storage,
    } = {},
) {
    const empty = emptyReuseSummaries();
    const result = { ...empty, ...(summaries || {}) };
    const lensApplied = Boolean(lens);
    if (!gateway) {
        for (const key of REUSE_GATEWAY_SCOPE_FIELDS) result[key] = empty[key];
    }
    if (!lensApplied) {
        for (const key of REUSE_LENS_SCOPE_FIELDS) result[key] = empty[key];
        return result;
    }
    const scopeApplied = (flag) => flag === undefined ? true : Boolean(flag);
    const flags = { inotify, accelerators, monitoring, hfSecret, storage };
    for (const [scope, keys] of Object.entries(REUSE_SCOPE_FIELDS)) {
        if (scopeApplied(flags[scope])) continue;
        for (const key of keys) result[key] = empty[key];
    }
    return result;
}

/**
 * The summaries and notice state that describe the reuse decision which produced
 * the fields currently on screen. A scope is summarised only while the evidence
 * matches the current namespaces, its applied marker is set and it is not
 * overridden: the Lens namespace by Lens-namespace key, the Gateway scope by
 * the full pair key. Evidence alone never re-derives a summary after a reset or
 * a namespace change.
 */
export function reuseDisplay({
    evidence = {},
    applied = {},
    lensKey = null,
    pairKey = null,
    optedOut = false,
    clearedScopes = [],
    overriddenScopes = null,
    reuseAppliedScopes = undefined,
} = {}) {
    const lensApplied = Boolean(lensKey) && applied?.lensKey === lensKey;
    const gatewayApplied = Boolean(pairKey) && applied?.pairKey === pairKey;
    const markersProvided = reuseAppliedScopes !== undefined && reuseAppliedScopes !== null;
    const markerHasKey = (scope) => {
        if (Array.isArray(reuseAppliedScopes)) return reuseAppliedScopes.includes(scope);
        if (reuseAppliedScopes instanceof Set) return reuseAppliedScopes.has(scope);
        return typeof reuseAppliedScopes === 'object'
            && Object.prototype.hasOwnProperty.call(reuseAppliedScopes, scope);
    };
    const scopeMarker = (scope, fallback) => (
        markersProvided ? scopeFlag(reuseAppliedScopes, scope) : fallback
    );
    const override = (scope) => scopeFlag(overriddenScopes, scope);
    const lensScopeApplied = scopeMarker('lens', lensApplied) && !override('lens');
    const gatewayScopeApplied = scopeMarker('gateway', gatewayApplied) && !override('gateway');
    const applicable = (scope) => lensScopeApplied
        && scopeMarker(scope, true)
        && !override(scope);
    const monitoringShown = applicable('monitoring');
    const acceleratorsShown = applicable('accelerators');
    const hfSecretShown = applicable('hfSecret');
    const storageShown = applicable('storage');
    // The reconcile markers track the scopes that carry wizard fields; the
    // inotify summary follows the Lens scope unless an explicit marker or
    // override is supplied.
    const inotifyShown = lensScopeApplied
        && (markersProvided && markerHasKey('inotify')
            ? scopeFlag(reuseAppliedScopes, 'inotify')
            : true)
        && !override('inotify');
    const summaries = reuseSummariesForAppliedScopes(evidence, {
        gateway: gatewayScopeApplied,
        lens: lensScopeApplied,
        inotify: inotifyShown,
        monitoring: monitoringShown,
        accelerators: acceleratorsShown,
        hfSecret: hfSecretShown,
        storage: storageShown,
    });
    const reused = lensScopeApplied || gatewayScopeApplied;
    return {
        summaries,
        banner: {
            state: reused ? 'reused' : 'cleared',
            scopes: reused
                ? reuseAffectedScopes(summaries)
                : (Array.isArray(clearedScopes) ? clearedScopes : []),
            remembered: optedOut === true,
        },
    };
}

/**
 * Wizard fields to restore when the Lens namespace changes. Reuse evidence is
 * scoped to the namespace it came from; carrying those values into another
 * namespace would plan objects that do not exist there.
 */
export function reuseResetFields({
    lensHosts = [],
    lensNamespace = '',
    gatewayNamespace = '',
} = {}) {
    const previousLensNamespace = text(lensNamespace);
    const explicitGatewayNamespace = text(gatewayNamespace);
    // Keep a distinct explicit Gateway namespace; a follow/equal value clears
    // so it follows the new Lens namespace.
    const keepGatewayNamespace = Boolean(explicitGatewayNamespace)
        && (!previousLensNamespace || explicitGatewayNamespace !== previousLensNamespace);
    return {
        hfTokenExternal: false,
        gatewayProvider: 'istio',
        gatewayName: '',
        gatewayClassName: '',
        gatewayNamespace: keepGatewayNamespace ? explicitGatewayNamespace : '',
        gatewayNamespaceMode: 'create',
        gatewayAuthzHost: lensHosts[0] || '',
        lensNamespaceReused: false,
        selectedAccelerators: {},
        monitoringMode: 'managed',
        monitoringNamespace: '',
        grafanaNamespace: '',
        prometheusUrl: '',
        grafanaUrl: '',
        prometheusNodePort: '',
        grafanaNodePort: '',
        monitoringHost: '',
        installAcceleratorExporters: true,
        secretName: LENS_HF_SECRET_NAME,
        secretNamespace: '',
        secretNamespaceMode: '',
        storageAdoptExisting: null,
        storageAdoptSourceUnknown: false,
        storageAdoptSourceOrigin: '',
        storageAdoptSourceVerified: false,
        storageKind: 'local-disk',
        storageVolumeId: '',
        storageNamespace: '',
        storageNamespaceMode: '',
        storageCapacity: '',
        storageName: '',
        hostPath: '',
        nfsServer: '',
        nfsPath: '',
    };
}

export function hfTokenSecretValid(state = {}) {
    const namespace = state.hfTokenExternal
        ? text(state.secretNamespace)
        : (text(state.lensNamespace) || text(state.secretNamespace));
    const name = state.hfTokenExternal ? text(state.secretName) : LENS_HF_SECRET_NAME;
    return Boolean(
        namespace
        && name
        && (text(state.hfToken) || state.hfTokenSaved || state.hfTokenExternal),
    );
}

/** Whether the HF token requirement is satisfied for Preflight, Review, Execute or Resume. */
export function hfTokenSatisfiedForRun(state = {}) {
    return Boolean(
        text(state.hfToken)
        || state.hfTokenSaved
        || state.hfTokenExternal
        || Boolean(state.executionCompleted)
        || operationDone(
            operationLedgerForRun(state.operationLedger, { hasToken: Boolean(state.hasExecutionToken) }),
            'cache.hf-secret',
        ),
    );
}

export function modelCacheStepValid(state = {}) {
    if (!hfTokenSecretValid(state)) return false;
    if (!state.prewarmEnabled) return true;
    return REPO_ID_PATTERN.test(text(state.repoId)) && Boolean(text(state.revision));
}

function hasControlChar(str) {
    for (let i = 0; i < str.length; i += 1) {
        const code = str.charCodeAt(i);
        if (code < 32 || code === 127) return true;
    }
    return false;
}

function parseMonitoringNodePort(raw, label) {
    const rawText = text(raw);
    if (!rawText) return { value: null, error: '' };
    if (!/^\d+$/.test(rawText)) {
        return { value: null, error: `${label} must be an integer between 30000 and 32767.` };
    }
    const port = Number(rawText);
    if (!Number.isInteger(port) || port < 30000 || port > 32767) {
        return { value: null, error: `${label} must be between 30000 and 32767.` };
    }
    return { value: port, error: '' };
}

function validateMonitoringUrl(raw, label) {
    const str = String(raw ?? '');
    if (hasControlChar(str)) {
        return `${label} must not contain control characters.`;
    }
    const trimmed = str.trim();
    if (!trimmed) {
        return '';
    }
    if (/\s/.test(trimmed) || trimmed.includes('\\')) {
        return `${label} must not contain whitespace or backslashes.`;
    }
    if (trimmed.includes('?') || trimmed.includes('#')) {
        return `${label} must not include query parameters or fragments.`;
    }
    let parsed;
    try {
        parsed = new URL(trimmed);
    } catch {
        return `${label} must be a valid http:// or https:// URL.`;
    }
    if (parsed.protocol !== 'http:' && parsed.protocol !== 'https:') {
        return `${label} must use http:// or https://.`;
    }
    if (parsed.username || parsed.password) {
        return `${label} must not include embedded credentials.`;
    }
    if (!parsed.hostname) {
        return `${label} must include a hostname.`;
    }
    if (parsed.hostname.includes('%')) {
        return `${label} must not include a zone ID.`;
    }
    if (parsed.port === '0') {
        return `${label} port must be between 1 and 65535.`;
    }
    return '';
}

/** Return an actionable error message for the wizard's monitoring section, or empty string when valid. */
export function monitoringValidationError(state = {}) {
    const namespace = text(state.monitoringNamespace) || text(state.lensNamespace);
    if (namespace && (namespace.length > 63 || !DNS1123_LABEL_PATTERN.test(namespace))) {
        return 'Monitoring namespace must be a valid DNS-1123 label (lowercase letters, numbers, and hyphens, max 63 characters).';
    }
    if (namespace.startsWith(LENS_NAMESPACE_POOL_PREFIX)) {
        return `${LENS_NAMESPACE_POOL_PREFIX}* namespaces are reserved for Lens deployments. Choose another monitoring namespace.`;
    }
    const grafanaNamespace = text(state.grafanaNamespace) || namespace;
    if (grafanaNamespace && (grafanaNamespace.length > 63 || !DNS1123_LABEL_PATTERN.test(grafanaNamespace))) {
        return 'Grafana namespace must be a valid DNS-1123 label (lowercase letters, numbers, and hyphens, max 63 characters).';
    }
    if (grafanaNamespace.startsWith(LENS_NAMESPACE_POOL_PREFIX)) {
        return `${LENS_NAMESPACE_POOL_PREFIX}* namespaces are reserved for Lens deployments. Choose another Grafana namespace.`;
    }
    const mode = text(state.monitoringMode) || 'managed';
    if (mode !== 'managed' && mode !== 'existing') {
        return 'Monitoring mode must be managed or existing.';
    }
    if (mode === 'managed') {
        const promPort = parseMonitoringNodePort(state.prometheusNodePort, 'Prometheus NodePort');
        if (promPort.error) return promPort.error;
        const grafPort = parseMonitoringNodePort(state.grafanaNodePort, 'Grafana NodePort');
        if (grafPort.error) return grafPort.error;
        if (promPort.value !== null && grafPort.value !== null && promPort.value === grafPort.value) {
            return 'Prometheus and Grafana NodePorts must be different.';
        }
        const gatewayPortText = text(state.gatewayPort);
        if (gatewayPortText && /^\d+$/.test(gatewayPortText)) {
            const gatewayPort = Number(gatewayPortText);
            if (promPort.value !== null && promPort.value === gatewayPort) {
                return `Prometheus NodePort cannot match the Gateway NodePort (${gatewayPort}).`;
            }
            if (grafPort.value !== null && grafPort.value === gatewayPort) {
                return `Grafana NodePort cannot match the Gateway NodePort (${gatewayPort}).`;
            }
        }
        const host = text(state.monitoringHost);
        if (host) {
            if (/\s/.test(host) || hasControlChar(host)) {
                return 'Monitoring host must not contain whitespace or control characters.';
            }
            if (host.includes('://') || /[/@?#%]/.test(host)) {
                return 'Monitoring host must be a hostname or IP address, not a URL.';
            }
        }
        return '';
    }
    // An existing stack inside the cluster needs no URL: the backend resolves
    // the Prometheus ClusterIP Service and port-forwards to it. Only validate a
    // URL the operator chose to provide.
    const promUrlError = validateMonitoringUrl(state.prometheusUrl, 'Prometheus URL');
    if (promUrlError) return promUrlError;
    return validateMonitoringUrl(state.grafanaUrl, 'Grafana URL');
}

/** Return an actionable error message for the optional cluster vLLM image, or empty string when valid. */
export function vllmImageValidationError(state = {}) {
    return validateContainerImageRef(state.vllmImage);
}

export function monitoringStepValid(state = {}) {
    return !monitoringValidationError(state);
}

/**
 * Return the monitoring error only when the optional Custom fields alone cause
 * it, so the collapsed header can flag those values instead of every error.
 */
export function monitoringCustomError(state = {}) {
    const message = monitoringValidationError(state);
    if (!message) return '';
    const withoutCustom = { ...state, prometheusNodePort: '', grafanaNodePort: '', monitoringHost: '' };
    return monitoringValidationError(withoutCustom) ? '' : message;
}

/** Summarize the optional Custom values shown on the collapsed monitoring header. */
export function monitoringCustomSummary(state = {}) {
    const host = text(state.monitoringHost);
    const prometheusNodePort = text(state.prometheusNodePort);
    const grafanaNodePort = text(state.grafanaNodePort);
    return [
        host && `Host ${host}`,
        prometheusNodePort && `Prometheus NodePort ${prometheusNodePort}`,
        grafanaNodePort && `Grafana NodePort ${grafanaNodePort}`,
        state.installAcceleratorExporters === false && 'Accelerator exporters off',
    ].filter(Boolean).join(' · ') || 'Using defaults';
}

export function storageStepValid(state = {}) {
    return storageSpecValid(state) && CAPACITY_PATTERN.test(text(state.storageCapacity));
}

/**
 * Whether the wizard may advance past `stepId`. `review` is deliberately gated
 * on a fresh sufficient report and an HF token satisfied for the run.
 */
export function wizardStepCanAdvance(stepId, state = {}) {
    switch (stepId) {
        case 'basics':
            return Boolean(text(state.name))
                && lensNamespaceValid(state.lensNamespace, { kubeconfigNamespace: state.kubeconfigNamespace })
                && proxyStepValid(state);
        case 'onboard':
            return onboardProviderEnabled(text(state.onboardProvider) || DEFAULT_ONBOARD_PROVIDER)
                && (Boolean(state.file) || Boolean(state.clusterId));
        case 'gateway':
            // A reused shared Gateway needs no operator choice even when its
            // ext_authz state is proven absent (Lens then mirrors it). An
            // existing namespace mirrors an absent ext_authz by choice.
            return !gatewayNamespaceValidationError(state)
                && (
                    state.gatewayReused === true
                    || state.gatewayNamespaceMode === 'existing'
                    || state.gatewayProvider === 'gke'
                    || Boolean(text(state.gatewayAuthzHost))
                );
        case 'accelerator':
            return state.acceleratorsReused === true
                || Object.values(state.selectedAccelerators || {}).some(
                    (modes) => Array.isArray(modes) && modes.length > 0,
                );
        case 'versions':
            return monitoringStepValid(state) && !vllmImageValidationError(state);
        case 'storage':
            return storageStepValid(state) && modelCacheStepValid(state);
        case 'express':
            return Boolean(text(state.name))
                && (Boolean(state.file) || Boolean(state.clusterId))
                && lensNamespaceValid(state.lensNamespace, { kubeconfigNamespace: state.kubeconfigNamespace })
                && (!gatewayNamespaceValidationError(state) || gatewayNamespaceNeedsReuseInspection(state))
                && monitoringStepValid(state)
                && (
                    state.acceleratorsReused === true
                    || Object.values(state.selectedAccelerators || {}).some(
                        (modes) => Array.isArray(modes) && modes.length > 0,
                    )
                )
                && storageStepValid(state)
                && proxyStepValid(state);
        case 'review':
            return Boolean(
                state.permissionsSufficient
                && state.permissionsFresh !== false
                && hfTokenSatisfiedForRun(state),
            );
        default:
            return false;
    }
}

/**
 * Default accelerator selection for a fresh wizard: the first enabled vendor
 * with its first supported access mode. Returns an empty selection when no
 * enabled vendor or access mode is available.
 */
export function defaultSelectedAccelerators(vendors = [], accessModesForVendor = () => []) {
    const vendor = (Array.isArray(vendors) ? vendors : []).find((entry) => entry?.id && !entry.disabled);
    if (!vendor) return {};
    const modes = typeof accessModesForVendor === 'function' ? accessModesForVendor(vendors, vendor.id) : null;
    const firstMode = Array.isArray(modes) ? modes[0] : undefined;
    return firstMode ? { [vendor.id]: [firstMode] } : {};
}

function acceleratorProfileId(vendors, vendorId) {
    const vendor = (vendors || []).find((entry) => entry.id === vendorId);
    return vendor?.profileId || undefined;
}

function acceleratorsFromState(state) {
    const selected = state.selectedAccelerators || {};
    return Object.entries(selected).flatMap(([vendorId, modes]) =>
        (Array.isArray(modes) ? modes : []).map((mode) => ({
            vendor: vendorId,
            mode,
            profile: acceleratorProfileId(state.acceleratorVendors, vendorId),
        })),
    );
}

/**
 * Build the backend `ProvisioningPlan` input from wizard state. Steps before
 * Storage cannot produce a valid storage/model-cache pair, so they persist
 * `storage.kind = "none"` and a disabled cache; the Storage step then saves the
 * final plan. This is what lets every configuration step save a valid plan.
 */
export function planConfigFromWizardState(state = {}) {
    const storageReady = storageStepValid(state);
    const accelerators = acceleratorsFromState(state);
    const lensNamespace = text(state.lensNamespace) || defaultLensNamespace(state.clusterId);
    // The Lens namespace holds the Lens control-plane components; the shared
    // Gateway/data-plane namespace defaults to it. Legacy per-step namespace
    // state is intentionally ignored so an old default cannot win. An external
    // pre-existing HF Secret is the exception: it is not installed by Lens and
    // keeps its explicit namespace/name.
    const gatewayNamespace = text(state.gatewayNamespace) || lensNamespace;
    const gatewayNamespaceMode = state.gatewayNamespaceMode || 'create';
    // Shared namespaces have one create/existing mode; the legacy Gateway mode
    // stays authoritative when both namespaces match.
    const lensNamespaceMode = gatewayNamespace === lensNamespace
        ? gatewayNamespaceMode
        : (state.lensNamespaceReused ? 'existing' : 'create');
    const hfTokenExternal = Boolean(state.hfTokenExternal);
    // Lens always creates its own Secret under the fixed namespace-stable name;
    // only an externally managed Secret keeps the user-chosen name.
    const secretName = hfTokenExternal ? text(state.secretName) : LENS_HF_SECRET_NAME;
    const secretNamespace = hfTokenExternal ? (text(state.secretNamespace) || lensNamespace) : lensNamespace;
    const secretNamespaceMode = hfTokenExternal ? 'existing' : 'create';
    const storageNamespace = lensNamespace;
    const storageNamespaceMode = 'create';
    // The completion marker must be readable by the edit identity. Prefer the
    // kubeconfig's own namespace; the backend falls back to the lens namespace
    // and the admin script grants a name-scoped ConfigMap get when it cannot be
    // read there.
    const explicitHandoffNs = text(state.handoffNamespace);
    const handoffNamespace = (explicitHandoffNs && explicitHandoffNs !== 'default')
        ? explicitHandoffNs
        : (text(state.kubeconfigNamespace) || lensNamespace);
    const monitoringMode = text(state.monitoringMode) || 'managed';
    // The monitoring namespace defaults to the Lens namespace but follows the
    // user's own choice (a cluster commonly has a separate monitoring stack).
    const monitoringNamespace = text(state.monitoringNamespace) || lensNamespace;
    // Grafana defaults to the monitoring namespace and follows it until edited.
    const grafanaNamespace = text(state.grafanaNamespace) || monitoringNamespace;
    const installAcceleratorExporters = state.installAcceleratorExporters === undefined
        ? true
        : Boolean(state.installAcceleratorExporters);
    const adoptSourceProvided = state.storageKind === 'local-disk'
        ? text(state.hostPath).startsWith('/')
        : Boolean(text(state.nfsServer) && text(state.nfsPath).startsWith('/'));
    const adoptExisting = text(state.storageAdoptExisting?.pvcName)
        ? {
            ...state.storageAdoptExisting,
            // Record that an unreadable PV's source coordinates came from the
            // operator rather than from Lens reading the retained PV.
            sourceSupplied: Boolean(state.storageAdoptSourceUnknown && adoptSourceProvided),
            ...(text(state.storageAdoptSourceOrigin) ? { sourceOrigin: text(state.storageAdoptSourceOrigin) } : {}),
            sourceVerified: Boolean(state.storageAdoptSourceVerified),
        }
        : null;

    return {
        lensNamespace,
        lensNamespaceMode,
        gateway: {
            provider: state.gatewayProvider || 'istio',
            namespace: gatewayNamespace,
            // An inspected namespace exists already; never apply a Namespace
            // object over it.
            namespaceMode: gatewayNamespaceMode,
            name: state.gatewayName || GATEWAY_DEFAULTS.name,
            gatewayClassName: text(state.gatewayClassName) || undefined,
            publicUrl: state.gatewayPublicUrl,
            port: state.gatewayPort,
            authzHost: state.gatewayAuthzHost,
            serviceType: state.gatewayServiceType || undefined,
        },
        accelerators,
        storage: storageReady
            ? {
                kind: state.storageKind,
                volumeId: state.storageVolumeId || undefined,
                namespace: storageNamespace,
                namespaceMode: adoptExisting ? 'existing' : storageNamespaceMode,
                capacity: state.storageCapacity,
                accessMode: adoptExisting?.accessMode || undefined,
                readOnly: false,
                purposes: ['model-cache'],
                hostPath: state.storageKind === 'local-disk' ? (state.hostPath || null) : null,
                nfsServer: state.storageKind === 'nfs' ? (state.nfsServer || null) : null,
                nfsPath: state.storageKind === 'nfs' ? (state.nfsPath || null) : null,
                adoptExisting: adoptExisting || null,
            }
            : { kind: 'none' },
        hfTokenSecret: {
            tokenSource: hfTokenExternal && secretName ? `existing-secret:${secretName}` : 'create-secret',
            secretName,
            secretNamespace,
            secretNamespaceMode,
        },
        modelCache: {
            enabled: Boolean(state.prewarmEnabled && storageReady),
            entryId: state.modelCacheEntryId || undefined,
            repoId: state.repoId,
            revision: state.revision,
            // The plan references the volume this wizard will create. Use the
            // actual name (explicit or the storage service's auto-name), never
            // a synthetic value unrelated to the created volume.
            storageVolumeRef: storageReady ? plannedStorageVolumeName(state) : null,
        },
        stack: {
            routerVersion: state.routerVersion || null,
            gieVersion: state.gieVersion || null,
            ippVersion: state.ippVersion || null,
            lwsVersion: state.lwsVersion || null,
            lwsEnabled: true,
            // Automatic scaling support is always arranged: reuse a healthy existing KEDA or install one.
            kedaEnabled: true,
            crdsEnabled: true,
            // A reused namespace supplies the detected value; otherwise new
            // clusters pre-pull exactly when they install an accelerator.
            imagePrepullEnabled: state.imagePrepullEnabled === undefined
                ? accelerators.length > 0
                : Boolean(state.imagePrepullEnabled),
            vllmImage: text(state.vllmImage) || null,
        },
        runtime: {
            inotifyEnabled: true,
            inotifyLimit: state.inotifyMaxUserInstances || 8192,
        },
        handoff: {
            namespace: handoffNamespace,
        },
        monitoring: {
            enabled: true,
            mode: monitoringMode,
            namespace: monitoringNamespace,
            grafanaNamespace,
            prometheusUrl: null,
            grafanaUrl: null,
            prometheusNodePort: monitoringMode === 'managed' ? (text(state.prometheusNodePort) || null) : null,
            grafanaNodePort: monitoringMode === 'managed' ? (text(state.grafanaNodePort) || null) : null,
            host: monitoringMode === 'managed' ? (text(state.monitoringHost) || null) : null,
            installAcceleratorExporters,
        },
        spec: {},
    };
}

/** Convenience wrapper used by the wizard before `putPlan`. */
export function planFromWizardState(state = {}) {
    return buildPlan(planConfigFromWizardState(state));
}

function lensNamespaceModeSyncFields(fields = {}) {
    const reused = fields.lensNamespaceReused;
    if (reused === undefined || reused === null) {
        return { lensNamespaceMode: null, lensNamespaceReused: null };
    }
    return {
        lensNamespaceMode: reused ? 'existing' : 'create',
        lensNamespaceReused: Boolean(reused),
    };
}

/** Extract plan, hash, version, and secret/handoff namespace sync fields from an OperationReport. */
export function planSyncFromPermissionReport(report, { currentPlanHash } = {}) {
    const plan = report?.plan && typeof report.plan === 'object' ? report.plan : null;
    const fields = plan ? planToWizardFields(plan) : {};
    const planHash = report?.planHash || null;
    const planVersion = report?.planVersion ?? null;
    return {
        plan,
        planHash,
        planVersion,
        lensNamespace: fields.lensNamespace || null,
        gatewayNamespace: fields.gatewayNamespace || text(report?.cluster?.gatewayNamespace) || null,
        ...lensNamespaceModeSyncFields(fields),
        secretNamespace: fields.secretNamespace || null,
        secretNamespaceMode: fields.secretNamespaceMode || null,
        storageNamespace: fields.storageNamespace || null,
        storageNamespaceMode: fields.storageNamespaceMode || null,
        monitoringNamespace: fields.monitoringNamespace || null,
        grafanaNamespace: fields.grafanaNamespace || null,
        handoffNamespace: fields.handoffNamespace || null,
        planChanged: Boolean(planHash && planInvalidatesRun(currentPlanHash, planHash)),
    };
}

/**
 * Extract ledger, draft HF token status, and safe plan alignment fields from a
 * `GET /clusters/{id}` detail payload without masking stale-plan detection.
 */
export function clusterDetailSyncForReport(detail, { reportPlanHash = null, currentPlanHash = null } = {}) {
    if (!detail || typeof detail !== 'object') {
        return {
            hasDetail: false,
            ledger: {},
            draftHfTokenSaved: null,
            alignPlan: false,
            plan: null,
            planHash: null,
            planVersion: null,
            lensNamespace: null,
            gatewayNamespace: null,
            lensNamespaceMode: null,
            lensNamespaceReused: null,
            secretNamespace: null,
            secretNamespaceMode: null,
            storageNamespace: null,
            storageNamespaceMode: null,
            monitoringNamespace: null,
            grafanaNamespace: null,
            handoffNamespace: null,
        };
    }
    const ledger = detail.executionOperations && typeof detail.executionOperations === 'object'
        ? detail.executionOperations
        : {};
    const draftHfTokenSaved = typeof detail.draftHfTokenSaved === 'boolean'
        ? detail.draftHfTokenSaved
        : null;
    const detailPlanHash = detail.planHash || null;
    const alignPlan = Boolean(
        detailPlanHash && (reportPlanHash ? detailPlanHash === reportPlanHash : !currentPlanHash),
    );
    const plan = alignPlan && detail.plan && typeof detail.plan === 'object' ? detail.plan : null;
    const fields = plan ? planToWizardFields(plan) : {};
    return {
        hasDetail: true,
        ledger,
        draftHfTokenSaved,
        alignPlan,
        plan,
        planHash: alignPlan ? detailPlanHash : null,
        planVersion: alignPlan && detail.planVersion !== undefined && detail.planVersion !== null
            ? detail.planVersion
            : null,
        lensNamespace: fields.lensNamespace || null,
        gatewayNamespace: fields.gatewayNamespace
            || (alignPlan ? text(detail.cluster?.gatewayNamespace) : '')
            || null,
        ...lensNamespaceModeSyncFields(fields),
        secretNamespace: fields.secretNamespace || null,
        secretNamespaceMode: fields.secretNamespaceMode || null,
        storageNamespace: fields.storageNamespace || null,
        storageNamespaceMode: fields.storageNamespaceMode || null,
        monitoringNamespace: fields.monitoringNamespace || null,
        grafanaNamespace: fields.grafanaNamespace || null,
        handoffNamespace: fields.handoffNamespace || null,
    };
}

/**
 * Explain why Execute is disabled when the Execute step is settled and no other
 * dedicated blocker callout already explains the action needed.
 */
export function executeDisabledReason({
    canExecute = false,
    finished = false,
    finishing = false,
    permissionBusy = false,
    handoffBusy = false,
    resumeBusy = false,
    executionBlocked = false,
    canResume = false,
    hasCluster = true,
    hasPlan = true,
    hasReport = false,
    reportStatus = null,
    hasPermissionError = false,
    permissionsFresh = true,
    hasHfToken = false,
    adminVerified = false,
    hasToken = false,
    hasAdminOperations = true,
} = {}) {
    if (
        canExecute
        || finished
        || finishing
        || permissionBusy
        || handoffBusy
        || resumeBusy
        || executionBlocked
        || canResume
        || hasPermissionError
    ) {
        return null;
    }
    if (!hasCluster) {
        return {
            code: 'missing_cluster',
            message: 'Cluster draft is not loaded yet. Go back and save the cluster before executing.',
            canRecheck: false,
        };
    }
    if (!hasPlan) {
        return {
            code: 'missing_plan',
            message: 'Provisioning plan is not loaded yet. Click Re-check to reload the plan and permissions.',
            canRecheck: true,
        };
    }
    if (!hasReport) {
        return {
            code: 'missing_report',
            message: 'Permission check has not completed for this plan yet. Click Re-check to evaluate permissions before executing.',
            canRecheck: true,
        };
    }
    if (!permissionsFresh) {
        return {
            code: 'stale_plan',
            message: 'The permission check belongs to a different plan version. Click Re-check to evaluate the current plan before executing.',
            canRecheck: true,
        };
    }
    if (reportStatus === 'blocked') return null;
    if (reportStatus === 'admin_required' && hasAdminOperations && (!adminVerified || !hasToken)) {
        return null;
    }
    if (!hasHfToken) return null;
    return {
        code: 'unknown',
        message: 'Permissions need to be re-checked before executing. Click Re-check to refresh the current status.',
        canRecheck: true,
    };
}

/**
 * Pick the one required next step for the Orchestration administrator handoff
 * panel. The first matching row of the ladder wins, so the panel can render a
 * single action line instead of a stack of banners. `help` carries the
 * server-authored instructions (falling back to the same sentence) as data for
 * the tooltip phase; the panel only renders `sentence` for now.
 */
export function permissionNextStep({
    blocked = false,
    blockedHf = false,
    blockedHfReason = null,
    blockedHfInLensNamespace = false,
    blockedCount = 0,
    hasBlockedLens = false,
    hasHandoff = false,
    adminReady = false,
    markerUnconfirmed = false,
    markerStale = false,
    markerPartial = false,
    markerFailed = false,
    markerRunning = false,
    hasToken = false,
    userGateOpen = false,
    executeAllowed = false,
    hasScript = false,
    canLoadScript = false,
    hasAdminOps = false,
    hasAdvisoryOps = false,
    hasActionableAdvisory = false,
    includeAdvisory = true,
    adminDoneCount = 0,
    adminTotal = 0,
    userOperationCount = 0,
    hfNamespace = 'the target namespace',
    advisoryOnlyMode = false,
    exportAction = null,
    generatingScript = false,
    instructions = '',
} = {}) {
    // A script can only be exported when the panel holds one or can generate
    // it; ignore an inconsistent exportAction from a caller.
    const action = exportAction && (hasScript || canLoadScript) ? exportAction : null;
    // The script controls are shown exactly when the old inline administrator
    // script card was visible, plus the optional-upgrade card, so the ladder is
    // the one place that decides which actions exist.
    const canExport = Boolean(action)
        && !userGateOpen
        && !adminReady
        && ((!advisoryOnlyMode && hasAdminOps)
            || (hasAdvisoryOps && hasActionableAdvisory));
    const exportSecondary = canExport ? ['copy', 'recheck'] : [];
    // One sentence replaces the old action line plus the paste-safe hint, so the
    // panel never shows the same guidance twice.
    const exportSentence = 'Send the script to an Orchestration administrator and have them run it with bash (use Copy to paste it safely into a child shell), then Re-check.';
    // Without a script there is nothing to send, so the marker rows must not name
    // an action the user cannot take.
    const markerSentence = action
        ? exportSentence
        : 'Re-check to regenerate the Orchestration administrator script.';
    // Never point at the Execute button unless the caller says execution is
    // actually allowed in this state.
    // The panel holds one generated script whose contents depend on whether
    // optional advisory upgrades are included, so the copy must name that state.
    const advisorySentences = executeAllowed
        ? {
            included: 'Optional: download the upgrade script and have an Orchestration administrator run it, or click Execute below to continue without upgrading.',
            excluded: 'Optional prerequisite upgrades are left out of the administrator script. Click Execute below to continue without upgrading.',
        }
        : {
            included: 'Optional: download the upgrade script and have an Orchestration administrator run it. You can also continue without upgrading.',
            excluded: 'Optional prerequisite upgrades are left out of the administrator script.',
        };
    const advisorySentence = includeAdvisory ? advisorySentences.included : advisorySentences.excluded;

    // `emphasis` names the single saturated control; `primary` is the semantic
    // next action and may differ (Re-check can close the sentence while Download
    // is the live work).
    const finish = (row) => {
        let sentence = row.sentence;
        let suffix = false;
        if (row.blockedRow && hasHandoff && !adminReady && (markerStale || markerFailed)) {
            suffix = true;
            sentence += markerStale
                ? ' Send the current script as well: the marker is from an older plan.'
                : ' Rerun the script as well: it stopped before finishing.';
        }
        const trimmedInstructions = String(instructions ?? '').trim();
        return {
            code: row.code,
            tone: row.tone,
            sentence,
            suffix,
            primary: row.primary,
            secondary: row.secondary || [],
            canExport,
            emphasis: row.emphasis,
            // Rows whose work is entirely finished keep their sentence but must
            // not offer a refresh control that only repeats the same report.
            showRecheck: row.showRecheck !== false,
            help: trimmedInstructions || sentence,
        };
    };

    if (blocked && blockedHf && blockedHfReason === 'admin_grant_missing') {
        return finish({
            code: 'hf-grant-missing',
            tone: 'danger',
            sentence: `The administrator script did not grant secrets access in ${hfNamespace}. Regenerate and re-run it, then Re-check.`,
            primary: 'recheck',
            secondary: exportSecondary,
            emphasis: canExport ? 'export' : 'recheck',
            blockedRow: true,
        });
    }
    if (blocked && blockedHf && blockedHfInLensNamespace) {
        return finish({
            code: 'hf-bind-required',
            tone: 'danger',
            sentence: 'An administrator must bind the lens-namespace-operator Role to your edit ServiceAccount.',
            primary: 'recheck',
            secondary: exportSecondary,
            emphasis: canExport ? 'export' : 'recheck',
            blockedRow: true,
        });
    }
    if (blocked && blockedHf) {
        return finish({
            code: 'hf-namespace-outside',
            tone: 'danger',
            sentence: `Lens needs secrets access in ${hfNamespace} to write the HF token Secret.`,
            primary: 'recheck',
            secondary: exportSecondary.concat('edit-namespace'),
            emphasis: canExport ? 'export' : 'recheck',
            blockedRow: true,
        });
    }
    if (blocked && hasBlockedLens && blockedCount > 0) {
        return finish({
            code: 'blocked-lens',
            tone: 'danger',
            sentence: `Fix the ${blockedCount} blocked operation(s) or adjust the plan, then Re-check.`,
            primary: 'recheck',
            secondary: exportSecondary,
            emphasis: canExport ? 'export' : 'recheck',
            blockedRow: true,
        });
    }
    if (blocked && blockedCount > 0) {
        return finish({
            code: 'blocked-user-owned',
            tone: 'danger',
            sentence: `Fix the ${blockedCount} blocked user-owned operation(s), then Re-check.`,
            primary: 'recheck',
            secondary: exportSecondary,
            emphasis: canExport ? 'export' : 'recheck',
            blockedRow: true,
        });
    }
    if (blocked) {
        return finish({
            code: 'blocked-empty',
            tone: 'danger',
            sentence: 'This report lists no blocked operation. Re-check to refresh the permission check.',
            primary: 'recheck',
            secondary: exportSecondary,
            emphasis: canExport ? 'export' : 'recheck',
            blockedRow: true,
        });
    }
    const markerGuard = hasHandoff && !adminReady;
    if (markerGuard && markerFailed) {
        return finish({
            code: 'marker-failed',
            tone: 'danger',
            sentence: markerSentence,
            primary: action ? 'export' : 'recheck',
            secondary: exportSecondary,
            emphasis: canExport ? 'export' : 'recheck',
        });
    }
    if (markerGuard && markerStale) {
        return finish({
            code: 'marker-stale',
            tone: 'danger',
            sentence: markerSentence,
            primary: action ? 'export' : 'recheck',
            secondary: exportSecondary,
            emphasis: canExport ? 'export' : 'recheck',
        });
    }
    if (markerGuard && markerUnconfirmed) {
        return finish({
            code: 'marker-unconfirmed',
            tone: 'warning',
            sentence: markerSentence,
            primary: action ? 'export' : 'recheck',
            secondary: exportSecondary,
            emphasis: canExport ? 'export' : 'recheck',
        });
    }
    if (markerGuard && markerPartial) {
        return finish({
            code: 'marker-partial',
            tone: 'warning',
            sentence: markerSentence,
            primary: action ? 'export' : 'recheck',
            secondary: exportSecondary,
            emphasis: canExport ? 'export' : 'recheck',
        });
    }
    if (markerGuard && markerRunning) {
        return finish({
            code: 'marker-running',
            tone: 'info',
            sentence: `The Orchestration administrator script is still running (${adminDoneCount}/${adminTotal} done). Re-check when it finishes.`,
            primary: 'recheck',
            secondary: [],
            emphasis: 'recheck',
        });
    }
    if (adminReady && !hasToken) {
        return finish({
            code: 'token-required',
            tone: 'warning',
            sentence: 'Orchestration administrator steps are verified. Re-check to get the execution token.',
            primary: 'recheck',
            secondary: [],
            emphasis: 'recheck',
        });
    }
    if (userGateOpen && executeAllowed) {
        return finish({
            code: 'ready-execute',
            tone: 'success',
            sentence: `Orchestration administrator marker verified (${adminDoneCount}/${adminTotal} done) and execution token ready. Click Execute below to continue.`,
            primary: 'recheck',
            secondary: [],
            emphasis: 'none',
        });
    }
    if (userGateOpen) {
        return finish({
            code: 'ready-no-execute',
            tone: 'success',
            sentence: `Orchestration administrator marker verified (${adminDoneCount}/${adminTotal} done) and execution token ready. Re-check to refresh execution readiness.`,
            primary: 'recheck',
            secondary: [],
            emphasis: 'none',
        });
    }
    if (hasAdvisoryOps && advisoryOnlyMode) {
        return finish({
            code: 'advisory-only',
            tone: 'info',
            sentence: advisorySentence,
            primary: action ? 'export' : null,
            secondary: exportSecondary,
            emphasis: canExport ? 'export' : 'none',
            // The check passed and the remaining work is optional, so there is
            // nothing a refresh could change.
            showRecheck: false,
        });
    }
    if (hasAdminOps && !adminReady && !hasScript && canLoadScript) {
        return finish({
            code: 'awaiting-generate',
            tone: 'warning',
            sentence: generatingScript
                ? 'Generating the Orchestration administrator script.'
                : 'Generate the script, then send it to an Orchestration administrator.',
            primary: 'export',
            secondary: ['recheck'],
            emphasis: 'export',
        });
    }
    if (hasAdminOps && !adminReady && !hasScript) {
        return finish({
            code: 'awaiting-script',
            tone: 'warning',
            sentence: 'Re-check to regenerate the Orchestration administrator script.',
            primary: 'recheck',
            secondary: [],
            emphasis: 'recheck',
        });
    }
    if (hasAdminOps && !adminReady) {
        return finish({
            code: 'awaiting-export',
            tone: 'warning',
            sentence: exportSentence,
            primary: action ? 'export' : 'recheck',
            secondary: exportSecondary,
            emphasis: canExport ? 'export' : 'recheck',
        });
    }
    if (hasAdvisoryOps && !hasAdminOps) {
        return finish({
            code: 'advisory-unflagged',
            tone: 'info',
            sentence: advisorySentence,
            primary: action ? 'export' : 'recheck',
            secondary: exportSecondary,
            emphasis: canExport ? 'export' : 'none',
        });
    }
    if (userOperationCount > 0 && !hasAdminOps && !hasAdvisoryOps) {
        return finish({
            code: 'user-ops-only',
            tone: 'success',
            sentence: executeAllowed
                ? 'Permissions are ready. Click Execute below to continue.'
                : 'Permissions are ready for this plan.',
            primary: null,
            secondary: [],
            emphasis: 'none',
            showRecheck: false,
        });
    }
    return finish({
        code: 'no-operations',
        tone: 'neutral',
        sentence: 'No operations required.',
        primary: null,
        secondary: [],
        emphasis: 'none',
        showRecheck: false,
    });
}

/**
 * Hide the Execute step's Setup progress panel until execution is active,
 * finished, failed, or a live resumed run has recorded user/Lens/failed progress.
 */
export function shouldShowSetupProgress({
    finishing = false,
    finished = false,
    executionFailedKey = null,
    operationLedger = {},
    hasExecutionToken = false,
} = {}) {
    if (finishing || finished || Boolean(executionFailedKey)) return true;
    const activeLedger = operationLedgerForRun(operationLedger, { hasToken: Boolean(hasExecutionToken) });
    return Object.values(activeLedger).some(
        (state) => state === 'user_done' || state === 'lens_done' || state === 'lens_warning' || state === 'failed',
    );
}

function stackRowStatus(state, label, tone, { spinning = false, errorMessage = null, tooltip = null } = {}) {
    return { state, label, tone, spinning, errorMessage, tooltip };
}

function unverifiedRowStatus(tooltip = 'Presence is proven, but the installed version could not be verified') {
    return stackRowStatus('unverified', 'Cannot verify version', 'neutral', { tooltip });
}

/**
 * Map one component-detection report entry to its badge tone and action label.
 * Blocking/upgrade/install actions win over `metadata.versionVerified === false`;
 * unverified metadata only neutralizes existing/skip and unreadable admin cases.
 */
export function componentReportRendering(component = {}) {
    const unverified = component?.metadata?.versionVerified === false;
    if (component?.action === 'error') return { tone: 'danger', label: 'Error' };
    if (component?.action === 'upgrade') return { tone: 'info', label: 'Will upgrade' };
    if (component?.action === 'install') return { tone: 'info', label: 'Will install' };
    if (unverified) return { tone: 'neutral', label: 'Cannot verify version' };
    if (component?.action === 'skip') {
        return {
            tone: 'success',
            label: component?.metadata?.source === 'admin-record'
                ? 'Already installed (admin verified)'
                : 'Already installed',
        };
    }
    return { tone: 'neutral', label: 'Administrator required' };
}

function crdComponentStateRowStatus(component, row, { required = '' } = {}) {
    const detail = text(component.detail);
    switch (component.state) {
        case 'version-mismatch':
            return stackRowStatus('failed', 'Version mismatch', 'danger', {
                tooltip: detail || `Installed version does not match pinned ${required || 'version'}`,
            });
        case 'version-unknown':
        case 'unhealthy':
            return stackRowStatus('failed', 'Failed', 'danger', {
                tooltip: detail || 'Existing component is unhealthy or its version could not be verified',
            });
        case 'absent':
            return stackRowStatus('to_be_installed', 'To be installed', 'info', {
                tooltip: 'Will be installed during Execute',
            });
        case 'unknown':
            return unverifiedRowStatus(detail || 'Presence and installed version could not be verified');
        default:
            return null;
    }
}

const LWS_UNVERIFIED_COMPONENT_STATES = new Set(['unknown', 'unreadable']);

function lwsComponentStateRowStatus(component, row = {}) {
    const detail = text(component.detail);
    const installed = text(component.version);
    const required = text(component.requiredVersion) || text(row.value);
    switch (component.state) {
        case 'version-mismatch':
            return stackRowStatus('failed', 'Version mismatch', 'danger', {
                tooltip: detail || `Installed version does not match pinned ${required || 'version'}`,
            });
        case 'version-unknown':
        case 'unhealthy':
            return stackRowStatus('failed', 'Failed', 'danger', {
                tooltip: detail || 'Existing component is unhealthy or its version could not be verified',
            });
        case 'outdated':
            return stackRowStatus('to_be_upgraded', 'Will upgrade', 'info', {
                tooltip: detail || `Update required: installed ${installed || 'an older version'}; Lens will apply pinned ${required || 'version'} during Execute`,
            });
        default:
            return null;
    }
}

function stackComponentStateRowStatus(component, row = {}) {
    const detail = text(component.detail);
    const installed = text(component.version);
    const required = text(component.requiredVersion) || text(row.value);
    switch (component.state) {
        case 'version-mismatch':
            return stackRowStatus('failed', 'Version mismatch', 'danger', {
                tooltip: detail || `Installed version does not match pinned ${required || 'version'}`,
            });
        case 'version-unknown':
        case 'unhealthy':
            return stackRowStatus('failed', 'Failed', 'danger', {
                tooltip: detail || 'Existing component is unhealthy or its version could not be verified',
            });
        case 'outdated':
            return stackRowStatus('to_be_upgraded', 'Will upgrade', 'info', {
                tooltip: detail || `Update required: installed ${installed || 'an older version'}; Lens will apply pinned ${required || 'version'} during Execute`,
            });
        case 'absent':
            return stackRowStatus('to_be_installed', 'To be installed', 'info', {
                tooltip: detail || 'Will be installed during Execute',
            });
        case 'unknown':
        case 'unreadable':
            return unverifiedRowStatus(detail || 'Presence and installed version could not be verified');
        default:
            return null;
    }
}

function crdBundleRowStatus(row, inspection) {
    const components = inspection?.components || [];
    const { component, bundle } = crdBundleComponent(components, row.reuseKey, row.crd);
    if (!component) return null;
    const metadata = component.metadata || {};
    const installed = text(bundle?.version);
    const required = text(bundle?.requiredVersion) || text(row.value);
    // Specific blocking bundle errors keep their dedicated labels.
    if (bundle?.status === 'newer') {
        return stackRowStatus('failed', 'Newer version installed', 'danger', {
            tooltip: `Installed ${installed || 'a newer version'} is newer than pinned ${required || 'version'}; Lens never downgrades`,
        });
    }
    if (bundle?.status === 'mismatch') {
        return stackRowStatus('failed', 'Version mismatch', 'danger', {
            tooltip: `Installed ${installed || 'version'} does not match pinned ${required || 'version'}`,
        });
    }
    // A component-level error (for example a served-API version mismatch) wins
    // over non-blocking bundle statuses such as older/unverified/missing/match.
    const componentStatus = crdComponentStateRowStatus(component, row, { required });
    if (componentStatus) return componentStatus;
    if (bundle) {
        if (bundle.status === 'older') {
            return stackRowStatus('to_be_upgraded', 'Will upgrade', 'info', {
                tooltip: `Update required: installed ${installed || 'an older version'}; Lens will apply pinned ${required || 'version'} during Execute`,
            });
        }
        if (bundle.status === 'unverified') return unverifiedRowStatus();
        if (bundle.status === 'missing') {
            return stackRowStatus('to_be_installed', 'To be installed', 'info', {
                tooltip: 'Will be installed during Execute',
            });
        }
        if (bundle.status === 'match') return stackRowStatus('ready', 'Installed', 'success');
    }
    // Without a definitive per-bundle status, a component-wide unverified
    // version marker keeps the row neutral instead of claiming Installed.
    if (metadata.versionVerified === false) return unverifiedRowStatus();
    return null;
}

/**
 * Resolve the status badge and optional error/tooltip metadata for a row in the
 * Create Cluster wizard `llm-d stack` step table.
 */
export function resolveStackRowStatus(
    row,
    {
        versionsDownloading = false,
        versionsDownloadStatus = null,
        crdStatus = null,
        lwsStatus = null,
        inspection = null,
    } = {},
) {
    if (!row || typeof row !== 'object') return null;

    if (row.download) {
        const entry = versionsDownloadStatus?.[row.download];
        if (!versionsDownloading && !entry) return null;
        const rawState = entry?.state || (versionsDownloading ? 'starting' : null);
        if (!rawState) return null;
        if (rawState === 'ready' || rawState === 'done') {
            return stackRowStatus('ready', 'Installed', 'success');
        }
        if (rawState === 'failed') {
            const error = entry?.error || null;
            return stackRowStatus('failed', 'Failed', 'danger', { errorMessage: error, tooltip: error });
        }
        if (rawState === 'downloading') {
            return stackRowStatus('downloading', 'Downloading', 'warning', { spinning: true });
        }
        if (rawState === 'starting') {
            return stackRowStatus('starting', 'Starting', 'warning', { spinning: true });
        }
        if (rawState === 'idle') {
            return versionsDownloading
                ? stackRowStatus('starting', 'Starting', 'warning', { spinning: true })
                : stackRowStatus('to_be_installed', 'To be downloaded', 'info', {
                    tooltip: 'Will be downloaded when clicking Next',
                });
        }
        return stackRowStatus(rawState, rawState, 'warning', { spinning: true });
    }

    if (row.crd) {
        const inspected = crdBundleRowStatus(row, inspection);
        if (inspected) return inspected;
        const value = crdStatus?.[row.crd];
        if (!value) return null;
        if (value === 'ready') return stackRowStatus('ready', 'Installed', 'success');
        if (value === 'installing') return stackRowStatus('installing', 'Installing', 'warning', { spinning: true });
        if (value === 'failed') return stackRowStatus('failed', 'Failed', 'danger');
        if (value === 'unknown') {
            return stackRowStatus('to_be_installed', 'To be installed', 'info', {
                tooltip: 'Will be checked and installed during Execute if needed',
            });
        }
        return stackRowStatus('to_be_installed', 'To be installed', 'info', {
            tooltip: 'Will be installed during Execute',
        });
    }

    if (row.lws) {
        const component = (inspection?.components || []).find((entry) => entry?.key === 'lws') || null;
        if (component) {
            const stateStatus = lwsComponentStateRowStatus(component, row);
            if (stateStatus) return stateStatus;
        }
        if (lwsStatus?.failed || lwsStatus?.state === 'failed') {
            const msg = lwsStatus.message || null;
            return stackRowStatus('failed', 'Failed', 'danger', { errorMessage: msg, tooltip: msg });
        }
        if (lwsStatus?.upgrade || lwsStatus?.outdated || lwsStatus?.state === 'outdated') {
            return stackRowStatus('to_be_upgraded', 'Will upgrade', 'info', {
                tooltip: lwsStatus.message || 'Update required: Lens will apply the pinned version during Execute',
            });
        }
        if (component) {
            const metadata = component.metadata || {};
            if (
                metadata.versionVerified === false
                || metadata.unreadable === true
                || LWS_UNVERIFIED_COMPONENT_STATES.has(text(component.state))
            ) {
                return unverifiedRowStatus(text(component.detail) || undefined);
            }
        }
        if (!lwsStatus) return null;
        if (lwsStatus.installing) return stackRowStatus('installing', 'Installing', 'warning', { spinning: true });
        if (lwsStatus.ready) return stackRowStatus('ready', 'Installed', 'success');
        return stackRowStatus('to_be_installed', 'To be installed', 'info', {
            tooltip: lwsStatus.message || 'Will be installed during Execute',
        });
    }

    if (row.componentKey) {
        const component = (inspection?.components || []).find((entry) => entry?.key === row.componentKey) || null;
        if (!component) return null;
        const stateStatus = stackComponentStateRowStatus(component, row);
        if (stateStatus) return stateStatus;
        if (component.metadata?.versionVerified === false) {
            return unverifiedRowStatus(text(component.detail) || undefined);
        }
        return null;
    }

    if (row.deploymentScoped) {
        return stackRowStatus('deployment_scoped', 'Per deployment', 'neutral', {
            tooltip: 'The chart, EPP and P/D sidecar are deployed with each model service; cluster setup installs the Router CRDs and pre-pulls the router images',
        });
    }

    return null;
}

// The wizard's Gateway provider ids map onto the pinned profile's
// `gateway_providers` keys (llm_d_stack.yaml); GKE Gateway is cloud-managed and
// has no pinned version.
const GATEWAY_PROVIDER_VERSION_KEY = {
    istio: 'istio',
    'envoy-ai-gateway': 'envoy_ai_gateway',
    agentgateway: 'agentgateway',
};

/**
 * Pinned version of every llm-d stack component the wizard will install, in the
 * same order and with the same labels as the `llm-d stack` step table.
 * Detection-only rows (image pre-pull, Gateway ext_authz) and `min_k8s_version`
 * are not components and are omitted. Empty until the stack profile loads.
 */
export function stackVersionFacts(versions, gatewayProvider) {
    if (!versions || typeof versions !== 'object') return [];
    const providerKey = GATEWAY_PROVIDER_VERSION_KEY[gatewayProvider];
    const providerLabel = GATEWAY_PROVIDERS.find((provider) => provider.id === gatewayProvider)?.label
        || gatewayProvider;
    return [
        { label: 'llm-d', value: versions.llm_d },
        { label: 'llm-d-router (chart / EPP / P/D sidecar)', value: versions.llm_d_router },
        { label: 'llm-d-benchmark', value: versions.llm_d_lensmark },
        { label: 'Inference Payload Processor', value: versions.llm_d_inference_payload_processor },
        { label: 'Kubernetes Gateway API', value: versions.k8s_gateway_api },
        { label: 'Gateway API Inference Extension', value: versions.k8s_gateway_api_inference_extension },
        { label: 'llm-d Router CRDs', value: versions.llm_d_router },
        { label: 'LeaderWorkerSet (LWS) controller', value: versions.k8s_lws },
        { label: `Gateway — ${providerLabel}`, value: providerKey ? versions.gateway_providers?.[providerKey] : null },
    ].filter((row) => Boolean(row.value));
}
