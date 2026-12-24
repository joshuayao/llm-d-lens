import { downloadClusterSoftware, listLensHosts, loadClusterCrds, loadClusterKubernetesVersion, loadClusterLws, loadStackVersions } from '../../optimization';
import { requestJson } from '../../../shared/api/httpClient';
// Multi-step "Create Cluster" wizard.
//
// The wizard is configuration-first: every configuration step saves the
// backend provisioning plan and never mutates the target cluster. Review
// previews the saved plan, and Execute runs the plan-scoped permission check
// followed by the guarded plan steps.
// See docs/design/cluster-permission-preflight-design.md sections 4.4/4.5/4.6
// and 8.
import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
    AlertTriangle,
    ArrowLeft,
    ArrowRight,
    BookOpen,
    Boxes,
    Check,
    CheckCircle2,
    ChevronDown,
    ChevronRight,
    Activity,
    Cpu,
    Database,
    Download,
    Globe,
    KeyRound,
    Layers,
    ListChecks,
    Network,
    Package,
    Pencil,
    Rocket,
    Upload,
} from 'lucide-react';
import { Badge, Button, Checkbox, Input, Label, Modal, Panel, Radio, SectionLabel, Select, Spinner, Textarea, ToggleGroup } from '../../../shared/ui';
import { HelpTooltip } from '../../../shared/ui/FormControls';
import { FormError } from '../../../shared/ui/FormError';
import { cn } from '../../../shared/lib/cn';
import { PASTE_SAFE_SCRIPT_HINT, copyText, wrapScriptForClipboard } from '../../../shared/lib/clipboard';
import { downloadBlob } from '../../../shared/lib/download';
import { listStorageNodes } from '../../storage';
import { errorMessage } from '../../storage';
import { getHardwareProfiles, acceleratorVendorsFromProfiles, accessModesForVendor } from './ClusterMonitoringStack/hardwareProfilesBackend';
import { BootstrapNodesPanel } from './ClusterBootstrap/BootstrapNodesPanel';
import {
    adminHandoffStatus,
    cancelExecution,
    completeExecution,
    componentDetection,
    deleteCluster,
    executeOperation,
    executionCompletionProgress,
    waitForOperationProgress,
    getCluster,
    inspectLensNamespace,
    permissionCheck,
    permissionDetails,
    permissionRemediation,
    putPlan,
    recoverExecutionRun,
    saveDraftHfToken,
    verifyAdminHandoff,
} from './clusterPermissionBackend';
import {
    CAPACITY_PATTERN,
    DEFAULT_MODEL_SERVER,
    DEFAULT_ONBOARD_PROVIDER,
    GATEWAY_DEFAULTS,
    GATEWAY_PROVIDERS,
    LENS_HF_SECRET_NAME,
    MODEL_SERVERS,
    ONBOARD_PROVIDERS,
    REPO_ID_PATTERN,
    activeStepIds,
    canExecuteOperationRun,
    canNavigateBackFromExecute,
    canResumeOperationRun,
    canSwitchMode,
    clearExecutionToken,
    clearResumeDraftId,
    clearResumeState,
    clusterDetailSyncForReport,
    componentReportRendering,
    defaultLensNamespace,
    defaultSelectedAccelerators,
    executeDisabledReason,
    expressReuseReady,
    gatewayNamespaceNeedsReuseInspection,
    gatewayNamespaceValidationError,
    hfTokenSatisfiedForRun,
    lensNamespaceValidationError,
    loadExecutionToken,
    loadResumeDraftId,
    loadResumeMode,
    loadResumeStep,
    mergeExpressAppliedFields,
    modeSwitchDiff,
    monitoringCustomError as deriveMonitoringCustomError,
    monitoringCustomSummary as deriveMonitoringCustomSummary,
    monitoringNamespaceValidationError,
    monitoringValidationError,
    namespaceStateAfterDraftDiscard,
    nextStepId,
    operationDone,
    operationSkipped,
    reconcileNotRequiredSkips,
    operationLedgerForRun,
    operationProgressForLedger,
    applyGatewayNamespaceReuseDefaults,
    applyReuseDefaults,
    addReuseOptOutKey,
    isReuseOptedOut,
    loadReuseOptOuts,
    missingHfSecretReuseFields,
    missingStorageReuseFields,
    planExecutionRecovery,
    resumedStorageUnconfigured,
    planFromWizardState,
    planSyncFromPermissionReport,
    removeReuseOptOutKey,
    reuseAffectedScopes,
    reuseComponentLabel,
    reuseDisplay,
    reuseInspectionKey,
    reuseNamespaceFactFields,
    reuseResetFields,
    reuseSummaries,
    saveReuseOptOuts,
    shouldResetReuseForInspection,
    storageReuseFields,
    planToWizardFields,
    plannedStorageVolumeName,
    previousStepId,
    nextExecutionCompleted,
    planInvalidatesRun,
    proxyFieldsFromCluster,
    proxyPayloadFromState,
    proxySettingsChanged,
    proxyStepValid,
    resolveExpressAuthzHost,
    resolveLensNamespace,
    resolveResumeSession,
    resolveStackRowStatus,
    saveExecutionToken,
    saveResumeDraftId,
    saveResumeMode,
    saveResumeStep,
    stackVersionFacts,
    shouldAutoCheckResumedPlan,
    shouldAutoVerifyHandoff,
    shouldClearResumeOnLoadError,
    shouldLoadHandoff,
    shouldShowSetupProgress,
    stepLabel,
    adminVerificationReady,
    blockingAdminEntries,
    blockingAdminOperations,
    canRunPreflight,
    completeFailureAction,
    createResumeGate,
    executionCompletedForPlan,
    executionFailureAction,
    handoffFallbackFromVerifyError,
    permissionAdvisoryOnly,
    permissionPanelVisible,
    reportAdvisoryOperations,
    verificationFailureAction,
    verificationBlocksRun,
    verifyRefreshesOperationLedger,
    versionCheckBlocks,
    versionCheckMessage,
    vllmImageValidationError,
    wizardStepCanAdvance,
} from './clusterWizardState';
import { PermissionHandoffPanel } from './PermissionHandoffPanel';

const KUBECONFIG_GUIDE_URL = 'https://llm-d-incubation.github.io/llm-d-lens/user-guide/clusters#kubeconfig-permissions';

const COMPLETION_POLL_MS = 1000;

const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));

function completionProgressError(problem) {
    const error = new Error(problem?.detail || problem?.error || 'Could not complete cluster setup');
    if (problem && typeof problem === 'object') Object.assign(error, problem);
    return error;
}

const PROGRESS_ITEM_STATES = new Set(['ready', 'pulling', 'waiting', 'failed']);
const MIDDLE_TRUNCATE_LENGTH = 54;

/** Normalize optional structured per-image progress from the backend. */
function normalizeProgressItems(value) {
    if (!Array.isArray(value)) return undefined;
    const items = value.map((entry) => {
        if (!entry || typeof entry !== 'object') return null;
        const label = String(entry.label ?? entry.name ?? entry.image ?? '').trim();
        if (!label) return null;
        const rawState = String(entry.state ?? '').toLowerCase();
        return {
            label,
            state: PROGRESS_ITEM_STATES.has(rawState) ? rawState : 'waiting',
            message: String(entry.message ?? entry.detail ?? '').trim(),
        };
    }).filter(Boolean);
    return items.length ? items : undefined;
}

/** Keep both ends of a long image reference so the tag stays recognizable. */
function middleTruncate(value, maxLength = MIDDLE_TRUNCATE_LENGTH) {
    const text = String(value ?? '');
    if (text.length <= maxLength) return text;
    const head = Math.ceil((maxLength - 1) / 2);
    const tail = Math.max(1, Math.floor((maxLength - 1) / 2));
    return `${text.slice(0, head)}…${text.slice(-tail)}`;
}

function progressDetailTone(state) {
    if (state === 'failed') return 'text-rose-600 dark:text-rose-300';
    if (state === 'warning') return 'text-amber-700 dark:text-amber-300';
    if (state === 'running') return 'text-theme-muted';
    return 'text-theme-muted';
}

function completionProgressRows(progress) {
    const topLevelItems = normalizeProgressItems(progress?.progressItems ?? progress?.progress_items);
    const rows = (progress?.operations || []).map((item) => {
        const progressItems = normalizeProgressItems(item.progressItems ?? item.progress_items);
        return {
            key: item.id,
            label: item.title || item.id,
            state: item.state === 'done' || item.state === 'warning' || item.state === 'failed'
                ? item.state
                : item.state === 'running'
                    ? 'running'
                    : 'pending',
            detail: item.detail || undefined,
            ...(progressItems ? { progressItems } : {}),
        };
    });
    if (topLevelItems && !rows.some((row) => row.progressItems)) {
        const target = rows.find((row) => row.state === 'running') || rows[0];
        if (target) target.progressItems = topLevelItems;
    }
    return rows;
}

function mergeProgressRows(current, rows) {
    if (!rows.length) return current;
    const merged = new Map(current.map((row) => [row.key, row]));
    for (const row of rows) merged.set(row.key, { ...(merged.get(row.key) || {}), ...row });
    return [...merged.values()];
}

// Poll the operation progress record while a user operation (for example the
// image pre-pull) is still running, so its per-step detail reaches the view.
// Only the running record's row for this operation is merged, so a previous
// run's terminal record cannot overwrite the current state.
// (Execution uses the component-level waiter below so unmount can stop it.)

// eslint-disable-next-line react-refresh/only-export-components
export const STEPS = [
    { id: 'basics', label: 'General Settings' },
    { id: 'onboard', label: 'Onboard cluster' },
    { id: 'gateway', label: 'Gateway' },
    { id: 'accelerator', label: 'Accelerator' },
    { id: 'versions', label: 'llm-d stack' },
    { id: 'storage', label: 'Model Storage' },
    { id: 'review', label: 'Review' },
    { id: 'execute', label: 'Execute' },
];

const GENERAL_TABS = [
    { id: 'general', label: 'General' },
    { id: 'proxy', label: 'Proxy' },
    { id: 'advanced', label: 'Advanced' },
];

// Review's two read-only surfaces: what Lens will create, and what already
// exists on the cluster. Split across tabs so neither list pushes the other
// off-screen.
const REVIEW_TABS = [
    { id: 'plan', label: 'Plan' },
    { id: 'components', label: 'Existing components' },
];

const MODE_LABELS = { express: 'Basic', custom: 'Custom' };
const wizardStepLabel = (id) => (id === 'express' ? 'Basic setup' : stepLabel(id));

const MODE_OPTIONS = [
    {
        id: 'express',
        label: 'Basic',
        description: 'Install a Lens cluster with default configuration in one screen.',
        points: [
            'Upload kubeconfig and choose namespaces',
            'Select accelerator, model server and storage',
        ],
    },
    {
        id: 'custom',
        label: 'Custom',
        description: 'Configure every setting step by step for full control.',
        points: [
            'Choose Gateway, accelerators and llm-d stack',
            'Configure monitoring and storage',
        ],
    },
];

const MODE_SWITCH_FIELD_LABELS = {
    description: 'Description',
    proxyMode: 'Proxy mode',
    httpProxy: 'HTTP_PROXY',
    httpsProxy: 'HTTPS_PROXY',
    noProxy: 'NO_PROXY',
    monitoringMode: 'Monitoring mode',
    gatewayProvider: 'Gateway provider',
    gatewayName: 'Gateway name',
    gatewayClassName: 'Gateway class name',
    gatewayPort: 'Gateway port',
    gatewayServiceType: 'Gateway service type',
    gatewayPublicUrl: 'Gateway address',
    gatewayAuthzHost: 'Lens address',
    vllmImage: 'vLLM runtime image',
    prewarmEnabled: 'Model pre-download',
    repoId: 'Model repository',
};

// Underline tab chrome shared by the General Settings and Review tab bars: label
// text sits directly on the 1px rail and the active tab covers it with a 2px
// accent bar. Bar height stays 41px (20px line + 2x10px + 1px rail), matching
// the 41px the removed h-8 button row plus pb-2 occupied.
const WIZARD_TABLIST_CLASS = 'flex flex-wrap items-stretch gap-x-6 gap-y-1 border-b border-theme-border';
const WIZARD_TAB_CLASS = 'relative inline-flex shrink-0 items-center gap-1.5 whitespace-nowrap py-2.5 text-sm font-medium text-theme-muted transition-colors motion-reduce:transition-none hover:text-theme-text aria-selected:text-theme-text focus-visible:rounded-sm focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[var(--brand-accent)]/40';

function KubernetesMark({ className }) {
    return (
        <svg viewBox="0 0 24 24" fill="currentColor" className={className} aria-hidden="true">
            <path d="M10.204 14.35l.007.01-.999 2.413a5.171 5.171 0 0 1-2.075-2.597l2.578-.437.004.005a.44.44 0 0 1 .484.606zm-.833-2.129a.44.44 0 0 0 .173-.756l.002-.011L7.585 9.7a5.143 5.143 0 0 0-.73 3.255l2.514-.725.002-.009zm1.145-1.98a.44.44 0 0 0 .699-.337l.01-.005.15-2.62a5.144 5.144 0 0 0-3.01 1.442l2.147 1.523.004-.002zm.76 2.75l.723.349.722-.347.18-.78-.5-.623h-.804l-.5.623.179.779zm1.5-3.095a.44.44 0 0 0 .7.336l.008.003 2.134-1.513a5.188 5.188 0 0 0-2.992-1.442l.148 2.615.002.001zm10.876 5.97l-5.773 7.181a1.6 1.6 0 0 1-1.248.594l-9.261.003a1.6 1.6 0 0 1-1.247-.596l-5.776-7.18a1.583 1.583 0 0 1-.307-1.34L2.1 5.573c.108-.47.425-.864.863-1.073L11.305.513a1.606 1.606 0 0 1 1.385 0l8.345 3.985c.438.209.755.604.863 1.073l2.062 8.955c.108.47-.005.963-.308 1.34zm-3.289-2.057c-.042-.01-.103-.026-.145-.034-.174-.033-.315-.025-.479-.038-.35-.037-.638-.067-.895-.148-.105-.04-.18-.165-.216-.216l-.201-.059a6.45 6.45 0 0 0-.105-2.332 6.465 6.465 0 0 0-.936-2.163c.052-.047.15-.133.177-.159.008-.09.001-.183.094-.282.197-.185.444-.338.743-.522.142-.084.273-.137.415-.242.032-.024.076-.062.11-.089.24-.191.295-.52.123-.736-.172-.216-.506-.236-.745-.045-.034.027-.08.062-.111.088-.134.116-.217.23-.33.35-.246.25-.45.458-.673.609-.097.056-.239.037-.303.033l-.19.135a6.545 6.545 0 0 0-4.146-2.003l-.012-.223c-.065-.062-.143-.115-.163-.25-.022-.268.015-.557.057-.905.023-.163.061-.298.068-.475.001-.04-.001-.099-.001-.142 0-.306-.224-.555-.5-.555-.275 0-.499.249-.499.555l.001.014c0 .041-.002.092 0 .128.006.177.044.312.067.475.042.348.078.637.056.906a.545.545 0 0 1-.162.258l-.012.211a6.424 6.424 0 0 0-4.166 2.003 8.373 8.373 0 0 1-.18-.128c-.09.012-.18.04-.297-.029-.223-.15-.427-.358-.673-.608-.113-.12-.195-.234-.329-.349-.03-.026-.077-.062-.111-.088a.594.594 0 0 0-.348-.132.481.481 0 0 0-.398.176c-.172.216-.117.546.123.737l.007.005.104.083c.142.105.272.159.414.242.299.185.546.338.743.522.076.082.09.226.1.288l.16.143a6.462 6.462 0 0 0-1.02 4.506l-.208.06c-.055.072-.133.184-.215.217-.257.081-.546.11-.895.147-.164.014-.305.006-.48.039-.037.007-.09.02-.133.03l-.004.002-.007.002c-.295.071-.484.342-.423.608.061.267.349.429.645.365l.007-.001.01-.003.129-.029c.17-.046.294-.113.448-.172.33-.118.604-.217.87-.256.112-.009.23.069.288.101l.217-.037a6.5 6.5 0 0 0 2.88 3.596l-.09.218c.033.084.069.199.044.282-.097.252-.263.517-.452.813-.091.136-.185.242-.268.399-.02.037-.045.095-.064.134-.128.275-.034.591.213.71.248.12.556-.007.69-.282v-.002c.02-.039.046-.09.062-.127.07-.162.094-.301.144-.458.132-.332.205-.68.387-.897.05-.06.13-.082.215-.105l.113-.205a6.453 6.453 0 0 0 4.609.012l.106.192c.086.028.18.042.256.155.136.232.229.507.342.84.05.156.074.295.145.457.016.037.043.09.062.129.133.276.442.402.69.282.247-.118.341-.435.213-.71-.02-.039-.045-.096-.065-.134-.083-.156-.177-.261-.268-.398-.19-.296-.346-.541-.443-.793-.04-.13.007-.21.038-.294-.018-.022-.059-.144-.083-.202a6.499 6.499 0 0 0 2.88-3.622c.064.01.176.03.213.038.075-.05.144-.114.28-.104.266.039.54.138.87.256.154.06.277.128.448.173.036.01.088.019.13.028l.009.003.007.001c.297.064.584-.098.645-.365.06-.266-.128-.537-.423-.608zM16.4 9.701l-1.95 1.746v.005a.44.44 0 0 0 .173.757l.003.01 2.526.728a5.199 5.199 0 0 0-.108-1.674A5.208 5.208 0 0 0 16.4 9.7zm-4.013 5.325a.437.437 0 0 0-.404-.232.44.44 0 0 0-.372.233h-.002l-1.268 2.292a5.164 5.164 0 0 0 3.326.003l-1.27-2.296h-.01zm1.888-1.293a.44.44 0 0 0-.27.036.44.44 0 0 0-.214.572l-.003.004 1.01 2.438a5.15 5.15 0 0 0 2.081-2.615l-2.6-.44-.004.005z" />
        </svg>
    );
}

function OpenShiftMark({ className }) {
    return (
        <svg viewBox="0 0 24 24" fill="currentColor" className={className} aria-hidden="true">
            <path d="M21.665,11.812c-0.11-1.377-0.476-2.724-1.08-3.966L24,6.599c-0.268-0.556-0.585-1.092-0.943-1.595 l-1.601,0.583c-3.534-4.95-10.412-6.098-15.363-2.565c-3.144,2.244-4.883,5.972-4.582,9.823l1.604-0.584 c0.051,0.615,0.153,1.224,0.305,1.822L0,15.335c0.338,1.339,0.922,2.604,1.721,3.731l1.812-0.659 c3.526,4.95,10.398,6.106,15.349,2.58c1.555-1.107,2.796-2.6,3.599-4.332c0.802-1.715,1.144-3.61,0.991-5.497L21.665,11.812z M16.925,9.177c0.687,1.227,0.998,2.629,0.895,4.032l1.809-0.657c-0.063,0.856-0.282,1.694-0.646,2.471 c-1.67,3.584-5.928,5.138-9.514,3.472c-0.782-0.365-1.491-0.87-2.092-1.49l-1.813,0.66c-0.979-1.01-1.64-2.285-1.903-3.667 l3.426-1.242c-0.121-0.624-0.159-1.262-0.111-1.896H6.97l-1.604,0.583c0.294-3.932,3.72-6.881,7.652-6.587 c0.868,0.065,1.716,0.288,2.504,0.658V5.508c0.778,0.364,1.483,0.867,2.082,1.483l1.599-0.582c0.002,0.002,0.004,0.003,0.006,0.005 c0.441,0.454,0.82,0.965,1.128,1.518L16.925,9.177z" />
        </svg>
    );
}

function IstioMark({ className }) {
    return (
        <svg viewBox="0 0 24 24" fill="currentColor" className={className} aria-hidden="true">
            <path d="M4 21 20 21 10 24zM4 20 10 19 10 8zM11 19 20 20 11 0z" />
        </svg>
    );
}

function EnvoyAiGatewayMark({ className }) {
    return (
        <svg viewBox="0 0 24 24" fill="currentColor" className={className} aria-hidden="true">
            <path d="m23.351 7.593-7.068-4.379a1.034 1.034 0 0 0-.84-.117c-.02.01-.052.021-.074.032L8.471 6.105a.695.695 0 0 0-.435.68l.17 7.355c.01.298.191.595.478.765l7.068 4.38c.255.159.574.201.84.116.02-.01.053-.021.074-.032l6.898-2.976a.705.705 0 0 0 .436-.68l-.17-7.355c-.011-.297-.192-.584-.479-.765m-7.185 10.044-6.143-3.805-.149-6.388 5.995-2.583 6.143 3.805.149 6.388zm.011-6.027a.832.832 0 0 0-.414-.67l-5.06-3.135-.159.064.032 1.52 4.007 2.487.095 4.06 1.53.946.086-.032zm-6.058 7.132L5.41 15.83l-.116-4.89 2.146-.924-.042-1.69-3.327 1.435a.611.611 0 0 0-.382.595l.138 5.74c0 .265.16.52.414.67l5.516 3.422c.224.138.5.18.734.106a.15.15 0 0 1 .064-.021l3.252-1.403-1.616-1zm-2.615-6.1-1.52-.947.032 1.446 1.52.946zm2.19 5.059-.032-1.414-1.329-.83c-.021-.01-.042-.031-.053-.042l.032 1.425zm-4.751 1.902-3.476-2.158-.085-3.613 1.7-.734-.031-1.445-2.72 1.17a.527.527 0 0 0-.33.51l.106 4.336c0 .223.138.446.35.574l4.167 2.582a.822.822 0 0 0 .627.096c.021-.01.043-.01.064-.021l2.561-1.106-1.392-.86Z" />
        </svg>
    );
}

function AgentgatewayMark({ className }) {
    return (
        <svg viewBox="330 225 540 615" fill="currentColor" className={className} aria-hidden="true">
            <path d="M599.547 390.952C638.371 390.952 669.844 359.601 669.844 320.929C669.844 282.256 638.371 250.906 599.547 250.906C560.723 250.906 529.25 282.256 529.25 320.929C529.25 359.601 560.723 390.952 599.547 390.952Z" />
            <path d="M599.547 602.389C638.371 602.389 669.844 571.039 669.844 532.366C669.844 493.694 638.371 462.344 599.547 462.344C560.723 462.344 529.25 493.694 529.25 532.366C529.25 571.039 560.723 602.389 599.547 602.389Z" />
            <path d="M639.796 426.551C639.796 401.319 647.062 377.652 659.432 357.506L599.542 320.734L539.652 357.506C552.023 377.652 559.288 401.124 559.288 426.551C559.288 451.978 552.023 475.449 539.652 495.595L599.542 532.367L659.432 495.595C647.062 475.449 639.796 451.978 639.796 426.551Z" />
            <path d="M772.141 496.573C810.965 496.573 842.438 465.222 842.438 426.55C842.438 387.878 810.965 356.527 772.141 356.527C733.317 356.527 701.844 387.878 701.844 426.55C701.844 465.222 733.317 496.573 772.141 496.573Z" />
            <path d="M772.141 708.01C810.965 708.01 842.438 676.66 842.438 637.988C842.438 599.315 810.965 567.965 772.141 567.965C733.317 567.965 701.844 599.315 701.844 637.988C701.844 676.66 733.317 708.01 772.141 708.01Z" />
            <path d="M812.39 532.367C812.39 507.136 819.655 483.469 832.026 463.322L772.136 426.551L712.246 463.322C724.617 483.469 731.882 506.94 731.882 532.367C731.882 557.794 724.617 581.266 712.246 601.412L772.136 638.184L832.026 601.412C819.655 581.266 812.39 557.794 812.39 532.367Z" />
            <path d="M426.746 496.573C465.57 496.573 497.043 465.222 497.043 426.55C497.043 387.878 465.57 356.527 426.746 356.527C387.922 356.527 356.449 387.878 356.449 426.55C356.449 465.222 387.922 496.573 426.746 496.573Z" />
            <path d="M426.746 708.008C465.57 708.008 497.043 676.658 497.043 637.986C497.043 599.313 465.57 567.963 426.746 567.963C387.922 567.963 356.449 599.313 356.449 637.986C356.449 676.658 387.922 708.008 426.746 708.008Z" />
            <path d="M466.996 532.365C466.996 507.134 474.261 483.467 486.632 463.321L426.742 426.549L366.852 463.321C379.222 483.467 386.488 506.938 386.488 532.365C386.488 557.792 379.222 581.264 366.852 601.41L426.742 638.182L486.632 601.41C474.261 581.264 466.996 557.792 466.996 532.365Z" />
            <path d="M599.547 813.631C638.371 813.631 669.844 782.281 669.844 743.609C669.844 704.936 638.371 673.586 599.547 673.586C560.723 673.586 529.25 704.936 529.25 743.609C529.25 782.281 560.723 813.631 599.547 813.631Z" />
        </svg>
    );
}

function GkeGatewayMark({ className }) {
    return (
        <svg viewBox="0 0 24 24" fill="currentColor" className={className} aria-hidden="true">
            <path fillRule="evenodd" d="m14.68 13.06l4.55 2.63v.99l-4.94-2.85z" />
            <path fillRule="evenodd" d="m9.98 13.65l-5.21 3.01l-.32-.8l5.08-2.94z" />
            <path d="M11.55 3.29h.86v5.78h-.86z" />
            <path fillRule="evenodd" d="M3.25 7v10L12 22l8.74-5V7L12 2Zm15.63 8.89L12 19.78l-6.88-3.89V8.11L12 4.22l6.87 3.89v7.78Z" />
            <path fillRule="evenodd" d="m11.98 11.5l3.98-2.29l-3.98-2.3l-3.97 2.3z" />
            <path fillRule="evenodd" d="m11.52 12.3l-3.86-2.29v4.59l3.86 2.29z" />
            <path fillRule="evenodd" d="M12.48 12.3v4.59l3.86-2.29v-4.59z" />
        </svg>
    );
}

function IntelMark({ className, size = 15 }) {
    return (
        <svg width={size} height={size} viewBox="0 0 24 24" fill="currentColor" className={className} aria-hidden="true">
            <path d="M20.42 7.345v9.18h1.651v-9.18zM0 7.475v1.737h1.737V7.474zm9.78.352v6.053c0 .513.044.945.13 1.292.087.34.235.618.44.828.203.21.475.359.803.451.334.093.754.136 1.255.136h.216v-1.533c-.24 0-.445-.012-.593-.037a.672.672 0 0 1-.39-.173.693.693 0 0 1-.173-.377 4.002 4.002 0 0 1-.037-.606v-2.182h1.193v-1.416h-1.193V7.827zm-3.505 2.312c-.396 0-.76.08-1.082.241-.327.161-.6.384-.822.668l-.087.117v-.902H2.658v6.256h1.639v-3.214c.018-.588.16-1.02.433-1.299.29-.297.642-.445 1.044-.445.476 0 .841.149 1.082.433.235.284.359.686.359 1.2v3.324h1.663V12.97c.006-.89-.229-1.595-.686-2.09-.458-.495-1.1-.742-1.917-.742zm10.065.006a3.252 3.252 0 0 0-2.306.946c-.29.29-.525.637-.692 1.033a3.145 3.145 0 0 0-.254 1.273c0 .452.08.878.241 1.274.161.395.39.742.674 1.032.284.29.637.526 1.045.693.408.173.86.26 1.342.26 1.397 0 2.262-.637 2.782-1.23l-1.187-.904c-.248.297-.841.699-1.583.699-.464 0-.847-.105-1.138-.321a1.588 1.588 0 0 1-.593-.872l-.019-.056h4.915v-.587c0-.451-.08-.872-.235-1.267a3.393 3.393 0 0 0-.661-1.033 3.013 3.013 0 0 0-1.02-.692 3.345 3.345 0 0 0-1.311-.248zm-16.297.118v6.256h1.651v-6.256zm16.278 1.286c1.132 0 1.664.797 1.664 1.255l-3.32.006c0-.458.525-1.255 1.656-1.261zm7.073 3.814a.606.606 0 0 0-.606.606.606.606 0 0 0 .606.606.606.606 0 0 0 .606-.606.606.606 0 0 0-.606-.606zm-.008.105a.5.5 0 0 1 .002 0 .5.5 0 0 1 .5.501.5.5 0 0 1-.5.5.5.5 0 0 1-.5-.5.5.5 0 0 1 .498-.5zm-.233.155v.699h.13v-.285h.093l.173.285h.136l-.18-.297a.191.191 0 0 0 .118-.056c.03-.03.05-.074.05-.136 0-.068-.02-.117-.063-.154-.037-.038-.105-.056-.185-.056zm.13.099h.154c.019 0 .037.006.056.012a.064.064 0 0 1 .037.031c.013.013.012.031.012.056a.124.124 0 0 1-.012.055.164.164 0 0 1-.037.031c-.019.006-.037.013-.056.013h-.154Z" />
        </svg>
    );
}

function NvidiaMark({ className, size = 15 }) {
    return (
        <svg width={size} height={size} viewBox="0 0 24 24" fill="currentColor" className={className} aria-hidden="true">
            <path d="M8.948 8.798v-1.43a6.7 6.7 0 0 1 .424-.018c3.922-.124 6.493 3.374 6.493 3.374s-2.774 3.851-5.75 3.851c-.398 0-.787-.062-1.158-.185v-4.346c1.528.185 1.837.857 2.747 2.385l2.04-1.714s-1.492-1.952-4-1.952a6.016 6.016 0 0 0-.796.035m0-4.735v2.138l.424-.027c5.45-.185 9.01 4.47 9.01 4.47s-4.08 4.964-8.33 4.964c-.37 0-.733-.035-1.095-.097v1.325c.3.035.61.062.91.062 3.957 0 6.82-2.023 9.593-4.408.459.371 2.34 1.263 2.73 1.652-2.633 2.208-8.772 3.984-12.253 3.984-.335 0-.653-.018-.971-.053v1.864H24V4.063zm0 10.326v1.131c-3.657-.654-4.673-4.46-4.673-4.46s1.758-1.944 4.673-2.262v1.237H8.94c-1.528-.186-2.73 1.245-2.73 1.245s.68 2.412 2.739 3.11M2.456 10.9s2.164-3.197 6.5-3.533V6.201C4.153 6.59 0 10.653 0 10.653s2.35 6.802 8.948 7.42v-1.237c-4.84-.6-6.492-5.936-6.492-5.936z" />
        </svg>
    );
}

// Official two-tone vLLM mark from the vLLM media kit (vLLM-Logo.svg):
// yellow left triangle, blue right slanted shape.
function VllmMark({ className }) {
    return (
        <svg viewBox="0 0 24 24" className={className} aria-hidden="true">
            <path d="M9.83 24V5.142H.4Z" fill="var(--brand-vllm-yellow)" />
            <path d="m23.6 0-8.721 4.59L9.829 24h7.41z" fill="var(--brand-vllm-blue)" />
        </svg>
    );
}

// Official SGLang icon from assets/logo_square.svg in
// https://github.com/sgl-project/sglang: two connected nodes and a code tile.
// The embedded raster glyph inside the tile is redrawn as vector strokes so
// the mark stays monochrome via currentColor.
function SglangMark({ className }) {
    return (
        <svg viewBox="0 0 555.625 638.625" fill="none" stroke="currentColor" className={className} aria-hidden="true">
            <g transform="translate(-763.1875 -908.1875)" strokeWidth="20.625">
                <path d="M1226.19 1083.5C1226.19 1171.04 1122.85 1258.59 1019.5 1258.59" />
                <path d="M938.5 1204.5C1005.83 1204.5 1073.15 1305.05 1073.15 1405.6" />
                <path d="M773.5 1204C773.5 1158.44 810.436 1121.5 856 1121.5 901.563 1121.5 938.5 1158.44 938.5 1204 938.5 1249.56 901.563 1286.5 856 1286.5 810.436 1286.5 773.5 1249.56 773.5 1204Z" />
                <path d="M1143.5 1001C1143.5 955.437 1180.44 918.5 1226 918.5 1271.56 918.5 1308.5 955.437 1308.5 1001 1308.5 1046.56 1271.56 1083.5 1226 1083.5 1180.44 1083.5 1143.5 1046.56 1143.5 1001Z" />
                <path d="M980.5 1427.33C980.5 1415.28 990.275 1405.5 1002.33 1405.5L1143.67 1405.5C1155.72 1405.5 1165.5 1415.28 1165.5 1427.33L1165.5 1514.67C1165.5 1526.72 1155.72 1536.5 1143.67 1536.5L1002.33 1536.5C990.275 1536.5 980.5 1526.72 980.5 1514.67Z" />
            </g>
            <g strokeWidth="12" strokeLinecap="round" strokeLinejoin="round">
                <path d="M280 532 262 563 280 594" />
                <path d="M325 527 295 599" />
                <path d="M340 532 358 563 340 594" />
            </g>
        </svg>
    );
}

// vLLM-omni's official logo is the vLLM base mark plus an OMNI wordmark
// (vllm_omni/entrypoints/cli/logo.py), so it shares VllmMark.
const MODEL_SERVER_ICONS = {
    vllm: VllmMark,
    'vllm-omni': VllmMark,
    sglang: SglangMark,
};

const MODEL_SERVER_ICON_CLASS = {
    sglang: 'text-[var(--brand-sglang)]',
};

const ACCELERATOR_VENDOR_ICONS = {
    intel: IntelMark,
    nvidia: NvidiaMark,
};

const ACCELERATOR_VENDOR_ICON_CLASS = {
    intel: 'text-[var(--brand-intel)]',
    nvidia: 'text-[var(--brand-nvidia)]',
};

function AcceleratorVendorSelectIcon({ vendorId, className, ...props }) {
    const VendorIcon = ACCELERATOR_VENDOR_ICONS[vendorId];
    if (!VendorIcon) return null;
    return (
        <VendorIcon
            {...props}
            size={15}
            className={cn(className, ACCELERATOR_VENDOR_ICON_CLASS[vendorId])}
        />
    );
}

const ONBOARD_PROVIDER_ICONS = {
    kubernetes: KubernetesMark,
    openshift: OpenShiftMark,
};

const GATEWAY_PROVIDER_ICONS = {
    istio: IstioMark,
    'envoy-ai-gateway': EnvoyAiGatewayMark,
    agentgateway: AgentgatewayMark,
    gke: GkeGatewayMark,
};

const GATEWAY_PROVIDER_ICON_CLASS = {
    istio: 'text-[var(--brand-istio)]',
};

function isPermissionError(error) {
    return error?.status === 403
        || error?.code === 'kubernetes_permission_denied'
        || error?.code === 'operation_blocked';
}

const ACCESS_MODE_LABEL = { dra: 'DRA', plugin: 'Device plugin' };
const ACCESS_MODE_SHORT = { dra: 'DRA', plugin: 'Device plugin' };
const ACCELERATOR_MODE_HELP = {
    intel: {
        dra: {
            text: 'Kubernetes Dynamic Resource Allocation via Intel Resource Drivers for Kubernetes.',
            url: 'https://github.com/intel/intel-resource-drivers-for-kubernetes',
        },
        plugin: {
            text: 'Kubernetes device plugin for Intel GPUs (intel-device-plugins-for-kubernetes).',
            url: 'https://github.com/intel/intel-device-plugins-for-kubernetes',
        },
    },
    nvidia: {
        dra: {
            text: 'Kubernetes Dynamic Resource Allocation via NVIDIA k8s-dra-driver-gpu.',
            url: 'https://github.com/NVIDIA/k8s-dra-driver-gpu',
        },
        plugin: {
            text: 'Kubernetes device plugin for NVIDIA GPUs (k8s-device-plugin).',
            url: 'https://github.com/NVIDIA/k8s-device-plugin',
        },
    },
};
const ACCELERATOR_MODE_HELP_DEFAULT = {
    dra: {
        text: 'Kubernetes Dynamic Resource Allocation.',
        url: 'https://kubernetes.io/docs/concepts/scheduling-eviction/dynamic-resource-allocation/',
    },
    plugin: {
        text: 'Kubernetes device plugin API.',
        url: 'https://kubernetes.io/docs/concepts/extend-kubernetes/compute-storage-net/device-plugins/',
    },
};
const GATEWAY_PROVIDER_LABEL = {
    istio: 'Istio',
    gke: 'GKE Gateway',
    agentgateway: 'Agentgateway',
    'envoy-ai-gateway': 'Envoy AI Gateway',
};
const STORAGE_KIND_LABEL = { 'local-disk': 'hostPath', nfs: 'NFS' };
// Every planned volume needs a capacity; an adopted claim that does not report
// its size records the same nominal value the backend uses.
const STORAGE_DEFAULT_CAPACITY = '100Gi';
const EXPRESS_STORAGE_DEFAULT_CAPACITY = '1Ti';

function ReviewRow({ icon: Icon, label, children }) {
    return (
        <div className="grid grid-cols-1 gap-1.5 py-3 first:pt-0 last:pb-0 sm:grid-cols-[10rem_minmax(0,1fr)] sm:gap-4">
            <dt className="flex items-center gap-2 text-[11px] font-medium text-theme-muted sm:pt-0.5">
                {Icon && <Icon size={13} aria-hidden="true" className="shrink-0 text-theme-muted" />}
                <span>{label}</span>
            </dt>
            <dd className="min-w-0 text-xs leading-relaxed text-theme-text">{children}</dd>
        </div>
    );
}

function ReviewFacts({ items }) {
    return (
        <div className="space-y-1.5">
            {items.map((item) => {
                const valueClassName = cn(
                    'min-w-0 break-words text-xs text-theme-text',
                    item.mono && 'break-all font-mono text-[11px]',
                );
                const valueNode = <span className={valueClassName}>{item.value}</span>;
                return (
                    <div key={item.label} className="grid grid-cols-[4.75rem_minmax(0,1fr)] items-baseline gap-2">
                        <span className="text-[11px] text-theme-muted">{item.label}</span>
                        {item.help ? (
                            <div className="flex min-w-0 items-start gap-1.5">
                                {valueNode}
                                <HelpTooltip
                                    label={item.help.label}
                                    className="relative shrink-0"
                                    iconSize={12}
                                    tooltipClassName="left-0 top-full w-72 max-w-[min(22rem,85vw)] pt-1"
                                >
                                    {item.help.content}
                                </HelpTooltip>
                            </div>
                        ) : valueNode}
                    </div>
                );
            })}
        </div>
    );
}

function SubStepNumber({ number }) {
    return (
        <span aria-hidden="true" className="flex h-5 w-5 shrink-0 items-center justify-center rounded-md border border-[color-mix(in_srgb,var(--brand-accent)_45%,var(--border-color))] bg-[color-mix(in_srgb,var(--brand-accent)_8%,var(--bg-card))] text-[11px] font-semibold leading-none text-[var(--brand-accent)]">{number}</span>
    );
}

function SubStepLegend({ number, children }) {
    return (
        <legend className="mb-2 flex items-center gap-2 text-base font-semibold text-theme-text">
            <SubStepNumber number={number} />
            {children}
        </legend>
    );
}

/** Compact read-only notice shown in place of inputs the inspection proved reusable. */
function ReuseSummary({ children }) {
    return (
        <div className="flex flex-wrap items-center gap-2 rounded-lg border border-emerald-500/30 bg-emerald-500/10 px-3 py-2 text-xs text-emerald-700 dark:text-emerald-200">
            <Badge tone="success" size="xs">Reused</Badge>
            <span className="min-w-0 flex-1 break-words">{children}</span>
        </div>
    );
}

/** Names joined for a sentence: "a, b and c". */
function formatNameList(items = []) {
    const names = (items || []).filter(Boolean);
    if (names.length <= 1) return names.join('');
    return `${names.slice(0, -1).join(', ')} and ${names[names.length - 1]}`;
}

/**
 * The reuse notice above the configuration steps. `reused` explains what the
 * inspection adopts; `cleared` confirms an opt-out and offers to undo it, so the
 * state is never conveyed by colour alone.
 */
export function ReuseNoticeBanner({ state = 'reused', namespaces = [], verifiedAt = '', evidenceSource = '', scopes = [], busy = false, remembered = true, onClear, onRestore }) {
    const cleared = state === 'cleared';
    const scopeList = formatNameList(scopes);
    const text = cleared
        ? [
            `Reuse defaults cleared${scopeList ? ` for ${scopeList}` : ''}.`,
            namespaces.length
                ? `${formatNameList(namespaces)} ${namespaces.length > 1 ? 'are' : 'is'} still present, so the plan keeps ${namespaces.length > 1 ? 'them' : 'it'} as already present.`
                : '',
            remembered
                ? 'Each affected step asks for its values again, and this choice is remembered for these namespaces.'
                : 'Each affected step asks for its values again.',
        ].filter(Boolean).join(' ')
        : [
            `Reused from ${namespaces.join(' and ')}`
                + (verifiedAt ? ` (${evidenceSource === 'legacy-marker' ? 'earlier admin handoff' : 'verified by administrator'} on ${verifiedAt.slice(0, 10)})` : '')
                + '.',
            'Already-present components are skipped.',
            scopeList ? `Clearing reuse restores the inputs on ${scopeList}.` : '',
        ].filter(Boolean).join(' ');
    return (
        <div role={cleared ? 'status' : undefined} className={cleared
            ? 'flex flex-wrap items-center gap-2 rounded-lg border border-sky-500/30 bg-sky-500/10 p-3 text-xs text-sky-700 dark:text-sky-200'
            : 'flex flex-wrap items-center gap-2 rounded-lg border border-emerald-500/30 bg-emerald-500/10 p-3 text-xs text-emerald-700 dark:text-emerald-200'}>
            <CheckCircle2 className="h-4 w-4 shrink-0" aria-hidden="true" />
            <span className="min-w-0 flex-1">{text}</span>
            {cleared
                ? <Button variant="outline" size="sm" onClick={onRestore} disabled={busy} isLoading={busy}>Use reuse again</Button>
                : <Button variant="outline" size="sm" onClick={onClear} disabled={busy} isLoading={busy}>Clear reuse defaults</Button>}
        </div>
    );
}

/** Structured per-image progress for the image pre-pull operation. */
export function ExecutionProgressDetail({ state, detail, progressItems }) {
    const [showWaiting, setShowWaiting] = useState(false);
    const items = normalizeProgressItems(progressItems);

    if (!items) {
        if (!detail) return null;
        return (
            <p className={cn('mt-0.5 break-words text-[11px]', progressDetailTone(state))}>
                {detail}
            </p>
        );
    }

    const readyCount = items.filter((item) => item.state === 'ready').length;
    const waiting = items.filter((item) => item.state === 'waiting');
    const collapseWaiting = waiting.length > 3 && !showWaiting;
    const visibleItems = collapseWaiting
        ? items.filter((item) => item.state !== 'waiting')
        : items;
    const percent = items.length ? Math.round((readyCount / items.length) * 100) : 0;

    return (
        <div className="mt-1 space-y-1.5">
            <div className="flex flex-wrap items-baseline justify-between gap-x-3 gap-y-0.5">
                <p className="text-[11px] font-medium text-theme-text">
                    {`Pulling images · ${readyCount} of ${items.length} ready`}
                </p>
                {waiting.length > 0 && (
                    <span className="text-[10px] text-theme-muted">{`${waiting.length} waiting`}</span>
                )}
            </div>
            <div
                role="progressbar"
                aria-label={`Image pull: ${readyCount} of ${items.length} ready`}
                aria-valuemin={0}
                aria-valuemax={items.length}
                aria-valuenow={readyCount}
                className="h-1 w-full overflow-hidden rounded-full bg-theme-border"
            >
                <div
                    className={cn(
                        'h-full rounded-full transition-[width] duration-300 motion-reduce:transition-none',
                        readyCount === items.length
                            ? 'bg-emerald-500 dark:bg-emerald-400'
                            : 'bg-sky-500 dark:bg-sky-400',
                    )}
                    style={{ width: `${percent}%` }}
                />
            </div>
            <ul className="space-y-0.5">
                {visibleItems.map((item, index) => (
                    <li key={`${item.label}-${index}`} className="flex items-start gap-2 py-0.5 text-[11px]">
                        <span className="mt-0.5 flex h-3.5 w-3.5 shrink-0 items-center justify-center" aria-hidden="true">
                            {item.state === 'ready' && <Check size={12} className="text-emerald-600 dark:text-emerald-400" />}
                            {item.state === 'pulling' && <Spinner size="xs" className="text-sky-600 dark:text-sky-400" />}
                            {item.state === 'failed' && <AlertTriangle size={12} className="text-rose-600 dark:text-rose-400" />}
                            {item.state === 'waiting' && <span className="h-1.5 w-1.5 rounded-full bg-slate-500/70" />}
                        </span>
                        <span className="min-w-0 flex-1">
                            <span className="flex items-start justify-between gap-2">
                                <span
                                    className="min-w-0 break-all font-mono text-[11px] text-theme-text"
                                    title={item.label}
                                >
                                    {middleTruncate(item.label)}
                                </span>
                                <span className={cn('shrink-0', {
                                    'text-emerald-600 dark:text-emerald-400': item.state === 'ready',
                                    'text-sky-600 dark:text-sky-400': item.state === 'pulling',
                                    'text-theme-muted': item.state === 'waiting',
                                    'text-rose-600 dark:text-rose-400': item.state === 'failed',
                                })}>
                                    {item.state === 'ready' ? 'Ready'
                                        : item.state === 'pulling' ? 'Pulling'
                                            : item.state === 'failed' ? 'Failed' : 'Waiting'}
                                </span>
                            </span>
                            {item.state === 'failed' && item.message && (
                                <span className="mt-0.5 block break-words text-[10px] text-rose-600 dark:text-rose-300">
                                    {item.message}
                                </span>
                            )}
                        </span>
                    </li>
                ))}
            </ul>
            {waiting.length > 3 && (
                <Button
                    variant="ghost"
                    size="xs"
                    onClick={() => setShowWaiting((current) => !current)}
                    aria-expanded={showWaiting}
                    className="h-6 px-1 text-[10px]"
                >
                    {showWaiting ? 'Hide waiting' : `Show ${waiting.length} waiting`}
                </Button>
            )}
        </div>
    );
}


const ACCELERATOR_VENDORS = [
    { id: 'intel', label: 'Intel GPU', disabled: false, accessModes: ['dra', 'plugin'] },
    { id: 'nvidia', label: 'Nvidia GPU', disabled: true, accessModes: ['dra', 'plugin'] },
];

function request(path, options = {}) {
    return requestJson(path, { headers: { 'Content-Type': 'application/json' }, ...options });
}

function InlineHfTokenBanner({
    message,
    token,
    onTokenChange,
    onSave,
    busy,
    disabled,
    error,
}) {
    return (
        <div
            role="status"
            className="space-y-2 rounded-lg border border-amber-500/30 bg-amber-500/10 px-3 py-2.5 text-xs text-amber-700 dark:text-amber-200"
        >
            <div className="flex flex-wrap items-center gap-2">
                <AlertTriangle size={13} className="shrink-0" aria-hidden="true" />
                <span className="min-w-0 flex-1">{message}</span>
                <Input
                    type="password"
                    autoComplete="new-password"
                    value={token}
                    onChange={(event) => onTokenChange(event.target.value)}
                    placeholder="hf_..."
                    aria-label="Hugging Face token"
                    disabled={busy || disabled}
                    className="h-8 w-48 py-1 text-xs sm:w-56"
                />
                <Button
                    variant="outline"
                    size="sm"
                    onClick={onSave}
                    isLoading={busy}
                    disabled={disabled || busy || !token.trim()}
                >
                    Save token
                </Button>
            </div>
            {error && (
                <p role="alert" className="text-[11px] text-rose-600 dark:text-rose-300">
                    {error}
                </p>
            )}
        </div>
    );
}

function secretValuesFor(operation, hfToken, { hfTokenSaved = false } = {}) {
    if (operation?.secretCopy) return undefined;
    const fields = Array.isArray(operation?.userSecretFields) ? operation.userSecretFields : [];
    if (!fields.length) return undefined;
    const trimmed = hfToken.trim();
    if (fields.includes('HF_TOKEN') && !trimmed && hfTokenSaved && fields.length === 1) {
        return undefined;
    }
    const values = {};
    for (const field of fields) {
        if (field === 'HF_TOKEN') values[field] = trimmed;
        else values[field] = '';
    }
    return values;
}

// Polls the llm-d versions step's real llm-d / llm-d-benchmark downloads
// (see llm_d_lens.cluster.repo_downloads on the backend) until both refs
// that were requested reach a terminal state (ready/failed), reporting
// intermediate progress via `onUpdate` so the UI can show live status.


export function CreateClusterWizard({ onClose, onCreated }) {
    // The application database is configured once at install time by the
    // online installer (see llm_d_lens/db/bootstrap_cli.py), not here -- this is
    // just a sanity check that surfaces a clear error if that step was ever skipped.
    const [dbStatus, setDbStatus] = useState(null); // null while loading, else DatabaseStatus
    const [dbStatusError, setDbStatusError] = useState('');
    useEffect(() => {
        let cancelled = false;
        request('/api/v1/system/database')
            .then((status) => {
                if (!cancelled) setDbStatus(status);
            })
            .catch((err) => {
                if (!cancelled) setDbStatusError(errorMessage(err));
            });
        return () => {
            cancelled = true;
        };
    }, []);

    // Creation mode is the first choice for a new wizard. A resumable draft
    // restores it from localStorage in the resume effect below.
    const [creationMode, setCreationMode] = useState(() => (
        loadResumeDraftId() ? (loadResumeMode() || 'custom') : null
    )); // null | 'express' | 'custom'
    const [stepId, setStepId] = useState(() => (
        loadResumeDraftId() && loadResumeMode() === 'express' ? 'express' : 'basics'
    ));
    const [modeSwitchTarget, setModeSwitchTarget] = useState(null);
    const [cluster, setCluster] = useState(null); // created on Step 2 (Onboard cluster)
    const [error, setError] = useState('');
    // The cluster (usually an unfinished draft) that holds this Lens namespace.
    const [namespaceConflict, setNamespaceConflict] = useState(null);
    // Result of a draft discard that left administrator-only cluster-scoped
    // objects behind (with the cleanup script to remove them).
    const [discardResult, setDiscardResult] = useState(null);
    const [busy, setBusy] = useState(false);

    // Configuration-first plan state. Every configuration step saves the plan
    // through PUT /plan; Review evaluates its permission report and Execute
    // runs the guarded operations with the same plan hash.
    const [plan, setPlan] = useState(null);
    const [planHash, setPlanHash] = useState(null);
    const [, setPlanVersion] = useState(null);
    const [permissionReport, setPermissionReport] = useState(null);
    const [permissionBusy, setPermissionBusy] = useState(false);
    const [permissionError, setPermissionError] = useState('');
    const [executionToken, setExecutionToken] = useState(null);
    const [resumeBusy, setResumeBusy] = useState(false);
    const [resumeError, setResumeError] = useState('');
    const [resumeAttempt, setResumeAttempt] = useState(0);
    const [executionBlocked, setExecutionBlocked] = useState(false);
    const [cancelling, setCancelling] = useState(false);
    const [notice, setNotice] = useState('');

    // Plan-scoped administrator handoff (also used after a 403 during Execute).
    const [remediationScript, setRemediationScript] = useState('');
    const [remediationInfo, setRemediationInfo] = useState(null);
    const [includeAdvisoryUpgrades, setIncludeAdvisoryUpgrades] = useState(true);
    const includeAdvisoryRef = useRef(true);
    const [handoffInfo, setHandoffInfo] = useState(null);
    const [operationLedger, setOperationLedger] = useState({});
    const [handoffBusy, setHandoffBusy] = useState(false);
    // Script generation is a separate request from the handoff status/verify
    // call. Keeping its own flag stops a handoff load from making the panel think
    // a script is already being generated (and vice versa).
    const [scriptBusy, setScriptBusy] = useState(false);
    const [handoffError, setHandoffError] = useState('');
    const [handoffWarning, setHandoffWarning] = useState('');

    // The generated script renders this choice, so a change drops the held copy by
    // derivation below and the panel fetches the matching script; nothing is
    // regenerated by hand.
    const handleIncludeAdvisoryChange = (next) => {
        const value = Boolean(next);
        if (value === includeAdvisoryRef.current) return;
        includeAdvisoryRef.current = value;
        setIncludeAdvisoryUpgrades(value);
    };

    // The script renders the plan plus this choice, so a new plan or a flipped
    // checkbox makes the held copy wrong, not merely outdated. The server's own
    // report fields are the key, so one rule covers both cases.
    const remediationScriptIsCurrent = Boolean(remediationScript)
        && Boolean(remediationInfo?.planHash)
        && remediationInfo?.planHash === permissionReport?.planHash
        && Boolean(remediationInfo?.advisoryIncluded) === Boolean(includeAdvisoryUpgrades);

    // Step 0: General Settings
    const [name, setName] = useState('');
    const [description, setDescription] = useState('');
    // Active General panel tab (UI-only, not persisted).
    const [generalTab, setGeneralTab] = useState('general');
    const generalTabRefs = useRef({});
    const handleGeneralTabKeyDown = (event) => {
        const currentIndex = GENERAL_TABS.findIndex((tab) => tab.id === generalTab);
        if (currentIndex < 0) return;
        let nextIndex = null;
        if (event.key === 'ArrowRight') nextIndex = (currentIndex + 1) % GENERAL_TABS.length;
        else if (event.key === 'ArrowLeft') nextIndex = (currentIndex - 1 + GENERAL_TABS.length) % GENERAL_TABS.length;
        else if (event.key === 'Home') nextIndex = 0;
        else if (event.key === 'End') nextIndex = GENERAL_TABS.length - 1;
        if (nextIndex === null) return;
        event.preventDefault();
        const nextTab = GENERAL_TABS[nextIndex];
        setGeneralTab(nextTab.id);
        generalTabRefs.current[nextTab.id]?.focus();
    };
    // Active Review panel tab (UI-only, not persisted).
    const [reviewTab, setReviewTab] = useState('plan');
    const reviewTabRefs = useRef({});
    const handleReviewTabKeyDown = (event) => {
        const currentIndex = REVIEW_TABS.findIndex((tab) => tab.id === reviewTab);
        if (currentIndex < 0) return;
        let nextIndex = null;
        if (event.key === 'ArrowRight') nextIndex = (currentIndex + 1) % REVIEW_TABS.length;
        else if (event.key === 'ArrowLeft') nextIndex = (currentIndex - 1 + REVIEW_TABS.length) % REVIEW_TABS.length;
        else if (event.key === 'Home') nextIndex = 0;
        else if (event.key === 'End') nextIndex = REVIEW_TABS.length - 1;
        if (nextIndex === null) return;
        event.preventDefault();
        const nextTab = REVIEW_TABS[nextIndex];
        setReviewTab(nextTab.id);
        reviewTabRefs.current[nextTab.id]?.focus();
    };
    // Execute substeps stack on one page; these refs reveal them on demand.
    const permissionsSectionRef = useRef(null);
    const setupSectionRef = useRef(null);
    const prevSetupProgressRef = useRef(false);
    const revealExecuteSection = (ref, { focus = false } = {}) => {
        const node = ref.current;
        if (!node) return;
        if (focus) node.focus({ preventScroll: true });
        const reduceMotion = node.ownerDocument?.defaultView?.matchMedia?.('(prefers-reduced-motion: reduce)').matches;
        node.scrollIntoView?.({ behavior: reduceMotion ? 'instant' : 'smooth', block: 'start' });
    };
    const reviewPermissions = () => revealExecuteSection(permissionsSectionRef, { focus: true });
    // Step 2: onboard cluster
    const [onboardProvider, setOnboardProvider] = useState(DEFAULT_ONBOARD_PROVIDER);
    const [file, setFile] = useState(null);
    // "I have kubeconfig" (upload) vs "Bootstrap via Kubespray" -- see
    // docs/design/cluster-design.md#kubernetes-bootstrap. Bootstrapping only ever produces a
    // kubeconfig string that gets wrapped into a synthetic File below, so
    // every other Step 2 field/validation/submit path stays untouched.
    const [kubeconfigSource, setKubeconfigSource] = useState('upload'); // 'upload' | 'bootstrap'
    // Remount the native file input when a failed draft is discarded so the
    // same file can be selected again (a value-less input keeps the old file).
    const [kubeconfigInputKey, setKubeconfigInputKey] = useState(0);

    // Proxy settings (cluster-level, not part of the plan) live in General Settings → Proxy.
    const [proxyMode, setProxyMode] = useState('auto');
    const [httpProxy, setHttpProxy] = useState('');
    const [httpsProxy, setHttpsProxy] = useState('');
    const [noProxy, setNoProxy] = useState('');

    // Step 5: the llm-d component versions are fixed by the Lens stack profile
    // (GET /api/v1/versions) and shown read-only; they are never user choices.
    const [stackVersions, setStackVersions] = useState(null);
    // Version values written into the plan. They default from the read stack
    // profile and are restored on resume so a saved plan never loses them.
    const [routerVersion, setRouterVersion] = useState('');
    const [gieVersion, setGieVersion] = useState('');
    const [ippVersion, setIppVersion] = useState('');
    const [lwsVersion, setLwsVersion] = useState('');
    // Optional cluster-wide vLLM runtime image override (empty = hardware profile default).
    const [vllmImage, setVllmImage] = useState('');
    // UI-only inline editor state for the cluster vLLM runtime image row.
    const [vllmImageEditing, setVllmImageEditing] = useState(false);
    // UI-only model-server selection. Only vLLM is enabled today and the
    // provisioning plan has no model-server field (StackPlan carries vllmImage
    // only), so selection never changes the saved plan.
    const [modelServer, setModelServer] = useState(DEFAULT_MODEL_SERVER);
    // Shared llm-d Gateway provider installed once at cluster creation (the
    // model service then publishes HTTPRoute/IPP against it).
    const [gatewayProvider, setGatewayProvider] = useState('istio');
    // Raw Gateway namespace input; empty follows the Lens namespace.
    const [gatewayNamespace, setGatewayNamespace] = useState('');
    const [gatewayNamespaceTouched, setGatewayNamespaceTouched] = useState(false);
    const [gatewayReuseCheck, setGatewayReuseCheck] = useState(null);
    const [lensNamespace, setLensNamespace] = useState('');
    const [lensNamespaceTouched, setLensNamespaceTouched] = useState(false);
    const [lensNamespaceReused, setLensNamespaceReused] = useState(false);
    const [serverLensNamespaceImmutable, setServerLensNamespaceImmutable] = useState(false);
    const [componentReport, setComponentReport] = useState(null);
    const [componentReportBusy, setComponentReportBusy] = useState(false);
    const [componentReportError, setComponentReportError] = useState('');
    const [gatewayName, setGatewayName] = useState('');
    const [gatewayClassName, setGatewayClassName] = useState('');
    // "create" for a new Lens namespace; "existing" when the inspected
    // namespace predates Lens, so the plan never applies a Namespace object.
    const [gatewayNamespaceMode, setGatewayNamespaceMode] = useState('create');
    const [gatewayServiceType, setGatewayServiceType] = useState('');
    const [gatewayPort, setGatewayPort] = useState('');
    // Optional externally reachable Gateway host/IP (or full URL); empty lets
    // Lens derive one from the cluster.
    const [gatewayPublicUrl, setGatewayPublicUrl] = useState('');
    const [gatewayAuthzHost, setGatewayAuthzHost] = useState('');
    // UI-only disclosure for the Gateway step's "Customize gateway" sub-step.
    // Not persisted; the wizard stays mounted across step changes so Back/Next
    // keeps the user's choice. A fresh wizard mount starts collapsed.
    const [gatewayCustomizeOpen, setGatewayCustomizeOpen] = useState(false);
    // UI-only disclosure for the observability "Custom" values. Not persisted; the
    // wizard stays mounted across step changes so Back/Next keeps the choice.
    const [monitoringCustomOpen, setMonitoringCustomOpen] = useState(false);
    // Image pre-pull is on for new clusters with accelerators; a reused
    // namespace overrides this from its detected DaemonSet.
    const [imagePrepullEnabled, setImagePrepullEnabled] = useState(undefined);
    // Per-uid inotify instance limit Lens applies to every node; kind's 128
    // default is exhausted by a busy node ("too many open files").
    const [inotifyMaxUserInstances, setInotifyMaxUserInstances] = useState('8192');
    const [lensHosts, setLensHosts] = useState([]);
    // Real download progress for the refs above (see repo_downloads on the
    // backend) -- populated while goNext() from this step is in flight.
    const [versionsDownloading, setVersionsDownloading] = useState(false);
    const [versionsDownloadStatus, setVersionsDownloadStatus] = useState(null); // { llmD, llmDBenchmark }
    const [versionsDownloadError, setVersionsDownloadError] = useState('');
    const softwareDownloadRunRef = useRef(0);
    const softwareDownloadStartedForRef = useRef(null);
    // Model-server/router image pre-pull onto every node for the selected accelerators.
    // Gateway API / Gateway API Inference Extension / llm-d Router CRD presence on the cluster.
    const [crdStatus, setCrdStatus] = useState(null); // { gateway_api, gateway_api_inference_extension, llm_d_router }
    // LeaderWorkerSet controller + DisaggregatedSet API used by the P/D Guide.
    const [lwsStatus, setLwsStatus] = useState(null); // { ready, crd, controller, version, message }
    // Reachability + Kubernetes-version check after the kubeconfig upload.
    const [k8sCheck, setK8sCheck] = useState(null); // { reachable, version, min_k8s_version, supported }
    // A `forbidden` version read during configuration is a warning, not a block.
    const [k8sWarning, setK8sWarning] = useState('');

    // Step 5 (index 4, llm-d stack): mandatory cluster monitoring configuration.
    const [monitoringMode, setMonitoringMode] = useState('managed');
    const [monitoringNamespace, setMonitoringNamespace] = useState('');
    const [monitoringNamespaceEdited, setMonitoringNamespaceEdited] = useState(false);
    const [grafanaNamespace, setGrafanaNamespace] = useState('');
    const [grafanaNamespaceEdited, setGrafanaNamespaceEdited] = useState(false);
    const [expressExtraNamespacesOpen, setExpressExtraNamespacesOpen] = useState(false);
    const [prometheusUrl, setPrometheusUrl] = useState('');
    const [grafanaUrl, setGrafanaUrl] = useState('');
    const [prometheusNodePort, setPrometheusNodePort] = useState('');
    const [grafanaNodePort, setGrafanaNodePort] = useState('');
    const [monitoringHost, setMonitoringHost] = useState('');
    const [installAcceleratorExporters, setInstallAcceleratorExporters] = useState(true);

    // Step 4: accelerator (optional). Selection only writes the plan; the
    // driver/plugin install is deferred to Execute.
    const [acceleratorVendors, setAcceleratorVendors] = useState(ACCELERATOR_VENDORS);
    // vendor -> model-server image (repository and version). Owned by the
    // hardware profile, not the pinned stack, so it is read from capabilities.
    const [modelServerImages, setModelServerImages] = useState({});
    // Multi-vendor: vendor id -> single selected driver access mode. Candidates
    // are the device-plugin-supported hardware profiles, not cluster discovery.
    // A fresh wizard preselects the first enabled accelerator and its first mode.
    const [selectedAccelerators, setSelectedAccelerators] = useState(
        () => defaultSelectedAccelerators(ACCELERATOR_VENDORS, accessModesForVendor),
    );
    // The profile-derived default only applies until the operator, a resumed
    // plan or reuse defaults choose the selection explicitly.
    const acceleratorSelectionTouchedRef = useRef(false);
    const [acceleratorSelectionSource, setAcceleratorSelectionSource] = useState('default');
    const acceleratorSelectionSourceRef = useRef('default');
    const latestWizardStateRef = useRef(null);
    const applyAcceleratorSource = useCallback((source) => {
        acceleratorSelectionSourceRef.current = source;
        setAcceleratorSelectionSource(source);
    }, []);
    // Hardware profiles drive both the accelerator candidates and their runtime
    // images. Express mode waits for them instead of falling back silently.
    const [hardwareProfilesStatus, setHardwareProfilesStatus] = useState('loading');
    const [hardwareProfilesError, setHardwareProfilesError] = useState('');
    const [hardwareProfilesAttempt, setHardwareProfilesAttempt] = useState(0);

    // Accelerator candidates come from the registered hardware profiles (the
    // device-plugin-supported set); the static list is the fallback. The same
    // profiles carry each vendor's model-server image.
    useEffect(() => {
        const controller = new AbortController();
        setHardwareProfilesStatus('loading');
        setHardwareProfilesError('');
        getHardwareProfiles({ signal: controller.signal })
            .then((payload) => {
                if (controller.signal.aborted) return;
                const vendors = acceleratorVendorsFromProfiles(payload?.profiles, ACCELERATOR_VENDORS);
                setAcceleratorVendors(vendors);
                if (acceleratorSelectionSourceRef.current === 'default' && !acceleratorSelectionTouchedRef.current) {
                    setSelectedAccelerators(defaultSelectedAccelerators(vendors, accessModesForVendor));
                }
                const images = {};
                for (const profile of payload?.profiles || []) {
                    const vendor = String(profile?.vendor || profile?.id || '').toLowerCase();
                    const image = profile?.deployment?.runtime_image;
                    if (vendor && image) images[vendor] = image;
                }
                setModelServerImages(images);
                setHardwareProfilesStatus('ready');
            })
            .catch((nextError) => {
                if (controller.signal.aborted) return;
                setHardwareProfilesStatus('error');
                setHardwareProfilesError(errorMessage(nextError, 'Could not load accelerator profiles'));
            });
        return () => controller.abort();
    }, [hardwareProfilesAttempt]);

    // Read-only llm-d stack the wizard will install (versions come from the
    // backend's pinned profile, not from the user).
    useEffect(() => {
        const controller = new AbortController();
        loadStackVersions()
            .then((payload) => {
                if (controller.signal.aborted) return;
                setStackVersions(payload);
                setRouterVersion((current) => current || payload?.llm_d_router || '');
                setGieVersion((current) => current || payload?.k8s_gateway_api_inference_extension || '');
                setIppVersion((current) => current || payload?.llm_d_inference_payload_processor || '');
            })
            .catch(() => {});
        return () => controller.abort();
    }, []);

    // Refresh the pinned cluster prerequisites when the stack step opens.
    useEffect(() => {
        if (stepId !== 'versions' || !cluster) return undefined;
        const controller = new AbortController();
        loadClusterCrds(cluster.id)
            .then((payload) => {
                if (!controller.signal.aborted) setCrdStatus(payload);
            })
            .catch(() => {});
        loadClusterLws(cluster.id)
            .then((payload) => {
                if (!controller.signal.aborted) setLwsStatus(payload);
            })
            .catch(() => {});
        return () => controller.abort();
    }, [stepId, cluster]);

    // Selected (vendor, mode) pairs, flattened for the plan and the Review /
    // Execute views. A heterogeneous cluster selects several vendors.
    const acceleratorPairs = useMemo(
        () =>
            Object.entries(selectedAccelerators).flatMap(([vendorId, modes]) =>
                (Array.isArray(modes) ? modes : []).map((mode) => ({
                    vendorId,
                    mode,
                    key: `${vendorId}:${mode}`,
                    profileId: acceleratorVendors.find((vendor) => vendor.id === vendorId)?.profileId,
                    label: acceleratorVendors.find((vendor) => vendor.id === vendorId)?.label || vendorId,
                })),
            ),
        [selectedAccelerators, acceleratorVendors],
    );
    const selectedAcceleratorIds = useMemo(
        () => [...new Set(acceleratorPairs.map((pair) => pair.vendorId))],
        [acceleratorPairs],
    );
    // Express shows one linked Accelerator / Device plugin pair. Existing
    // multi-vendor selections display the first vendor until the user edits a
    // dropdown, which then normalizes the selection to one vendor and mode.
    const expressAcceleratorVendorId = selectedAcceleratorIds[0] || '';
    const expressAcceleratorModes = expressAcceleratorVendorId
        ? accessModesForVendor(acceleratorVendors, expressAcceleratorVendorId)
        : [];
    const expressSelectedAcceleratorMode = expressAcceleratorVendorId
        ? ((selectedAccelerators[expressAcceleratorVendorId] || [])[0] || '')
        : '';
    const expressAcceleratorMode = expressAcceleratorModes.includes(expressSelectedAcceleratorMode)
        ? expressSelectedAcceleratorMode
        : (expressAcceleratorModes[0] || '');

    // Pinned component versions listed by the llm-d stack row's detail icon.
    const stackVersionRows = stackVersionFacts(stackVersions, gatewayProvider);

    // Step 6: model cache prewarm (optional) and the HF_TOKEN secret that is
    // created during Execute (never during configuration).
    const [prewarmEnabled, setPrewarmEnabled] = useState(false);
    const [secretNamespace, setSecretNamespace] = useState('llm-d-bench-storage');
    const [secretNamespaceMode, setSecretNamespaceMode] = useState('');
    const [handoffNamespace, setHandoffNamespace] = useState('');
    // Suffix the Secret name so two clusters sharing an API server never collide.
    const [secretName, setSecretName] = useState(() => 'lens-hf-token');
    const [hfToken, setHfToken] = useState('');
    const [hfTokenSaved, setHfTokenSaved] = useState(false);
    const [expressHfTokenAttempted, setExpressHfTokenAttempted] = useState(false);
    const expressHfTokenInputRef = useRef(null);
    const [inlineToken, setInlineToken] = useState('');
    const [inlineTokenBusy, setInlineTokenBusy] = useState(false);
    const [inlineTokenError, setInlineTokenError] = useState('');
    // Set once the Execute HF_SECRET step has created the Secret; used by the
    // Model Cache step that follows it.
    const [repoId, setRepoId] = useState('');
    const [revision, setRevision] = useState('main');
    const [modelCacheEntryId, setModelCacheEntryId] = useState('');
    // Step 7: storage volume.
    const [storageKind, setStorageKind] = useState('local-disk');
    const [storageVolumeId, setStorageVolumeId] = useState('');
    const [storageName, setStorageName] = useState('');
    const [storageNamespace, setStorageNamespace] = useState('');
    const [storageNamespaceMode, setStorageNamespaceMode] = useState('');
    const [storageCapacity, setStorageCapacity] = useState('');
    const [hostPath, setHostPath] = useState('');
    const [nfsServer, setNfsServer] = useState('');
    const [nfsPath, setNfsPath] = useState('');
    const [storageAdoptExisting, setStorageAdoptExisting] = useState(null);
    const [storageAdoptSourceUnknown, setStorageAdoptSourceUnknown] = useState(false);
    const [storageAdoptSourceOrigin, setStorageAdoptSourceOrigin] = useState('');
    const [storageAdoptSourceVerified, setStorageAdoptSourceVerified] = useState(false);
    const [storageNodes, setStorageNodes] = useState([]);
    // Namespace-reuse inspection (plan-agnostic discovery after General Settings).
    const [reuseInspection, setReuseInspection] = useState(null);
    // Fallback component-detection rows for the llm-d stack table when the
    // namespace reuse inspection has no per-component entries (for example GKE).
    const [stackComponentReport, setStackComponentReport] = useState(null);
    // Last successfully inspected cluster + trimmed Lens namespace. Back -> Next
    // with the same pair must not re-apply reuse defaults over later edits or
    // an explicit reuse opt-out.
    const reuseInspectionKeyRef = useRef(null);
    // Explicit opt-outs survive remounts. They are keyed by cluster + Lens +
    // Gateway namespace, so switching namespaces inspects with fresh defaults.
    const [reuseOptOutKeys, setReuseOptOutKeys] = useState(() => loadReuseOptOuts());
    const reuseOptOutKeysRef = useRef(reuseOptOutKeys);
    const [reuseClearedScopes, setReuseClearedScopes] = useState([]);
    const [reuseClearBusy, setReuseClearBusy] = useState(false);
    // Which scope's reuse defaults are actually applied to the fields on screen.
    // A scope is summarised only while its marker still matches the namespaces
    // selected now; a reset or a namespace change clears its marker.
    const [reuseApplied, setReuseApplied] = useState({ lensKey: null, pairKey: null });
    // Per-scope opt-ins to type over a reuse summary's defaults after Change.
    const [reuseScopeOverrides, setReuseScopeOverrides] = useState({});
    const [reuseCheckStatus, setReuseCheckStatus] = useState('idle'); // idle | checking | ready | error
    const [reuseCheckAttempt, setReuseCheckAttempt] = useState(0);
    const expressAutoCreateBusyRef = useRef(false);
    const expressAutoCreateFailedKeyRef = useRef(null);
    // True once the operator explicitly enters storage coordinates or adopts a volume.
    const [storageTouched, setStorageTouched] = useState(false);
    // The fields actually adopted from the last inspection. Express mode uses
    // them to resolve its automatic Gateway ext_authz address, including an
    // explicit cleared value when the inspected namespace has no ext_authz.
    const [reuseAppliedFields, setReuseAppliedFields] = useState(null);
    const reuseOptOutKey = reuseInspectionKey(cluster?.id, lensNamespace.trim(), gatewayNamespace);
    const reuseLensKey = reuseInspectionKey(cluster?.id, lensNamespace.trim());
    const reuseOptOutInForce = isReuseOptedOut(reuseOptOutKeys, reuseOptOutKey);
    const [hfTokenExternalReuse, setHfTokenExternalReuse] = useState(false);
    const [hfTokenManual, setHfTokenManual] = useState(false);
    // Reuse evidence only describes what the last inspection proved. Whether it
    // may be shown depends on the applied markers, not on the inspection alone.
    const reuseEvidence = useMemo(
        () => reuseSummaries(reuseOptOutInForce ? {} : reuseInspection),
        [reuseInspection, reuseOptOutInForce],
    );
    // Proven reusable items; each non-null entry replaces its inputs with a
    // compact read-only summary. Only the scopes whose defaults are still applied
    // are shown, so a reset or a namespace change cannot re-derive a summary.
    const reuseDisplayState = useMemo(
        () => reuseDisplay({
            evidence: reuseEvidence,
            applied: reuseApplied,
            lensKey: reuseLensKey,
            pairKey: reuseOptOutKey,
            optedOut: reuseOptOutInForce,
            clearedScopes: reuseClearedScopes,
            overriddenScopes: reuseScopeOverrides,
        }),
        [
            reuseEvidence,
            reuseApplied,
            reuseLensKey,
            reuseOptOutKey,
            reuseOptOutInForce,
            reuseClearedScopes,
            reuseScopeOverrides,
        ],
    );
    const reuse = reuseDisplayState.summaries;
    // Refs may only be written from handlers/effects, never during render.
    const applyReuseOptOutKeys = useCallback((nextKeys) => {
        reuseOptOutKeysRef.current = nextKeys;
        setReuseOptOutKeys(nextKeys);
        saveReuseOptOuts(nextKeys);
    }, []);
    const reuseLensExists = reuseInspection?.exists === true;
    const reuseGatewayExists = typeof reuseInspection?.gatewayExists === 'boolean'
        ? reuseInspection.gatewayExists
        : reuseLensExists;
    const reuseGatewayNamespace = reuseInspection?.gatewayNamespace || reuseInspection?.lensNamespace;
    const reusedNamespaceDescriptions = [];
    if (reuseLensExists && reuseInspection?.lensNamespace) {
        reusedNamespaceDescriptions.push(`Lens namespace ${reuseInspection.lensNamespace}`);
    }
    if (
        reuseGatewayExists
        && reuseGatewayNamespace
        && (!reuseLensExists || reuseGatewayNamespace !== reuseInspection?.lensNamespace)
    ) {
        reusedNamespaceDescriptions.push(`Gateway namespace ${reuseGatewayNamespace}`);
    }
    const reuseBannerVisible = Boolean(reuseInspection?.exists || reuseInspection?.gatewayExists)
        && (creationMode === 'express'
            ? stepId === 'express'
            : ['onboard', 'gateway', 'accelerator', 'versions', 'storage'].includes(stepId));
    // Backend inspection notes about the Gateway (unknown controller, several
    // candidates, unreadable list). Shown only when the inputs are visible.
    const gatewayWarnings = (reuseInspection?.warnings || []).filter((warning) => /gateway/i.test(warning));

    useEffect(() => {
        setStackComponentReport(null);
    }, [cluster?.id, cluster?.lensNamespace]);

    // Fill missing stack row states from component detection when the reuse
    // inspection did not return any components.
    useEffect(() => {
        if (stepId !== 'versions' || !cluster?.id) return undefined;
        if ((reuseInspection?.components || []).length > 0) return undefined;
        setStackComponentReport(null);
        const controller = new AbortController();
        componentDetection(cluster.id, { signal: controller.signal })
            .then((report) => {
                if (!controller.signal.aborted) setStackComponentReport(report?.components || []);
            })
            .catch(() => {});
        return () => controller.abort();
    }, [stepId, cluster?.id, cluster?.lensNamespace, reuseInspection]);

    // Step 9: execution progress
    const [finishing, setFinishing] = useState(false);
    const [finishStatus, setFinishStatus] = useState([]); // [{key, label, state: 'pending'|'running'|'done'|'failed', detail}]
    const [finished, setFinished] = useState(false);
    // The backend recorded a completion for this plan: every operation is
    // already done, so Review offers finalize instead of running anything again.
    const [executionCompleted, setExecutionCompleted] = useState(false);
    const [executionFailedKey, setExecutionFailedKey] = useState(null);

    const firstFieldRef = useRef(null);
    useEffect(() => {
        firstFieldRef.current?.focus();
    }, [stepId]);

    // Draft cleanup on hard navigation away (tab close/refresh/browser back).
    // A draft that has a saved plan or is in an administrator handoff must
    // survive the unload so the user can resume it; only an early draft without
    // a plan is deleted here. An explicit Discard is the only other delete.
    // `keepalive: true` lets the DELETE survive the page unloading.
    const draftCleanupRef = useRef({ cluster: null, finished: false, planHash: null, handoff: false });
    useEffect(() => {
        draftCleanupRef.current = {
            cluster,
            finished,
            planHash,
            handoff: Boolean(permissionReport && ['admin_required', 'blocked'].includes(permissionReport.status)),
        };
    }, [cluster, finished, planHash, permissionReport]);
    useEffect(() => {
        const cleanupDraft = () => {
            const current = draftCleanupRef.current;
            if (!current.cluster || current.finished) return;
            if (current.planHash || current.handoff) return; // resumable draft
            requestJson(`/api/cluster/clusters/${encodeURIComponent(current.cluster.id)}`, { method: 'DELETE', keepalive: true }).catch(() => {});
            clearResumeState();
        };
        window.addEventListener('pagehide', cleanupDraft);
        return () => window.removeEventListener('pagehide', cleanupDraft);
    }, []);
    useEffect(() => {
        let alive = true;
        listLensHosts().then((items) => {
            if (!alive) return;
            setLensHosts(items);
            setGatewayAuthzHost((current) => current || items[0] || '');
        }).catch(() => {});
        return () => { alive = false; };
    }, []);

    // Software downloads run in the background while Review is open. The Review
    // Software sources row reports the live status and offers Retry after a failure.
    const startSoftwareDownload = useCallback(async (targetCluster) => {
        if (!targetCluster?.id) return;
        const run = softwareDownloadRunRef.current + 1;
        softwareDownloadRunRef.current = run;
        setVersionsDownloading(true);
        setVersionsDownloadStatus(null);
        setVersionsDownloadError('');
        try {
            const nextCluster = await downloadClusterSoftware(targetCluster, {
                onUpdate: (status) => {
                    if (softwareDownloadRunRef.current === run) setVersionsDownloadStatus(status);
                },
            });
            if (softwareDownloadRunRef.current === run) setCluster(nextCluster);
        } catch (nextError) {
            if (softwareDownloadRunRef.current === run) {
                setVersionsDownloadError(errorMessage(nextError, 'Could not download the software sources'));
            }
        } finally {
            if (softwareDownloadRunRef.current === run) setVersionsDownloading(false);
        }
    }, []);

    useEffect(() => {
        if (stepId !== 'review' || !cluster?.id) return;
        if (softwareDownloadStartedForRef.current === cluster.id) return;
        softwareDownloadStartedForRef.current = cluster.id;
        startSoftwareDownload(cluster);
    }, [startSoftwareDownload, stepId, cluster]);

    // Readable namespace hint from the kubeconfig; the Lens namespace validator
    // allows it even when it is otherwise a protected cluster namespace.
    const kubeconfigNamespace = cluster?.kubeconfigNamespace || k8sCheck?.kubeconfig_namespace || '';

    // The unified Lens namespace is the one the user chose in Step 1. Prefer the
    // namespace recorded on the draft (a reload may happen before the first plan
    // save); fall back to the per-cluster default only for a brand-new draft.
    const activeLensNamespace = resolveLensNamespace({ cluster });
    useEffect(() => {
        if (lensNamespaceTouched || !cluster?.id) return;
        setLensNamespace(activeLensNamespace);
    }, [cluster?.id, activeLensNamespace, lensNamespaceTouched]);

    // Load read-only per-component detection and pool status when Review opens.
    useEffect(() => {
        if (stepId !== 'review' || !cluster?.id) return undefined;
        let cancelled = false;
        setComponentReportBusy(true);
        setComponentReportError('');
        componentDetection(cluster.id)
            .then((report) => {
                if (!cancelled) setComponentReport(report);
            })
            .catch((error) => {
                if (!cancelled) setComponentReportError(errorMessage(error) || 'Could not detect existing components.');
            })
            .finally(() => {
                if (!cancelled) setComponentReportBusy(false);
            });
        return () => { cancelled = true; };
    }, [stepId, cluster?.id, planHash]);

    useEffect(() => {
        if (stepId !== 'storage' || !cluster || storageKind !== 'local-disk') return undefined;
        const controller = new AbortController();
        (async () => {
            try {
                const items = await listStorageNodes({ clusterId: cluster.id, signal: controller.signal });
                setStorageNodes(items.filter((node) => node.schedulable !== false));
            } catch {
                // Non-fatal: fields fall back to free text entry.
            }
        })();
        return () => controller.abort();
    }, [stepId, storageKind, cluster]);

    const permissionReady = permissionReport?.status === 'ready';
    const permissionBlocked = permissionReport?.status === 'blocked';
    const adminRequired = permissionReport?.status === 'admin_required';
    const adminVerified = adminVerificationReady(handoffInfo);
    const hfTokenExternal = Boolean(hfTokenExternalReuse);
    const hasHfTokenForRun = hfTokenSatisfiedForRun({
        hfToken,
        hfTokenSaved,
        hfTokenExternal,
        operationLedger,
        hasExecutionToken: Boolean(executionToken),
        executionCompleted,
    });
    const hfSecretAlreadyCreated = Boolean(executionCompleted)
        || operationDone(
            operationLedgerForRun(operationLedger, { hasToken: Boolean(executionToken) }),
            'cache.hf-secret',
        );
    const hfTokenStatusLabel = hfToken.trim()
        ? 'token provided'
        : hfTokenSaved
            ? 'token saved for draft'
            : hfTokenExternal
                ? 'existing secret'
                : hfSecretAlreadyCreated
                    ? 'secret already created'
                    : 'token required';
    const hfSecretNamespace = hfTokenExternal
        ? (secretNamespace || lensNamespace)
        : lensNamespace;
    const hfSecretSummary = reuse.hfSecret || (
        hfTokenExternal && secretName.trim() && hfSecretNamespace.trim()
            ? { name: secretName.trim(), namespace: hfSecretNamespace.trim() }
            : null
    );
    // The namespace is fixed once the cluster is finalized or its plan started
    // executing; only a pristine draft may still change it.
    const lensNamespaceImmutable = Boolean(
        cluster
        && (
            serverLensNamespaceImmutable
            || !cluster.draft
            || executionCompleted
            || Boolean(executionToken)
            || Object.keys(operationLedger || {}).length > 0
        ),
    );
    const lensNamespaceError = lensNamespaceValidationError(lensNamespace, { kubeconfigNamespace });
    const effectiveGatewayNamespace = gatewayNamespace.trim() || lensNamespace;
    const expressMode = creationMode === 'express';
    const modeForSteps = creationMode || 'custom';
    const activeSteps = activeStepIds(modeForSteps);
    const activeStepIndex = activeSteps.indexOf(stepId);
    const nextStep = nextStepId(modeForSteps, stepId);
    // Express mode applies its hidden defaults without overwriting the custom
    // fields so switching back to Custom keeps the operator's original inputs.
    const effectiveDescription = expressMode ? '' : description;
    const effectiveProxyMode = expressMode ? 'auto' : proxyMode;
    const effectiveHttpProxy = expressMode ? '' : httpProxy;
    const effectiveHttpsProxy = expressMode ? '' : httpsProxy;
    const effectiveNoProxy = expressMode ? '' : noProxy;
    const expressReuseField = (key) => (
        reuseAppliedFields && Object.prototype.hasOwnProperty.call(reuseAppliedFields, key)
            ? reuseAppliedFields[key]
            : undefined
    );
    const effectiveGatewayProvider = expressMode ? (expressReuseField('gatewayProvider') || 'istio') : gatewayProvider;
    const effectiveGatewayServiceType = expressMode ? '' : gatewayServiceType;
    const effectiveGatewayName = expressMode ? (expressReuseField('gatewayName') || '') : gatewayName;
    const effectiveGatewayClassName = expressMode
        ? (expressReuseField('gatewayClassName') || '')
        : gatewayClassName;
    const effectiveGatewayPort = expressMode ? '' : gatewayPort;
    const effectiveGatewayPublicUrl = expressMode ? '' : gatewayPublicUrl;
    const effectiveMonitoringMode = expressMode
        ? (!reuseScopeOverrides.monitoring && expressReuseField('monitoringMode') === 'existing'
            ? 'existing'
            : 'managed')
        : monitoringMode;
    const effectiveInstallAcceleratorExporters = expressMode ? true : installAcceleratorExporters;
    const effectivePrewarmEnabled = expressMode ? false : prewarmEnabled;
    const effectiveModelServer = modelServer;
    const expressImagePrepullEnabled = imagePrepullEnabled !== undefined
        ? Boolean(imagePrepullEnabled)
        : selectedAcceleratorIds.length > 0;
    // Express has no Lens address input: use the inspected/applied value, then
    // the cluster record or the first discovered Lens host.
    const expressAppliedAuthzFields = reuseAppliedFields
        && Object.prototype.hasOwnProperty.call(reuseAppliedFields, 'gatewayAuthzHost')
        ? { gatewayAuthzHost: reuseAppliedFields.gatewayAuthzHost }
        : null;
    const expressResolvedAuthzHost = expressMode
        ? resolveExpressAuthzHost({
            currentState: { gatewayAuthzHost },
            appliedFields: expressAppliedAuthzFields,
            cluster,
            listHosts: lensHosts,
        })
        : gatewayAuthzHost;
    // Keep following the parent namespace until the user edits the field, so a
    // cleared input stays empty instead of snapping back to the default.
    // Express treats every optional namespace as blank-or-Lens, including after
    // the user clears a previously entered value.
    const effectiveMonitoringNamespace = expressMode
        ? (monitoringNamespace.trim() || lensNamespace)
        : (monitoringNamespaceEdited ? monitoringNamespace : lensNamespace);
    const effectiveGrafanaNamespace = expressMode
        ? (grafanaNamespace.trim() || lensNamespace)
        : (grafanaNamespaceEdited
            ? grafanaNamespace
            : effectiveMonitoringNamespace);
    const effectiveStorageCapacity = expressMode
        ? (storageCapacity.trim() || EXPRESS_STORAGE_DEFAULT_CAPACITY)
        : storageCapacity;
    const wizardState = {
        clusterId: cluster?.id,
        kubeconfigNamespace,
        name,
        description: effectiveDescription,
        onboardProvider,
        modelServer: effectiveModelServer,
        file,
        proxyMode: effectiveProxyMode,
        httpProxy: effectiveHttpProxy,
        httpsProxy: effectiveHttpsProxy,
        noProxy: effectiveNoProxy,
        gatewayProvider: effectiveGatewayProvider,
        gatewayServiceType: effectiveGatewayServiceType,
        gatewayNamespace: expressMode ? effectiveGatewayNamespace : gatewayNamespace,
        gatewayNamespaceMode,
        gatewayReused: Boolean(reuse.gateway || reuse.authz),
        lensNamespace,
        lensNamespaceReused,
        gatewayName: effectiveGatewayName,
        gatewayClassName: effectiveGatewayClassName,
        gatewayPort: effectiveGatewayPort,
        gatewayPublicUrl: effectiveGatewayPublicUrl,
        gatewayAuthzHost: expressMode ? expressResolvedAuthzHost : gatewayAuthzHost,
        inotifyMaxUserInstances,
        acceleratorVendors,
        selectedAccelerators,
        acceleratorSelectionTouched: acceleratorSelectionTouchedRef.current,
        acceleratorSelectionSource,
        acceleratorsReused: Boolean(reuse.accelerators),
        reuseScopeOverrides,
        storageTouched,
        routerVersion: routerVersion || stackVersions?.llm_d_router || '',
        gieVersion: gieVersion || stackVersions?.k8s_gateway_api_inference_extension || '',
        ippVersion: ippVersion || stackVersions?.llm_d_inference_payload_processor || '',
        lwsVersion,
        vllmImage,
        monitoringMode: effectiveMonitoringMode,
        monitoringModeEdited: false,
        monitoringNamespace: effectiveMonitoringNamespace,
        monitoringNamespaceEdited,
        grafanaNamespace: effectiveGrafanaNamespace,
        grafanaNamespaceEdited,
        prometheusUrl,
        grafanaUrl,
        prometheusNodePort,
        grafanaNodePort,
        monitoringHost,
        installAcceleratorExporters: effectiveInstallAcceleratorExporters,
        imagePrepullEnabled: expressMode ? expressImagePrepullEnabled : imagePrepullEnabled,
        storageKind,
        storageVolumeId,
        storageNamespace,
        storageNamespaceMode,
        storageCapacity: effectiveStorageCapacity,
        storageName,
        hostPath,
        nfsServer,
        nfsPath,
        prewarmEnabled: effectivePrewarmEnabled,
        modelCacheEntryId,
        repoId: expressMode ? '' : repoId,
        revision: expressMode ? 'main' : revision,
        secretNamespace,
        secretNamespaceMode,
        secretName,
        storageAdoptExisting,
        storageAdoptSourceUnknown,
        storageAdoptSourceOrigin,
        storageAdoptSourceVerified,
        handoffNamespace,
        hfToken,
        hfTokenSaved,
        hfTokenExternal,
        hfTokenManual,
        operationLedger,
        hasExecutionToken: Boolean(executionToken),
        executionCompleted,
        permissionsSufficient: !permissionBlocked && (permissionReady || adminVerified),
        permissionsFresh: !permissionReport?.planHash || permissionReport.planHash === planHash,
    };
    useEffect(() => {
        latestWizardStateRef.current = wizardState;
    });
    const gatewayNamespaceError = gatewayNamespaceValidationError(wizardState);
    const gatewayInspectionPending = gatewayNamespaceNeedsReuseInspection(wizardState)
        && !(
            gatewayReuseCheck
            && gatewayReuseCheck.namespace === effectiveGatewayNamespace
            && gatewayReuseCheck.inspected === true
        );
    const gatewayNamespaceDisplayError = gatewayInspectionPending ? '' : gatewayNamespaceError;
    const expressGatewayNamespaceDisplayError = expressMode && !gatewayNamespace.trim()
        ? ''
        : gatewayNamespaceDisplayError;
    const expressGatewayNamespaceFieldError = (gatewayNamespaceTouched || Boolean(gatewayNamespace))
        ? expressGatewayNamespaceDisplayError
        : '';
    const expressHardwareReady = hardwareProfilesStatus === 'ready';
    const expressHfTokenMissing = !hfToken.trim() && !hfTokenSaved && !hfTokenExternal;
    const expressHfTokenError = expressHfTokenAttempted && expressHfTokenMissing;
    const expressHfTokenHelp = hfTokenSaved
        ? 'An encrypted token is already saved for this draft. Entering a new value replaces it before saving.'
        : hfTokenExternal
            ? 'An existing external Secret is reused for this cluster; no new token is required.'
            : 'Required for gated model downloads. The token is encrypted for this draft until Execute creates the Secret.';
    const expressReuseEntryOpen = expressMode && stepId === 'express';
    const expressReuseReadyNow = expressReuseEntryOpen
        && expressReuseReady(wizardState)
        && !executionBlocked
        && !finishing;
    const expressAutoCreateInputKey = [
        name.trim(),
        lensNamespace.trim(),
        gatewayNamespace.trim(),
        file ? `${file.name}:${file.size}:${file.lastModified}` : '',
    ].join('|');
    const expressReuseTargetNamespace = lensNamespace.trim();
    const expressReuseGatewayTarget = gatewayNamespace.trim() || expressReuseTargetNamespace;
    const expressReuseInspectionKey = cluster?.id && expressReuseTargetNamespace
        ? reuseInspectionKey(cluster.id, expressReuseTargetNamespace, expressReuseGatewayTarget)
        : null;
    const canGoNext = (wizardStepCanAdvance(stepId, wizardState)
        || (stepId === 'gateway' && gatewayInspectionPending))
        && (!expressMode || stepId !== 'express' || expressHardwareReady);
    const modeSwitchAllowed = canSwitchMode({
        hasCluster: Boolean(cluster),
        draft: cluster?.draft,
        finishing,
        executionBlocked,
    });
    const modeSwitchChanges = modeSwitchTarget
        ? modeSwitchDiff(creationMode || 'custom', modeSwitchTarget, { ...wizardState, description })
        : { kept: [], reset: [] };
    const gatewayAuthzRequired = !(reuse.gateway || reuse.authz) && gatewayNamespaceMode !== 'existing' && effectiveGatewayProvider !== 'gke';
    const monitoringError = monitoringValidationError(wizardState);
    const monitoringCustomError = deriveMonitoringCustomError(wizardState);
    const monitoringCustomSummary = deriveMonitoringCustomSummary(wizardState);
    const proxyTabInvalid = !proxyStepValid(wizardState);
    const componentDetectionBlocked = (componentReport?.components || []).some(
        (component) => component.action === 'error',
    );
    // The report is only visible inside the detection tab, so flag that tab when
    // it carries something that blocks Execute or failed to load.
    const existingComponentsNeedAttention = componentDetectionBlocked || Boolean(componentReportError);
    const canExecute = Boolean(cluster?.id && plan)
        && wizardStepCanAdvance('review', wizardState)
        && !componentDetectionBlocked
        && !finishing
        && !permissionBusy
        && !executionBlocked
        && canExecuteOperationRun({
            reportStatus: permissionReport?.status,
            adminVerified,
            hasToken: Boolean(executionToken),
            busy: handoffBusy || resumeBusy,
        });
    const canPreflight = canRunPreflight({
        hasCluster: Boolean(cluster?.id),
        planHash,
        permissionBusy,
        handoffBusy,
        resumeBusy,
        finishing,
        executionBlocked,
        hasSecretInput: hasHfTokenForRun,
    });
    const canGoBackFromExecute = canNavigateBackFromExecute({
        finished,
        finishing,
        cancelling,
        permissionBusy,
        handoffBusy,
        executionBlocked,
    });

    // Apply a stored plan back onto the wizard fields (resume path only).
    const applyWizardFields = useCallback((fields, { explicit = true } = {}) => {
        if (!fields) return;
        if (fields.gatewayProvider !== undefined) setGatewayProvider(fields.gatewayProvider);
        if (fields.gatewayServiceType !== undefined) setGatewayServiceType(fields.gatewayServiceType || '');
        if (fields.gatewayNamespace !== undefined) {
            const nextGatewayNamespace = fields.gatewayNamespace || '';
            setGatewayNamespace(nextGatewayNamespace);
            setGatewayNamespaceTouched(Boolean(nextGatewayNamespace));
        }
        if (fields.lensNamespace !== undefined) {
            setLensNamespace(fields.lensNamespace);
            setLensNamespaceTouched(true);
        }
        if (fields.lensNamespaceReused !== undefined) {
            setLensNamespaceReused(Boolean(fields.lensNamespaceReused));
        }
        if (fields.gatewayName !== undefined) setGatewayName(fields.gatewayName);
        if (fields.gatewayClassName !== undefined) setGatewayClassName(fields.gatewayClassName || '');
        if (fields.gatewayNamespaceMode !== undefined) {
            setGatewayNamespaceMode(fields.gatewayNamespaceMode === 'existing' ? 'existing' : 'create');
        }
        if (fields.gatewayPort !== undefined) setGatewayPort(fields.gatewayPort);
        if (fields.gatewayPublicUrl !== undefined) setGatewayPublicUrl(fields.gatewayPublicUrl || '');
        if (fields.gatewayAuthzHost !== undefined) setGatewayAuthzHost(fields.gatewayAuthzHost || '');
        if (fields.inotifyMaxUserInstances !== undefined) setInotifyMaxUserInstances(fields.inotifyMaxUserInstances);
        if (fields.selectedAccelerators !== undefined) {
            if (explicit) {
                acceleratorSelectionTouchedRef.current = true;
                setSelectedAccelerators(fields.selectedAccelerators);
                applyAcceleratorSource('resume');
            } else {
                setSelectedAccelerators(fields.selectedAccelerators);
                applyAcceleratorSource('reuse');
            }
        }
        if (fields.routerVersion !== undefined) setRouterVersion(fields.routerVersion || '');
        if (fields.gieVersion !== undefined) setGieVersion(fields.gieVersion || '');
        if (fields.ippVersion !== undefined) setIppVersion(fields.ippVersion || '');
        if (fields.lwsVersion !== undefined) setLwsVersion(fields.lwsVersion || '');
        if (fields.imagePrepullEnabled !== undefined) setImagePrepullEnabled(Boolean(fields.imagePrepullEnabled));
        if (fields.vllmImage !== undefined) setVllmImage(fields.vllmImage || '');
        if (fields.monitoringMode !== undefined) setMonitoringMode(fields.monitoringMode);
        if (fields.monitoringNamespace !== undefined) {
            const lensNs = fields.lensNamespace || '';
            const defaulted = !fields.monitoringNamespace || (Boolean(lensNs) && fields.monitoringNamespace === lensNs);
            setMonitoringNamespace(defaulted ? '' : fields.monitoringNamespace);
            if (explicit) setMonitoringNamespaceEdited(!defaulted);
        }
        if (fields.grafanaNamespace !== undefined) {
            const monitoringNs = fields.monitoringNamespace || fields.lensNamespace || '';
            const defaulted =
                !fields.grafanaNamespace || (Boolean(monitoringNs) && fields.grafanaNamespace === monitoringNs);
            setGrafanaNamespace(defaulted ? '' : fields.grafanaNamespace);
            if (explicit) setGrafanaNamespaceEdited(!defaulted);
        }
        if (fields.prometheusUrl !== undefined) setPrometheusUrl(fields.prometheusUrl || '');
        if (fields.grafanaUrl !== undefined) setGrafanaUrl(fields.grafanaUrl || '');
        if (fields.prometheusNodePort !== undefined) setPrometheusNodePort(fields.prometheusNodePort || '');
        if (fields.grafanaNodePort !== undefined) setGrafanaNodePort(fields.grafanaNodePort || '');
        if (fields.monitoringHost !== undefined) setMonitoringHost(fields.monitoringHost || '');
        if (fields.installAcceleratorExporters !== undefined) {
            setInstallAcceleratorExporters(Boolean(fields.installAcceleratorExporters));
        }
        if (fields.storageKind !== undefined) setStorageKind(fields.storageKind);
        if (fields.storageVolumeId !== undefined) setStorageVolumeId(fields.storageVolumeId || '');
        if (fields.storageNamespace !== undefined) {
            setStorageNamespace(fields.storageNamespace);
        }
        if (fields.storageNamespaceMode !== undefined) {
            setStorageNamespaceMode(fields.storageNamespaceMode || '');
        }
        if (fields.storageCapacity !== undefined) setStorageCapacity(fields.storageCapacity || '');
        if (fields.storageName !== undefined) setStorageName(fields.storageName || '');
        if (fields.hostPath !== undefined) setHostPath(fields.hostPath || '');
        if (fields.nfsServer !== undefined) setNfsServer(fields.nfsServer || '');
        if (fields.nfsPath !== undefined) setNfsPath(fields.nfsPath || '');
        if (fields.secretNamespace !== undefined) {
            setSecretNamespace(fields.secretNamespace);
        }
        if (fields.secretNamespaceMode !== undefined) setSecretNamespaceMode(fields.secretNamespaceMode || '');
        if (fields.secretName !== undefined) setSecretName(fields.secretName);
        if (fields.handoffNamespace !== undefined) setHandoffNamespace(fields.handoffNamespace || '');
        if (fields.prewarmEnabled !== undefined) setPrewarmEnabled(fields.prewarmEnabled);
        if (fields.modelCacheEntryId !== undefined) setModelCacheEntryId(fields.modelCacheEntryId || '');
        if (fields.repoId !== undefined) setRepoId(fields.repoId || '');
        if (fields.revision !== undefined) setRevision(fields.revision || 'main');
        if (fields.storageAdoptExisting !== undefined) setStorageAdoptExisting(fields.storageAdoptExisting || null);
        if (fields.storageAdoptSourceUnknown !== undefined) {
            setStorageAdoptSourceUnknown(Boolean(fields.storageAdoptSourceUnknown));
        }
        if (fields.storageAdoptSourceOrigin !== undefined) {
            setStorageAdoptSourceOrigin(fields.storageAdoptSourceOrigin || '');
        }
        if (fields.storageAdoptSourceVerified !== undefined) {
            setStorageAdoptSourceVerified(Boolean(fields.storageAdoptSourceVerified));
        }
        if (fields.hfTokenExternal !== undefined) setHfTokenExternalReuse(Boolean(fields.hfTokenExternal));
    }, [applyAcceleratorSource]);

    // Discard reuse-derived fields. Reuse evidence is scoped to one namespace;
    // after a namespace change (or an explicit opt-out) the wizard must not
    // carry it into the next plan. Returns the applied fields for persistence.
    const resetReuseState = useCallback((previousLensNamespace = lensNamespace, { keepInspection = false } = {}) => {
        // Clearing reuse evidence must not leave the Accelerator step with no
        // selection; restore the same fresh-wizard default (first enabled
        // vendor and its first access mode).
        const fields = {
            ...reuseResetFields({
                lensHosts,
                lensNamespace: previousLensNamespace,
                gatewayNamespace,
            }),
            selectedAccelerators: defaultSelectedAccelerators(acceleratorVendors, accessModesForVendor),
        };
        // No scope's defaults are applied over these fields any more, so no
        // summary may describe them.
        setReuseApplied({ lensKey: null, pairKey: null });
        setReuseAppliedFields(null);
        applyWizardFields(fields, { explicit: false });
        setReuseScopeOverrides({});
        setMonitoringNamespaceEdited(false);
        setGrafanaNamespaceEdited(false);
        applyAcceleratorSource('default');
        setImagePrepullEnabled(undefined);
        if (!keepInspection) {
            setReuseInspection(null);
            setGatewayReuseCheck(null);
        }
        return fields;
    }, [acceleratorVendors, applyAcceleratorSource, applyWizardFields, gatewayNamespace, lensHosts, lensNamespace]);

    // Discover what a Lens namespace (and its Gateway namespace) already contains
    // and apply reuse defaults. Only proven values are set; a "Change" action
    // clears them again. The inspection is skipped for the cluster + namespace
    // pair already inspected so Back -> Next keeps later-step edits and the
    // operator's opt-out. When `gatewayOnly` is set, only Gateway-scoped fields
    // are applied so lens-scoped wizard edits stay untouched. Returns the
    // applied fields so the caller can persist the post-inspection plan before
    // React re-renders with those state updates.
    const runReuseInspection = useCallback(
        async (clusterId, namespace, gatewayNamespaceTarget = '', { gatewayOnly = false, express = false, state = null } = {}) => {
            const target = String(namespace || '').trim();
            const gatewayTarget = String(gatewayNamespaceTarget || '').trim() || target;
            if (!clusterId || !target) {
                reuseInspectionKeyRef.current = null;
                setGatewayReuseCheck(null);
                if (shouldResetReuseForInspection(reuseInspection, null)) resetReuseState();
                else setReuseInspection(null);
                return { inspection: null, appliedFields: null };
            }
            const key = reuseInspectionKey(clusterId, target, gatewayTarget);
            if (reuseInspectionKeyRef.current === key) {
                return { inspection: null, appliedFields: null, skipped: true };
            }
            const optedOut = isReuseOptedOut(reuseOptOutKeysRef.current, key);
            try {
                const inspection = await inspectLensNamespace(clusterId, target, {
                    gatewayNamespace: gatewayTarget,
                });
                reuseInspectionKeyRef.current = key;
                const lensExists = inspection?.exists === true;
                const gatewayExists = typeof inspection?.gatewayExists === 'boolean'
                    ? inspection.gatewayExists
                    : lensExists;
                if (lensExists || gatewayExists) {
                    if (!gatewayOnly && !lensExists && shouldResetReuseForInspection(reuseInspection, inspection)) {
                        resetReuseState(target);
                    }
                    // An opted-out namespace keeps only the facts that it
                    // predates Lens; its reusable contents stay unadopted.
                    const rawAppliedFields = optedOut
                        ? reuseNamespaceFactFields(inspection)
                        : {
                            ...(gatewayOnly
                                ? {}
                                : applyReuseDefaults({ lensNamespace: target }, inspection)),
                            ...applyGatewayNamespaceReuseDefaults(inspection),
                        };
                    // Express keeps explicit monitoring namespace/mode and
                    // accelerator edits while adopting Gateway, HF Secret, Lens
                    // namespace and storage reuse fields.
                    let appliedFields = rawAppliedFields;
                    if (express && state) {
                        const merged = mergeExpressAppliedFields(state, rawAppliedFields);
                        appliedFields = Object.fromEntries(
                            Object.entries(rawAppliedFields).filter(
                                ([key, value]) => value !== undefined && Object.is(merged[key], value),
                            ),
                        );
                    }
                    // Mark exactly the scopes whose defaults were just applied.
                    // A Gateway-only inspection leaves the Lens marker alone: its
                    // fields were not touched, so an existing Lens summary stays
                    // and a cleared Lens scope is not resurrected.
                    setReuseApplied((current) => (optedOut
                        ? { lensKey: null, pairKey: null }
                        : {
                            lensKey: gatewayOnly ? current.lensKey : reuseInspectionKey(clusterId, target),
                            pairKey: key,
                        }));
                    if (optedOut) {
                        setReuseClearedScopes(reuseAffectedScopes(reuseSummaries(inspection)));
                    }
                    setGatewayReuseCheck({ namespace: gatewayTarget, inspected: true, exists: gatewayExists });
                    setReuseInspection(inspection);
                    setReuseAppliedFields(appliedFields);
                    applyWizardFields(appliedFields, { explicit: false });
                    return { inspection, appliedFields };
                } else if (shouldResetReuseForInspection(reuseInspection, inspection)) {
                    resetReuseState(target);
                    setGatewayReuseCheck({ namespace: gatewayTarget, inspected: true, exists: false });
                } else {
                    // A namespace that never proved reuse must keep the operator's inputs.
                    setReuseAppliedFields(null);
                    setGatewayReuseCheck({ namespace: gatewayTarget, inspected: true, exists: false });
                    setReuseInspection(inspection);
                }
                return { inspection, appliedFields: null };
            } catch {
                setGatewayReuseCheck(null);
                setReuseInspection(null);
                setReuseAppliedFields(null);
                return { inspection: null, appliedFields: null };
            }
        },
        [applyWizardFields, resetReuseState, reuseInspection],
    );

    // Changing the Gateway namespace invalidates Gateway-scoped reuse evidence
    // but keeps Lens-scoped (monitoring/storage/HF/accelerator/inotify) fields
    // and summaries intact until the new pair is inspected on Next.
    const handleGatewayNamespaceChange = (event) => {
        const nextValue = event.target.value;
        setGatewayNamespaceTouched(true);
        setGatewayNamespace(nextValue);
        setGatewayNamespaceMode('create');
        reuseInspectionKeyRef.current = null;
        setGatewayReuseCheck(null);
        // The Gateway-scoped defaults belonged to the previous pair; their
        // fields are reset below and their summary must not describe the new one.
        setReuseApplied((current) => ({ ...current, pairKey: null }));
        setReuseAppliedFields(null);
        // Reset every Gateway-scoped field auto-filled from the previous
        // namespace, even when the inspection could not produce a summary
        // (for example multiple Gateway candidates or an unverified object).
        const hadGatewayInspection = Boolean(
            reuseInspection
            && (
                reuseInspection.gatewayExists === true
                || reuseInspection.gateway
                || reuseInspection.suggestions?.gateway
                || reuse.gateway
                || reuse.authz
            ),
        );
        const resetFields = hadGatewayInspection
            ? {
                gatewayProvider: 'istio',
                gatewayName: '',
                gatewayClassName: '',
                gatewayAuthzHost: lensHosts[0] || '',
            }
            : {};
        if (Object.keys(resetFields).length) applyWizardFields(resetFields);
        setReuseInspection((current) => {
            if (!current) return current;
            const components = (current.components || []).filter((entry) => {
                const key = String(entry?.key || '');
                return key !== 'gateway.authz' && !key.startsWith('gateway:');
            });
            return {
                ...current,
                gateway: null,
                gatewayCandidates: [],
                gatewayExists: false,
                components,
                suggestions: { ...(current.suggestions || {}), gateway: undefined },
                warnings: (current.warnings || []).filter((warning) => !/gateway/i.test(warning)),
            };
        });
    };

    // Explicit adoption of an unlabelled existing PVC. Lens-owned volumes are
    // applied automatically by applyReuseDefaults; these need the operator's
    // choice. An empty value means "create a new volume".
    const chooseStorageCandidate = (pvcName) => {
        const candidate = reuse.storageCandidates.find((entry) => entry.pvcName === pvcName);
        setStorageTouched(true);
        if (!candidate) {
            setStorageAdoptExisting(null);
            setStorageAdoptSourceUnknown(false);
            setStorageAdoptSourceOrigin('');
            setStorageAdoptSourceVerified(false);
            setStorageKind('local-disk');
            setStorageCapacity('');
            setStorageName('');
            setHostPath('');
            setNfsServer('');
            setNfsPath('');
            return;
        }
        applyWizardFields({
            // A picker change clears coordinates the newly chosen claim does not
            // provide; the inspection path instead keeps the operator's inputs.
            hostPath: '',
            nfsServer: '',
            nfsPath: '',
            storageName: '',
            ...storageReuseFields(candidate, { lensNamespace }),
        });
    };
    const selectedStorageCandidate = reuse.storageCandidates.find(
        (candidate) => candidate.pvcName === storageAdoptExisting?.pvcName,
    ) || null;
    // An adopted claim is a reuse state even when the inspection no longer lists
    // it as a candidate, so its summary comes from the chosen fields, not reuse.
    const storageAdoptActive = Boolean(storageAdoptExisting?.pvcName);
    const storageReuseSummary = reuse.storage || (selectedStorageCandidate
        ? {
            pvcName: selectedStorageCandidate.pvcName,
            kind: selectedStorageCandidate.kind,
            capacity: selectedStorageCandidate.capacity,
            accessMode: selectedStorageCandidate.accessMode,
            namespace: lensNamespace,
            storageName: selectedStorageCandidate.storageName,
            sourceVerified: selectedStorageCandidate.sourceVerified,
            sourceOrigin: selectedStorageCandidate.source,
        }
        : null);
    const storageSummary = storageAdoptActive
        ? {
            pvcName: storageAdoptExisting.pvcName,
            capacity: storageAdoptExisting.capacity || selectedStorageCandidate?.capacity || '',
            accessMode: storageAdoptExisting.accessMode || selectedStorageCandidate?.accessMode || '',
            namespace: lensNamespace,
            storageName: storageAdoptExisting.storageName || storageName || selectedStorageCandidate?.storageName || '',
            sourceVerified: storageAdoptSourceVerified,
            sourceOrigin: storageAdoptSourceOrigin,
        }
        : storageReuseSummary;
    // The reuse path renders only this summary; an adopted claim never falls
    // back to the create form, so a missing capacity is shown as unknown.
    const storageSummaryVisible = Boolean(storageSummary);
    const storageMeasuredCapacity = String(storageSummary?.capacity || '').trim();
    const storageCapacityKnown = CAPACITY_PATTERN.test(storageMeasuredCapacity);
    // The recorded capacity when the claim does not report one: the nominal the
    // plan will apply, which the storage summary labels "size unknown".
    const storageNominalCapacity = String(storageCapacity || '').trim() || STORAGE_DEFAULT_CAPACITY;
    // The source kind is only truthful once the claim supplied it or the
    // operator entered the coordinates an unreadable claim could not provide.
    const storageSourceKnown = !storageAdoptSourceUnknown
        || (storageKind === 'local-disk'
            ? Boolean(hostPath.trim())
            : Boolean(nfsServer.trim() && nfsPath.trim()));
    const storageSummaryKindValue = storageAdoptActive
        ? (storageSourceKnown ? storageKind : '')
        : String(storageReuseSummary?.kind || '');
    const storageSummaryKind = storageSummaryKindValue
        ? `${STORAGE_KIND_LABEL[storageSummaryKindValue] || storageSummaryKindValue} `
        : '';
    const storageSummaryFacts = [
        storageCapacityKnown ? storageMeasuredCapacity : 'size unknown',
        String(storageSummary?.accessMode || '').trim(),
    ].filter(Boolean).join(', ');
    const storageSummaryText = `${storageSummaryKind}volume ${storageSummary?.storageName || storageSummary?.pvcName || ''} (${storageSummaryFacts}) in ${storageSummary?.namespace || ''}`;
    // One auto-adopted candidate needs no picker; an unsuitable-only candidate
    // stays selectable, just never preselected.
    const storagePickerVisible = reuse.storageCandidates.length > 1
        || (reuse.storageCandidates.length === 1 && !storageAdoptExisting);

    // Adopt an updated plan/hash returned by POST /permission-check (e.g.
    // auto-aligned HF secret/handoff namespaces) and clear stale run state.
    const adoptPermissionCheckPlan = useCallback((report, clusterId, currentPlanHash) => {
        const sync = planSyncFromPermissionReport(report, { currentPlanHash });
        if (sync.plan) {
            setPlan(sync.plan);
            if (sync.lensNamespace) {
                setLensNamespace(sync.lensNamespace);
                setLensNamespaceTouched(true);
            }
            if (sync.gatewayNamespace) {
                const nextGatewayNamespace = sync.lensNamespace && sync.gatewayNamespace === sync.lensNamespace
                    ? ''
                    : sync.gatewayNamespace;
                setGatewayNamespace(nextGatewayNamespace);
                setGatewayNamespaceTouched(Boolean(nextGatewayNamespace));
            }
            if (sync.lensNamespaceReused !== null && sync.lensNamespaceReused !== undefined) {
                setLensNamespaceReused(Boolean(sync.lensNamespaceReused));
            }
            if (sync.secretNamespace) {
                setSecretNamespace(sync.secretNamespace);
            }
            if (sync.secretNamespaceMode) setSecretNamespaceMode(sync.secretNamespaceMode);
            if (sync.storageNamespace) {
                setStorageNamespace(sync.storageNamespace);
            }
            if (sync.storageNamespaceMode) setStorageNamespaceMode(sync.storageNamespaceMode);
            if (sync.monitoringNamespace) {
                const defaulted =
                    Boolean(sync.lensNamespace) && sync.monitoringNamespace === sync.lensNamespace;
                setMonitoringNamespace(defaulted ? '' : sync.monitoringNamespace);
                setMonitoringNamespaceEdited(!defaulted);
            }
            if (sync.grafanaNamespace) {
                const parent = sync.monitoringNamespace || sync.lensNamespace || '';
                const defaulted = Boolean(parent) && sync.grafanaNamespace === parent;
                setGrafanaNamespace(defaulted ? '' : sync.grafanaNamespace);
                setGrafanaNamespaceEdited(!defaulted);
            }
            if (sync.handoffNamespace) setHandoffNamespace(sync.handoffNamespace);
        }
        if (sync.planHash) setPlanHash(sync.planHash);
        if (sync.planVersion !== null) setPlanVersion(sync.planVersion);
        if (sync.planChanged) {
            setExecutionCompleted((current) => nextExecutionCompleted(current, currentPlanHash, sync.planHash));
            setExecutionToken(null);
            setOperationLedger({});
            setExecutionFailedKey(null);
            setRemediationScript('');
            setRemediationInfo(null);
            setHandoffInfo(null);
            if (clusterId) clearExecutionToken(clusterId);
        }
        return sync;
    }, []);

    // Resume a draft stored by a previous visit (refresh, tab close, or a wait
    // for the administrator). The draft id lives in localStorage, so a hard
    // navigation can bring the plan and any handoff back. The HF token itself
    // is never returned by GET APIs; the server reports `draftHfTokenSaved` so
    // the wizard knows whether an encrypted draft token is already stored.
    const resumeGateRef = useRef(null);
    if (!resumeGateRef.current) resumeGateRef.current = createResumeGate();
    useEffect(() => {
        const draftId = loadResumeDraftId();
        if (!draftId) return undefined;
        const loadId = resumeGateRef.current.begin();
        const controller = new AbortController();
        const isCurrent = () => !controller.signal.aborted && resumeGateRef.current.isCurrent(loadId);
        setResumeBusy(true);
        setResumeError('');
        getCluster(draftId, { signal: controller.signal })
            .then(async (detail) => {
                if (!isCurrent()) return;
                const resumedCluster = detail?.cluster || null;
                if (!resumedCluster?.id) {
                    clearResumeState();
                    setCreationMode(null);
                    return;
                }
                setCluster(resumedCluster);
                setServerLensNamespaceImmutable(Boolean(detail?.lensNamespaceImmutable));
                setName(resumedCluster.name || '');
                setDescription(resumedCluster.description || '');
                const resumedFields = planToWizardFields(detail?.plan);
                // The draft record is authoritative for the user-chosen namespace;
                // a plan may be missing (early draft) or predate the field.
                const resumedLensNamespace = resolveLensNamespace({ cluster: resumedCluster, plan: detail?.plan });
                applyWizardFields(resumedFields);
                const resumedGatewayNamespace = resumedFields.gatewayNamespace
                    || resumedCluster.gatewayNamespace
                    || '';
                if (!resumedGatewayNamespace || resumedGatewayNamespace === resumedLensNamespace) {
                    setGatewayNamespace('');
                    setGatewayNamespaceTouched(false);
                } else if (!resumedFields.gatewayNamespace) {
                    setGatewayNamespace(resumedGatewayNamespace);
                    setGatewayNamespaceTouched(true);
                }
                setLensNamespace(resumedLensNamespace);
                setLensNamespaceTouched(true);
                if (resumedFields.vllmImage === undefined && resumedCluster.vllmImage) {
                    setVllmImage(resumedCluster.vllmImage);
                }
                const draftHfTokenSaved = Boolean(detail?.draftHfTokenSaved);
                setHfTokenSaved(draftHfTokenSaved);
                setHfToken('');
                setInlineToken('');
                setInlineTokenError('');
                // Restore the saved proxy; the default "auto" must not overwrite it.
                const proxyFields = proxyFieldsFromCluster(resumedCluster);
                setProxyMode(proxyFields.proxyMode);
                setHttpProxy(proxyFields.httpProxy);
                setHttpsProxy(proxyFields.httpsProxy);
                setNoProxy(proxyFields.noProxy);
                setPlan(detail?.plan || null);
                setPlanHash(detail?.planHash || null);
                setPlanVersion(detail?.planVersion ?? null);
                const resumedFinished = resumedCluster.draft === false;
                setFinished(resumedFinished);
                // Resume the operation ledger so a refresh mid-run continues
                // at the first incomplete user operation instead of replaying
                // completed work.
                const resumedLedger = detail?.executionOperations || {};
                setOperationLedger(resumedLedger);
                const completedForPlan = executionCompletedForPlan(detail);
                setExecutionCompleted(completedForPlan || resumedFinished);
                setFinishStatus([]);
                const resumedToken = resumedFinished || completedForPlan
                    ? null
                    : loadExecutionToken(resumedCluster.id);
                setExecutionToken(resumedToken);
                const resumeSession = resolveResumeSession({
                    mode: loadResumeMode(),
                    step: loadResumeStep(),
                    plan: detail?.plan,
                    finished: resumedFinished,
                    draftHfTokenSaved,
                });
                const resumeStep = resumeSession.step;
                setCreationMode(resumeSession.mode);
                setStepId(resumeStep);
                saveResumeDraftId(resumedCluster.id);
                saveResumeMode(resumeSession.mode);
                saveResumeStep(resumeStep);
                if (
                    detail?.plan
                    && resumedCluster.draft !== false
                    && resumedStorageUnconfigured(resumedFields)
                    && resumedLensNamespace
                ) {
                    try {
                        const inspectionGatewayNamespace = resumedGatewayNamespace
                            && resumedGatewayNamespace !== resumedLensNamespace
                            ? resumedGatewayNamespace
                            : resumedLensNamespace;
                        const inspection = await inspectLensNamespace(resumedCluster.id, resumedLensNamespace, {
                            gatewayNamespace: inspectionGatewayNamespace,
                            signal: controller.signal,
                        });
                        if (!isCurrent()) return;
                        const resumedReuseKey = reuseInspectionKey(
                            resumedCluster.id,
                            resumedLensNamespace,
                            inspectionGatewayNamespace,
                        );
                        // An opted-out namespace must not re-adopt a PVC or
                        // Secret just because the draft has no saved value.
                        const reuseOptedOut = isReuseOptedOut(reuseOptOutKeysRef.current, resumedReuseKey);
                        const storageFields = reuseOptedOut
                            ? {}
                            : missingStorageReuseFields(resumedFields, inspection, {
                                lensNamespace: resumedLensNamespace,
                            });
                        const hfFields = reuseOptedOut
                            ? {}
                            : missingHfSecretReuseFields(resumedFields, inspection, {
                                lensNamespace: resumedLensNamespace,
                                draftHfTokenSaved,
                            });
                        const resumedReuseFields = { ...storageFields, ...hfFields };
                        if (Object.keys(resumedReuseFields).length) {
                            applyWizardFields(resumedReuseFields);
                            reuseInspectionKeyRef.current = resumedReuseKey;
                        }
                    } catch {
                        // Best-effort backfill; keep the resumed plan fields.
                        if (!isCurrent()) return;
                    }
                }
                loadClusterKubernetesVersion(resumedCluster.id)
                    .then((check) => {
                        if (!isCurrent()) return;
                        setK8sCheck(check);
                        setK8sWarning(check?.reason === 'forbidden' ? versionCheckMessage(check) : '');
                    })
                    .catch(() => {});
                if (shouldAutoCheckResumedPlan({ hasPlan: Boolean(detail?.plan), finished: resumedFinished, resumeStep })) {
                    setPermissionBusy(true);
                    setPermissionError('');
                    permissionCheck(resumedCluster.id)
                        .then(async (report) => {
                            if (!isCurrent()) return;
                            const sync = adoptPermissionCheckPlan(report, resumedCluster.id, detail?.planHash || null);
                            const effectiveLedger = sync.planChanged ? {} : resumedLedger;
                            const effectiveToken = sync.planChanged ? null : resumedToken;
                            setPermissionReport(report);
                            setFinishStatus(operationProgressForLedger(report, effectiveLedger));
                            if (shouldLoadHandoff(report)) {
                                let status = null;
                                try {
                                    status = await adminHandoffStatus(resumedCluster.id);
                                    if (!isCurrent()) return;
                                    setHandoffInfo(status || null);
                                    setFinishStatus(operationProgressForLedger(report, effectiveLedger, status?.marker));
                                } catch (statusError) {
                                    if (!isCurrent()) return;
                                    setHandoffError(errorMessage(statusError, 'Could not load the Orchestration administrator handoff'));
                                }
                                if (!adminVerificationReady(status)) {
                                    if (shouldAutoVerifyHandoff(status, { hasToken: Boolean(effectiveToken), ledger: effectiveLedger, force: true })) {
                                        try {
                                            const verified = await verifyAdminHandoff(resumedCluster.id);
                                            if (!isCurrent()) return;
                                            setHandoffInfo(verified.body || status);
                                            setHandoffError('');
                                            setExecutionBlocked(false);
                                            const freshLedger = await refreshOperationLedger(resumedCluster.id, {
                                                reportPlanHash: report?.planHash || null,
                                                currentPlanHash: sync.planHash || detail?.planHash || null,
                                                isCurrent,
                                            });
                                            if (!isCurrent()) return;
                                            setExecutionToken(verified.token || null);
                                            setFinishStatus(operationProgressForLedger(report, freshLedger, verified.body?.marker));
                                        } catch (verifyError) {
                                            if (!isCurrent()) return;
                                            const action = verificationFailureAction(verifyError);
                                            if (action.blocked) {
                                                setExecutionBlocked(true);
                                                setHandoffError('Another execution run is active for this cluster. Wait for it to finish or cancel it.');
                                            } else {
                                                if (verifyError?.code === 'execution_token_invalid') {
                                                    setExecutionToken(null);
                                                    clearExecutionToken(resumedCluster.id);
                                                }
                                                if (action.refreshHandoff) {
                                                    setHandoffInfo(handoffFallbackFromVerifyError(
                                                        verifyError,
                                                        status,
                                                        permissionDetails(verifyError),
                                                    ));
                                                    setHandoffError(errorMessage(verifyError, 'Could not verify the Orchestration administrator handoff'));
                                                    const freshStatus = await adminHandoffStatus(resumedCluster.id).catch(() => null);
                                                    if (!isCurrent()) return;
                                                    if (freshStatus) setHandoffInfo(freshStatus);
                                                } else {
                                                    setHandoffInfo(null);
                                                    setHandoffError(errorMessage(verifyError, 'Could not verify the Orchestration administrator handoff'));
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        })
                        .catch((nextError) => {
                            if (isCurrent()) setPermissionError(errorMessage(nextError, 'Permission check failed'));
                        })
                        .finally(() => {
                            if (resumeGateRef.current.isCurrent(loadId)) setPermissionBusy(false);
                        });
                }
            })
            .catch((nextError) => {
                if (!isCurrent()) return;
                // A missing/forbidden draft can be forgotten, but a transient
                // network/5xx error must keep the key so the user can retry.
                if (shouldClearResumeOnLoadError(nextError)) {
                    clearResumeState();
                    setCreationMode(null);
                } else setResumeError(errorMessage(nextError, 'Could not resume the saved draft. Retry.'));
            })
            .finally(() => {
                if (resumeGateRef.current.isCurrent(loadId)) setResumeBusy(false);
            });
        return () => {
            controller.abort();
            if (resumeGateRef.current.isCurrent(loadId)) {
                setResumeBusy(false);
                setPermissionBusy(false);
            }
        };
        // Resume runs once per attempt. Auto-verify uses explicit cluster ids
        // and must not restart when those callbacks are recreated.
        // eslint-disable-next-line react-hooks/exhaustive-deps
    }, [applyWizardFields, resumeAttempt]);

    // Keep the live execution token across a page refresh in this tab so a
    // mid-run reload can resume instead of restarting from the first step.
    useEffect(() => {
        if (!cluster?.id) return;
        if (executionToken) saveExecutionToken(cluster.id, executionToken);
        else clearExecutionToken(cluster.id);
    }, [cluster?.id, executionToken]);

    const loadRemediation = async () => {
        setHandoffError('');
        if (!cluster?.id) return;
        setScriptBusy(true);
        try {
            const response = await permissionRemediation(cluster.id, { includeAdvisory: includeAdvisoryRef.current });
            setRemediationScript(response?.script || '');
            setRemediationInfo(response || null);
        } catch (nextError) {
            setHandoffError(errorMessage(nextError, 'Could not generate the Orchestration administrator script'));
        } finally {
            setScriptBusy(false);
        }
    };

    const refreshOperationLedger = useCallback(async (
        clusterId = cluster?.id,
        { reportPlanHash = null, currentPlanHash, isCurrent } = {},
    ) => {
        if (!clusterId) return {};
        const detail = await getCluster(clusterId).catch(() => null);
        if (isCurrent && !isCurrent()) return {};
        const sync = clusterDetailSyncForReport(detail, {
            reportPlanHash,
            currentPlanHash: currentPlanHash !== undefined ? currentPlanHash : planHash,
        });
        setOperationLedger(sync.ledger);
        if (sync.draftHfTokenSaved !== null) {
            setHfTokenSaved(sync.draftHfTokenSaved);
        }
        if (sync.alignPlan) {
            if (sync.plan) {
                setPlan(sync.plan);
                if (sync.lensNamespace) {
                    setLensNamespace(sync.lensNamespace);
                    setLensNamespaceTouched(true);
                }
                if (sync.gatewayNamespace) {
                    const nextGatewayNamespace =
                        sync.lensNamespace && sync.gatewayNamespace === sync.lensNamespace
                            ? ''
                            : sync.gatewayNamespace;
                    setGatewayNamespace(nextGatewayNamespace);
                    setGatewayNamespaceTouched(Boolean(nextGatewayNamespace));
                }
                if (sync.lensNamespaceReused !== null && sync.lensNamespaceReused !== undefined) {
                    setLensNamespaceReused(Boolean(sync.lensNamespaceReused));
                }
                if (sync.secretNamespace) {
                    setSecretNamespace(sync.secretNamespace);
                }
                if (sync.secretNamespaceMode) setSecretNamespaceMode(sync.secretNamespaceMode);
                if (sync.storageNamespace) {
                    setStorageNamespace(sync.storageNamespace);
                }
                if (sync.storageNamespaceMode) setStorageNamespaceMode(sync.storageNamespaceMode);
                if (sync.monitoringNamespace) {
                    const defaulted =
                        Boolean(sync.lensNamespace) && sync.monitoringNamespace === sync.lensNamespace;
                    setMonitoringNamespace(defaulted ? '' : sync.monitoringNamespace);
                    setMonitoringNamespaceEdited(!defaulted);
                }
                if (sync.grafanaNamespace) {
                    const parent = sync.monitoringNamespace || sync.lensNamespace || '';
                    const defaulted = Boolean(parent) && sync.grafanaNamespace === parent;
                    setGrafanaNamespace(defaulted ? '' : sync.grafanaNamespace);
                    setGrafanaNamespaceEdited(!defaulted);
                }
                if (sync.handoffNamespace) setHandoffNamespace(sync.handoffNamespace);
            }
            setPlanHash(sync.planHash);
            if (sync.planVersion !== null) setPlanVersion(sync.planVersion);
        }
        return sync.ledger;
    }, [cluster?.id, planHash]);

    const loadHandoff = useCallback(async (
        report,
        clusterId = cluster?.id,
        {
            autoVerify = true,
            forceVerify = false,
            manualRecheck = false,
            preserveError = false,
            ledger,
            tokenOverride,
        } = {},
    ) => {
        if (!clusterId || !shouldLoadHandoff(report)) return;
        setHandoffBusy(true);
        if (!preserveError) setHandoffError('');
        setHandoffWarning('');
        try {
            let status = null;
            try {
                status = await adminHandoffStatus(clusterId);
                setHandoffInfo(status || null);
                if (report) setFinishStatus(operationProgressForLedger(report, ledger ?? operationLedger, status?.marker));
            } catch (statusError) {
                setHandoffInfo(null);
                setHandoffError(errorMessage(statusError, 'Could not load the Orchestration administrator handoff'));
            }
            if (!adminVerificationReady(status)) {
                if (manualRecheck && status && (status.status === 'missing' || status.status === 'unknown')) {
                    setHandoffWarning('Orchestration administrator completion marker not found yet. Once your Orchestration administrator finishes running the script, click Re-check again.');
                }
                return;
            }
            const currentToken = tokenOverride !== undefined ? tokenOverride : executionToken;
            const currentLedger = ledger ?? operationLedger;
            const shouldVerify = (autoVerify || forceVerify)
                && shouldAutoVerifyHandoff(status, {
                    hasToken: Boolean(currentToken),
                    ledger: currentLedger,
                    force: forceVerify,
                });
            if (shouldVerify) {
                try {
                    const verified = await verifyAdminHandoff(clusterId);
                    const verifiedBody = verified.body || status;
                    setHandoffInfo(verifiedBody);
                    if (!preserveError) setHandoffError('');
                    setHandoffWarning('');
                    setExecutionBlocked(false);
                    const verifiedAdminIds = blockingAdminEntries(verifiedBody?.adminOperations)
                        .map((entry) => (typeof entry === 'string' ? entry : entry?.id))
                        .filter(Boolean);
                    const needsLedgerRefresh = verifyRefreshesOperationLedger(currentToken, verified.token)
                        || verifiedAdminIds.some((id) => currentLedger?.[id] !== 'admin_done')
                        || !hasHfTokenForRun
                        || Boolean(report?.planHash && report.planHash !== planHash);
                    const freshLedger = needsLedgerRefresh
                        ? await refreshOperationLedger(clusterId, { reportPlanHash: report?.planHash || null })
                        : currentLedger;
                    setExecutionToken(verified.token || null);
                    if (report) setFinishStatus(operationProgressForLedger(report, freshLedger, verifiedBody?.marker));
                } catch (verifyError) {
                    const action = verificationFailureAction(verifyError);
                    if (action.blocked) {
                        setExecutionBlocked(true);
                        setHandoffError('Another execution run is active for this cluster. Wait for it to finish or cancel it.');
                        return;
                    }
                    if (verifyError?.code === 'execution_token_invalid') {
                        setExecutionToken(null);
                        clearExecutionToken(clusterId);
                    }
                    if (action.refreshHandoff) {
                        setHandoffInfo(handoffFallbackFromVerifyError(
                            verifyError,
                            status,
                            permissionDetails(verifyError),
                        ));
                        setHandoffError(errorMessage(verifyError, 'Could not verify the Orchestration administrator handoff'));
                        const freshStatus = await adminHandoffStatus(clusterId).catch(() => null);
                        if (freshStatus) setHandoffInfo(freshStatus);
                    } else {
                        setHandoffInfo(null);
                        setHandoffError(errorMessage(verifyError, 'Could not verify the Orchestration administrator handoff'));
                    }
                }
            } else if (!hasHfTokenForRun || Boolean(report?.planHash && report.planHash !== planHash)) {
                const freshLedger = await refreshOperationLedger(clusterId, { reportPlanHash: report?.planHash || null });
                if (report) setFinishStatus(operationProgressForLedger(report, freshLedger, status?.marker));
            }
        } finally {
            setHandoffBusy(false);
        }
    }, [cluster?.id, executionToken, hasHfTokenForRun, operationLedger, planHash, refreshOperationLedger]);

    const applyPermissionError = async (nextError, clusterId = cluster?.id) => {
        const details = permissionDetails(nextError);
        const tokenFromError = nextError?.executionToken;
        if (tokenFromError) setExecutionToken(tokenFromError);
        const effectiveToken = tokenFromError ?? executionToken;
        setPermissionError('');
        setHandoffWarning('');
        if (nextError?.code === 'operation_blocked') {
            const blockedReport = {
                ...(permissionReport || {}),
                status: 'blocked',
                sufficient: false,
                planHash: details.planHash || permissionReport?.planHash || null,
                adminOperations: details.adminOperations.length
                    ? details.adminOperations
                    : permissionReport?.adminOperations || [],
                blockedOperations: details.blockedOperations.length
                    ? details.blockedOperations
                    : [{ id: details.operationId, executor: 'user' }],
                missing: details.missing,
            };
            setPermissionReport(blockedReport);
            setHandoffError(errorMessage(nextError, 'Fix the user-owned access before retrying'));
            if (shouldLoadHandoff(blockedReport)) {
                await loadHandoff(blockedReport, clusterId, { tokenOverride: effectiveToken, preserveError: true });
            } else {
                setHandoffInfo(null);
                setRemediationScript('');
                setRemediationInfo(null);
            }
            return blockedReport;
        }
        setHandoffError(errorMessage(nextError, 'The plan check changed'));
        if (!clusterId) return null;
        try {
            const report = await permissionCheck(clusterId);
            const sync = adoptPermissionCheckPlan(report, clusterId, planHash);
            const effectiveTokenAfterSync = sync.planChanged ? null : effectiveToken;
            setPermissionReport(report);
            const freshLedger = sync.planChanged
                ? {}
                : await refreshOperationLedger(clusterId, {
                    reportPlanHash: report?.planHash || null,
                    currentPlanHash: sync.planHash || planHash,
                });
            setFinishStatus(operationProgressForLedger(report, freshLedger));
            if (shouldLoadHandoff(report)) {
                await loadHandoff(report, clusterId, {
                    tokenOverride: effectiveTokenAfterSync,
                    ledger: freshLedger,
                    preserveError: true,
                });
            } else {
                setHandoffInfo(null);
                setRemediationScript('');
                setRemediationInfo(null);
            }
            return report;
        } catch {
            setPermissionReport(null);
            setRemediationScript('');
            setRemediationInfo(null);
            setHandoffInfo(null);
            setHandoffError('');
            setHandoffWarning('');
            setPermissionError(errorMessage(nextError, 'Permission check failed. No current report is available; retry the check.'));
            return null;
        }
    };

    const runPermissionCheck = async ({
        clusterId = cluster?.id,
        ledgerOverride,
        tokenOverride,
        autoVerify = true,
        forceVerify = false,
        manualRecheck = false,
    } = {}) => {
        if (!clusterId) return null;
        setPermissionBusy(true);
        setPermissionError('');
        setHandoffWarning('');
        try {
            const report = await permissionCheck(clusterId);
            if (manualRecheck) {
                notRequiredSkipsRef.current = reconcileNotRequiredSkips(
                    notRequiredSkipsRef.current,
                    report,
                );
            }
            const sync = adoptPermissionCheckPlan(report, clusterId, planHash);
            const effectiveLedger = sync.planChanged ? {} : (ledgerOverride ?? operationLedger);
            const effectiveToken = sync.planChanged ? null : tokenOverride;
            setPermissionReport(report);
            setFinishStatus(operationProgressForLedger(report, effectiveLedger));
            if (shouldLoadHandoff(report)) {
                await loadHandoff(report, clusterId, {
                    autoVerify,
                    forceVerify,
                    manualRecheck,
                    ledger: effectiveLedger,
                    tokenOverride: effectiveToken,
                });
            } else {
                setRemediationScript('');
                setRemediationInfo(null);
                setHandoffInfo(null);
                setHandoffError('');
                setHandoffWarning('');
                if (!hasHfTokenForRun) {
                    const freshLedger = await refreshOperationLedger(clusterId, {
                        reportPlanHash: report?.planHash || null,
                        currentPlanHash: sync.planHash || planHash,
                    });
                    setFinishStatus(operationProgressForLedger(report, freshLedger));
                }
            }
            return report;
        } catch (nextError) {
            if (isPermissionError(nextError)) return applyPermissionError(nextError, clusterId);
            setPermissionReport(null);
            setRemediationScript('');
            setRemediationInfo(null);
            setHandoffInfo(null);
            setHandoffError('');
            setHandoffWarning('');
            setPermissionError(errorMessage(nextError, 'Permission check failed. No current report is available; retry the check.'));
            return null;
        } finally {
            setPermissionBusy(false);
        }
    };

    const recheckPermissions = () => {
        setError('');
        setExecutionFailedKey(null);
        return runPermissionCheck({ forceVerify: true, manualRecheck: Boolean(permissionReport) });
    };

    const showSetupProgress = shouldShowSetupProgress({
        finishing,
        finished,
        executionFailedKey,
        operationLedger,
        hasExecutionToken: Boolean(executionToken),
    });

    const enterExecuteStep = () => {
        setStepId('execute');
        saveResumeStep('execute');
    };

    const runPreflight = async () => {
        if (!canPreflight) return null;
        setError('');
        setNotice('');
        enterExecuteStep();
        return runPermissionCheck({ forceVerify: true });
    };

    // Save the current plan, optionally using wizard state that includes fields
    // applied asynchronously (e.g. namespace reuse defaults before the next
    // render). A failed save keeps the wizard on the current step; a successful
    // save stores the new hashes and invalidates the report.
    const savePlan = async (stateOverride = null, targetClusterId = cluster?.id, options = {}) => {
        if (!targetClusterId) throw new Error('Cluster is not available yet');
        const nextPlan = planFromWizardState(stateOverride || wizardState);
        const ifMatch = Object.prototype.hasOwnProperty.call(options, 'ifMatch')
            ? options.ifMatch
            : (planHash || undefined);
        const response = await putPlan(targetClusterId, nextPlan, { ifMatch });
        const savedPlan = response.plan || nextPlan;
        setPlan(savedPlan);
        if (savedPlan.lensNamespace || savedPlan.lens_namespace) {
            setLensNamespace(savedPlan.lensNamespace || savedPlan.lens_namespace);
        }
        // Adopt the backend-normalized effective gateway coordinates so later
        // saves and the Review view never fall back to the raw default. An
        // effective namespace equal to Lens stays an empty follow value so a
        // later Lens namespace change keeps moving the Gateway with it.
        const savedLensNamespace = savedPlan.lensNamespace
            || savedPlan.lens_namespace
            || lensNamespace;
        if (savedPlan.gateway?.namespace) {
            const followLens = savedPlan.gateway.namespace === savedLensNamespace;
            setGatewayNamespace(followLens ? '' : savedPlan.gateway.namespace);
            setGatewayNamespaceTouched(!followLens);
        }
        if (savedPlan.gateway?.name) setGatewayName(savedPlan.gateway.name);
        if (savedPlan.lensNamespaceMode) {
            setLensNamespaceReused(savedPlan.lensNamespaceMode === 'existing');
        }
        if (savedPlan.hfTokenSecret?.secretNamespace) {
            setSecretNamespace(savedPlan.hfTokenSecret.secretNamespace);
        }
        if (savedPlan.hfTokenSecret?.secretNamespaceMode) setSecretNamespaceMode(savedPlan.hfTokenSecret.secretNamespaceMode);
        if (savedPlan.storage?.kind && savedPlan.storage.kind !== 'none') {
            if (savedPlan.storage.namespace) {
                setStorageNamespace(savedPlan.storage.namespace);
            }
            if (savedPlan.storage.namespaceMode) setStorageNamespaceMode(savedPlan.storage.namespaceMode);
        }
        if (savedPlan.handoff?.namespace) setHandoffNamespace(savedPlan.handoff.namespace);
        if (savedPlan.stack?.routerVersion) setRouterVersion(savedPlan.stack.routerVersion);
        if (savedPlan.stack?.gieVersion) setGieVersion(savedPlan.stack.gieVersion);
        if (savedPlan.stack?.ippVersion) setIppVersion(savedPlan.stack.ippVersion);
        if (savedPlan.monitoring?.namespace) {
            const lensNs = savedPlan.lensNamespace || savedPlan.lens_namespace || '';
            const defaulted = Boolean(lensNs) && savedPlan.monitoring.namespace === lensNs;
            setMonitoringNamespace(defaulted ? '' : savedPlan.monitoring.namespace);
            if (!expressMode) setMonitoringNamespaceEdited(!defaulted);
        }
        if (savedPlan.monitoring?.grafanaNamespace) {
            const parent = expressMode
                ? (savedPlan.lensNamespace || savedPlan.lens_namespace || '')
                : (savedPlan.monitoring.namespace || savedPlan.lensNamespace || '');
            const defaulted = Boolean(parent) && savedPlan.monitoring.grafanaNamespace === parent;
            setGrafanaNamespace(defaulted ? '' : savedPlan.monitoring.grafanaNamespace);
            if (!expressMode) setGrafanaNamespaceEdited(!defaulted);
        }
        const nextPlanHash = response.planHash || null;
        const planChanged = planInvalidatesRun(planHash, nextPlanHash);
        setPlanHash(nextPlanHash);
        setPlanVersion(response.planVersion ?? null);
        setPermissionReport(null);
        setPermissionError('');
        setRemediationScript('');
        setRemediationInfo(null);
        setHandoffInfo(null);
        setHandoffError('');
        setHandoffWarning('');
        setExecutionBlocked(false);
        if (planChanged) {
            // Only a changed plan invalidates the live token/ledger. Saving
            // unchanged configuration must not lose a verified handoff token.
            setExecutionCompleted((current) => nextExecutionCompleted(current, planHash, nextPlanHash));
            setExecutionToken(null);
            setOperationLedger({});
            setExecutionFailedKey(null);
            setFinishStatus([]);
            clearExecutionToken(targetClusterId);
        }
        return response;
    };

    const handleSaveInlineToken = async () => {
        const trimmed = inlineToken.trim();
        if (!cluster?.id || !trimmed || inlineTokenBusy) return;
        setInlineTokenBusy(true);
        setInlineTokenError('');
        try {
            await saveDraftHfToken(cluster.id, trimmed, { executionToken });
            setHfTokenSaved(true);
            setInlineToken('');
            setError('');
        } catch (nextError) {
            if (nextError?.code === 'execution_in_progress') {
                setExecutionBlocked(true);
            }
            setInlineTokenError(errorMessage(nextError, 'Could not save the Hugging Face token'));
        } finally {
            setInlineTokenBusy(false);
        }
    };

    const deleteDraftRecord = async (draftId) => {
        if (!draftId) return;
        try {
            // Best-effort draft delete: the record is always removed, and
            // any administrator-only leftovers are returned, not 409.
            await deleteCluster(draftId, { discard: true });
        } catch {
            // The resume key still prevents reuse when the delete fails.
        }
    };

    // A draft whose uploaded kubeconfig cannot be used is deleted (best
    // effort) and its resume key is cleared, so a later Next re-uploads and
    // re-checks instead of silently reusing the unusable draft.
    const discardUnusableDraft = async (draftId) => {
        await deleteDraftRecord(draftId);
        clearResumeState();
        setCluster(null);
        setK8sCheck(null);
        setFile(null);
        const namespaceState = namespaceStateAfterDraftDiscard({
            lensNamespace,
            lensNamespaceTouched,
            draftId,
        });
        setLensNamespace(namespaceState.lensNamespace);
        setLensNamespaceTouched(namespaceState.lensNamespaceTouched);
        setLensNamespaceReused(false);
        setGatewayNamespace('');
        setGatewayNamespaceTouched(false);
        setGatewayNamespaceMode('create');
        setServerLensNamespaceImmutable(false);
        setSecretNamespace('llm-d-bench-storage');
        setSecretNamespaceMode('');
        setStorageNamespace('');
        setStorageNamespaceMode('');
        setMonitoringNamespace('');
        setMonitoringNamespaceEdited(false);
        setGrafanaNamespace('');
        setGrafanaNamespaceEdited(false);
        setVllmImage('');
        setHandoffNamespace('');
        setHfToken('');
        setHfTokenSaved(false);
        setInlineToken('');
        setInlineTokenError('');
        setKubeconfigInputKey((current) => current + 1);
    };

    const namespaceConflictFromError = (nextError, kind = 'lens') => ({
        kind,
        clusterId: nextError.body.clusterId,
        clusterName: nextError.body.clusterName || nextError.body.clusterId,
        draft: Boolean(nextError.body.draft),
        createdAt: nextError.body.createdAt || null,
    });

    const reportPlanSaveError = (nextError) => {
        const conflictKind = nextError?.code === 'gateway_namespace_in_use'
            ? 'gateway'
            : (nextError?.code === 'lens_namespace_in_use' ? 'lens' : null);
        if (nextError?.code === 'execution_in_progress') {
            setExecutionBlocked(true);
            setError('Another execution run is active for this cluster, so the plan cannot be changed. Wait for it to finish or cancel it.');
        } else if (nextError?.code === 'gateway_namespace_immutable') {
            setNamespaceConflict(null);
            setError('The Gateway namespace is fixed once the cluster is finalized or its plan starts executing.');
        } else if (nextError?.code === 'lens_namespace_immutable') {
            setNamespaceConflict(null);
            setError('The Lens namespace is fixed once the cluster is finalized or its plan starts executing.');
        } else if (nextError?.code === 'monitoring_namespace_immutable') {
            setNamespaceConflict(null);
            setError('The Monitoring namespace is fixed once the cluster is finalized or its plan starts executing.');
        } else if (nextError?.code === 'grafana_namespace_immutable') {
            setNamespaceConflict(null);
            setError('The Grafana namespace is fixed once the cluster is finalized or its plan starts executing.');
        } else if (nextError?.code === 'cluster_not_draft') {
            setNamespaceConflict(null);
            setError('This cluster is no longer a draft, so its plan cannot be changed.');
        } else if (conflictKind && nextError.body?.clusterId) {
            setNamespaceConflict(namespaceConflictFromError(nextError, conflictKind));
            setError(errorMessage(
                nextError,
                conflictKind === 'gateway' ? 'Gateway namespace already in use' : 'Lens namespace already in use',
            ));
        } else if (nextError?.code === 'gateway_namespace_in_use') {
            setNamespaceConflict(null);
            setError(errorMessage(nextError, 'Gateway namespace already in use'));
        } else {
            setNamespaceConflict(null);
            setError(errorMessage(nextError, 'Could not save the plan'));
        }
    };

    // The banner's opt-out keeps the existing-namespace facts: the namespaces
    // still predate Lens even when their reuse defaults are cleared. The choice
    // is persisted for the cluster + namespace pair and the cleared fields are
    // saved so the plan stops carrying the adopted contents.
    const clearReuseDefaults = async () => {
        if (!cluster?.id || reuseClearBusy || executionBlocked) return;
        const scopes = reuseAffectedScopes(reuse);
        const factFields = reuseNamespaceFactFields(reuseInspection);
        setReuseClearBusy(true);
        try {
            const clearedFields = resetReuseState(lensNamespace, { keepInspection: true });
            applyWizardFields(factFields);
            if (reuseOptOutKey) {
                applyReuseOptOutKeys(addReuseOptOutKey(reuseOptOutKeysRef.current, reuseOptOutKey));
            }
            setReuseClearedScopes(scopes);
            await savePlan({ ...wizardState, ...clearedFields, ...factFields });
        } catch (nextError) {
            reportPlanSaveError(nextError);
        } finally {
            setReuseClearBusy(false);
        }
    };

    // Undo the opt-out for this namespace pair: forget the key, inspect again
    // and persist the restored defaults.
    const restoreReuseDefaults = async () => {
        if (!cluster?.id || reuseClearBusy || executionBlocked) return;
        setReuseClearBusy(true);
        try {
            if (reuseOptOutKey) {
                applyReuseOptOutKeys(removeReuseOptOutKey(reuseOptOutKeysRef.current, reuseOptOutKey));
            }
            setReuseClearedScopes([]);
            reuseInspectionKeyRef.current = null;
            const result = await runReuseInspection(
                cluster.id,
                lensNamespace,
                gatewayNamespace,
                expressMode ? { express: true, state: wizardState } : {},
            );
            if (result?.inspection && result.appliedFields) {
                await savePlan({ ...wizardState, ...result.appliedFields });
            }
        } catch (nextError) {
            reportPlanSaveError(nextError);
        } finally {
            setReuseClearBusy(false);
        }
    };

    const chooseCreationMode = (mode) => {
        if (mode !== 'express' && mode !== 'custom') return;
        setError('');
        setExpressHfTokenAttempted(false);
        setCreationMode(mode);
        const targetStep = mode === 'express' ? 'express' : 'basics';
        setStepId(targetStep);
        saveResumeMode(mode);
        saveResumeStep(targetStep);
    };

    const requestModeSwitch = () => {
        if (!creationMode || !modeSwitchAllowed) return;
        setModeSwitchTarget(creationMode === 'express' ? 'custom' : 'express');
    };

    const confirmModeSwitch = () => {
        if (!modeSwitchTarget || !modeSwitchAllowed) return;
        setError('');
        setExpressHfTokenAttempted(false);
        setCreationMode(modeSwitchTarget);
        const targetStep = modeSwitchTarget === 'express' ? 'express' : 'basics';
        setStepId(targetStep);
        saveResumeMode(modeSwitchTarget);
        saveResumeStep(targetStep);
        setModeSwitchTarget(null);
    };

    const persistExpressDraftToken = async (clusterId) => {
        const trimmed = hfToken.trim();
        if (!trimmed || !clusterId) return false;
        await saveDraftHfToken(clusterId, trimmed, { executionToken });
        return true;
    };

    // Commit the saved-token UI state only after the plan referencing the
    // draft token is saved, so a failed save keeps the typed token for Retry.
    const markExpressDraftTokenSaved = () => {
        setHfTokenSaved(true);
        setHfToken('');
        setInlineToken('');
        setInlineTokenError('');
    };

    // PATCH name/description/proxy/namespaces for an existing draft. Returns
    // null on failure (with the error shown), otherwise the fields reset after
    // a namespace change so a caller that stays on the same screen can use them
    // immediately.
    const persistDraftSettings = async ({
        nextName = name.trim(),
        nextDescription = description.trim(),
        proxyPayload = proxyPayloadFromState({ proxyMode, httpProxy, httpsProxy, noProxy }),
        syncHiddenFields = true,
    } = {}) => {
        if (!cluster?.id) return {};
        let resolvedIfMatch = planHash || undefined;
        const nextLensNamespace = lensNamespace.trim();
        const currentLensNamespace = (cluster.lensNamespace || '').trim();
        const namespaceChanged = nextLensNamespace !== currentLensNamespace;
        if (namespaceChanged && lensNamespaceImmutable) {
            setError('The Lens namespace is fixed once the cluster is finalized or its plan starts executing.');
            return null;
        }
        const nextGatewayNamespace = gatewayNamespace.trim() || nextLensNamespace;
        const currentGatewayNamespace = (cluster.gatewayNamespace || cluster.lensNamespace || '').trim();
        const gatewayNamespaceChanged = Boolean(nextGatewayNamespace)
            && nextGatewayNamespace !== currentGatewayNamespace;
        if (gatewayNamespaceChanged && lensNamespaceImmutable) {
            setError('The Gateway namespace is fixed once the cluster is finalized or its plan starts executing.');
            return null;
        }
        const nameChanged = nextName !== (cluster.name || '').trim();
        const descriptionChanged = nextDescription !== (cluster.description || '').trim();
        const namespacePatch = namespaceChanged && Boolean(nextLensNamespace);
        const gatewayNamespacePatch = gatewayNamespaceChanged && Boolean(nextGatewayNamespace);
        const proxyChanged = proxySettingsChanged(cluster, proxyPayload);
        const patchBody = {};
        if (nameChanged) patchBody.name = nextName;
        if (descriptionChanged) patchBody.description = nextDescription;
        if (namespacePatch) patchBody.lensNamespace = nextLensNamespace;
        if (gatewayNamespacePatch) patchBody.gatewayNamespace = nextGatewayNamespace;
        if (proxyChanged) patchBody.proxy = proxyPayload;
        if (Object.keys(patchBody).length) {
            setBusy(true);
            try {
                const patched = await request(`/api/cluster/clusters/${encodeURIComponent(cluster.id)}`, {
                    method: 'PATCH',
                    body: JSON.stringify(patchBody),
                });
                if (patched.cluster) {
                    setCluster(patched.cluster);
                    if (typeof patched.cluster.name === 'string') setName(patched.cluster.name);
                    if (syncHiddenFields) {
                        if (typeof patched.cluster.description === 'string') setDescription(patched.cluster.description);
                        if (patched.cluster.proxy) {
                            const proxyFields = proxyFieldsFromCluster(patched.cluster);
                            setProxyMode(proxyFields.proxyMode);
                            setHttpProxy(proxyFields.httpProxy);
                            setHttpsProxy(proxyFields.httpsProxy);
                            setNoProxy(proxyFields.noProxy);
                        }
                    }
                    if (namespacePatch) {
                        setLensNamespace(patched.cluster.lensNamespace || nextLensNamespace);
                        setLensNamespaceTouched(true);
                    }
                    if (gatewayNamespacePatch && typeof patched.cluster.gatewayNamespace === 'string') {
                        const patchedLens = patched.cluster.lensNamespace || nextLensNamespace;
                        const patchedGateway = patched.cluster.gatewayNamespace;
                        const followLens = patchedGateway === patchedLens;
                        setGatewayNamespace(followLens ? '' : patchedGateway);
                        setGatewayNamespaceTouched(!followLens);
                    }
                }
                if (namespacePatch || gatewayNamespacePatch) {
                    // The PATCH rewrites the stored plan namespace, so the
                    // cached hash/report are stale. Prefer the refreshed plan
                    // it returns; fall back to a detail read and surface a
                    // failure instead of keeping a stale If-Match hash.
                    if ('plan' in patched) {
                        setPlan(patched.plan || null);
                        setPlanHash(patched.planHash || null);
                        resolvedIfMatch = patched.planHash || undefined;
                        setPlanVersion(patched.planVersion ?? null);
                        setPermissionReport(null);
                    } else {
                        const detail = await getCluster(cluster.id).catch((error) => {
                            setError(errorMessage(error, 'The Lens namespace changed, but the plan could not be reloaded. Retry to refresh it.'));
                            return null;
                        });
                        if (!detail) {
                            setPlan(null);
                            setPlanHash(null);
                            setPlanVersion(null);
                            setPermissionReport(null);
                            return null;
                        }
                        setPlan(detail.plan || null);
                        setPlanHash(detail.planHash || null);
                        resolvedIfMatch = detail.planHash || undefined;
                        setPlanVersion(detail.planVersion ?? null);
                        setPermissionReport(null);
                    }
                }
            } catch (nextError) {
                if (nextError?.code === 'lens_namespace_immutable') {
                    setError('The Lens namespace is fixed once the cluster is finalized or its plan starts executing.');
                } else if (nextError?.code === 'gateway_namespace_immutable') {
                    setError('The Gateway namespace is fixed once the cluster is finalized or its plan starts executing.');
                } else if (nextError?.code === 'gateway_namespace_in_use') {
                    if (nextError.body?.clusterId) {
                        setNamespaceConflict(namespaceConflictFromError(nextError, 'gateway'));
                    } else {
                        setNamespaceConflict(null);
                    }
                    setError(errorMessage(nextError, 'Gateway namespace already in use'));
                } else {
                    setError(errorMessage(nextError, namespacePatch ? 'Could not change the Lens namespace' : 'Could not update the cluster settings'));
                }
                return null;
            } finally {
                setBusy(false);
            }
        }
        // Reuse evidence belongs to the namespace it was read from.
        let resetFields = {};
        if (namespaceChanged) {
            resetFields = resetReuseState(currentLensNamespace);
            reuseInspectionKeyRef.current = null;
        }
        return { resetFields, ifMatch: resolvedIfMatch };
    };

    const createDraftForStep = async ({ express = false } = {}) => {
        setBusy(true);
        let created = null;
        try {
            const body = new FormData();
            body.append('name', name.trim());
            body.append('description', express ? effectiveDescription : description.trim());
            const proxyPayload = proxyPayloadFromState(
                express
                    ? {
                        proxyMode: effectiveProxyMode,
                        httpProxy: effectiveHttpProxy,
                        httpsProxy: effectiveHttpsProxy,
                        noProxy: effectiveNoProxy,
                    }
                    : { proxyMode, httpProxy, httpsProxy, noProxy },
            );
            body.append('proxy', JSON.stringify(proxyPayload));
            body.append('file', file);
            if (lensNamespace.trim()) {
                body.append('lensNamespace', lensNamespace.trim());
            }
            // Created as a draft: hidden from the main cluster list and
            // excluded from the "has deployments/storage" delete guards
            // until Execute finalizes it.
            body.append('draft', 'true');
            const payload = await requestJson('/api/cluster/clusters', { method: 'POST', body });
            created = payload.cluster;
            setCluster(created);
            saveResumeDraftId(created.id);
            // Verify the uploaded kubeconfig reaches the cluster and its
            // Kubernetes version meets the stack minimum before continuing.
            // A `forbidden` version read is a warning: the plan-scoped
            // permission check covers the missing access later.
            const check = await loadClusterKubernetesVersion(created.id);
            setK8sCheck(check);
            if (versionCheckBlocks(check)) {
                await discardUnusableDraft(created.id);
                setK8sWarning('');
                setError(versionCheckMessage(check));
                return null;
            }
            setK8sWarning(check?.reason === 'forbidden' ? versionCheckMessage(check) : '');
            try {
                const createdLensNamespace = created.lensNamespace || lensNamespace.trim();
                const createdState = {
                    ...wizardState,
                    clusterId: created.id,
                    kubeconfigNamespace: created.kubeconfigNamespace
                        || check?.kubeconfig_namespace
                        || wizardState.kubeconfigNamespace,
                    lensNamespace: createdLensNamespace,
                };
                const reuseResult = await runReuseInspection(
                    created.id,
                    createdLensNamespace,
                    gatewayNamespace.trim() || createdLensNamespace,
                    express ? { express: true, state: createdState } : {},
                );
                let tokenSaved = false;
                if (express) tokenSaved = await persistExpressDraftToken(created.id);
                const stateForPlan = {
                    ...createdState,
                    ...(reuseResult?.appliedFields || {}),
                };
                await savePlan(stateForPlan, created.id);
                if (tokenSaved) markExpressDraftTokenSaved();
                return created.id;
            } catch (planError) {
                // A draft created in this attempt must not linger as a hidden
                // cluster or resume target when token encryption or plan save
                // fails. Keep the form inputs and the mode/step so Retry can
                // create a fresh draft.
                await deleteDraftRecord(created.id);
                clearResumeDraftId();
                reuseInspectionKeyRef.current = null;
                setCluster(null);
                setK8sCheck(null);
                setK8sWarning('');
                setHfTokenSaved(false);
                setReuseApplied({ lensKey: null, pairKey: null });
                setReuseInspection(null);
                setGatewayReuseCheck(null);
                setReuseAppliedFields(null);
                reportPlanSaveError(planError);
                return null;
            }
        } catch (nextError) {
            if (created?.id) await discardUnusableDraft(created.id);
            setK8sWarning('');
            if (nextError?.code === 'lens_namespace_in_use' && nextError.body?.clusterId) {
                setNamespaceConflict(namespaceConflictFromError(nextError, 'lens'));
                setError(errorMessage(nextError, 'Lens namespace already in use'));
            } else {
                setNamespaceConflict(null);
                setError(errorMessage(nextError, 'Could not create the cluster draft'));
            }
            return null;
        } finally {
            setBusy(false);
        }
    };

    const goNext = async () => {
        setError('');
        if (busy) return;
        if (stepId === 'basics') {
            if (!canGoNext) return;
            // A resumed draft already exists; do not create a second one.
            if (cluster) {
                const settingsResult = await persistDraftSettings();
                if (!settingsResult) return;
            }
            setStepId('onboard');
            saveResumeStep('onboard');
            return;
        }
        if (stepId === 'onboard') {
            if (!canGoNext) return;
            if (cluster) {
                setBusy(true);
                try {
                    const reuseResult = await runReuseInspection(
                        cluster.id,
                        lensNamespace.trim(),
                        effectiveGatewayNamespace,
                        { gatewayOnly: Boolean(reuseInspection) },
                    );
                    const stateForPlan = reuseResult?.appliedFields
                        ? { ...wizardState, ...reuseResult.appliedFields }
                        : wizardState;
                    // Persist the initial plan before Gateway so a draft parked
                    // there survives refresh/close and restores reuse defaults.
                    await savePlan(stateForPlan);
                    setStepId('gateway');
                    saveResumeStep('gateway');
                } catch (nextError) {
                    reportPlanSaveError(nextError);
                } finally {
                    setBusy(false);
                }
                return;
            }
            const createdId = await createDraftForStep();
            if (!createdId) return;
            setStepId('gateway');
            saveResumeStep('gateway');
            return;
        }
        if (stepId === 'express') {
            if (!canGoNext) return;
            if (expressHfTokenMissing) {
                setExpressHfTokenAttempted(true);
                expressHfTokenInputRef.current?.focus();
                return;
            }
            if (cluster) {
                const settingsResult = await persistDraftSettings({
                    nextName: name.trim(),
                    nextDescription: effectiveDescription,
                    proxyPayload: proxyPayloadFromState({
                        proxyMode: effectiveProxyMode,
                        httpProxy: effectiveHttpProxy,
                        httpsProxy: effectiveHttpsProxy,
                        noProxy: effectiveNoProxy,
                    }),
                    syncHiddenFields: !expressMode,
                });
                if (!settingsResult) return;
                const currentState = latestWizardStateRef.current || wizardState;
                const baseState = settingsResult.resetFields
                    ? { ...currentState, ...settingsResult.resetFields }
                    : currentState;
                setBusy(true);
                try {
                    const tokenSaved = await persistExpressDraftToken(cluster.id);
                    const reuseResult = await runReuseInspection(
                        cluster.id,
                        lensNamespace.trim(),
                        effectiveGatewayNamespace,
                        { express: true, state: baseState },
                    );
                    const afterReuseState = latestWizardStateRef.current || baseState;
                    const stateForPlan = reuseResult?.appliedFields
                        ? {
                            ...afterReuseState,
                            ...(settingsResult.resetFields || {}),
                            ...reuseResult.appliedFields,
                        }
                        : { ...afterReuseState, ...(settingsResult.resetFields || {}) };
                    await savePlan(stateForPlan, cluster.id, { ifMatch: settingsResult.ifMatch });
                    if (tokenSaved) markExpressDraftTokenSaved();
                    setStepId('review');
                    saveResumeStep('review');
                } catch (nextError) {
                    reportPlanSaveError(nextError);
                } finally {
                    setBusy(false);
                }
                return;
            }
            const createdId = await createDraftForStep({ express: true });
            if (!createdId) return;
            setStepId('review');
            saveResumeStep('review');
            return;
        }
        if (stepId === 'gateway' || stepId === 'accelerator' || stepId === 'versions' || stepId === 'storage') {
            if (!canGoNext) return;
            setBusy(true);
            try {
                let stateForPlan = null;
                if (stepId === 'gateway' && cluster?.id) {
                    const targetLensNamespace = lensNamespace.trim();
                    const targetGatewayNamespace = gatewayNamespace.trim() || targetLensNamespace;
                    if (targetLensNamespace && targetGatewayNamespace) {
                        const reuseResult = await runReuseInspection(
                            cluster.id,
                            targetLensNamespace,
                            targetGatewayNamespace,
                            { gatewayOnly: true },
                        );
                        const nextStateForPlan = reuseResult?.appliedFields
                            ? { ...wizardState, ...reuseResult.appliedFields }
                            : wizardState;
                        // Inspection may prove a protected namespace is absent;
                        // never save a create-mode protected plan in that case,
                        // and keep the step blocked if the resulting state is invalid.
                        if (
                            gatewayNamespaceValidationError(nextStateForPlan)
                            || !wizardStepCanAdvance('gateway', nextStateForPlan)
                        ) return;
                        if (reuseResult?.appliedFields) {
                            stateForPlan = nextStateForPlan;
                        }
                    }
                }
                if (stepId === 'storage') {
                    const trimmedToken = hfToken.trim();
                    if (trimmedToken) {
                        await saveDraftHfToken(cluster.id, trimmedToken, { executionToken });
                        setHfTokenSaved(true);
                        setHfToken('');
                        setInlineToken('');
                        setInlineTokenError('');
                    }
                }
                await savePlan(stateForPlan || undefined);
                if (stepId === 'storage') {
                    setStepId('review');
                    saveResumeStep('review');
                } else {
                    const target = nextStepId(modeForSteps, stepId);
                    if (target) {
                        setStepId(target);
                        saveResumeStep(target);
                    }
                }
            } catch (nextError) {
                reportPlanSaveError(nextError);
            } finally {
                setBusy(false);
            }
        }
    };

    const goBack = () => {
        setError('');
        const target = previousStepId(modeForSteps, stepId);
        if (target) {
            setStepId(target);
            saveResumeStep(target);
        }
    };

    const cancelRequestedRef = useRef(false);
    // Operations the backend reported as already satisfied in this wizard
    // session. Keeping them out of the persistent ledger means a manual
    // Re-check can re-list and re-run an operation whose object was deleted.
    const notRequiredSkipsRef = useRef(new Set());
    const executionProgressPollRef = useRef(null);
    const wizardMountedRef = useRef(true);

    const stopExecutionProgressPoll = useCallback(() => {
        const stop = executionProgressPollRef.current;
        executionProgressPollRef.current = null;
        stop?.();
    }, []);

    useEffect(() => {
        // StrictMode runs setup -> cleanup -> setup; re-arm on every setup so
        // the second mount can still poll and apply the async result.
        wizardMountedRef.current = true;
        return () => {
            wizardMountedRef.current = false;
            stopExecutionProgressPoll();
        };
    }, [stopExecutionProgressPoll]);

    // Wait for an async operation run and merge its per-step progress. The
    // stop function stays in a ref so unmount/route changes cannot leave a
    // poller running or apply state after the wizard is gone.
    const waitForExecutionOperation = useCallback(async (clusterId, operationId, initialProgress, setFinishStatus) => {
        if (!wizardMountedRef.current) return null;
        let active = true;
        const stop = () => { active = false; };
        executionProgressPollRef.current = stop;
        try {
            const progress = await waitForOperationProgress(clusterId, initialProgress, {
                poll: () => executionCompletionProgress(clusterId),
                isActive: () => active && wizardMountedRef.current,
                onProgress: (next) => {
                    const rows = completionProgressRows(next).filter((row) => row.key === operationId);
                    if (rows.length) {
                        setFinishStatus((current) => mergeProgressRows(current, rows));
                    }
                },
            });
            if (!progress || !active || !wizardMountedRef.current) return null;
            if (progress.status === 'failed') throw completionProgressError(progress.error);
            if (progress.status !== 'succeeded') {
                throw new Error('Operation progress is unavailable. Re-check the cluster state.');
            }
            return progress.result || {};
        } finally {
            active = false;
            if (executionProgressPollRef.current === stop) executionProgressPollRef.current = null;
        }
    }, []);

    // Execute the user operations in dependency order, then let
    // execution/complete run the Lens operations and finalize the draft.
    const runExecution = async ({ resume = false } = {}) => {
        if (finishing || finished || !cluster?.id || !plan || !permissionReport) return;
        if (permissionBlocked) {
            setError('Fix the user-owned access listed in the handoff before executing.');
            return;
        }
        if (adminRequired && !adminVerified) {
            setError('Click Re-check to verify the Orchestration administrator completion marker before running user operations.');
            return;
        }
        if (handoffBusy || resumeBusy) return;
        if (!resume && !canExecute) return;

        revealExecuteSection(setupSectionRef, { focus: true });
        setFinishing(true);
        setError('');
        setPermissionError('');
        setNotice('');
        setExecutionFailedKey(null);
        cancelRequestedRef.current = false;

        let token = executionToken;
        let refreshedLedger = null;
        if (adminRequired && adminVerified && !token) {
            try {
                const verified = await verifyAdminHandoff(cluster.id);
                token = verified.token || verified.body?.token || null;
                setHandoffInfo(verified.body || handoffInfo);
                if (token) {
                    refreshedLedger = await refreshOperationLedger(cluster.id, { reportPlanHash: permissionReport?.planHash || null });
                    setExecutionToken(token);
                } else {
                    setError('Orchestration administrator verification did not return an execution token. Click Re-check and try again.');
                    setFinishing(false);
                    return;
                }
            } catch (nextError) {
                if (verificationBlocksRun(nextError)) {
                    setExecutionBlocked(true);
                    setError('Another execution run is active for this cluster. Wait for it to finish or cancel it.');
                } else {
                    setError(errorMessage(nextError, 'Click Re-check to verify the Orchestration administrator handoff and acquire an execution token'));
                }
                setFinishing(false);
                return;
            }
        }
        if (!token) {
            // A new run starts from a clean ledger; the backend acquire will
            // clear its ledger as well.
            setOperationLedger({});
        }
        const report = permissionReport;
        const operations = report.userOperations || [];
        let ledger = refreshedLedger ?? operationLedgerForRun(operationLedger, { hasToken: Boolean(token) });
        let statuses = operationProgressForLedger(report, ledger);
        setFinishStatus(statuses);
        const setStepState = (key, state, detail) =>
            setFinishStatus((current) => current.map((item) => (item.key === key ? { ...item, state, detail } : item)));

        try {
            for (const operation of operations) {
                if (operationSkipped({
                    ledger,
                    statuses,
                    notRequiredSkips: notRequiredSkipsRef.current,
                    operationId: operation.id,
                })) continue;
                if (cancelRequestedRef.current) {
                    setNotice('Execution run cancelled.');
                    setFinishStatus([]);
                    return;
                }
                setStepState(operation.id, 'running');
                const secretValues = secretValuesFor(operation, hfToken, { hfTokenSaved });
                if (secretValues) {
                    const missing = Object.entries(secretValues).filter(([, value]) => !value).map(([field]) => field);
                    if (missing.length) {
                        throw new Error(`Enter ${missing.join(', ')} before executing ${operation.title || operation.id}.`);
                    }
                }
                let result;
                try {
                    const started = await executeOperation(cluster.id, operation.id, {
                        planHash,
                        token,
                        secretValues,
                        background: true,
                    });
                    const initial = started?.body;
                    if (initial?.status === 'running') {
                        result = await waitForExecutionOperation(
                            cluster.id,
                            operation.id,
                            initial,
                            setFinishStatus,
                        );
                        if (!result) {
                            if (!wizardMountedRef.current) return;
                            console.warn(
                                '[CreateClusterWizard] Lost the operation wait; recovering the live run.',
                                operation.id,
                            );
                            let recovered = await recoverExecutionRun(cluster.id);
                            if (recovered.ledger && Object.keys(recovered.ledger).length) {
                                ledger = recovered.ledger;
                                setOperationLedger(ledger);
                            }
                            if (recovered.token) {
                                token = recovered.token;
                                setExecutionToken(token);
                            }
                            let decision = planExecutionRecovery({
                                recovered,
                                mounted: wizardMountedRef.current,
                                currentToken: token,
                            });
                            if (decision.action === 'retry' && decision.revalidate) {
                                await sleep(COMPLETION_POLL_MS);
                                recovered = await recoverExecutionRun(cluster.id);
                                if (recovered.ledger && Object.keys(recovered.ledger).length) {
                                    ledger = recovered.ledger;
                                    setOperationLedger(ledger);
                                }
                                if (recovered.token) {
                                    token = recovered.token;
                                    setExecutionToken(token);
                                }
                                decision = planExecutionRecovery({
                                    recovered,
                                    mounted: wizardMountedRef.current,
                                    idleRetried: true,
                                    currentToken: token,
                                });
                            }
                            if (decision.action === 'resume') {
                                result = decision.result || {};
                            } else if (decision.action === 'retry') {
                                result = await waitForExecutionOperation(
                                    cluster.id,
                                    operation.id,
                                    decision.progress,
                                    setFinishStatus,
                                );
                                if (!result) {
                                    if (!wizardMountedRef.current) return;
                                    console.warn(
                                        '[CreateClusterWizard] Could not follow the live run; leaving it for retry.',
                                        operation.id,
                                    );
                                    setError('Could not read the live execution run. Click Execute to retry.');
                                    return;
                                }
                            } else if (decision.action === 'cancel') {
                                console.warn(
                                    '[CreateClusterWizard] No active run remains; resetting the execution state.',
                                    operation.id,
                                );
                                await cancelExecution(cluster.id, { token, force: true }).catch(() => {});
                                clearExecutionToken(cluster.id);
                                setExecutionToken(null);
                                setOperationLedger({});
                                setFinishStatus([]);
                                setExecutionFailedKey(operation.id);
                                setNotice('Execution run reset. Click Execute to start cleanly.');
                                return;
                            } else {
                                if (!wizardMountedRef.current) return;
                                if (decision.error) throw completionProgressError(decision.error);
                                console.warn(
                                    '[CreateClusterWizard] Could not read the live run; leaving it for retry.',
                                    operation.id,
                                );
                                setError('Could not read the live execution run. Click Execute to retry.');
                                return;
                            }
                        }
                    } else if (initial?.status === 'failed') {
                        throw completionProgressError(initial.error);
                    } else {
                        result = initial || {};
                    }
                    token = result?.token || started?.token || token;
                } catch (stepError) {
                    token = stepError?.executionToken || token;
                    if (token) setExecutionToken(token);
                    const action = executionFailureAction(stepError);
                    if (action.blocked) {
                        setExecutionBlocked(true);
                        setError('Another execution run is active for this cluster. Wait for it to finish or cancel it.');
                        return;
                    }
                    if (action.reason === 'not_required') {
                        console.warn(
                            '[CreateClusterWizard] Operation no longer required; reloading the live run before continuing.',
                            operation.id,
                        );
                        setExecutionFailedKey(null);
                        // The backend proved this operation is already satisfied
                        // for this run. Track it locally so a manual Re-check can
                        // re-list it after its object is deleted.
                        notRequiredSkipsRef.current.add(operation.id);
                        statuses = statuses.map((item) => (
                            item.key === operation.id ? { ...item, state: 'done' } : item
                        ));
                        setFinishStatus(statuses);
                        let recovered = await recoverExecutionRun(cluster.id);
                        if (recovered.ledger) {
                            ledger = { ...ledger, ...recovered.ledger };
                            setOperationLedger(ledger);
                        }
                        if (recovered.token) {
                            token = recovered.token;
                            setExecutionToken(token);
                        }
                        let decision = planExecutionRecovery({
                            recovered,
                            mounted: wizardMountedRef.current,
                            notRequired: true,
                            currentToken: token,
                        });
                        if (decision.action === 'retry' && decision.revalidate) {
                            await sleep(COMPLETION_POLL_MS);
                            recovered = await recoverExecutionRun(cluster.id);
                            if (recovered.ledger) {
                                ledger = { ...ledger, ...recovered.ledger };
                                setOperationLedger(ledger);
                            }
                            if (recovered.token) {
                                token = recovered.token;
                                setExecutionToken(token);
                            }
                            decision = planExecutionRecovery({
                                recovered,
                                mounted: wizardMountedRef.current,
                                notRequired: true,
                                idleRetried: true,
                                currentToken: token,
                            });
                        }
                        const recoveredToken = decision.token || decision.result?.token || token;
                        if (decision.action === 'resume' && recoveredToken) {
                            token = recoveredToken;
                            setExecutionToken(recoveredToken);
                            await runPermissionCheck({
                                ledgerOverride: ledger,
                                tokenOverride: recoveredToken,
                            });
                            continue;
                        }
                        if (decision.action !== 'cancel') {
                            if (!wizardMountedRef.current) return;
                            console.warn(
                                '[CreateClusterWizard] Could not recover the live token; leaving the run for retry.',
                                operation.id,
                            );
                            setError('Could not read the live execution run. Click Execute to retry.');
                            return;
                        }
                        if (token) {
                            // Defensive: a held token means the run is still
                            // live; never cancel it from the recovery path.
                            console.warn(
                                '[CreateClusterWizard] Refusing to cancel a run whose token is still held.',
                                operation.id,
                            );
                            setNotice('The operation is already satisfied; continuing the live run.');
                            continue;
                        }
                        console.warn(
                            '[CreateClusterWizard] No live execution token recovered; cancelling the orphaned run.',
                            operation.id,
                        );
                        await cancelExecution(cluster.id, { token: null, force: true }).catch(() => {});
                        clearExecutionToken(cluster.id);
                        setExecutionToken(null);
                        setOperationLedger({});
                        setFinishStatus([]);
                        setNotice('Execution run reset. Click Execute to start cleanly.');
                        return;
                    }
                    if (action.markFailed) {
                        ledger = { ...ledger, [operation.id]: 'failed' };
                        setOperationLedger(ledger);
                        setExecutionFailedKey(operation.id);
                        setStepState(operation.id, 'failed', errorMessage(stepError));
                    }
                    if (action.clearRun) {
                        setExecutionToken(null);
                        setOperationLedger({});
                        clearExecutionToken(cluster.id);
                    }
                    if (action.reason === 'secret_required') {
                        setHfTokenSaved(false);
                    }
                    if (action.reclass) {
                        await applyPermissionError(stepError);
                    } else if (action.reloadLedger) {
                        await refreshOperationLedger(cluster.id, { reportPlanHash: permissionReport?.planHash || null });
                    } else if (action.refreshSplit) {
                        await runPermissionCheck({ ledgerOverride: {}, tokenOverride: null });
                    }
                    if (action.reason === 'unauthorized') {
                        setError('The kubeconfig credentials are invalid or expired. Update the cluster credential and run the check again.');
                    } else if (action.reason === 'secret_required') {
                        setError('The Hugging Face token is missing or could not be read for this draft. Save a token below, then click Resume.');
                    } else if (action.reason === 'wait') {
                        setError(
                            adminRequired
                                ? 'The operation was applied but did not become ready. Click Re-check and retry after the cluster resources settle.'
                                : 'The operation was applied but did not become ready. Retry after the cluster resources settle.',
                        );
                    } else if (action.reason === 'token') {
                        setError(
                            adminRequired
                                ? 'The execution run expired or was replaced. Click Re-check, then execute.'
                                : 'The execution run expired or was replaced. Restart execution.',
                        );
                    } else if (action.reason === 'stale') {
                        setError('The plan changed. Review the new operations before executing.');
                    } else if (action.reason === 'failed') {
                        setError(errorMessage(stepError, 'The user operation failed'));
                    }
                    return;
                }
                if (token) setExecutionToken(token);
                ledger = { ...ledger, [operation.id]: 'user_done' };
                setOperationLedger(ledger);
                statuses = statuses.map((item) => (item.key === operation.id ? { ...item, state: 'done' } : item));
                setFinishStatus(statuses);
            }

            let completion = await completeExecution(cluster.id, { planHash, token, background: true });
            setFinishStatus((current) => mergeProgressRows(current, completionProgressRows(completion)));
            while (completion?.status === 'running') {
                await sleep(COMPLETION_POLL_MS);
                completion = await executionCompletionProgress(cluster.id);
                setFinishStatus((current) => mergeProgressRows(current, completionProgressRows(completion)));
            }
            if (completion?.status === 'failed') {
                throw completionProgressError(completion.error);
            }
            setExecutionToken(null);
            clearExecutionToken(cluster.id);
            const detail = await getCluster(cluster.id);
            setCluster(detail?.cluster || cluster);
            setOperationLedger(detail?.executionOperations || ledger);
            setHfToken('');
            setHfTokenSaved(false);
            setInlineToken('');
            setInlineTokenError('');
            setExecutionCompleted(true);
            setFinished(true);
            clearResumeState();
            onCreated?.(detail?.cluster || cluster);
        } catch (nextError) {
            const action = completeFailureAction(nextError);
            if (action.markFailed) {
                setExecutionFailedKey('complete');
            }
            if (action.clearRun) {
                setExecutionToken(null);
                setOperationLedger({});
                clearExecutionToken(cluster.id);
            } else if (nextError?.executionToken) {
                setExecutionToken(nextError.executionToken);
            }
            if (action.reclass) {
                const refreshedReport = await applyPermissionError(nextError);
                if (!permissionPanelVisible(refreshedReport)) {
                    setError(errorMessage(nextError, 'Kubernetes denied permission while completing cluster setup.'));
                }
            } else if (action.refreshSplit) {
                await runPermissionCheck({ ledgerOverride: {}, tokenOverride: null });
                setError('The plan changed. Review the new operations before executing.');
            } else if (action.reason === 'unauthorized') {
                setError('The kubeconfig credentials are invalid or expired. Update the cluster credential and run the check again.');
            } else if (action.reason === 'incomplete') {
                setError(errorMessage(nextError, 'The backend has not recorded every operation. Retry the incomplete operations, then complete again.'));
            } else if (action.reason === 'lens_failed') {
                setError('A Lens operation did not finish. The execution token is still valid; retry Complete.');
            } else if (action.reason === 'monitoring_failed') {
                setError(errorMessage(nextError, 'Prometheus monitoring verification failed. Check connectivity and retry Complete.'));
            } else if (action.reason === 'token') {
                setError(
                    adminRequired
                        ? 'The execution run expired or was replaced. Click Re-check and restart execution.'
                        : 'The execution run expired or was replaced. Restart execution.',
                );
            } else {
                setError(errorMessage(nextError, 'Could not complete cluster setup'));
            }
        } finally {
            setFinishing(false);
        }
    };

    // Ask the backend to stop the active run, then drop the local token and
    // progress so the user can start over.
    const cancelRun = async () => {
        if (!cluster?.id || cancelling) return;
        setCancelling(true);
        setError('');
        try {
            await cancelExecution(cluster.id, { token: executionToken });
            cancelRequestedRef.current = true;
            clearExecutionToken(cluster.id);
            setExecutionToken(null);
            setOperationLedger({});
            setFinishStatus([]);
            setExecutionFailedKey(null);
            setExecutionBlocked(false);
            setHandoffError('');
            setNotice('Execution run cancelled. You can execute again now.');
        } catch (nextError) {
            if (nextError?.code === 'execution_not_running') {
                cancelRequestedRef.current = true;
                setExecutionToken(null);
                setOperationLedger({});
                setFinishStatus([]);
                setExecutionFailedKey(null);
                setExecutionBlocked(false);
                setHandoffError('');
                setNotice('No execution run is active. You can start Execute again.');
            } else {
                setError(errorMessage(nextError, 'Could not cancel the execution run'));
            }
        } finally {
            setCancelling(false);
        }
    };

    // "Close" keeps the draft so it can be resumed; only an explicit discard
    // deletes it.
    const handleClose = () => {
        onClose?.();
    };

    const clearSensitiveDraftInput = () => {
        setHfToken('');
        setHfTokenSaved(false);
        setExpressHfTokenAttempted(false);
        setInlineToken('');
        setInlineTokenError('');
    };

    const handleDiscard = async () => {
        if (cluster && !finished) {
            try {
                // Discard removes the draft record even when per-cluster
                // leftovers need an administrator; the Lens namespace stays.
                const result = await deleteCluster(cluster.id, { discard: true });
                if ((result?.leftovers || []).length || result?.script) {
                    setDiscardResult({
                        ...result,
                        clusterName: result?.clusterName || name || cluster.name || cluster.id,
                        closeOnDismiss: true,
                    });
                    clearSensitiveDraftInput();
                    clearResumeState();
                    return;
                }
            } catch {
                // Best-effort: the user is closing anyway.
            }
        }
        clearSensitiveDraftInput();
        clearResumeState();
        onClose?.();
    };

    // The 409 lens_namespace_in_use holder is a draft: discard it with the same
    // best-effort path so the namespace is free for this cluster immediately.
    const conflictNamespaceLabel = namespaceConflict?.kind === 'gateway' ? 'Gateway namespace' : 'Lens namespace';
    const handleDiscardNamespaceConflict = async () => {
        if (!namespaceConflict?.draft) return;
        const created = String(namespaceConflict.createdAt || '').slice(0, 10);
        const when = created || 'an unknown date';
        if (!window.confirm(
            `Discard the unfinished draft '${namespaceConflict.clusterName}' created on ${when}? `
            + `Its ${conflictNamespaceLabel} stays in the cluster and becomes free for this cluster.`,
        )) return;
        setBusy(true);
        try {
            const result = await deleteCluster(namespaceConflict.clusterId, { discard: true });
            setNamespaceConflict(null);
            setError('');
            if ((result?.leftovers || []).length || result?.script) {
                setDiscardResult({
                    ...result,
                    clusterName: namespaceConflict.clusterName,
                    closeOnDismiss: false,
                });
                setNotice(
                    `The unfinished draft was discarded and its ${conflictNamespaceLabel} is free. `
                    + 'Review the leftover cleanup script below, then click Next to continue.',
                );
            } else {
                setNotice(`The unfinished draft was discarded. Its ${conflictNamespaceLabel} is free; click Next to continue.`);
            }
        } catch (discardError) {
            setError(errorMessage(discardError, 'Could not discard the draft holding this namespace'));
        } finally {
            setBusy(false);
        }
    };

    const canResume = executionFailedKey !== 'finalize_incomplete'
        && canResumeOperationRun({
            hasFailedOperation: Boolean(executionFailedKey),
            executionBlocked,
            cancelling,
            permissionsSufficient: !permissionBlocked && (permissionReady || adminVerified),
            permissionsFresh: !permissionReport?.planHash || permissionReport.planHash === planHash,
            hasSecretInput: hasHfTokenForRun,
            hasPermissionError: Boolean(permissionError),
            finishing,
            busy: permissionBusy || handoffBusy || resumeBusy,
        });
    const executeBlocker = executeDisabledReason({
        canExecute,
        finished,
        finishing,
        permissionBusy,
        handoffBusy,
        resumeBusy,
        executionBlocked,
        canResume,
        hasCluster: Boolean(cluster?.id),
        hasPlan: Boolean(plan),
        hasReport: Boolean(permissionReport),
        reportStatus: permissionReport?.status,
        hasPermissionError: Boolean(permissionError),
        permissionsFresh: !permissionReport?.planHash || permissionReport.planHash === planHash,
        hasHfToken: hasHfTokenForRun,
        adminVerified,
        hasToken: Boolean(executionToken),
        hasAdminOperations: Boolean(
            blockingAdminOperations(permissionReport).length
            || blockingAdminEntries(handoffInfo?.adminOperations).length,
        ),
    });
    const permissionNeedsAttention = !finished && (
        permissionBusy
        || handoffBusy
        || resumeBusy
        || Boolean(permissionError)
        || permissionBlocked
        || !(permissionReady || adminVerified)
        || Boolean(permissionReport?.planHash && permissionReport.planHash !== planHash)
        || componentDetectionBlocked
    );
    // As soon as a run starts or becomes active, scroll Lens setup progress into view.
    // Re-arm while off the step so opening Execute with an existing active or
    // failed run still reveals Lens setup rather than leaving 1 Orchestration permissions in view.
    useEffect(() => {
        if (stepId !== 'execute') {
            prevSetupProgressRef.current = false;
            return;
        }
        const wasSetupProgress = prevSetupProgressRef.current;
        prevSetupProgressRef.current = showSetupProgress;
        if (showSetupProgress && !wasSetupProgress) {
            revealExecuteSection(setupSectionRef);
        }
    }, [stepId, showSetupProgress]);

    // Basic mode: once substeps 1-2 are configured, create the draft and run
    // reuse inspection automatically so reuse summaries appear without Next.
    useEffect(() => {
        if (
            !expressReuseReadyNow
            || cluster?.id
            || busy
            || expressAutoCreateBusyRef.current
            || expressAutoCreateFailedKeyRef.current === expressAutoCreateInputKey
        ) return undefined;
        const timer = setTimeout(async () => {
            if (expressAutoCreateBusyRef.current) return;
            expressAutoCreateBusyRef.current = true;
            setReuseCheckStatus('checking');
            try {
                const createdId = await createDraftForStep({ express: true });
                if (createdId) {
                    expressAutoCreateFailedKeyRef.current = null;
                    setReuseCheckStatus('ready');
                } else {
                    expressAutoCreateFailedKeyRef.current = expressAutoCreateInputKey;
                    setReuseCheckStatus('error');
                }
            } catch {
                expressAutoCreateFailedKeyRef.current = expressAutoCreateInputKey;
                setReuseCheckStatus('error');
            } finally {
                expressAutoCreateBusyRef.current = false;
            }
        }, 500);
        return () => clearTimeout(timer);
        // createDraftForStep needs the latest render's closures; the value deps
        // re-arm the debounce whenever those inputs change.
        // eslint-disable-next-line react-hooks/exhaustive-deps
    }, [
        expressReuseReadyNow,
        cluster?.id,
        busy,
        name,
        file,
        lensNamespace,
        gatewayNamespace,
        expressAutoCreateInputKey,
        reuseCheckAttempt,
    ]);

    // Basic mode: inspect the namespace pair again when its namespaces change
    // or the operator retries a failed check on an existing draft.
    useEffect(() => {
        if (!expressReuseReadyNow || !cluster?.id || !expressReuseInspectionKey || lensNamespaceImmutable || busy) return undefined;
        if (reuseInspectionKeyRef.current === expressReuseInspectionKey) return undefined;
        const timer = setTimeout(async () => {
            setReuseCheckStatus('checking');
            const result = await runReuseInspection(
                cluster.id,
                expressReuseTargetNamespace,
                expressReuseGatewayTarget,
                { express: true, state: latestWizardStateRef.current || wizardState },
            );
            setReuseCheckStatus(result?.skipped || result?.inspection ? 'ready' : 'error');
        }, 500);
        return () => clearTimeout(timer);
        // wizardState is read through latestWizardStateRef and runReuseInspection
        // changes identity on state updates; depending on them would re-arm the
        // timeout instead of relying on the value deps below.
        // eslint-disable-next-line react-hooks/exhaustive-deps
    }, [
        expressReuseReadyNow,
        cluster?.id,
        expressReuseInspectionKey,
        expressReuseTargetNamespace,
        expressReuseGatewayTarget,
        lensNamespaceImmutable,
        busy,
        reuseCheckAttempt,
    ]);

    if (dbStatus === null) {
        return (
            <Modal isOpen onClose={onClose} title="Add a llm-d cluster" variant="full" className="cluster-create-wizard">
                <div className="flex flex-col items-center gap-3 py-10 text-sm text-theme-muted">
                    {dbStatusError ? (
                        <div role="alert" className="flex items-start gap-2 rounded-lg border border-rose-500/30 bg-rose-500/10 p-3 text-xs text-rose-200">
                            <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0" /> {dbStatusError}
                        </div>
                    ) : (
                        <>
                            <Spinner size="md" className="text-sky-600 dark:text-sky-400" />
                            Checking database configuration…
                        </>
                    )}
                </div>
            </Modal>
        );
    }

    if (!dbStatus.configured) {
        // The database is now configured once at install time by the online
        // installer (see llm_d_lens/db/bootstrap_cli.py) rather than lazily from
        // this wizard, so reaching this should only ever happen if the installer
        // was skipped or the bootstrap file was manually removed.
        return (
            <Modal isOpen onClose={onClose} title="Add a llm-d cluster" variant="full" className="cluster-create-wizard">
                <div role="alert" className="flex items-start gap-2 rounded-lg border border-rose-500/30 bg-rose-500/10 p-3 text-sm text-rose-200">
                    <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0" />
                    Prism's database is not configured yet. Re-run the Lens installer to set it up, then reopen this wizard.
                </div>
            </Modal>
        );
    }

    return (
        <Modal
            isOpen
            onClose={creationMode === null ? handleClose : (finishing ? undefined : handleClose)}
            title="Add a llm-d cluster"
            variant="full"
            className="cluster-create-wizard"
            closeOnEscape={creationMode === null ? true : !finishing}
            footer={creationMode === null ? (
                <Button className="min-w-[7.5rem]" variant="outline" onClick={handleClose}>
                    Cancel
                </Button>
            ) : (
                <>
                    {/* Uniform min-width (not a fixed width) so a future longer label widens its own button instead of clipping. */}
                    <Button
                        className="min-w-[7.5rem]"
                        variant="outline"
                        onClick={handleClose}
                        disabled={finishing}
                        title={cluster && !finished ? 'The draft and its saved plan are kept so you can resume later.' : undefined}
                    >
                        {cluster && !finished ? 'Close' : 'Cancel'}
                    </Button>
                    {cluster && !finished && !discardResult && (
                        <Button className="min-w-[7.5rem]" variant="dangerOutline" onClick={handleDiscard} disabled={finishing}>Discard</Button>
                    )}
                    {creationMode && stepId !== 'execute' && activeStepIndex > 0 && (
                        <Button className="min-w-[7.5rem]" variant="outline" onClick={goBack} disabled={busy || finishing || executionBlocked || Boolean(discardResult)}><ArrowLeft className="h-3.5 w-3.5" /> Back</Button>
                    )}
                    {stepId === 'execute' && !finished && (
                        <Button
                            className="min-w-[7.5rem]"
                            variant="outline"
                            onClick={goBack}
                            disabled={!canGoBackFromExecute || Boolean(discardResult)}
                        >
                            <ArrowLeft className="h-3.5 w-3.5" /> Back
                        </Button>
                    )}
                    {creationMode && activeStepIndex >= 0 && activeStepIndex < activeSteps.indexOf('review') && (
                        <Button className="min-w-[7.5rem]" variant="sky" onClick={goNext} isLoading={busy} disabled={!canGoNext || executionBlocked || Boolean(discardResult)}>
                            {nextStep === 'review' ? 'Review' : 'Next'} <ArrowRight className="h-3.5 w-3.5" />
                        </Button>
                    )}
                    {stepId === 'review' && !finished && (
                        <Button
                            className="min-w-[7.5rem]"
                            variant="sky"
                            onClick={runPreflight}
                            disabled={!canPreflight}
                        >
                            <ListChecks className="h-3.5 w-3.5" /> Preflight
                        </Button>
                    )}
                    {stepId === 'execute' && finished && (
                        <Button className="min-w-[7.5rem]" variant="sky" onClick={handleClose}>
                            <Check className="h-3.5 w-3.5" /> Done
                        </Button>
                    )}
                    {!finished && (finishing || executionBlocked) && (
                        <Button className="min-w-[7.5rem]" variant="dangerOutline" onClick={cancelRun} isLoading={cancelling} disabled={cancelling}>
                            <AlertTriangle className="h-3.5 w-3.5" /> Cancel run
                        </Button>
                    )}
                    {stepId === 'execute' && !finished && canResume && (
                        <Button className="min-w-[7.5rem]" variant="sky" onClick={() => runExecution({ resume: true })} isLoading={finishing} disabled={!canResume}>
                            <Rocket className="h-3.5 w-3.5" /> Resume
                        </Button>
                    )}
                    {stepId === 'execute' && !finished && !finishing && !canResume && !executionBlocked && (
                        <Button className="min-w-[7.5rem]" variant="sky" onClick={() => runExecution()} disabled={!canExecute}>
                            <Rocket className="h-3.5 w-3.5" /> Execute
                        </Button>
                    )}
                </>
            )}
        >
            {creationMode === null ? (
                <div className="mx-auto max-w-4xl space-y-6">
                    {resumeBusy && (
                        <p className="flex items-center gap-2 text-xs text-theme-muted">
                            <Spinner size="xs" /> Resuming saved draft…
                        </p>
                    )}
                    {resumeError && (
                        <div role="alert" className="flex flex-wrap items-start gap-2 rounded-lg border border-rose-500/30 bg-rose-500/10 p-3 text-xs text-rose-200">
                            <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0" />
                            <span className="min-w-0 flex-1">{resumeError}</span>
                            <Button variant="outline" size="sm" onClick={() => setResumeAttempt((current) => current + 1)} disabled={resumeBusy}>
                                Retry
                            </Button>
                        </div>
                    )}
                    <section aria-label="Choose creation mode" className="space-y-4">
                        <div className="space-y-1">
                            <h2 className="text-lg font-semibold leading-tight text-theme-text lg:leading-7">Choose a creation mode</h2>
                            <p className="text-sm leading-relaxed text-theme-muted">
                                Basic installs a Lens cluster with default configuration. Custom lets you configure
                                every setting step by step. You can switch modes while the cluster is still a draft.
                            </p>
                        </div>
                        <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
                            {MODE_OPTIONS.map((option) => (
                                <button
                                    key={option.id}
                                    type="button"
                                    onClick={() => chooseCreationMode(option.id)}
                                    className={cn(
                                        'flex h-full flex-col gap-3 rounded-2xl border border-theme-border bg-theme-card p-5 text-left transition-colors',
                                        'hover:border-[var(--brand-accent)] focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[var(--brand-accent)]/40',
                                    )}
                                >
                                    <span className="flex items-center gap-2">
                                        <span className="flex h-9 w-9 shrink-0 items-center justify-center rounded-lg border border-theme-border bg-theme-bg/60 text-[var(--brand-accent)]">
                                            {option.id === 'express'
                                                ? <Rocket size={17} aria-hidden="true" />
                                                : <Layers size={17} aria-hidden="true" />}
                                        </span>
                                        <span className="text-base font-semibold text-theme-text">{option.label}</span>
                                    </span>
                                    <span className="text-sm leading-relaxed text-theme-muted">{option.description}</span>
                                    <ul className="mt-auto space-y-1.5 text-xs leading-relaxed text-theme-muted">
                                        {option.points.map((point) => (
                                            <li key={point} className="flex items-start gap-2">
                                                <Check size={13} className="mt-0.5 shrink-0 text-[var(--brand-accent)]" aria-hidden="true" />
                                                <span>{point}</span>
                                            </li>
                                        ))}
                                    </ul>
                                    <span className="mt-2 inline-flex items-center gap-1.5 text-xs font-semibold text-[var(--brand-accent)]">
                                        Start {option.label.toLowerCase()} setup <ArrowRight size={13} aria-hidden="true" />
                                    </span>
                                </button>
                            ))}
                        </div>
                    </section>
                </div>
            ) : (
                <div className="mx-auto max-w-6xl space-y-6">
                {resumeBusy && (
                    <p className="flex items-center gap-2 text-xs text-theme-muted">
                        <Spinner size="xs" /> Resuming saved draft…
                    </p>
                )}
                {resumeError && (
                    <div role="alert" className="flex flex-wrap items-start gap-2 rounded-lg border border-rose-500/30 bg-rose-500/10 p-3 text-xs text-rose-200">
                        <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0" />
                        <span className="min-w-0 flex-1">{resumeError}</span>
                        <Button variant="outline" size="sm" onClick={() => setResumeAttempt((current) => current + 1)} disabled={resumeBusy}>
                            Retry
                        </Button>
                    </div>
                )}
                <div className="lg:grid lg:grid-cols-[15rem_minmax(0,1fr)] lg:gap-8">
                    <aside className="hidden rounded-2xl border border-theme-border bg-theme-card p-5 lg:sticky lg:top-0 lg:block lg:self-start">
                        <ol className="flex flex-col" aria-label="Cluster creation progress">
                            {activeSteps.map((stepKey, index) => {
                                const done = index < activeStepIndex;
                                const current = index === activeStepIndex;
                                return (
                                    <li
                                        key={stepKey}
                                        aria-current={current ? 'step' : undefined}
                                        className="flex min-h-11 items-start gap-3 last:min-h-0"
                                    >
                                        <span className="flex flex-col items-center self-stretch" aria-hidden="true">
                                            <span className={cn(
                                                'flex h-7 w-7 shrink-0 items-center justify-center rounded-full border text-[11px] font-semibold tabular-nums transition-[scale,background-color,border-color,color,box-shadow] duration-300 motion-reduce:transition-none',
                                                done && 'border-[var(--brand-accent)] bg-[color-mix(in_srgb,var(--brand-accent)_12%,var(--bg-card))] text-[color-mix(in_srgb,var(--brand-accent)_70%,var(--text-primary))] dark:border-sky-400/40 dark:bg-sky-400/15 dark:text-sky-300',
                                                current && 'scale-110 border-[var(--brand-accent)] bg-[var(--brand-accent)] not-dark:text-white ring-4 ring-[color-mix(in_srgb,var(--brand-accent)_20%,transparent)] dark:border-sky-400 dark:bg-sky-400 dark:text-slate-950 dark:ring-sky-400/25',
                                                !done && !current && 'border-theme-border bg-theme-bg/60 text-theme-muted dark:text-slate-400',
                                            )}>{index + 1}</span>
                                            {index < activeSteps.length - 1 && (
                                                <span className={cn(
                                                    'w-0.5 flex-1 rounded-full',
                                                    done && 'bg-[color-mix(in_srgb,var(--brand-accent)_70%,transparent)] dark:bg-sky-400/50',
                                                    current && 'bg-linear-to-b from-[color-mix(in_srgb,var(--brand-accent)_70%,transparent)] via-[color-mix(in_srgb,var(--brand-accent)_35%,transparent)] to-theme-border dark:from-sky-400/70 dark:via-sky-400/35',
                                                    !done && !current && 'bg-theme-border',
                                                )} />
                                            )}
                                        </span>
                                        <span className={cn(
                                            'flex min-h-7 flex-1 items-center text-sm leading-5 transition-colors duration-300 motion-reduce:transition-none',
                                            current ? 'font-semibold text-theme-text' : done ? 'font-medium text-theme-text' : 'text-theme-muted dark:text-slate-400',
                                        )}>{wizardStepLabel(stepKey)}</span>
                                    </li>
                                );
                            })}
                        </ol>
                    </aside>
                    <div className="min-w-0 space-y-6">
                        <div className="space-y-1 lg:pt-[calc(1.25rem+1px)]">
                            <div className="flex flex-wrap items-center gap-2">
                                <h2 className="text-lg font-semibold leading-tight text-theme-text lg:leading-7">{wizardStepLabel(stepId)}</h2>
                                {creationMode && modeSwitchAllowed && (
                                    <Button
                                        type="button"
                                        variant="outline"
                                        size="sm"
                                        onClick={requestModeSwitch}
                                        className="ml-auto"
                                    >
                                        Switch to {MODE_LABELS[creationMode === 'express' ? 'custom' : 'express']}
                                    </Button>
                                )}
                            </div>
                            <p className="text-xs text-theme-muted dark:text-slate-400 lg:hidden">
                                Step {activeStepIndex + 1} of {activeSteps.length}
                            </p>
                        </div>

                {error && (
                    <div role="alert" className="flex items-start gap-2 rounded-lg border border-rose-500/30 bg-rose-500/10 p-3 text-xs text-rose-200">
                        <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0" /> {error}
                    </div>
                )}

                {namespaceConflict && (
                    <div className="flex flex-wrap items-center gap-2 rounded-lg border border-amber-500/30 bg-amber-500/10 p-3 text-xs text-amber-700 dark:text-amber-200">
                        <AlertTriangle className="h-4 w-4 shrink-0" aria-hidden="true" />
                        <span className="min-w-0 flex-1">
                            {namespaceConflict.draft
                                ? `The ${conflictNamespaceLabel} is held by the unfinished draft '${namespaceConflict.clusterName}'`
                                    + `${namespaceConflict.createdAt ? ` created on ${String(namespaceConflict.createdAt).slice(0, 10)}` : ''}.`
                                : `The ${conflictNamespaceLabel} is held by cluster '${namespaceConflict.clusterName}'. Delete that cluster before reusing it.`}
                        </span>
                        {namespaceConflict.draft ? (
                            <Button
                                variant="dangerOutline"
                                size="sm"
                                onClick={handleDiscardNamespaceConflict}
                                disabled={busy}
                            >
                                Discard that draft
                            </Button>
                        ) : (
                            <Button variant="outline" size="sm" onClick={handleClose}>
                                Open clusters
                            </Button>
                        )}
                    </div>
                )}

                {notice && (
                    <p className="flex items-start gap-2 rounded-lg border border-sky-500/30 bg-sky-500/10 p-3 text-xs text-sky-700 dark:text-sky-200">
                        <CheckCircle2 className="mt-0.5 h-4 w-4 shrink-0" aria-hidden="true" /> {notice}
                    </p>
                )}

                {discardResult && (
                    <div className="space-y-2 rounded-lg border border-amber-500/30 bg-amber-500/10 p-3 text-xs text-amber-700 dark:text-amber-200">
                        <div className="flex flex-wrap items-start gap-2">
                            <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0" aria-hidden="true" />
                            <span className="min-w-0 flex-1">
                                {`Draft '${discardResult.clusterName}' was discarded. `
                                    + `${(discardResult.leftovers || []).length} administrator-only object(s) remain. `
                                    + 'Cluster-scoped leftovers (for example RBAC bindings or markers) are not taken '
                                    + 'over by a later cluster; namespaced objects may be reused.'}
                            </span>
                            <Button
                                variant="outline"
                                size="sm"
                                onClick={() => {
                                    if (discardResult.closeOnDismiss) onClose?.();
                                    else setDiscardResult(null);
                                }}
                            >
                                {discardResult.closeOnDismiss ? 'Close' : 'Dismiss'}
                            </Button>
                        </div>
                        {(discardResult.leftovers || []).length > 0 && (
                            <ul className="list-disc space-y-0.5 pl-5">
                                {(discardResult.leftovers || []).slice(0, 12).map((item, index) => (
                                    <li key={item?.id || index}>
                                        {item?.title || item?.id || 'leftover object'}
                                        {item?.id ? ` (${item.id})` : ''}
                                    </li>
                                ))}
                                {(discardResult.leftovers || []).length > 12 && <li>…</li>}
                            </ul>
                        )}
                        {discardResult.script && (
                            <div className="space-y-1">
                                <p>{discardResult.instructions || 'Run the script below to remove the leftovers.'}</p>
                                <div className="flex flex-wrap gap-2">
                                    <Button
                                        variant="outline"
                                        size="sm"
                                        onClick={() => { copyText(wrapScriptForClipboard(discardResult.script)).catch(() => {}); }}
                                    >
                                        Copy script
                                    </Button>
                                    <Button
                                        variant="outline"
                                        size="sm"
                                        onClick={() => downloadBlob(
                                            new Blob([discardResult.script], { type: 'text/x-shellscript' }),
                                            discardResult.scriptFilename || 'lens-cluster-leftovers.sh',
                                        )}
                                    >
                                        Download script
                                    </Button>
                                </div>
                                <p className="text-[10px] text-theme-muted">{PASTE_SAFE_SCRIPT_HINT}</p>
                                <pre className="max-h-40 overflow-auto rounded bg-slate-950/60 p-2 text-[10px] text-slate-200">
                                    {discardResult.script}
                                </pre>
                            </div>
                        )}
                    </div>
                )}

                {executionBlocked && (
                    <div role="alert" className="flex flex-wrap items-start gap-2 rounded-lg border border-amber-500/30 bg-amber-500/10 p-3 text-xs text-amber-700 dark:text-amber-200">
                        <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0" aria-hidden="true" />
                        <span className="min-w-0 flex-1">
                            Another execution run is active for this cluster. Plan changes are disabled until it
                            finishes; wait, or cancel the run and start again.
                        </span>
                        <Button variant="outline" size="sm" onClick={cancelRun} isLoading={cancelling} disabled={cancelling}>
                            Cancel run
                        </Button>
                    </div>
                )}

            {reuseBannerVisible && (
                <ReuseNoticeBanner
                    state={reuseDisplayState.banner.state}
                    namespaces={reusedNamespaceDescriptions}
                    verifiedAt={reuseInspection?.verifiedAt || ''}
                    evidenceSource={reuseInspection?.evidenceSource || ''}
                    scopes={reuseDisplayState.banner.scopes}
                    remembered={reuseDisplayState.banner.remembered}
                    busy={reuseClearBusy || executionBlocked}
                    onClear={clearReuseDefaults}
                    onRestore={restoreReuseDefaults}
                />
            )}

            {stepId === 'express' && (
                <section aria-label="Basic setup" className="space-y-4">
                    {reuseCheckStatus === 'checking' && (
                        <p role="status" className="flex items-center gap-2 pl-7 text-xs text-theme-muted">
                            <Spinner size="xs" /> Checking reusable resources…
                        </p>
                    )}
                    {reuseCheckStatus === 'error' && (
                        <div role="alert" className="flex items-center gap-2 rounded-lg border border-rose-500/40 bg-rose-500/10 px-4 py-3 text-xs text-rose-300">
                            <span className="flex-1">Could not check reusable resources.</span>
                            <Button
                                variant="outline"
                                size="sm"
                                onClick={() => {
                                    expressAutoCreateFailedKeyRef.current = null;
                                    setReuseCheckAttempt((n) => n + 1);
                                }}
                            >
                                Retry
                            </Button>
                        </div>
                    )}
                    <fieldset className="space-y-4">
                        <SubStepLegend number="1">Cluster</SubStepLegend>
                        <div className="space-y-4 pl-7">
                            <div>
                                <Label htmlFor="wizard-express-cluster-name" required>Lens cluster name</Label>
                                <Input
                                    id="wizard-express-cluster-name"
                                    ref={firstFieldRef}
                                    value={name}
                                    onChange={(event) => setName(event.target.value)}
                                    autoFocus
                                    placeholder="my-cluster"
                                    aria-required="true"
                                />
                            </div>
                            <div>
                                <Label required>Kubeconfig</Label>
                                {k8sWarning && (
                                    <p role="status" className="mb-3 flex items-start gap-2 rounded-lg border border-amber-500/40 bg-amber-500/10 px-4 py-3 text-xs text-amber-700 dark:text-amber-200">
                                        <AlertTriangle size={14} className="mt-0.5 shrink-0" aria-hidden="true" />
                                        <span>{k8sWarning} The plan-scoped permission check will cover the required access.</span>
                                    </p>
                                )}
                                {k8sCheck && versionCheckBlocks(k8sCheck) && (
                                    <p role="alert" className="mb-3 rounded-lg border border-rose-500/40 bg-rose-500/10 px-4 py-3 text-xs text-rose-300">
                                        {versionCheckMessage(k8sCheck)}
                                    </p>
                                )}
                                {cluster ? (
                                    <div className="flex items-center gap-2 rounded-lg border border-slate-300 dark:border-slate-700 bg-white dark:bg-slate-900 px-3 py-2">
                                        <Upload size={15} className="shrink-0 text-slate-400 dark:text-slate-500" />
                                        <span className="flex-1 truncate text-sm text-theme-muted">{file?.name || 'Kubeconfig uploaded'}</span>
                                    </div>
                                ) : (
                                    <div className="flex items-center gap-2 rounded-lg border border-slate-300 dark:border-slate-700 bg-white dark:bg-slate-900 px-3 py-2">
                                        <Upload size={15} className="shrink-0 text-slate-400 dark:text-slate-500" />
                                        <span className="flex-1 truncate text-sm text-theme-muted">{file ? file.name : 'Choose a kubeconfig file'}</span>
                                        <input key={kubeconfigInputKey} type="file" onChange={(event) => { setFile(event.target.files?.[0] || null); setK8sCheck(null); setK8sWarning(''); }} className="hidden" id="wizard-express-kubeconfig-file" />
                                        <label htmlFor="wizard-express-kubeconfig-file" className="cursor-pointer rounded-md border border-sky-500/40 px-2 py-1 text-xs font-medium text-sky-600 hover:bg-sky-500/10 dark:border-sky-400/40 dark:text-sky-400 dark:hover:bg-sky-400/10">Browse</label>
                                    </div>
                                )}
                                <p className="mt-2 flex items-start gap-1.5 text-[11px] leading-4 text-theme-muted">
                                    <BookOpen size={13} className="mt-0.5 shrink-0" aria-hidden="true" />
                                    <span>
                                        <a
                                            href={KUBECONFIG_GUIDE_URL}
                                            target="_blank"
                                            rel="noopener noreferrer"
                                            className="font-medium text-[var(--brand-accent)] underline-offset-2 hover:underline focus-visible:rounded focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[var(--brand-accent)]"
                                        >
                                            How to create a kubeconfig for Lens?
                                        </a>{' '}
                                        Use an Orchestration administrator identity for the simplest setup, or the least-privilege option in the guide.
                                    </span>
                                </p>
                            </div>
                        </div>
                    </fieldset>

                    <fieldset className="space-y-4">
                        <SubStepLegend number="2">Namespaces</SubStepLegend>
                        <div className="space-y-3 pl-7">
                            <div className="space-y-1.5">
                                <Label
                                    htmlFor="wizard-express-lens-namespace"
                                    help={lensNamespaceImmutable
                                        ? 'The Lens namespace is fixed once the cluster is finalized or its plan starts executing. Recreate the cluster to use a different namespace.'
                                        : 'Every namespaced Lens component for this cluster installs here. Existing components found elsewhere are skipped when they are healthy and the required version.'}
                                    required
                                >
                                    Lens namespace
                                </Label>
                                <div className="flex flex-wrap items-center gap-2">
                                    <Input
                                        id="wizard-express-lens-namespace"
                                        value={lensNamespace}
                                        aria-required="true"
                                        disabled={lensNamespaceImmutable}
                                        onChange={(event) => {
                                            setLensNamespaceTouched(true);
                                            setLensNamespace(event.target.value);
                                            setNamespaceConflict(null);
                                            if (cluster?.id && (reuseAppliedFields || reuseInspectionKeyRef.current)) {
                                                reuseInspectionKeyRef.current = null;
                                                resetReuseState(lensNamespace);
                                            }
                                        }}
                                        placeholder={cluster?.id ? defaultLensNamespace(cluster.id) : 'lens-system-<cluster id>'}
                                        error={Boolean(lensNamespaceError) && (lensNamespaceTouched || Boolean(lensNamespace))}
                                        className="min-w-[12rem] flex-1"
                                    />
                                    <Button
                                        type="button"
                                        variant="ghost"
                                        size="sm"
                                        aria-expanded={expressExtraNamespacesOpen}
                                        aria-controls="wizard-express-extra-namespaces"
                                        onClick={() => setExpressExtraNamespacesOpen((open) => !open)}
                                        className="h-[38px] shrink-0 justify-start gap-2 rounded-lg px-3 text-left text-xs font-medium text-theme-muted hover:text-theme-text"
                                    >
                                        {expressExtraNamespacesOpen
                                            ? <ChevronDown size={14} className="shrink-0" aria-hidden="true" />
                                            : <ChevronRight size={14} className="shrink-0" aria-hidden="true" />}
                                        {expressExtraNamespacesOpen
                                            ? 'Hide additional namespaces'
                                            : 'Configure additional namespaces'}
                                    </Button>
                                </div>
                                <FormError message={(lensNamespaceTouched || lensNamespace) ? lensNamespaceError : ''} />
                            </div>
                            <div className="space-y-2">
                                {!expressExtraNamespacesOpen && expressGatewayNamespaceFieldError && (
                                    <FormError message={expressGatewayNamespaceFieldError} />
                                )}
                                <div
                                    id="wizard-express-extra-namespaces"
                                    hidden={!expressExtraNamespacesOpen}
                                    className="grid grid-cols-1 gap-3 md:grid-cols-2"
                                >
                                    <div>
                                        <Label
                                            htmlFor="wizard-express-gateway-namespace"
                                            help={lensNamespaceImmutable
                                                ? 'The Gateway namespace is fixed once the cluster is finalized or its plan starts executing. Recreate the cluster to use a different namespace.'
                                                : 'Leave empty to use the Lens namespace. The shared Gateway, Inference Payload Processor and model-service routes install in this namespace. An existing namespace can be reused.'}
                                        >
                                            Gateway namespace
                                        </Label>
                                        <Input
                                            id="wizard-express-gateway-namespace"
                                            value={gatewayNamespace}
                                            disabled={lensNamespaceImmutable}
                                            onChange={handleGatewayNamespaceChange}
                                            placeholder={`Same as Lens namespace (${lensNamespace})`}
                                            error={Boolean(expressGatewayNamespaceDisplayError) && (gatewayNamespaceTouched || Boolean(gatewayNamespace))}
                                            aria-invalid={Boolean(expressGatewayNamespaceDisplayError) && (gatewayNamespaceTouched || Boolean(gatewayNamespace)) ? 'true' : undefined}
                                        />
                                        <FormError message={(gatewayNamespaceTouched || gatewayNamespace) ? expressGatewayNamespaceDisplayError : ''} />
                                    </div>
                                    <div>
                                        <Label
                                            htmlFor="wizard-express-monitoring-namespace"
                                            help="Leave empty to use the Lens namespace. Enter an existing platform monitoring namespace to reuse its healthy Prometheus stack."
                                        >
                                            Monitoring namespace
                                        </Label>
                                        <Input
                                            id="wizard-express-monitoring-namespace"
                                            value={monitoringNamespace}
                                            disabled={lensNamespaceImmutable}
                                            list={reuse.monitoringCandidates.length > 0 ? 'wizard-express-monitoring-namespaces' : undefined}
                                            onChange={(event) => {
                                                setMonitoringNamespaceEdited(true);
                                                setReuseScopeOverrides((current) => (current.monitoring ? current : { ...current, monitoring: true }));
                                                setMonitoringNamespace(event.target.value);
                                            }}
                                            placeholder={`Same as Lens namespace (${lensNamespace})`}
                                            error={Boolean(monitoringNamespaceValidationError(monitoringNamespace))}
                                        />
                                        {reuse.monitoringCandidates.length > 0 && (
                                            <datalist id="wizard-express-monitoring-namespaces">
                                                {reuse.monitoringCandidates.map((candidate) => (
                                                    <option key={candidate.namespace} value={candidate.namespace}>
                                                        {candidate.name || candidate.namespace}
                                                    </option>
                                                ))}
                                            </datalist>
                                        )}
                                        <FormError message={monitoringNamespaceValidationError(monitoringNamespace)} />
                                    </div>
                                    <div>
                                        <Label
                                            htmlFor="wizard-express-grafana-namespace"
                                            help="Leave empty to use the Lens namespace. Point it at an existing Grafana namespace to reuse it; Lens dashboards use its sidecar label."
                                        >
                                            Grafana namespace
                                        </Label>
                                        <Input
                                            id="wizard-express-grafana-namespace"
                                            value={grafanaNamespace}
                                            disabled={lensNamespaceImmutable}
                                            onChange={(event) => {
                                                setGrafanaNamespaceEdited(true);
                                                setReuseScopeOverrides((current) => (current.monitoring ? current : { ...current, monitoring: true }));
                                                setGrafanaNamespace(event.target.value);
                                            }}
                                            placeholder={`Same as Lens namespace (${lensNamespace})`}
                                            error={Boolean(monitoringNamespaceValidationError(grafanaNamespace))}
                                        />
                                        <FormError message={monitoringNamespaceValidationError(grafanaNamespace)} />
                                    </div>
                                </div>
                            </div>
                        </div>
                        {reuse.monitoring && (
                            <div className="pl-7">
                                <ReuseSummary>
                                    {reuse.monitoring.grafanaReused
                                        ? `Prometheus in ${reuse.monitoring.namespace}; Grafana in ${reuse.monitoring.grafanaNamespace}. Existing stacks are never deleted.`
                                        : `Prometheus in ${reuse.monitoring.namespace} is reused; Lens installs Grafana in ${reuse.monitoring.grafanaNamespace}.`}
                                </ReuseSummary>
                            </div>
                        )}
                        <div className="pl-7">
                            <FormError message={monitoringError} />
                        </div>
                    </fieldset>

                    <fieldset className="space-y-4">
                        <SubStepLegend number="3">Hugging Face token</SubStepLegend>
                        <div className="space-y-3 pl-7">
                            <div>
                                <div className="mb-1.5 flex flex-wrap items-center gap-2">
                                    <Label
                                        htmlFor="wizard-express-hf-token"
                                        className="mb-0"
                                        required={!hfTokenSaved && !hfTokenExternal}
                                        help={expressHfTokenHelp}
                                    >
                                        HuggingFace token
                                    </Label>
                                    {hfTokenSaved && <Badge tone="success" size="xs">Saved for this draft</Badge>}
                                    {hfTokenExternal && <Badge tone="info" size="xs">Existing secret reused</Badge>}
                                </div>
                                {hfTokenExternal && hfSecretSummary && !hfTokenManual ? (
                                    <div className="flex flex-wrap items-center gap-2">
                                        <div className="min-w-0 flex-1">
                                            <ReuseSummary>
                                                {`Existing HF token secret ${hfSecretSummary.namespace}/${hfSecretSummary.name}`}
                                            </ReuseSummary>
                                        </div>
                                        <Button
                                            type="button"
                                            variant="outline"
                                            size="sm"
                                            onClick={() => {
                                                setHfTokenExternalReuse(false);
                                                setHfTokenManual(true);
                                                setReuseScopeOverrides((current) => ({ ...current, hfSecret: true }));
                                                setSecretName(LENS_HF_SECRET_NAME);
                                                setSecretNamespace('');
                                                setSecretNamespaceMode('');
                                            }}
                                        >
                                            Change
                                        </Button>
                                    </div>
                                ) : (
                                    <>
                                        <Input
                                            id="wizard-express-hf-token"
                                            ref={expressHfTokenInputRef}
                                            type="password"
                                            autoComplete="new-password"
                                            value={hfToken}
                                            onChange={(event) => {
                                                setHfTokenManual(true);
                                                setHfToken(event.target.value);
                                                setExpressHfTokenAttempted(false);
                                            }}
                                            error={expressHfTokenError}
                                            aria-invalid={expressHfTokenError ? 'true' : undefined}
                                            placeholder={
                                                hfTokenSaved
                                                    ? 'Leave empty to keep the saved token, or enter a new one to replace'
                                                    : hfTokenExternal
                                                        ? 'Optional: an existing external Secret is reused'
                                                        : 'hf_...'
                                            }
                                        />
                                        {expressHfTokenError && (
                                            <FormError message="Enter a Hugging Face token." />
                                        )}
                                    </>
                                )}
                            </div>
                        </div>
                    </fieldset>

                    <fieldset className="space-y-4">
                        <SubStepLegend number="4">Accelerator</SubStepLegend>
                        <div className="space-y-4 pl-7">
                            {hardwareProfilesStatus === 'loading' && (
                                <p role="status" className="flex items-center gap-2 text-xs text-theme-muted">
                                    <Spinner size="xs" /> Loading accelerator profiles…
                                </p>
                            )}
                            {hardwareProfilesStatus === 'error' && (
                                <div role="alert" className="flex flex-wrap items-start gap-2 rounded-lg border border-rose-500/30 bg-rose-500/10 p-3 text-xs text-rose-700 dark:text-rose-200">
                                    <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0" aria-hidden="true" />
                                    <span className="min-w-0 flex-1">{hardwareProfilesError || 'Could not load accelerator profiles'}</span>
                                    <Button
                                        type="button"
                                        variant="outline"
                                        size="sm"
                                        onClick={() => setHardwareProfilesAttempt((current) => current + 1)}
                                    >
                                        Retry
                                    </Button>
                                </div>
                            )}
                            {hardwareProfilesStatus === 'ready' && (
                                reuse.accelerators && !reuseScopeOverrides.accelerators ? (
                                    <div className="flex flex-wrap items-center gap-2">
                                        <div className="min-w-0 flex-1">
                                            <ReuseSummary>
                                                {`${reuse.accelerators.items
                                                    .map((entry) => {
                                                        const vendor = acceleratorVendors.find((item) => item.id === entry.vendor);
                                                        return `${vendor?.label || entry.vendor} (${ACCESS_MODE_SHORT[entry.mode] || entry.mode})`;
                                                    })
                                                    .join(', ')} in ${reuse.accelerators.namespace}`}
                                            </ReuseSummary>
                                        </div>
                                        <Button
                                            type="button"
                                            variant="outline"
                                            size="sm"
                                            onClick={() => {
                                                setReuseScopeOverrides((current) => ({ ...current, accelerators: true }));
                                                acceleratorSelectionTouchedRef.current = true;
                                                applyAcceleratorSource('user');
                                                setSelectedAccelerators(
                                                    defaultSelectedAccelerators(acceleratorVendors, accessModesForVendor),
                                                );
                                            }}
                                        >
                                            Change
                                        </Button>
                                    </div>
                                ) : (
                                    <div className="space-y-4">
                                        <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
                                            <div>
                                                <Label htmlFor="wizard-express-accelerator-vendor">Accelerator</Label>
                                                <Select
                                                    id="wizard-express-accelerator-vendor"
                                                    value={expressAcceleratorVendorId}
                                                    icon={expressAcceleratorVendorId
                                                        ? (props) => (
                                                            <AcceleratorVendorSelectIcon
                                                                vendorId={expressAcceleratorVendorId}
                                                                {...props}
                                                            />
                                                        )
                                                        : undefined}
                                                    onChange={(event) => {
                                                        acceleratorSelectionTouchedRef.current = true;
                                                        applyAcceleratorSource('user');
                                                        const vendorId = event.target.value;
                                                        const modes = vendorId
                                                            ? accessModesForVendor(acceleratorVendors, vendorId)
                                                            : [];
                                                        const firstMode = modes[0] || '';
                                                        setSelectedAccelerators(
                                                            vendorId && firstMode
                                                                ? { [vendorId]: [firstMode] }
                                                                : {},
                                                        );
                                                    }}
                                                >
                                                    {!expressAcceleratorVendorId && (
                                                        <option value="" disabled>Select an accelerator</option>
                                                    )}
                                                    {acceleratorVendors.map((vendor) => (
                                                        <option
                                                            key={vendor.id}
                                                            value={vendor.id}
                                                            disabled={vendor.disabled}
                                                        >
                                                            {vendor.label}{vendor.disabled ? ' (Coming soon)' : ''}
                                                        </option>
                                                    ))}
                                                </Select>
                                            </div>
                                            <div>
                                                <Label htmlFor="wizard-express-accelerator-mode">Device plugin</Label>
                                                <Select
                                                    id="wizard-express-accelerator-mode"
                                                    value={expressAcceleratorMode}
                                                    icon={expressAcceleratorVendorId
                                                        ? (props) => (
                                                            <AcceleratorVendorSelectIcon
                                                                vendorId={expressAcceleratorVendorId}
                                                                {...props}
                                                            />
                                                        )
                                                        : undefined}
                                                    disabled={!expressAcceleratorVendorId || expressAcceleratorModes.length === 0}
                                                    onChange={(event) => {
                                                        acceleratorSelectionTouchedRef.current = true;
                                                        applyAcceleratorSource('user');
                                                        const mode = event.target.value;
                                                        setSelectedAccelerators(
                                                            expressAcceleratorVendorId && mode
                                                                ? { [expressAcceleratorVendorId]: [mode] }
                                                                : {},
                                                        );
                                                    }}
                                                >
                                                    {expressAcceleratorModes.map((mode) => (
                                                        <option key={mode} value={mode}>
                                                            {ACCESS_MODE_LABEL[mode] || mode}
                                                        </option>
                                                    ))}
                                                </Select>
                                            </div>
                                        </div>
                                        {selectedAcceleratorIds.length === 0 && (
                                            <FormError message="Select at least one accelerator." />
                                        )}
                                    </div>
                                )
                            )}
                        </div>
                    </fieldset>

                    <fieldset className="space-y-4">
                        <SubStepLegend number="5">Model server</SubStepLegend>
                        <div className="grid grid-cols-1 gap-3 pl-7 sm:grid-cols-3">
                            {MODEL_SERVERS.map((server) => (
                                <div key={server.id} title={server.disabled ? 'Not supported yet' : undefined}>
                                    <Radio
                                        variant="card"
                                        id={`wizard-express-model-server-${server.id}`}
                                        name="wizard-express-model-server"
                                        checked={modelServer === server.id}
                                        disabled={server.disabled}
                                        onChange={() => setModelServer(server.id)}
                                        icon={MODEL_SERVER_ICONS[server.id]}
                                        iconClassName={MODEL_SERVER_ICON_CLASS[server.id]}
                                        label={server.label}
                                    />
                                </div>
                            ))}
                        </div>
                    </fieldset>

                    <fieldset className="space-y-4">
                        <SubStepLegend number="6">Model storage</SubStepLegend>
                        <div className="space-y-4 pl-7">
                            {storageSummaryVisible && !reuseScopeOverrides.storage ? (
                                <>
                                    <div className="flex flex-wrap items-center gap-2">
                                        <div className="min-w-0 flex-1">
                                            <ReuseSummary>{storageSummaryText}</ReuseSummary>
                                        </div>
                                        <Button
                                            type="button"
                                            variant="outline"
                                            size="sm"
                                            onClick={() => {
                                                setStorageTouched(true);
                                                setReuseScopeOverrides((current) => ({ ...current, storage: true }));
                                                setStorageAdoptExisting(null);
                                                setStorageAdoptSourceUnknown(false);
                                                setStorageAdoptSourceOrigin('');
                                                setStorageAdoptSourceVerified(false);
                                                setStorageKind('local-disk');
                                                setStorageCapacity('');
                                                setStorageName('');
                                                setHostPath('');
                                                setNfsServer('');
                                                setNfsPath('');
                                                setStorageNamespace('');
                                                setStorageNamespaceMode('');
                                                setStorageVolumeId('');
                                            }}
                                        >
                                            Change
                                        </Button>
                                    </div>
                                    {storageAdoptSourceUnknown && (
                                        <div className="space-y-4">
                                            <div className="grid grid-cols-1 gap-3 md:grid-cols-2">
                                                <div>
                                                    <Label htmlFor="wizard-express-storage-kind">Type</Label>
                                                    <Select
                                                        id="wizard-express-storage-kind"
                                                        value={storageKind}
                                                        onChange={(event) => {
                                                            setStorageTouched(true);
                                                            setStorageKind(event.target.value);
                                                        }}
                                                    >
                                                        <option value="local-disk">hostPath</option>
                                                        <option value="nfs">NFS</option>
                                                    </Select>
                                                </div>
                                            </div>
                                            {storageKind === 'local-disk' && (
                                                <div>
                                                    <Label htmlFor="wizard-express-host-path" required>Host path</Label>
                                                    <Input
                                                        id="wizard-express-host-path"
                                                        value={hostPath}
                                                        onChange={(event) => {
                                                            setStorageTouched(true);
                                                            setHostPath(event.target.value.trim());
                                                        }}
                                                        placeholder="/data/model-cache"
                                                        error={Boolean(hostPath) && !hostPath.startsWith('/')}
                                                    />
                                                </div>
                                            )}
                                            {storageKind === 'nfs' && (
                                                <div className="grid grid-cols-1 gap-3 md:grid-cols-2">
                                                    <div>
                                                        <Label htmlFor="wizard-express-nfs-server" required>Server</Label>
                                                        <Input
                                                            id="wizard-express-nfs-server"
                                                            value={nfsServer}
                                                            onChange={(event) => {
                                                                setStorageTouched(true);
                                                                setNfsServer(event.target.value.trim());
                                                            }}
                                                            placeholder="nfs.example.com"
                                                        />
                                                    </div>
                                                    <div>
                                                        <Label htmlFor="wizard-express-nfs-path" required>Export path</Label>
                                                        <Input
                                                            id="wizard-express-nfs-path"
                                                            value={nfsPath}
                                                            onChange={(event) => {
                                                                setStorageTouched(true);
                                                                setNfsPath(event.target.value.trim());
                                                            }}
                                                            placeholder="/export/models"
                                                            error={Boolean(nfsPath) && !nfsPath.startsWith('/')}
                                                        />
                                                    </div>
                                                </div>
                                            )}
                                        </div>
                                    )}
                                </>
                            ) : (
                                <div className="space-y-4">
                                    <div className="grid grid-cols-1 gap-3 md:grid-cols-2">
                                        <div>
                                            <Label htmlFor="wizard-express-storage-kind" required>Type</Label>
                                            <Select
                                                id="wizard-express-storage-kind"
                                                value={storageKind}
                                                onChange={(event) => {
                                                    setStorageTouched(true);
                                                    setStorageKind(event.target.value);
                                                }}
                                            >
                                                <option value="local-disk">hostPath</option>
                                                <option value="nfs">NFS</option>
                                            </Select>
                                        </div>
                                        <div>
                                            <Label htmlFor="wizard-express-storage-capacity">Capacity</Label>
                                            <Input
                                                id="wizard-express-storage-capacity"
                                                value={storageCapacity}
                                                onChange={(event) => {
                                                    setStorageTouched(true);
                                                    setStorageCapacity(event.target.value.trim());
                                                }}
                                                placeholder="1Ti (default)"
                                                error={Boolean(storageCapacity) && !CAPACITY_PATTERN.test(storageCapacity.trim())}
                                            />
                                            <FormError message={Boolean(storageCapacity) && !CAPACITY_PATTERN.test(storageCapacity.trim()) ? 'Enter a valid Kubernetes quantity, for example 100Gi.' : ''} />
                                        </div>
                                    </div>
                                    {storageKind === 'local-disk' && (
                                        <div>
                                            <Label htmlFor="wizard-express-host-path" required>Host path</Label>
                                            <Input
                                                id="wizard-express-host-path"
                                                value={hostPath}
                                                onChange={(event) => {
                                                    setStorageTouched(true);
                                                    setHostPath(event.target.value.trim());
                                                }}
                                                placeholder="/data/model-cache"
                                                error={Boolean(hostPath) && !hostPath.startsWith('/')}
                                            />
                                        </div>
                                    )}
                                    {storageKind === 'nfs' && (
                                        <div className="grid grid-cols-1 gap-3 md:grid-cols-2">
                                            <div>
                                                <Label htmlFor="wizard-express-nfs-server" required>Server</Label>
                                                <Input
                                                    id="wizard-express-nfs-server"
                                                    value={nfsServer}
                                                    onChange={(event) => {
                                                        setStorageTouched(true);
                                                        setNfsServer(event.target.value.trim());
                                                    }}
                                                    placeholder="nfs.example.com"
                                                />
                                            </div>
                                            <div>
                                                <Label htmlFor="wizard-express-nfs-path" required>Export path</Label>
                                                <Input
                                                    id="wizard-express-nfs-path"
                                                    value={nfsPath}
                                                    onChange={(event) => {
                                                        setStorageTouched(true);
                                                        setNfsPath(event.target.value.trim());
                                                    }}
                                                    placeholder="/export/models"
                                                    error={Boolean(nfsPath) && !nfsPath.startsWith('/')}
                                                />
                                            </div>
                                        </div>
                                    )}
                                </div>
                            )}
                        </div>
                    </fieldset>
                </section>
            )}

            {stepId === 'basics' && (
                <section aria-label="General Settings" className="space-y-4">
                    <div
                        role="tablist"
                        aria-label="General settings"
                        className={WIZARD_TABLIST_CLASS}
                    >
                        {GENERAL_TABS.map((tab) => {
                            const selected = generalTab === tab.id;
                            const proxyWarning = tab.id === 'proxy' && proxyTabInvalid;
                            return (
                                <button
                                    key={tab.id}
                                    id={`wizard-general-tab-${tab.id}`}
                                    ref={(node) => { generalTabRefs.current[tab.id] = node; }}
                                    type="button"
                                    role="tab"
                                    tabIndex={selected ? 0 : -1}
                                    aria-selected={selected}
                                    aria-controls="wizard-general-panel"
                                    title={proxyWarning ? 'Enter at least one proxy value or choose Auto-detect' : undefined}
                                    onClick={() => setGeneralTab(tab.id)}
                                    onKeyDown={handleGeneralTabKeyDown}
                                    className={WIZARD_TAB_CLASS}
                                >
                                    {tab.label}
                                    {proxyWarning && (
                                        <span className="inline-flex items-center text-amber-600 dark:text-amber-300">
                                            <AlertTriangle size={12} aria-hidden="true" />
                                            <span className="sr-only"> (incomplete)</span>
                                        </span>
                                    )}
                                    {selected && (
                                        <span aria-hidden="true" className="absolute inset-x-0 -bottom-px h-[2px] rounded-full bg-[var(--brand-accent)]" />
                                    )}
                                </button>
                            );
                        })}
                    </div>
                    <div
                        id="wizard-general-panel"
                        role="tabpanel"
                        aria-labelledby={`wizard-general-tab-${generalTab}`}
                    >
                        {generalTab === 'general' ? (
                            <div className="space-y-4">
                                <div>
                                    <Label htmlFor="wizard-cluster-name" required>Lens cluster name</Label>
                                    <Input id="wizard-cluster-name" ref={firstFieldRef} value={name} onChange={(event) => setName(event.target.value)} autoFocus placeholder="my-cluster" aria-required="true" />
                                </div>
                                <div>
                                    <Label
                                        htmlFor="wizard-lens-namespace"
                                        help={lensNamespaceImmutable
                                            ? 'The Lens namespace is fixed once the cluster is finalized or its plan starts executing. Recreate the cluster to use a different namespace.'
                                            : 'Every namespaced Lens component for this cluster installs here. Existing components found elsewhere are skipped when they are healthy and the required version.'}
                                        required
                                    >
                                        Lens namespace
                                    </Label>
                                    <Input
                                        id="wizard-lens-namespace"
                                        value={lensNamespace}
                                        aria-required="true"
                                        disabled={lensNamespaceImmutable}
                                        onChange={(event) => {
                                            setLensNamespaceTouched(true);
                                            setLensNamespace(event.target.value);
                                            setNamespaceConflict(null);
                                        }}
                                        placeholder={cluster?.id ? defaultLensNamespace(cluster.id) : 'lens-system-<cluster id>'}
                                        error={Boolean(lensNamespaceError) && (lensNamespaceTouched || Boolean(lensNamespace))}
                                    />
                                    <FormError message={(lensNamespaceTouched || lensNamespace) ? lensNamespaceError : ''} />
                                </div>
                                <div>
                                    <Label htmlFor="wizard-cluster-description">Description</Label>
                                    <Textarea id="wizard-cluster-description" value={description} onChange={(event) => setDescription(event.target.value)} rows={3} placeholder="Optional description" />
                                </div>
                            </div>
                        ) : generalTab === 'proxy' ? (
                            <div className="space-y-4">
                                <div className="space-y-2">
                                    <div className="rounded-lg border border-theme-border bg-theme-bg/40 px-3 py-2.5">
                                        <div className="flex items-start gap-2">
                                            <input
                                                id="proxy-mode-auto"
                                                type="radio"
                                                className="mt-1"
                                                name="proxy-mode"
                                                checked={proxyMode === 'auto'}
                                                onChange={() => setProxyMode('auto')}
                                            />
                                            <span className="flex min-w-0 items-center gap-1.5">
                                                <label htmlFor="proxy-mode-auto" className="cursor-pointer text-sm font-medium text-theme-text">
                                                    Auto-detect this cluster&apos;s proxy (recommended)
                                                </label>
                                                <HelpTooltip label="Auto-detect proxy help" nonInteractive iconSize={13} align="start">
                                                    Automatic detection from the target cluster is not implemented yet; until then this
                                                    falls back to the Prism backend&apos;s own proxy environment variables (pre-wizard
                                                    behavior). Use &quot;Custom&quot; below if this cluster needs a different proxy.
                                                </HelpTooltip>
                                            </span>
                                        </div>
                                    </div>
                                    <div className="rounded-lg border border-theme-border bg-theme-bg/40 px-3 py-2.5">
                                        <label className="flex items-start gap-2">
                                            <input type="radio" className="mt-1" name="proxy-mode" checked={proxyMode === 'custom'} onChange={() => setProxyMode('custom')} />
                                            <span className="block text-sm font-medium text-theme-text">Custom proxy for this cluster</span>
                                        </label>
                                        {proxyMode === 'custom' && (
                                            <div className="mt-3 flex flex-col gap-3 pl-5">
                                                <div>
                                                    <Label htmlFor="wizard-http-proxy">HTTP_PROXY</Label>
                                                    <Input id="wizard-http-proxy" value={httpProxy} onChange={(event) => setHttpProxy(event.target.value)} placeholder="http://proxy:3128" />
                                                </div>
                                                <div>
                                                    <Label htmlFor="wizard-https-proxy">HTTPS_PROXY</Label>
                                                    <Input id="wizard-https-proxy" value={httpsProxy} onChange={(event) => setHttpsProxy(event.target.value)} placeholder="http://proxy:3128" />
                                                </div>
                                                <div>
                                                    <Label htmlFor="wizard-no-proxy">NO_PROXY</Label>
                                                    <Input id="wizard-no-proxy" value={noProxy} onChange={(event) => setNoProxy(event.target.value)} placeholder="localhost,.svc" />
                                                </div>
                                            </div>
                                        )}
                                    </div>
                                </div>
                            </div>
                        ) : (
                            <div className="space-y-4">
                                {reuse.inotify ? (
                                    <ReuseSummary>{`Node inotify limit in ${reuse.inotify.namespace}`}</ReuseSummary>
                                ) : (
                                    <div>
                                        <Label htmlFor="wizard-inotify-limit" help={'Applied to every node so a busy node does not exhaust inotify (kind defaults to 128, causing "too many open files"). 8192 is recommended.'}>Node inotify limit (fs.inotify.max_user_instances)</Label>
                                        <Input id="wizard-inotify-limit" type="number" min="1" value={inotifyMaxUserInstances}
                                            onChange={(event) => setInotifyMaxUserInstances(event.target.value)} placeholder="8192" />
                                    </div>
                                )}
                            </div>
                        )}
                    </div>
                </section>
            )}

            {stepId === 'onboard' && (
                <section aria-label="Onboard cluster">
                <div className="space-y-4">
                    <fieldset>
                        <SubStepLegend number="1">Select provider</SubStepLegend>
                        <div className="grid grid-cols-1 gap-3 pl-7 sm:grid-cols-2">
                            {ONBOARD_PROVIDERS.map((provider) => (
                                <Radio
                                    key={provider.id}
                                    variant="card"
                                    name="onboard-provider"
                                    checked={onboardProvider === provider.id}
                                    disabled={provider.disabled}
                                    onChange={() => setOnboardProvider(provider.id)}
                                    icon={ONBOARD_PROVIDER_ICONS[provider.id]}
                                    iconClassName={provider.id === 'openshift'
                                        ? 'text-red-500 dark:text-red-400'
                                        : 'text-[var(--brand-kubernetes)]'}
                                    label={provider.label}
                                    badge={provider.comingSoon
                                        ? <Badge tone="neutral" size="xs" className="shrink-0">Coming soon</Badge>
                                        : undefined}
                                />
                            ))}
                        </div>
                    </fieldset>
                    {onboardProvider === 'kubernetes' && (
                        <fieldset className="pt-2">
                            <SubStepLegend number="2">Provide Kubeconfig file</SubStepLegend>
                            <div className="space-y-4 pl-7">
                                {k8sWarning && (
                                    <p role="status" className="flex items-start gap-2 rounded-lg border border-amber-500/40 bg-amber-500/10 px-4 py-3 text-xs text-amber-700 dark:text-amber-200">
                                        <AlertTriangle size={14} className="mt-0.5 shrink-0" aria-hidden="true" />
                                        <span>{k8sWarning} The plan-scoped permission check will cover the required access.</span>
                                    </p>
                                )}
                                {k8sCheck && versionCheckBlocks(k8sCheck) && (
                                    <p role="alert" className="rounded-lg border border-rose-500/40 bg-rose-500/10 px-4 py-3 text-xs text-rose-300">
                                        {versionCheckMessage(k8sCheck)}
                                    </p>
                                )}
                                <div>
                                    {cluster ? (
                                        <div className="flex items-center gap-2 rounded-lg border border-slate-300 dark:border-slate-700 bg-white dark:bg-slate-900 px-3 py-2">
                                            <Upload size={15} className="shrink-0 text-slate-400 dark:text-slate-500" />
                                            <span className="flex-1 truncate text-sm text-theme-muted">{file?.name || 'Kubeconfig uploaded'}</span>
                                        </div>
                                    ) : (
                                        <>
                                            <div className="mb-2 flex gap-2 text-xs">
                                                <label className="flex items-center gap-1.5">
                                                    <input type="radio" name="kubeconfig-source" checked={kubeconfigSource === 'upload'} onChange={() => setKubeconfigSource('upload')} />
                                                    I already have a kubeconfig
                                                </label>
                                                <label className="flex items-center gap-1.5">
                                                    <input type="radio" name="kubeconfig-source" checked={kubeconfigSource === 'bootstrap'} onChange={() => setKubeconfigSource('bootstrap')} />
                                                    Bootstrap a new cluster via Kubespray
                                                    <Badge tone="warning" size="xs">Experimental</Badge>
                                                </label>
                                            </div>
                                            {kubeconfigSource === 'bootstrap' && !file && (
                                                <BootstrapNodesPanel
                                                    onKubeconfigReady={(kubeconfigText) => {
                                                        setFile(new File([kubeconfigText], 'bootstrapped-kubeconfig.yaml', { type: 'text/plain' }));
                                                        setKubeconfigSource('upload');
                                                    }}
                                                    onCancel={() => setKubeconfigSource('upload')}
                                                />
                                            )}
                                            {(kubeconfigSource === 'upload' || file) && (
                                                <div className="flex items-center gap-2 rounded-lg border border-slate-300 dark:border-slate-700 bg-white dark:bg-slate-900 px-3 py-2">
                                                    <Upload size={15} className="shrink-0 text-slate-400 dark:text-slate-500" />
                                                    <span className="flex-1 truncate text-sm text-theme-muted">{file ? file.name : 'Choose a kubeconfig file'}</span>
                                                    <input key={kubeconfigInputKey} type="file" onChange={(event) => { setFile(event.target.files?.[0] || null); setK8sCheck(null); setK8sWarning(''); }} className="hidden" id="wizard-kubeconfig-file" />
                                                    <label htmlFor="wizard-kubeconfig-file" className="cursor-pointer rounded-md border border-sky-500/40 px-2 py-1 text-xs font-medium text-sky-600 hover:bg-sky-500/10 dark:border-sky-400/40 dark:text-sky-400 dark:hover:bg-sky-400/10">Browse</label>
                                                </div>
                                            )}
                                        </>
                                    )}
                                    <p className="mt-2 flex items-start gap-1.5 text-[11px] leading-4 text-theme-muted">
                                        <BookOpen size={13} className="mt-0.5 shrink-0" aria-hidden="true" />
                                        <span>
                                            <a
                                                href={KUBECONFIG_GUIDE_URL}
                                                target="_blank"
                                                rel="noopener noreferrer"
                                                className="font-medium text-[var(--brand-accent)] underline-offset-2 hover:underline focus-visible:rounded focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[var(--brand-accent)]"
                                            >
                                                How to create a kubeconfig for Lens?
                                            </a>{' '}
                                            Use an Orchestration administrator identity for the simplest setup, or the least-privilege option in the guide.
                                        </span>
                                    </p>
                                </div>
                            </div>
                        </fieldset>
                    )}
                </div>
                </section>
            )}

            {stepId === 'gateway' && (
                <section aria-label="Gateway">
                    <div className="space-y-4">
                        <div>
                            <Label
                                htmlFor="wizard-gateway-namespace"
                                help={lensNamespaceImmutable
                                    ? 'The Gateway namespace is fixed once the cluster is finalized or its plan starts executing. Recreate the cluster to use a different namespace.'
                                    : 'Defaults to the Lens namespace. The shared Gateway, ext_authz, Inference Payload Processor and model-service routes install in this namespace; the Lens namespace keeps the provider, storage, monitoring and accelerators. An existing namespace can be reused.'}
                            >
                                Gateway namespace
                            </Label>
                            <Input
                                id="wizard-gateway-namespace"
                                value={gatewayNamespace}
                                disabled={lensNamespaceImmutable}
                                onChange={handleGatewayNamespaceChange}
                                placeholder={`Same as Lens namespace (${lensNamespace})`}
                                error={Boolean(gatewayNamespaceDisplayError) && (gatewayNamespaceTouched || Boolean(gatewayNamespace))}
                                aria-invalid={Boolean(gatewayNamespaceDisplayError) && (gatewayNamespaceTouched || Boolean(gatewayNamespace)) ? 'true' : undefined}
                            />
                            <FormError message={(gatewayNamespaceTouched || gatewayNamespace) ? gatewayNamespaceDisplayError : ''} />
                        </div>
                        {!reuse.gateway && gatewayWarnings.length > 0 && (
                            <div role="status" className="space-y-1 rounded-lg border border-amber-500/30 bg-amber-500/10 px-3 py-2 text-xs text-amber-700 dark:text-amber-200">
                                {gatewayWarnings.map((warning) => (
                                    <p key={warning} className="flex items-start gap-2">
                                        <AlertTriangle size={13} className="mt-0.5 shrink-0" aria-hidden="true" />
                                        <span className="min-w-0 flex-1">{warning}</span>
                                    </p>
                                ))}
                            </div>
                        )}
                        <fieldset>
                            <SubStepLegend number="1">
                                <span className="flex items-center gap-1.5">
                                    Select provider
                                    <HelpTooltip label="Provider help" iconSize={13} align="start">
                                        Installed once for the cluster during Execute. Deployments share this Gateway and
                                        keep their own InferencePool + EPP; each model service publishes an HTTPRoute/IPP
                                        against it.
                                    </HelpTooltip>
                                </span>
                            </SubStepLegend>
                            {reuse.gateway ? (
                                <div className="pl-7">
                                    <ReuseSummary>
                                        {`${GATEWAY_PROVIDER_LABEL[reuse.gateway.provider] || reuse.gateway.provider} gateway`
                                            + `${reuse.gateway.name ? ` ${reuse.gateway.name}` : ''} in ${reuse.gateway.namespace}`}
                                    </ReuseSummary>
                                </div>
                            ) : (
                                <div className="grid grid-cols-1 gap-3 pl-7 sm:grid-cols-2">
                                    {GATEWAY_PROVIDERS.map((provider) => (
                                        <div key={provider.id} title={provider.disabled ? 'Not supported yet' : undefined}>
                                            <Radio
                                                variant="card"
                                                name="wizard-gateway-provider"
                                                checked={gatewayProvider === provider.id}
                                                disabled={provider.disabled}
                                                onChange={() => setGatewayProvider(provider.id)}
                                                icon={GATEWAY_PROVIDER_ICONS[provider.id]}
                                                iconClassName={GATEWAY_PROVIDER_ICON_CLASS[provider.id]}
                                                label={provider.label}
                                            />
                                        </div>
                                    ))}
                                </div>
                            )}
                        </fieldset>
                        <div>
                            <h4 className="mb-2">
                                <Button
                                    type="button"
                                    variant="ghost"
                                    size="sm"
                                    aria-expanded={gatewayCustomizeOpen}
                                    aria-controls="wizard-gateway-customize-panel"
                                    onClick={() => setGatewayCustomizeOpen((open) => !open)}
                                    className="h-auto w-full justify-start gap-2 rounded-md px-0 py-0 text-left whitespace-normal"
                                >
                                    <SubStepNumber number="2" />
                                    <span className="flex-1 text-base font-semibold leading-6 text-theme-text">
                                        Customize gateway <span className="font-normal text-theme-muted">(optional)</span>
                                    </span>
                                    {!gatewayCustomizeOpen && gatewayAuthzRequired && !gatewayAuthzHost.trim() && (
                                        <span className="flex items-center gap-1 text-xs font-medium text-amber-700 dark:text-amber-300">
                                            <AlertTriangle size={13} aria-hidden="true" />
                                            Lens address required
                                        </span>
                                    )}
                                    {gatewayCustomizeOpen
                                        ? <ChevronDown size={16} className="shrink-0 text-theme-muted" aria-hidden="true" />
                                        : <ChevronRight size={16} className="shrink-0 text-theme-muted" aria-hidden="true" />}
                                </Button>
                            </h4>
                            <div
                                id="wizard-gateway-customize-panel"
                                hidden={!gatewayCustomizeOpen}
                                className="space-y-4 pl-7"
                            >
                                {!reuse.gateway && (
                                    <>
                                        {reuse.gatewayCandidates.length > 1 && (
                                            <div>
                                                <Label htmlFor="wizard-gateway-candidate" help="Pick which existing Gateway in this namespace to reuse.">Existing Gateway</Label>
                                                <Select
                                                    id="wizard-gateway-candidate"
                                                    value={gatewayName}
                                                    onChange={(event) => {
                                                        const candidate = reuse.gatewayCandidates.find((entry) => entry.name === event.target.value);
                                                        if (!candidate) return;
                                                        setGatewayName(candidate.name);
                                                        setGatewayClassName(candidate.gatewayClassName);
                                                        if (candidate.provider) setGatewayProvider(candidate.provider);
                                                    }}
                                                >
                                                    {reuse.gatewayCandidates.map((candidate) => (
                                                        <option key={`${candidate.namespace}/${candidate.name}`} value={candidate.name}>
                                                            {`${candidate.name} · ${candidate.provider || 'unknown provider'}${candidate.gatewayClassName ? ` · ${candidate.gatewayClassName}` : ''}${candidate.healthy ? '' : ' · unhealthy'}`}
                                                        </option>
                                                    ))}
                                                </Select>
                                            </div>
                                        )}
                                        {reuse.gatewayCandidates.length <= 1 && (
                                            <div>
                                                <Label htmlFor="wizard-gateway-name" help={`Name for the shared Gateway created in this cluster. Leave empty to use the default ${GATEWAY_DEFAULTS.name}.`}>Gateway name</Label>
                                                <Input id="wizard-gateway-name" value={gatewayName}
                                                    onChange={(event) => setGatewayName(event.target.value)}
                                                    placeholder={GATEWAY_DEFAULTS.name} />
                                            </div>
                                        )}
                                        <div>
                                            <Label htmlFor="wizard-gateway-public-url" help="External host/IP clients use to reach the Gateway. Leave empty and Lens derives it from the cluster node and exposed port.">Gateway host/IP</Label>
                                            <Input id="wizard-gateway-public-url" value={gatewayPublicUrl}
                                                onChange={(event) => setGatewayPublicUrl(event.target.value)}
                                                placeholder="e.g. 10.112.229.74" />
                                        </div>
                                        <div>
                                            <Label htmlFor="wizard-gateway-port" help={'NodePort exposing the shared Gateway. Leave empty and the cluster picks one; clients reach it at http://<node-ip>:<port>/v1.'}>Gateway port</Label>
                                            <Input id="wizard-gateway-port" type="number" min="30000" max="32767" value={gatewayPort}
                                                onChange={(event) => setGatewayPort(event.target.value)} placeholder="Optional, e.g. 30080" />
                                        </div>
                                    </>
                                )}
                                {reuse.authz ? (
                                    <ReuseSummary>
                                        {`Gateway ext_authz${reuse.authz.host ? ` at ${reuse.authz.host}` : ''} in ${reuse.authz.namespace}`}
                                    </ReuseSummary>
                                ) : (
                                    <div>
                                        <Label
                                            htmlFor="wizard-gateway-authz-host"
                                            required={gatewayAuthzRequired}
                                            help={
                                                gatewayProvider === 'gke'
                                                    ? 'GKE Gateway has no Lens address hook, so callers are not checked.'
                                                    : (typeof reuseInspection?.gatewayExists === 'boolean'
                                                        ? reuseInspection.gatewayExists
                                                        : reuseInspection?.exists)
                                                        ? (reuseInspection?.suggestions?.gateway?.authzPresent === true
                                                            ? 'This namespace already enforces ext_authz through its lens-authz Service; the address is kept so Lens can skip the install.'
                                                            : reuseInspection?.suggestions?.gateway?.authzPresent === false
                                                                ? 'This namespace has no Gateway ext_authz. Leave empty to mirror it; entering an address opts in to the administrator-only ext_authz install.'
                                                                : 'The kubeconfig cannot verify whether this namespace has Gateway ext_authz; the current address is kept.')
                                                        : 'The host or IP this cluster uses to reach Lens (Lens adds its own port). Auto-filled; leave empty and Lens fills it in.'
                                            }
                                        >
                                            Lens address
                                        </Label>
                                        <Input id="wizard-gateway-authz-host" list="wizard-lens-hosts" value={gatewayAuthzHost}
                                            onChange={(event) => setGatewayAuthzHost(event.target.value)}
                                            placeholder="Pick one or type a host/IP" disabled={gatewayProvider === 'gke'}
                                            aria-required={gatewayAuthzRequired ? 'true' : undefined} />
                                        <datalist id="wizard-lens-hosts">
                                            {lensHosts.map((host) => <option key={host} value={host} />)}
                                        </datalist>
                                    </div>
                                )}
                            </div>
                        </div>
                    </div>
                </section>
            )}

            {stepId === 'versions' && (
                <section aria-label="llm-d stack">
                <div className="space-y-4">
                    <fieldset>
                        <SubStepLegend number="1">Select model server</SubStepLegend>
                        <div className="grid grid-cols-1 gap-3 pl-7 sm:grid-cols-3">
                            {MODEL_SERVERS.map((server) => (
                                <div key={server.id} title={server.disabled ? 'Not supported yet' : undefined}>
                                    <Radio
                                        variant="card"
                                        id={`wizard-model-server-${server.id}`}
                                        name="wizard-model-server"
                                        checked={modelServer === server.id}
                                        disabled={server.disabled}
                                        onChange={() => setModelServer(server.id)}
                                        icon={MODEL_SERVER_ICONS[server.id]}
                                        iconClassName={MODEL_SERVER_ICON_CLASS[server.id]}
                                        label={server.label}
                                    />
                                </div>
                            ))}
                        </div>
                    </fieldset>
                    <fieldset className="pt-2">
                        <SubStepLegend number="2">
                            <span className="flex items-center gap-1.5">
                                Confirm llm-d stack
                                <HelpTooltip label="Confirm llm-d stack help" iconSize={13} align="start">
                                    Versions are fixed by this Lens release. Automatic scaling support (KEDA) is always
                                    arranged: Lens reuses a healthy existing installation or installs one, with no
                                    separate choice.
                                </HelpTooltip>
                            </span>
                        </SubStepLegend>
                        <div className="space-y-4 pl-7">
                    <div className="rounded-lg border border-slate-700/70 bg-slate-800/40 px-4 py-3">
                    {(() => {
                        const providerKeys = { istio: 'istio', 'envoy-ai-gateway': 'envoy_ai_gateway', agentgateway: 'agentgateway' };
                        const providerLabels = { istio: 'Istio', 'envoy-ai-gateway': 'Envoy AI Gateway', agentgateway: 'agentgateway', gke: 'GKE Gateway' };
                        const providerLabel = providerLabels[gatewayProvider] || gatewayProvider;
                        const providerVersion = providerKeys[gatewayProvider] ? stackVersions?.gateway_providers?.[providerKeys[gatewayProvider]] : null;
                        // Only show the model-server image for the accelerators the user selected in
                        // the previous step (derived from hardware profiles). Group shared defaults
                        // so one image is listed once.
                        const selectedDefaultImageRows = selectedAcceleratorIds.reduce((rows, vendorId) => {
                            const vendor = acceleratorVendors.find((entry) => entry.id === vendorId);
                            const key = String(vendorId).toLowerCase();
                            const value = modelServerImages[key] || modelServerImages[vendorId];
                            if (!value) return rows;
                            const label = vendor?.label || vendorId;
                            const existing = rows.find((row) => row.value === value);
                            if (existing) existing.labels.push(label);
                            else rows.push({ value, labels: [label] });
                            return rows;
                        }, []);
                        const reusedStates = new Set(['skipped-existing', 'running', 'installed']);
                        const reusedComponentState = (key) => (
                            (reuseInspection?.components || []).find((component) => component.key === key)?.state
                        );
                        const reuseLabel = (choice, key) => {
                            if (choice === null) return 'Unverified';
                            return reusedStates.has(reusedComponentState(key)) ? 'Reused' : 'Not installed';
                        };
                        const reuseExtras = reuseInspection?.exists
                            ? {
                                authz: reuseLabel(reuseInspection?.suggestions?.gateway?.authzPresent, 'gateway.authz'),
                                prepull: reuseLabel(reuseInspection?.suggestions?.imagePrepullEnabled, 'images.prepull'),
                            }
                            : null;
                        const stackInspection = (reuseInspection?.components || []).length
                            ? reuseInspection
                            : (stackComponentReport ? { components: stackComponentReport } : reuseInspection);
                        const bundleForRow = (row) => {
                            if (!row.crd) return null;
                            const components = reuseInspection?.components || [];
                            const preferred = row.reuseKey
                                ? components.find((component) => component?.key === row.reuseKey)
                                : null;
                            const ordered = [preferred, ...components.filter((component) => component !== preferred)];
                            for (const component of ordered) {
                                const bundle = component?.metadata?.bundles?.[row.crd];
                                if (bundle) return bundle;
                            }
                            return null;
                        };
                        const normalizeVersion = (value) => String(value || '').trim().replace(/^[vV]/, '');
                        const installedSuffix = (row) => {
                            const installed = bundleForRow(row)?.version;
                            if (!installed) return '';
                            if (normalizeVersion(installed) === normalizeVersion(row.value)) return '';
                            return ` · installed ${installed}`;
                        };
                        const selectedDefaultImages = selectedDefaultImageRows.map((row) => row.value);
                        const allDefaultImages = Object.values(modelServerImages).filter(Boolean);
                        const vllmDefaultImage = selectedDefaultImages[0] || allDefaultImages[0] || '';
                        const vllmPlaceholder = vllmDefaultImage || 'Hardware profile default (e.g. registry.example.com/vllm:tag)';
                        const vllmImageError = vllmImageValidationError(wizardState);
                        const customVllmImage = vllmImage.trim();
                        const isCustomVllmImage = Boolean(customVllmImage);
                        const groups = [
                            {
                                title: 'llm-d ecosystem',
                                rows: [
                                    {
                                        label: 'llm-d',
                                        value: stackVersions?.llm_d,
                                        download: 'llmD',
                                        help: 'Clicking Next downloads this source to the Lens host so it is ready for later steps.',
                                    },
                                    {
                                        label: 'llm-d-router (chart / EPP / P/D sidecar)',
                                        value: stackVersions?.llm_d_router,
                                        deploymentScoped: true,
                                        help: 'The chart, EPP and P/D sidecar are deployed with each model service; cluster setup installs the Router CRDs and pre-pulls the router images',
                                    },
                                    {
                                        label: 'llm-d-benchmark',
                                        value: stackVersions?.llm_d_lensmark,
                                        download: 'llmDBenchmark',
                                        help: 'Clicking Next downloads this source to the Lens host so it is ready for later steps.',
                                    },
                                    {
                                        label: 'Inference Payload Processor',
                                        value: stackVersions?.llm_d_inference_payload_processor,
                                        componentKey: 'ipp',
                                        reuseKey: 'ipp',
                                        help: 'Lens installs the Inference Payload Processor in the Lens namespace during Execute; a healthy copy at the pinned version is reused.',
                                    },
                                ],
                            },
                            {
                                title: 'Cluster prerequisites',
                                help: 'Missing Gateway CRDs, LeaderWorkerSet controller and image pre-pull are installed during Execute, after the permission check.',
                                rows: [
                                    { label: 'Kubernetes Gateway API', value: stackVersions?.k8s_gateway_api, crd: 'gateway_api', reuseKey: 'gateway.crds' },
                                    { label: 'Gateway API Inference Extension', value: stackVersions?.k8s_gateway_api_inference_extension, crd: 'gateway_api_inference_extension', reuseKey: 'stack.crds' },
                                    { label: 'llm-d Router CRDs', value: stackVersions?.llm_d_router, crd: 'llm_d_router', reuseKey: 'stack.crds' },
                                    {
                                        label: 'LeaderWorkerSet (LWS) controller',
                                        value: stackVersions?.k8s_lws,
                                        lws: true,
                                        reuseKey: 'lws',
                                        help: 'Lens installs the Kubernetes SIGs LeaderWorkerSet controller in the Lens namespace during Execute. It provides the DisaggregatedSet API used by llm-d P/D deployments; a legacy installation in lws-system is upgraded in place.',
                                    },
                                    ...(reuseExtras
                                        ? [{
                                            label: 'Image pre-pull (lens-image-puller)',
                                            value: reuseExtras.prepull,
                                            reuseKey: 'images.prepull',
                                        }]
                                        : []),
                                ],
                            },
                            {
                                title: 'Gateway',
                                rows: [
                                    { label: `Provider — ${providerLabel}`, value: providerVersion, reuseKey: `gateway:${gatewayProvider}` },
                                    ...(reuseExtras
                                        ? [{
                                            label: 'Gateway ext_authz',
                                            value: reuseExtras.authz,
                                            reuseKey: 'gateway.authz',
                                        }]
                                        : []),
                                ],
                            },
                            {
                                title: 'Model server images (hardware profile defaults)',
                                editableRuntimeImage: true,
                                rows: [],
                            },
                        ];
                        return (
                            <div className="divide-y divide-theme-border">
                                {groups.map((group) => (
                                    <section key={group.title} className="py-3 first:pt-0 last:pb-0">
                                        <SectionLabel tone="blue" uppercase={false} className="text-[11px] font-semibold">
                                            <span className="inline-flex items-center gap-1.5">
                                                {group.title}
                                                {group.help && (
                                                    <HelpTooltip label={`${group.title} help`} iconSize={12} align="start">
                                                        {group.help}
                                                    </HelpTooltip>
                                                )}
                                            </span>
                                        </SectionLabel>
                                        <dl className="space-y-2 text-xs">
                                            {group.rows.map((row) => {
                                                const rowStatus = resolveStackRowStatus(row, {
                                                    versionsDownloading,
                                                    versionsDownloadStatus,
                                                    crdStatus,
                                                    lwsStatus,
                                                    inspection: stackInspection,
                                                });
                                                const reusedLabel = row.reuseKey
                                                    ? reuseComponentLabel(stackInspection, row.reuseKey, { bundle: row.crd })
                                                    : null;
                                                const rowStatusWins = rowStatus
                                                    && ['failed', 'unverified', 'to_be_upgraded'].includes(rowStatus.state);
                                                return (
                                                    <div key={row.label} className="flex gap-3">
                                                        <dt className="flex w-72 shrink-0 items-center gap-1.5 text-theme-muted">
                                                            <span>{row.label}</span>
                                                            {row.help && (
                                                                <HelpTooltip
                                                                    label={`${row.label} help`}
                                                                    className="relative shrink-0"
                                                                    iconSize={12}
                                                                    tooltipClassName="left-0 top-full w-72 pt-1"
                                                                >
                                                                    {row.help}
                                                                </HelpTooltip>
                                                            )}
                                                        </dt>
                                                        <dd className="flex min-w-0 flex-1 items-center gap-2 text-theme-text">
                                                            <span className="min-w-0 flex-1 break-words">{row.value || '—'}{row.crd ? installedSuffix(row) : ''}</span>
                                                            {rowStatus?.errorMessage && (
                                                                <span
                                                                    className="max-w-[40ch] truncate text-[10px] text-red-700 dark:text-red-300"
                                                                    title={rowStatus.errorMessage}
                                                                >
                                                                    {rowStatus.errorMessage}
                                                                </span>
                                                            )}
                                                            {reusedLabel && !rowStatusWins ? (
                                                                <Badge tone="success" size="xs" className="min-w-[11rem] shrink-0 justify-center" title={reusedLabel}>
                                                                    {/* Keep the pill the same width for every row: the verification date is
                                                                        evidence, not a status, so it lives in the hover title instead. */}
                                                                    {reusedLabel.split(' (')[0]}
                                                                </Badge>
                                                            ) : rowStatus && (
                                                                <Badge
                                                                    tone={rowStatus.tone}
                                                                    size="xs"
                                                                    className="min-w-[11rem] shrink-0 justify-center"
                                                                    title={rowStatus.tooltip || undefined}
                                                                >
                                                                    {rowStatus.state === 'ready' ? (
                                                                        <Check size={11} aria-hidden="true" />
                                                                    ) : rowStatus.state === 'failed' ? (
                                                                        <AlertTriangle size={11} aria-hidden="true" />
                                                                    ) : rowStatus.spinning ? (
                                                                        <Spinner size="xs" className="text-current dark:text-current" />
                                                                    ) : rowStatus.state === 'to_be_installed' ? (
                                                                        <Download size={11} aria-hidden="true" />
                                                                    ) : null}
                                                                    <span>{rowStatus.label}</span>
                                                                </Badge>
                                                            )}
                                                        </dd>
                                                    </div>
                                                );
                                            })}
                                            {group.editableRuntimeImage && (
                                                <div className={cn('flex gap-3', vllmImageEditing && 'items-start')}>
                                                    <dt className={cn('flex w-72 shrink-0 items-center gap-1.5 text-theme-muted', vllmImageEditing && 'pt-2')}>
                                                        <span>vLLM runtime image</span>
                                                        <HelpTooltip
                                                            label="vLLM runtime image help"
                                                            className="relative shrink-0"
                                                            iconSize={12}
                                                            tooltipClassName="left-0 top-full w-72 pt-1"
                                                        >
                                                            Leave empty to use the hardware profile default. When set, Execute pre-pulls this image onto worker nodes and it becomes this cluster's default vLLM image for deployments and evaluations unless overridden per deployment.
                                                        </HelpTooltip>
                                                    </dt>
                                                    <dd className="min-w-0 flex-1 text-theme-text">
                                                        <div className="space-y-2">
                                                            {vllmImageEditing ? (
                                                                <>
                                                                    <Input
                                                                        id="wizard-vllm-image"
                                                                        aria-label="vLLM runtime image"
                                                                        aria-invalid={Boolean(vllmImageError) || undefined}
                                                                        value={vllmImage}
                                                                        onChange={(event) => setVllmImage(event.target.value)}
                                                                        placeholder={vllmPlaceholder}
                                                                        error={Boolean(vllmImageError)}
                                                                        disabled={busy}
                                                                        autoFocus
                                                                    />
                                                                    <div className="flex flex-wrap items-center gap-2">
                                                                        {Boolean(vllmImage) && (
                                                                            <Button
                                                                                type="button"
                                                                                variant="ghost"
                                                                                size="xs"
                                                                                onClick={() => setVllmImage('')}
                                                                                disabled={busy}
                                                                            >
                                                                                Reset to default
                                                                            </Button>
                                                                        )}
                                                                        <Button
                                                                            type="button"
                                                                            variant="secondary"
                                                                            size="xs"
                                                                            onClick={() => setVllmImageEditing(false)}
                                                                            disabled={busy}
                                                                        >
                                                                            Done
                                                                        </Button>
                                                                    </div>
                                                                </>
                                                            ) : (
                                                                <div className="flex items-center gap-2">
                                                                    {isCustomVllmImage ? (
                                                                        <span className="min-w-0 flex-1 break-words">{customVllmImage}</span>
                                                                    ) : (
                                                                        <span className="min-w-0 flex-1 space-y-0.5">
                                                                            {selectedDefaultImageRows.length > 0 ? selectedDefaultImageRows.map((row) => (
                                                                                <span key={row.value} className="block break-words">
                                                                                    {selectedDefaultImageRows.length > 1 && (
                                                                                        <span className="text-theme-muted">{row.labels.join(', ')}: </span>
                                                                                    )}
                                                                                    {row.value}
                                                                                </span>
                                                                            )) : (
                                                                                <span className="block">Hardware profile default</span>
                                                                            )}
                                                                        </span>
                                                                    )}
                                                                    <Button
                                                                        type="button"
                                                                        variant="ghost"
                                                                        size="xs"
                                                                        className="shrink-0"
                                                                        onClick={() => setVllmImageEditing(true)}
                                                                        disabled={busy}
                                                                        aria-label="Edit vLLM runtime image"
                                                                        title="Edit vLLM runtime image"
                                                                    >
                                                                        <Pencil size={12} aria-hidden="true" />
                                                                    </Button>
                                                                </div>
                                                            )}
                                                            <FormError message={vllmImageError} />
                                                        </div>
                                                    </dd>
                                                </div>
                                            )}
                                        </dl>
                                    </section>
                                ))}
                            </div>
                        );
                    })()}
                    </div>
                        </div>
                    </fieldset>
                    <fieldset className="pt-2">
                        <SubStepLegend number="3">
                            <span className="flex items-center gap-1.5">
                                Configure observability
                                <HelpTooltip label="Configure observability help" iconSize={13} align="start">
                                    Lens reuses a healthy Prometheus/Grafana stack in the chosen namespaces; when none
                                    is present it installs Lens-managed monitoring there. Reused stacks are never
                                    deleted by Lens.
                                </HelpTooltip>
                            </span>
                        </SubStepLegend>
                        <div className="pl-7">
                            <div className="rounded-lg border border-slate-700/70 bg-slate-800/40 px-4 py-3">
                        <div className="space-y-4">
                            {reuse.monitoring ? (
                                <ReuseSummary>
                                    {reuse.monitoring.grafanaReused
                                        ? `Prometheus in ${reuse.monitoring.namespace}; Grafana in ${reuse.monitoring.grafanaNamespace}. Existing stacks are never deleted.`
                                        : `Prometheus in ${reuse.monitoring.namespace} is reused; Lens installs Grafana in ${reuse.monitoring.grafanaNamespace}.`}
                                </ReuseSummary>
                            ) : (
                                <div className="space-y-3">
                                    <div className="grid grid-cols-1 gap-3 md:grid-cols-2">
                                        <div>
                                            <Label htmlFor="wizard-monitoring-namespace" required help="Namespace of the Prometheus stack. Defaults to the Lens namespace; enter an existing platform monitoring namespace to reuse its healthy stack.">Monitoring namespace</Label>
                                            <Input
                                                id="wizard-monitoring-namespace"
                                                value={effectiveMonitoringNamespace}
                                                disabled={lensNamespaceImmutable}
                                                list={reuse.monitoringCandidates.length > 0 ? 'wizard-monitoring-namespaces' : undefined}
                                                onChange={(event) => {
                                                    setMonitoringNamespaceEdited(true);
                                                    setMonitoringNamespace(event.target.value);
                                                }}
                                                placeholder={lensNamespace || 'Monitoring namespace'}
                                                error={Boolean(monitoringNamespaceValidationError(effectiveMonitoringNamespace))}
                                            />
                                            {reuse.monitoringCandidates.length > 0 && (
                                                <datalist id="wizard-monitoring-namespaces">
                                                    {reuse.monitoringCandidates.map((candidate) => (
                                                        <option key={candidate.namespace} value={candidate.namespace}>
                                                            {candidate.name || candidate.namespace}
                                                        </option>
                                                    ))}
                                                </datalist>
                                            )}
                                            <FormError message={monitoringNamespaceValidationError(effectiveMonitoringNamespace)} />
                                        </div>
                                        <div>
                                            <Label htmlFor="wizard-grafana-namespace" required help="Namespace of Grafana. Defaults to the monitoring namespace; point it at an existing Grafana to reuse it. Lens dashboards use its sidecar label.">Grafana namespace</Label>
                                            <Input
                                                id="wizard-grafana-namespace"
                                                value={effectiveGrafanaNamespace}
                                                disabled={lensNamespaceImmutable}
                                                onChange={(event) => {
                                                    setGrafanaNamespaceEdited(true);
                                                    setGrafanaNamespace(event.target.value);
                                                }}
                                                placeholder={effectiveMonitoringNamespace || 'Grafana namespace'}
                                                error={Boolean(monitoringNamespaceValidationError(effectiveGrafanaNamespace))}
                                            />
                                            <FormError message={monitoringNamespaceValidationError(effectiveGrafanaNamespace)} />
                                        </div>
                                    </div>
                                    <div>
                                        <h4>
                                            <Button
                                                type="button"
                                                variant="ghost"
                                                size="sm"
                                                aria-expanded={monitoringCustomOpen}
                                                aria-controls="wizard-monitoring-custom-panel"
                                                onClick={() => setMonitoringCustomOpen((open) => !open)}
                                                className="h-auto w-full justify-start gap-2 rounded-md px-0 py-0 text-left whitespace-normal"
                                            >
                                                <span className="flex-1 text-sm font-semibold leading-6 text-theme-text">
                                                    Custom <span className="font-normal text-theme-muted">(optional)</span>
                                                </span>
                                                {!monitoringCustomOpen && monitoringCustomError && (
                                                    <span className="flex items-center gap-1 text-xs font-medium text-amber-700 dark:text-amber-300">
                                                        <AlertTriangle size={13} aria-hidden="true" />
                                                        Custom values need attention
                                                    </span>
                                                )}
                                                {!monitoringCustomOpen && !monitoringCustomError && (
                                                    <span className="min-w-0 truncate text-xs font-normal text-theme-muted">
                                                        {monitoringCustomSummary}
                                                    </span>
                                                )}
                                                {monitoringCustomOpen
                                                    ? <ChevronDown size={16} className="shrink-0 text-theme-muted" aria-hidden="true" />
                                                    : <ChevronRight size={16} className="shrink-0 text-theme-muted" aria-hidden="true" />}
                                            </Button>
                                        </h4>
                                        <div id="wizard-monitoring-custom-panel" hidden={!monitoringCustomOpen} className="space-y-3 pt-2">
                                            <div className="grid grid-cols-1 gap-3 md:grid-cols-2">
                                                <div>
                                                    <Label htmlFor="wizard-monitoring-host">Monitoring host / IP</Label>
                                                    <Input
                                                        id="wizard-monitoring-host"
                                                        value={monitoringHost}
                                                        onChange={(event) => setMonitoringHost(event.target.value)}
                                                        placeholder="e.g. 10.112.229.74"
                                                    />
                                                </div>
                                                <div>
                                                    <Label htmlFor="wizard-prometheus-node-port">Prometheus NodePort</Label>
                                                    <Input
                                                        id="wizard-prometheus-node-port"
                                                        type="number"
                                                        min="30000"
                                                        max="32767"
                                                        value={prometheusNodePort}
                                                        onChange={(event) => setPrometheusNodePort(event.target.value)}
                                                        placeholder="30000–32767"
                                                    />
                                                </div>
                                                <div>
                                                    <Label htmlFor="wizard-grafana-node-port">Grafana NodePort</Label>
                                                    <Input
                                                        id="wizard-grafana-node-port"
                                                        type="number"
                                                        min="30000"
                                                        max="32767"
                                                        value={grafanaNodePort}
                                                        onChange={(event) => setGrafanaNodePort(event.target.value)}
                                                        placeholder="30000–32767"
                                                    />
                                                </div>
                                            </div>
                                            <Checkbox
                                                id="wizard-install-accelerator-exporters"
                                                checked={installAcceleratorExporters}
                                                onChange={(event) => setInstallAcceleratorExporters(event.target.checked)}
                                                label="Co-install accelerator exporters for selected GPUs"
                                                className="accent-[var(--brand-accent)]"
                                            />
                                        </div>
                                    </div>
                                </div>
                            )}

                            <FormError message={monitoringError} />
                        </div>
                            </div>
                        </div>
                    </fieldset>

                    {error && (
                        <p role="alert" className="rounded-lg border border-rose-500/40 bg-rose-500/10 px-4 py-3 text-xs text-rose-300">
                            {error}
                        </p>
                    )}
                </div>
                </section>
            )}

            {stepId === 'accelerator' && (
                <section aria-label="Accelerator">
                <div className="space-y-4">
                    <fieldset>
                        <SubStepLegend number="1">Select accelerator</SubStepLegend>
                        {reuse.accelerators ? (
                            <div className="pl-7">
                                <ReuseSummary>
                                    {`${reuse.accelerators.items
                                        .map((entry) => {
                                            const vendor = acceleratorVendors.find((item) => item.id === entry.vendor);
                                            return `${vendor?.label || entry.vendor} (${ACCESS_MODE_SHORT[entry.mode] || entry.mode})`;
                                        })
                                        .join(', ')} in ${reuse.accelerators.namespace}`}
                                </ReuseSummary>
                            </div>
                        ) : (
                            <div className="grid grid-cols-1 gap-3 pl-7 sm:grid-cols-2">
                                {acceleratorVendors.map((vendor) => {
                                    const selectedModes = selectedAccelerators[vendor.id] || [];
                                    const included = selectedModes.length > 0;
                                    const modes = accessModesForVendor(acceleratorVendors, vendor.id);
                                    return (
                                        <Checkbox
                                            key={vendor.id}
                                            variant="tile"
                                            id={`wizard-accelerator-${vendor.id}`}
                                            name="wizard-accelerator-vendor"
                                            checked={included}
                                            disabled={vendor.disabled}
                                            onChange={(event) => {
                                                acceleratorSelectionTouchedRef.current = true;
                                                applyAcceleratorSource('user');
                                                setSelectedAccelerators((current) => {
                                                    const next = { ...current };
                                                    if (event.target.checked) next[vendor.id] = modes.length ? [modes[0]] : [];
                                                    else delete next[vendor.id];
                                                    return next;
                                                });
                                            }}
                                            icon={ACCELERATOR_VENDOR_ICONS[vendor.id]}
                                            iconClassName={ACCELERATOR_VENDOR_ICON_CLASS[vendor.id]}
                                            label={vendor.label}
                                            badge={vendor.disabled
                                                ? <Badge tone="neutral" size="xs" className="shrink-0">Coming soon</Badge>
                                                : undefined}
                                        />
                                    );
                                })}
                            </div>
                        )}
                    </fieldset>
                    {!reuse.accelerators && selectedAcceleratorIds.length === 0 && (
                        <FormError message="Select at least one accelerator." />
                    )}
                    {!reuse.accelerators && selectedAcceleratorIds.length > 0 && (
                        <fieldset className="pt-2">
                            <SubStepLegend number="2">Select device plugin</SubStepLegend>
                            <div className="space-y-4 pl-7">
                                {selectedAcceleratorIds.map((vendorId) => {
                                    const vendor = acceleratorVendors.find((item) => item.id === vendorId);
                                    const selectedModes = selectedAccelerators[vendorId] || [];
                                    const modes = accessModesForVendor(acceleratorVendors, vendorId);
                                    const VendorIcon = ACCELERATOR_VENDOR_ICONS[vendorId];
                                    const labelId = `wizard-accelerator-${vendorId}-modes-label`;
                                    return (
                                        <div key={vendorId} role="group" aria-labelledby={labelId} className="space-y-2">
                                            <div id={labelId} className="flex items-center gap-1.5 text-xs font-semibold text-theme-muted">
                                                {VendorIcon && (
                                                    <VendorIcon size={14} className={ACCELERATOR_VENDOR_ICON_CLASS[vendorId]} />
                                                )}
                                                <span>{vendor?.label || vendorId}</span>
                                            </div>
                                            <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
                                                {modes.map((mode) => {
                                                    const modeLabel = ACCESS_MODE_LABEL[mode] || mode;
                                                    const help = ACCELERATOR_MODE_HELP[vendorId]?.[mode]
                                                        || ACCELERATOR_MODE_HELP_DEFAULT[mode];
                                                    return (
                                                        <div key={mode}>
                                                            <Radio
                                                                variant="card"
                                                                id={`wizard-accelerator-${vendorId}-mode-${mode}`}
                                                                name={`wizard-accelerator-mode-${vendorId}`}
                                                                checked={selectedModes.includes(mode)}
                                                                onChange={() => {
                                                                    acceleratorSelectionTouchedRef.current = true;
                                                                    applyAcceleratorSource('user');
                                                                    setSelectedAccelerators((current) => ({
                                                                        ...current,
                                                                        [vendorId]: [mode],
                                                                    }));
                                                                }}
                                                                label={(
                                                                    <span className="inline-flex items-center gap-1.5">
                                                                        {ACCESS_MODE_LABEL[mode] || mode}
                                                                        {help && (
                                                                            <span
                                                                                className="inline-flex"
                                                                                onClick={(event) => {
                                                                                    if (event.target.closest('a')) return;
                                                                                    event.preventDefault();
                                                                                    event.stopPropagation();
                                                                                }}
                                                                            >
                                                                                <HelpTooltip
                                                                                    label={`${vendor?.label || vendorId} ${modeLabel} help`}
                                                                                    iconSize={13}
                                                                                    align="start"
                                                                                    tooltipClassName="w-64 max-w-[min(18rem,80vw)]"
                                                                                >
                                                                                    <span>
                                                                                        {help.text}
                                                                                        <a
                                                                                            href={help.url}
                                                                                            target="_blank"
                                                                                            rel="noopener noreferrer"
                                                                                            className="mt-1 block font-medium text-[var(--brand-accent)] underline underline-offset-2 hover:no-underline"
                                                                                        >
                                                                                            Official docs
                                                                                        </a>
                                                                                    </span>
                                                                                </HelpTooltip>
                                                                            </span>
                                                                        )}
                                                                    </span>
                                                                )}
                                                            />
                                                        </div>
                                                    );
                                                })}
                                            </div>
                                        </div>
                                    );
                                })}
                            </div>
                        </fieldset>
                    )}
                </div>
                </section>
            )}


            {stepId === 'storage' && (
                <section aria-label="Model Storage">
                <div className="space-y-4">
                    <fieldset>
                        <SubStepLegend number="1">
                            <span className="flex items-center gap-1.5">
                                Configure storage
                                <HelpTooltip label="Configure storage help" iconSize={13} align="start">
                                    Reused when the inspected namespace already has a suitable volume; otherwise created during Execute with the Model Cache purpose. Nothing is provisioned now.
                                </HelpTooltip>
                            </span>
                        </SubStepLegend>
                        <div className="space-y-4 pl-7">
                        {!reuse.storage && storagePickerVisible && (
                            <div>
                                <Label htmlFor="wizard-storage-adopt" help="Existing volumes are reused by default. Choose another or create a new one.">Existing storage volume</Label>
                                <Select
                                    id="wizard-storage-adopt"
                                    value={selectedStorageCandidate?.pvcName || ''}
                                    onChange={(event) => chooseStorageCandidate(event.target.value)}
                                >
                                    <option value="">Create a new volume</option>
                                    {reuse.storageCandidates.map((candidate) => (
                                        <option key={candidate.pvcName} value={candidate.pvcName}>
                                            {`Adopt ${candidate.storageName} · ${candidate.kind
                                                ? (STORAGE_KIND_LABEL[candidate.kind] || candidate.kind)
                                                : 'source unknown'} · ${candidate.capacity || 'size unknown'}${candidate.modelCacheSuitable ? '' : ' · unsuitable'}`}
                                        </option>
                                    ))}
                                </Select>
                            </div>
                        )}
                        {storageSummaryVisible ? (
                            <>
                                <div className="flex items-start gap-1.5">
                                    <div className="min-w-0 flex-1">
                                        <ReuseSummary>{storageSummaryText}</ReuseSummary>
                                    </div>
                                    {!storageAdoptSourceUnknown && (
                                        <HelpTooltip label="Storage source help" iconSize={13} align="end">
                                            {storageSummary.sourceVerified
                                                ? 'Retained PersistentVolume source verified; Lens only reads this claim.'
                                                : 'Prefilled from the PVC annotation; the administrator script verifies the PersistentVolume and stops on mismatch.'}
                                        </HelpTooltip>
                                    )}
                                </div>
                                {storageAdoptActive && !storageCapacityKnown && (
                                    <p className="text-[11px] text-theme-muted">
                                        {`The plan records ${storageNominalCapacity} because this claim does not report its size.`}
                                    </p>
                                )}
                                {selectedStorageCandidate?.bound === false && (
                                    <p className="text-[11px] text-amber-700 dark:text-amber-200">
                                        This claim is not Bound yet. Model Cache Pods cannot mount it until it binds.
                                    </p>
                                )}
                                {storageAdoptSourceUnknown && (
                                    <div className="space-y-4 rounded-lg border border-slate-700/70 bg-slate-800/40 px-4 py-4">
                                        <p className="text-xs text-amber-700 dark:text-amber-200">
                                            Source unreadable. Enter the existing hostPath or NFS coordinates so Model Cache Pods can mount it.
                                        </p>
                                        <div className="grid grid-cols-1 gap-3 md:grid-cols-2">
                                            <div>
                                                <Label htmlFor="wizard-storage-kind">Type</Label>
                                                <Select
                                                    id="wizard-storage-kind"
                                                    value={storageKind}
                                                    onChange={(event) => {
                                                        setStorageTouched(true);
                                                        setStorageKind(event.target.value);
                                                    }}
                                                >
                                                    <option value="local-disk">hostPath</option>
                                                    <option value="nfs">NFS</option>
                                                </Select>
                                            </div>
                                        </div>
                                        {storageKind === 'local-disk' && (
                                            <div>
                                                <Label htmlFor="wizard-host-path" required>Host path</Label>
                                                <Input
                                                    id="wizard-host-path"
                                                    value={hostPath}
                                                    onChange={(event) => {
                                                        setStorageTouched(true);
                                                        setHostPath(event.target.value.trim());
                                                    }}
                                                    placeholder="/data/model-cache"
                                                />
                                            </div>
                                        )}
                                        {storageKind === 'nfs' && (
                                            <div className="grid grid-cols-1 gap-3 md:grid-cols-2">
                                                <div>
                                                    <Label htmlFor="wizard-nfs-server" required>Server</Label>
                                                    <Input
                                                        id="wizard-nfs-server"
                                                        value={nfsServer}
                                                        onChange={(event) => {
                                                            setStorageTouched(true);
                                                            setNfsServer(event.target.value.trim());
                                                        }}
                                                        placeholder="nfs.example.com"
                                                    />
                                                </div>
                                                <div>
                                                    <Label htmlFor="wizard-nfs-path" required>Export path</Label>
                                                    <Input
                                                        id="wizard-nfs-path"
                                                        value={nfsPath}
                                                        onChange={(event) => {
                                                            setStorageTouched(true);
                                                            setNfsPath(event.target.value.trim());
                                                        }}
                                                        placeholder="/export/models"
                                                    />
                                                </div>
                                            </div>
                                        )}
                                    </div>
                                )}
                            </>
                        ) : (
                            <>
                                <div className="space-y-4 rounded-lg border border-slate-700/70 bg-slate-800/40 px-4 py-4">
                                    <div className="grid grid-cols-1 gap-3 md:grid-cols-2">
                                        <div>
                                            <Label htmlFor="wizard-storage-kind" required>Type</Label>
                                            <Select
                                                id="wizard-storage-kind"
                                                value={storageKind}
                                                onChange={(event) => {
                                                    setStorageTouched(true);
                                                    setStorageKind(event.target.value);
                                                }}
                                            >
                                                <option value="local-disk">hostPath</option>
                                                <option value="nfs">NFS</option>
                                            </Select>
                                        </div>
                                        <div>
                                            <Label htmlFor="wizard-storage-capacity" required>Capacity</Label>
                                            <Input
                                                id="wizard-storage-capacity"
                                                value={storageCapacity}
                                                onChange={(event) => {
                                                    setStorageTouched(true);
                                                    setStorageCapacity(event.target.value.trim());
                                                }}
                                                placeholder="100Gi"
                                                error={Boolean(storageCapacity) && !CAPACITY_PATTERN.test(storageCapacity.trim())}
                                            />
                                        </div>
                                    </div>
                                    <div className="grid grid-cols-1 gap-3 md:grid-cols-2">
                                        <div>
                                            <Label htmlFor="wizard-storage-name">Name</Label>
                                            <Input id="wizard-storage-name" value={storageName} onChange={(event) => setStorageName(event.target.value)} placeholder="model-cache" />
                                        </div>
                                        <div>
                                            <Label htmlFor="wizard-storage-namespace" required help="The Lens namespace, where the Model Cache home PVC and Jobs run.">PVC namespace</Label>
                                            <Input
                                                id="wizard-storage-namespace"
                                                value={lensNamespace}
                                                disabled
                                                readOnly
                                                placeholder={cluster?.id ? defaultLensNamespace(cluster.id) : 'lens-system-<cluster id>'}
                                            />
                                        </div>
                                    </div>
                                    {storageKind === 'local-disk' && (
                                        <div>
                                            <Label htmlFor="wizard-host-path" required>Host path</Label>
                                            <Input
                                                id="wizard-host-path"
                                                value={hostPath}
                                                onChange={(event) => {
                                                    setStorageTouched(true);
                                                    setHostPath(event.target.value.trim());
                                                }}
                                                placeholder="/data/model-cache"
                                            />
                                            {storageNodes.length > 0 && (
                                                <div className="mt-1.5 flex flex-wrap gap-1.5">
                                                    {storageNodes.map((node) => (
                                                        <span key={node.name} className="rounded-full border border-slate-700 px-2 py-0.5 text-[11px] text-slate-300">{node.name}</span>
                                                    ))}
                                                </div>
                                            )}
                                        </div>
                                    )}
                                    {storageKind === 'nfs' && (
                                        <div className="grid grid-cols-1 gap-3 md:grid-cols-2">
                                            <div>
                                                <Label htmlFor="wizard-nfs-server" required>Server</Label>
                                                <Input
                                                    id="wizard-nfs-server"
                                                    value={nfsServer}
                                                    onChange={(event) => {
                                                        setStorageTouched(true);
                                                        setNfsServer(event.target.value.trim());
                                                    }}
                                                    placeholder="nfs.example.com"
                                                />
                                            </div>
                                            <div>
                                                <Label htmlFor="wizard-nfs-path" required>Export path</Label>
                                                <Input
                                                    id="wizard-nfs-path"
                                                    value={nfsPath}
                                                    onChange={(event) => {
                                                        setStorageTouched(true);
                                                        setNfsPath(event.target.value.trim());
                                                    }}
                                                    placeholder="/export/models"
                                                />
                                            </div>
                                        </div>
                                    )}
                                </div>
                            </>
                        )}
                        </div>
                    </fieldset>

                    <fieldset className="pt-2">
                        <SubStepLegend number="2">
                            <span className="flex items-center gap-1.5">
                                Configure HF token
                                <HelpTooltip label="Configure HF token help" iconSize={13} align="start">
                                    Creates the HF_TOKEN Secret during Execute for gated model downloads. Deploy and Evaluate reuse it; the storage volume above becomes the Model Cache storage.
                                </HelpTooltip>
                            </span>
                        </SubStepLegend>
                        <div className="space-y-4 pl-7">
                            {hfSecretSummary ? (
                                <ReuseSummary>
                                    {`Existing HF token secret ${hfSecretSummary.namespace}/${hfSecretSummary.name}`}
                                </ReuseSummary>
                            ) : (
                                <div className="rounded-lg border border-slate-700/70 bg-slate-800/40 px-4 py-4">
                                    <div className="space-y-4">
                                        <div className="grid grid-cols-1 gap-3 md:grid-cols-2">
                                            <div>
                                                <Label
                                                    htmlFor="wizard-secret-namespace"
                                                    required
                                                    help={hfTokenExternal ? 'An existing external Secret keeps its own namespace; Lens does not create it.' : undefined}
                                                >
                                                    HF_TOKEN secret namespace
                                                </Label>
                                                <Input
                                                    id="wizard-secret-namespace"
                                                    value={hfSecretNamespace}
                                                    disabled
                                                    readOnly
                                                    placeholder={cluster?.id ? defaultLensNamespace(cluster.id) : 'lens-system-<cluster id>'}
                                                />
                                            </div>
                                            <div>
                                                <Label
                                                    htmlFor="wizard-secret-name"
                                                    required
                                                    help={!hfTokenExternal ? 'Fixed per Lens namespace so a reused namespace needs no administrator.' : undefined}
                                                >
                                                    Secret name
                                                </Label>
                                                <Input
                                                    id="wizard-secret-name"
                                                    value={hfTokenExternal ? secretName : LENS_HF_SECRET_NAME}
                                                    onChange={(event) => setSecretName(event.target.value)}
                                                    disabled={!hfTokenExternal}
                                                    readOnly={!hfTokenExternal}
                                                />
                                            </div>
                                        </div>
                                        <div>
                                            <div className="mb-1.5 flex items-center gap-2">
                                                <Label htmlFor="wizard-hf-token" className="mb-0" required>HuggingFace token</Label>
                                                <HelpTooltip label="HuggingFace token help" iconSize={13} align="start">
                                                    Encrypted for this draft until Execute creates the Secret; deleted on finalize or discard and never stored in the plan.
                                                </HelpTooltip>
                                                {hfTokenSaved && (
                                                    <Badge tone="success" size="xs">Saved for this draft</Badge>
                                                )}
                                            </div>
                                            <Input
                                                id="wizard-hf-token"
                                                type="password"
                                                autoComplete="new-password"
                                                value={hfToken}
                                                onChange={(event) => setHfToken(event.target.value)}
                                                placeholder={
                                                    hfTokenSaved
                                                        ? 'Leave empty to keep the saved token, or enter a new one to replace'
                                                        : 'hf_...'
                                                }
                                            />
                                        </div>
                                    </div>
                                </div>
                            )}
                        </div>
                    </fieldset>

                    <div className="pt-2">
                        <div className="flex items-center gap-1.5">
                            <h4 className="min-w-0 flex-1">
                                <Button
                                    type="button"
                                    variant="ghost"
                                    size="sm"
                                    aria-expanded={prewarmEnabled}
                                    aria-controls="wizard-prewarm-panel"
                                    onClick={() => setPrewarmEnabled((open) => !open)}
                                    className="h-auto w-full justify-start gap-2 rounded-md px-0 py-0 text-left whitespace-normal"
                                >
                                    <SubStepNumber number="3" />
                                    <span className="flex-1 text-base font-semibold leading-6 text-theme-text">
                                        Pre-download a model <span className="font-normal text-theme-muted">(optional)</span>
                                    </span>
                                    {prewarmEnabled
                                        ? <ChevronDown size={16} className="shrink-0 text-theme-muted" aria-hidden="true" />
                                        : <ChevronRight size={16} className="shrink-0 text-theme-muted" aria-hidden="true" />}
                                </Button>
                            </h4>
                            <HelpTooltip label="Pre-download help" iconSize={13} align="end">
                                Downloads a model into the storage volume above during Execute.
                            </HelpTooltip>
                        </div>
                        <div
                            id="wizard-prewarm-panel"
                            hidden={!prewarmEnabled}
                            className="pl-7 pt-3"
                        >
                            <div className="space-y-3 rounded-lg border border-slate-700/70 bg-slate-800/40 px-4 py-4">
                                <div className="grid grid-cols-1 gap-3 md:grid-cols-2">
                                    <div>
                                        <Label htmlFor="wizard-repo-id">Model repo id</Label>
                                        <Input id="wizard-repo-id" value={repoId} onChange={(event) => setRepoId(event.target.value)} placeholder="meta-llama/Llama-3.1-8B-Instruct" error={Boolean(repoId) && !REPO_ID_PATTERN.test(repoId.trim())} />
                                    </div>
                                    <div>
                                        <Label htmlFor="wizard-revision">Revision</Label>
                                        <Input id="wizard-revision" value={revision} onChange={(event) => setRevision(event.target.value)} placeholder="main" />
                                    </div>
                                </div>
                            </div>
                        </div>
                    </div>
                </div>
                </section>
            )}

            {stepId === 'review' && (
                <section aria-label="Review" className="space-y-4">
                    {!hasHfTokenForRun && (
                        <InlineHfTokenBanner
                            message="Enter the Hugging Face token before running Preflight."
                            token={inlineToken}
                            onTokenChange={(value) => {
                                setInlineToken(value);
                                if (inlineTokenError) setInlineTokenError('');
                            }}
                            onSave={handleSaveInlineToken}
                            busy={inlineTokenBusy}
                            disabled={!cluster?.id || executionBlocked}
                            error={inlineTokenError}
                        />
                    )}

                    <Panel padding="sm" tone="soft" className="border-theme-border shadow-none">
                        <div className="flex flex-wrap items-start justify-between gap-3">
                            <div className="flex min-w-0 items-start gap-3">
                                <span className="flex h-9 w-9 shrink-0 items-center justify-center rounded-lg border border-sky-500/20 bg-sky-500/10 text-sky-600 dark:text-sky-400">
                                    <Network size={17} aria-hidden="true" />
                                </span>
                                <div className="min-w-0">
                                    <p className="truncate text-base font-semibold text-theme-text">
                                        {cluster?.name || name || 'New cluster'}
                                    </p>
                                    <p className="mt-0.5 text-xs text-theme-muted">
                                        {description.trim() || cluster?.description || 'No description'}
                                    </p>
                                    <div className="mt-2 flex flex-wrap items-center gap-x-4 gap-y-1 text-[11px] text-theme-muted">
                                        <span className="inline-flex items-center gap-1.5">
                                            <Upload size={12} aria-hidden="true" />
                                            {file?.name || 'Kubeconfig uploaded'}
                                        </span>
                                        {k8sCheck?.version && (
                                            <span className="inline-flex items-center gap-1.5">
                                                <CheckCircle2 size={12} className="text-emerald-600 dark:text-emerald-400" aria-hidden="true" />
                                                Kubernetes {k8sCheck.version}
                                            </span>
                                        )}
                                    </div>
                                </div>
                            </div>
                        </div>
                    </Panel>

                    <Panel padding="sm" className="shadow-none">
                        <div
                            role="tablist"
                            aria-label="Plan and existing components"
                            className={cn('mb-3', WIZARD_TABLIST_CLASS)}
                        >
                            {REVIEW_TABS.map((tab) => {
                                const selected = reviewTab === tab.id;
                                const tabAlert = tab.id === 'components' && existingComponentsNeedAttention;
                                return (
                                    <button
                                        key={tab.id}
                                        id={`wizard-review-tab-${tab.id}`}
                                        ref={(node) => { reviewTabRefs.current[tab.id] = node; }}
                                        type="button"
                                        role="tab"
                                        tabIndex={selected ? 0 : -1}
                                        aria-selected={selected}
                                        aria-controls="wizard-review-panel"
                                        title={tabAlert ? 'Existing components need attention' : undefined}
                                        onClick={() => setReviewTab(tab.id)}
                                        onKeyDown={handleReviewTabKeyDown}
                                        className={WIZARD_TAB_CLASS}
                                    >
                                        {tab.label}
                                        {tabAlert && (
                                            <span className="inline-flex items-center text-amber-600 dark:text-amber-300">
                                                <AlertTriangle size={12} aria-hidden="true" />
                                                <span className="sr-only"> (needs attention)</span>
                                            </span>
                                        )}
                                        {selected && (
                                            <span aria-hidden="true" className="absolute inset-x-0 -bottom-px h-[2px] rounded-full bg-[var(--brand-accent)]" />
                                        )}
                                    </button>
                                );
                            })}
                        </div>
                        <div
                            id="wizard-review-panel"
                            role="tabpanel"
                            aria-labelledby={`wizard-review-tab-${reviewTab}`}
                            tabIndex={0}
                            className="rounded-lg focus:outline-none focus-visible:ring-2 focus-visible:ring-[var(--brand-accent)]/40"
                        >
                            {reviewTab === 'plan' && (
                                <dl className="divide-y divide-theme-border">
                                    <ReviewRow icon={Boxes} label="Namespaces">
                                        {(() => {
                                            const lensNs = plan?.lensNamespace
                                                || plan?.lens_namespace
                                                || lensNamespace
                                                || cluster?.lensNamespace
                                                || (cluster?.id ? defaultLensNamespace(cluster.id) : '')
                                                || '—';
                                            const gatewayNs = plan?.gateway?.namespace || gatewayNamespace.trim() || lensNs;
                                            const mon = plan?.monitoring || {};
                                            const prometheusNs = mon.namespace || effectiveMonitoringNamespace || lensNs;
                                            const grafanaNs = mon.grafanaNamespace || effectiveGrafanaNamespace || prometheusNs;
                                            return (
                                                <dl className="grid grid-cols-1 gap-x-4 gap-y-2 sm:grid-cols-2">
                                                    {[
                                                        { label: 'Lens namespace', value: lensNs },
                                                        { label: 'Gateway namespace', value: gatewayNs },
                                                        { label: 'Prometheus namespace', value: prometheusNs },
                                                        { label: 'Grafana namespace', value: grafanaNs },
                                                    ].map((item) => (
                                                        <div key={item.label} className="min-w-0">
                                                            <dt className="text-[11px] text-theme-muted">{item.label}</dt>
                                                            <dd className="break-all font-mono text-[11px] text-theme-text">{item.value}</dd>
                                                        </div>
                                                    ))}
                                                </dl>
                                            );
                                        })()}
                                    </ReviewRow>
                                    <ReviewRow icon={Globe} label="Network proxy">
                                        {proxyMode === 'custom' ? 'Custom proxy configured' : 'Auto-detect from Lens backend environment'}
                                    </ReviewRow>
                                    <ReviewRow icon={Network} label="Gateway">
                                        <ReviewFacts
                                            items={[
                                                { label: 'Provider', value: GATEWAY_PROVIDER_LABEL[gatewayProvider] || gatewayProvider },
                                                {
                                                    label: 'Name',
                                                    value: `${plan?.gateway?.namespace || gatewayNamespace.trim() || lensNamespace || 'lens-gateway'}/${plan?.gateway?.name || gatewayName || 'lens-inference-gateway'}`,
                                                    mono: true,
                                                },
                                                { label: 'NodePort', value: gatewayPort.trim() || 'Auto-assigned' },
                                                ...(expressMode ? [] : [{
                                                    label: 'Lens address',
                                                    value: plan?.gateway?.authzHost
                                                        || gatewayAuthzHost.trim()
                                                        || 'Not set (ext_authz skipped)',
                                                    mono: Boolean(plan?.gateway?.authzHost || gatewayAuthzHost.trim()),
                                                }]),
                                            ]}
                                        />
                                    </ReviewRow>
                                    <ReviewRow icon={Cpu} label="Accelerators">
                                        {(() => {
                                            const customVllmImage = vllmImage.trim() || plan?.stack?.vllmImage || '';
                                            const prepullEnabled = typeof plan?.stack?.imagePrepullEnabled === 'boolean'
                                                ? plan.stack.imagePrepullEnabled
                                                : (expressMode
                                                    ? expressImagePrepullEnabled
                                                    : (imagePrepullEnabled !== undefined
                                                        ? Boolean(imagePrepullEnabled)
                                                        : selectedAcceleratorIds.length > 0));
                                            return (
                                                <ReviewFacts
                                                    items={[
                                                        {
                                                            label: 'Selected',
                                                            value: acceleratorPairs.length > 0
                                                                ? acceleratorPairs
                                                                    .map((pair) => `${pair.label} (${ACCESS_MODE_SHORT[pair.mode] || pair.mode})`)
                                                                    .join(', ')
                                                                : 'None (GPU drivers and device plugins skipped)',
                                                        },
                                                        {
                                                            label: 'Image pre-pull',
                                                            value: prepullEnabled ? 'Enabled' : 'Disabled',
                                                        },
                                                        ...(customVllmImage ? [{ label: 'Image', value: customVllmImage, mono: true }] : []),
                                                    ]}
                                                />
                                            );
                                        })()}
                                    </ReviewRow>
                                    <ReviewRow icon={Layers} label="llm-d stack">
                                        <ReviewFacts
                                            items={[{
                                                label: 'Version',
                                                value: stackVersions?.llm_d || cluster?.llmDRef || 'Pinned stack',
                                                mono: true,
                                                help: stackVersionRows.length > 0 ? {
                                                    label: 'llm-d stack component versions',
                                                    content: (
                                                        <span className="block space-y-1.5">
                                                            <span className="block text-[10px] font-semibold uppercase tracking-wider text-theme-muted">
                                                                Pinned by this Lens release
                                                            </span>
                                                            <span className="block space-y-1">
                                                                {stackVersionRows.map((row) => (
                                                                    <span key={row.label} className="flex items-baseline justify-between gap-3 text-[11px]">
                                                                        <span className="min-w-0 break-words text-theme-muted">{row.label}</span>
                                                                        <span className="shrink-0 font-mono text-theme-text">{row.value}</span>
                                                                    </span>
                                                                ))}
                                                            </span>
                                                            <span className="block border-t border-theme-border pt-1.5 text-[10px] text-theme-muted">
                                                                Installed versions are listed under Existing components.
                                                            </span>
                                                        </span>
                                                    ),
                                                } : undefined,
                                            }]}
                                        />
                                    </ReviewRow>
                                    <ReviewRow icon={Download} label="Software sources">
                                        {(() => {
                                            const sources = [
                                                {
                                                    key: 'llmD',
                                                    label: 'llm-d',
                                                    ref: stackVersions?.llm_d || cluster?.llmDRef || 'Pinned stack',
                                                },
                                                {
                                                    key: 'llmDBenchmark',
                                                    label: 'llm-d-benchmark',
                                                    ref: stackVersions?.llm_d_lensmark || cluster?.llmDBenchmarkRef || 'Pinned stack',
                                                },
                                            ];
                                            const sourceState = (entry) => {
                                                const state = entry?.state || (versionsDownloading ? 'starting' : null);
                                                if (state === 'ready') return { label: 'Downloaded', tone: 'success' };
                                                if (state === 'failed') return { label: entry?.error ? `Failed: ${entry.error}` : 'Failed', tone: 'danger' };
                                                if (state === 'downloading' || state === 'starting') return { label: 'Downloading', tone: 'warning', spinning: true };
                                                if (state === 'idle') return { label: 'Not downloaded', tone: 'neutral' };
                                                return { label: 'Pending', tone: 'neutral' };
                                            };
                                            return (
                                                <div className="space-y-2">
                                                    {sources.map((source) => {
                                                        const status = sourceState(versionsDownloadStatus?.[source.key]);
                                                        return (
                                                            <div key={source.key} className="flex flex-wrap items-center gap-2">
                                                                <span className="min-w-0 break-words text-xs text-theme-text">
                                                                    {source.label}
                                                                    <span className="ml-1.5 break-all font-mono text-[11px] text-theme-muted">{source.ref}</span>
                                                                </span>
                                                                <Badge tone={status.tone} size="xs" title={status.label}>
                                                                    {status.spinning && <Spinner size="xs" className="text-current dark:text-current" />}
                                                                    <span className="max-w-[28ch] truncate">{status.label}</span>
                                                                </Badge>
                                                            </div>
                                                        );
                                                    })}
                                                    {versionsDownloadError && (
                                                        <div className="flex flex-wrap items-center gap-2 text-[11px] text-red-700 dark:text-red-300">
                                                            <span>{versionsDownloadError}</span>
                                                            <Button
                                                                size="xs"
                                                                variant="secondary"
                                                                disabled={!cluster?.id || versionsDownloading}
                                                                onClick={() => startSoftwareDownload(cluster)}
                                                            >
                                                                Retry
                                                            </Button>
                                                        </div>
                                                    )}
                                                    {!versionsDownloadError && !versionsDownloading
                                                        && ['llmD', 'llmDBenchmark'].some((key) => versionsDownloadStatus?.[key]?.state === 'failed') && (
                                                        <div className="flex justify-end">
                                                            <Button
                                                                size="xs"
                                                                variant="secondary"
                                                                disabled={!cluster?.id}
                                                                onClick={() => startSoftwareDownload(cluster)}
                                                            >
                                                                Retry
                                                            </Button>
                                                        </div>
                                                    )}
                                                </div>
                                            );
                                        })()}
                                    </ReviewRow>
                                    <ReviewRow icon={Activity} label="Monitoring">
                                        <ReviewFacts
                                            items={[
                                                {
                                                    label: 'Mode',
                                                    value: (plan?.monitoring?.mode || monitoringMode || 'managed') === 'existing'
                                                        ? 'Reuse monitoring stack already in the cluster'
                                                        : 'Install Lens-managed monitoring stack',
                                                },
                                            ]}
                                        />
                                    </ReviewRow>
                                    <ReviewRow icon={KeyRound} label="HF_TOKEN secret">
                                        <ReviewFacts
                                            items={[
                                                {
                                                    label: 'Secret',
                                                    value: `${hfSecretNamespace.trim() || '—'}/${secretName.trim() || '—'}`,
                                                    mono: true,
                                                },
                                                { label: 'Status', value: hfTokenStatusLabel },
                                            ]}
                                        />
                                    </ReviewRow>
                                    <ReviewRow icon={Database} label="Storage">
                                        <ReviewFacts
                                            items={[
                                                { label: 'Type', value: STORAGE_KIND_LABEL[storageKind] || storageKind },
                                                {
                                                    label: 'Capacity',
                                                    value: expressMode
                                                        ? effectiveStorageCapacity
                                                        : (storageCapacity.trim() || '—'),
                                                },
                                                {
                                                    label: 'Volume',
                                                    value: `${plan?.storage?.namespace || lensNamespace || '—'}/${plannedStorageVolumeName(wizardState) || 'auto-named'}`,
                                                    mono: true,
                                                },
                                            ]}
                                        />
                                    </ReviewRow>
                                    <ReviewRow icon={Package} label="Model cache">
                                        {prewarmEnabled ? (
                                            <ReviewFacts
                                                items={[
                                                    { label: 'Prewarm', value: 'Enabled' },
                                                    { label: 'Model', value: `${repoId.trim() || '—'}@${revision.trim() || 'main'}`, mono: true },
                                                ]}
                                            />
                                        ) : (
                                            <ReviewFacts items={[{ label: 'Prewarm', value: 'Disabled — model downloads on first use' }]} />
                                        )}
                                    </ReviewRow>
                                </dl>
                            )}
                            {reviewTab === 'components' && (
                                <div className="space-y-3">
                                    <div className="flex items-center justify-end">
                                        <Button
                                            size="xs"
                                            variant="secondary"
                                            isLoading={componentReportBusy}
                                            onClick={() => {
                                                if (!cluster?.id) return;
                                                setComponentReportBusy(true);
                                                setComponentReportError('');
                                                componentDetection(cluster.id)
                                                    .then(setComponentReport)
                                                    .catch((error) => setComponentReportError(errorMessage(error) || 'Could not detect existing components.'))
                                                    .finally(() => setComponentReportBusy(false));
                                            }}
                                        >
                                            Re-detect
                                        </Button>
                                    </div>
                                    {componentReportError ? (
                                        <FormError message={componentReportError} />
                                    ) : null}
                                    {componentReportBusy && !componentReport ? (
                                        <Spinner size="sm" />
                                    ) : null}
                                    {componentReport ? (
                                        <div className="space-y-3">
                                            {(componentReport.components || []).length > 0 ? (
                                                <ul className="divide-y divide-theme-border overflow-hidden rounded-lg border border-theme-border bg-theme-bg/20">
                                                    {(componentReport.components || []).map((component) => {
                                                        const { tone, label: actionLabel } = componentReportRendering(component);
                                                        const detail = component.detail || (component.namespace
                                                            ? `${component.namespace}${component.version ? ` · ${component.version}` : ''}`
                                                            : component.requiredVersion ? `requires ${component.requiredVersion}` : 'Not detected');
                                                        return (
                                                            <li key={component.key} className="flex items-center justify-between gap-3 px-3 py-2.5">
                                                                <p className="min-w-0 flex-1 text-[11px] font-medium text-theme-muted">{component.title}</p>
                                                                <HelpTooltip
                                                                    label={`${component.title} details`}
                                                                    align="end"
                                                                    trigger={(
                                                                        <Badge tone={tone} size="xs" tabIndex={0} className="min-w-[11rem] shrink-0 justify-center cursor-help font-normal normal-case tracking-normal">
                                                                            {actionLabel}
                                                                        </Badge>
                                                                    )}
                                                                >
                                                                    {detail}
                                                                </HelpTooltip>
                                                            </li>
                                                        );
                                                    })}
                                                </ul>
                                            ) : (
                                                <p className="rounded-lg border border-theme-border bg-theme-bg/20 px-3 py-3 text-xs text-theme-muted">
                                                    No components detected.
                                                </p>
                                            )}
                                            {componentReport.pool && (componentReport.pool.total || 0) > 0 ? (
                                                <div className="flex flex-wrap items-center justify-between gap-2 rounded-lg border border-theme-border bg-theme-bg/20 px-3 py-2 text-[11px]">
                                                    <span className="text-theme-muted">Deployment pool</span>
                                                    <span className="font-medium text-theme-text">
                                                        {`${componentReport.pool.available || 0} available of ${componentReport.pool.total || 0}`}
                                                        {componentReport.pool.adminRequired ? ' · administrator script required' : ''}
                                                    </span>
                                                </div>
                                            ) : null}
                                        </div>
                                    ) : null}
                                </div>
                            )}
                        </div>
                    </Panel>
                </section>
            )}

            {stepId === 'execute' && (
                <section aria-label="Execute" className="space-y-4">
                    {!finished && !hasHfTokenForRun && (
                        <InlineHfTokenBanner
                            message="Enter the Hugging Face token before executing."
                            token={inlineToken}
                            onTokenChange={(value) => {
                                setInlineToken(value);
                                if (inlineTokenError) setInlineTokenError('');
                            }}
                            onSave={handleSaveInlineToken}
                            busy={inlineTokenBusy}
                            disabled={!cluster?.id || finishing || executionBlocked}
                            error={inlineTokenError}
                        />
                    )}

                    {executionCompleted && !finished && (
                        <p role="status" className="flex items-start gap-2 rounded-lg border border-emerald-500/30 bg-emerald-500/10 p-3 text-xs text-emerald-700 dark:text-emerald-200">
                            <CheckCircle2 className="mt-0.5 h-4 w-4 shrink-0" aria-hidden="true" />
                            <span>
                                User operations for this plan already completed. Once permissions are verified, click Execute to finalize the cluster without re-running completed steps.
                            </span>
                        </p>
                    )}

                    <div className="space-y-4">
                        <fieldset ref={permissionsSectionRef} tabIndex={-1} className="rounded-lg focus:outline-none focus-visible:ring-2 focus-visible:ring-[var(--brand-accent)]/40">
                            <SubStepLegend number="1">Orchestration permissions</SubStepLegend>
                            <div className="space-y-4 pl-7">
                                {finished && (
                                    <Panel
                                        padding="sm"
                                        className="shadow-none"
                                        title={(
                                            <span className="flex items-center gap-2">
                                                <KeyRound size={15} className="text-emerald-600 dark:text-emerald-400" aria-hidden="true" />
                                                Permissions
                                            </span>
                                        )}
                                        actions={<Badge tone="success" size="xs">Complete</Badge>}
                                    >
                                        <p className="text-xs leading-relaxed text-theme-muted">
                                            Cluster setup is complete. Permissions no longer need to be checked.
                                        </p>
                                    </Panel>
                                )}

                                {!finished && permissionBusy && !(permissionReport && (adminRequired || permissionBlocked)) && (
                                    <Panel
                                        padding="sm"
                                        className="shadow-none"
                                        title={(
                                            <span className="flex items-center gap-2">
                                                <KeyRound size={15} className="text-sky-600 dark:text-sky-400" aria-hidden="true" />
                                                Permissions
                                            </span>
                                        )}
                                        actions={<Badge tone="info" size="xs">Checking</Badge>}
                                    >
                                        <p className="flex items-center gap-2 text-xs text-theme-muted">
                                            <Spinner size="xs" className="text-sky-600 dark:text-sky-400" />
                                            <span>Checking permissions…</span>
                                        </p>
                                    </Panel>
                                )}

                                {!finished && !permissionBusy && permissionError && !(permissionReport && (adminRequired || permissionBlocked)) && (
                                    <div role="alert" className="flex flex-wrap items-start gap-2 rounded-lg border border-rose-500/30 bg-rose-500/10 p-3 text-xs text-rose-700 dark:text-rose-200">
                                        <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0" aria-hidden="true" />
                                        <span className="min-w-0 flex-1">{permissionError}</span>
                                        {!permissionPanelVisible(permissionReport) && (
                                            <Button variant="outline" size="sm" onClick={recheckPermissions} disabled={permissionBusy || finishing}>
                                                Re-check
                                            </Button>
                                        )}
                                    </div>
                                )}

                                {!finished && !permissionBusy && permissionReady && (
                                    <Panel
                                        padding="sm"
                                        className="shadow-none"
                                        title={(
                                            <span className="flex items-center gap-2">
                                                <KeyRound size={15} className="text-emerald-600 dark:text-emerald-400" aria-hidden="true" />
                                                Permissions
                                            </span>
                                        )}
                                        actions={<Badge tone="success" size="xs">Ready</Badge>}
                                    >
                                        <p className="text-xs leading-relaxed text-theme-muted">
                                            {permissionPanelVisible(permissionReport)
                                                ? 'This identity has every permission the plan needs.'
                                                : (canExecute && !canResume
                                                    ? (executionCompleted
                                                        ? 'This identity has every permission the plan needs. Click Execute to finalize the cluster without re-running completed steps.'
                                                        : 'This identity has every permission the plan needs. Click Execute to run the setup operations.')
                                                    : 'This identity has every permission the plan needs.')}
                                        </p>
                                        {handoffWarning && (
                                            <p role="status" className="mt-2 flex items-start gap-2 rounded-lg border border-amber-500/30 bg-amber-500/10 px-3 py-2 text-xs text-amber-700 dark:text-amber-200">
                                                <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0" aria-hidden="true" />
                                                <span className="min-w-0 flex-1">{handoffWarning}</span>
                                            </p>
                                        )}
                                    </Panel>
                                )}

                                {!finished
                                    && permissionPanelVisible(permissionReport)
                                    && (
                                        <PermissionHandoffPanel
                                            report={permissionReport}
                                            advisoryOperations={reportAdvisoryOperations(permissionReport)}
                                            advisoryOnly={permissionAdvisoryOnly(permissionReport) && !componentReport?.pool?.adminRequired}
                                            script={remediationScriptIsCurrent ? remediationScript : ''}
                                            filename={remediationScriptIsCurrent ? remediationInfo?.filename : undefined}
                                            instructions={remediationScriptIsCurrent ? remediationInfo?.instructions : undefined}
                                            onLoadScript={cluster?.id ? loadRemediation : undefined}
                                            autoGenerate
                                            handoff={handoffInfo}
                                            hasToken={Boolean(executionToken)}
                                            canExecute={canExecute && !canResume}
                                            onRecheck={!finishing ? recheckPermissions : undefined}
                                            onEditSecretNamespace={!finishing ? () => { setError(''); const target = expressMode ? 'express' : 'storage'; setStepId(target); saveResumeStep(target); } : undefined}
                                            includeAdvisory={includeAdvisoryUpgrades}
                                            onIncludeAdvisoryChange={handleIncludeAdvisoryChange}
                                            busy={permissionBusy || handoffBusy || scriptBusy || resumeBusy}
                                            loadingScript={scriptBusy}
                                            error={handoffError || permissionError}
                                            warning={handoffWarning}
                                        />
                                    )}

                                {componentDetectionBlocked && (
                                    <div role="alert" className="flex flex-wrap items-start gap-2 rounded-lg border border-rose-500/30 bg-rose-500/10 p-3 text-xs text-rose-700 dark:text-rose-200">
                                        <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0" aria-hidden="true" />
                                        <span className="min-w-0 flex-1">
                                            Existing components are unhealthy or have a version mismatch. Resolve them, or ask an
                                            administrator to repair them, before executing.
                                        </span>
                                    </div>
                                )}

                                {executeBlocker && (
                                    <div role="status" className="flex flex-wrap items-start gap-2 rounded-lg border border-amber-500/30 bg-amber-500/10 p-3 text-xs text-amber-700 dark:text-amber-200">
                                        <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0" aria-hidden="true" />
                                        <span className="min-w-0 flex-1">{executeBlocker.message}</span>
                                        {executeBlocker.canRecheck && !permissionPanelVisible(permissionReport) && (
                                            <Button variant="outline" size="sm" onClick={recheckPermissions} disabled={permissionBusy || handoffBusy || resumeBusy || finishing}>
                                                Re-check
                                            </Button>
                                        )}
                                    </div>
                                )}
                            </div>
                        </fieldset>

                        <fieldset ref={setupSectionRef} tabIndex={-1} className="pt-2 rounded-lg focus:outline-none focus-visible:ring-2 focus-visible:ring-[var(--brand-accent)]/40">
                            <SubStepLegend number="2">Lens setup</SubStepLegend>
                            <div className="space-y-4 pl-7">
                                {showSetupProgress && (
                                    <Panel
                                        padding="sm"
                                        className="shadow-none"
                                        actions={finished ? <Badge tone="success" size="xs">Complete</Badge> : null}
                                    >
                                        <div role="status" aria-live="polite">
                                            {finishStatus.length > 0 ? (
                                                <ul className="divide-y divide-theme-border">
                                                    {finishStatus.map((item) => (
                                                        <li key={item.key} className="flex items-start gap-3 py-2.5 first:pt-0 last:pb-0">
                                                            <span className="mt-0.5 flex h-4 w-4 shrink-0 items-center justify-center">
                                                                {item.state === 'running' && <Spinner size="xs" className="text-sky-600 dark:text-sky-400" />}
                                                                {item.state === 'done' && <Check size={14} className="text-emerald-600 dark:text-emerald-400" aria-hidden="true" />}
                                                                {item.state === 'failed' && <span className="text-rose-600 dark:text-rose-400" aria-hidden="true">&#10007;</span>}
                                                                {item.state === 'warning' && <AlertTriangle size={14} className="text-amber-600 dark:text-amber-400" aria-hidden="true" />}
                                                                {item.state === 'pending' && <span className="h-2 w-2 rounded-full bg-slate-600" aria-hidden="true" />}
                                                            </span>
                                                            <div className="min-w-0 flex-1">
                                                                <p className={cn('text-xs font-medium', item.state === 'failed' ? 'text-rose-600 dark:text-rose-300' : 'text-theme-text')}>
                                                                    {item.label}
                                                                </p>
                                                                {(item.progressItems || item.detail) && (
                                                                    <ExecutionProgressDetail
                                                                        state={item.state}
                                                                        detail={item.detail}
                                                                        progressItems={item.progressItems}
                                                                    />
                                                                )}
                                                            </div>
                                                        </li>
                                                    ))}
                                                </ul>
                                            ) : !finished ? (
                                                <p className="text-xs text-theme-muted">
                                                    {finishing
                                                        ? 'Finalizing cluster setup…'
                                                        : (permissionBusy || handoffBusy || resumeBusy)
                                                            ? 'Waiting for the permission check to finish.'
                                                            : 'Cluster setup paused. Review the error above and retry.'}
                                                </p>
                                            ) : null}
                                            {finished && (
                                                <p className="flex items-center gap-2 border-t border-theme-border pt-3 text-sm text-emerald-600 first:border-0 first:pt-0 dark:text-emerald-400">
                                                    <CheckCircle2 className="h-4 w-4" aria-hidden="true" /> Cluster setup complete.
                                                </p>
                                            )}
                                        </div>
                                    </Panel>
                                )}

                                {!showSetupProgress && (
                                    <Panel
                                        padding="sm"
                                        className="shadow-none"
                                    >
                                        <div className="flex flex-wrap items-start gap-3">
                                            <p className="min-w-0 flex-1 text-xs leading-relaxed text-theme-muted">
                                                {canExecute
                                                    ? (executionCompleted
                                                        ? 'Permissions are verified. Click Execute below to finalize the cluster without re-running completed steps.'
                                                        : 'Permissions are ready. Click Execute below to run the setup operations and finalize the cluster.')
                                                    : permissionNeedsAttention
                                                        ? ((permissionBusy || handoffBusy || resumeBusy)
                                                            ? 'Checking permissions for this plan. Lens setup starts once the check passes and you click Execute below.'
                                                            : 'Lens setup runs after the permission preflight passes for this plan. Review the Orchestration permissions section before executing.')
                                                        : 'Click Execute below once the remaining setup requirements are met.'}
                                            </p>
                                            {permissionNeedsAttention && !canResume && (
                                                <Button variant="outline" size="sm" onClick={reviewPermissions}>
                                                    Review permissions
                                                </Button>
                                            )}
                                        </div>
                                    </Panel>
                                )}

                                {showSetupProgress && !finishing && !executionBlocked && permissionNeedsAttention && !canResume && (
                                    <div role="status" className="flex flex-wrap items-start gap-2 rounded-lg border border-amber-500/30 bg-amber-500/10 p-3 text-xs text-amber-700 dark:text-amber-200">
                                        <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0" aria-hidden="true" />
                                        <span className="min-w-0 flex-1">
                                            {(permissionBusy || handoffBusy || resumeBusy)
                                                ? 'Checking permissions for this plan.'
                                                : 'Lens setup cannot continue until the Orchestration permissions checks above pass.'}
                                        </span>
                                        <Button variant="outline" size="sm" onClick={reviewPermissions}>
                                            Review permissions
                                        </Button>
                                    </div>
                                )}
                            </div>
                        </fieldset>
                    </div>
                </section>
            )}
                    </div>
                </div>
                {modeSwitchTarget && (
                    <Modal
                        isOpen
                        onClose={() => setModeSwitchTarget(null)}
                        title={`Switch to ${MODE_LABELS[modeSwitchTarget]} mode?`}
                        size="md"
                        footer={(
                            <>
                                <Button variant="outline" onClick={() => setModeSwitchTarget(null)}>Cancel</Button>
                                <Button variant="sky" onClick={confirmModeSwitch} disabled={!modeSwitchAllowed}>
                                    Switch to {MODE_LABELS[modeSwitchTarget]}
                                </Button>
                            </>
                        )}
                    >
                        <div className="space-y-3 text-sm text-theme-text">
                            <p className="text-theme-muted">
                                {modeSwitchTarget === 'express'
                                    ? 'Basic uses the recommended one-screen form and hidden defaults. You can review and switch back while the cluster is a draft.'
                                    : 'Custom exposes every configuration step, including the Gateway, Accelerator, llm-d stack and Model Storage steps.'}
                            </p>
                            {modeSwitchChanges.kept.length > 0 && (
                                <div className="space-y-1 rounded-lg border border-theme-border bg-theme-bg/40 p-3">
                                    <p className="text-xs font-semibold text-theme-text">Settings kept but hidden in Basic</p>
                                    <ul className="list-disc space-y-0.5 pl-5 text-xs text-theme-muted">
                                        {modeSwitchChanges.kept.map((key) => (
                                            <li key={key}>{MODE_SWITCH_FIELD_LABELS[key] || key}</li>
                                        ))}
                                    </ul>
                                </div>
                            )}
                            {modeSwitchChanges.reset.length > 0 && (
                                <div className="space-y-1 rounded-lg border border-amber-500/30 bg-amber-500/10 p-3 text-xs text-amber-700 dark:text-amber-200">
                                    <p className="font-semibold">Review these Custom steps</p>
                                    <p className="text-theme-muted dark:text-amber-200/80">
                                        {modeSwitchChanges.reset.map((stepKey) => wizardStepLabel(stepKey)).join(', ')}
                                    </p>
                                </div>
                            )}
                        </div>
                    </Modal>
                )}
                </div>
            )}
        </Modal>
    );
}

export default CreateClusterWizard;
