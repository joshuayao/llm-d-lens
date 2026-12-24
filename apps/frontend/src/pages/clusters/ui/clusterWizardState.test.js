import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import test from 'node:test';
import { createElement } from 'react';
import { renderToStaticMarkup } from 'react-dom/server';
import { ExecutionProgressDetail, ReuseNoticeBanner, STEPS } from './CreateClusterWizard.jsx';
import {
    CAPACITY_PATTERN,
    DEFAULT_MODEL_SERVER,
    DEFAULT_ONBOARD_PROVIDER,
    defaultSelectedAccelerators,
    EXECUTION_TOKEN_KEY_PREFIX,
    GATEWAY_DEFAULTS,
    GATEWAY_PROVIDERS,
    MODEL_SERVERS,
    MONITORING_NAMESPACE,
    MONITORING_NAMESPACE_PREFIX,
    ONBOARD_PROVIDERS,
    RESUME_STEP_KEY,
    RESUME_STORAGE_KEY,
    STORAGE_NAMESPACE,
    STORAGE_NAMESPACE_PREFIX,
    WIZARD_STEP_IDS,
    adminVerificationReady,
    advisoryOperationActionable,
    blockingAdminOperations,
    canExecuteOperationRun,
    canNavigateBackFromExecute,
    canRunPreflight,
    canResumeOperationRun,
    clearExecutionToken,
    clearResumeDraftId,
    clearResumeState,
    clusterDetailSyncForReport,
    componentReportRendering,
    completeFailureAction,
    createResumeGate,
    defaultLensNamespace,
    defaultMonitoringNamespace,
    defaultStorageNamespace,
    applyGatewayNamespaceReuseDefaults,
    expressPlanReadyForReview,
    expressReuseReady,
    mergeExpressAppliedFields,
    resolveResumeSession,
    deletionKeepsGatewayNamespace,
    deletionKeepsLensNamespace,
    executeDisabledReason,
    gatewayNamespaceNeedsReuseInspection,
    gatewayNamespaceValidationError,
    executionCompletedForPlan,
    executionFailureAction,
    handoffFallbackFromVerifyError,
    hfTokenSatisfiedForRun,
    hfTokenSecretValid,
    isAdvisoryOperation,
    lensNamespaceValidationError,
    loadExecutionToken,
    loadResumeDraftId,
    loadResumeStep,
    monitoringCustomError,
    monitoringCustomSummary,
    monitoringStepValid,
    monitoringValidationError,
    namespaceStateAfterDraftDiscard,
    nextExecutionCompleted,
    onboardProviderEnabled,
    operationLedgerForRun,
    operationDone,
    operationSatisfied,
    operationSkipped,
    reconcileNotRequiredSkips,
    operationProgressForLedger,
    permissionAdvisoryOnly,
    permissionNextStep,
    permissionPanelVisible,
    planConfigFromWizardState,
    planExecutionRecovery,
    planFromWizardState,
    planInvalidatesRun,
    planSyncFromPermissionReport,
    planToWizardFields,
    plannedStorageVolumeName,
    preferredStorageCandidate,
    proxyFieldsFromCluster,
    proxyPayloadFromState,
    proxySettingsChanged,
    proxyStepValid,
    reportAdvisoryOperations,
    resolveLensNamespace,
    resolveStackRowStatus,
    resumeStepForPlan,
    saveExecutionToken,
    saveResumeDraftId,
    saveResumeStep,
    shouldAutoCheckResumedPlan,
    shouldAutoVerifyHandoff,
    shouldClearResumeOnLoadError,
    shouldLoadHandoff,
    shouldShowSetupProgress,
    stackVersionFacts,
    storageNamespaceValid,
    storageStepValid,
    applyReuseDefaults,
    addReuseOptOutKey,
    isReuseOptedOut,
    loadReuseOptOuts,
    REUSE_OPT_OUT_KEY,
    REUSE_OPT_OUT_LIMIT,
    removeReuseOptOutKey,
    reuseAffectedScopes,
    reuseDisplay,
    reuseNamespaceFactFields,
    saveReuseOptOuts,
    componentReused,
    missingHfSecretReuseFields,
    missingStorageReuseFields,
    resumedStorageUnconfigured,
    reuseComponentLabel,
    reuseInspectionKey,
    reuseResetFields,
    reuseSummaries,
    reuseSummariesForAppliedScopes,
    shouldResetReuseForInspection,
    storageReuseFields,
    validateContainerImageRef,
    verificationBlocksRun,
    verificationFailureAction,
    verifyRefreshesOperationLedger,
    versionCheckBlocks,
    versionCheckMessage,
    vllmImageValidationError,
    wizardStepCanAdvance,
} from './clusterWizardState.js';

function memoryStorage(initial = {}) {
    const data = { ...initial };
    return {
        getItem: (key) => (key in data ? data[key] : null),
        setItem: (key, value) => { data[key] = String(value); },
        removeItem: (key) => { delete data[key]; },
        snapshot: () => ({ ...data }),
    };
}

const STORED_PLAN = {
    gateway: {
        provider: 'istio',
        serviceType: 'NodePort',
        namespace: 'lens-gateway',
        name: 'lens-inference-gateway',
        port: 30080,
        publicUrl: '10.0.0.5',
        authzHost: 'lens.example.com',
    },
    accelerators: [
        { vendor: 'intel', mode: 'plugin', profile: 'intel-gpu' },
        { vendor: 'intel', mode: 'dra', profile: 'intel-gpu' },
    ],
    runtime: { inotifyEnabled: true, inotifyLimit: 4096 },
    stack: {
        routerVersion: 'router-v1',
        gieVersion: 'gie-v1',
        ippVersion: 'ipp-v1',
        lwsVersion: 'lws-v1',
        lwsEnabled: true,
        crdsEnabled: true,
        imagePrepullEnabled: true,
    },
    storage: {
        kind: 'local-disk',
        volumeId: 'storage-abc12345',
        capacity: '100Gi',
        hostPath: '/data/models',
        nfsServer: null,
        nfsPath: null,
        // The plan API serializes the adopt block with every key, so a size the
        // claim never reported arrives as `capacity: null`, not as a missing key.
        adoptExisting: {
            pvcName: 'prism-storage-storage-07754e68',
            pvName: 'prism-storage-storage-07754e68',
            capacity: null,
        },
    },
    modelCache: {
        enabled: true,
        entryId: 'mc-abc123',
        repoId: 'org/model',
        revision: 'v1',
        storageVolumeRef: 'team-models',
    },
    hfTokenSecret: {
        tokenSource: 'create-secret',
        secretName: 'hf-token-abc',
        secretNamespace: 'team-a',
    },
};

test('WIZARD_STEP_IDS is the configuration-first order', () => {
    assert.deepEqual(WIZARD_STEP_IDS, [
        'basics',
        'onboard',
        'gateway',
        'accelerator',
        'versions',
        'storage',
        'review',
        'execute',
    ]);
});

test('STEPS ids match WIZARD_STEP_IDS in order', () => {
    assert.equal(STEPS[0].id, 'basics');
    assert.equal(STEPS[0].label, 'General Settings');
    assert.equal(STEPS.find((step) => step.id === 'gateway').label, 'Gateway');
    assert.deepEqual(STEPS.map((step) => step.id), WIZARD_STEP_IDS);
});

test('ONBOARD_PROVIDERS lists enabled Kubernetes and disabled coming-soon OpenShift', () => {
    const kubernetes = ONBOARD_PROVIDERS.find((provider) => provider.id === 'kubernetes');
    const openshift = ONBOARD_PROVIDERS.find((provider) => provider.id === 'openshift');
    assert.equal(kubernetes.label, 'Kubernetes');
    assert.equal(kubernetes.disabled, false);
    assert.equal(openshift.label, 'OpenShift');
    assert.equal(openshift.disabled, true);
    assert.equal(openshift.comingSoon, true);
    assert.equal(DEFAULT_ONBOARD_PROVIDER, 'kubernetes');
    assert.equal(onboardProviderEnabled('kubernetes'), true);
    assert.equal(onboardProviderEnabled(''), true);
    assert.equal(onboardProviderEnabled('openshift'), false);
    assert.equal(onboardProviderEnabled('unknown'), false);
});

test('GATEWAY_PROVIDERS lists enabled Istio and disabled alternative providers', () => {
    const istio = GATEWAY_PROVIDERS.find((provider) => provider.id === 'istio');
    const envoyAiGateway = GATEWAY_PROVIDERS.find((provider) => provider.id === 'envoy-ai-gateway');
    const agentgateway = GATEWAY_PROVIDERS.find((provider) => provider.id === 'agentgateway');
    const gke = GATEWAY_PROVIDERS.find((provider) => provider.id === 'gke');
    assert.equal(istio.label, 'Istio');
    assert.equal(istio.disabled, false);
    assert.equal(envoyAiGateway.label, 'Envoy AI Gateway');
    assert.equal(envoyAiGateway.disabled, true);
    assert.equal(agentgateway.label, 'agentgateway');
    assert.equal(agentgateway.disabled, true);
    assert.equal(gke.label, 'GKE Gateway');
    assert.equal(gke.disabled, true);
    assert.deepEqual(
        GATEWAY_PROVIDERS.map((provider) => provider.label),
        ['Istio', 'Envoy AI Gateway', 'agentgateway', 'GKE Gateway'],
    );
});

test('defaultSelectedAccelerators selects the first enabled vendor and its first access mode', () => {
    const accessModesFor = (vendors, vendorId) => {
        const modes = vendors.find((entry) => entry.id === vendorId)?.accessModes;
        return Array.isArray(modes) && modes.length ? modes : ['dra', 'plugin'];
    };
    const vendors = [
        { id: 'nvidia', disabled: true, accessModes: ['plugin'] },
        { id: 'intel', disabled: false, accessModes: ['dra', 'plugin'] },
    ];
    assert.deepEqual(defaultSelectedAccelerators(vendors, accessModesFor), { intel: ['dra'] });
    assert.deepEqual(
        defaultSelectedAccelerators([{ id: 'nvidia', accessModes: ['plugin'] }], accessModesFor),
        { nvidia: ['plugin'] },
    );
    assert.deepEqual(
        defaultSelectedAccelerators([{ id: 'intel', accessModes: [] }], accessModesFor),
        { intel: ['dra'] },
    );
    assert.deepEqual(defaultSelectedAccelerators([{ id: 'disabled', disabled: true }], accessModesFor), {});
    assert.deepEqual(defaultSelectedAccelerators([], accessModesFor), {});
    assert.equal(
        wizardStepCanAdvance('accelerator', {
            selectedAccelerators: defaultSelectedAccelerators(vendors, accessModesFor),
        }),
        true,
    );
});

test('planToWizardFields maps every stored plan section back to wizard state', () => {
    const fields = planToWizardFields(STORED_PLAN);
    assert.equal(fields.gatewayProvider, 'istio');
    assert.equal(fields.gatewayNamespace, 'lens-gateway');
    assert.equal(fields.gatewayName, 'lens-inference-gateway');
    assert.equal(fields.gatewayPort, '30080');
    assert.equal(fields.gatewayPublicUrl, '10.0.0.5');
    assert.equal(fields.gatewayAuthzHost, 'lens.example.com');
    assert.equal(fields.gatewayServiceType, 'NodePort');
    assert.equal(fields.inotifyMaxUserInstances, '4096');
    assert.deepEqual(fields.selectedAccelerators, { intel: ['plugin'] });
    assert.equal(fields.routerVersion, 'router-v1');
    assert.equal(fields.gieVersion, 'gie-v1');
    assert.equal(fields.ippVersion, 'ipp-v1');
    assert.equal(fields.lwsVersion, 'lws-v1');
    assert.equal(fields.storageKind, 'local-disk');
    assert.deepEqual(fields.storageAdoptExisting, {
        pvcName: 'prism-storage-storage-07754e68',
        pvName: 'prism-storage-storage-07754e68',
        // The wire keeps the key with a null size; the restored field set must
        // carry it through so the Storage step still shows "size unknown".
        capacity: null,
    });
    assert.equal(fields.storageVolumeId, 'storage-abc12345');
    assert.equal(fields.storageCapacity, '100Gi');
    // Custom storageVolumeRef is restored into the editable storageName.
    assert.equal(fields.storageName, 'team-models');
    assert.equal(fields.hostPath, '/data/models');
    assert.equal(fields.secretNamespace, 'team-a');
    assert.equal(fields.secretName, 'hf-token-abc');
    assert.equal(fields.prewarmEnabled, true);
    assert.equal(fields.modelCacheEntryId, 'mc-abc123');
    assert.equal(fields.repoId, 'org/model');
    assert.equal(fields.revision, 'v1');
});

test('planToWizardFields leaves absent values undefined and a disabled cache explicit', () => {
    const fields = planToWizardFields({ gateway: { provider: '' } });
    assert.equal(fields.gatewayProvider, undefined);
    assert.equal(fields.prewarmEnabled, false);
    assert.equal(fields.selectedAccelerators, undefined);
    assert.equal(fields.storageKind, undefined);
    assert.equal(fields.routerVersion, undefined);
    assert.deepEqual(planToWizardFields(null), {});
});

test('proxyFieldsFromCluster restores a custom proxy instead of the auto default', () => {
    assert.deepEqual(
        proxyFieldsFromCluster({
            proxy: {
                mode: 'custom',
                httpProxy: 'http://proxy:3128',
                httpsProxy: 'http://proxy:3129',
                noProxy: 'localhost,.svc',
            },
        }),
        {
            proxyMode: 'custom',
            httpProxy: 'http://proxy:3128',
            httpsProxy: 'http://proxy:3129',
            noProxy: 'localhost,.svc',
        },
    );
    assert.deepEqual(proxyFieldsFromCluster({ proxy: { mode: 'auto' } }), {
        proxyMode: 'auto',
        httpProxy: '',
        httpsProxy: '',
        noProxy: '',
    });
    assert.equal(proxyFieldsFromCluster(null).proxyMode, 'auto');
});

test('proxyStepValid requires a value for custom mode', () => {
    assert.equal(proxyStepValid(), true);
    assert.equal(proxyStepValid({ proxyMode: 'auto' }), true);
    assert.equal(proxyStepValid({ proxyMode: 'custom', httpProxy: '', httpsProxy: '', noProxy: '' }), false);
    assert.equal(proxyStepValid({ proxyMode: 'custom', httpProxy: '   ' }), false);
    assert.equal(proxyStepValid({ proxyMode: 'custom', httpProxy: 'http://proxy:3128' }), true);
    assert.equal(proxyStepValid({ proxyMode: 'custom', httpsProxy: 'http://proxy:3128' }), true);
    assert.equal(proxyStepValid({ proxyMode: 'custom', noProxy: 'localhost,.svc' }), true);
});

test('proxyPayloadFromState trims custom fields and maps auto to mode only', () => {
    assert.deepEqual(proxyPayloadFromState(), { mode: 'auto' });
    assert.deepEqual(proxyPayloadFromState({ proxyMode: 'auto', httpProxy: 'http://proxy:3128' }), { mode: 'auto' });
    assert.deepEqual(proxyPayloadFromState({
        proxyMode: 'custom',
        httpProxy: ' http://proxy:3128 ',
        httpsProxy: '',
        noProxy: ' localhost,.svc ',
    }), {
        mode: 'custom',
        httpProxy: 'http://proxy:3128',
        httpsProxy: null,
        noProxy: 'localhost,.svc',
    });
});

test('proxySettingsChanged compares the saved proxy with the new payload', () => {
    const cluster = {
        proxy: {
            mode: 'custom',
            httpProxy: 'http://proxy:3128',
            httpsProxy: null,
            noProxy: 'localhost,.svc',
        },
    };
    assert.equal(proxySettingsChanged(cluster, proxyPayloadFromState({
        proxyMode: 'custom',
        httpProxy: 'http://proxy:3128',
        httpsProxy: '',
        noProxy: 'localhost,.svc',
    })), false);
    assert.equal(proxySettingsChanged(cluster, proxyPayloadFromState({
        proxyMode: 'custom',
        httpProxy: 'http://proxy:3129',
        httpsProxy: '',
        noProxy: 'localhost,.svc',
    })), true);
    assert.equal(proxySettingsChanged(cluster, { mode: 'auto' }), true);
    assert.equal(proxySettingsChanged(null, { mode: 'auto' }), false);
    assert.equal(proxySettingsChanged(null, { mode: 'custom', httpProxy: 'http://proxy:3128' }), true);
});

test('plannedStorageVolumeName uses the actual name or the storage auto-name', () => {
    assert.equal(plannedStorageVolumeName({ storageKind: 'local-disk', storageName: 'team-models' }), 'team-models');
    assert.equal(plannedStorageVolumeName({ storageKind: 'local-disk', storageName: '' }), 'storage-local-disk');
    assert.equal(plannedStorageVolumeName({ storageKind: 'nfs', storageName: '  ' }), 'storage-nfs');
    assert.equal(plannedStorageVolumeName({ storageKind: 'none' }), null);
    // An explicit storageVolumeRef override is preserved when storageName is blank.
    assert.equal(
        plannedStorageVolumeName({ storageKind: 'local-disk', storageName: '', storageVolumeRef: 'team-models' }),
        'team-models',
    );
});

test('resume only drops the key for a missing or forbidden draft', () => {
    assert.equal(shouldClearResumeOnLoadError({ status: 404 }), true);
    assert.equal(shouldClearResumeOnLoadError({ status: 403 }), true);
    assert.equal(shouldClearResumeOnLoadError({ status: 500 }), false);
    assert.equal(shouldClearResumeOnLoadError({ status: 504 }), false);
    assert.equal(shouldClearResumeOnLoadError(new Error('network down')), false);
});

test('execution failure actions preserve 403 and block a live run', () => {
    assert.deepEqual(executionFailureAction({ code: 'execution_in_progress' }), {
        blocked: true,
        markFailed: false,
        clearRun: false,
        reclass: false,
        refreshSplit: false,
        reloadLedger: false,
        reason: 'in_progress',
    });
    assert.equal(executionFailureAction({ status: 403 }).reclass, true);
    assert.equal(executionFailureAction({ status: 403 }).clearRun, false);
    assert.equal(executionFailureAction({ code: 'kubernetes_permission_denied' }).clearRun, false);
    assert.equal(executionFailureAction({ code: 'operation_blocked' }).reclass, true);
    assert.equal(executionFailureAction({ status: 401 }).clearRun, true);
    assert.equal(executionFailureAction({ status: 504 }).clearRun, true);
    assert.equal(executionFailureAction({ status: 502 }).clearRun, true);
    assert.equal(executionFailureAction({ code: 'execution_token_invalid' }).reloadLedger, true);
    assert.equal(executionFailureAction({ code: 'permission_check_stale' }).refreshSplit, true);
    assert.deepEqual(executionFailureAction({ code: 'user_secret_required' }), {
        blocked: false,
        markFailed: true,
        clearRun: false,
        reclass: false,
        refreshSplit: false,
        reloadLedger: false,
        reason: 'secret_required',
    });
});

test('verify failure actions block a live run and refresh incomplete markers', () => {
    assert.deepEqual(verificationFailureAction({ code: 'execution_in_progress' }), {
        blocked: true,
        retainRun: true,
        refreshHandoff: false,
    });
    assert.equal(verificationFailureAction({ code: 'admin_handoff_incomplete' }).refreshHandoff, true);
    assert.equal(verificationFailureAction({ code: 'admin_handoff_stale' }).refreshHandoff, true);
    assert.equal(verificationFailureAction({ code: 'admin_handoff_unconfirmed' }).refreshHandoff, true);
});

test('versionCheckBlocks treats forbidden as a warning but blocks credentials and reachability errors', () => {
    assert.equal(versionCheckBlocks({ reachable: false, reason: 'forbidden' }), false);
    assert.equal(versionCheckBlocks({ reachable: false, reason: 'unauthorized' }), true);
    assert.equal(versionCheckBlocks({ reachable: false, reason: 'unreachable' }), true);
    assert.equal(versionCheckBlocks({ reachable: false }), true);
    assert.equal(versionCheckBlocks({ reachable: true, supported: false, version: '1.28' }), true);
    assert.equal(versionCheckBlocks({ reachable: true, supported: true }), false);
    assert.match(versionCheckMessage({ reachable: false, reason: 'unauthorized' }), /invalid or expired/);
});

test('resumeStepForPlan picks execute, review, the remembered step or General Settings', () => {
    assert.equal(resumeStepForPlan(STORED_PLAN, {}), 'review');
    assert.equal(resumeStepForPlan(STORED_PLAN, { finished: true }), 'execute');
    assert.equal(resumeStepForPlan(null, { hasCluster: true }), 'basics');
    assert.equal(resumeStepForPlan(null, {}), 'basics');
    // A partial plan (Storage not configured) must not jump to Review.
    const partial = { storage: { kind: 'none' } };
    assert.equal(resumeStepForPlan(partial, {}), 'basics');
    assert.equal(resumeStepForPlan(partial, { lastStep: 'gateway' }), 'gateway');
    assert.equal(resumeStepForPlan(partial, { lastStep: 'onboard' }), 'onboard');
    assert.equal(resumeStepForPlan(partial, { lastStep: 'basics' }), 'basics');
    assert.equal(resumeStepForPlan(partial, { lastStep: 'review' }), 'basics');
    assert.equal(resumeStepForPlan(partial, { lastStep: 'proxy' }), 'basics');
    // A draft remembered past onboarding without a plan reopens Onboard so
    // its inspection and initial plan are saved before Gateway.
    assert.equal(resumeStepForPlan(null, { lastStep: 'gateway' }), 'onboard');
    assert.equal(resumeStepForPlan(null, { lastStep: 'storage' }), 'onboard');
    assert.equal(resumeStepForPlan(null, { lastStep: 'onboard' }), 'onboard');
    assert.equal(resumeStepForPlan(null, { lastStep: 'basics' }), 'basics');
});

test('resume key round-trips through storage and clears', () => {
    const storage = memoryStorage();
    saveResumeDraftId('cluster-1', storage);
    saveResumeStep('storage', storage);
    assert.equal(loadResumeDraftId(storage), 'cluster-1');
    assert.equal(loadResumeStep(storage), 'storage');
    assert.equal(storage.snapshot()[RESUME_STORAGE_KEY], 'cluster-1');
    assert.equal(storage.snapshot()[RESUME_STEP_KEY], 'storage');
    saveResumeStep('onboard', storage);
    assert.equal(loadResumeStep(storage), 'onboard');
    clearResumeState(storage);
    assert.equal(loadResumeDraftId(storage), null);
    assert.equal(loadResumeStep(storage), null);
    const stale = memoryStorage({ [RESUME_STEP_KEY]: 'proxy' });
    assert.equal(loadResumeStep(stale), null);
    const ignored = memoryStorage();
    saveResumeStep('proxy', ignored);
    assert.equal(loadResumeStep(ignored), null);
});

test('resume key tolerates missing or throwing storage', () => {
    assert.equal(loadResumeDraftId(undefined), null);
    assert.equal(loadResumeStep(undefined), null);
    const throwing = {
        getItem() { throw new Error('blocked'); },
        setItem() { throw new Error('blocked'); },
        removeItem() { throw new Error('blocked'); },
    };
    assert.equal(loadResumeDraftId(throwing), null);
    assert.equal(loadResumeStep(throwing), null);
    assert.doesNotThrow(() => saveResumeDraftId('id', throwing));
    assert.doesNotThrow(() => saveResumeStep('storage', throwing));
    assert.doesNotThrow(() => clearResumeDraftId(throwing));
    assert.doesNotThrow(() => clearResumeState(throwing));
});

test('execution token survives a refresh per cluster and clears', () => {
    const storage = memoryStorage();
    saveExecutionToken('cluster-1', 'run-token', storage);
    assert.equal(loadExecutionToken('cluster-1', storage), 'run-token');
    assert.equal(storage.snapshot()[`${EXECUTION_TOKEN_KEY_PREFIX}cluster-1`], 'run-token');
    assert.equal(loadExecutionToken('cluster-2', storage), null);
    clearExecutionToken('cluster-1', storage);
    assert.equal(loadExecutionToken('cluster-1', storage), null);
    assert.equal(loadExecutionToken(undefined, storage), null);
    assert.doesNotThrow(() => saveExecutionToken(undefined, 'token', storage));
});

const FULL_STATE = {
    clusterId: 'cluster-1',
    lensNamespace: 'lens-system-cluster-1',
    gatewayProvider: 'istio',
    gatewayPort: '30080',
    gatewayPublicUrl: '10.0.0.5',
    gatewayAuthzHost: 'lens.example.com',
    inotifyMaxUserInstances: '4096',
    routerVersion: 'router-v1',
    gieVersion: 'gie-v1',
    ippVersion: 'ipp-v1',
    acceleratorVendors: [{ id: 'intel', profileId: 'intel-gpu' }],
    selectedAccelerators: { intel: ['plugin'] },
    storageKind: 'local-disk',
    storageVolumeId: 'storage-abc12345',
    storageCapacity: '100Gi',
    storageName: 'team-models',
    hostPath: '/data/models',
    prewarmEnabled: true,
    repoId: 'org/model',
    revision: 'main',
    secretNamespace: 'team-a',
    secretName: 'hf-token-abc',
    hfToken: 'hf_test',
};

test('planFromWizardState emits a valid plan with gateway defaults and the cache', () => {
    const plan = planFromWizardState(FULL_STATE);
    assert.equal(plan.gateway.provider, 'istio');
    assert.equal(plan.gateway.namespace, 'lens-system-cluster-1');
    assert.equal(plan.gateway.name, GATEWAY_DEFAULTS.name);
    assert.equal(plan.gateway.port, 30080);
    assert.deepEqual(plan.accelerators, [
        { vendor: 'intel', model: null, mode: 'plugin', operator: null, profile: 'intel-gpu', rbac: [] },
    ]);
    assert.equal(plan.storage.kind, 'local-disk');
    assert.equal(plan.storage.volumeId, 'storage-abc12345');
    assert.deepEqual(plan.storage.purposes, ['model-cache']);
    assert.equal(plan.modelCache.enabled, true);
    assert.equal(plan.modelCache.storageVolumeRef, 'team-models');
    assert.equal(plan.hfTokenSecret.secretNamespace, 'lens-system-cluster-1');
    // Lens creates the Secret under its fixed namespace-stable name; a stale
    // typed name must never reach the API for a create-secret plan.
    assert.equal(plan.hfTokenSecret.tokenSource, 'create-secret');
    assert.equal(plan.hfTokenSecret.secretName, 'lens-hf-token');
    assert.equal(plan.runtime.inotifyLimit, 4096);
    assert.equal(plan.stack.imagePrepullEnabled, true);
    assert.equal(plan.stack.routerVersion, 'router-v1');
    assert.equal(plan.stack.gieVersion, 'gie-v1');
    assert.equal(plan.stack.ippVersion, 'ipp-v1');
});

test('planFromWizardState keeps the unified lens namespace on later saves', () => {
    const plan = planFromWizardState({ ...FULL_STATE, lensNamespace: 'team-lens' });
    assert.equal(plan.gateway.namespace, 'team-lens');
    // Without an explicit lens namespace the wizard derives lens-system-<id>.
    assert.equal(planFromWizardState({ ...FULL_STATE, lensNamespace: '' }).gateway.namespace, 'lens-system-cluster-1');
});

test('one lens namespace drives every namespaced component and a distinct gateway namespace survives re-edits', () => {
    const stale = {
        ...FULL_STATE,
        gatewayNamespace: 'old-gateway',
        secretNamespace: 'llm-d-bench-storage-cluster-1',
        secretNamespaceMode: 'existing',
        storageNamespace: 'lens-storage-cluster-1',
        storageNamespaceMode: 'existing',
        monitoringNamespace: 'lens-monitoring-cluster-1',
    };
    const assertLensScoped = (namespace) => (plan) => {
        assert.equal(plan.lensNamespace, namespace);
        assert.equal(plan.storage.namespace, namespace);
        assert.equal(plan.hfTokenSecret.secretNamespace, namespace);
        // The monitoring namespace is independent and keeps the user's value.
        assert.equal(plan.monitoring.namespace, 'lens-monitoring-cluster-1');
        assert.equal(plan.monitoring.grafanaNamespace, 'lens-monitoring-cluster-1');
        assert.equal(plan.stack.imagesNamespace, namespace);
    };

    const first = planFromWizardState({ ...stale, lensNamespace: 'my-lens' });
    assertLensScoped('my-lens')(first);
    // A distinct explicit Gateway namespace is preserved across Lens edits.
    assert.equal(first.gateway.namespace, 'old-gateway');
    assert.equal(first.lensNamespaceMode, 'create');

    // Editing the Step 1 field again must immediately move every lens-scoped component.
    const second = planFromWizardState({ ...stale, lensNamespace: 'my-lens-2' });
    assertLensScoped('my-lens-2')(second);
    assert.equal(second.gateway.namespace, 'old-gateway');

    // An empty Gateway namespace follows the Lens namespace.
    const follow = planFromWizardState({ ...stale, gatewayNamespace: '', lensNamespace: 'my-lens' });
    assert.equal(follow.gateway.namespace, 'my-lens');
    assert.equal(follow.lensNamespaceMode, 'create');

    // The plan builder also carries the field so the backend cannot substitute
    // the cluster-id default for the plan.
    assert.equal(first.lensNamespace, 'my-lens');
    assert.equal(planConfigFromWizardState({ ...stale, lensNamespace: 'my-lens' }).lensNamespace, 'my-lens');
    assert.equal(
        planConfigFromWizardState({ ...stale, gatewayNamespace: '', lensNamespace: 'my-lens' }).gateway.namespace,
        'my-lens',
    );
    assert.equal(
        planConfigFromWizardState({ ...stale, lensNamespace: 'my-lens' }).gateway.namespace,
        'old-gateway',
    );
});

test('resolveLensNamespace keeps the draft record namespace across reloads', () => {
    // A draft registered with the user's value wins even before a plan exists.
    assert.equal(resolveLensNamespace({ cluster: { id: 'cluster-1', lensNamespace: 'my-lens' } }), 'my-lens');
    // A stored plan supplies it when the cluster payload is partial.
    assert.equal(
        resolveLensNamespace({ cluster: { id: 'cluster-1' }, plan: { lensNamespace: 'plan-lens' } }),
        'plan-lens',
    );
    // Only a cluster with neither value falls back to lens-system-<id>.
    assert.equal(resolveLensNamespace({ cluster: { id: 'cluster-1' } }), 'lens-system-cluster-1');
});

test('discarding an unusable draft clears only a generated or untouched namespace', () => {
    const generated = defaultLensNamespace('draft-123');
    assert.deepEqual(
        namespaceStateAfterDraftDiscard({ lensNamespace: generated, lensNamespaceTouched: false, draftId: 'draft-123' }),
        { lensNamespace: '', lensNamespaceTouched: false },
    );
    assert.deepEqual(
        namespaceStateAfterDraftDiscard({ lensNamespace: generated, lensNamespaceTouched: true, draftId: 'draft-123' }),
        { lensNamespace: '', lensNamespaceTouched: false },
    );
    assert.deepEqual(
        namespaceStateAfterDraftDiscard({ lensNamespace: 'team-lens', lensNamespaceTouched: true, draftId: 'draft-123' }),
        { lensNamespace: 'team-lens', lensNamespaceTouched: true },
    );
    assert.deepEqual(
        namespaceStateAfterDraftDiscard({ lensNamespace: '', lensNamespaceTouched: false, draftId: null }),
        { lensNamespace: '', lensNamespaceTouched: false },
    );
});

test('lensNamespaceValidationError mirrors backend DNS/protected/pool rules', () => {
    assert.equal(lensNamespaceValidationError(''), 'Lens namespace is required.');
    assert.match(lensNamespaceValidationError('Bad_NS'), /DNS-1123/);
    assert.match(lensNamespaceValidationError('a'.repeat(64)), /63/);
    assert.match(lensNamespaceValidationError('kube-system'), /protected/);
    assert.match(lensNamespaceValidationError('lens-deploy-01'), /reserved/);
    // The kubeconfig's own namespace is allowed even when it is protected.
    assert.equal(lensNamespaceValidationError('kube-system', { kubeconfigNamespace: 'kube-system' }), '');
    assert.equal(lensNamespaceValidationError('my-lens'), '');
});

test('existing external HF secrets keep their explicit namespace and name', () => {
    const plan = planConfigFromWizardState({
        ...FULL_STATE,
        lensNamespace: 'my-lens',
        hfTokenExternal: true,
        secretNamespace: 'team-secrets',
        secretName: 'shared-hf-token',
        secretNamespaceMode: 'create',
    });
    assert.equal(plan.hfTokenSecret.tokenSource, 'existing-secret:shared-hf-token');
    assert.equal(plan.hfTokenSecret.secretNamespace, 'team-secrets');
    assert.equal(plan.hfTokenSecret.secretNamespaceMode, 'existing');
    assert.equal(hfTokenSecretValid({ ...FULL_STATE, lensNamespace: 'my-lens', hfTokenExternal: true, secretNamespace: 'team-secrets' }), true);
    assert.equal(hfTokenSecretValid({ ...FULL_STATE, lensNamespace: 'my-lens', hfTokenExternal: true, secretNamespace: '' }), false);
});

test('CreateClusterWizard disables and persists the namespace on a pristine draft only', () => {
    const source = readFileSync(new URL('./CreateClusterWizard.jsx', import.meta.url), 'utf8');
    assert.match(source, /const lensNamespaceImmutable = Boolean\(/);
    assert.match(source, /disabled=\{lensNamespaceImmutable\}/);
    assert.match(source, /The Lens namespace is fixed once the cluster is finalized or its plan starts executing/);
    assert.match(source, /if \(nameChanged\) patchBody\.name = nextName;/);
    assert.match(source, /if \(descriptionChanged\) patchBody\.description = nextDescription;/);
    assert.match(source, /if \(namespacePatch\) patchBody\.lensNamespace = nextLensNamespace;/);
    assert.match(source, /body: JSON\.stringify\(patchBody\)/);
    assert.match(source, /setCluster\(patched\.cluster\)/);
    assert.match(source, /if \('plan' in patched\)\s*\{\s*setPlan\(patched\.plan \|\| null\);\s*setPlanHash\(patched\.planHash \|\| null\);/);
    assert.match(source, /The Lens namespace changed, but the plan could not be reloaded/);
});

test('planFromWizardState references the actual storage volume name', () => {
    const named = planFromWizardState({ ...FULL_STATE, storageName: 'team-models' });
    assert.equal(named.modelCache.storageVolumeRef, 'team-models');
    const autoNamed = planFromWizardState({ ...FULL_STATE, storageName: '' });
    assert.equal(autoNamed.modelCache.storageVolumeRef, 'storage-local-disk');
    assert.notEqual(autoNamed.modelCache.storageVolumeRef, 'model-cache');
});

test('planFromWizardState keeps early steps valid by deferring storage and cache', () => {
    const early = planConfigFromWizardState({
        ...FULL_STATE,
        storageCapacity: '',
        prewarmEnabled: true,
    });
    assert.deepEqual(early.storage, { kind: 'none' });
    assert.equal(early.modelCache.enabled, false);
    assert.equal(early.modelCache.storageVolumeRef, null);
    // The plan still carries the gateway/secret fields the backend requires.
    assert.equal(early.gateway.provider, 'istio');
    assert.equal(early.hfTokenSecret.secretNamespace, 'lens-system-cluster-1');
});

test('planFromWizardState places the HF secret in the lens namespace', () => {
    const plan = planFromWizardState({ ...FULL_STATE, secretNamespace: '' });
    assert.equal(plan.hfTokenSecret.secretNamespace, 'lens-system-cluster-1');
    assert.equal(plan.hfTokenSecret.secretNamespaceMode, 'create');
});

test('storageStepValid requires the path and capacity for each kind', () => {
    assert.equal(storageStepValid({ storageKind: 'local-disk', hostPath: '/data', storageCapacity: '1Gi' }), true);
    assert.equal(storageStepValid({ storageKind: 'local-disk', hostPath: 'data', storageCapacity: '1Gi' }), false);
    assert.equal(storageStepValid({ storageKind: 'local-disk', hostPath: '/data', storageCapacity: '1G' }), false);
    assert.equal(storageStepValid({ storageKind: 'nfs', nfsServer: 'nfs', nfsPath: '/export', storageCapacity: '1Ti' }), true);
    assert.equal(storageStepValid({ storageKind: 'nfs', nfsServer: '', nfsPath: '/export', storageCapacity: '1Ti' }), false);
});

test('wizardStepCanAdvance encodes each step gate', () => {
    const base = {
        name: 'cluster',
        lensNamespace: 'lens-system',
        onboardProvider: 'kubernetes',
        file: {},
        proxyMode: 'auto',
        gatewayProvider: 'istio',
        gatewayAuthzHost: 'lens',
        selectedAccelerators: { intel: ['dra'] },
        hfToken: 'hf',
        secretNamespace: 'ns',
        secretName: 'name',
        prewarmEnabled: false,
        storageKind: 'local-disk',
        storageCapacity: '1Gi',
        hostPath: '/data',
        permissionsSufficient: true,
        permissionsFresh: true,
    };
    for (const step of ['basics', 'onboard', 'gateway', 'accelerator', 'versions', 'storage', 'review']) {
        assert.equal(wizardStepCanAdvance(step, base), true, step);
    }
    assert.equal(wizardStepCanAdvance('execute', base), false);
    assert.equal(wizardStepCanAdvance('basics', { ...base, file: null, clusterId: 'c1' }), true);
    assert.equal(wizardStepCanAdvance('basics', { ...base, file: null }), true);
    assert.equal(wizardStepCanAdvance('basics', { ...base, lensNamespace: '' }), false);
    assert.equal(wizardStepCanAdvance('basics', { ...base, lensNamespace: '   ' }), false);
    assert.equal(wizardStepCanAdvance('basics', { ...base, lensNamespace: 'team-lens' }), true);
    assert.equal(wizardStepCanAdvance('proxy', base), false);
    assert.equal(
        wizardStepCanAdvance('basics', { ...base, proxyMode: 'custom', httpProxy: '', httpsProxy: '', noProxy: '' }),
        false,
    );
    assert.equal(wizardStepCanAdvance('basics', { ...base, proxyMode: 'custom', httpProxy: '   ' }), false);
    assert.equal(wizardStepCanAdvance('basics', { ...base, proxyMode: 'custom', httpProxy: 'http://proxy:3128' }), true);
    assert.equal(wizardStepCanAdvance('basics', { ...base, proxyMode: 'custom', noProxy: 'localhost,.svc' }), true);
    assert.equal(wizardStepCanAdvance('onboard', { ...base, file: null, clusterId: null }), false);
    assert.equal(wizardStepCanAdvance('onboard', { ...base, file: null, clusterId: 'c1' }), true);
    assert.equal(wizardStepCanAdvance('onboard', { ...base, file: {} }), true);
    assert.equal(wizardStepCanAdvance('onboard', { ...base, onboardProvider: 'openshift' }), false);
    assert.equal(wizardStepCanAdvance('onboard', { ...base, onboardProvider: 'unknown' }), false);
    const withoutProvider = { ...base };
    delete withoutProvider.onboardProvider;
    assert.equal(wizardStepCanAdvance('onboard', withoutProvider), true);
    assert.equal(wizardStepCanAdvance('accelerator', { ...base, selectedAccelerators: {} }), false);
    assert.equal(wizardStepCanAdvance('accelerator', { ...base, selectedAccelerators: { intel: [] } }), false);
    assert.equal(wizardStepCanAdvance('accelerator', { ...base, selectedAccelerators: undefined }), false);
    assert.equal(wizardStepCanAdvance('accelerator', { ...base, selectedAccelerators: { intel: ['dra'] } }), true);
    assert.equal(wizardStepCanAdvance('accelerator', { ...base, selectedAccelerators: {}, acceleratorsReused: true }), true);
    assert.equal(wizardStepCanAdvance('storage', { ...base, hfToken: '' }), false);
    assert.equal(wizardStepCanAdvance('storage', { ...base, storageCapacity: 'bad' }), false);
    assert.equal(wizardStepCanAdvance('storage', { ...base, prewarmEnabled: true, repoId: '' }), false);
    assert.equal(wizardStepCanAdvance('storage', { ...base, prewarmEnabled: true, repoId: 'org/model', revision: 'main' }), true);
    assert.equal(wizardStepCanAdvance('review', { ...base, permissionsFresh: false }), false);
    assert.equal(wizardStepCanAdvance('review', { ...base, hfToken: '' }), false);
    assert.equal(wizardStepCanAdvance('review', { ...base, hfToken: '', hfTokenSaved: true }), true);
    assert.equal(wizardStepCanAdvance('review', { ...base, hfToken: '', hfTokenExternal: true }), true);
    assert.equal(wizardStepCanAdvance('review', { ...base, hfToken: '', executionCompleted: true }), true);
    assert.equal(
        wizardStepCanAdvance('review', {
            ...base,
            hfToken: '',
            hasExecutionToken: true,
            operationLedger: { 'cache.hf-secret': 'user_done' },
        }),
        true,
    );
    assert.equal(
        wizardStepCanAdvance('review', {
            ...base,
            hfToken: '',
            hasExecutionToken: false,
            operationLedger: { 'cache.hf-secret': 'user_done' },
        }),
        false,
    );
});

test('hfTokenSecretValid accepts typed, draft-saved, or external secrets', () => {
    const base = { secretNamespace: 'ns', secretName: 'hf-token-1' };
    assert.equal(hfTokenSecretValid(base), false);
    assert.equal(hfTokenSecretValid({ ...base, hfToken: '   ' }), false);
    assert.equal(hfTokenSecretValid({ ...base, hfToken: 'hf_abc' }), true);
    assert.equal(hfTokenSecretValid({ ...base, hfTokenSaved: true }), true);
    assert.equal(hfTokenSecretValid({ ...base, hfTokenExternal: true }), true);
    assert.equal(hfTokenSecretValid({ secretNamespace: '', secretName: 'hf-token-1', hfTokenSaved: true }), false);
    // A create-secret plan uses the fixed name, so an empty typed name is fine;
    // an external Secret still needs one.
    assert.equal(hfTokenSecretValid({ secretNamespace: 'ns', secretName: '', hfTokenSaved: true }), true);
    assert.equal(
        hfTokenSecretValid({ secretNamespace: 'ns', secretName: '', hfTokenExternal: true, hfToken: 'hf_abc' }),
        false,
    );
});

test('a create-secret plan always uses the fixed namespace-stable HF Secret name', () => {
    const plan = planConfigFromWizardState({
        ...FULL_STATE,
        hfTokenExternal: false,
        secretName: 'my-own-token',
    });
    assert.equal(plan.hfTokenSecret.tokenSource, 'create-secret');
    assert.equal(plan.hfTokenSecret.secretName, 'lens-hf-token');
});

test('an existing-secret plan keeps the user-chosen HF Secret name', () => {
    const plan = planConfigFromWizardState({
        ...FULL_STATE,
        hfTokenExternal: true,
        secretNamespace: 'team-secrets',
        secretName: 'shared-hf-token',
    });
    assert.equal(plan.hfTokenSecret.tokenSource, 'existing-secret:shared-hf-token');
    assert.equal(plan.hfTokenSecret.secretName, 'shared-hf-token');
});

test('the wizard and edit modal show the create-secret name read-only with the reuse hint', () => {
    const wizardSource = readFileSync(new URL('./CreateClusterWizard.jsx', import.meta.url), 'utf8');
    assert.match(wizardSource, /value=\{hfTokenExternal \? secretName : LENS_HF_SECRET_NAME\}/);
    assert.match(wizardSource, /disabled=\{!hfTokenExternal\}/);
    assert.match(
        wizardSource,
        /Fixed per Lens namespace so a reused namespace needs no administrator\./,
    );

    const modalSource = readFileSync(new URL('./EditClusterModal.jsx', import.meta.url), 'utf8');
    assert.match(modalSource, /value=\{effectiveHfTokenName\}/);
    assert.match(modalSource, /disabled=\{busy \|\| !hfTokenExternal\}/);
    assert.match(modalSource, /name: effectiveHfTokenName/);
    assert.match(
        modalSource,
        /Fixed per Lens namespace so a reused namespace needs no administrator\./,
    );
});

test('the edit modal accepts a blank existing Prometheus URL', () => {
    const modalSource = readFileSync(new URL('./EditClusterModal.jsx', import.meta.url), 'utf8');
    // Blank is meaningful for existing mode: the backend discovers the in-cluster
    // Prometheus Service and port-forwards to it. Only a typed URL is validated.
    assert.match(
        modalSource,
        /validateMonitoringUrl\(prometheusUrl, 'Prometheus URL'\)/,
    );
    // A cleared URL is sent as null, not an empty string.
    assert.match(modalSource, /monitoringPatch\.prometheusUrl = trimmedPromUrl \|\| null/);
    assert.doesNotMatch(modalSource, /Prometheus URL is required when using existing monitoring/);
    assert.doesNotMatch(modalSource, /id="edit-monitoring-prometheus-url"[\s\S]{0,400}\brequired\b/);
});

test('hfTokenSatisfiedForRun honors typed, saved, external, completed, and active-run ledger state', () => {
    assert.equal(hfTokenSatisfiedForRun({}), false);
    assert.equal(hfTokenSatisfiedForRun({ hfToken: '   ' }), false);
    assert.equal(hfTokenSatisfiedForRun({ hfToken: 'hf_abc' }), true);
    assert.equal(hfTokenSatisfiedForRun({ hfTokenSaved: true }), true);
    assert.equal(hfTokenSatisfiedForRun({ hfTokenExternal: true }), true);
    assert.equal(hfTokenSatisfiedForRun({ executionCompleted: true }), true);
    assert.equal(
        hfTokenSatisfiedForRun({
            hasExecutionToken: true,
            operationLedger: { 'cache.hf-secret': 'user_done' },
        }),
        true,
    );
    assert.equal(
        hfTokenSatisfiedForRun({
            hasExecutionToken: false,
            operationLedger: { 'cache.hf-secret': 'user_done' },
        }),
        false,
    );
    assert.equal(
        hfTokenSatisfiedForRun({
            hasExecutionToken: true,
            operationLedger: { 'cache.hf-secret': 'failed' },
        }),
        false,
    );
});


test('operation execution requires a token after admin verification', () => {
    assert.equal(canExecuteOperationRun({ reportStatus: 'ready' }), true);
    assert.equal(canExecuteOperationRun({ reportStatus: 'blocked', adminVerified: true, hasToken: true }), false);
    assert.equal(canExecuteOperationRun({ reportStatus: 'admin_required', adminVerified: true, hasToken: false }), false);
    assert.equal(canExecuteOperationRun({ reportStatus: 'admin_required', adminVerified: true, hasToken: true }), true);
    assert.equal(canExecuteOperationRun({ reportStatus: 'admin_required', adminVerified: false, hasToken: true }), false);
    assert.equal(canExecuteOperationRun({ reportStatus: 'ready', busy: true }), false);
});

test('operation ledger is reused only for a live token and cleared on plan change', () => {
    const ledger = { 'gateway.manifests': 'user_done' };
    assert.deepEqual(operationLedgerForRun(ledger, { hasToken: true }), ledger);
    assert.deepEqual(operationLedgerForRun(ledger, { hasToken: false }), {});
    assert.equal(planInvalidatesRun('plan-a', 'plan-b'), true);
    assert.equal(planInvalidatesRun('plan-a', 'plan-a'), false);
    assert.equal(planInvalidatesRun(null, 'plan-a'), false);
});


test('verify refreshes the ledger for a new token and preserves a 403 re-split token', () => {
    assert.equal(verifyRefreshesOperationLedger(null, 'token-b'), true);
    assert.equal(verifyRefreshesOperationLedger('token-a', 'token-b'), true);
    assert.equal(verifyRefreshesOperationLedger('token-a', 'token-a'), false);
    assert.equal(verifyRefreshesOperationLedger('token-a', null), false);
});


test('fresh verify ledger drives operation progress instead of stale operations', () => {
    const report = {
        userOperations: [
            { id: 'gateway.manifests', title: 'Gateway' },
            { id: 'storage.pvc', title: 'Storage claim' },
        ],
    };
    const stale = { 'gateway.manifests': 'user_done', 'storage.pvc': 'user_done' };
    const fresh = { 'gateway.manifests': 'admin_done' };

    assert.deepEqual(operationProgressForLedger(report, stale).map((item) => item.state), ['done', 'done']);
    assert.deepEqual(operationProgressForLedger(report, fresh).map((item) => item.state), ['done', 'pending']);
});


test('verified pool-only handoff is complete and does not auto-verify again', () => {
    const handoff = {
        status: 'complete',
        adminOperations: [{ id: 'namespace-pool.admin', executor: 'admin', title: 'Deployment namespace pool' }],
        remainingOperations: [],
        marker: { status: 'complete', verified: true },
    };
    const ledger = { 'namespace-pool.admin': 'admin_done' };
    assert.deepEqual(operationProgressForLedger(handoff, ledger).map((item) => item.state), ['done']);
    assert.deepEqual(operationProgressForLedger(handoff, {}).map((item) => item.state), ['pending']);
    assert.equal(shouldAutoVerifyHandoff(handoff, { hasToken: true, ledger }), false);
    assert.equal(shouldAutoVerifyHandoff(handoff, { hasToken: true, ledger: {} }), true);
});


test('resume is disabled while verify or resume is busy', () => {
    const ready = {
        hasFailedOperation: true,
        permissionsSufficient: true,
        hasSecretInput: true,
    };
    assert.equal(canResumeOperationRun(ready), true);
    assert.equal(canResumeOperationRun({ ...ready, busy: true }), false);
    assert.equal(canResumeOperationRun({ ...ready, executionBlocked: true }), false);
    assert.equal(canResumeOperationRun({ ...ready, hasSecretInput: false }), false);
});


test('verify hitting a live run waits and preserves the run', () => {
    assert.equal(verificationBlocksRun({ code: 'execution_in_progress' }), true);
    assert.equal(verificationBlocksRun({ code: 'admin_handoff_incomplete' }), false);
});


test('stale completion timestamp does not look like a completed current run', () => {
    assert.equal(executionCompletedForPlan({ planHash: 'plan-a', executionCompletedAt: '2026-01-01T00:00:00Z' }), false);
    assert.equal(
        executionCompletedForPlan({
            planHash: 'plan-a',
            executionCompletedAt: '2026-01-01T00:00:00Z',
            executionCompletedPlanHash: 'plan-b',
        }),
        false,
    );
    assert.equal(
        executionCompletedForPlan({
            planHash: 'plan-a',
            executionCompletedAt: '2026-01-01T00:00:00Z',
            executionCompletedPlanHash: 'plan-a',
        }),
        true,
    );
});


test('resume gate lets the StrictMode remount win and clear loading once', () => {
    const gate = createResumeGate();
    const first = gate.begin();
    const second = gate.begin();
    assert.equal(gate.isCurrent(first), false);
    assert.equal(gate.isCurrent(second), true);
});

test('a blocked report loads a handoff only when it has admin operations', () => {
    assert.equal(shouldLoadHandoff({ status: 'admin_required', adminOperations: [{ id: 'gateway' }] }), true);
    assert.equal(shouldLoadHandoff({ status: 'blocked', adminOperations: [{ id: 'gateway' }] }), true);
    assert.equal(shouldLoadHandoff({ status: 'blocked', adminOperations: [] }), false);
    assert.equal(shouldLoadHandoff({ status: 'ready', adminOperations: [{ id: 'gateway' }] }), false);
});

test('resumed plan keeps hash-relevant hidden fields on a later save', () => {
    const fields = planToWizardFields(STORED_PLAN);
    const plan = planFromWizardState({ ...FULL_STATE, ...fields });
    assert.equal(plan.gateway.serviceType, 'NodePort');
    assert.equal(plan.storage.volumeId, 'storage-abc12345');
    assert.equal(plan.modelCache.entryId, 'mc-abc123');
    assert.equal(plan.modelCache.storageVolumeRef, 'team-models');
    assert.equal(plan.stack.lwsVersion, 'lws-v1');
});


test('admin verification requires a complete marker and no remaining operations', () => {
    assert.equal(adminVerificationReady(null), false);
    assert.equal(adminVerificationReady({ status: 'partial', remainingOperations: [], marker: { verified: true } }), false);
    assert.equal(adminVerificationReady({ status: 'complete', remainingOperations: ['gateway'], marker: { verified: true } }), false);
    assert.equal(adminVerificationReady({ status: 'complete', remainingOperations: [], marker: { verified: true } }), true);
});

test('remaining admin work keeps Execute and Resume disabled even with a token', () => {
    const adminVerified = adminVerificationReady({
        status: 'partial',
        remainingOperations: ['gateway.manifests'],
        marker: { verified: true },
    });
    assert.equal(adminVerified, false);
    assert.equal(
        canExecuteOperationRun({ reportStatus: 'admin_required', adminVerified, hasToken: true }),
        false,
    );
    assert.equal(
        canResumeOperationRun({
            hasFailedOperation: true,
            permissionsSufficient: adminVerified,
            hasSecretInput: true,
        }),
        false,
    );
});


test('Preflight needs a saved plan, idle state and a secret input', () => {
    const ready = {
        hasCluster: true,
        planHash: 'plan-hash',
        hasSecretInput: true,
        permissionBusy: false,
        handoffBusy: false,
        resumeBusy: false,
        finishing: false,
        executionBlocked: false,
    };
    assert.equal(canRunPreflight(ready), true);
    assert.equal(canRunPreflight({ ...ready, hasCluster: false }), false);
    assert.equal(canRunPreflight({ ...ready, planHash: null }), false);
    assert.equal(canRunPreflight({ ...ready, hasSecretInput: false }), false);
    assert.equal(canRunPreflight({ ...ready, permissionBusy: true }), false);
    assert.equal(canRunPreflight({ ...ready, handoffBusy: true }), false);
    assert.equal(canRunPreflight({ ...ready, resumeBusy: true }), false);
    assert.equal(canRunPreflight({ ...ready, finishing: true }), false);
    assert.equal(canRunPreflight({ ...ready, executionBlocked: true }), false);
});

test('canNavigateBackFromExecute allows Back when idle and blocks while busy or finished', () => {
    assert.equal(canNavigateBackFromExecute(), true);
    assert.equal(canNavigateBackFromExecute({ finished: true }), false);
    assert.equal(canNavigateBackFromExecute({ finishing: true }), false);
    assert.equal(canNavigateBackFromExecute({ cancelling: true }), false);
    assert.equal(canNavigateBackFromExecute({ permissionBusy: true }), false);
    assert.equal(canNavigateBackFromExecute({ handoffBusy: true }), false);
    assert.equal(canNavigateBackFromExecute({ executionBlocked: true }), false);
});

test('nextExecutionCompleted is preserved for an unchanged plan and cleared by a plan change', () => {
    assert.equal(nextExecutionCompleted(true, 'old', 'new'), false);
    assert.equal(nextExecutionCompleted(true, 'same', 'same'), true);
    assert.equal(nextExecutionCompleted(false, 'old', 'new'), false);
});

test('only resuming to an unfinished Execute step auto-runs the permission check', () => {
    assert.equal(shouldAutoCheckResumedPlan({ hasPlan: true, finished: false, resumeStep: 'execute' }), true);
    assert.equal(shouldAutoCheckResumedPlan({ hasPlan: true, finished: true, resumeStep: 'execute' }), false);
    assert.equal(shouldAutoCheckResumedPlan({ hasPlan: false, finished: false, resumeStep: 'execute' }), false);
    assert.equal(shouldAutoCheckResumedPlan({ hasPlan: true, finished: false, resumeStep: 'review' }), false);
    assert.equal(shouldAutoCheckResumedPlan({ hasPlan: true, finished: false, resumeStep: 'storage' }), false);
    assert.equal(shouldAutoCheckResumedPlan({ hasPlan: true, finished: false, resumeStep: 'onboard' }), false);
});

test('Review step is a pure plan preview and Execute owns permission preflight UI', () => {
    const source = readFileSync(new URL('./CreateClusterWizard.jsx', import.meta.url), 'utf8');
    assert.match(source, /\{\s*id:\s*'review',\s*label:\s*'Review'\s*\}/);
    assert.equal(source.includes('Review and permissions'), false);
    assert.equal(source.split('<PermissionHandoffPanel').length - 1, 1);

    const reviewStart = source.indexOf('{stepId === \'review\' && (');
    const executeStart = source.indexOf('{stepId === \'execute\' && (');
    assert.ok(reviewStart > 0 && executeStart > reviewStart);
    const reviewSection = source.slice(reviewStart, executeStart);
    // The plan and the existing-component report are tabs of one panel now.
    assert.match(reviewSection, /role="tablist"/);
    // The Review step shows all four effective namespaces with explicit labels.
    assert.match(reviewSection, /<ReviewRow icon=\{Boxes\} label="Namespaces">/);
    for (const label of ['Lens namespace', 'Gateway namespace', 'Prometheus namespace', 'Grafana namespace']) {
        assert.match(reviewSection, new RegExp(`label: '${label}'`));
    }
    assert.match(reviewSection, /plan\?\.lensNamespace/);
    assert.match(reviewSection, /plan\?\.lens_namespace/);
    assert.match(reviewSection, /cluster\?\.id \? defaultLensNamespace\(cluster\.id\) : ''/);
    assert.match(reviewSection, /const gatewayNs = plan\?\.gateway\?\.namespace \|\| gatewayNamespace\.trim\(\) \|\| lensNs;/);
    assert.match(reviewSection, /const prometheusNs = mon\.namespace \|\| effectiveMonitoringNamespace \|\| lensNs;/);
    assert.match(reviewSection, /const grafanaNs = mon\.grafanaNamespace \|\| effectiveGrafanaNamespace \|\| prometheusNs;/);
    // Grafana is always listed, even when it shares the Prometheus namespace.
    assert.equal(reviewSection.includes('grafanaNs !== prometheusNs'), false);
    assert.equal(reviewSection.includes('grafanaNs !== ns'), false);
    assert.equal(reviewSection.includes('Plan summary'), false);
    assert.equal(reviewSection.includes('PermissionHandoffPanel'), false);
    assert.equal(reviewSection.includes('permissionError'), false);
    assert.equal(reviewSection.includes('permissionBusy'), false);
    assert.equal(reviewSection.includes('permissionReady'), false);
    assert.equal(reviewSection.includes('llmDRepoPath'), false);

    const executeSection = source.slice(executeStart);
    assert.match(executeSection, /<PermissionHandoffPanel/);
    assert.match(executeSection, /onEditSecretNamespace=/);
    assert.match(executeSection, /onRecheck=/);
    assert.equal(executeSection.includes('onVerify='), false);
    assert.equal(source.includes('verifyHandoff'), false);
    assert.match(executeSection, /Checking permissions…/);
    assert.equal(source.split('permissionsSufficient: !permissionBlocked && (permissionReady || adminVerified)').length - 1, 2);
});

test('Review shows the plan and the existing-component report as tabs of one panel', () => {
    const source = readFileSync(new URL('./CreateClusterWizard.jsx', import.meta.url), 'utf8');

    assert.match(
        source,
        /const REVIEW_TABS = \[\s*\{ id: 'plan', label: 'Plan' \},\s*\{ id: 'components', label: 'Existing components' \},\s*\];/,
    );
    assert.match(source, /const \[reviewTab, setReviewTab\] = useState\('plan'\);/);
    assert.match(
        source,
        /const nextTab = REVIEW_TABS\[nextIndex\];\s*setReviewTab\(nextTab\.id\);\s*reviewTabRefs\.current\[nextTab\.id\]\?\.focus\(\);/,
    );

    const reviewStart = source.indexOf('{stepId === \'review\' && (');
    const executeStart = source.indexOf('{stepId === \'execute\' && (');
    assert.ok(reviewStart > 0 && executeStart > reviewStart);
    const reviewSection = source.slice(reviewStart, executeStart);

    // One tablist and one shared panel replaces the two stacked panels.
    assert.equal(reviewSection.split('role="tablist"').length - 1, 1);
    // The two tabs come from one role="tab" button rendered per REVIEW_TABS entry.
    assert.equal(reviewSection.split('{REVIEW_TABS.map((tab) =>').length - 1, 1);
    assert.equal(reviewSection.split('role="tab"').length - 1, 1);
    assert.equal(reviewSection.split('role="tabpanel"').length - 1, 1);
    assert.match(reviewSection, /id="wizard-review-panel"/);
    assert.equal(reviewSection.includes('aria-labelledby={`wizard-review-tab-${reviewTab}`}'), true);
    assert.equal(reviewSection.includes('aria-controls="wizard-review-panel"'), true);
    assert.equal(reviewSection.includes('tabIndex={selected ? 0 : -1}'), true);
    assert.equal(reviewSection.includes('onKeyDown={handleReviewTabKeyDown}'), true);
    assert.equal(reviewSection.includes('aria-label="Plan and existing components"'), true);

    // The plan tab precedes the components tab, and each branch owns its own rows.
    const planBranch = reviewSection.indexOf("reviewTab === 'plan'");
    const namespacesRow = reviewSection.indexOf('<ReviewRow icon={Boxes} label="Namespaces">');
    const componentsBranch = reviewSection.indexOf("reviewTab === 'components'");
    const componentList = reviewSection.indexOf('(componentReport.components || []).map(');
    const poolRow = reviewSection.indexOf('componentReport.pool &&');
    assert.ok(planBranch > 0 && planBranch < namespacesRow);
    assert.ok(namespacesRow < componentsBranch);
    assert.ok(componentsBranch < componentList);
    assert.ok(componentList < poolRow);

    // Re-detect lives inside the components tab only.
    assert.equal(reviewSection.split('Re-detect').length - 1, 1);
    const redetect = reviewSection.indexOf('Re-detect');
    assert.ok(redetect > componentsBranch);

    assert.equal(reviewSection.includes('No components detected.'), true);
    assert.equal(reviewSection.includes('Existing component detection'), false);
    assert.equal(reviewSection.includes('Provisioning plan'), false);
});

test('Execute step stacks numbered Permissions and Setup substeps without tabs', () => {
    const source = readFileSync(new URL('./CreateClusterWizard.jsx', import.meta.url), 'utf8');
    for (const removed of [
        'EXECUTE_TABS', 'executeTab', 'handleExecuteTabKeyDown', 'showPermissionsTab',
        'Permissions tab', "? 'setup' : 'permissions'",
    ]) assert.equal(source.includes(removed), false);

    const executeStart = source.indexOf('{stepId === \'execute\' && (');
    assert.ok(executeStart > 0);
    const executeSection = source.slice(executeStart);
    for (const removed of ['role="tablist"', 'role="tab"', 'role="tabpanel"', 'wizard-execute-panel']) {
        assert.equal(executeSection.includes(removed), false);
    }

    const permissionsLegend = executeSection.indexOf('<SubStepLegend number="1">Orchestration permissions</SubStepLegend>');
    const setupLegend = executeSection.indexOf('<SubStepLegend number="2">Lens setup</SubStepLegend>');
    assert.ok(permissionsLegend > 0 && setupLegend > permissionsLegend);
    assert.equal(executeSection.split('<SubStepLegend number=').length - 1, 2);
    const noticeStart = executeSection.indexOf('{executionCompleted && !finished && (');
    assert.ok(noticeStart > 0 && noticeStart < permissionsLegend);

    const permissionsSlice = executeSection.slice(permissionsLegend, setupLegend);
    assert.match(permissionsSlice, /<PermissionHandoffPanel/);
    assert.match(permissionsSlice, /Checking permissions…/);
    assert.match(permissionsSlice, /onEditSecretNamespace=/);
    assert.match(permissionsSlice, /onRecheck=/);
    assert.equal(permissionsSlice.includes('onVerify='), false);
    assert.match(permissionsSlice, /componentDetectionBlocked && \(/);
    assert.match(permissionsSlice, /executeBlocker && \(/);
    assert.match(permissionsSlice, /Click Execute to finalize the cluster without re-running completed steps\./);
    assert.equal(permissionsSlice.includes('Lens setup progress'), false);
    assert.equal(permissionsSlice.includes('<ExecutionProgressDetail'), false);

    const setupSlice = executeSection.slice(setupLegend);
    assert.equal(setupSlice.includes('PanelHeading'), false);   // heading text and icon were removed by request
    assert.match(setupSlice, /finishStatus\.length > 0/);
    assert.match(setupSlice, /<ExecutionProgressDetail/);
    assert.match(setupSlice, /!showSetupProgress && \(/);
    assert.match(setupSlice, /Waiting for the permission check to finish\./);
    assert.equal(setupSlice.includes('User operations for this plan already completed'), false);
    assert.equal(setupSlice.includes('<PermissionHandoffPanel'), false);
    assert.equal(setupSlice.includes('executeBlocker'), false);

    assert.match(source, /const reviewPermissions = \(\) => revealExecuteSection\(permissionsSectionRef, \{ focus: true \}\);/);
    assert.equal((setupSlice.match(/onClick=\{reviewPermissions\}/g) || []).length, 2);
    assert.match(source, /ref=\{permissionsSectionRef\}\s*tabIndex=\{-1\}/);

    assert.match(source, /revealExecuteSection\(setupSectionRef, \{ focus: true \}\);\s*setFinishing\(true\);/);
    assert.match(
        source,
        /if \(stepId !== 'execute'\) \{\s*prevSetupProgressRef\.current = false;\s*return;\s*\}/,
    );
    assert.match(
        source,
        /const wasSetupProgress = prevSetupProgressRef\.current;\s*prevSetupProgressRef\.current = showSetupProgress;\s*if \(showSetupProgress && !wasSetupProgress\) \{\s*revealExecuteSection\(setupSectionRef\);\s*\}/,
    );
    assert.match(
        source,
        /const permissionNeedsAttention = !finished && \(\s*permissionBusy\s*\|\| handoffBusy\s*\|\| resumeBusy/,
    );
});

test('CreateClusterWizard defines the General Settings step with tabs and keeps kubeconfig out of General Settings', () => {
    const source = readFileSync(new URL('./CreateClusterWizard.jsx', import.meta.url), 'utf8');
    assert.match(source, /\{\s*id:\s*'basics',\s*label:\s*'General Settings'\s*\}/);
    assert.match(source, /\{\s*id:\s*'onboard',\s*label:\s*'Onboard cluster'\s*\}/);
    assert.match(source, /\{\s*id:\s*'review',\s*label:\s*'Review'\s*\}/);
    assert.match(source, /\{\s*id:\s*'execute',\s*label:\s*'Execute'\s*\}/);
    assert.match(source, /const GENERAL_TABS = \[\s*\{ id: 'general', label: 'General' \},\s*\{ id: 'proxy', label: 'Proxy' \},\s*\{ id: 'advanced', label: 'Advanced' \},\s*\];/);
    assert.match(source, /const \[generalTab, setGeneralTab\] = useState\('general'\);/);

    const basicsStart = source.indexOf('{stepId === \'basics\' && (');
    const onboardStart = source.indexOf('{stepId === \'onboard\' && (');
    const gatewayStart = source.indexOf('{stepId === \'gateway\' && (');
    assert.ok(basicsStart > 0 && onboardStart > basicsStart && gatewayStart > onboardStart);

    const basicsSection = source.slice(basicsStart, onboardStart);
    assert.match(basicsSection, /<section aria-label="General Settings"/);
    assert.match(basicsSection, /role="tablist"/);
    assert.match(basicsSection, /role="tab"/);
    assert.match(basicsSection, /role="tabpanel"/);
    assert.match(basicsSection, />Lens cluster name</);
    assert.match(basicsSection, /Lens namespace[\s\S]*Description/);
    assert.match(basicsSection, /tabIndex=\{selected \? 0 : -1\}/);
    assert.match(basicsSection, /onKeyDown=\{handleGeneralTabKeyDown\}/);
    assert.match(source, /event\.key === 'ArrowRight'/);
    assert.match(source, /event\.key === 'ArrowLeft'/);
    assert.match(source, /event\.key === 'Home'/);
    assert.match(source, /event\.key === 'End'/);
    assert.match(basicsSection, /name="proxy-mode"/);
    assert.match(basicsSection, /id="proxy-mode-auto"/);
    assert.match(basicsSection, /<label htmlFor="proxy-mode-auto"[^>]*>\s*Auto-detect this cluster&apos;s proxy \(recommended\)\s*<\/label>\s*<HelpTooltip label="Auto-detect proxy help"/);
    assert.match(basicsSection, /id="wizard-http-proxy"/);
    assert.match(basicsSection, /id="wizard-https-proxy"/);
    assert.match(basicsSection, /id="wizard-no-proxy"/);
    assert.match(basicsSection, /generalTab === 'proxy'/);
    assert.match(basicsSection, /id="wizard-inotify-limit"/);
    assert.match(basicsSection, /Node inotify limit \(fs\.inotify\.max_user_instances\)/);
    assert.equal(basicsSection.includes('wizard-kubeconfig-file'), false);
    assert.equal(source.includes('aria-label="Basic Info"'), false);
    assert.equal(source.includes('aria-label="Network Proxy"'), false);

    const onboardSection = source.slice(onboardStart, gatewayStart);
    assert.match(onboardSection, /<section aria-label="Onboard cluster">/);
    assert.match(onboardSection, /ONBOARD_PROVIDERS\.map/);
    assert.match(onboardSection, /Coming soon/);
    assert.match(onboardSection, /\{cluster \? \(/);
    assert.equal(onboardSection.includes('cluster && !file'), false);
    assert.match(onboardSection, /id="wizard-kubeconfig-file"/);
    const browseLabel = onboardSection.match(/<label htmlFor="wizard-kubeconfig-file"[^>]*>Browse<\/label>/);
    assert.ok(browseLabel);
    assert.match(browseLabel[0], /border-sky-500\/40/);
    assert.match(browseLabel[0], /text-sky-600/);
    assert.match(browseLabel[0], /hover:bg-sky-500\/10/);
    assert.match(browseLabel[0], /dark:border-sky-400\/40/);
    assert.match(browseLabel[0], /dark:text-sky-400/);
    assert.match(browseLabel[0], /dark:hover:bg-sky-400\/10/);
    assert.equal(browseLabel[0].includes('emerald'), false);
    assert.match(onboardSection, /BootstrapNodesPanel/);

    const versionsStart = source.indexOf('{stepId === \'versions\' && (');
    assert.ok(versionsStart > gatewayStart);
    const gatewaySection = source.slice(gatewayStart, versionsStart);
    assert.match(gatewaySection, /GATEWAY_PROVIDERS\.map/);
    assert.match(gatewaySection, /name="wizard-gateway-provider"/);
    assert.match(gatewaySection, /<div key=\{provider\.id\} title=\{provider\.disabled \? 'Not supported yet' : undefined\}>/);
    assert.equal(gatewaySection.includes('badge='), false);
    assert.equal(gatewaySection.includes('<option value="istio">'), false);
    assert.match(gatewaySection, /<section aria-label="Gateway">/);
    assert.match(gatewaySection, /<SubStepLegend number="1">/);
    assert.match(gatewaySection, /Customize gateway/);
    assert.match(gatewaySection, /aria-expanded=\{gatewayCustomizeOpen\}/);
    assert.match(gatewaySection, /aria-controls="wizard-gateway-customize-panel"/);
    assert.equal(gatewaySection.includes('wizard-inotify-limit'), false);
    assert.equal(source.includes('aria-label="Model gateway"'), false);
});

test('CreateClusterWizard accelerator step splits accelerator and device plugin substeps', () => {
    const source = readFileSync(new URL('./CreateClusterWizard.jsx', import.meta.url), 'utf8');
    const start = source.indexOf('{stepId === \'accelerator\' && (');
    const end = source.indexOf('{stepId === \'storage\' && (');
    assert.ok(start > 0 && end > start);
    const section = source.slice(start, end);
    assert.match(section, /<section aria-label="Accelerator">/);
    assert.match(section, /<SubStepLegend number="1">Select accelerator<\/SubStepLegend>/);
    assert.match(section, /<SubStepLegend number="2">Select device plugin<\/SubStepLegend>/);
    assert.match(section, /reuse\.accelerators \? \(/);
    assert.match(section, /acceleratorVendors\.map\(\(vendor\)/);
    assert.match(section, /variant="tile"/);
    assert.equal(section.includes('Select every accelerator this cluster hosts'), false);
    assert.match(section, /icon=\{ACCELERATOR_VENDOR_ICONS\[vendor\.id\]\}/);
    assert.match(section, /iconClassName=\{ACCELERATOR_VENDOR_ICON_CLASS\[vendor\.id\]\}/);
    assert.match(section, /Coming soon/);
    assert.match(section, /selectedAcceleratorIds\.length > 0/);
    assert.match(section, /<FormError message="Select at least one accelerator\." \/>/);
    assert.match(section, /selectedAcceleratorIds\.map\(\(vendorId\)/);
    assert.match(section, /<Radio\s+variant="card"/);
    assert.match(section, /name=\{`wizard-accelerator-mode-\$\{vendorId\}`\}/);
    assert.match(section, /checked=\{selectedModes\.includes\(mode\)\}/);
    assert.match(section, /\[vendorId\]: \[mode\]/);
    assert.match(
        section,
        /label=\{\(\s*<span className="inline-flex items-center gap-1\.5">\s*\{ACCESS_MODE_LABEL\[mode\] \|\| mode\}/,
    );
    assert.match(section, /event\.preventDefault\(\);\s*event\.stopPropagation\(\);/);
    assert.match(section, /align="start"/);
    assert.equal(section.includes('absolute right-2 top-2 z-10'), false);
    assert.match(section, /ACCELERATOR_MODE_HELP\[vendorId\]\?\.\[mode\]/);
    assert.match(section, /<HelpTooltip/);
    assert.match(section, /Official docs/);
    assert.match(section, /target="_blank"/);
    assert.match(section, /rel="noopener noreferrer"/);
    assert.equal(source.includes('DRA (Dynamic Resource Allocation)'), false);
    assert.match(
        source,
        /const \[selectedAccelerators, setSelectedAccelerators\] = useState\(\s*\(\) => defaultSelectedAccelerators\(ACCELERATOR_VENDORS, accessModesForVendor\),?\s*\);/,
    );
    assert.match(source, /acceleratorsReused: Boolean\(reuse\.accelerators\),/);
});

test('CreateClusterWizard storage step merges storage, model cache, and pre-download substeps', () => {
    const source = readFileSync(new URL('./CreateClusterWizard.jsx', import.meta.url), 'utf8');
    const start = source.indexOf('{stepId === \'storage\' && (');
    const end = source.indexOf('{stepId === \'review\' && (');
    assert.ok(start > 0 && end > start);
    const section = source.slice(start, end);
    assert.match(section, /<section aria-label="Model Storage">/);
    assert.match(section, /<SubStepLegend number="1">[\s\S]*?Configure storage[\s\S]*?<\/SubStepLegend>/);
    assert.match(section, /<SubStepLegend number="2">[\s\S]*?Configure HF token[\s\S]*?<\/SubStepLegend>/);
    assert.match(section, /<SubStepNumber number="3" \/>/);
    assert.match(section, /Pre-download a model <span className="font-normal text-theme-muted">\(optional\)<\/span>/);
    assert.ok(section.indexOf('Configure storage') < section.indexOf('Configure HF token'));
    assert.ok(section.indexOf('Configure HF token') < section.indexOf('Pre-download a model'));
    assert.match(section, /<HelpTooltip label="Configure storage help"/);
    assert.match(section, /<HelpTooltip label="Configure HF token help"/);
    assert.match(section, /<HelpTooltip label="Pre-download help"/);
    assert.match(section, /id="wizard-storage-kind"/);
    assert.match(section, /id="wizard-storage-capacity"/);
    assert.match(section, /id="wizard-hf-token"/);
    assert.match(section, /id="wizard-prewarm-panel"/);
    assert.match(section, /aria-expanded=\{prewarmEnabled\}/);
    assert.match(section, /hidden=\{!prewarmEnabled\}/);
    assert.equal(section.includes('wizard-prewarm-enabled'), false);
    assert.equal(section.includes('Also pre-download (prewarm)'), false);
    assert.equal(source.includes('MODEL_CACHE_STEP_INDEX'), false);
    assert.equal(STEPS.some((step) => step.id === 'modelCache'), false);
    assert.equal(STEPS.find((step) => step.id === 'storage').label, 'Model Storage');
});

test('llm-d stack step splits model server, stack confirmation, and observability substeps', () => {
    assert.deepEqual(MODEL_SERVERS, [
        { id: 'vllm', label: 'vLLM', disabled: false },
        { id: 'vllm-omni', label: 'vLLM-omni', disabled: true },
        { id: 'sglang', label: 'SGLang', disabled: true },
    ]);
    assert.equal(DEFAULT_MODEL_SERVER, 'vllm');
    assert.equal(planFromWizardState({ ...FULL_STATE, modelServer: 'sglang' }).stack.modelServer, undefined);
    assert.equal(wizardStepCanAdvance('versions', { ...FULL_STATE, modelServer: 'vllm' }), true);
    const source = readFileSync(new URL('./CreateClusterWizard.jsx', import.meta.url), 'utf8');
    const start = source.indexOf('{stepId === \'versions\' && (');
    const end = source.indexOf('{stepId === \'accelerator\' && (');
    assert.ok(start > 0 && end > start);
    const section = source.slice(start, end);
    assert.match(section, /<section aria-label="llm-d stack">/);
    assert.match(section, /<SubStepLegend number="1">Select model server<\/SubStepLegend>/);
    assert.match(section, /<SubStepLegend number="2">\s*<span className="flex items-center gap-1\.5">\s*Confirm llm-d stack\s*<HelpTooltip label="Confirm llm-d stack help"/);
    assert.match(section, /<HelpTooltip label=\{`\$\{group\.title\} help`\}/);
    assert.match(section, /Leave empty to use the hardware profile default\./);
    assert.match(section, /editableRuntimeImage: true/);
    assert.match(section, /vLLM runtime image/);
    assert.match(section, /aria-label="Edit vLLM runtime image"/);
    assert.match(section, /setVllmImageEditing\(true\)/);
    assert.match(section, /FormError message=\{vllmImageError\}/);
    assert.match(section, /selectedDefaultImageRows/);
    assert.match(section, /selectedDefaultImageRows\.length > 1/);
    assert.doesNotMatch(section, /selectedModelServerRows/);
    assert.doesNotMatch(section, /vllmEffectiveImage/);
    assert.doesNotMatch(section, /vLLM image \(optional\)/);
    assert.doesNotMatch(section, /border-t border-theme-border pt-3/);
    assert.doesNotMatch(section, /<p className="text-xs text-theme-muted">\s*These versions are fixed/);
    assert.doesNotMatch(section, /<p className="text-xs text-theme-muted">\s*Leave empty to use the hardware profile default/);
    assert.doesNotMatch(section, /<p className="text-xs text-theme-muted">\s*Lens reuses a healthy Prometheus/);
    assert.doesNotMatch(section, /<p className="mt-1 text-xs text-theme-muted">\s*Namespace of the Prometheus stack/);
    assert.doesNotMatch(section, /<p className="mt-1 text-xs text-theme-muted">\s*Namespace of Grafana/);
    assert.match(section, /<SubStepLegend number="3">\s*<span className="flex items-center gap-1\.5">\s*Configure observability\s*<HelpTooltip label="Configure observability help"/);
    assert.ok(section.indexOf('Select model server') < section.indexOf('Confirm llm-d stack'));
    assert.ok(section.indexOf('Confirm llm-d stack') < section.indexOf('Configure observability'));
    assert.match(section, /MODEL_SERVERS\.map\(\(server\)/);
    assert.match(section, /variant="card"/);
    assert.match(section, /name="wizard-model-server"/);
    assert.match(section, /checked=\{modelServer === server\.id\}/);
    assert.match(section, /disabled=\{server\.disabled\}/);
    assert.match(section, /icon=\{MODEL_SERVER_ICONS\[server\.id\]\}/);
    assert.match(section, /Not supported yet/);
    assert.match(section, /id="wizard-vllm-image"/);
    assert.match(section, /Reset to default/);
    assert.match(section, /vllmImageValidationError\(wizardState\)/);
    assert.match(section, /Lens reuses a healthy Prometheus\/Grafana stack in the chosen namespaces/);
    assert.match(section, /Namespace of the Prometheus stack\. Defaults to the Lens namespace/);
    assert.match(section, /Lens dashboards use its sidecar label\./);
    assert.match(source, /monitoringValidationError\(wizardState\)/);
    assert.match(source, /const \[monitoringCustomOpen, setMonitoringCustomOpen\] = useState\(false\);/);
    assert.match(section, /aria-expanded=\{monitoringCustomOpen\}/);
    assert.match(section, /aria-controls="wizard-monitoring-custom-panel"/);
    assert.match(section, /<div id="wizard-monitoring-custom-panel" hidden=\{!monitoringCustomOpen\} className="space-y-3 pt-2">/);
    assert.match(section, /Custom <span className="font-normal text-theme-muted">\(optional\)<\/span>/);
    assert.match(section, /Custom values need attention/);
    // The collapsed header flags custom-only errors and otherwise summarizes the
    // derived values; both pure mappings are unit-tested further below.
    assert.match(
        section,
        /\{!monitoringCustomOpen && monitoringCustomError && \(\s*<span className="flex items-center gap-1 text-xs font-medium text-amber-700 dark:text-amber-300">\s*<AlertTriangle size=\{13\} aria-hidden="true" \/>\s*Custom values need attention/,
    );
    assert.match(
        section,
        /\{!monitoringCustomOpen && !monitoringCustomError && \(\s*<span className="min-w-0 truncate text-xs font-normal text-theme-muted">\s*\{monitoringCustomSummary\}/,
    );
    const panelStart = section.indexOf('id="wizard-monitoring-custom-panel"');
    const panelEnd = section.indexOf('<FormError message={monitoringError}', panelStart);
    assert.ok(panelStart > 0 && panelEnd > panelStart);
    const panel = section.slice(panelStart, panelEnd);
    for (const id of ['wizard-monitoring-host', 'wizard-prometheus-node-port', 'wizard-grafana-node-port', 'wizard-install-accelerator-exporters']) {
        assert.ok(panel.includes(`id="${id}"`), `${id} lives in the Custom panel`);
    }
    // The exporters checkbox opts into the brand accent for its checked colour:
    // twMerge drops the shared Checkbox default accent-emerald-600 once a className
    // is supplied, so light mode renders the brand blue; the wizard's scoped dark
    // --brand-accent keeps it sky-400 (unchanged).
    assert.match(
        panel,
        /<Checkbox\s+id="wizard-install-accelerator-exporters"[\s\S]*?label="Co-install accelerator exporters for selected GPUs"\s+className="accent-\[var\(--brand-accent\)\]"/,
    );
    const namespaceGrid = section.slice(section.indexOf('id="wizard-monitoring-namespace"'), panelStart);
    assert.equal(namespaceGrid.includes('wizard-monitoring-host'), false);
    assert.ok(section.indexOf('id="wizard-monitoring-namespace"') < panelStart);
    // The aggregate error must follow the panel close, the wrapper close, the
    // space-y-3 close and the ReuseSummary ternary. Anchoring the boundary makes
    // the guard fail if the FormError drifts inside the collapsed panel.
    assert.match(
        section.slice(panelStart, panelEnd),
        /<\/div>\s*<\/div>\s*<\/div>\s*\)\}\s*$/,
    );
    assert.match(
        section,
        /label: 'llm-d-router \(chart \/ EPP \/ P\/D sidecar\)',\s*value: stackVersions\?\.llm_d_router,\s*deploymentScoped: true,/,
    );
    assert.match(
        section,
        /label: 'Inference Payload Processor',\s*value: stackVersions\?\.llm_d_inference_payload_processor,\s*componentKey: 'ipp',\s*reuseKey: 'ipp',/,
    );
    assert.match(source, /const \[vllmImageEditing, setVllmImageEditing\] = useState\(false\);/);
    assert.match(source, /const \[modelServer, setModelServer\] = useState\(DEFAULT_MODEL_SERVER\);/);
    assert.match(source, /const MODEL_SERVER_ICONS = \{/);
    assert.match(source, /function VllmMark/);
    assert.match(source, /function SglangMark/);
});

test('CreateClusterWizard persists proxy from General Settings through create or patch', () => {
    const source = readFileSync(new URL('./CreateClusterWizard.jsx', import.meta.url), 'utf8');
    assert.match(source, /const proxyPayload = proxyPayloadFromState\(/);
    assert.match(source, /body\.append\('proxy', JSON\.stringify\(proxyPayload\)\);/);
    assert.match(source, /const proxyChanged = proxySettingsChanged\(cluster, proxyPayload\);/);
    assert.match(source, /if \(proxyChanged\) patchBody\.proxy = proxyPayload;/);
    assert.equal(source.includes('saveClusterProxy'), false);
    assert.equal(source.includes('stepIndex === 2'), false);
});

test('CreateClusterWizard persists draft HF token on save/inline and omits stale resume warning', () => {
    const source = readFileSync(new URL('./CreateClusterWizard.jsx', import.meta.url), 'utf8');
    assert.equal(source.includes('It is not restored on resume.'), false);
    assert.match(source, /saveDraftHfToken\(/);
    assert.match(source, /Saved for this draft/);
    assert.match(source, /autoComplete="new-password"/);
    assert.match(source, /if \(operation\?\.secretCopy\) return undefined;/);
    assert.match(source, /action\.reason === 'secret_required'/);
    assert.match(
        source,
        /const wizardState = \{[\s\S]*operationLedger,[\s\S]*hasExecutionToken: Boolean\(executionToken\),[\s\S]*executionCompleted,/,
    );
});

test('the unified Lens namespace drives the HF secret while handoff prefers the kubeconfig namespace', () => {
    const plan = planFromWizardState({
        ...FULL_STATE,
        secretNamespace: '',
        kubeconfigNamespace: 'lens-edit',
    });
    assert.equal(plan.hfTokenSecret.secretNamespace, 'lens-system-cluster-1');
    assert.equal(plan.hfTokenSecret.secretNamespaceMode, 'create');
    // The completion marker must be readable by the edit identity, so the
    // handoff prefers the kubeconfig's own namespace over the Lens namespace.
    assert.equal(plan.handoff.namespace, 'lens-edit');

    // Legacy per-step namespace state cannot move the secret out of the Lens namespace.
    const customHandoff = planFromWizardState({
        ...FULL_STATE,
        secretNamespace: 'lens-edit',
        secretNamespaceMode: 'existing',
        kubeconfigNamespace: 'lens-edit',
        handoffNamespace: 'custom-handoff',
    });
    assert.equal(customHandoff.hfTokenSecret.secretNamespace, 'lens-system-cluster-1');
    assert.equal(customHandoff.hfTokenSecret.secretNamespaceMode, 'create');
    assert.equal(customHandoff.handoff.namespace, 'custom-handoff');

    const restored = planToWizardFields(customHandoff);
    assert.equal(restored.secretNamespaceMode, 'create');
    assert.equal(restored.handoffNamespace, 'custom-handoff');
});

test('shouldAutoVerifyHandoff triggers once until token and admin_done ledger are present', () => {
    const complete = {
        status: 'complete',
        adminOperations: ['gateway.namespace', 'gateway.manifests'],
        remainingOperations: [],
        marker: { status: 'complete', verified: true },
    };
    assert.equal(shouldAutoVerifyHandoff(null), false);
    assert.equal(shouldAutoVerifyHandoff({ ...complete, status: 'partial' }), false);
    assert.equal(shouldAutoVerifyHandoff({ ...complete, remainingOperations: ['gateway.manifests'] }), false);
    assert.equal(shouldAutoVerifyHandoff(complete, { hasToken: false, ledger: {} }), true);
    assert.equal(
        shouldAutoVerifyHandoff(complete, {
            hasToken: true,
            ledger: { 'gateway.namespace': 'admin_done', 'gateway.manifests': 'failed_permission' },
        }),
        true,
    );
    assert.equal(
        shouldAutoVerifyHandoff(complete, {
            hasToken: true,
            ledger: { 'gateway.namespace': 'admin_done', 'gateway.manifests': 'admin_done' },
        }),
        false,
    );
    // force: true re-verifies a complete marker even when token + ledger are already present,
    // but never fires on non-complete or remaining-operation handoffs.
    assert.equal(
        shouldAutoVerifyHandoff(complete, {
            hasToken: true,
            ledger: { 'gateway.namespace': 'admin_done', 'gateway.manifests': 'admin_done' },
            force: true,
        }),
        true,
    );
    for (const status of ['missing', 'partial', 'stale']) {
        assert.equal(
            shouldAutoVerifyHandoff({ ...complete, status }, { hasToken: true, ledger: {}, force: true }),
            false,
        );
    }
    assert.equal(
        shouldAutoVerifyHandoff(
            { ...complete, remainingOperations: ['gateway.manifests'] },
            { hasToken: true, ledger: {}, force: true },
        ),
        false,
    );
});

test('handoffFallbackFromVerifyError maps verify error codes to non-ready handoff states', () => {
    const priorStatus = {
        status: 'complete',
        adminOperations: ['gateway.namespace', 'gateway.manifests'],
        remainingOperations: [],
        marker: { namespace: 'lens-edit', name: 'lens-admin-handoff-plan', status: 'complete', verified: true },
    };
    const cases = [
        ['admin_handoff_stale', 'stale'],
        ['admin_handoff_unconfirmed', 'unconfirmed'],
        ['admin_handoff_unknown', 'unknown'],
        ['admin_handoff_incomplete', 'partial'],
    ];
    for (const [code, expectedStatus] of cases) {
        const fallback = handoffFallbackFromVerifyError(
            { code },
            priorStatus,
            {
                adminOperations: ['gateway.namespace', 'gateway.manifests'],
                remainingOperations: ['gateway.manifests'],
                marker: { namespace: 'lens-edit', name: 'lens-admin-handoff-plan', status: expectedStatus, verified: false },
            },
        );
        assert.equal(fallback.status, expectedStatus);
        assert.equal(adminVerificationReady(fallback), false);
        assert.deepEqual(fallback.adminOperations, ['gateway.namespace', 'gateway.manifests']);
        assert.deepEqual(fallback.remainingOperations, ['gateway.manifests']);
        assert.equal(fallback.marker.name, 'lens-admin-handoff-plan');
        assert.equal(fallback.marker.status, expectedStatus);
        assert.equal(fallback.marker.verified, false);
    }
});

test('operationDone and operationProgressForLedger treat detection-satisfied operations as done', () => {
    assert.equal(operationDone({ 'monitoring.stack': 'satisfied_detection' }, 'monitoring.stack'), true);
    assert.equal(operationDone({ 'monitoring.stack': 'failed' }, 'monitoring.stack'), false);

    const report = {
        adminOperations: [{ id: 'monitoring.stack', title: 'Install monitoring' }],
        userOperations: [{ id: 'cache.hf-secret', title: 'Write the HF token Secret' }],
    };
    const progress = operationProgressForLedger(report, {
        'monitoring.stack': 'satisfied_detection',
        'cache.hf-secret': 'user_done',
    });
    assert.deepEqual(progress.map((row) => [row.key, row.state]), [
        ['monitoring.stack', 'done'],
        ['cache.hf-secret', 'done'],
    ]);
});

test('operationProgressForLedger includes deduplicated admin and user operations', () => {
    const report = {
        adminOperations: [
            { id: 'gateway.namespace', title: 'Create the gateway namespace' },
            { id: 'gateway.manifests', title: 'Apply the shared inference Gateway' },
        ],
        userOperations: [
            { id: 'gateway.manifests', title: 'Apply the shared inference Gateway' },
            { id: 'cache.hf-secret', title: 'Write the HF token Secret' },
        ],
    };
    const beforeVerify = operationProgressForLedger(report, {});
    assert.deepEqual(beforeVerify.map((row) => [row.key, row.state]), [
        ['gateway.namespace', 'pending'],
        ['gateway.manifests', 'pending'],
        ['cache.hf-secret', 'pending'],
    ]);

    const afterVerify = operationProgressForLedger(report, {
        'gateway.namespace': 'admin_done',
        'gateway.manifests': 'admin_done',
    });
    assert.deepEqual(afterVerify.map((row) => [row.key, row.state]), [
        ['gateway.namespace', 'done'],
        ['gateway.manifests', 'done'],
        ['cache.hf-secret', 'pending'],
    ]);
});

test('planToWizardFields restores custom storageName across cache modes and edge cases', () => {
    assert.equal(
        planToWizardFields({
            storage: { kind: 'local-disk' },
            model_cache: { enabled: false, storage_volume_ref: '  custom-cache  ' },
        }).storageName,
        'custom-cache',
    );
    assert.equal(
        planToWizardFields({
            storage: { kind: 'dynamic-pvc' },
            modelCache: { enabled: false, storageVolumeRef: 'pvc-models' },
        }).storageName,
        'pvc-models',
    );
    assert.equal(
        planToWizardFields({
            storage: { kind: 'none' },
            modelCache: { enabled: true, storageVolumeRef: 'stale-models' },
        }).storageName,
        undefined,
    );
    assert.equal(
        planToWizardFields({
            storage: { kind: 'local-disk' },
            modelCache: { enabled: true },
        }).storageName,
        undefined,
    );
});

test('planToWizardFields leaves auto-named storageName blank and preserves cross-kind literals', () => {
    assert.equal(
        planToWizardFields({
            storage: { kind: 'local-disk' },
            modelCache: { storageVolumeRef: 'storage-local-disk' },
        }).storageName,
        '',
    );
    assert.equal(
        planToWizardFields({
            storage: { kind: 'nfs' },
            modelCache: { storageVolumeRef: 'storage-nfs' },
        }).storageName,
        '',
    );
    assert.equal(
        planToWizardFields({
            storage: { kind: 'local-disk' },
            modelCache: { storageVolumeRef: 'storage-nfs' },
        }).storageName,
        'storage-nfs',
    );
});

test('resumed storageName recomputes auto-name on kind switch or clearing custom name', () => {
    const autoFields = planToWizardFields({
        ...STORED_PLAN,
        storage: { ...STORED_PLAN.storage, kind: 'local-disk' },
        modelCache: { ...STORED_PLAN.modelCache, storageVolumeRef: 'storage-local-disk' },
    });
    assert.equal(autoFields.storageName, '');
    const switchedPlan = planFromWizardState({
        ...FULL_STATE,
        ...autoFields,
        storageKind: 'nfs',
        nfsServer: '10.0.0.2',
        nfsPath: '/exports/models',
    });
    assert.equal(switchedPlan.modelCache.storageVolumeRef, 'storage-nfs');

    const customFields = planToWizardFields(STORED_PLAN);
    assert.equal(customFields.storageName, 'team-models');
    assert.equal(
        planFromWizardState({ ...FULL_STATE, ...customFields, storageName: '' }).modelCache.storageVolumeRef,
        'storage-local-disk',
    );
    assert.equal(
        planFromWizardState({ ...FULL_STATE, ...customFields, storageName: '   ' }).modelCache.storageVolumeRef,
        'storage-local-disk',
    );
});

test('planSyncFromPermissionReport extracts aligned plan, hashes, and planChanged flag', () => {
    const alignedPlan = {
        ...STORED_PLAN,
        hfTokenSecret: {
            tokenSource: 'create-secret',
            secretName: 'hf-token-abc',
            secretNamespace: 'lens-edit',
            secretNamespaceMode: 'existing',
        },
        handoff: { namespace: 'lens-edit' },
    };
    const changed = planSyncFromPermissionReport(
        { plan: alignedPlan, planHash: 'hash-2', planVersion: 3 },
        { currentPlanHash: 'hash-1' },
    );
    assert.deepEqual(changed, {
        plan: alignedPlan,
        planHash: 'hash-2',
        planVersion: 3,
        lensNamespace: null,
        gatewayNamespace: 'lens-gateway',
        lensNamespaceMode: null,
        lensNamespaceReused: null,
        grafanaNamespace: null,
        secretNamespace: 'lens-edit',
        secretNamespaceMode: 'existing',
        storageNamespace: null,
        storageNamespaceMode: null,
        monitoringNamespace: null,
        handoffNamespace: 'lens-edit',
        planChanged: true,
    });

    const unchanged = planSyncFromPermissionReport(
        { plan: alignedPlan, planHash: 'hash-1', planVersion: 0 },
        { currentPlanHash: 'hash-1' },
    );
    assert.equal(unchanged.planVersion, 0);
    assert.equal(unchanged.planChanged, false);

    const initial = planSyncFromPermissionReport(
        { plan: alignedPlan, planHash: 'hash-1', planVersion: 1 },
        { currentPlanHash: null },
    );
    assert.equal(initial.planChanged, false);

    assert.deepEqual(planSyncFromPermissionReport(null, { currentPlanHash: 'hash-1' }), {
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
        planChanged: false,
    });
});

test('CreateClusterWizard syncs auto-aligned plans across savePlan and all permissionCheck call sites', () => {
    const source = readFileSync(new URL('./CreateClusterWizard.jsx', import.meta.url), 'utf8');

    // savePlan adopts the backend-normalized secret namespace and mode.
    const savePlanMatch = source.match(/const savePlan = async \([^)]*\) => \{[\s\S]*?\n {4}\};/);
    assert.ok(savePlanMatch);
    assert.match(savePlanMatch[0], /savedPlan\.hfTokenSecret\?\.secretNamespace\)\s*\{[\s\S]*?setSecretNamespace\(savedPlan\.hfTokenSecret\.secretNamespace\)/);
    assert.equal(savePlanMatch[0].includes('setSecretNamespaceTouched'), false);

    // adoptPermissionCheckPlan syncs fields and clears stale run state when planChanged is true.
    const adoptMatch = source.match(/const adoptPermissionCheckPlan = useCallback\(\(report, clusterId, currentPlanHash\) => \{[\s\S]*?\n {4}\}, \[\]\);/);
    assert.ok(adoptMatch);
    assert.match(adoptMatch[0], /planSyncFromPermissionReport\(report, \{ currentPlanHash \}\)/);
    assert.match(adoptMatch[0], /setSecretNamespace\(sync\.secretNamespace\)/);
    assert.match(adoptMatch[0], /setSecretNamespaceMode\(sync\.secretNamespaceMode\)/);
    assert.match(adoptMatch[0], /setHandoffNamespace\(sync\.handoffNamespace\)/);
    assert.match(adoptMatch[0], /setPlanHash\(sync\.planHash\)/);
    assert.match(adoptMatch[0], /setPlanVersion\(sync\.planVersion\)/);
    assert.match(adoptMatch[0], /if \(sync\.planChanged\)/);
    assert.match(adoptMatch[0], /setExecutionCompleted\(/);
    assert.match(adoptMatch[0], /setExecutionToken\(null\)/);
    assert.match(adoptMatch[0], /setOperationLedger\(\{\}\)/);
    assert.match(adoptMatch[0], /setExecutionFailedKey\(null\)/);
    assert.match(adoptMatch[0], /setRemediationScript\(''\)/);
    assert.match(adoptMatch[0], /setRemediationInfo\(null\)/);
    assert.match(adoptMatch[0], /setHandoffInfo\(null\)/);
    assert.match(adoptMatch[0], /clearExecutionToken\(clusterId\)/);

    // Every permissionCheck(...) invocation wires adoptPermissionCheckPlan and effective ledger/token.
    assert.equal(source.split('permissionCheck(').length - 1, 3);
    assert.equal(source.split('adoptPermissionCheckPlan(report,').length - 1, 3);
    assert.match(source, /adoptPermissionCheckPlan\(report, resumedCluster\.id, detail\?\.planHash \|\| null\)/);
    assert.match(source, /const effectiveLedger = sync\.planChanged \? \{\} : resumedLedger/);
    assert.match(source, /const effectiveToken = sync\.planChanged \? null : resumedToken/);
    assert.match(source, /shouldAutoVerifyHandoff\(status, \{ hasToken: Boolean\(effectiveToken\), ledger: effectiveLedger, force: true \}\)/);
    assert.equal(source.split('adoptPermissionCheckPlan(report, clusterId, planHash)').length - 1, 2);
});

test('clusterDetailSyncForReport extracts ledger, draftHfTokenSaved, and safely aligns plan/namespaces', () => {
    assert.deepEqual(clusterDetailSyncForReport(null), {
        hasDetail: false,
        ledger: {},
        draftHfTokenSaved: null,
        alignPlan: false,
        grafanaNamespace: null,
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
        handoffNamespace: null,
    });

    const alignedPlan = {
        ...STORED_PLAN,
        storage: {
            ...STORED_PLAN.storage,
            namespace: 'lens-edit',
            namespaceMode: 'existing',
        },
        hfTokenSecret: {
            tokenSource: 'create-secret',
            secretName: 'hf-token-abc',
            secretNamespace: 'lens-edit',
            secretNamespaceMode: 'existing',
        },
        handoff: { namespace: 'lens-edit' },
    };

    const matchingReport = clusterDetailSyncForReport(
        {
            executionOperations: { 'gateway.manifests': 'admin_done' },
            draftHfTokenSaved: true,
            plan: alignedPlan,
            planHash: 'hash-report',
            planVersion: 4,
        },
        { reportPlanHash: 'hash-report', currentPlanHash: 'hash-drifted' },
    );
    assert.deepEqual(matchingReport, {
        hasDetail: true,
        ledger: { 'gateway.manifests': 'admin_done' },
        draftHfTokenSaved: true,
        alignPlan: true,
        plan: alignedPlan,
        planHash: 'hash-report',
        planVersion: 4,
        lensNamespace: null,
        gatewayNamespace: 'lens-gateway',
        lensNamespaceMode: null,
        lensNamespaceReused: null,
        grafanaNamespace: null,
        secretNamespace: 'lens-edit',
        secretNamespaceMode: 'existing',
        storageNamespace: 'lens-edit',
        storageNamespaceMode: 'existing',
        monitoringNamespace: null,
        handoffNamespace: 'lens-edit',
    });

    const initialMissingCurrent = clusterDetailSyncForReport(
        {
            executionOperations: {},
            draftHfTokenSaved: false,
            plan: alignedPlan,
            planHash: 'hash-1',
            planVersion: 0,
        },
        { reportPlanHash: null, currentPlanHash: null },
    );
    assert.equal(initialMissingCurrent.alignPlan, true);
    assert.equal(initialMissingCurrent.planVersion, 0);
    assert.equal(initialMissingCurrent.draftHfTokenSaved, false);
    assert.equal(initialMissingCurrent.secretNamespace, 'lens-edit');

    const mismatchedReport = clusterDetailSyncForReport(
        {
            executionOperations: { 'gateway.manifests': 'admin_done' },
            plan: alignedPlan,
            planHash: 'hash-old',
            planVersion: 2,
        },
        { reportPlanHash: 'hash-new', currentPlanHash: 'hash-new' },
    );
    assert.equal(mismatchedReport.alignPlan, false);
    assert.equal(mismatchedReport.plan, null);
    assert.equal(mismatchedReport.planHash, null);
    assert.equal(mismatchedReport.planVersion, null);
    assert.equal(mismatchedReport.secretNamespace, null);
    assert.equal(mismatchedReport.secretNamespaceMode, null);
    assert.equal(mismatchedReport.handoffNamespace, null);

    const noReportWithCurrent = clusterDetailSyncForReport(
        {
            executionOperations: {},
            plan: alignedPlan,
            planHash: 'hash-old',
            planVersion: 2,
        },
        { reportPlanHash: null, currentPlanHash: 'hash-current' },
    );
    assert.equal(noReportWithCurrent.alignPlan, false);
    assert.equal(noReportWithCurrent.plan, null);
    assert.equal(noReportWithCurrent.secretNamespace, null);
});

test('executeDisabledReason covers every settled non-executable state without duplicating active callouts', () => {
    const base = {
        canExecute: false,
        finished: false,
        finishing: false,
        permissionBusy: false,
        handoffBusy: false,
        resumeBusy: false,
        executionBlocked: false,
        canResume: false,
        hasCluster: true,
        hasPlan: true,
        hasReport: true,
        reportStatus: 'ready',
        hasPermissionError: false,
        permissionsFresh: true,
        hasHfToken: true,
        adminVerified: true,
        hasToken: true,
        hasAdminOperations: true,
    };

    for (const key of [
        'canExecute',
        'finished',
        'finishing',
        'permissionBusy',
        'handoffBusy',
        'resumeBusy',
        'executionBlocked',
        'canResume',
        'hasPermissionError',
    ]) {
        assert.equal(executeDisabledReason({ ...base, [key]: true }), null, key);
    }

    assert.equal(executeDisabledReason({ ...base, hasCluster: false })?.code, 'missing_cluster');
    assert.equal(executeDisabledReason({ ...base, hasCluster: false })?.canRecheck, false);

    assert.equal(executeDisabledReason({ ...base, hasPlan: false })?.code, 'missing_plan');
    assert.equal(executeDisabledReason({ ...base, hasPlan: false })?.canRecheck, true);

    assert.equal(executeDisabledReason({ ...base, hasReport: false })?.code, 'missing_report');
    assert.equal(executeDisabledReason({ ...base, hasReport: false })?.canRecheck, true);

    // Stale plan takes priority over blocked/admin_required/missing HF callouts.
    assert.equal(
        executeDisabledReason({
            ...base,
            permissionsFresh: false,
            reportStatus: 'blocked',
            hasHfToken: false,
            adminVerified: false,
            hasToken: false,
        })?.code,
        'stale_plan',
    );

    assert.equal(executeDisabledReason({ ...base, reportStatus: 'blocked' }), null);
    assert.equal(executeDisabledReason({ ...base, reportStatus: 'admin_required', adminVerified: false }), null);
    assert.equal(executeDisabledReason({ ...base, reportStatus: 'admin_required', hasToken: false }), null);
    assert.equal(executeDisabledReason({ ...base, hasHfToken: false }), null);

    // Anomalous empty-admin admin_required falls through to catch-all recovery banner.
    assert.equal(
        executeDisabledReason({
            ...base,
            reportStatus: 'admin_required',
            hasAdminOperations: false,
            adminVerified: false,
            hasToken: false,
        })?.code,
        'unknown',
    );
    assert.equal(executeDisabledReason(base)?.code, 'unknown');
    assert.equal(executeDisabledReason(base)?.canRecheck, true);
});

test('shouldShowSetupProgress hides pre-execution admin handoff and shows active/failed/resumed/finished runs', () => {
    assert.equal(shouldShowSetupProgress({}), false);
    assert.equal(
        shouldShowSetupProgress({
            hasExecutionToken: true,
            operationLedger: { 'gateway.namespace': 'admin_done', 'gateway.manifests': 'admin_done' },
        }),
        false,
    );
    assert.equal(
        shouldShowSetupProgress({
            hasExecutionToken: false,
            operationLedger: { 'cache.hf-secret': 'user_done' },
        }),
        false,
    );
    assert.equal(shouldShowSetupProgress({ finishing: true }), true);
    assert.equal(shouldShowSetupProgress({ finished: true }), true);
    assert.equal(shouldShowSetupProgress({ executionFailedKey: 'cache.hf-secret' }), true);
    assert.equal(
        shouldShowSetupProgress({
            hasExecutionToken: true,
            operationLedger: { 'cache.hf-secret': 'user_done' },
        }),
        true,
    );
    assert.equal(
        shouldShowSetupProgress({
            hasExecutionToken: true,
            operationLedger: { 'gateway.install': 'lens_done' },
        }),
        true,
    );
    assert.equal(
        shouldShowSetupProgress({
            hasExecutionToken: true,
            operationLedger: { 'storage.pvc': 'failed' },
        }),
        true,
    );
});

test('CreateClusterWizard wires self-healing refresh, forceVerify preflight, banner/Execute sync, and Setup progress gating', () => {
    const source = readFileSync(new URL('./CreateClusterWizard.jsx', import.meta.url), 'utf8');

    assert.match(source, /const canExecute = Boolean\(cluster\?\.id && plan\)/);
    assert.match(source, /clusterDetailSyncForReport\(detail,\s*\{/);
    assert.match(source, /runPermissionCheck\(\{ forceVerify: true \}\)/);
    assert.match(source, /const recheckPermissions = \(\) => \{\s*setError\(''\);\s*setExecutionFailedKey\(null\);\s*return runPermissionCheck\(\{ forceVerify: true, manualRecheck: Boolean\(permissionReport\) \}\);\s*\};/);
    assert.equal(source.split('setExecutionToken(verified.token || null)').length - 1, 2);
    assert.match(source, /busy: permissionBusy \|\| handoffBusy \|\| resumeBusy/);
    assert.equal(source.split("setHandoffError('')").length - 1 >= 5, true);
    assert.match(source, /const cancelRun = async \(\) => \{[\s\S]*setExecutionBlocked\(false\);\s*setHandoffError\(''\);[\s\S]*execution_not_running[\s\S]*setExecutionBlocked\(false\);\s*setHandoffError\(''\);/);
    assert.match(source, /canExecute=\{canExecute && !canResume\}/);
    assert.match(source, /executeDisabledReason\(\{/);
    assert.match(source, /executeBlocker && \(/);
    assert.match(source, /shouldShowSetupProgress\(\{/);
    assert.match(source, /showSetupProgress && \(/);
    assert.match(source, /\(permissionBusy \|\| handoffBusy \|\| resumeBusy\)\s*\?\s*'Waiting for the permission check to finish\.'/);
    assert.match(source, /completeFailureAction\(nextError\)/);
    assert.match(source, /permissionPanelVisible\(refreshedReport\)/);
    assert.match(source, /permissionPanelVisible\(permissionReport\)/);
    assert.match(source, /advisoryOperations=\{reportAdvisoryOperations\(permissionReport\)\}/);
    assert.match(source, /advisoryOnly=\{permissionAdvisoryOnly\(permissionReport\)/);
    assert.match(source, /const \{ tone, label: actionLabel \} = componentReportRendering\(component\);/);
    assert.match(source, /\{componentReport\.pool && \(componentReport\.pool\.total \|\| 0\) > 0 \? \(/);
    assert.doesNotMatch(source, /\{componentReport\.pool \? \(/);
    assert.match(source, /error\?\.code === 'operation_blocked'/);
});

test('completeFailureAction maps every completeExecution failure without dropping tokens on reclass or Lens waits', () => {
    assert.deepEqual(completeFailureAction({ status: 403 }), {
        markFailed: true,
        clearRun: false,
        reclass: true,
        refreshSplit: false,
        reason: 'reclass',
    });
    assert.deepEqual(completeFailureAction({ code: 'kubernetes_permission_denied' }), {
        markFailed: true,
        clearRun: false,
        reclass: true,
        refreshSplit: false,
        reason: 'reclass',
    });
    assert.deepEqual(completeFailureAction({ code: 'operation_blocked' }), {
        markFailed: true,
        clearRun: false,
        reclass: true,
        refreshSplit: false,
        reason: 'reclass',
    });
    assert.deepEqual(completeFailureAction({ code: 'execution_incomplete' }), {
        markFailed: true,
        clearRun: false,
        reclass: false,
        refreshSplit: false,
        reason: 'incomplete',
    });
    for (const err of [{ status: 504 }, { code: 'lens_operation_failed' }, { code: 'operation_wait_failed' }]) {
        assert.deepEqual(completeFailureAction(err), {
            markFailed: true,
            clearRun: false,
            reclass: false,
            refreshSplit: false,
            reason: 'lens_failed',
        });
    }
    for (const err of [{ status: 401 }, { code: 'kubeconfig_unauthorized' }]) {
        assert.deepEqual(completeFailureAction(err), {
            markFailed: true,
            clearRun: true,
            reclass: false,
            refreshSplit: false,
            reason: 'unauthorized',
        });
    }
    assert.deepEqual(completeFailureAction({ code: 'execution_token_invalid' }), {
        markFailed: false,
        clearRun: true,
        reclass: false,
        refreshSplit: false,
        reason: 'token',
    });
    assert.deepEqual(completeFailureAction({ code: 'permission_check_stale' }), {
        markFailed: true,
        clearRun: true,
        reclass: false,
        refreshSplit: true,
        reason: 'stale',
    });
    assert.deepEqual(completeFailureAction({ status: 500, message: 'boom' }), {
        markFailed: true,
        clearRun: false,
        reclass: false,
        refreshSplit: false,
        reason: 'failed',
    });
});

test('permissionPanelVisible matches PermissionHandoffPanel visibility rules', () => {
    assert.equal(permissionPanelVisible(null), false);
    assert.equal(permissionPanelVisible(undefined), false);
    assert.equal(
        permissionPanelVisible({ status: 'ready', adminOperations: [], blockedOperations: [] }),
        false,
    );
    assert.equal(
        permissionPanelVisible({ status: 'admin_required', adminOperations: [], blockedOperations: [] }),
        true,
    );
    assert.equal(
        permissionPanelVisible({ status: 'blocked', adminOperations: [], blockedOperations: [] }),
        true,
    );
    assert.equal(
        permissionPanelVisible({ status: 'ready', adminOperations: [{ id: 'gateway.namespace' }], blockedOperations: [] }),
        true,
    );
    assert.equal(
        permissionPanelVisible({ status: 'ready', adminOperations: [], blockedOperations: [{ id: 'gateway.exposure', executor: 'lens' }] }),
        true,
    );
});

test('advisory operations are non-blocking, keep the panel visible, and skip handoff loading', () => {
    const advisory = [{
        id: 'gateway.crds',
        title: 'Upgrade Gateway API CRDs',
        executor: 'admin',
        missing: [],
        advisoryReason: 'version-unverified',
        adminActionable: true,
    }];
    const camelReport = {
        status: 'ready',
        sufficient: true,
        planHash: 'plan-hash',
        adminOperations: [],
        blockedOperations: [],
        advisoryOperations: advisory,
        userOperations: [{ id: 'storage.pvc', title: 'Create the storage claim' }],
    };
    const snakeReport = {
        status: 'ready',
        sufficient: true,
        planHash: 'plan-hash',
        admin_operations: [],
        blocked_operations: [],
        advisory_operations: [{
            id: 'gateway.crds',
            title: 'Upgrade Gateway API CRDs',
            executor: 'admin',
            missing: [],
            advisory_reason: 'version-unverified-no-admin-action',
            admin_actionable: false,
        }],
    };
    const mixedReport = {
        ...camelReport,
        status: 'admin_required',
        sufficient: false,
        adminOperations: [{ id: 'gateway.namespace', title: 'Create the gateway namespace' }],
    };

    assert.equal(permissionPanelVisible(camelReport), true);
    assert.equal(permissionPanelVisible(snakeReport), true);
    assert.equal(permissionPanelVisible({ status: 'ready', sufficient: true, adminOperations: [], blockedOperations: [] }), false);
    assert.equal(permissionPanelVisible({ ...camelReport, advisoryOperations: [] }), false);

    assert.equal(permissionAdvisoryOnly(camelReport), true);
    assert.equal(permissionAdvisoryOnly(snakeReport), true);
    assert.equal(permissionAdvisoryOnly(mixedReport), false);
    assert.equal(permissionAdvisoryOnly({ status: 'admin_required', sufficient: false, adminOperations: [], advisoryOperations: advisory }), false);

    // Advisory-only reports need no administrator handoff, token, or admin verification.
    assert.equal(shouldLoadHandoff(camelReport), false);
    assert.equal(shouldLoadHandoff(snakeReport), false);
    assert.equal(shouldLoadHandoff(mixedReport), true);
    assert.equal(canExecuteOperationRun({ reportStatus: camelReport.status }), true);
    assert.equal(
        wizardStepCanAdvance('review', {
            ...FULL_STATE,
            permissionsSufficient: true,
            permissionsFresh: true,
        }),
        true,
    );

    assert.equal(reportAdvisoryOperations(camelReport).length, 1);
    assert.equal(reportAdvisoryOperations(snakeReport).length, 1);
    assert.equal(advisoryOperationActionable(advisory[0]), true);
    assert.equal(advisoryOperationActionable(snakeReport.advisory_operations[0]), false);
});

test('advisory operation status entries are non-blocking and excluded from admin/missing checks', () => {
    const report = {
        status: 'ready',
        sufficient: true,
        adminOperations: [
            { id: 'gateway.crds', title: 'Upgrade Gateway API CRDs', executor: 'admin', status: 'advisory' },
        ],
        blockedOperations: [
            { id: 'llm-d.router.crds', title: 'Upgrade llm-d Router CRDs', status: 'advisory' },
        ],
        userOperations: [
            { id: 'storage.pvc', title: 'Create the storage claim', status: 'advisory' },
            { id: 'gateway.namespace', title: 'Create the gateway namespace' },
        ],
    };

    assert.equal(isAdvisoryOperation(report.adminOperations[0]), true);
    assert.equal(blockingAdminOperations(report).length, 0);
    assert.equal(permissionPanelVisible(report), true);
    assert.equal(permissionAdvisoryOnly(report), true);
    assert.equal(shouldLoadHandoff(report), false);
    assert.equal(reportAdvisoryOperations(report).length, 3);

    assert.equal(operationDone({ 'gateway.crds': 'advisory' }, 'gateway.crds'), true);
    assert.equal(operationSatisfied({
        statuses: [{ key: 'gateway.crds', state: 'advisory' }],
        operationId: 'gateway.crds',
    }), true);
    const progress = operationProgressForLedger(report, {});
    assert.equal(progress.some((row) => row.key === 'gateway.crds'), false);
    assert.equal(progress.some((row) => row.key === 'storage.pvc'), false);
    assert.equal(progress.find((row) => row.key === 'gateway.namespace')?.state, 'pending');
    const skips = reconcileNotRequiredSkips(new Set(['storage.pvc', 'gateway.namespace']), report);
    assert.equal(skips.has('storage.pvc'), true);
    assert.equal(skips.has('gateway.namespace'), false);
});

test('componentReportRendering keeps action precedence over unverified metadata', () => {
    assert.deepEqual(
        componentReportRendering({ action: 'error', state: 'version-mismatch', metadata: { versionVerified: false } }),
        { tone: 'danger', label: 'Error' },
    );
    assert.deepEqual(
        componentReportRendering({ action: 'upgrade', state: 'outdated', metadata: { versionVerified: false } }),
        { tone: 'info', label: 'Will upgrade' },
    );
    assert.deepEqual(
        componentReportRendering({ action: 'install', state: 'absent', metadata: { versionVerified: false } }),
        { tone: 'info', label: 'Will install' },
    );
    assert.deepEqual(
        componentReportRendering({ action: 'skip', state: 'skipped-existing', metadata: { versionVerified: false } }),
        { tone: 'neutral', label: 'Cannot verify version' },
    );
    assert.deepEqual(
        componentReportRendering({ action: 'admin', state: 'unknown', metadata: { versionVerified: false } }),
        { tone: 'neutral', label: 'Cannot verify version' },
    );
    assert.deepEqual(
        componentReportRendering({ action: 'skip', state: 'skipped-existing', metadata: { versionVerified: true } }),
        { tone: 'success', label: 'Already installed' },
    );
    assert.deepEqual(
        componentReportRendering({ action: 'skip', state: 'skipped-existing', metadata: { source: 'admin-record' } }),
        { tone: 'success', label: 'Already installed (admin verified)' },
    );
    assert.deepEqual(
        componentReportRendering({ action: 'admin', state: 'unknown' }),
        { tone: 'neutral', label: 'Administrator required' },
    );
});

test('resolveStackRowStatus keeps unverified LWS and CRD prerequisites neutral and never reused', () => {
    const lwsRow = { label: 'LeaderWorkerSet (LWS) controller', lws: true };
    const unverifiedInspection = {
        components: [{
            key: 'lws',
            state: 'skipped-existing',
            metadata: { versionVerified: false },
        }],
    };
    const unverified = resolveStackRowStatus(lwsRow, {
        lwsStatus: { ready: true },
        inspection: unverifiedInspection,
    });
    assert.deepEqual(unverified, {
        state: 'unverified',
        label: 'Cannot verify version',
        tone: 'neutral',
        spinning: false,
        errorMessage: null,
        tooltip: 'Presence is proven, but the installed version could not be verified',
    });
    assert.notEqual(unverified.tone, 'warning');
    assert.notEqual(unverified.tone, 'danger');
    assert.equal(reuseComponentLabel(unverifiedInspection, 'lws'), null);
    assert.equal(componentReused(unverifiedInspection, 'lws'), false);

    for (const component of [
        { key: 'lws', state: 'unknown', metadata: { versionVerified: false } },
        { key: 'lws', state: 'unknown' },
        { key: 'lws', state: 'unreadable' },
    ]) {
        const status = resolveStackRowStatus(lwsRow, {
            lwsStatus: { ready: true },
            inspection: { components: [component] },
        });
        assert.equal(status.state, 'unverified', `${component.state} should be unverified`);
        assert.equal(status.label, 'Cannot verify version');
        assert.equal(status.tone, 'neutral');
    }

    const versionMismatch = resolveStackRowStatus(lwsRow, {
        lwsStatus: { ready: true },
        inspection: {
            components: [{
                key: 'lws',
                state: 'version-mismatch',
                detail: 'found 0.8.0 in lws-system, Lens requires 0.7.0',
                metadata: { versionVerified: false },
            }],
        },
    });
    assert.equal(versionMismatch.state, 'failed');
    assert.equal(versionMismatch.label, 'Version mismatch');
    assert.equal(versionMismatch.tone, 'danger');
    assert.match(versionMismatch.tooltip, /0\.8\.0/);

    const outdated = resolveStackRowStatus(lwsRow, {
        lwsStatus: { ready: true },
        inspection: {
            components: [{
                key: 'lws',
                state: 'outdated',
                version: '0.6.0',
                requiredVersion: '0.7.0',
                detail: 'LeaderWorkerSet lws-controller-manager has installed version 0.6.0; Lens requires 0.7.0 and will upgrade it',
                metadata: { versionVerified: false },
            }],
        },
    });
    assert.equal(outdated.state, 'to_be_upgraded');
    assert.equal(outdated.label, 'Will upgrade');
    assert.equal(outdated.tone, 'info');
    assert.match(outdated.tooltip, /will upgrade/i);

    for (const state of ['version-unknown', 'unhealthy']) {
        const failed = resolveStackRowStatus(lwsRow, {
            lwsStatus: { ready: true },
            inspection: {
                components: [{
                    key: 'lws',
                    state,
                    detail: state === 'unhealthy' ? 'pod lws-controller-manager crashed' : 'no readable version',
                    metadata: { versionVerified: false },
                }],
            },
        });
        assert.equal(failed.state, 'failed', `${state} should fail`);
        assert.equal(failed.label, 'Failed');
        assert.equal(failed.tone, 'danger');
    }

    const failedStatus = resolveStackRowStatus(lwsRow, {
        lwsStatus: { ready: false, failed: true, message: 'helm install failed' },
        inspection: unverifiedInspection,
    });
    assert.deepEqual(failedStatus, {
        state: 'failed',
        label: 'Failed',
        tone: 'danger',
        spinning: false,
        errorMessage: 'helm install failed',
        tooltip: 'helm install failed',
    });

    const verifiedReady = resolveStackRowStatus(lwsRow, {
        lwsStatus: { ready: true },
        inspection: {
            components: [{
                key: 'lws',
                state: 'skipped-existing',
                metadata: { versionVerified: true },
            }],
        },
    });
    assert.deepEqual(verifiedReady, {
        state: 'ready',
        label: 'Installed',
        tone: 'success',
        spinning: false,
        errorMessage: null,
        tooltip: null,
    });

    const crdRow = { label: 'Kubernetes Gateway API', value: 'v1.7.0', crd: 'gateway_api', reuseKey: 'gateway.crds' };
    const crdInspection = {
        components: [{
            key: 'gateway.crds',
            state: 'skipped-existing',
            metadata: { versionVerified: false },
        }],
    };
    const crdStatus = resolveStackRowStatus(crdRow, { inspection: crdInspection });
    assert.equal(crdStatus.state, 'unverified');
    assert.equal(crdStatus.label, 'Cannot verify version');
    assert.equal(crdStatus.tone, 'neutral');
    assert.equal(reuseComponentLabel(crdInspection, 'gateway.crds'), null);
});

test('monitoringValidationError and monitoringStepValid validate namespace, NodePorts, host, collisions, and URLs', () => {
    assert.equal(monitoringValidationError({}), '');
    assert.equal(monitoringStepValid({}), true);

    assert.match(monitoringValidationError({ monitoringNamespace: 'Bad_NS' }), /DNS-1123/);
    assert.match(monitoringValidationError({ monitoringNamespace: 'a'.repeat(64) }), /63/);
    assert.equal(monitoringValidationError({ monitoringNamespace: 'custom-monitoring-1' }), '');

    assert.equal(
        monitoringStepValid({
            monitoringMode: 'managed',
            monitoringNamespace: 'llm-d-monitoring',
            prometheusNodePort: '30900',
            grafanaNodePort: '30300',
            gatewayPort: '30080',
            monitoringHost: '10.0.0.10',
        }),
        true,
    );
    assert.match(monitoringValidationError({ prometheusNodePort: '29999' }), /30000 and 32767/);
    assert.match(monitoringValidationError({ grafanaNodePort: '32768' }), /30000 and 32767/);
    assert.match(monitoringValidationError({ prometheusNodePort: '30900.5' }), /integer/);
    assert.match(
        monitoringValidationError({ prometheusNodePort: '30900', grafanaNodePort: '30900' }),
        /must be different/,
    );
    assert.match(
        monitoringValidationError({ prometheusNodePort: '30080', gatewayPort: '30080' }),
        /Gateway NodePort/,
    );
    assert.match(
        monitoringValidationError({ grafanaNodePort: '30080', gatewayPort: '30080' }),
        /Gateway NodePort/,
    );
    assert.match(monitoringValidationError({ monitoringHost: '10.0.0.5 10.0.0.6' }), /whitespace/);
    assert.match(monitoringValidationError({ monitoringHost: 'http://10.0.0.5' }), /not a URL/);
    assert.match(monitoringValidationError({ monitoringHost: '10.0.0.5/path' }), /not a URL/);

    assert.equal(monitoringValidationError({ monitoringMode: 'existing', prometheusUrl: '' }), '');
    assert.match(
        monitoringValidationError({ monitoringMode: 'existing', prometheusUrl: 'ftp://prom.example.com' }),
        /http:\/\/ or https:\/\//,
    );
    assert.match(
        monitoringValidationError({ monitoringMode: 'existing', prometheusUrl: 'https://user:pass@prom.example.com' }),
        /credentials/,
    );
    assert.match(
        monitoringValidationError({ monitoringMode: 'existing', prometheusUrl: 'https://prom.example.com?a=1' }),
        /query parameters/,
    );
    assert.match(
        monitoringValidationError({
            monitoringMode: 'existing',
            prometheusUrl: 'https://prom.example.com',
            grafanaUrl: 'http://bad\\host',
        }),
        /backslashes/,
    );
    assert.equal(
        monitoringStepValid({
            monitoringMode: 'existing',
            prometheusUrl: 'http://10.0.0.5:9090',
            grafanaUrl: 'https://grafana.example.com',
        }),
        true,
    );

    assert.equal(wizardStepCanAdvance('versions', { monitoringMode: 'existing', prometheusUrl: '' }), true);
    assert.equal(
        wizardStepCanAdvance('versions', { monitoringMode: 'existing', prometheusUrl: 'http://10.0.0.5:9090' }),
        true,
    );
});

test('monitoringCustomError flags only custom-field errors and monitoringCustomSummary maps the header values', () => {
    // Only errors cleared by emptying the Custom fields are attributed to them.
    assert.equal(monitoringCustomError({}), '');
    assert.match(monitoringCustomError({ monitoringHost: '10.0.0.5/path' }), /not a URL/);
    assert.match(monitoringCustomError({ prometheusNodePort: '29999' }), /30000 and 32767/);
    assert.match(
        monitoringCustomError({ prometheusNodePort: '30900', grafanaNodePort: '30900' }),
        /must be different/,
    );
    // Namespace errors survive clearing the Custom fields, so they are not flagged.
    assert.equal(monitoringCustomError({ monitoringNamespace: 'Bad_NS' }), '');
    assert.equal(
        monitoringCustomError({ monitoringNamespace: 'Bad_NS', monitoringHost: '10.0.0.5/path' }),
        '',
    );

    const defaults = { installAcceleratorExporters: true };
    assert.equal(monitoringCustomSummary(defaults), 'Using defaults');
    // A missing flag mirrors planFromWizardState's undefined-means-on default.
    assert.equal(monitoringCustomSummary({}), 'Using defaults');
    assert.equal(
        monitoringCustomSummary({ ...defaults, monitoringHost: '  10.0.0.5  ' }),
        'Host 10.0.0.5',
    );
    assert.equal(
        monitoringCustomSummary({ ...defaults, prometheusNodePort: '30900', grafanaNodePort: '30300' }),
        'Prometheus NodePort 30900 · Grafana NodePort 30300',
    );
    assert.equal(
        monitoringCustomSummary({ ...defaults, installAcceleratorExporters: false }),
        'Accelerator exporters off',
    );
    assert.equal(
        monitoringCustomSummary({
            monitoringHost: '10.0.0.5',
            prometheusNodePort: '30900',
            grafanaNodePort: '30300',
            installAcceleratorExporters: false,
        }),
        'Host 10.0.0.5 · Prometheus NodePort 30900 · Grafana NodePort 30300 · Accelerator exporters off',
    );
});

test('planConfigFromWizardState clears mode-irrelevant monitoring fields and planToWizardFields skips autoDiscovered', () => {
    const managedPlan = planFromWizardState({
        ...FULL_STATE,
        monitoringMode: 'managed',
        monitoringNamespace: 'obs-managed',
        prometheusUrl: 'https://stale.example.com',
        grafanaUrl: 'https://stale-grafana.example.com',
        prometheusNodePort: '30900',
        grafanaNodePort: '30300',
        monitoringHost: '10.0.0.5',
        installAcceleratorExporters: false,
    });
    assert.deepEqual(managedPlan.monitoring, {
        enabled: true,
        mode: 'managed',
        namespace: 'obs-managed',
        grafanaNamespace: 'obs-managed',
        prometheusUrl: null,
        grafanaUrl: null,
        prometheusNodePort: 30900,
        grafanaNodePort: 30300,
        host: '10.0.0.5',
        installAcceleratorExporters: false,
    });

    const existingPlan = planFromWizardState({
        ...FULL_STATE,
        monitoringMode: 'existing',
        monitoringNamespace: 'obs-existing',
        prometheusUrl: 'https://prom.example.com',
        grafanaUrl: 'https://grafana.example.com',
        prometheusNodePort: '30900',
        grafanaNodePort: '30300',
        monitoringHost: '10.0.0.5',
        installAcceleratorExporters: true,
    });
    assert.deepEqual(existingPlan.monitoring, {
        enabled: true,
        mode: 'existing',
        namespace: 'obs-existing',
        grafanaNamespace: 'obs-existing',
        prometheusUrl: null,
        grafanaUrl: null,
        prometheusNodePort: null,
        grafanaNodePort: null,
        host: null,
        installAcceleratorExporters: true,
    });

    const resumed = planToWizardFields({
        ...STORED_PLAN,
        monitoring: {
            enabled: true,
            mode: 'managed',
            namespace: 'llm-d-monitoring',
            prometheusUrl: 'http://10.0.0.9:31900',
            grafanaUrl: 'http://10.0.0.9:31300',
            prometheusNodePort: 31900,
            grafanaNodePort: 31300,
            host: '10.0.0.9',
            installAcceleratorExporters: false,
            autoDiscovered: ['prometheusUrl', 'grafanaUrl', 'prometheusNodePort', 'host'],
        },
    });
    assert.equal(resumed.monitoringMode, 'managed');
    assert.equal(resumed.monitoringNamespace, 'llm-d-monitoring');
    assert.equal(resumed.prometheusUrl, undefined);
    assert.equal(resumed.grafanaUrl, undefined);
    assert.equal(resumed.prometheusNodePort, undefined);
    assert.equal(resumed.monitoringHost, undefined);
    assert.equal(resumed.grafanaNodePort, '31300');
    assert.equal(resumed.installAcceleratorExporters, false);
});

test('completeFailureAction preserves token for monitoring_* codes and CreateClusterWizard wires monitoring fields', () => {
    for (const code of ['monitoring_prometheus_url_missing', 'monitoring_discovery_failed', 'monitoring_unhealthy']) {
        assert.deepEqual(completeFailureAction({ code, status: 502 }), {
            markFailed: true,
            clearRun: false,
            reclass: false,
            refreshSplit: false,
            reason: 'monitoring_failed',
        });
    }

    const source = readFileSync(new URL('./CreateClusterWizard.jsx', import.meta.url), 'utf8');
    const wizardStateBlock = source.match(/const wizardState = \{[\s\S]*?\n {4}\};/);
    assert.ok(wizardStateBlock);
    for (const field of [
        'gatewayPort',
        'gatewayPublicUrl',
        'monitoringMode',
        'monitoringNamespace',
        'prometheusUrl',
        'grafanaUrl',
        'prometheusNodePort',
        'grafanaNodePort',
        'monitoringHost',
        'installAcceleratorExporters',
    ]) {
        assert.match(wizardStateBlock[0], new RegExp(`\\b${field}\\b`));
    }
    assert.match(source, /Configure observability/);
    assert.match(source, /monitoringValidationError\(wizardState\)/);
    assert.match(source, /<ReviewRow[^>]*label="Monitoring"/);
    assert.match(source, /<ReviewRow icon=\{Boxes\} label="Namespaces">/);
    assert.match(source, /label: 'Lens namespace'/);
    assert.match(source, /label: 'Gateway namespace'/);
    assert.match(source, /label: 'Prometheus namespace'/);
    assert.match(source, /label: 'Grafana namespace'/);
    assert.match(source, /plan\?\.gateway\?\.namespace \|\| gatewayNamespace\.trim\(\) \|\| lensNs/);
    assert.match(source, /mon\.grafanaNamespace \|\| effectiveGrafanaNamespace \|\| prometheusNs/);
    assert.equal(source.includes("grafanaNs !== prometheusNs"), false);
    assert.match(source, /action\.reason === 'monitoring_failed'/);
});

test('storage/HF/handoff plan namespaces follow the unified Lens namespace and sync cleanly', () => {
    // 0. Constants and defaultStorageNamespace DNS-1123 formatting.
    assert.equal(STORAGE_NAMESPACE, 'llm-d-bench-storage');
    assert.equal(STORAGE_NAMESPACE_PREFIX, 'lens-storage');
    assert.equal(defaultStorageNamespace('cluster-1'), 'lens-storage-cluster-1');
    assert.equal(defaultStorageNamespace('283db094'), 'lens-storage-283db094');
    assert.equal(defaultStorageNamespace('  Team_Cluster--01!  '), 'lens-storage-team-cluster-01');
    assert.equal(defaultStorageNamespace(''), 'lens-storage');
    assert.equal(defaultStorageNamespace(null), 'lens-storage');
    assert.equal(defaultStorageNamespace(undefined), 'lens-storage');
    assert.equal(defaultStorageNamespace('---'), 'lens-storage');
    const truncated = defaultStorageNamespace(`${'a'.repeat(49)}-extra`);
    assert.equal(truncated.length <= 63, true);
    assert.equal(truncated.endsWith('-'), false);
    assert.equal(storageNamespaceValid(truncated), true);

    // 1. With a kubeconfigNamespace hint (Non-Admin), storage and the HF secret
    //    use the unified Lens namespace, while the completion marker prefers the
    //    kubeconfig's own readable namespace.
    const nonAdminDefault = planFromWizardState({
        ...FULL_STATE,
        secretNamespace: '',
        storageNamespace: '',
        storageNamespaceMode: '',
        kubeconfigNamespace: 'team-edit',
    });
    assert.equal(nonAdminDefault.storage.namespace, 'lens-system-cluster-1');
    assert.equal(nonAdminDefault.storage.namespaceMode, 'create');
    assert.equal(nonAdminDefault.hfTokenSecret.secretNamespace, 'lens-system-cluster-1');
    assert.equal(nonAdminDefault.hfTokenSecret.secretNamespaceMode, 'create');
    assert.equal(nonAdminDefault.handoff.namespace, 'team-edit');

    // 2. Without a kubeconfigNamespace hint (Admin), the Lens namespace is used
    //    for storage, the HF secret and handoff; the admin script grants the
    //    edit identity get on the marker.
    const adminDefault = planFromWizardState({
        ...FULL_STATE,
        secretNamespace: '',
        storageNamespace: '',
        storageNamespaceMode: '',
        kubeconfigNamespace: '',
    });
    assert.equal(adminDefault.storage.namespace, 'lens-system-cluster-1');
    assert.equal(adminDefault.storage.namespaceMode, 'create');
    assert.equal(adminDefault.hfTokenSecret.secretNamespace, 'lens-system-cluster-1');
    assert.equal(adminDefault.hfTokenSecret.secretNamespaceMode, 'create');
    assert.equal(adminDefault.handoff.namespace, 'lens-system-cluster-1');

    // 3. Missing clusterId falls back to the bare 'lens-system' namespace.
    const missingClusterDefault = planFromWizardState({
        ...FULL_STATE,
        clusterId: '',
        lensNamespace: '',
        storageNamespace: '',
        storageNamespaceMode: '',
        kubeconfigNamespace: 'team-edit',
    });
    assert.equal(missingClusterDefault.storage.namespace, 'lens-system');
    assert.equal(missingClusterDefault.storage.namespaceMode, 'create');

    // 4. Legacy per-step storage namespace state is ignored; the one Lens
    //    namespace always wins, even when a kubeconfig hint is present.
    const customWithHint = planFromWizardState({
        ...FULL_STATE,
        lensNamespace: 'team-lens',
        storageNamespace: 'team-inference',
        storageNamespaceMode: 'existing',
        kubeconfigNamespace: 'team-edit',
    });
    assert.equal(customWithHint.storage.namespace, 'team-lens');
    assert.equal(customWithHint.storage.namespaceMode, 'create');

    const explicitKubeconfigNs = planFromWizardState({
        ...FULL_STATE,
        lensNamespace: 'team-lens',
        storageNamespace: 'team-edit',
        storageNamespaceMode: 'existing',
        kubeconfigNamespace: 'team-edit',
    });
    assert.equal(explicitKubeconfigNs.storage.namespace, 'team-lens');
    assert.equal(explicitKubeconfigNs.storage.namespaceMode, 'create');

    // 5. Early-step storage.kind === 'none' does NOT poison storageNamespace or storageNamespaceMode.
    const earlyNoneFields = planToWizardFields({
        storage: { kind: 'none', namespace: 'stale-ns', namespaceMode: 'existing' },
    });
    assert.equal(earlyNoneFields.storageKind, undefined);
    assert.equal(earlyNoneFields.storageNamespace, undefined);
    assert.equal(earlyNoneFields.storageNamespaceMode, undefined);

    // 6. Configured storage restores both storageNamespace and storageNamespaceMode.
    const configuredFields = planToWizardFields({
        storage: { kind: 'nfs', namespace: 'team-inference', namespaceMode: 'existing' },
    });
    assert.equal(configuredFields.storageKind, 'nfs');
    assert.equal(configuredFields.storageNamespace, 'team-inference');
    assert.equal(configuredFields.storageNamespaceMode, 'existing');

    // 7. planSyncFromPermissionReport and clusterDetailSyncForReport surface storageNamespace/Mode.
    const reportSync = planSyncFromPermissionReport({
        plan: { storage: { kind: 'local-disk', namespace: 'lens-storage-283db094', namespaceMode: 'create' } },
        planHash: 'h-storage',
        planVersion: 2,
    });
    assert.equal(reportSync.storageNamespace, 'lens-storage-283db094');
    assert.equal(reportSync.storageNamespaceMode, 'create');

    const earlySync = planSyncFromPermissionReport({
        plan: { storage: { kind: 'none', namespaceMode: 'existing' } },
        planHash: 'h-early',
        planVersion: 1,
    });
    assert.equal(earlySync.storageNamespace, null);
    assert.equal(earlySync.storageNamespaceMode, null);

    // 8. DNS-1123 validation in storageNamespaceValid & storageStepValid.
    assert.equal(storageNamespaceValid(''), true);
    assert.equal(storageNamespaceValid('lens-storage-283db094'), true);
    assert.equal(storageNamespaceValid('team-inference'), true);
    assert.equal(storageNamespaceValid('Bad_NS'), false);
    assert.equal(storageNamespaceValid('-leading'), false);
    assert.equal(storageNamespaceValid('a'.repeat(64)), false);
    assert.equal(
        storageStepValid({ storageKind: 'local-disk', hostPath: '/data', storageCapacity: '10Gi', storageNamespace: 'Bad_NS' }),
        false,
    );
    assert.equal(
        storageStepValid({ storageKind: 'local-disk', hostPath: '/data', storageCapacity: '10Gi', storageNamespace: 'lens-storage-283db094' }),
        true,
    );

    // 9. CreateClusterWizard wires defaultStorageNamespace(cluster.id) without kubeconfigNamespace prefill.
    const wizardSource = readFileSync(new URL('./CreateClusterWizard.jsx', import.meta.url), 'utf8');
    assert.match(wizardSource, /const \[lensNamespace, setLensNamespace\] = useState\(''\);/);
    assert.match(wizardSource, /id="wizard-lens-namespace"/);
    assert.match(wizardSource, /id="wizard-storage-namespace"/);
    assert.match(wizardSource, /value=\{lensNamespace\}/);
    assert.match(wizardSource, /defaultLensNamespace\(cluster\.id\)/);
    assert.match(wizardSource, /savedPlan\.lensNamespace/);

    // 10. CreateStorageVolumeModal leaves the PVC namespace blank so the
    // backend resolves the cluster's unified lens namespace.
    const modalSource = readFileSync(
        new URL('../../storage/ui/StorageManagement/CreateStorageVolumeModal.jsx', import.meta.url),
        'utf8',
    );
    assert.equal(modalSource.includes('STORAGE_NAMESPACE_PREFIX'), false);
    assert.equal(modalSource.includes('generateDefaultStorageNamespace'), false);
    assert.match(modalSource, /const \[namespace, setNamespace\] = useState\(''\);/);
    assert.match(modalSource, /namespacePlaceholder/);
    assert.equal(modalSource.includes('trimmedNamespace || defaultNamespace'), false);
    assert.equal(modalSource.includes('kubeconfigNamespace'), false);
    assert.equal(modalSource.includes('DEFAULT_STORAGE_NAMESPACE'), false);
    assert.equal(modalSource.includes('llm-d-bench-storage'), false);
    assert.equal(modalSource.includes('lens-edit'), false);
});

test('full-privilege ready report skips handoff/marker verification and runtime-403 mid-run reclassifies cleanly', () => {
    const readyReport = {
        status: 'ready',
        sufficient: true,
        planHash: 'plan-ready-hash',
        planVersion: 1,
        adminOperations: [],
        blockedOperations: [],
        userOperations: [
            { id: 'gateway.namespace', title: 'Create the gateway namespace', executor: 'user' },
            { id: 'lws.namespace', title: 'Create the LeaderWorkerSet namespace', executor: 'user' },
            { id: 'lws.crds', title: 'Install the LeaderWorkerSet CRDs', executor: 'user' },
            { id: 'accelerator.nfd', title: 'Install Node Feature Discovery', executor: 'user' },
            { id: 'accelerator.intel.plugin.0', title: 'Install Intel GPU plugin', executor: 'user' },
            { id: 'cache.hf-secret', title: 'Write the HF token Secret', executor: 'user' },
        ],
        lensOperations: [{ id: 'gateway.exposure', title: 'Expose the gateway', executor: 'lens' }],
        missing: [],
        marker: { namespace: 'default', name: 'lens-admin-handoff-plan', status: 'missing', verified: false, operations: [] },
    };

    // 1. Zero-handoff Ready state: hides PermissionHandoffPanel, skips handoff/marker verification, enables Execute.
    assert.equal(permissionPanelVisible(readyReport), false);
    assert.equal(shouldLoadHandoff(readyReport), false);
    assert.equal(shouldAutoVerifyHandoff(null, { hasToken: false, ledger: {}, force: true }), false);
    assert.equal(
        canExecuteOperationRun({ reportStatus: readyReport.status, adminVerified: false, hasToken: false, busy: false }),
        true,
    );
    assert.equal(
        executeDisabledReason({
            canExecute: true,
            hasCluster: true,
            hasPlan: true,
            hasReport: true,
            reportStatus: readyReport.status,
            hasHfToken: true,
            adminVerified: false,
            hasToken: false,
            hasAdminOperations: false,
        }),
        null,
    );

    // 2. Runtime-403 mid-execution from ready triggers reclass without clearing the active run token or user_done ledger.
    const runtime403Action = executionFailureAction({
        status: 403,
        code: 'kubernetes_permission_denied',
        executionToken: 'live-run-token',
    });
    assert.deepEqual(runtime403Action, {
        blocked: false,
        markFailed: true,
        clearRun: false,
        reclass: true,
        refreshSplit: false,
        reloadLedger: false,
        reason: 'reclass',
    });
    assert.deepEqual(completeFailureAction({ status: 403, code: 'kubernetes_permission_denied' }), {
        markFailed: true,
        clearRun: false,
        reclass: true,
        refreshSplit: false,
        reason: 'reclass',
    });

    // 3. Reclassified report mounts handoff panel, preserves completed user_done ops, and gates Execute until verified.
    const reclassifiedReport = {
        ...readyReport,
        status: 'admin_required',
        sufficient: false,
        adminOperations: [{ id: 'lws.crds', title: 'Install the LeaderWorkerSet CRDs', executor: 'admin' }],
        userOperations: readyReport.userOperations.filter((op) => op.id !== 'lws.crds'),
    };
    const midRunLedger = {
        'gateway.namespace': 'user_done',
        'lws.namespace': 'user_done',
        'lws.crds': 'failed_permission',
    };
    assert.equal(permissionPanelVisible(reclassifiedReport), true);
    assert.equal(shouldLoadHandoff(reclassifiedReport), true);
    assert.equal(
        canExecuteOperationRun({ reportStatus: reclassifiedReport.status, adminVerified: false, hasToken: true }),
        false,
    );
    const progress = operationProgressForLedger(reclassifiedReport, midRunLedger);
    assert.equal(progress.find((row) => row.key === 'lws.namespace')?.state, 'done');
    assert.equal(progress.find((row) => row.key === 'lws.crds')?.state, 'pending');
    assert.equal(verifyRefreshesOperationLedger('live-run-token', 'live-run-token'), false);
    assert.equal(
        canExecuteOperationRun({ reportStatus: reclassifiedReport.status, adminVerified: true, hasToken: true }),
        true,
    );
});

test('monitoring and Grafana namespaces default to the Lens namespace but keep explicit choices, and CreateClusterWizard has no hardcoded llm-d-monitoring', () => {
    // 0. Constants and defaultMonitoringNamespace DNS-1123 formatting.
    assert.equal(MONITORING_NAMESPACE, 'llm-d-monitoring');
    assert.equal(MONITORING_NAMESPACE_PREFIX, 'lens-monitoring');
    assert.equal(defaultMonitoringNamespace('cluster-1'), 'lens-monitoring-cluster-1');
    assert.equal(defaultMonitoringNamespace('283db094'), 'lens-monitoring-283db094');
    assert.equal(defaultMonitoringNamespace('  Team_Cluster--01!  '), 'lens-monitoring-team-cluster-01');
    assert.equal(defaultMonitoringNamespace(''), 'lens-monitoring');
    assert.equal(defaultMonitoringNamespace(null), 'lens-monitoring');
    assert.equal(defaultMonitoringNamespace(undefined), 'lens-monitoring');
    assert.equal(defaultMonitoringNamespace('---'), 'lens-monitoring');
    const truncated = defaultMonitoringNamespace(`${'a'.repeat(46)}-extra-suffix`);
    assert.equal(truncated.length <= 63, true);
    assert.equal(truncated.endsWith('-'), false);
    assert.equal(monitoringValidationError({ monitoringNamespace: truncated }), '');

    // 1. An omitted monitoring namespace defaults to the Lens namespace (then to
    //    the bare lens prefix without a cluster id).
    assert.equal(
        planConfigFromWizardState({ ...FULL_STATE, monitoringNamespace: '' }).monitoring.namespace,
        'lens-system-cluster-1',
    );
    assert.equal(
        planFromWizardState({
            ...FULL_STATE,
            monitoringNamespace: '   ',
            kubeconfigNamespace: 'team-edit',
        }).monitoring.namespace,
        'lens-system-cluster-1',
    );
    assert.equal(
        planFromWizardState({
            ...FULL_STATE,
            clusterId: '',
            lensNamespace: '',
            monitoringNamespace: '',
        }).monitoring.namespace,
        'lens-system',
    );
    assert.equal(
        planFromWizardState({
            ...FULL_STATE,
            monitoringMode: 'existing',
            monitoringNamespace: '',
            prometheusUrl: 'https://prom.example.com',
        }).monitoring.namespace,
        'lens-system-cluster-1',
    );

    // 2. Explicit separate monitoring and Grafana namespaces are preserved.
    const separate = planFromWizardState({
        ...FULL_STATE,
        monitoringNamespace: 'custom-obs',
        grafanaNamespace: 'custom-grafana',
    });
    assert.equal(separate.monitoring.namespace, 'custom-obs');
    assert.equal(separate.monitoring.grafanaNamespace, 'custom-grafana');
    assert.equal(
        planFromWizardState({
            ...FULL_STATE,
            monitoringNamespace: 'llm-d-monitoring',
        }).monitoring.namespace,
        'llm-d-monitoring',
    );
    // Grafana defaults to the monitoring namespace when not edited.
    assert.equal(
        planFromWizardState({ ...FULL_STATE, monitoringNamespace: 'custom-obs' }).monitoring.grafanaNamespace,
        'custom-obs',
    );

    // 3. planToWizardFields preserves resumed 'llm-d-monitoring', 'lens-monitoring-<clusterId>', and custom namespaces.
    assert.equal(
        planToWizardFields({ monitoring: { mode: 'managed', namespace: 'llm-d-monitoring' } }).monitoringNamespace,
        'llm-d-monitoring',
    );
    assert.equal(
        planToWizardFields({ monitoring: { mode: 'managed', namespace: 'lens-monitoring-283db094' } }).monitoringNamespace,
        'lens-monitoring-283db094',
    );
    assert.equal(
        planToWizardFields({ monitoring: { mode: 'existing', namespace: 'custom-obs' } }).monitoringNamespace,
        'custom-obs',
    );
    assert.equal(planToWizardFields({ monitoring: { mode: 'managed', namespace: '   ' } }).monitoringNamespace, undefined);
    assert.equal(
        planToWizardFields({ monitoring: { mode: 'managed', namespace: 'mon', grafanaNamespace: 'grafana' } }).grafanaNamespace,
        'grafana',
    );
    assert.equal(planToWizardFields({}).monitoringNamespace, undefined);

    // 4. planSyncFromPermissionReport and clusterDetailSyncForReport surface monitoringNamespace.
    const reportSync = planSyncFromPermissionReport({
        plan: { monitoring: { mode: 'managed', namespace: 'lens-monitoring-283db094' } },
        planHash: 'h-mon',
        planVersion: 5,
    });
    assert.equal(reportSync.monitoringNamespace, 'lens-monitoring-283db094');

    const legacyDetailSync = clusterDetailSyncForReport(
        {
            executionOperations: {},
            plan: { monitoring: { mode: 'managed', namespace: 'llm-d-monitoring' } },
            planHash: 'h-legacy-mon',
            planVersion: 5,
        },
        { reportPlanHash: 'h-legacy-mon', currentPlanHash: 'h-legacy-mon' },
    );
    assert.equal(legacyDetailSync.monitoringNamespace, 'llm-d-monitoring');

    // 5. CreateClusterWizard source invariants.
    const wizardSource = readFileSync(new URL('./CreateClusterWizard.jsx', import.meta.url), 'utf8');
    assert.equal(wizardSource.includes('llm-d-monitoring'), false);
    assert.match(wizardSource, /const \[monitoringNamespace, setMonitoringNamespace\] = useState\(''\);/);
    assert.equal(wizardSource.includes('monitoringNamespaceTouched'), false);
    assert.match(wizardSource, /if \(fields\.monitoringNamespace !== undefined\)/);
    assert.match(wizardSource, /const defaulted = !fields\.monitoringNamespace/);
    assert.match(wizardSource, /setMonitoringNamespaceEdited\(!defaulted\)/);
    assert.match(wizardSource, /setMonitoringNamespace\(''\);/);
    assert.match(wizardSource, /id="wizard-lens-namespace"/);
    assert.match(wizardSource, /Every namespaced Lens component|The Lens namespace is fixed/);
    assert.match(wizardSource, /const prometheusNs = mon\.namespace \|\| effectiveMonitoringNamespace \|\| lensNs;/);
    assert.match(wizardSource, /const grafanaNs = mon\.grafanaNamespace \|\| effectiveGrafanaNamespace \|\| prometheusNs;/);
    assert.match(wizardSource, /label: 'Prometheus namespace'/);
    assert.match(wizardSource, /label: 'Grafana namespace'/);
    assert.match(wizardSource, /id="wizard-grafana-namespace"/);
    assert.match(wizardSource, /const \[grafanaNamespace, setGrafanaNamespace\] = useState\(''\);/);
});

test('vllmImageValidationError gates versions step and round-trips through wizard plan helpers', () => {
    assert.equal(typeof validateContainerImageRef, 'function');
    assert.equal(vllmImageValidationError({}), '');
    assert.equal(vllmImageValidationError({ vllmImage: '' }), '');
    assert.equal(vllmImageValidationError({ vllmImage: 'registry.internal:5000/org/vllm:v0.8.5' }), '');
    assert.notEqual(vllmImageValidationError({ vllmImage: 'registry.internal:5000/org/vllm' }), '');
    assert.notEqual(vllmImageValidationError({ vllmImage: 'docker.io/vllm/vllm-openai:v1;rm -rf /' }), '');

    assert.equal(wizardStepCanAdvance('versions', { ...FULL_STATE, vllmImage: '' }), true);
    assert.equal(wizardStepCanAdvance('versions', { ...FULL_STATE, vllmImage: 'quay.io/org/vllm:v1' }), true);
    assert.equal(wizardStepCanAdvance('versions', { ...FULL_STATE, vllmImage: 'quay.io/org/vllm' }), false);

    assert.equal(planConfigFromWizardState({ ...FULL_STATE, vllmImage: '' }).stack.vllmImage, null);
    assert.equal(
        planFromWizardState({ ...FULL_STATE, vllmImage: '  localhost:5000/vllm:custom  ' }).stack.vllmImage,
        'localhost:5000/vllm:custom',
    );
    assert.equal(
        planToWizardFields({ stack: { vllmImage: 'quay.io/org/vllm:v2' } }).vllmImage,
        'quay.io/org/vllm:v2',
    );
    assert.equal(
        planToWizardFields({ stack: { vllm_image: 'quay.io/org/vllm:v3' } }).vllmImage,
        'quay.io/org/vllm:v3',
    );
    assert.equal(planToWizardFields({ stack: { vllmImage: null } }).vllmImage, undefined);

    const wizardSource = readFileSync(new URL('./CreateClusterWizard.jsx', import.meta.url), 'utf8');
    assert.equal(wizardSource.includes('modelServerImages.nvidia'), false);
    assert.equal(wizardSource.includes('modelServerImages.intel'), false);
    assert.match(wizardSource, /selectedAcceleratorIds\.map\(\(vendorId\)/);
    assert.match(wizardSource, /vllmImageValidationError\(wizardState\)/);
});

test('resolveStackRowStatus covers CRD, LWS, download, and plain rows cleanly', () => {
    // Non-status rows (Gateway, Model server images, missing row) -> null.
    assert.equal(resolveStackRowStatus(null), null);
    assert.equal(resolveStackRowStatus({ label: 'Provider — Istio', value: '1.25.0' }), null);
    assert.equal(resolveStackRowStatus({ label: 'NVIDIA', value: 'vllm:latest' }), null);

    // CRD rows.
    const crdRow = { label: 'Kubernetes Gateway API', crd: 'gateway_api' };
    assert.equal(resolveStackRowStatus(crdRow, { crdStatus: null }), null);
    assert.equal(resolveStackRowStatus(crdRow, { crdStatus: {} }), null);
    assert.deepEqual(
        resolveStackRowStatus(crdRow, { crdStatus: { gateway_api: 'ready' } }),
        { state: 'ready', label: 'Installed', tone: 'success', spinning: false, errorMessage: null, tooltip: null },
    );
    assert.deepEqual(
        resolveStackRowStatus(crdRow, { crdStatus: { gateway_api: 'missing' } }),
        {
            state: 'to_be_installed',
            label: 'To be installed',
            tone: 'info',
            spinning: false,
            errorMessage: null,
            tooltip: 'Will be installed during Execute',
        },
    );
    assert.deepEqual(
        resolveStackRowStatus(crdRow, { crdStatus: { gateway_api: 'unknown' } }),
        {
            state: 'to_be_installed',
            label: 'To be installed',
            tone: 'info',
            spinning: false,
            errorMessage: null,
            tooltip: 'Will be checked and installed during Execute if needed',
        },
    );
    assert.deepEqual(
        resolveStackRowStatus(crdRow, { crdStatus: { gateway_api: 'installing' } }),
        { state: 'installing', label: 'Installing', tone: 'warning', spinning: true, errorMessage: null, tooltip: null },
    );
    assert.deepEqual(
        resolveStackRowStatus(crdRow, { crdStatus: { gateway_api: 'failed' } }),
        { state: 'failed', label: 'Failed', tone: 'danger', spinning: false, errorMessage: null, tooltip: null },
    );

    // LWS rows.
    const lwsRow = { label: 'LeaderWorkerSet (LWS) controller', lws: true };
    assert.equal(resolveStackRowStatus(lwsRow, { lwsStatus: null }), null);
    assert.deepEqual(
        resolveStackRowStatus(lwsRow, { lwsStatus: { ready: true } }),
        { state: 'ready', label: 'Installed', tone: 'success', spinning: false, errorMessage: null, tooltip: null },
    );
    assert.deepEqual(
        resolveStackRowStatus(lwsRow, { lwsStatus: { installing: true, message: 'Installing...' } }),
        { state: 'installing', label: 'Installing', tone: 'warning', spinning: true, errorMessage: null, tooltip: null },
    );
    assert.deepEqual(
        resolveStackRowStatus(lwsRow, {
            lwsStatus: {
                ready: false,
                crd: 'missing',
                controller: 'missing',
                message: 'LeaderWorkerSet is not installed on this cluster',
            },
        }),
        {
            state: 'to_be_installed',
            label: 'To be installed',
            tone: 'info',
            spinning: false,
            errorMessage: null,
            tooltip: 'LeaderWorkerSet is not installed on this cluster',
        },
    );
    assert.deepEqual(
        resolveStackRowStatus(lwsRow, {
            lwsStatus: { ready: false, crd: 'unknown', controller: 'unknown', message: 'forbidden' },
        }),
        {
            state: 'to_be_installed',
            label: 'To be installed',
            tone: 'info',
            spinning: false,
            errorMessage: null,
            tooltip: 'forbidden',
        },
    );
    assert.deepEqual(
        resolveStackRowStatus(lwsRow, { lwsStatus: { ready: false, failed: true, message: 'helm install failed' } }),
        {
            state: 'failed',
            label: 'Failed',
            tone: 'danger',
            spinning: false,
            errorMessage: 'helm install failed',
            tooltip: 'helm install failed',
        },
    );
    assert.deepEqual(
        resolveStackRowStatus(lwsRow, { lwsStatus: { state: 'failed', message: 'timeout' } }),
        {
            state: 'failed',
            label: 'Failed',
            tone: 'danger',
            spinning: false,
            errorMessage: 'timeout',
            tooltip: 'timeout',
        },
    );

    // Download rows.
    const dlRow = { label: 'llm-d', download: 'llmD' };
    assert.equal(resolveStackRowStatus(dlRow, { versionsDownloading: false, versionsDownloadStatus: null }), null);
    assert.deepEqual(
        resolveStackRowStatus(dlRow, { versionsDownloading: true, versionsDownloadStatus: null }),
        { state: 'starting', label: 'Starting', tone: 'warning', spinning: true, errorMessage: null, tooltip: null },
    );
    assert.deepEqual(
        resolveStackRowStatus(dlRow, {
            versionsDownloading: true,
            versionsDownloadStatus: { llmD: { state: 'idle' } },
        }),
        { state: 'starting', label: 'Starting', tone: 'warning', spinning: true, errorMessage: null, tooltip: null },
    );
    assert.deepEqual(
        resolveStackRowStatus(dlRow, {
            versionsDownloading: false,
            versionsDownloadStatus: { llmD: { state: 'idle' } },
        }),
        {
            state: 'to_be_installed',
            label: 'To be downloaded',
            tone: 'info',
            spinning: false,
            errorMessage: null,
            tooltip: 'Will be downloaded when clicking Next',
        },
    );
    assert.deepEqual(
        resolveStackRowStatus(dlRow, {
            versionsDownloading: true,
            versionsDownloadStatus: { llmD: { state: 'downloading' } },
        }),
        { state: 'downloading', label: 'Downloading', tone: 'warning', spinning: true, errorMessage: null, tooltip: null },
    );
    assert.deepEqual(
        resolveStackRowStatus(dlRow, {
            versionsDownloading: false,
            versionsDownloadStatus: { llmD: { state: 'ready' } },
        }),
        { state: 'ready', label: 'Installed', tone: 'success', spinning: false, errorMessage: null, tooltip: null },
    );
    assert.deepEqual(
        resolveStackRowStatus(dlRow, {
            versionsDownloading: false,
            versionsDownloadStatus: { llmD: { state: 'done' } },
        }),
        { state: 'ready', label: 'Installed', tone: 'success', spinning: false, errorMessage: null, tooltip: null },
    );
    assert.deepEqual(
        resolveStackRowStatus(dlRow, {
            versionsDownloading: false,
            versionsDownloadStatus: { llmD: { state: 'failed', error: 'network timeout' } },
        }),
        {
            state: 'failed',
            label: 'Failed',
            tone: 'danger',
            spinning: false,
            errorMessage: 'network timeout',
            tooltip: 'network timeout',
        },
    );
});

test('resolveStackRowStatus maps llm-d stack component states and deployment-scoped rows', () => {
    const ippRow = {
        label: 'Inference Payload Processor',
        value: 'v1.0.0',
        componentKey: 'ipp',
        reuseKey: 'ipp',
    };
    const healthyIpp = {
        components: [{
            key: 'ipp',
            state: 'skipped-existing',
            version: 'v1.0.0',
            metadata: { versionVerified: true },
        }],
    };
    assert.equal(resolveStackRowStatus(ippRow, { inspection: healthyIpp }), null);
    assert.equal(reuseComponentLabel(healthyIpp, 'ipp'), 'Reused');
    for (const state of ['running', 'installed']) {
        const inspection = {
            components: [{ key: 'ipp', state, version: 'v1.0.0', metadata: { versionVerified: true } }],
        };
        assert.equal(resolveStackRowStatus(ippRow, { inspection }), null);
        assert.equal(reuseComponentLabel(inspection, 'ipp'), 'Reused');
    }

    const absentWithDetail = resolveStackRowStatus(ippRow, {
        inspection: { components: [{ key: 'ipp', state: 'absent', detail: 'deployment lens-ipp not found' }] },
    });
    assert.deepEqual(absentWithDetail, {
        state: 'to_be_installed',
        label: 'To be installed',
        tone: 'info',
        spinning: false,
        errorMessage: null,
        tooltip: 'deployment lens-ipp not found',
    });
    assert.deepEqual(
        resolveStackRowStatus(ippRow, {
            inspection: { components: [{ key: 'ipp', state: 'absent' }] },
        }),
        {
            state: 'to_be_installed',
            label: 'To be installed',
            tone: 'info',
            spinning: false,
            errorMessage: null,
            tooltip: 'Will be installed during Execute',
        },
    );

    for (const state of ['unknown', 'unreadable']) {
        const withDetail = resolveStackRowStatus(ippRow, {
            inspection: { components: [{ key: 'ipp', state, detail: 'forbidden' }] },
        });
        assert.deepEqual(withDetail, {
            state: 'unverified',
            label: 'Cannot verify version',
            tone: 'neutral',
            spinning: false,
            errorMessage: null,
            tooltip: 'forbidden',
        });
        const fallback = resolveStackRowStatus(ippRow, {
            inspection: { components: [{ key: 'ipp', state }] },
        });
        assert.deepEqual(fallback, {
            state: 'unverified',
            label: 'Cannot verify version',
            tone: 'neutral',
            spinning: false,
            errorMessage: null,
            tooltip: 'Presence and installed version could not be verified',
        });
    }

    assert.deepEqual(
        resolveStackRowStatus(ippRow, {
            inspection: {
                components: [{
                    key: 'ipp',
                    state: 'version-mismatch',
                    detail: 'installed v0.9.0 does not match v1.0.0',
                }],
            },
        }),
        {
            state: 'failed',
            label: 'Version mismatch',
            tone: 'danger',
            spinning: false,
            errorMessage: null,
            tooltip: 'installed v0.9.0 does not match v1.0.0',
        },
    );
    assert.deepEqual(
        resolveStackRowStatus(ippRow, {
            inspection: {
                components: [{ key: 'ipp', state: 'version-mismatch' }],
            },
        }),
        {
            state: 'failed',
            label: 'Version mismatch',
            tone: 'danger',
            spinning: false,
            errorMessage: null,
            tooltip: 'Installed version does not match pinned v1.0.0',
        },
    );
    for (const state of ['version-unknown', 'unhealthy']) {
        assert.deepEqual(
            resolveStackRowStatus(ippRow, {
                inspection: { components: [{ key: 'ipp', state }] },
            }),
            {
                state: 'failed',
                label: 'Failed',
                tone: 'danger',
                spinning: false,
                errorMessage: null,
                tooltip: 'Existing component is unhealthy or its version could not be verified',
            },
        );
    }
    assert.deepEqual(
        resolveStackRowStatus(ippRow, {
            inspection: {
                components: [{
                    key: 'ipp',
                    state: 'outdated',
                    version: 'v0.9.0',
                    requiredVersion: 'v1.0.0',
                }],
            },
        }),
        {
            state: 'to_be_upgraded',
            label: 'Will upgrade',
            tone: 'info',
            spinning: false,
            errorMessage: null,
            tooltip: 'Update required: installed v0.9.0; Lens will apply pinned v1.0.0 during Execute',
        },
    );
    assert.deepEqual(
        resolveStackRowStatus(ippRow, {
            inspection: {
                components: [{ key: 'ipp', state: 'outdated', detail: 'upgrade lens-ipp to v1.0.0' }],
            },
        }),
        {
            state: 'to_be_upgraded',
            label: 'Will upgrade',
            tone: 'info',
            spinning: false,
            errorMessage: null,
            tooltip: 'upgrade lens-ipp to v1.0.0',
        },
    );

    assert.deepEqual(
        resolveStackRowStatus(ippRow, {
            inspection: {
                components: [{
                    key: 'ipp',
                    state: 'skipped-existing',
                    detail: 'presence proven, version unreadable',
                    metadata: { versionVerified: false },
                }],
            },
        }),
        {
            state: 'unverified',
            label: 'Cannot verify version',
            tone: 'neutral',
            spinning: false,
            errorMessage: null,
            tooltip: 'presence proven, version unreadable',
        },
    );

    assert.equal(resolveStackRowStatus(ippRow, { inspection: null }), null);
    assert.equal(resolveStackRowStatus(ippRow, { inspection: { components: [] } }), null);
    assert.equal(
        resolveStackRowStatus(ippRow, {
            inspection: { components: [{ key: 'other', state: 'absent' }] },
        }),
        null,
    );

    const routerRow = {
        label: 'llm-d-router (chart / EPP / P/D sidecar)',
        value: 'v0.7.0',
        deploymentScoped: true,
    };
    assert.deepEqual(resolveStackRowStatus(routerRow, { inspection: healthyIpp }), {
        state: 'deployment_scoped',
        label: 'Per deployment',
        tone: 'neutral',
        spinning: false,
        errorMessage: null,
        tooltip: 'The chart, EPP and P/D sidecar are deployed with each model service; cluster setup installs the Router CRDs and pre-pulls the router images',
    });
});

test('lens warnings are visible and count as completed progress', () => {
    assert.equal(operationDone({ 'monitoring.dashboards': 'lens_warning' }, 'monitoring.dashboards'), true);
    const progress = operationProgressForLedger(
        { adminOperations: [{ id: 'monitoring.dashboards', title: 'Provision dashboards' }], userOperations: [] },
        { 'monitoring.dashboards': 'lens_warning' },
    );
    assert.equal(progress[0].state, 'warning');
    assert.match(progress[0].detail, /warning/i);
});

test('operationProgressForLedger surfaces administrator script per-step states', () => {
    const report = {
        adminOperations: [{ id: 'monitoring.stack', title: 'Install monitoring' }, { id: 'gateway.manifests', title: 'Apply Gateway' }],
        userOperations: [],
    };
    const marker = {
        status: 'failed',
        operationStates: {
            'monitoring.stack': { state: 'done' },
            'gateway.manifests': { state: 'failed', detail: 'command failed: kubectl apply' },
        },
    };
    const progress = operationProgressForLedger(report, {}, marker);
    assert.deepEqual(progress.map((row) => [row.key, row.state]), [
        ['monitoring.stack', 'done'],
        ['gateway.manifests', 'failed'],
    ]);
    assert.equal(progress[1].detail, 'command failed: kubectl apply');

    const stale = operationProgressForLedger(report, {}, { ...marker, status: 'stale' });
    assert.deepEqual(stale.map((row) => row.state), ['pending', 'pending']);
});

test('execution failure action refreshes a disappeared optional operation', async () => {
    const { executionFailureAction } = await import('./clusterWizardState.js');
    assert.deepEqual(
        executionFailureAction({ code: 'operation_not_required', status: 409 }),
        {
            blocked: false,
            markFailed: false,
            clearRun: false,
            reclass: false,
            refreshSplit: false,
            reloadLedger: false,
            reason: 'not_required',
        },
    );
});

const REUSE_INSPECTION = {
    exists: true,
    lensNamespace: 'lens-system-josh-1',
    evidenceSource: 'legacy-marker',
    verifiedAt: '2026-02-01T00:00:00Z',
    gateway: { provider: 'istio', name: 'lens-inference-gateway', namespace: 'lens-system-josh-1' },
    storage: {
        pvcName: 'prism-storage-storage-07754e68',
        pvName: 'prism-storage-storage-07754e68',
        ownerId: 'storage-07754e68',
        capacity: '50Gi',
        accessMode: 'ReadWriteMany',
        kind: 'local-disk',
        hostPath: null,
        source: 'admin-record',
        sourceVerified: true,
    },
    hfSecret: { name: 'hf-token-926f1a64', namespace: 'lens-system-josh-1' },
    components: [
        { key: 'gateway.crds', state: 'skipped-existing', source: 'legacy-marker', verifiedAt: '2026-02-01T00:00:00Z' },
        { key: 'gateway:istio', state: 'skipped-existing', source: 'admin-record', verifiedAt: '2026-02-02T00:00:00Z' },
    ],
    suggestions: {
        gateway: { provider: 'istio', name: 'lens-inference-gateway', namespace: 'lens-system-josh-1' },
        accelerators: [{ vendor: 'intel', mode: 'dra' }],
        monitoring: { mode: 'existing', namespace: 'monitoring', grafanaNamespace: 'monitoring' },
        hfTokenSecret: {
            tokenSource: 'existing-secret:hf-token-926f1a64',
            secretName: 'hf-token-926f1a64',
            secretNamespace: 'lens-system-josh-1',
            secretNamespaceMode: 'existing',
        },
        storage: {
            adoptExisting: {
                pvcName: 'prism-storage-storage-07754e68',
                pvName: 'prism-storage-storage-07754e68',
                ownerId: 'storage-07754e68',
                capacity: '50Gi',
                accessMode: 'ReadWriteMany',
            },
        },
        installAcceleratorExporters: true,
    },
};

test('applyReuseDefaults maps inspection evidence to wizard fields', () => {
    const fields = applyReuseDefaults({ lensNamespace: 'lens-system-josh-1' }, REUSE_INSPECTION);

    assert.equal(fields.lensNamespaceReused, true);
    assert.equal(fields.gatewayProvider, 'istio');
    assert.equal(fields.gatewayName, 'lens-inference-gateway');
    assert.deepEqual(fields.selectedAccelerators, { intel: ['dra'] });
    assert.equal(fields.monitoringMode, 'existing');
    assert.equal(fields.monitoringNamespace, 'monitoring');
    assert.equal(fields.grafanaNamespace, '');
    // The exporter stays enabled: the accelerator inventory needs its metrics.
    assert.equal(fields.installAcceleratorExporters, undefined);
    assert.equal(fields.hfTokenExternal, true);
    assert.equal(fields.secretName, 'hf-token-926f1a64');
    assert.equal(fields.storageAdoptExisting.pvcName, 'prism-storage-storage-07754e68');
    assert.equal(fields.storageAdoptSourceOrigin, 'admin-record');
    assert.equal(fields.storageAdoptSourceVerified, true);
    assert.equal(fields.storageKind, 'local-disk');
    assert.equal(fields.storageCapacity, '50Gi');
    assert.equal(fields.storageNamespaceMode, 'existing');
});

test('restored accelerator selections keep only the first mode per vendor', () => {
    const fields = planToWizardFields({
        accelerators: [
            { vendor: 'intel', mode: 'dra' },
            { vendor: 'intel', mode: 'plugin' },
            { vendor: 'nvidia', mode: 'plugin' },
            { vendor: 'nvidia', mode: 'dra' },
        ],
    });
    assert.deepEqual(fields.selectedAccelerators, { intel: ['dra'], nvidia: ['plugin'] });

    const reuseFields = applyReuseDefaults(
        { lensNamespace: 'lens-system-josh-1' },
        {
            ...REUSE_INSPECTION,
            suggestions: {
                ...REUSE_INSPECTION.suggestions,
                accelerators: [
                    { vendor: 'intel', mode: 'dra' },
                    { vendor: 'intel', mode: 'plugin' },
                ],
            },
        },
    );
    assert.deepEqual(reuseFields.selectedAccelerators, { intel: ['dra'] });
});

test('a reused known storage source does not ask for hostPath again', () => {
    const inspection = {
        ...REUSE_INSPECTION,
        storage: {
            ...REUSE_INSPECTION.storage,
            kind: 'local-disk',
            hostPath: '/mnt/data/huggingface-cache',
            source: 'pvc-annotation',
            sourceVerified: false,
        },
    };
    const fields = applyReuseDefaults({ lensNamespace: 'lens-system-josh-1' }, inspection);

    assert.equal(fields.storageAdoptSourceUnknown, false);
    assert.equal(fields.storageAdoptSourceOrigin, 'pvc-annotation');
    assert.equal(fields.storageAdoptSourceVerified, false);
    assert.equal(fields.hostPath, '/mnt/data/huggingface-cache');

    const state = { ...FULL_STATE, ...fields, storageCapacity: '50Gi' };
    assert.equal(storageStepValid(state), true);
    assert.equal(wizardStepCanAdvance('storage', state), true);
});

test('a reused existing HF secret satisfies the review step without a token', () => {
    const fields = applyReuseDefaults({ lensNamespace: 'lens-system-josh-1' }, REUSE_INSPECTION);
    const state = {
        ...FULL_STATE,
        ...fields,
        hfToken: '',
        hfTokenSaved: false,
        storageCapacity: '50Gi',
        permissionsSufficient: true,
        permissionsFresh: true,
    };

    assert.equal(fields.hfTokenExternal, true);
    assert.equal(state.secretName, 'hf-token-926f1a64');
    assert.equal(hfTokenSatisfiedForRun(state), true);
    assert.equal(wizardStepCanAdvance('review', state), true);
    assert.equal(
        planConfigFromWizardState(state).hfTokenSecret.tokenSource,
        'existing-secret:hf-token-926f1a64',
    );
});

test('a reused existing monitoring stack needs no Prometheus URL', () => {
    const fields = applyReuseDefaults({ lensNamespace: 'lens-system-josh-1' }, REUSE_INSPECTION);
    const state = { ...FULL_STATE, ...fields, prometheusUrl: '' };

    // The backend resolves the in-cluster Prometheus Service itself, so the
    // Versions step must not wait for a URL the wizard no longer collects.
    assert.equal(monitoringValidationError(state), '');
    assert.equal(wizardStepCanAdvance('versions', state), true);
    assert.equal(planConfigFromWizardState(state).monitoring.prometheusUrl, null);

    // A URL that is present is still validated.
    assert.match(monitoringValidationError({ ...state, prometheusUrl: 'ftp://prom.example.com' }), /http/);
});

test('reuse defaults with monitoring in another namespace advance every step without a Prometheus URL', () => {
    const fields = applyReuseDefaults({ lensNamespace: 'lens-system-josh-1' }, REUSE_INSPECTION);
    const state = {
        ...FULL_STATE,
        ...fields,
        name: 'Reused cluster',
        proxyMode: 'auto',
        prometheusUrl: '',
        permissionsSufficient: true,
        permissionsFresh: true,
    };

    for (const stepId of WIZARD_STEP_IDS.filter((step) => step !== 'execute')) {
        assert.equal(wizardStepCanAdvance(stepId, state), true, stepId);
    }
    assert.equal(planConfigFromWizardState(state).monitoring.prometheusUrl, null);
});

test('a fully reusable ready plan enables Execute and has no operation rows', () => {
    assert.equal(canExecuteOperationRun({ reportStatus: 'ready', adminVerified: false, hasToken: false }), true);
    const report = {
        status: 'ready',
        adminOperations: [],
        userOperations: [],
        lensOperations: [{ id: 'gateway.exposure' }],
        blockedOperations: [],
    };
    assert.deepEqual(operationProgressForLedger(report, {}, null), []);
});

test('applyReuseDefaults mirrors an absent authz and image pre-pull', () => {
    const inspection = {
        ...REUSE_INSPECTION,
        suggestions: {
            ...REUSE_INSPECTION.suggestions,
            gateway: { ...REUSE_INSPECTION.suggestions.gateway, authzPresent: false },
            imagePrepullEnabled: false,
        },
    };

    const fields = applyReuseDefaults({ lensNamespace: 'lens-system-josh-1' }, inspection);

    assert.equal(fields.gatewayAuthzHost, '');
    assert.equal(fields.imagePrepullEnabled, false);
});

test('applyReuseDefaults leaves the current choice when authz/pre-pull are unverifiable', () => {
    const inspection = {
        ...REUSE_INSPECTION,
        suggestions: {
            ...REUSE_INSPECTION.suggestions,
            gateway: { ...REUSE_INSPECTION.suggestions.gateway, authzPresent: null },
            imagePrepullEnabled: null,
        },
    };

    const fields = applyReuseDefaults({ lensNamespace: 'lens-system-josh-1' }, inspection);

    assert.equal('gatewayAuthzHost' in fields, false);
    assert.equal('imagePrepullEnabled' in fields, false);
});

test('applyReuseDefaults keeps the authz host and pre-pull when they exist', () => {
    const inspection = {
        ...REUSE_INSPECTION,
        suggestions: {
            ...REUSE_INSPECTION.suggestions,
            gateway: { ...REUSE_INSPECTION.suggestions.gateway, authzPresent: true, authzHost: '10.0.0.5' },
            imagePrepullEnabled: true,
        },
    };

    const fields = applyReuseDefaults({ lensNamespace: 'lens-system-josh-1' }, inspection);

    assert.equal(fields.gatewayAuthzHost, '10.0.0.5');
    assert.equal(fields.imagePrepullEnabled, true);
});

test('planConfigFromWizardState honors the reused image pre-pull decision', () => {
    assert.equal(planConfigFromWizardState({ ...FULL_STATE, imagePrepullEnabled: false }).stack.imagePrepullEnabled, false);
    assert.equal(planConfigFromWizardState({ ...FULL_STATE, imagePrepullEnabled: true }).stack.imagePrepullEnabled, true);
    // Unset keeps the accelerator-derived default for new clusters.
    assert.equal(planConfigFromWizardState({ ...FULL_STATE }).stack.imagePrepullEnabled, true);
});

test('applyReuseDefaults does nothing for a namespace that does not exist', () => {
    assert.deepEqual(applyReuseDefaults({}, { exists: false }), {});
});

test('storageStepValid accepts an adopted volume whose source is unreadable', () => {
    const adopted = { pvcName: 'prism-storage-storage-07754e68' };
    assert.equal(
        storageStepValid({
            lensNamespace: 'lens-system-josh-1',
            storageAdoptExisting: adopted,
            storageCapacity: '50Gi',
        }),
        true,
    );
    assert.equal(
        storageStepValid({
            lensNamespace: 'lens-system-josh-1',
            storageAdoptExisting: adopted,
            storageCapacity: '',
        }),
        false,
    );
});

test('planConfigFromWizardState preserves adopted names and the existing secret', () => {
    const plan = planConfigFromWizardState({
        ...FULL_STATE,
        lensNamespace: 'lens-system-josh-1',
        storageAdoptExisting: REUSE_INSPECTION.suggestions.storage.adoptExisting,
        storageKind: 'local-disk',
        storageCapacity: '50Gi',
        hfTokenExternal: true,
        secretName: 'hf-token-926f1a64',
        secretNamespace: 'lens-system-josh-1',
    });

    assert.equal(plan.storage.namespaceMode, 'existing');
    assert.deepEqual(plan.storage.adoptExisting, {
        ...REUSE_INSPECTION.suggestions.storage.adoptExisting,
        sourceSupplied: false,
        sourceVerified: false,
    });
    assert.equal(plan.storage.accessMode, 'ReadWriteMany');
    assert.equal(plan.hfTokenSecret.tokenSource, 'existing-secret:hf-token-926f1a64');
    assert.equal(plan.hfTokenSecret.secretNamespace, 'lens-system-josh-1');
});

test('reuseComponentLabel distinguishes administrator and legacy evidence', () => {
    assert.equal(reuseComponentLabel(REUSE_INSPECTION, 'gateway.crds'), 'Reused (earlier admin handoff on 2026-02-01)');
    assert.equal(reuseComponentLabel(REUSE_INSPECTION, 'gateway:istio'), 'Reused (verified by administrator on 2026-02-02)');
    assert.equal(reuseComponentLabel(REUSE_INSPECTION, 'ipp'), null);
});

test('resolveStackRowStatus maps version-aware CRD bundles from inspection metadata', () => {
    const crdRow = {
        label: 'Kubernetes Gateway API',
        value: 'v1.7.0',
        crd: 'gateway_api',
        reuseKey: 'gateway.crds',
    };
    const inspectionWith = (componentMetadata, component = {}) => ({
        components: [{ key: 'gateway.crds', state: 'outdated', ...component, metadata: componentMetadata }],
    });

    const older = resolveStackRowStatus(crdRow, {
        inspection: inspectionWith({
            versionVerified: false,
            bundles: {
                gateway_api: { version: 'v1.6.2', requiredVersion: 'v1.7.0', status: 'older' },
            },
        }),
    });
    assert.deepEqual(older, {
        state: 'to_be_upgraded',
        label: 'Will upgrade',
        tone: 'info',
        spinning: false,
        errorMessage: null,
        tooltip: 'Update required: installed v1.6.2; Lens will apply pinned v1.7.0 during Execute',
    });

    const newer = resolveStackRowStatus(crdRow, {
        inspection: inspectionWith({
            versionVerified: false,
            bundles: {
                gateway_api: { version: 'v1.8.0', requiredVersion: 'v1.7.0', status: 'newer' },
            },
        }, { state: 'version-mismatch' }),
    });
    assert.equal(newer.state, 'failed');
    assert.equal(newer.label, 'Newer version installed');
    assert.equal(newer.tone, 'danger');
    assert.match(newer.tooltip, /v1\.8\.0/);
    assert.match(newer.tooltip, /v1\.7\.0/);
    assert.match(newer.tooltip, /never downgrades/i);

    const mismatch = resolveStackRowStatus(crdRow, {
        inspection: inspectionWith({
            versionVerified: false,
            bundles: {
                gateway_api: { version: 'v1.5.0', requiredVersion: 'v1.7.0', status: 'mismatch' },
            },
        }, { state: 'version-mismatch' }),
    });
    assert.equal(mismatch.state, 'failed');
    assert.equal(mismatch.label, 'Version mismatch');
    assert.equal(mismatch.tone, 'danger');

    const unverified = resolveStackRowStatus(crdRow, {
        inspection: inspectionWith({
            versionVerified: false,
            bundles: {
                gateway_api: { version: 'v1.6.2', requiredVersion: 'v1.7.0', status: 'unverified' },
            },
        }, { state: 'skipped-existing' }),
    });
    assert.deepEqual(unverified, {
        state: 'unverified',
        label: 'Cannot verify version',
        tone: 'neutral',
        spinning: false,
        errorMessage: null,
        tooltip: 'Presence is proven, but the installed version could not be verified',
    });
    assert.notEqual(unverified.tone, 'warning');
    assert.notEqual(unverified.tone, 'danger');

    // A matching bundle inside a mixed outdated component stays Installed even
    // though the component-wide versionVerified flag is false.
    const mixedMatch = resolveStackRowStatus(crdRow, {
        inspection: inspectionWith({
            versionVerified: false,
            bundles: {
                gateway_api: { version: 'v1.7.0', requiredVersion: 'v1.7.0', status: 'match' },
            },
        }),
    });
    assert.deepEqual(mixedMatch, {
        state: 'ready',
        label: 'Installed',
        tone: 'success',
        spinning: false,
        errorMessage: null,
        tooltip: null,
    });

    // Component-wide unverified metadata without per-bundle status stays neutral.
    const globalUnverified = resolveStackRowStatus(crdRow, {
        inspection: {
            components: [{
                key: 'gateway.crds',
                state: 'skipped-existing',
                metadata: { versionVerified: false },
            }],
        },
    });
    assert.equal(globalUnverified.state, 'unverified');
    assert.equal(globalUnverified.label, 'Cannot verify version');
    assert.equal(globalUnverified.tone, 'neutral');

    const match = resolveStackRowStatus(crdRow, {
        inspection: inspectionWith({
            versionVerified: true,
            bundles: {
                gateway_api: { version: 'v1.7.0', requiredVersion: 'v1.7.0', status: 'match' },
            },
        }, { state: 'skipped-existing' }),
    });
    assert.deepEqual(match, {
        state: 'ready',
        label: 'Installed',
        tone: 'success',
        spinning: false,
        errorMessage: null,
        tooltip: null,
    });

    const missing = resolveStackRowStatus(crdRow, {
        inspection: inspectionWith({
            versionVerified: false,
            bundles: {
                gateway_api: { requiredVersion: 'v1.7.0', status: 'missing' },
            },
        }, { state: 'absent' }),
    });
    assert.deepEqual(missing, {
        state: 'to_be_installed',
        label: 'To be installed',
        tone: 'info',
        spinning: false,
        errorMessage: null,
        tooltip: 'Will be installed during Execute',
    });

    // Served-API version mismatch keeps bundle statuses at match; the component
    // error must win over Installed.
    const servedMismatch = resolveStackRowStatus(crdRow, {
        inspection: inspectionWith({
            versionVerified: false,
            bundles: {
                gateway_api: { version: 'v1.7.0', requiredVersion: 'v1.7.0', status: 'match' },
            },
        }, {
            state: 'version-mismatch',
            detail: 'The CRD gateways.gateway.networking.k8s.io does not serve v1, which Lens requires.',
        }),
    });
    assert.equal(servedMismatch.state, 'failed');
    assert.equal(servedMismatch.label, 'Version mismatch');
    assert.equal(servedMismatch.tone, 'danger');
    assert.match(servedMismatch.tooltip, /does not serve v1/);

    // Served-API mismatch also wins when annotations yield older/unverified/missing bundles.
    for (const bundleStatus of ['older', 'unverified', 'missing']) {
        const servedMismatchInspection = inspectionWith({
            versionVerified: false,
            bundles: {
                gateway_api: {
                    version: bundleStatus === 'older' ? 'v1.6.2' : undefined,
                    requiredVersion: 'v1.7.0',
                    status: bundleStatus,
                },
            },
        }, {
            state: 'version-mismatch',
            detail: 'The CRD gateways.gateway.networking.k8s.io does not serve v1, which Lens requires.',
        });
        const status = resolveStackRowStatus(crdRow, { inspection: servedMismatchInspection });
        assert.equal(status.state, 'failed');
        assert.equal(status.label, 'Version mismatch');
        assert.equal(status.tone, 'danger');
        assert.match(status.tooltip, /does not serve v1/);
        assert.equal(
            reuseComponentLabel(servedMismatchInspection, 'gateway.crds', { bundle: 'gateway_api' }),
            null,
        );
    }

    const unhealthyMatch = resolveStackRowStatus(crdRow, {
        inspection: inspectionWith({
            versionVerified: false,
            bundles: {
                gateway_api: { version: 'v1.7.0', requiredVersion: 'v1.7.0', status: 'match' },
            },
        }, { state: 'unhealthy', detail: 'controller crashes' }),
    });
    assert.equal(unhealthyMatch.state, 'failed');
    assert.equal(unhealthyMatch.tone, 'danger');
    assert.equal(unhealthyMatch.tooltip, 'controller crashes');

    const unknownMatch = resolveStackRowStatus(crdRow, {
        inspection: inspectionWith({
            versionVerified: false,
            bundles: {
                gateway_api: { version: 'v1.7.0', requiredVersion: 'v1.7.0', status: 'match' },
            },
        }, { state: 'unknown' }),
    });
    assert.equal(unknownMatch.state, 'unverified');
    assert.equal(unknownMatch.tone, 'neutral');

    const absentMatch = resolveStackRowStatus(crdRow, {
        inspection: inspectionWith({
            versionVerified: false,
            bundles: {
                gateway_api: { version: 'v1.7.0', requiredVersion: 'v1.7.0', status: 'match' },
            },
        }, { state: 'absent' }),
    });
    assert.equal(absentMatch.state, 'to_be_installed');
    assert.equal(absentMatch.tone, 'info');

    // Without inspection metadata the existing crdStatus fallback is unchanged.
    assert.deepEqual(
        resolveStackRowStatus(crdRow, {
            inspection: { components: [{ key: 'gateway.crds', state: 'skipped-existing' }] },
            crdStatus: { gateway_api: 'ready' },
        }),
        { state: 'ready', label: 'Installed', tone: 'success', spinning: false, errorMessage: null, tooltip: null },
    );
    assert.deepEqual(
        resolveStackRowStatus(crdRow, { inspection: { components: [] }, crdStatus: { gateway_api: 'unknown' } }),
        {
            state: 'to_be_installed',
            label: 'To be installed',
            tone: 'info',
            spinning: false,
            errorMessage: null,
            tooltip: 'Will be checked and installed during Execute if needed',
        },
    );
});

test('resolveStackRowStatus finds a bundle under any inspection component, preferring the row key', () => {
    const row = {
        label: 'llm-d Router CRDs',
        value: 'v1.1.0',
        crd: 'llm_d_router',
        reuseKey: 'stack.crds',
    };
    // crdsEnabled=false plans carry all bundles on gateway.crds.
    const gatewayOnly = {
        components: [{
            key: 'gateway.crds',
            state: 'outdated',
            metadata: {
                versionVerified: false,
                bundles: {
                    llm_d_router: { version: 'v1.0.0', requiredVersion: 'v1.1.0', status: 'older' },
                },
            },
        }],
    };
    const resolved = resolveStackRowStatus(row, { inspection: gatewayOnly });
    assert.equal(resolved.state, 'to_be_upgraded');
    assert.equal(resolved.label, 'Will upgrade');
    assert.equal(resolved.tone, 'info');

    const preferred = {
        components: [
            {
                key: 'stack.crds',
                metadata: {
                    versionVerified: true,
                    bundles: {
                        llm_d_router: { version: 'v1.1.0', requiredVersion: 'v1.1.0', status: 'match' },
                    },
                },
            },
            {
                key: 'gateway.crds',
                metadata: {
                    versionVerified: true,
                    bundles: {
                        llm_d_router: { version: 'v1.0.0', requiredVersion: 'v1.1.0', status: 'older' },
                    },
                },
            },
        ],
    };
    assert.equal(resolveStackRowStatus(row, { inspection: preferred }).state, 'ready');
});

test('reuseComponentLabel honors version-verified bundle metadata', () => {
    const adminVerified = {
        components: [{
            key: 'gateway.crds',
            state: 'skipped-existing',
            metadata: {
                versionVerified: true,
                source: 'admin-record',
                verifiedAt: '2026-02-03T12:00:00Z',
                bundles: {
                    gateway_api: { version: 'v1.7.0', requiredVersion: 'v1.7.0', status: 'match' },
                    gateway_api_inference_extension: { version: 'v1.0.0', requiredVersion: 'v1.0.0', status: 'match' },
                },
            },
        }],
    };
    assert.equal(
        reuseComponentLabel(adminVerified, 'gateway.crds', { bundle: 'gateway_api' }),
        'Reused (verified by administrator on 2026-02-03)',
    );

    const legacyVerified = {
        components: [{
            key: 'stack.crds',
            state: 'skipped-existing',
            metadata: {
                versionVerified: true,
                source: 'legacy-marker',
                verifiedAt: '2026-02-01T00:00:00Z',
                bundles: {
                    llm_d_router: { version: 'v1.1.0', requiredVersion: 'v1.1.0', status: 'match' },
                },
            },
        }],
    };
    assert.equal(
        reuseComponentLabel(legacyVerified, 'stack.crds', { bundle: 'llm_d_router' }),
        'Reused (earlier admin handoff on 2026-02-01)',
    );

    // A matching bundle on an otherwise outdated component is reusable for that row.
    const partlyOutdated = {
        components: [{
            key: 'gateway.crds',
            state: 'outdated',
            metadata: {
                versionVerified: false,
                bundles: {
                    gateway_api: { version: 'v1.6.2', requiredVersion: 'v1.7.0', status: 'older' },
                    gateway_api_inference_extension: { version: 'v1.0.0', requiredVersion: 'v1.0.0', status: 'match' },
                },
            },
        }],
    };
    assert.equal(reuseComponentLabel(partlyOutdated, 'gateway.crds', { bundle: 'gateway_api' }), null);
    assert.equal(
        reuseComponentLabel(partlyOutdated, 'gateway.crds', { bundle: 'gateway_api_inference_extension' }),
        'Reused',
    );
    assert.equal(reuseComponentLabel(partlyOutdated, 'gateway.crds'), null);

    const unverified = {
        components: [{
            key: 'gateway.crds',
            state: 'skipped-existing',
            metadata: {
                versionVerified: false,
                bundles: {
                    gateway_api: { version: 'v1.6.2', requiredVersion: 'v1.7.0', status: 'unverified' },
                },
            },
        }],
    };
    assert.equal(reuseComponentLabel(unverified, 'gateway.crds', { bundle: 'gateway_api' }), null);
    assert.equal(reuseComponentLabel(unverified, 'gateway.crds'), null);
    assert.equal(componentReused(unverified, 'gateway.crds'), false);

    // A component-wide unverified marker still allows a per-bundle match.
    const mixedUnverified = {
        components: [{
            key: 'stack.crds',
            state: 'skipped-existing',
            metadata: {
                versionVerified: false,
                bundles: {
                    llm_d_router: { version: 'v1.1.0', requiredVersion: 'v1.1.0', status: 'match' },
                    gateway_api_inference_extension: { version: 'v1.0.0', requiredVersion: 'v1.1.0', status: 'unverified' },
                },
            },
        }],
    };
    assert.equal(
        reuseComponentLabel(mixedUnverified, 'stack.crds', { bundle: 'llm_d_router' }),
        'Reused',
    );
    assert.equal(
        reuseComponentLabel(mixedUnverified, 'stack.crds', { bundle: 'gateway_api_inference_extension' }),
        null,
    );

    // Served-API version mismatch suppresses reuse even when bundles report match.
    const servedMismatch = {
        components: [{
            key: 'gateway.crds',
            state: 'version-mismatch',
            detail: 'The CRD gateways.gateway.networking.k8s.io does not serve v1, which Lens requires.',
            metadata: {
                versionVerified: false,
                bundles: {
                    gateway_api: { version: 'v1.7.0', requiredVersion: 'v1.7.0', status: 'match' },
                },
            },
        }],
    };
    assert.equal(reuseComponentLabel(servedMismatch, 'gateway.crds', { bundle: 'gateway_api' }), null);
    assert.equal(
        resolveStackRowStatus(
            { label: 'Kubernetes Gateway API', value: 'v1.7.0', crd: 'gateway_api', reuseKey: 'gateway.crds' },
            { inspection: servedMismatch },
        ).label,
        'Version mismatch',
    );

    const stateByStatus = {
        older: 'outdated',
        newer: 'version-mismatch',
        mismatch: 'version-mismatch',
        unverified: 'skipped-existing',
    };
    for (const status of Object.keys(stateByStatus)) {
        const inspection = {
            components: [{
                key: 'gateway.crds',
                state: stateByStatus[status],
                metadata: {
                    versionVerified: false,
                    bundles: {
                        gateway_api: { version: 'v1.6.2', requiredVersion: 'v1.7.0', status },
                    },
                },
            }],
        };
        assert.equal(reuseComponentLabel(inspection, 'gateway.crds', { bundle: 'gateway_api' }), null);
    }

    // A component stored under gateway.crds still resolves the llm_d_router bundle.
    const gatewayOnly = {
        components: [{
            key: 'gateway.crds',
            state: 'outdated',
            metadata: {
                versionVerified: false,
                bundles: {
                    llm_d_router: { version: 'v1.1.0', requiredVersion: 'v1.1.0', status: 'match' },
                },
            },
        }],
    };
    assert.equal(reuseComponentLabel(gatewayOnly, 'stack.crds', { bundle: 'llm_d_router' }), 'Reused');
    assert.equal(resolveStackRowStatus(
        { label: 'llm-d Router CRDs', value: 'v1.1.0', crd: 'llm_d_router', reuseKey: 'stack.crds' },
        { inspection: gatewayOnly },
    ).state, 'ready');
});

test('an outdated v1.0 cluster upgrades changed bundles while keeping a matching bundle reused', () => {
    // Real backend shape: outdated -> versionVerified false globally, per-bundle
    // statuses still distinguish older bundles from a matching one.
    const inspection = {
        components: [
            {
                key: 'gateway.crds',
                state: 'outdated',
                metadata: {
                    versionVerified: false,
                    bundles: {
                        gateway_api: { version: 'v1.6.2', requiredVersion: 'v1.7.0', status: 'older' },
                        gateway_api_inference_extension: {
                            version: 'v1.0.0',
                            requiredVersion: 'v1.0.0',
                            status: 'match',
                        },
                    },
                },
            },
            {
                key: 'stack.crds',
                state: 'outdated',
                metadata: {
                    versionVerified: false,
                    bundles: {
                        llm_d_router: { version: 'v1.0.0', requiredVersion: 'v1.1.0', status: 'older' },
                    },
                },
            },
        ],
    };
    const gatewayRow = {
        label: 'Kubernetes Gateway API',
        value: 'v1.7.0',
        crd: 'gateway_api',
        reuseKey: 'gateway.crds',
    };
    const gieRow = {
        label: 'Gateway API Inference Extension',
        value: 'v1.0.0',
        crd: 'gateway_api_inference_extension',
        reuseKey: 'stack.crds',
    };
    const routerRow = {
        label: 'llm-d Router CRDs',
        value: 'v1.1.0',
        crd: 'llm_d_router',
        reuseKey: 'stack.crds',
    };

    const gatewayStatus = resolveStackRowStatus(gatewayRow, { inspection });
    assert.equal(gatewayStatus.state, 'to_be_upgraded');
    assert.equal(gatewayStatus.label, 'Will upgrade');
    assert.equal(gatewayStatus.tone, 'info');
    assert.equal(gatewayStatus.tooltip, 'Update required: installed v1.6.2; Lens will apply pinned v1.7.0 during Execute');

    const routerStatus = resolveStackRowStatus(routerRow, { inspection });
    assert.equal(routerStatus.state, 'to_be_upgraded');
    assert.equal(routerStatus.label, 'Will upgrade');
    assert.equal(routerStatus.tone, 'info');
    assert.equal(routerStatus.tooltip, 'Update required: installed v1.0.0; Lens will apply pinned v1.1.0 during Execute');

    const gieStatus = resolveStackRowStatus(gieRow, { inspection });
    assert.equal(gieStatus.state, 'ready');
    assert.equal(gieStatus.label, 'Installed');
    assert.equal(gieStatus.tone, 'success');

    assert.equal(reuseComponentLabel(inspection, 'gateway.crds', { bundle: 'gateway_api' }), null);
    assert.equal(reuseComponentLabel(inspection, 'stack.crds', { bundle: 'llm_d_router' }), null);
    // The GIE row's preferred key is stack.crds, which has no GIE bundle; the
    // lookup still finds it on gateway.crds.
    assert.equal(
        reuseComponentLabel(inspection, 'stack.crds', { bundle: 'gateway_api_inference_extension' }),
        'Reused',
    );
});

test('applyReuseDefaults never disables the accelerator exporter', () => {
    const fields = applyReuseDefaults(
        { lensNamespace: 'lens-system-josh-1' },
        {
            ...REUSE_INSPECTION,
            suggestions: { ...REUSE_INSPECTION.suggestions, installAcceleratorExporters: false },
        },
    );
    assert.equal(fields.installAcceleratorExporters, undefined);
});

test('an adopted volume with an unreadable PV requires the operator to supply its source', () => {
    const inspection = {
        ...REUSE_INSPECTION,
        storage: { ...REUSE_INSPECTION.storage, kind: null, hostPath: null },
    };
    const fields = applyReuseDefaults({ lensNamespace: 'lens-system-josh-1' }, inspection);
    assert.equal(fields.storageAdoptSourceUnknown, true);
    assert.equal(fields.storageKind, 'local-disk');

    const base = {
        ...FULL_STATE,
        lensNamespace: 'lens-system-josh-1',
        storageKind: 'local-disk',
        storageCapacity: '50Gi',
        storageAdoptExisting: fields.storageAdoptExisting,
        storageAdoptSourceUnknown: true,
    };
    assert.equal(storageStepValid({ ...base, hostPath: '' }), false);
    assert.equal(storageStepValid({ ...base, hostPath: '/mnt/data/huggingface-cache' }), true);
});

test('a user-supplied adopted source is marked on the plan', () => {
    const plan = planConfigFromWizardState({
        ...FULL_STATE,
        lensNamespace: 'lens-system-josh-1',
        storageKind: 'local-disk',
        storageCapacity: '50Gi',
        hostPath: '/mnt/data/huggingface-cache',
        storageAdoptExisting: {
            pvcName: 'prism-storage-storage-07754e68',
            pvName: 'prism-storage-storage-07754e68',
            ownerId: 'storage-07754e68',
        },
        storageAdoptSourceUnknown: true,
    });

    assert.equal(plan.storage.hostPath, '/mnt/data/huggingface-cache');
    assert.equal(plan.storage.adoptExisting.sourceSupplied, true);
});

const REUSABLE_INSPECTION = {
    ...REUSE_INSPECTION,
    gateway: {
        name: 'lens-inference-gateway',
        namespace: 'lens-system-josh-1',
        provider: 'istio',
        healthy: true,
    },
    hfSecret: { name: 'hf-token-926f1a64', namespace: 'lens-system-josh-1' },
    storage: {
        ...REUSE_INSPECTION.storage,
        kind: 'local-disk',
        hostPath: '/mnt/data/huggingface-cache',
        source: 'admin-record',
        sourceVerified: true,
    },
    components: [
        ...REUSE_INSPECTION.components,
        { key: 'gateway.authz', state: 'skipped-existing' },
        { key: 'inotify', state: 'running' },
        { key: 'accelerator:intel:dra', state: 'installed' },
        { key: 'monitoring', state: 'skipped-existing' },
        { key: 'monitoring.grafana', state: 'skipped-existing' },
    ],
};

test('reuse summaries expose only items the inspection proved reusable', () => {
    const reuse = reuseSummaries(REUSABLE_INSPECTION);

    assert.equal(componentReused(REUSABLE_INSPECTION, 'gateway.crds'), true);
    assert.deepEqual(reuse.gateway, {
        provider: 'istio',
        name: 'lens-inference-gateway',
        namespace: 'lens-system-josh-1',
    });
    assert.deepEqual(reuse.authz, { namespace: 'lens-system-josh-1', host: '' });
    assert.deepEqual(reuse.inotify, { namespace: 'lens-system-josh-1' });
    assert.deepEqual(reuse.accelerators, {
        namespace: 'lens-system-josh-1',
        items: [{ vendor: 'intel', mode: 'dra' }],
    });
    assert.deepEqual(reuse.monitoring, {
        namespace: 'monitoring',
        grafanaNamespace: 'monitoring',
        grafanaReused: true,
    });
    assert.deepEqual(reuse.hfSecret, { name: 'hf-token-926f1a64', namespace: 'lens-system-josh-1' });
    assert.equal(reuse.storage.pvcName, 'prism-storage-storage-07754e68');
    assert.equal(reuse.storage.kind, 'local-disk');
    assert.equal(reuse.storage.capacity, '50Gi');
    assert.equal(reuse.storage.sourceVerified, true);
});

test('reuse defaults and summaries fall back to top-level detected storage and HF secret', () => {
    const inspection = {
        exists: true,
        lensNamespace: 'lens-system-reused',
        hfSecret: { name: 'shared-token', namespace: 'lens-system-reused' },
        storage: {
            pvcName: 'retained-pvc',
            kind: 'local-disk',
            capacity: '20Gi',
            hostPath: '/mnt/models',
            source: 'pvc-annotation',
            sourceVerified: false,
        },
        suggestions: {},
    };

    const fields = applyReuseDefaults({ lensNamespace: 'lens-system-reused' }, inspection);
    assert.equal(fields.hfTokenExternal, true);
    assert.equal(fields.secretName, 'shared-token');
    assert.equal(fields.secretNamespace, 'lens-system-reused');
    assert.equal(fields.storageAdoptExisting.pvcName, 'retained-pvc');
    assert.equal(fields.storageKind, 'local-disk');
    assert.equal(fields.storageCapacity, '20Gi');
    assert.equal(fields.hostPath, '/mnt/models');

    const reuse = reuseSummaries(inspection);
    assert.deepEqual(reuse.hfSecret, { name: 'shared-token', namespace: 'lens-system-reused' });
    assert.equal(reuse.storage.pvcName, 'retained-pvc');
    assert.equal(reuse.storage.kind, 'local-disk');
    assert.equal(reuse.storage.capacity, '20Gi');
});

test('reuse summaries keep inputs when evidence is missing, unhealthy or unknown', () => {
    const inspection = {
        ...REUSABLE_INSPECTION,
        gateway: null,
        hfSecret: null,
        storage: { ...REUSABLE_INSPECTION.storage, kind: null },
        components: [
            { key: 'gateway.authz', state: 'unhealthy' },
            { key: 'inotify', state: 'unknown' },
            { key: 'accelerator:intel:dra', state: 'version-mismatch' },
            { key: 'monitoring', state: 'error' },
        ],
        suggestions: {
            ...REUSABLE_INSPECTION.suggestions,
            hfTokenSecret: undefined,
        },
    };

    const reuse = reuseSummaries(inspection);

    assert.equal(reuse.gateway, null);
    assert.equal(reuse.authz, null);
    assert.equal(reuse.inotify, null);
    assert.equal(reuse.accelerators, null);
    assert.equal(reuse.monitoring, null);
    assert.equal(reuse.hfSecret, null);
    // The retained volume's source is unknown, so the operator still supplies it.
    assert.equal(reuse.storage, null);
    assert.deepEqual(reuseSummaries({ exists: false }), {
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
    });
});

test('reused items keep their plan values and do not block the gateway step', () => {
    const fields = applyReuseDefaults({ lensNamespace: 'lens-system-josh-1' }, REUSABLE_INSPECTION);
    const state = {
        ...FULL_STATE,
        ...fields,
        // The inspection proves ext_authz exists, but a previous default could
        // still be empty; the reused Gateway itself must never block Next.
        gatewayAuthzHost: '',
        gatewayReused: Boolean(reuseSummaries(REUSABLE_INSPECTION).gateway),
        monitoringNamespace: 'monitoring',
        grafanaNamespace: 'monitoring',
        storageCapacity: '50Gi',
    };

    assert.equal(wizardStepCanAdvance('gateway', state), true);
    assert.equal(wizardStepCanAdvance('versions', state), true);
    assert.equal(wizardStepCanAdvance('storage', state), true);

    const plan = planConfigFromWizardState(state);
    assert.equal(plan.gateway.provider, 'istio');
    assert.equal(plan.gateway.name, 'lens-inference-gateway');
    assert.deepEqual(plan.accelerators.map((entry) => [entry.vendor, entry.mode]), [['intel', 'dra']]);
    assert.equal(plan.monitoring.mode, 'existing');
    assert.equal(plan.monitoring.namespace, 'monitoring');
    assert.equal(plan.hfTokenSecret.tokenSource, 'existing-secret:hf-token-926f1a64');
    assert.equal(plan.storage.adoptExisting.pvcName, 'prism-storage-storage-07754e68');
    assert.equal(plan.storage.kind, 'local-disk');
});

test('changing the Lens namespace resets every reuse-derived field', () => {
    const reused = {
        ...FULL_STATE,
        ...applyReuseDefaults({ lensNamespace: 'lens-system-josh-1' }, REUSABLE_INSPECTION),
        monitoringNamespace: 'monitoring',
        grafanaNamespace: 'monitoring',
        storageCapacity: '50Gi',
    };
    const reset = reuseResetFields({ lensHosts: ['lens.example.com'] });

    assert.deepEqual(reset.selectedAccelerators, {});
    assert.equal(reset.monitoringMode, 'managed');
    assert.equal(reset.monitoringNamespace, '');
    assert.equal(reset.secretName, 'lens-hf-token');
    assert.equal(reset.secretNamespace, '');
    assert.equal(reset.storageAdoptExisting, null);
    assert.equal(reset.storageAdoptSourceUnknown, false);
    assert.equal(reset.storageCapacity, '');
    assert.equal(reset.hostPath, '');
    assert.equal(reset.gatewayAuthzHost, 'lens.example.com');

    const state = { ...reused, ...reset, hfToken: '', hfTokenSaved: false };
    const plan = planConfigFromWizardState(state);
    assert.deepEqual(plan.accelerators, []);
    assert.equal(plan.monitoring.mode, 'managed');
    assert.equal(plan.monitoring.namespace, state.lensNamespace);
    assert.equal(plan.hfTokenSecret.tokenSource, 'create-secret');
    // Nothing is configured for the new namespace until Storage is filled in.
    assert.equal(plan.storage.kind, 'none');
    assert.equal(plan.stack.imagePrepullEnabled, false);
});

test('the wizard renders reuse summaries in place of inputs and resets them on a namespace change', () => {
    const source = readFileSync(new URL('./CreateClusterWizard.jsx', import.meta.url), 'utf8');

    assert.match(source, /function ReuseSummary/);
    for (const item of ['gateway', 'authz', 'inotify', 'accelerators', 'monitoring']) {
        assert.match(source, new RegExp(`reuse\\.${item} \\?`), item);
    }
    assert.match(source, /storageSummaryVisible \?/);
    assert.match(source, /storagePickerVisible/);
    assert.match(source, /reuse\.monitoringCandidates\.length > 0/);
    assert.match(
        source,
        /if \(namespaceChanged\) \{\s*resetFields = resetReuseState\(currentLensNamespace\);\s*reuseInspectionKeyRef\.current = null;\s*\}/,
    );
    assert.match(source, /const reuseOptOutInForce = isReuseOptedOut\(reuseOptOutKeys, reuseOptOutKey\);/);
});

test('reuseSummariesForAppliedScopes empties only the scopes whose defaults are not applied', () => {
    const all = reuseSummaries(REUSABLE_INSPECTION);
    assert.ok(all.gateway && all.authz && all.monitoring && all.hfSecret && all.storage);

    assert.deepEqual(reuseSummariesForAppliedScopes(all, { gateway: true, lens: true }), all);

    const lensOnly = reuseSummariesForAppliedScopes(all, { gateway: false, lens: true });
    assert.equal(lensOnly.gateway, null);
    assert.deepEqual(lensOnly.gatewayCandidates, []);
    assert.equal(lensOnly.gatewayProviderKnown, false);
    assert.equal(lensOnly.authz, null);
    assert.deepEqual(lensOnly.storage, all.storage);
    assert.deepEqual(lensOnly.storageCandidates, all.storageCandidates);
    assert.deepEqual(lensOnly.monitoring, all.monitoring);
    assert.deepEqual(lensOnly.accelerators, all.accelerators);
    assert.deepEqual(lensOnly.hfSecret, all.hfSecret);

    const none = reuseSummariesForAppliedScopes(all, { gateway: false, lens: false });
    assert.deepEqual(none, {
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
    });
});

test('reuseDisplay describes the applied decision, not the retained inspection', () => {
    const evidence = reuseSummaries(REUSABLE_INSPECTION);
    const lensKey = reuseInspectionKey('cluster-1', 'lens-system-josh-1');
    const pairKey = reuseInspectionKey('cluster-1', 'lens-system-josh-1');
    const sharedPairKey = reuseInspectionKey('cluster-1', 'lens-system-josh-1', 'shared-gateway');

    // Full inspection applied defaults for the selected pair.
    const full = reuseDisplay({
        evidence,
        applied: { lensKey, pairKey },
        lensKey,
        pairKey,
        optedOut: false,
        clearedScopes: [],
    });
    assert.deepEqual(full.summaries, evidence);
    assert.equal(full.banner.state, 'reused');
    assert.deepEqual(full.banner.scopes, ['Gateway', 'Accelerator', 'Monitoring', 'HF token', 'Model Storage']);
    assert.equal(full.banner.remembered, false);

    // A Gateway edit invalidates only the Gateway scope; Lens fields stay applied.
    const gatewayEdit = reuseDisplay({
        evidence,
        applied: { lensKey, pairKey },
        lensKey,
        pairKey: sharedPairKey,
        optedOut: false,
        clearedScopes: [],
    });
    assert.equal(gatewayEdit.summaries.gateway, null);
    assert.equal(gatewayEdit.summaries.authz, null);
    assert.equal(gatewayEdit.summaries.storage?.pvcName, 'prism-storage-storage-07754e68');
    assert.equal(gatewayEdit.banner.state, 'reused');
    assert.deepEqual(gatewayEdit.banner.scopes, ['Accelerator', 'Monitoring', 'HF token', 'Model Storage']);

    // Cleared defaults (a recorded opt-out for the old pair) followed by a
    // Gateway namespace change: the retained inspection still proves reusable
    // items, but no scope of the new pair is applied, so nothing is summarised.
    const afterReset = reuseDisplay({
        evidence,
        applied: { lensKey: null, pairKey: null },
        lensKey,
        pairKey: sharedPairKey,
        optedOut: false,
        clearedScopes: ['Gateway', 'Model Storage'],
    });
    assert.ok(evidence.storage);
    assert.equal(afterReset.summaries.storage, null);
    assert.equal(afterReset.summaries.gateway, null);
    assert.deepEqual(afterReset.summaries.storageCandidates, []);
    assert.equal(afterReset.banner.state, 'cleared');
    assert.deepEqual(afterReset.banner.scopes, ['Gateway', 'Model Storage']);
    assert.equal(afterReset.banner.remembered, false);

    // A Gateway-only re-inspection applies only the Gateway scope; the cleared
    // Lens scope stays hidden although its evidence is present.
    const gatewayOnly = reuseDisplay({
        evidence,
        applied: { lensKey: null, pairKey: sharedPairKey },
        lensKey,
        pairKey: sharedPairKey,
        optedOut: false,
        clearedScopes: ['Gateway', 'Model Storage'],
    });
    assert.equal(gatewayOnly.summaries.gateway?.provider, 'istio');
    assert.equal(gatewayOnly.summaries.storage, null);
    assert.equal(gatewayOnly.banner.state, 'reused');
    assert.deepEqual(gatewayOnly.banner.scopes, ['Gateway']);

    // A recorded opt-out is announced as remembered.
    const optedOut = reuseDisplay({
        evidence,
        applied: { lensKey: null, pairKey: null },
        lensKey,
        pairKey,
        optedOut: true,
        clearedScopes: ['Gateway', 'Model Storage'],
    });
    assert.equal(optedOut.banner.state, 'cleared');
    assert.equal(optedOut.banner.remembered, true);
});

test('reuse applied markers and the rewritten capacity wiring stay wired', () => {
    const source = readFileSync(new URL('./CreateClusterWizard.jsx', import.meta.url), 'utf8');
    // resetReuseState clears both markers; the Gateway input handler clears the pair.
    assert.match(source, /setReuseApplied\(\{ lensKey: null, pairKey: null \}\);/);
    assert.match(source, /setReuseApplied\(\(current\) => \(\{ \.\.\.current, pairKey: null \}\)\);/);
    // runReuseInspection marks both scopes only for a full application, and
    // keeps the Lens marker as-is for a Gateway-only re-inspection.
    assert.match(
        source,
        /setReuseApplied\(\(current\) => \(optedOut\s*\?\s*\{ lensKey: null, pairKey: null \}\s*:\s*\{\s*lensKey: gatewayOnly \? current\.lensKey : reuseInspectionKey\(clusterId, target\),\s*pairKey: key,\s*\}\)\);/,
    );
    // The dead post-inspection capacity clamp is gone.
    assert.doesNotMatch(source, /appliedFields\.storageCapacity = /);
    assert.doesNotMatch(source, /function adoptedStorageCapacity/);
});

test('resetting reuse state restores the default accelerator selection', () => {
    const source = readFileSync(new URL('./CreateClusterWizard.jsx', import.meta.url), 'utf8');
    const match = source.match(
        /const resetReuseState = useCallback\(\(previousLensNamespace = lensNamespace, \{ keepInspection = false \} = \{\}\) => \{[\s\S]*?selectedAccelerators: defaultSelectedAccelerators\(acceleratorVendors, accessModesForVendor\)[\s\S]*?\}, \[acceleratorVendors, applyAcceleratorSource, applyWizardFields, gatewayNamespace, lensHosts, lensNamespace\]\);/,
    );
    assert.ok(match);
    // "Change" keeps the inspected key so Back -> Next does not re-inspect.
    assert.doesNotMatch(match[0], /reuseInspectionKeyRef/);
});

test('missingStorageReuseFields backfills only storage for a resumed unconfigured draft', () => {
    assert.equal(resumedStorageUnconfigured(planToWizardFields({ storage: { kind: 'none' } })), true);
    assert.equal(resumedStorageUnconfigured(planToWizardFields(STORED_PLAN)), false);
    assert.equal(resumedStorageUnconfigured({ storageAdoptExisting: { pvcName: 'p' } }), false);

    const partial = planToWizardFields({ storage: { kind: 'none' } });
    const fields = missingStorageReuseFields(partial, REUSE_INSPECTION, {
        lensNamespace: 'lens-system-josh-1',
    });
    assert.equal(fields.storageAdoptExisting.pvcName, 'prism-storage-storage-07754e68');
    assert.equal(fields.storageKind, 'local-disk');
    assert.equal(fields.storageCapacity, '50Gi');
    assert.equal(fields.storageNamespace, 'lens-system-josh-1');
    assert.equal(fields.storageNamespaceMode, 'existing');
    assert.equal(fields.storageName, 'prism-storage-storage-07754e68');
    assert.equal(fields.storageAdoptSourceOrigin, 'admin-record');
    assert.equal(fields.storageAdoptSourceVerified, true);
    assert.equal(fields.storageAdoptSourceUnknown, false);
    for (const key of [
        'gatewayProvider',
        'gatewayNamespaceMode',
        'monitoringMode',
        'selectedAccelerators',
        'hfTokenExternal',
        'secretName',
        'imagePrepullEnabled',
    ]) {
        assert.equal(fields[key], undefined, key);
    }

    assert.deepEqual(
        missingStorageReuseFields(planToWizardFields(STORED_PLAN), REUSE_INSPECTION, {
            lensNamespace: 'lens-system-josh-1',
        }),
        {},
    );
    assert.deepEqual(
        missingStorageReuseFields(partial, { exists: false }, { lensNamespace: 'lens-system-josh-1' }),
        {},
    );
    assert.deepEqual(
        missingStorageReuseFields(partial, REUSE_INSPECTION, { lensNamespace: '' }),
        {},
    );
    assert.deepEqual(
        missingStorageReuseFields(partial, {
            ...REUSE_INSPECTION,
            storage: null,
            suggestions: { ...REUSE_INSPECTION.suggestions, storage: undefined },
            storageCandidates: [],
        }, { lensNamespace: 'lens-system-josh-1' }),
        {},
    );

    const unknown = missingStorageReuseFields(partial, {
        ...REUSABLE_INSPECTION,
        storage: null,
        suggestions: { ...REUSABLE_INSPECTION.suggestions, storage: undefined },
        storageCandidates: [{
            pvcName: 'unknown-pvc',
            lensOwned: false,
            adoptable: false,
            kind: null,
            capacity: '10Gi',
            source: 'unknown',
        }],
    }, { lensNamespace: 'lens-system-josh-1' });
    assert.equal(unknown.storageAdoptSourceUnknown, true);
    assert.equal('hostPath' in unknown, false);
    assert.equal('nfsServer' in unknown, false);
    assert.equal('nfsPath' in unknown, false);
});

test('missingHfSecretReuseFields backfills only the HF secret for a resumed create-secret draft', () => {
    const partial = planToWizardFields({
        storage: { kind: 'none' },
        hfTokenSecret: { tokenSource: 'create-secret', secretNamespaceMode: 'create' },
    });
    const inspection = {
        exists: true,
        lensNamespace: 'lens-system-josh-2',
        hfSecret: { name: 'lens-hf-token', namespace: 'lens-system-josh-2' },
        suggestions: {},
    };
    const fields = missingHfSecretReuseFields(partial, inspection, {
        lensNamespace: 'lens-system-josh-2',
    });
    assert.deepEqual(fields, {
        hfTokenExternal: true,
        secretName: 'lens-hf-token',
        secretNamespace: 'lens-system-josh-2',
        secretNamespaceMode: 'existing',
    });
    assert.deepEqual(
        missingHfSecretReuseFields(partial, inspection, {
            lensNamespace: 'lens-system-josh-2',
            draftHfTokenSaved: true,
        }),
        {},
    );
    const external = planToWizardFields({
        hfTokenSecret: {
            tokenSource: 'existing-secret:other-token',
            secretName: 'other-token',
            secretNamespace: 'lens-system-josh-2',
            secretNamespaceMode: 'existing',
        },
    });
    assert.deepEqual(
        missingHfSecretReuseFields(external, inspection, { lensNamespace: 'lens-system-josh-2' }),
        {},
    );
    assert.deepEqual(
        missingHfSecretReuseFields(partial, { exists: false }, { lensNamespace: 'lens-system-josh-2' }),
        {},
    );
    assert.deepEqual(
        missingHfSecretReuseFields(
            partial,
            { exists: true, lensNamespace: 'lens-system-josh-2', suggestions: {} },
            { lensNamespace: 'lens-system-josh-2' },
        ),
        {},
    );
    assert.deepEqual(
        missingHfSecretReuseFields(partial, inspection, { lensNamespace: '' }),
        {},
    );

    const plan = planConfigFromWizardState({
        ...FULL_STATE,
        ...partial,
        lensNamespace: 'lens-system-josh-2',
        ...fields,
    });
    assert.equal(plan.hfTokenSecret.tokenSource, 'existing-secret:lens-hf-token');
    assert.equal(plan.hfTokenSecret.secretNamespaceMode, 'existing');
});

test('resuming an unconfigured draft backfills storage and HF secret from namespace inspection', () => {
    const source = readFileSync(new URL('./CreateClusterWizard.jsx', import.meta.url), 'utf8');

    assert.match(source, /const draftHfTokenSaved = Boolean\(detail\?\.draftHfTokenSaved\);\s*setHfTokenSaved\(draftHfTokenSaved\);/);
    assert.match(source, /const resumedLensNamespace = resolveLensNamespace\(\{ cluster: resumedCluster, plan: detail\?\.plan \}\);/);
    assert.match(
        source,
        /await inspectLensNamespace\(resumedCluster\.id, resumedLensNamespace, \{\s*gatewayNamespace: inspectionGatewayNamespace,\s*signal: controller\.signal,\s*\}\);/,
    );
    assert.match(
        source,
        /const resumedReuseKey = reuseInspectionKey\(\s*resumedCluster\.id,\s*resumedLensNamespace,\s*inspectionGatewayNamespace,\s*\);/,
    );
    assert.match(source, /const reuseOptedOut = isReuseOptedOut\(reuseOptOutKeysRef\.current, resumedReuseKey\);/);
    assert.match(
        source,
        /const storageFields = reuseOptedOut\s*\? \{\}\s*: missingStorageReuseFields\(resumedFields, inspection, \{\s*lensNamespace: resumedLensNamespace,\s*\}\);/,
    );
    assert.match(
        source,
        /const hfFields = reuseOptedOut\s*\? \{\}\s*: missingHfSecretReuseFields\(resumedFields, inspection, \{\s*lensNamespace: resumedLensNamespace,\s*draftHfTokenSaved,\s*\}\);/,
    );
    assert.match(source, /const resumedReuseFields = \{ \.\.\.storageFields, \.\.\.hfFields \};/);
    assert.match(
        source,
        /if \(Object\.keys\(resumedReuseFields\)\.length\) \{\s*applyWizardFields\(resumedReuseFields\);\s*reuseInspectionKeyRef\.current = resumedReuseKey;\s*\}/,
    );
});

test('resumed existing HF secrets show the reuse summary instead of the token form', () => {
    const source = readFileSync(new URL('./CreateClusterWizard.jsx', import.meta.url), 'utf8');

    assert.match(source, /const hfSecretSummary = reuse\.hfSecret \|\| \(/);
    assert.match(source, /hfSecretSummary \? \(\s*<ReuseSummary>/);
    assert.match(source, /Existing HF token secret \$\{hfSecretSummary\.namespace\}\/\$\{hfSecretSummary\.name\}/);
    assert.doesNotMatch(source, /reuse\.hfSecret \?/);
});

test('reuseInspectionKey identifies one cluster and trimmed namespace', () => {
    assert.equal(reuseInspectionKey('cluster-1', 'lens-system'), reuseInspectionKey(' cluster-1 ', ' lens-system '));
    assert.notEqual(reuseInspectionKey('cluster-1', 'lens-system'), reuseInspectionKey('cluster-1', 'lens-other'));
    assert.notEqual(reuseInspectionKey('cluster-1', 'lens-system'), reuseInspectionKey('cluster-2', 'lens-system'));
    assert.equal(reuseInspectionKey('cluster-1', '   '), null);
    assert.equal(reuseInspectionKey('', 'lens-system'), null);

    const source = readFileSync(new URL('./CreateClusterWizard.jsx', import.meta.url), 'utf8');
    assert.match(source, /const reuseInspectionKeyRef = useRef\(null\);/);
    assert.match(source, /if \(reuseInspectionKeyRef\.current === key\) \{\s*return \{ inspection: null, appliedFields: null, skipped: true \};/);
    assert.match(source, /reuseInspectionKeyRef\.current = key;/);
    assert.match(
        source,
        /await runReuseInspection\([^;]*;[\s\S]*?await savePlan\(stateForPlan\);[\s\S]*?setStepId\('gateway'\);/,
    );
    // A newly created draft passes its id explicitly: setCluster is async, so
    // the closure's cluster is still null until the next render.
    assert.match(
        source,
        /await savePlan\(stateForPlan, created\.id\);[\s\S]*?setStepId\('gateway'\);/,
    );
    const savePlanMatch = source.match(/const savePlan = async \([^)]*\) => \{[\s\S]*?\n {4}\};/);
    assert.ok(savePlanMatch);
    assert.match(savePlanMatch[0], /putPlan\(targetClusterId,/);
    assert.match(savePlanMatch[0], /clearExecutionToken\(targetClusterId\)/);
});

test('reuseNamespaceFactFields keeps existing namespaces without adopting contents', () => {
    assert.deepEqual(reuseNamespaceFactFields({ exists: true }), {
        gatewayNamespaceMode: 'existing',
        lensNamespaceReused: true,
    });
    assert.deepEqual(reuseNamespaceFactFields({ exists: false, gatewayExists: true }), {
        gatewayNamespaceMode: 'existing',
    });
    assert.deepEqual(reuseNamespaceFactFields({ exists: false, gatewayExists: false }), {
        gatewayNamespaceMode: 'create',
    });
    assert.deepEqual(reuseNamespaceFactFields(null), {});
    assert.deepEqual(reuseNamespaceFactFields({}), {});

    // Merging the facts into a stored plan keeps the existing namespace mode
    // even though the stored plan asked for create.
    const stored = {
        lensNamespace: 'lens-system-josh-1',
        lensNamespaceMode: 'create',
        gateway: {
            provider: 'istio',
            name: 'lens-inference-gateway',
            namespace: 'lens-system-josh-1',
            namespaceMode: 'create',
        },
    };
    const fields = {
        ...planToWizardFields(stored),
        ...reuseNamespaceFactFields({ exists: true, gatewayExists: true }),
    };
    const plan = planConfigFromWizardState(fields);
    assert.equal(plan.gateway.namespaceMode, 'existing');
    assert.equal(plan.lensNamespaceMode, 'existing');
});

test('reuseAffectedScopes lists the steps whose inputs reuse filled in', () => {
    assert.deepEqual(reuseAffectedScopes({}), []);
    assert.deepEqual(reuseAffectedScopes({ authz: { host: 'h' } }), ['Gateway']);
    assert.deepEqual(
        reuseAffectedScopes({
            gateway: {},
            accelerators: {},
            monitoring: {},
            hfSecret: {},
            storage: {},
        }),
        ['Gateway', 'Accelerator', 'Monitoring', 'HF token', 'Model Storage'],
    );
    // REUSABLE_INSPECTION proves a Gateway (and its authz), an accelerator,
    // managed monitoring, an HF Secret and an adoptable PVC, so every scope is
    // affected in wizard order.
    assert.deepEqual(reuseAffectedScopes(reuseSummaries(REUSABLE_INSPECTION)), [
        'Gateway',
        'Accelerator',
        'Monitoring',
        'HF token',
        'Model Storage',
    ]);
});

test('reuse opt-outs persist per namespace pair without leaking', () => {
    const storage = memoryStorage();
    const key = reuseInspectionKey('cluster-1', 'lens-a');
    assert.equal(isReuseOptedOut([], key), false);
    assert.equal(isReuseOptedOut([key], key), true);
    assert.equal(isReuseOptedOut([key], null), false);

    let keys = addReuseOptOutKey([], key);
    assert.deepEqual(keys, [key]);
    keys = addReuseOptOutKey(keys, key);
    assert.deepEqual(keys, [key]);
    keys = addReuseOptOutKey(keys, ' ');
    assert.deepEqual(keys, [key]);
    const capped = addReuseOptOutKey(
        Array.from({ length: REUSE_OPT_OUT_LIMIT }, (_, index) => `key-${index}`),
        'newest',
    );
    assert.equal(capped.length, REUSE_OPT_OUT_LIMIT);
    assert.equal(capped[capped.length - 1], 'newest');
    assert.equal(capped.includes('key-0'), false);

    assert.deepEqual(removeReuseOptOutKey([key, 'other'], key), ['other']);
    assert.deepEqual(removeReuseOptOutKey([key], 'unknown'), [key]);

    saveReuseOptOuts([key], storage);
    assert.deepEqual(loadReuseOptOuts(storage), [key]);
    storage.setItem(REUSE_OPT_OUT_KEY, '{not json');
    assert.deepEqual(loadReuseOptOuts(storage), []);
    assert.deepEqual(loadReuseOptOuts({
        getItem() { throw new Error('storage blocked'); },
    }), []);
    saveReuseOptOuts([], storage);
    assert.equal(REUSE_OPT_OUT_KEY in storage.snapshot(), false);
});

test('a reuse opt-out is scoped to the cluster and both namespaces', () => {
    const keys = [reuseInspectionKey('cluster-1', 'lens-a')];
    assert.equal(isReuseOptedOut(keys, reuseInspectionKey('cluster-1', 'lens-a')), true);
    assert.equal(
        isReuseOptedOut(keys, reuseInspectionKey('cluster-1', 'lens-a', 'shared-gateway')),
        false,
    );
    assert.equal(isReuseOptedOut(keys, reuseInspectionKey('cluster-1', 'lens-b')), false);
    assert.equal(isReuseOptedOut(keys, reuseInspectionKey('cluster-2', 'lens-a')), false);
});

test('runReuseInspection honors a persisted reuse opt-out before applying defaults', () => {
    const source = readFileSync(new URL('./CreateClusterWizard.jsx', import.meta.url), 'utf8');
    assert.match(source, /const optedOut = isReuseOptedOut\(reuseOptOutKeysRef\.current, key\);/);
    assert.match(source, /const rawAppliedFields = optedOut\s*\?\s*reuseNamespaceFactFields\(inspection\)/);
    const runMatch = source.match(/const runReuseInspection = useCallback\([\s\S]*?\n {4}\);/);
    assert.ok(runMatch);
    assert.ok(
        runMatch[0].indexOf('isReuseOptedOut(reuseOptOutKeysRef.current, key)')
        < runMatch[0].indexOf('applyReuseDefaults('),
    );
});

test('a fresh inspection without reuse evidence keeps operator inputs', () => {
    // Back -> Next on a namespace that never proved reuse must not wipe the
    // fields the operator just filled in.
    assert.equal(shouldResetReuseForInspection(null, { exists: false }), false);
    assert.equal(shouldResetReuseForInspection({ exists: false }, { exists: false }), false);
    // Losing earlier reuse evidence does invalidate the reused values.
    assert.equal(shouldResetReuseForInspection({ exists: true }, { exists: false }), true);
    assert.equal(shouldResetReuseForInspection({ exists: true }, null), true);
    // A reusable namespace keeps its values and is re-applied, not reset.
    assert.equal(shouldResetReuseForInspection(null, { exists: true }), false);
    assert.equal(shouldResetReuseForInspection({ exists: true }, { exists: true }), false);

    const source = readFileSync(new URL('./CreateClusterWizard.jsx', import.meta.url), 'utf8');
    assert.match(
        source,
        /else if \(shouldResetReuseForInspection\(reuseInspection, inspection\)\) \{[\s\S]*resetReuseState\(target\);/,
    );
});

test('an existing HF secret is restored from the plan into wizard state, not read back from the plan', () => {
    const fields = planToWizardFields({
        ...STORED_PLAN,
        hfTokenSecret: {
            tokenSource: 'existing-secret:hf-token-926f1a64',
            secretName: 'hf-token-926f1a64',
            secretNamespace: 'lens-system-josh-1',
            secretNamespaceMode: 'existing',
        },
    });
    assert.equal(fields.hfTokenExternal, true);
    assert.equal(planToWizardFields(STORED_PLAN).hfTokenExternal, false);

    const source = readFileSync(new URL('./CreateClusterWizard.jsx', import.meta.url), 'utf8');
    assert.equal(source.includes('plan?.hfTokenSecret?.tokenSource'), false);
    assert.match(source, /const hfTokenExternal = Boolean\(hfTokenExternalReuse\);/);
    assert.match(source, /const hfSecretNamespace = hfTokenExternal\s*\n\s*\? \(secretNamespace \|\| lensNamespace\)/);
});

test('applyReuseDefaults falls back to the inspection storage capacity', () => {
    const inspection = {
        ...REUSE_INSPECTION,
        storage: {
            ...REUSE_INSPECTION.storage,
            kind: 'local-disk',
            capacity: '75Gi',
        },
        suggestions: {
            ...REUSE_INSPECTION.suggestions,
            storage: {
                adoptExisting: {
                    pvcName: 'prism-storage-storage-07754e68',
                    pvName: 'prism-storage-storage-07754e68',
                    ownerId: 'storage-07754e68',
                },
            },
        },
    };

    const fields = applyReuseDefaults({ lensNamespace: 'lens-system-josh-1', storageCapacity: '10Gi' }, inspection);
    assert.equal(fields.storageCapacity, '75Gi');

    // A claim that does not report a size still gets the nominal default the
    // backend requires; a stale wizard capacity is not used.
    const unmeasured = {
        ...inspection,
        storage: { ...inspection.storage, capacity: null },
        suggestions: {
            ...inspection.suggestions,
            storage: {
                adoptExisting: { ...inspection.suggestions.storage.adoptExisting, capacity: '' },
            },
        },
    };
    const fallback = applyReuseDefaults(
        { lensNamespace: 'lens-system-josh-1', storageCapacity: '10Gi' },
        unmeasured,
    );
    assert.equal(fallback.storageCapacity, '100Gi');
});

test('a reused authz also satisfies the gateway step and the plan carries it', () => {
    const source = readFileSync(new URL('./CreateClusterWizard.jsx', import.meta.url), 'utf8');
    assert.match(source, /gatewayReused: Boolean\(reuse\.gateway \|\| reuse\.authz\)/);

    const state = {
        ...FULL_STATE,
        gatewayProvider: 'istio',
        gatewayAuthzHost: '',
        gatewayReused: true,
    };
    assert.equal(wizardStepCanAdvance('gateway', state), true);
    assert.equal(planConfigFromWizardState(state).gateway.authzHost, '');
});

test('applyReuseDefaults carries the existing namespace, gateway class and storage name into the plan', () => {
    const inspection = {
        ...REUSABLE_INSPECTION,
        suggestions: {
            ...REUSABLE_INSPECTION.suggestions,
            gateway: {
                ...REUSABLE_INSPECTION.suggestions.gateway,
                providerKnown: true,
                gatewayClassName: 'istio-admin',
            },
            storage: {
                adoptExisting: {
                    pvcName: 'prism-storage-storage-07754e68',
                    pvName: 'prism-storage-storage-07754e68',
                    ownerId: 'storage-07754e68',
                    storageName: 'team-cache',
                    capacity: '50Gi',
                    accessMode: 'ReadWriteMany',
                },
            },
        },
    };
    const fields = applyReuseDefaults({ lensNamespace: 'lens-system-josh-1' }, inspection);
    assert.equal(fields.gatewayNamespaceMode, 'existing');
    assert.equal(fields.gatewayClassName, 'istio-admin');
    assert.equal(fields.storageName, 'team-cache');

    const plan = planConfigFromWizardState({ ...FULL_STATE, ...fields, storageCapacity: '50Gi' });
    assert.equal(plan.gateway.namespaceMode, 'existing');
    assert.equal(plan.gateway.gatewayClassName, 'istio-admin');
    assert.equal(plan.storage.adoptExisting.storageName, 'team-cache');
    assert.equal(plan.modelCache.storageVolumeRef, 'team-cache');

    const restored = planToWizardFields(plan);
    assert.equal(restored.gatewayNamespaceMode, 'existing');
    assert.equal(restored.gatewayClassName, 'istio-admin');
});

test('gateway reuse waits for a single candidate with a known provider', () => {
    const candidates = [
        { name: 'gw-a', gatewayClassName: 'istio', provider: 'istio', healthy: true, namespace: 'lens-system-josh-1' },
        { name: 'gw-b', gatewayClassName: 'istio', provider: 'istio', healthy: true, namespace: 'lens-system-josh-1' },
    ];
    const multiple = reuseSummaries({ ...REUSABLE_INSPECTION, gatewayCandidates: candidates });
    assert.equal(multiple.gateway, null);
    assert.equal(multiple.gatewayCandidates.length, 2);

    // The picker preselects the first healthy candidate with a known provider.
    const preselected = applyReuseDefaults({ lensNamespace: 'lens-system-josh-1' }, {
        ...REUSABLE_INSPECTION,
        gatewayCandidates: [
            { name: 'gw-unhealthy', provider: 'istio', healthy: false, namespace: 'lens-system-josh-1' },
            { name: 'gw-unknown', provider: '', healthy: true, namespace: 'lens-system-josh-1' },
            { name: 'gw-known', gatewayClassName: 'istio', provider: 'istio', healthy: true, namespace: 'lens-system-josh-1' },
        ],
    });
    assert.equal(preselected.gatewayName, 'gw-known');
    assert.equal(preselected.gatewayProvider, 'istio');

    const unknownProvider = reuseSummaries({
        ...REUSABLE_INSPECTION,
        suggestions: {
            ...REUSABLE_INSPECTION.suggestions,
            gateway: { ...REUSABLE_INSPECTION.suggestions.gateway, providerKnown: false },
        },
    });
    assert.equal(unknownProvider.gateway, null);
    assert.equal(unknownProvider.gatewayProviderKnown, false);

    const single = reuseSummaries({
        ...REUSABLE_INSPECTION,
        gatewayCandidates: [{
            name: 'lens-gw',
            gatewayClassName: 'istio-class',
            provider: 'istio',
            healthy: true,
            namespace: 'lens-system-josh-1',
        }],
    });
    assert.equal(single.gateway.gatewayClassName, 'istio-class');

    const source = readFileSync(new URL('./CreateClusterWizard.jsx', import.meta.url), 'utf8');
    assert.match(source, /wizard-gateway-candidate/);
    assert.match(source, /wizard-gateway-name/);
    assert.doesNotMatch(source, /wizard-gateway-class/);

    // Manual picks in an existing namespace can mirror an absent ext_authz.
    assert.equal(wizardStepCanAdvance('gateway', {
        gatewayProvider: 'istio',
        gatewayAuthzHost: '',
        gatewayNamespaceMode: 'existing',
    }), true);
    assert.equal(wizardStepCanAdvance('gateway', {
        gatewayProvider: 'istio',
        gatewayAuthzHost: '',
        gatewayNamespaceMode: 'create',
    }), false);
});

test('unlabelled adoptable storage is adopted by default', () => {
    const inspection = {
        ...REUSABLE_INSPECTION,
        storage: null,
        suggestions: { ...REUSABLE_INSPECTION.suggestions, storage: undefined },
        storageCandidates: [{
            pvcName: 'data-pvc',
            pvName: 'data-pv',
            storageName: 'shared-cache',
            lensOwned: false,
            adoptable: true,
            kind: 'nfs',
            capacity: '200Gi',
            accessMode: 'ReadWriteMany',
            nfsServer: 'nfs.example.com',
            nfsPath: '/models',
            source: 'live',
            sourceVerified: true,
        }],
    };
    const fields = applyReuseDefaults({ lensNamespace: 'lens-system-josh-1' }, inspection);
    assert.equal(fields.storageAdoptExisting.pvcName, 'data-pvc');
    assert.equal(fields.storageAdoptSourceUnknown, false);
    assert.equal(fields.storageKind, 'nfs');
    assert.equal(fields.storageName, 'shared-cache');

    const plan = planConfigFromWizardState({ ...FULL_STATE, ...fields, storageCapacity: '200Gi' });
    assert.equal(plan.storage.adoptExisting.pvcName, 'data-pvc');
    assert.equal(plan.storage.adoptExisting.storageName, 'shared-cache');
    assert.equal(plan.modelCache.storageVolumeRef, 'shared-cache');

    const source = readFileSync(new URL('./CreateClusterWizard.jsx', import.meta.url), 'utf8');
    assert.match(source, /storageSummaryVisible \?/);
});

test('the storage reuse branch shows only the adopted volume and its missing source', () => {
    const source = readFileSync(new URL('./CreateClusterWizard.jsx', import.meta.url), 'utf8');
    const start = source.indexOf('{storageSummaryVisible ? (');
    assert.ok(start > 0);
    const end = source.indexOf(') : (', start);
    assert.ok(end > start);
    const adoptBranch = source.slice(start, end);
    const createBranch = source.slice(end, source.indexOf('</fieldset>', end));

    assert.match(adoptBranch, /<ReuseSummary>/);
    assert.match(adoptBranch, /storageAdoptSourceUnknown/);
    assert.match(
        adoptBranch,
        /Source unreadable\. Enter the existing hostPath or NFS coordinates so Model Cache Pods can mount it\./,
    );
    // No configuration inputs in a reuse state: the create-only fields stay out.
    assert.equal(adoptBranch.includes('id="wizard-storage-name"'), false);
    assert.equal(adoptBranch.includes('id="wizard-storage-namespace"'), false);
    assert.equal(adoptBranch.includes('id="wizard-storage-capacity"'), false);

    assert.match(createBranch, /id="wizard-storage-name"/);
    assert.match(createBranch, /id="wizard-storage-namespace"/);
    assert.match(createBranch, /id="wizard-storage-capacity"/);
});

test('adopting a claim without a reported size records the nominal capacity', () => {
    // A measured size is kept verbatim in both the evidence block and the plan.
    const measured = storageReuseFields({
        pvcName: 'data-pvc',
        storageName: 'data',
        kind: 'nfs',
        capacity: '75Gi',
        nfsServer: 'nfs.example.com',
        nfsPath: '/export/models',
    }, { lensNamespace: 'lens-system-josh-1' });
    assert.equal(measured.storageAdoptExisting.capacity, '75Gi');
    assert.equal(measured.storageCapacity, '75Gi');
    assert.equal(measured.storageAdoptExisting.pvcName, 'data-pvc');
    assert.equal(measured.storageKind, 'nfs');
    assert.equal(measured.storageNamespace, 'lens-system-josh-1');
    assert.equal(measured.storageNamespaceMode, 'existing');
    assert.equal(measured.nfsServer, 'nfs.example.com');
    assert.equal(measured.nfsPath, '/export/models');

    // No reported size: the evidence omits it and the plan records the nominal.
    const unmeasured = storageReuseFields({
        pvcName: 'data-pvc',
        storageName: 'data',
        kind: 'local-disk',
        capacity: '',
        hostPath: '/mnt/models',
    }, { lensNamespace: 'lens-system-josh-1' });
    assert.equal('capacity' in unmeasured.storageAdoptExisting, false);
    assert.equal(unmeasured.storageCapacity, '100Gi');

    // An unmeasurable value is clamped to the nominal default.
    const unreadable = storageReuseFields({
        pvcName: 'data-pvc',
        kind: 'local-disk',
        capacity: 'unknown',
    }, { lensNamespace: 'lens-system-josh-1' });
    assert.equal(unreadable.storageCapacity, '100Gi');

    // The auto-adoption path and the explicit picker share the same writer.
    const inspection = {
        ...REUSABLE_INSPECTION,
        storage: {
            ...REUSABLE_INSPECTION.storage,
            kind: null,
            hostPath: null,
            capacity: undefined,
        },
        suggestions: {
            ...REUSABLE_INSPECTION.suggestions,
            storage: {
                adoptExisting: {
                    ...REUSABLE_INSPECTION.suggestions.storage.adoptExisting,
                    capacity: undefined,
                },
            },
        },
    };
    const auto = applyReuseDefaults({ lensNamespace: 'lens-system-josh-1' }, inspection);
    assert.equal('capacity' in auto.storageAdoptExisting, false);
    assert.equal(auto.storageCapacity, '100Gi');

    // Automatic adoption is exactly this helper applied to the chosen claim, so
    // the picker and the inspection cannot drift apart.
    const chosen = preferredStorageCandidate(REUSE_INSPECTION);
    const viaHelper = storageReuseFields(chosen, { lensNamespace: 'lens-system-josh-1' });
    const applied = applyReuseDefaults({ lensNamespace: 'lens-system-josh-1' }, REUSE_INSPECTION);
    for (const key of [
        'storageAdoptExisting',
        'storageAdoptSourceUnknown',
        'storageAdoptSourceOrigin',
        'storageAdoptSourceVerified',
        'storageKind',
        'storageCapacity',
        'storageNamespace',
        'storageNamespaceMode',
        'storageName',
        'hostPath',
        'nfsServer',
        'nfsPath',
    ]) {
        assert.deepEqual(applied[key], viaHelper[key], key);
    }

    const source = readFileSync(new URL('./CreateClusterWizard.jsx', import.meta.url), 'utf8');
    assert.match(source, /const STORAGE_DEFAULT_CAPACITY = '100Gi';/);
    // The summary reports an unmeasured capacity honestly instead of the default.
    assert.match(source, /storageCapacityKnown \? storageMeasuredCapacity : 'size unknown'/);
    assert.match(
        source,
        /The plan records \$\{storageNominalCapacity\} because this claim does not report its size\./,
    );
    // A reuse state never falls back to the create form when the capacity is unknown.
    const summaryVisible = source.match(/const storageSummaryVisible = ([^;]+);/);
    assert.ok(summaryVisible);
    assert.equal(summaryVisible[1].includes('CAPACITY_PATTERN'), false);
});

test('a reused volume that reports no size still counts as applied storage', () => {
    const inspection = {
        ...REUSABLE_INSPECTION,
        storage: { ...REUSABLE_INSPECTION.storage, capacity: undefined },
        suggestions: {
            ...REUSABLE_INSPECTION.suggestions,
            storage: {
                adoptExisting: {
                    ...REUSABLE_INSPECTION.suggestions.storage.adoptExisting,
                    capacity: undefined,
                },
            },
        },
    };
    const reuse = reuseSummaries(inspection);
    assert.equal(reuse.storage.pvcName, 'prism-storage-storage-07754e68');
    assert.equal(reuse.storage.capacity, '');
    // The summary renders "size unknown" because the recorded capacity is not usable.
    assert.equal(CAPACITY_PATTERN.test(reuse.storage.capacity), false);
    // The notice still names Model Storage among the scopes it filled in.
    assert.ok(reuseAffectedScopes(reuse).includes('Model Storage'));

    // A reloaded draft keeps the recorded size while the adopt block reports no
    // usable size (the wire shape carries `capacity: null`), so the Storage step
    // still prints "size unknown" after the round trip.
    const resumed = planToWizardFields(STORED_PLAN);
    const resumedAdoptCapacity = resumed.storageAdoptExisting.capacity;
    assert.equal(resumed.storageCapacity, '100Gi');
    assert.equal(CAPACITY_PATTERN.test(resumed.storageCapacity), true);
    // The adopt block holds no usable size: absent, null and empty are equally
    // unusable, so assert the value rather than the key's presence.
    assert.equal(resumedAdoptCapacity ?? '', '');
    assert.equal(CAPACITY_PATTERN.test(resumedAdoptCapacity), false);
    // Mirrors the Storage step's own derivation (`storageSummary` /
    // `storageCapacityKnown` in CreateClusterWizard.jsx): the adopted claim is
    // active and its size unknown, so the nominal note is the visible state.
    const adoptActive = Boolean(resumed.storageAdoptExisting?.pvcName);
    const summaryCapacity = String(resumed.storageAdoptExisting.capacity || '').trim();
    assert.equal(adoptActive, true);
    assert.equal(adoptActive && !CAPACITY_PATTERN.test(summaryCapacity), true);

    // A suggestion without a readable kind stays unadopted.
    const unknownKind = {
        ...inspection,
        storage: { ...inspection.storage, kind: null },
    };
    assert.equal(reuseSummaries(unknownKind).storage, null);
});

test('several storage candidates prefer ReadWriteMany before capacity', () => {
    const inspection = {
        ...REUSABLE_INSPECTION,
        storage: null,
        suggestions: { ...REUSABLE_INSPECTION.suggestions, storage: undefined },
        storageCandidates: [
            {
                pvcName: 'small-rwx-pvc', storageName: 'small', adoptable: true, kind: 'local-disk',
                capacity: '50Gi', accessMode: 'ReadWriteMany', hostPath: '/small',
                modelCacheSuitable: true, bound: true,
            },
            {
                pvcName: 'large-rwo-pvc', storageName: 'large', adoptable: true, kind: 'nfs',
                capacity: '500Gi', accessMode: 'ReadWriteOnce', nfsServer: 'nfs', nfsPath: '/large',
                modelCacheSuitable: true, bound: true,
            },
        ],
    };
    const reuse = reuseSummaries(inspection);
    assert.equal(reuse.storageCandidates[0].pvcName, 'small-rwx-pvc');

    const fields = applyReuseDefaults({ lensNamespace: 'lens-system-josh-1' }, inspection);
    assert.equal(fields.storageAdoptExisting.pvcName, 'small-rwx-pvc');
    assert.equal(fields.storageCapacity, '50Gi');

    const source = readFileSync(new URL('./CreateClusterWizard.jsx', import.meta.url), 'utf8');
    assert.match(source, /wizard-storage-adopt/);
    assert.match(source, /storagePickerVisible/);
    assert.match(source, /Create a new volume/);
});

test('unsuitable or unbound PVCs are listed but never preselected', () => {
    const inspection = {
        ...REUSABLE_INSPECTION,
        storage: null,
        suggestions: { ...REUSABLE_INSPECTION.suggestions, storage: undefined },
        storageCandidates: [
            {
                pvcName: 'pending-pvc', storageName: 'pending', kind: 'nfs', capacity: '500Gi',
                accessMode: 'ReadWriteMany', nfsServer: 'nfs', nfsPath: '/pending',
                modelCacheSuitable: false, bound: false,
            },
            {
                pvcName: 'bound-pvc', storageName: 'bound', kind: 'nfs', capacity: '100Gi',
                accessMode: 'ReadWriteMany', nfsServer: 'nfs', nfsPath: '/bound',
                modelCacheSuitable: true, bound: true,
            },
        ],
    };
    const reuse = reuseSummaries(inspection);
    assert.equal(reuse.storageCandidates.length, 2);
    assert.equal(reuse.storageCandidates[0].pvcName, 'pending-pvc');

    const fields = applyReuseDefaults({ lensNamespace: 'lens-system-josh-1' }, inspection);
    assert.equal(fields.storageAdoptExisting.pvcName, 'bound-pvc');

    const onlyUnsuitable = {
        ...inspection,
        storageCandidates: [inspection.storageCandidates[0]],
    };
    assert.equal(preferredStorageCandidate(onlyUnsuitable), null);
    assert.equal(applyReuseDefaults({ lensNamespace: 'lens-system-josh-1' }, onlyUnsuitable).storageAdoptExisting, undefined);
});

test('the backend storage suggestion wins over a larger candidate', () => {
    const inspection = {
        ...REUSE_INSPECTION,
        storage: { ...REUSE_INSPECTION.storage, kind: 'nfs', nfsServer: 'nfs', nfsPath: '/suggested' },
        storageCandidates: [{
            pvcName: 'larger-pvc', storageName: 'larger', adoptable: true, kind: 'nfs',
            capacity: '900Gi', accessMode: 'ReadWriteMany', nfsServer: 'nfs', nfsPath: '/larger',
            modelCacheSuitable: true, bound: true,
        }],
        suggestions: {
            ...REUSE_INSPECTION.suggestions,
            storage: {
                adoptExisting: {
                    pvcName: 'suggested-pvc',
                    storageName: 'suggested',
                    capacity: '10Gi',
                    accessMode: 'ReadWriteOnce',
                },
            },
        },
    };

    const fields = applyReuseDefaults({ lensNamespace: 'lens-system-josh-1' }, inspection);
    assert.equal(fields.storageAdoptExisting.pvcName, 'suggested-pvc');
    assert.equal(fields.storageCapacity, '10Gi');
});

test('a PVC whose PV source is unreadable still defaults to adoption', () => {
    const inspection = {
        ...REUSABLE_INSPECTION,
        storage: null,
        suggestions: { ...REUSABLE_INSPECTION.suggestions, storage: undefined },
        storageCandidates: [{
            pvcName: 'unknown-pvc',
            lensOwned: false,
            adoptable: false,
            kind: null,
            capacity: '10Gi',
            source: 'unknown',
        }],
    };
    const fields = applyReuseDefaults({ lensNamespace: 'lens-system-josh-1' }, inspection);
    assert.equal(fields.storageAdoptExisting.pvcName, 'unknown-pvc');
    assert.equal(fields.storageAdoptSourceUnknown, true);
    assert.equal(fields.storageKind, 'local-disk');
    assert.equal(fields.storageCapacity, '10Gi');

    const state = { ...FULL_STATE, ...fields, lensNamespace: 'lens-system-josh-1', hostPath: '' };
    assert.equal(storageStepValid({ ...state, hostPath: '/mnt/cache' }), true);

    const source = readFileSync(new URL('./CreateClusterWizard.jsx', import.meta.url), 'utf8');
    assert.match(source, /Source unreadable\. Enter the existing hostPath or NFS coordinates so Model Cache Pods can mount it\./);
});

test('a Lens-owned storage suggestion wins over unlabelled candidates', () => {
    const inspection = {
        ...REUSE_INSPECTION,
        storageCandidates: [{
            pvcName: 'data-pvc', storageName: 'data', adoptable: true, kind: 'local-disk',
            capacity: '200Gi', accessMode: 'ReadWriteMany', hostPath: '/data',
        }],
    };
    const fields = applyReuseDefaults({ lensNamespace: 'lens-system-josh-1' }, inspection);
    assert.equal(fields.storageAdoptExisting.pvcName, REUSE_INSPECTION.suggestions.storage.adoptExisting.pvcName);
});

test('monitoring candidates outside the default namespace are offered', () => {
    const reuse = reuseSummaries({
        ...REUSABLE_INSPECTION,
        monitoringCandidates: [
            { namespace: 'monitoring', name: 'main', source: 'prometheus-crd' },
            { namespace: 'platform-observability', name: 'prom', source: 'prometheus-crd' },
        ],
    });

    assert.deepEqual(reuse.monitoringCandidates.map((candidate) => candidate.namespace), ['platform-observability']);

    const fallback = applyReuseDefaults({ lensNamespace: 'lens-system-josh-1' }, {
        ...REUSABLE_INSPECTION,
        suggestions: { ...REUSABLE_INSPECTION.suggestions, monitoring: undefined },
        monitoringCandidates: [{ namespace: 'platform-observability', name: 'prom', source: 'prometheus-crd' }],
    });
    assert.equal(fallback.monitoringMode, 'existing');
    assert.equal(fallback.monitoringNamespace, 'platform-observability');

    const defaultOnly = applyReuseDefaults({ lensNamespace: 'lens-system-josh-1' }, {
        ...REUSABLE_INSPECTION,
        suggestions: { ...REUSABLE_INSPECTION.suggestions, monitoring: undefined },
        monitoringCandidates: [{ namespace: 'monitoring', name: 'main', source: 'prometheus-crd' }],
    });
    assert.equal(defaultOnly.monitoringMode, undefined);
});

test('deletionKeepsLensNamespace detects the preexisting-namespace warning', () => {
    assert.equal(deletionKeepsLensNamespace({
        warnings: [{ code: 'lens_namespace_preexisting', message: 'kept' }],
    }), true);
    assert.equal(deletionKeepsLensNamespace({
        warnings: [{ code: 'lens_namespace_protected', message: 'protected' }],
    }), false);
    assert.equal(deletionKeepsLensNamespace(null), false);

    const source = readFileSync(new URL('./OptimizationClusterOverview.jsx', import.meta.url), 'utf8');
    assert.match(source, /deletionKeepsLensNamespace\(deletePreview\)/);
    assert.match(source, /will be kept; Lens-owned/);
});

test('the wizard runs user operations asynchronously and applies the polled result', () => {
    const source = readFileSync(new URL('./CreateClusterWizard.jsx', import.meta.url), 'utf8');
    const backend = readFileSync(new URL('./clusterPermissionBackend.js', import.meta.url), 'utf8');

    assert.match(source, /background: true/);
    assert.match(source, /await waitForExecutionOperation\(/);
    assert.match(source, /progress\.status !== 'succeeded'/);
    assert.match(source, /return progress\.result \|\| \{\}/);
    assert.match(source, /result\?\.token \|\| started\?\.token \|\| token/);
    assert.match(source, /executionProgressPollRef/);
    assert.match(source, /wizardMountedRef\.current = false;/);
    assert.match(source, /stopExecutionProgressPoll\(\)/);
    assert.match(backend, /X-Lens-Async-Completion/);
});

test('the wizard re-arms the mount ref for StrictMode', () => {
    const source = readFileSync(new URL('./CreateClusterWizard.jsx', import.meta.url), 'utf8');
    assert.match(source, /wizardMountedRef\.current = true;/);
});

test('planExecutionRecovery decides how to resume, retry, cancel or surface a lost run', () => {
    const running = {
        ledger: { 'gateway.namespace': 'user_done' },
        token: 'run-token',
        progress: { status: 'running' },
    };
    assert.deepEqual(
        planExecutionRecovery({ recovered: running, mounted: true }),
        {
            action: 'retry',
            progress: { status: 'running' },
            token: 'run-token',
            ledger: { 'gateway.namespace': 'user_done' },
        },
    );

    assert.deepEqual(
        planExecutionRecovery({
            recovered: { progress: { status: 'succeeded', result: { token: 'done-token' } } },
            mounted: true,
        }),
        {
            action: 'resume',
            result: { token: 'done-token' },
            token: null,
            ledger: null,
        },
    );

    const failed = planExecutionRecovery({
        recovered: { progress: { status: 'failed', error: { code: 'operation_failed' } } },
        mounted: true,
    });
    assert.equal(failed.action, 'show-error');
    assert.deepEqual(failed.error, { code: 'operation_failed' });

    const transient = planExecutionRecovery({
        recovered: { progress: null, ledger: null, token: null },
        mounted: true,
    });
    assert.equal(transient.action, 'show-error');
    assert.equal(transient.retryable, true);

    const idle = planExecutionRecovery({
        recovered: { progress: { status: 'idle' } },
        mounted: true,
    });
    assert.equal(idle.action, 'retry');
    assert.equal(idle.revalidate, true);

    assert.deepEqual(
        planExecutionRecovery({
            recovered: { progress: { status: 'idle' } },
            mounted: true,
            idleRetried: true,
        }),
        { action: 'cancel', reason: 'idle' },
    );

    assert.deepEqual(
        planExecutionRecovery({
            recovered: { progress: { status: 'running' }, token: 'run-token', ledger: { a: 'user_done' } },
            mounted: true,
            notRequired: true,
        }),
        { action: 'resume', token: 'run-token', ledger: { a: 'user_done' } },
    );

    assert.equal(
        planExecutionRecovery({
            recovered: { progress: { status: 'idle' }, token: null },
            mounted: true,
            notRequired: true,
        }).action,
        'retry',
    );
    assert.equal(
        planExecutionRecovery({
            recovered: { progress: { status: 'idle' }, token: null },
            mounted: true,
            notRequired: true,
            idleRetried: true,
        }).action,
        'cancel',
    );
    assert.equal(
        planExecutionRecovery({
            recovered: { progress: { status: 'succeeded', result: {} }, token: null },
            mounted: true,
            notRequired: true,
        }).action,
        'cancel',
    );

    assert.deepEqual(
        planExecutionRecovery({ recovered: running, mounted: false }),
        { action: 'show-error', reason: 'unmounted', retryable: false },
    );
});

test('not_required resumes with the token already held by the wizard', () => {
    const decision = planExecutionRecovery({
        recovered: { progress: { status: 'succeeded', result: {} }, token: null, ledger: {} },
        mounted: true,
        notRequired: true,
        currentToken: 'held-token',
    });
    assert.deepEqual(decision, { action: 'resume', token: 'held-token', ledger: {} });

    const idle = planExecutionRecovery({
        recovered: { progress: { status: 'idle' }, token: null, ledger: {} },
        mounted: true,
        currentToken: 'held-token',
    });
    assert.equal(idle.action, 'show-error');
    assert.equal(idle.retryable, true);
});

test('not_required without a live run cancels once before a fresh check', () => {
    const decision = planExecutionRecovery({
        recovered: { progress: { status: 'idle' }, token: null, ledger: {} },
        mounted: true,
        notRequired: true,
        idleRetried: true,
    });
    assert.deepEqual(decision, { action: 'cancel', reason: 'idle' });
    // A fresh permission check lists only pending operations; the satisfied
    // operation is gone, so the next run starts normally.
    assert.equal(operationSatisfied({
        ledger: {},
        statuses: [{ key: 'gateway.manifests', state: 'pending' }],
        operationId: 'gateway.manifests',
    }), false);
});

test('operations already satisfied by the report or ledger are skipped', () => {
    assert.equal(operationSatisfied({
        ledger: { 'hf-secret.namespace': 'satisfied_detection' },
        statuses: [],
        operationId: 'hf-secret.namespace',
    }), true);
    assert.equal(operationSatisfied({
        ledger: {},
        statuses: [{ key: 'hf-secret.namespace', state: 'done' }],
        operationId: 'hf-secret.namespace',
    }), true);
    assert.equal(operationSatisfied({
        ledger: { 'hf-secret.namespace': 'failed' },
        statuses: [{ key: 'hf-secret.namespace', state: 'failed' }],
        operationId: 'hf-secret.namespace',
    }), false);
    // The next operation still runs.
    assert.equal(operationSatisfied({
        ledger: { 'hf-secret.namespace': 'satisfied_detection' },
        statuses: [],
        operationId: 'gateway.manifests',
    }), false);
});

test('image progress renders pulling and ready images without error styling', () => {
    const html = renderToStaticMarkup(createElement(ExecutionProgressDetail, {
        state: 'running',
        progressItems: [
            { label: 'vllm/vllm-openai:v0.30.0', state: 'pulling' },
            { label: 'busybox:1.36', state: 'ready' },
        ],
    }));

    assert.match(html, /Pulling images · 1 of 2 ready/);
    assert.match(html, /role="progressbar"/);
    assert.match(html, /text-sky-600/);
    assert.doesNotMatch(html, /text-rose-600/);
});

test('failed image progress uses the error style and shows its message', () => {
    const html = renderToStaticMarkup(createElement(ExecutionProgressDetail, {
        state: 'running',
        progressItems: [
            { label: 'vllm/vllm-openai:v0.30.0', state: 'failed', message: 'ImagePullBackOff' },
        ],
    }));

    assert.match(html, /text-rose-600/);
    assert.match(html, /ImagePullBackOff/);
});

test('image progress falls back to detail when structured items are absent', () => {
    const html = renderToStaticMarkup(createElement(ExecutionProgressDetail, {
        state: 'running',
        detail: 'Pulling images · 5 of 6 ready',
    }));

    assert.match(html, /Pulling images · 5 of 6 ready/);
    assert.doesNotMatch(html, /role="progressbar"/);
    assert.doesNotMatch(html, /text-rose-600/);
});

test('long image references are middle-truncated with the full title preserved', () => {
    const label = 'registry.example.com/very/long/team/model-server-image:v0.30.0-cuda12';
    const html = renderToStaticMarkup(createElement(ExecutionProgressDetail, {
        state: 'running',
        progressItems: [{ label, state: 'waiting' }],
    }));

    assert.ok(html.includes(`title="${label}"`));
    assert.ok(html.includes('…'));
    assert.ok(!html.includes(`>${label}<`));
});

test('not_required skips stay in the run and a manual recheck can clear them', () => {
    const skips = new Set(['hf-secret.namespace']);
    assert.equal(operationSkipped({
        ledger: {},
        statuses: [{ key: 'hf-secret.namespace', state: 'pending' }],
        notRequiredSkips: skips,
        operationId: 'hf-secret.namespace',
    }), true);
    assert.equal(operationSkipped({
        ledger: {},
        statuses: [{ key: 'gateway.manifests', state: 'pending' }],
        notRequiredSkips: skips,
        operationId: 'gateway.manifests',
    }), false);

    const stillSatisfied = reconcileNotRequiredSkips(skips, {
        userOperations: [{ id: 'gateway.manifests' }],
    });
    assert.equal(stillSatisfied.has('hf-secret.namespace'), true);

    const requiredAgain = reconcileNotRequiredSkips(skips, {
        userOperations: [{ id: 'hf-secret.namespace' }],
    });
    assert.equal(requiredAgain.has('hf-secret.namespace'), false);
    assert.equal(operationSkipped({
        ledger: {},
        statuses: [{ key: 'hf-secret.namespace', state: 'pending' }],
        notRequiredSkips: requiredAgain,
        operationId: 'hf-secret.namespace',
    }), false);
});

test('a live token never enters the repeated not_required cancel loop', () => {
    const ledger = { 'gateway.namespace': 'user_done' };
    const skips = new Set();
    const token = 'live-token';
    for (let attempt = 0; attempt < 3; attempt += 1) {
        const skipped = operationSkipped({
            ledger,
            statuses: [{ key: 'hf-secret.namespace', state: 'pending' }],
            notRequiredSkips: skips,
            operationId: 'hf-secret.namespace',
        });
        assert.equal(skipped, attempt > 0);
        if (!skipped) {
            const decision = planExecutionRecovery({
                recovered: { progress: { status: 'succeeded', result: {} }, token: null, ledger },
                mounted: true,
                notRequired: true,
                currentToken: token,
            });
            assert.deepEqual(decision, { action: 'resume', token, ledger });
            // The backend proved the operation satisfied; the next Execute
            // skips it instead of asking again.
            skips.add('hf-secret.namespace');
        }
    }
});

test('the cluster wizard scopes its dark accent to sky-400', () => {
    const source = readFileSync(new URL('./CreateClusterWizard.jsx', import.meta.url), 'utf8');
    const css = readFileSync(new URL('../../../app/styles/index.css', import.meta.url), 'utf8');

    assert.equal(source.match(/className="cluster-create-wizard"/g)?.length, 3);
    assert.match(css, /\.dark \.cluster-create-wizard \{/);
    assert.match(css, /--brand-accent: var\(--color-sky-400\);/);
});

test('gatewayNamespaceValidationError mirrors backend DNS, pool and protected rules', () => {
    assert.equal(gatewayNamespaceValidationError({ gatewayNamespace: '' }), '');
    assert.equal(gatewayNamespaceValidationError({ gatewayNamespace: 'gateway-shared' }), '');
    assert.match(gatewayNamespaceValidationError({ gatewayNamespace: 'Bad_NS' }), /DNS-1123/);
    assert.match(gatewayNamespaceValidationError({ gatewayNamespace: 'a'.repeat(64) }), /63/);
    assert.match(gatewayNamespaceValidationError({ gatewayNamespace: 'lens-deploy-01' }), /reserved/);
    assert.match(gatewayNamespaceValidationError({ gatewayNamespace: 'kube-system' }), /protected/);
    // An equal Lens namespace defers to Lens validation.
    assert.match(
        gatewayNamespaceValidationError({ gatewayNamespace: 'kube-system', lensNamespace: 'kube-system' }),
        /Lens namespace/,
    );
    // A protected namespace may be reused explicitly in existing mode or as the kubeconfig namespace.
    assert.equal(
        gatewayNamespaceValidationError({
            gatewayNamespace: 'kube-system',
            gatewayNamespaceMode: 'existing',
        }),
        '',
    );
    assert.equal(
        gatewayNamespaceValidationError({
            gatewayNamespace: 'kube-system',
            kubeconfigNamespace: 'kube-system',
        }),
        '',
    );
    assert.equal(
        wizardStepCanAdvance('gateway', {
            gatewayProvider: 'istio',
            gatewayAuthzHost: 'lens.example.com',
            gatewayNamespace: 'Bad_NS',
        }),
        false,
    );
    assert.equal(
        wizardStepCanAdvance('gateway', {
            gatewayProvider: 'istio',
            gatewayAuthzHost: 'lens.example.com',
            gatewayNamespace: 'shared-gateway',
        }),
        true,
    );
});

test('plan emits lensNamespaceMode and keeps legacy equal plans unchanged', () => {
    const distinct = planFromWizardState({
        ...FULL_STATE,
        lensNamespace: 'my-lens',
        lensNamespaceReused: true,
        gatewayNamespace: 'shared-gateway',
        gatewayNamespaceMode: 'create',
    });
    assert.equal(distinct.lensNamespace, 'my-lens');
    assert.equal(distinct.lensNamespaceMode, 'existing');
    assert.equal(distinct.gateway.namespace, 'shared-gateway');

    const follow = planFromWizardState({
        ...FULL_STATE,
        lensNamespace: 'my-lens',
        lensNamespaceReused: false,
        gatewayNamespace: '',
        gatewayNamespaceMode: 'existing',
    });
    assert.equal(follow.gateway.namespace, 'my-lens');
    // Equal namespaces share one mode; the Lens mode follows the Gateway mode.
    assert.equal(follow.lensNamespaceMode, 'existing');

    const legacy = planFromWizardState({
        ...FULL_STATE,
        lensNamespace: 'my-lens',
        gatewayNamespace: '',
        gatewayNamespaceMode: 'create',
    });
    assert.equal(legacy.gateway.namespace, 'my-lens');
    assert.equal(legacy.lensNamespaceMode, 'create');
});

test('planToWizardFields derives lensNamespaceReused from explicit or legacy plan modes', () => {
    const explicitDistinct = planToWizardFields({
        lensNamespace: 'my-lens',
        lensNamespaceMode: 'existing',
        gateway: { namespace: 'shared-gateway', namespaceMode: 'create' },
    });
    assert.equal(explicitDistinct.gatewayNamespace, 'shared-gateway');
    assert.equal(explicitDistinct.lensNamespaceReused, true);

    const legacyEqualExisting = planToWizardFields({
        lensNamespace: 'my-lens',
        gateway: { namespace: 'my-lens', namespaceMode: 'existing' },
    });
    assert.equal(legacyEqualExisting.gatewayNamespace, 'my-lens');
    assert.equal(legacyEqualExisting.lensNamespaceReused, true);

    const legacyEqualCreate = planToWizardFields({
        lensNamespace: 'my-lens',
        gateway: { namespace: 'my-lens', namespaceMode: 'create' },
    });
    assert.equal(legacyEqualCreate.lensNamespaceReused, false);

    const legacyDistinct = planToWizardFields({
        lensNamespace: 'my-lens',
        gateway: { namespace: 'shared-gateway', namespaceMode: 'existing' },
    });
    assert.equal(legacyDistinct.lensNamespaceReused, false);
    assert.equal(legacyDistinct.gatewayNamespaceMode, 'existing');
});

test('reuse defaults scope Gateway fields to gatewayExists and lens fields to exists', () => {
    const gatewayOnlyInspection = {
        ...REUSE_INSPECTION,
        exists: false,
        gatewayNamespace: 'shared-gateway',
        gatewayExists: true,
        gateway: {
            provider: 'istio',
            name: 'shared-gateway',
            namespace: 'shared-gateway',
            authzPresent: true,
            authzHost: 'authz.example.com',
        },
        components: [
            ...REUSE_INSPECTION.components,
            { key: 'gateway.authz', state: 'skipped-existing' },
        ],
        suggestions: {
            ...REUSE_INSPECTION.suggestions,
            gateway: {
                provider: 'istio',
                name: 'shared-gateway',
                gatewayClassName: 'istio-class',
                authzPresent: true,
                authzHost: 'authz.example.com',
            },
        },
    };

    const gatewayFields = applyGatewayNamespaceReuseDefaults(gatewayOnlyInspection);
    assert.deepEqual(gatewayFields, {
        gatewayNamespaceMode: 'existing',
        gatewayProvider: 'istio',
        gatewayName: 'shared-gateway',
        gatewayClassName: 'istio-class',
        gatewayAuthzHost: 'authz.example.com',
    });

    const combined = applyReuseDefaults({ lensNamespace: 'my-lens' }, gatewayOnlyInspection);
    assert.deepEqual(combined, gatewayFields);
    assert.equal(combined.lensNamespaceReused, undefined);
    assert.equal(combined.monitoringMode, undefined);
    assert.equal(combined.selectedAccelerators, undefined);
    assert.equal(combined.storageAdoptExisting, undefined);
    assert.equal(combined.hfTokenExternal, undefined);

    const summaries = reuseSummaries(gatewayOnlyInspection);
    assert.equal(summaries.gateway?.namespace, 'shared-gateway');
    assert.equal(summaries.authz?.namespace, 'shared-gateway');
    assert.equal(summaries.authz?.host, 'authz.example.com');
    assert.equal(summaries.inotify, null);
    assert.equal(summaries.accelerators, null);
    assert.equal(summaries.monitoring, null);
    assert.equal(summaries.hfSecret, null);
    assert.equal(summaries.storage, null);
    assert.equal(summaries.storageCandidates.length, 0);

    const lensOnlyInspection = {
        ...REUSE_INSPECTION,
        gatewayNamespace: 'shared-gateway',
        gatewayExists: false,
        components: [
            ...REUSE_INSPECTION.components,
            { key: 'monitoring', state: 'skipped-existing' },
        ],
    };
    const lensFields = applyReuseDefaults({ lensNamespace: 'lens-system-josh-1' }, lensOnlyInspection);
    assert.equal(lensFields.lensNamespaceReused, true);
    assert.equal(lensFields.gatewayNamespaceMode, 'create');
    assert.equal(lensFields.gatewayProvider, undefined);
    assert.equal(lensFields.gatewayAuthzHost, undefined);
    const lensSummaries = reuseSummaries(lensOnlyInspection);
    assert.equal(lensSummaries.gateway, null);
    assert.equal(lensSummaries.authz, null);
    assert.equal(lensSummaries.monitoring?.namespace, 'monitoring');
    assert.equal(lensSummaries.storage?.namespace, 'lens-system-josh-1');
});

test('reuseResetFields preserves a distinct gateway namespace and clears a follow value', () => {
    const distinct = reuseResetFields({
        lensHosts: ['lens.example.com'],
        lensNamespace: 'old-lens',
        gatewayNamespace: 'shared-gateway',
    });
    assert.equal(distinct.gatewayNamespace, 'shared-gateway');
    assert.equal(distinct.gatewayNamespaceMode, 'create');
    assert.equal(distinct.gatewayProvider, 'istio');
    assert.equal(distinct.gatewayAuthzHost, 'lens.example.com');
    assert.equal(distinct.lensNamespaceReused, false);
    assert.equal(distinct.hfTokenExternal, false);
    assert.equal(
        reuseResetFields({ lensHosts: ['lens.example.com'], lensNamespace: 'old-lens', gatewayNamespace: '' })
            .gatewayNamespace,
        '',
    );
    assert.equal(
        reuseResetFields({ lensHosts: ['lens.example.com'], lensNamespace: 'old-lens', gatewayNamespace: 'old-lens' })
            .gatewayNamespace,
        '',
    );
});

test('reuseInspectionKey, deletion warnings and sync fields account for the gateway namespace', () => {
    const base = reuseInspectionKey('cluster-1', 'lens-system');
    assert.equal(reuseInspectionKey('cluster-1', 'lens-system', 'lens-system'), base);
    assert.equal(reuseInspectionKey('cluster-1', 'lens-system', ''), base);
    assert.notEqual(reuseInspectionKey('cluster-1', 'lens-system', 'shared-gateway'), base);

    assert.equal(deletionKeepsGatewayNamespace({ warnings: [{ code: 'gateway_namespace_preexisting' }] }), true);
    assert.equal(deletionKeepsGatewayNamespace({ warnings: [{ code: 'gateway_namespace_protected' }] }), true);
    assert.equal(deletionKeepsGatewayNamespace({ warnings: [{ code: 'lens_namespace_preexisting' }] }), false);
    assert.equal(deletionKeepsGatewayNamespace(null), false);

    const sync = planSyncFromPermissionReport({
        plan: {
            lensNamespace: 'my-lens',
            lensNamespaceMode: 'existing',
            gateway: { namespace: 'shared-gateway', namespaceMode: 'create' },
        },
        planHash: 'hash-2',
        planVersion: 3,
    }, { currentPlanHash: 'hash-1' });
    assert.equal(sync.lensNamespace, 'my-lens');
    assert.equal(sync.gatewayNamespace, 'shared-gateway');
    assert.equal(sync.lensNamespaceMode, 'existing');
    assert.equal(sync.lensNamespaceReused, true);

    const detail = clusterDetailSyncForReport({
        plan: {
            lensNamespace: 'my-lens',
            lensNamespaceMode: 'existing',
            gateway: { namespace: 'my-lens', namespaceMode: 'existing' },
        },
        planHash: 'hash-1',
        cluster: { gatewayNamespace: 'my-lens' },
    }, { reportPlanHash: 'hash-1', currentPlanHash: 'hash-0' });
    assert.equal(detail.gatewayNamespace, 'my-lens');
    assert.equal(detail.lensNamespaceMode, 'existing');
    assert.equal(detail.lensNamespaceReused, true);
});

test('the wizard exposes a Gateway namespace input with follow default and validation', () => {
    const source = readFileSync(new URL('./CreateClusterWizard.jsx', import.meta.url), 'utf8');
    assert.match(source, /const \[gatewayNamespace, setGatewayNamespace\] = useState\(''\);/);
    assert.match(source, /const effectiveGatewayNamespace = gatewayNamespace\.trim\(\) \|\| lensNamespace;/);
    assert.match(source, /id="wizard-gateway-namespace"/);
    assert.match(source, /placeholder=\{`Same as Lens namespace \(\$\{lensNamespace\}\)`\}/);
    assert.match(source, /const gatewayNamespaceError = gatewayNamespaceValidationError\(wizardState\);/);
    assert.match(source, /const handleGatewayNamespaceChange = \(event\) => \{/);
    assert.match(source, /const resetReuseState = useCallback\(\(previousLensNamespace = lensNamespace, \{ keepInspection = false \} = \{\}\) => \{/);
    assert.match(source, /runReuseInspection\([\s\S]*?\{ gatewayOnly: true \}/);
    assert.match(source, /gateway_namespace_immutable/);
    assert.match(source, /gateway_namespace_in_use/);
});

test('the deletion dialog offers a separate Gateway namespace cleanup option', () => {
    const source = readFileSync(new URL('./OptimizationClusterOverview.jsx', import.meta.url), 'utf8');
    assert.match(source, /deleteGatewayNamespace: false/);
    assert.match(source, /deleteOptions\.deleteGatewayNamespace/);
    assert.match(source, /Delete Gateway namespace resources/);
    assert.match(source, /deletionKeepsGatewayNamespace\(deletePreview\)/);
    assert.match(source, /deleteGatewayNamespaceName !== deleteLensNamespaceName/);
});

test('protected Gateway namespaces can await reuse inspection and are rejected only in create mode', () => {
    const protectedPending = {
        lensNamespace: 'my-lens',
        gatewayNamespace: 'envoy-gateway-system',
    };
    assert.match(gatewayNamespaceValidationError(protectedPending), /protected/);
    assert.equal(gatewayNamespaceValidationError(protectedPending, { allowProtectedReuse: true }), '');
    assert.equal(gatewayNamespaceNeedsReuseInspection(protectedPending), true);
    // Existing mode, the kubeconfig namespace, and non-protected values never wait for inspection.
    assert.equal(gatewayNamespaceNeedsReuseInspection({ ...protectedPending, gatewayNamespaceMode: 'existing' }), false);
    assert.equal(gatewayNamespaceNeedsReuseInspection({ ...protectedPending, kubeconfigNamespace: 'envoy-gateway-system' }), false);
    assert.equal(gatewayNamespaceNeedsReuseInspection({ lensNamespace: 'my-lens', gatewayNamespace: 'shared-gateway' }), false);
    // An equal protected Lens namespace is already invalid Lens validation and must not be reusable.
    assert.equal(
        gatewayNamespaceNeedsReuseInspection({
            lensNamespace: 'envoy-gateway-system',
            gatewayNamespace: 'envoy-gateway-system',
        }),
        false,
    );
    assert.equal(gatewayNamespaceNeedsReuseInspection({ lensNamespace: 'my-lens', gatewayNamespace: 'Bad_NS' }), false);

    // Reuse inspection turns an existing protected namespace into existing mode;
    // an absent one stays a create-mode validation error.
    const existingState = {
        ...protectedPending,
        ...applyGatewayNamespaceReuseDefaults({ exists: false, gatewayExists: true }),
    };
    assert.equal(gatewayNamespaceValidationError(existingState), '');
    const absentState = {
        ...protectedPending,
        ...applyGatewayNamespaceReuseDefaults({ exists: false, gatewayExists: false }),
    };
    assert.match(gatewayNamespaceValidationError(absentState), /protected/);
    assert.equal(absentState.gatewayNamespaceMode, 'create');

    const source = readFileSync(new URL('./CreateClusterWizard.jsx', import.meta.url), 'utf8');
    assert.match(source, /const gatewayInspectionPending = gatewayNamespaceNeedsReuseInspection\(wizardState\)/);
    assert.match(source, /gatewayReuseCheck\s*&& gatewayReuseCheck\.namespace === effectiveGatewayNamespace\s*&& gatewayReuseCheck\.inspected === true/);
    assert.match(
        source,
        /const canGoNext = \(wizardStepCanAdvance\(stepId, wizardState\)\s*\|\| \(stepId === 'gateway' && gatewayInspectionPending\)\)\s*&& \(!expressMode \|\| stepId !== 'express' \|\| expressHardwareReady\);/,
    );
    assert.match(source, /setGatewayReuseCheck\(\{ namespace: gatewayTarget, inspected: true, exists: gatewayExists \}\);/);
    assert.match(
        source,
        /gatewayNamespaceValidationError\(nextStateForPlan\)\s*\|\|\s*!wizardStepCanAdvance\('gateway', nextStateForPlan\)/,
    );
    assert.match(source, /const gatewayNamespaceDisplayError = gatewayInspectionPending \? '' : gatewayNamespaceError;/);
    assert.match(source, /error=\{Boolean\(gatewayNamespaceDisplayError\)/);
});

test('the reuse banner covers gateway-only reuse and the opt-out keeps existing facts', () => {
    const source = readFileSync(new URL('./CreateClusterWizard.jsx', import.meta.url), 'utf8');
    assert.match(
        source,
        /const reuseBannerVisible = Boolean\(reuseInspection\?\.exists \|\| reuseInspection\?\.gatewayExists\)\s*\n\s*&& \(creationMode === 'express'\s*\n\s*\? stepId === 'express'\s*\n\s*: \['onboard', 'gateway', 'accelerator', 'versions', 'storage'\]\.includes\(stepId\)\);/,
    );
    assert.match(source, /reusedNamespaceDescriptions\.push\(`Lens namespace \$\{reuseInspection\.lensNamespace\}`\)/);
    assert.match(source, /reusedNamespaceDescriptions\.push\(`Gateway namespace \$\{reuseGatewayNamespace\}`\)/);
    assert.match(source, /<ReuseNoticeBanner/);
    assert.match(source, /state=\{reuseDisplayState\.banner\.state\}/);
    assert.match(source, /const factFields = reuseNamespaceFactFields\(reuseInspection\);/);
    assert.match(source, /await savePlan\(\{ \.\.\.wizardState, \.\.\.clearedFields, \.\.\.factFields \}\);/);
    assert.match(source, /gatewayReuseCheck\.inspected === true/);
});

test('ReuseNoticeBanner carries both reuse states in text, not colour alone', () => {
    const reused = renderToStaticMarkup(createElement(ReuseNoticeBanner, {
        state: 'reused',
        namespaces: ['Lens namespace lens-system-josh-1'],
        verifiedAt: '2026-12-21T09:00:00Z',
        evidenceSource: 'admin-record',
        scopes: ['Gateway', 'Model Storage'],
    }));
    assert.match(
        reused,
        /Reused from Lens namespace lens-system-josh-1 \(verified by administrator on 2026-12-21\)\./,
    );
    assert.match(reused, /Clearing reuse restores the inputs on Gateway and Model Storage\./);
    assert.match(reused, /Clear reuse defaults/);
    assert.doesNotMatch(reused, /role="status"/);

    const cleared = renderToStaticMarkup(createElement(ReuseNoticeBanner, {
        state: 'cleared',
        namespaces: ['Lens namespace lens-system-josh-1'],
        scopes: ['Gateway', 'Model Storage'],
    }));
    assert.match(cleared, /role="status"/);
    assert.match(cleared, /Reuse defaults cleared for Gateway and Model Storage\./);
    assert.match(cleared, /Lens namespace lens-system-josh-1 is still present, so the plan keeps it as already present\./);
    assert.match(cleared, /remembered for these namespaces/);
    assert.match(cleared, /Use reuse again/);

    // A reset (not a recorded opt-out) must not claim the choice is remembered.
    const forgotten = renderToStaticMarkup(createElement(ReuseNoticeBanner, {
        state: 'cleared',
        namespaces: ['Lens namespace lens-system-josh-1'],
        scopes: ['Gateway', 'Model Storage'],
        remembered: false,
    }));
    assert.match(forgotten, /Reuse defaults cleared for Gateway and Model Storage\./);
    assert.match(forgotten, /Each affected step asks for its values again\./);
    assert.doesNotMatch(forgotten, /remembered for these namespaces/);
    assert.match(forgotten, /Use reuse again/);
});

test('gateway namespace conflicts populate the conflict banner with the right label', () => {
    const source = readFileSync(new URL('./CreateClusterWizard.jsx', import.meta.url), 'utf8');
    assert.match(source, /nextError\?\.code === 'gateway_namespace_in_use'\s*\?\s*'gateway'/);
    assert.match(source, /namespaceConflictFromError\(nextError, conflictKind\)/);
    assert.match(source, /setNamespaceConflict\(namespaceConflictFromError\(nextError, 'gateway'\)\)/);
    assert.match(source, /conflictNamespaceLabel = namespaceConflict\?\.kind === 'gateway' \? 'Gateway namespace' : 'Lens namespace'/);
    assert.match(source, /Its \$\{conflictNamespaceLabel\} stays in the cluster and becomes free/);
    assert.match(source, /The \$\{conflictNamespaceLabel\} is held by the unfinished draft/);
    assert.match(source, /Its \$\{conflictNamespaceLabel\} is free; click Next to continue/);
});

test('changing the Gateway namespace clears inspection-derived gateway fields even without a summary', () => {
    const source = readFileSync(new URL('./CreateClusterWizard.jsx', import.meta.url), 'utf8');
    assert.match(source, /const hadGatewayInspection = Boolean\(/);
    assert.match(source, /reuseInspection\.gatewayExists === true/);
    assert.match(source, /reuseInspection\.gateway/);
    assert.match(source, /reuseInspection\.suggestions\?\.gateway/);
    assert.match(
        source,
        /const resetFields = hadGatewayInspection\s*\?\s*\{\s*gatewayProvider: 'istio',\s*gatewayName: '',\s*gatewayClassName: '',\s*gatewayAuthzHost: lensHosts\[0\] \|\| '',\s*\}\s*:\s*\{\};/,
    );
});

test('permissionNextStep walks the 24-row ladder in order', () => {
    const cases = [
        ['hf-grant-missing', { blocked: true, blockedHf: true, blockedHfReason: 'admin_grant_missing' }, 'recheck', true],
        ['hf-bind-required', { blocked: true, blockedHf: true, blockedHfInLensNamespace: true }, 'recheck', true],
        ['hf-namespace-outside', { blocked: true, blockedHf: true }, 'recheck', true],
        ['blocked-lens', { blocked: true, hasBlockedLens: true, blockedCount: 2 }, 'recheck', true],
        ['blocked-user-owned', { blocked: true, blockedCount: 2 }, 'recheck', true],
        ['blocked-empty', { blocked: true }, 'recheck', true],
        ['marker-failed', { hasHandoff: true, markerFailed: true }, 'recheck', true],
        ['marker-stale', { hasHandoff: true, markerStale: true }, 'recheck', true],
        ['marker-unconfirmed', { hasHandoff: true, markerUnconfirmed: true }, 'recheck', true],
        ['marker-partial', { hasHandoff: true, markerPartial: true }, 'recheck', true],
        ['marker-running', { hasHandoff: true, markerRunning: true }, 'recheck', true],
        ['token-required', { adminReady: true }, 'recheck', true],
        ['ready-execute', { adminReady: true, hasToken: true, userGateOpen: true, executeAllowed: true }, 'none', true],
        ['ready-no-execute', { adminReady: true, hasToken: true, userGateOpen: true }, 'none', true],
        ['advisory-only', {
            hasAdvisoryOps: true,
            advisoryOnlyMode: true,
            hasActionableAdvisory: true,
            hasScript: true,
            exportAction: 'download',
        }, 'export', false],
        ['advisory-only', { hasAdvisoryOps: true, advisoryOnlyMode: true, hasActionableAdvisory: true, includeAdvisory: false }, 'none', false],
        ['awaiting-generate', { hasAdminOps: true, canLoadScript: true, exportAction: 'generate' }, 'export', true],
        ['awaiting-generate', { hasAdminOps: true, canLoadScript: true, exportAction: 'generate', generatingScript: true }, 'export', true],
        ['awaiting-script', { hasAdminOps: true }, 'recheck', true],
        ['awaiting-export', { hasAdminOps: true, hasScript: true, exportAction: 'download' }, 'export', true],
        ['advisory-unflagged', { hasAdvisoryOps: true }, 'none', true],
        ['advisory-unflagged', { hasAdvisoryOps: true, includeAdvisory: false }, 'none', true],
        ['user-ops-only', { userOperationCount: 1 }, 'none', false],
        ['no-operations', {}, 'none', false],
    ];
    assert.equal(cases.length, 24);
    for (const [code, flags, emphasis, showRecheck] of cases) {
        const result = permissionNextStep(flags);
        assert.equal(result.code, code, `${code} expected`);
        assert.equal(result.emphasis, emphasis, `${code} emphasis expected`);
        assert.equal(result.showRecheck, showRecheck, `${code} showRecheck expected`);
    }
});

test('advisory sentences name the inclusion state', () => {
    const advisoryOnly = (flags) => permissionNextStep({
        hasAdvisoryOps: true,
        advisoryOnlyMode: true,
        hasActionableAdvisory: true,
        ...flags,
    }).sentence;

    assert.equal(
        advisoryOnly({ executeAllowed: true, includeAdvisory: true }),
        'Optional: download the upgrade script and have an Orchestration administrator run it, or click Execute below to continue without upgrading.',
    );
    assert.equal(
        advisoryOnly({ executeAllowed: false, includeAdvisory: true }),
        'Optional: download the upgrade script and have an Orchestration administrator run it. You can also continue without upgrading.',
    );
    assert.equal(
        advisoryOnly({ executeAllowed: true, includeAdvisory: false }),
        'Optional prerequisite upgrades are left out of the administrator script. Click Execute below to continue without upgrading.',
    );
    assert.equal(
        advisoryOnly({ executeAllowed: false, includeAdvisory: false }),
        'Optional prerequisite upgrades are left out of the administrator script.',
    );
});

test('the generating state names itself instead of asking for a click', () => {
    const step = permissionNextStep({
        hasAdminOps: true,
        canLoadScript: true,
        exportAction: 'generate',
        generatingScript: true,
    });
    assert.equal(step.code, 'awaiting-generate');
    assert.equal(step.sentence, 'Generating the Orchestration administrator script.');
});

test('permissionRemediation has exactly one call site and the held script is keyed to plan and choice', () => {
    const source = readFileSync(new URL('./CreateClusterWizard.jsx', import.meta.url), 'utf8');
    // The panel triggers the only generation; every other path derives whether
    // the held script still matches, so a stale script can never be exported.
    assert.equal((source.match(/permissionRemediation\(/g) || []).length, 1);
    assert.match(source, /remediationInfo\?\.planHash === permissionReport\?\.planHash/);
    assert.match(source, /autoGenerate\b/);
});

test('permissionNextStep is total over the flag space', () => {
    // These flags are independent observations, but some combinations cannot
    // happen in a real report (for example adminReady with markerFailed, or two
    // marker states at once). The exhaustive sweep asserts the function still
    // terminates with a defined row for any input, not that every input is real.
    const codes = new Set([
        'hf-grant-missing', 'hf-bind-required', 'hf-namespace-outside',
        'blocked-lens', 'blocked-user-owned', 'blocked-empty',
        'marker-failed', 'marker-stale', 'marker-unconfirmed', 'marker-partial', 'marker-running',
        'token-required', 'ready-execute', 'ready-no-execute',
        'advisory-only', 'awaiting-generate', 'awaiting-script', 'awaiting-export',
        'advisory-unflagged', 'user-ops-only', 'no-operations',
    ]);
    const tones = new Set(['danger', 'warning', 'info', 'success', 'neutral']);
    const emphasisValues = new Set(['export', 'recheck', 'none']);
    // Rows that deliberately leave every control unsaturated.
    const calmEmphasisCodes = new Set([
        'advisory-only', 'advisory-unflagged', 'ready-execute',
        'ready-no-execute', 'user-ops-only', 'no-operations',
    ]);
    // The only rows whose work is finished, so a refresh could not change anything.
    const noRecheckCodes = new Set(['advisory-only', 'user-ops-only', 'no-operations']);
    const flagNames = [
        'blocked', 'hasBlockedLens', 'hasHandoff', 'adminReady',
        'markerFailed', 'markerStale', 'markerUnconfirmed', 'hasToken',
        'userGateOpen', 'executeAllowed', 'hasAdminOps', 'hasAdvisoryOps',
        'hasActionableAdvisory', 'advisoryOnlyMode',
    ];
    const combinations = 1 << flagNames.length;
    for (let mask = 0; mask < combinations; mask += 1) {
        const flags = {};
        flagNames.forEach((name, index) => {
            flags[name] = Boolean(mask & (1 << index));
        });
        flags.blockedCount = flags.blocked ? 1 : 0;
        flags.hasScript = flags.hasAdminOps;
        flags.exportAction = flags.hasScript ? 'download' : null;
        const result = permissionNextStep(flags);
        assert.ok(codes.has(result.code), `unexpected code ${result.code}`);
        assert.ok(tones.has(result.tone), `unexpected tone ${result.tone}`);
        assert.ok(result.sentence.length > 0, `empty sentence for ${result.code}`);
        assert.ok(result.help.length > 0, `empty help for ${result.code}`);
        assert.ok(Array.isArray(result.secondary), `secondary must be an array for ${result.code}`);
        assert.ok(emphasisValues.has(result.emphasis), `unexpected emphasis ${result.emphasis} for ${result.code}`);
        if (result.emphasis === 'export') {
            assert.equal(result.canExport, true, `${result.code}: export emphasis requires canExport`);
        }
        if (result.emphasis === 'none') {
            assert.ok(calmEmphasisCodes.has(result.code), `${result.code} must not claim no emphasis`);
        }
        if (result.canExport) {
            assert.ok(!flags.userGateOpen && !flags.adminReady, `${result.code}: canExport needs a closed gate`);
            assert.ok(
                (!flags.advisoryOnlyMode && flags.hasAdminOps)
                || (flags.hasAdvisoryOps && flags.hasActionableAdvisory),
                `${result.code}: canExport needs an actionable source`,
            );
            assert.notEqual(result.primary, null, `${result.code}: canExport needs a primary action`);
        }
        assert.equal(typeof result.showRecheck, 'boolean', `${result.code}: showRecheck must be boolean`);
        if (!result.showRecheck) assert.ok(noRecheckCodes.has(result.code), `${result.code}: unexpected hidden Re-check`);
        // A hidden control must not stay the claimed next action, and no sentence
        // may point at a control the panel does not render.
        if (!result.showRecheck) assert.notEqual(result.primary, 'recheck', `${result.code}: hidden Re-check still claimed as primary`);
        if (/Re-check/.test(result.sentence)) assert.equal(result.showRecheck, true, `${result.code}: sentence names Re-check but the control is hidden`);
        if (result.emphasis === 'recheck') assert.equal(result.showRecheck, true, `${result.code}: saturated Re-check must render`);
    }
});

const STACK_VERSIONS = {
    llm_d: 'v0.7.1',
    llm_d_router: 'v1.2.0',
    llm_d_lensmark: 'v0.5.0',
    llm_d_inference_payload_processor: 'v0.3.3',
    k8s_gateway_api: 'v1.2.1',
    k8s_gateway_api_inference_extension: 'v1.1.0',
    k8s_lws: 'v0.6.2',
    min_k8s_version: '1.30.0',
    gateway_providers: {
        istio: '1.29.10',
        envoy_ai_gateway: 'v1.2.0',
        agentgateway: 'v1.5.0',
    },
};

test('stackVersionFacts lists every pinned llm-d stack component for the selected gateway', () => {
    const rows = stackVersionFacts(STACK_VERSIONS, 'istio');
    assert.deepEqual(rows.map((row) => row.label), [
        'llm-d',
        'llm-d-router (chart / EPP / P/D sidecar)',
        'llm-d-benchmark',
        'Inference Payload Processor',
        'Kubernetes Gateway API',
        'Gateway API Inference Extension',
        'llm-d Router CRDs',
        'LeaderWorkerSet (LWS) controller',
        'Gateway — Istio',
    ]);
    const routerRow = rows.find((row) => row.label === 'llm-d-router (chart / EPP / P/D sidecar)');
    const crdRow = rows.find((row) => row.label === 'llm-d Router CRDs');
    assert.equal(routerRow.value, crdRow.value);
    assert.equal(rows.find((row) => row.label === 'Gateway — Istio').value, '1.29.10');
    assert.equal(rows.some((row) => row.value === STACK_VERSIONS.min_k8s_version), false);
    assert.equal(rows.some((row) => /Envoy/.test(row.label)), false);
});

test('stackVersionFacts stays empty until versions load and omits cloud-managed gateways', () => {
    assert.deepEqual(stackVersionFacts(null, 'istio'), []);
    assert.deepEqual(stackVersionFacts(undefined, 'istio'), []);
    assert.deepEqual(
        stackVersionFacts({ llm_d: 'v1.1.0' }, 'istio'),
        [{ label: 'llm-d', value: 'v1.1.0' }],
    );
    const gkeRows = stackVersionFacts({ llm_d: 'v1.1.0', gateway_providers: {} }, 'gke');
    assert.equal(gkeRows.some((row) => row.label.startsWith('Gateway —')), false);
    assert.deepEqual(
        stackVersionFacts({ gateway_providers: { agentgateway: 'v1.5.0' } }, 'agentgateway'),
        [{ label: 'Gateway — agentgateway', value: 'v1.5.0' }],
    );
});

test('Review llm-d stack row offers a pinned component version popover', () => {
    const source = readFileSync(new URL('./CreateClusterWizard.jsx', import.meta.url), 'utf8');
    const reviewStart = source.indexOf('{stepId === \'review\' && (');
    const executeStart = source.indexOf('{stepId === \'execute\' && (');
    assert.ok(reviewStart > 0 && executeStart > reviewStart);
    const reviewSection = source.slice(reviewStart, executeStart);
    assert.match(reviewSection, /<ReviewRow icon=\{Layers\} label="llm-d stack">/);
    assert.match(reviewSection, /help: stackVersionRows\.length > 0 \? \{/);
    assert.match(reviewSection, /label: 'llm-d stack component versions'/);
    assert.match(reviewSection, /Pinned by this Lens release/);
    assert.match(reviewSection, /Installed versions are listed under Existing components\./);
    assert.match(source, /const stackVersionRows = stackVersionFacts\(stackVersions, gatewayProvider\);/);
});

test('ReviewFacts renders an optional help tooltip after the value', () => {
    const source = readFileSync(new URL('./CreateClusterWizard.jsx', import.meta.url), 'utf8');
    const start = source.indexOf('function ReviewFacts({ items }) {');
    const end = source.indexOf('function SubStepNumber(');
    assert.ok(start > 0 && end > start);
    const factsSection = source.slice(start, end);
    assert.match(factsSection, /item\.help \? \(/);
    assert.match(factsSection, /<HelpTooltip/);
    assert.match(factsSection, /\{item\.help\.content\}/);
    assert.match(factsSection, /flex min-w-0 items-start gap-1\.5/);
    assert.match(factsSection, /: valueNode\}/);
});

const EXPRESS_REUSE_INSPECTION = {
    ...REUSABLE_INSPECTION,
    gatewayExists: true,
    gateway: {
        provider: 'istio',
        name: 'shared-gateway',
        namespace: 'lens-system-josh-1',
        gatewayClassName: 'istio-gateway-class',
        authzPresent: true,
        authzHost: 'authz.example.com',
    },
    suggestions: {
        ...REUSABLE_INSPECTION.suggestions,
        gateway: {
            provider: 'istio',
            name: 'shared-gateway',
            namespace: 'lens-system-josh-1',
            gatewayClassName: 'istio-gateway-class',
            authzPresent: true,
            authzHost: 'authz.example.com',
        },
        storage: {
            ...REUSABLE_INSPECTION.suggestions.storage,
            adoptExisting: {
                ...REUSABLE_INSPECTION.suggestions.storage.adoptExisting,
                storageName: 'prism-storage-storage-07754e68',
            },
        },
    },
};

const EXPRESS_REUSE_BASE = {
    clusterId: 'cluster-1',
    name: 'express-test',
    lensNamespace: 'lens-system-josh-1',
    gatewayNamespace: '',
};

test('expressReuseReady requires only substeps 1-2 and ignores reuse-satisfied steps', () => {
    const ready = {
        name: 'cluster',
        clusterId: 'cluster-1',
        lensNamespace: 'lens-test',
        monitoringMode: 'managed',
        proxyMode: 'auto',
        hardwareProfilesStatus: 'error',
    };
    assert.equal(expressReuseReady(ready), true);
    assert.equal(expressReuseReady({ ...ready, name: '   ' }), false);
    assert.equal(expressReuseReady({ ...ready, name: undefined }), false);
    assert.equal(expressReuseReady({ ...ready, clusterId: '' }), false);
    assert.equal(expressReuseReady({ ...ready, file: { name: 'kubeconfig', size: 10, lastModified: 1 } }), true);
    assert.equal(expressReuseReady({ ...ready, lensNamespace: 'Bad_NS' }), false);
    assert.equal(expressReuseReady({ ...ready, lensNamespace: '' }), false);
    assert.equal(expressReuseReady({ ...ready, gatewayNamespace: 'Bad_NS' }), false);
    // A protected Gateway namespace is ready while it awaits reuse inspection.
    assert.equal(expressReuseReady({ ...ready, gatewayNamespace: 'kube-system' }), true);
    assert.equal(
        expressReuseReady({ ...ready, gatewayNamespace: 'kube-system', gatewayNamespaceMode: 'existing' }),
        true,
    );
    assert.equal(
        expressReuseReady({ ...ready, monitoringMode: 'existing', prometheusUrl: 'ftp://prom.example.com' }),
        false,
    );
    assert.equal(
        expressReuseReady({ ...ready, monitoringMode: 'existing', prometheusUrl: 'http://prom.example.com' }),
        true,
    );
    assert.equal(expressReuseReady({ ...ready, proxyMode: 'custom' }), false);
    assert.equal(expressReuseReady({ ...ready, proxyMode: 'custom', httpProxy: 'http://proxy:3128' }), true);
    assert.equal(expressReuseReady(), false);
    assert.equal(expressReuseReady(null), false);
    // Accelerator, storage, HF token and hardware-profile state never gate readiness.
    assert.equal(expressReuseReady({
        ...ready,
        selectedAccelerators: {},
        storageKind: 'nfs',
        storageCapacity: 'bad',
        hostPath: '',
        hfToken: '',
        hfTokenExternal: false,
        hardwareProfilesStatus: 'loading',
    }), true);
});

test('Basic setup auto-creates the draft, re-inspects changes, and offers Retry', () => {
    const source = readFileSync(new URL('./CreateClusterWizard.jsx', import.meta.url), 'utf8');
    assert.match(source, /const expressReuseReadyNow = expressReuseEntryOpen\s*&& expressReuseReady\(wizardState\)/);
    assert.match(
        source,
        /if \(\s*!expressReuseReadyNow\s*\|\| cluster\?\.id\s*\|\| busy\s*\|\| expressAutoCreateBusyRef\.current\s*\|\| expressAutoCreateFailedKeyRef\.current === expressAutoCreateInputKey\s*\) return undefined;/,
    );
    assert.match(source, /const createdId = await createDraftForStep\(\{ express: true \}\);/);
    assert.match(
        source,
        /if \(!expressReuseReadyNow \|\| !cluster\?\.id \|\| !expressReuseInspectionKey \|\| lensNamespaceImmutable \|\| busy\) return undefined;/,
    );
    assert.match(
        source,
        /const result = await runReuseInspection\(\s*cluster\.id,\s*expressReuseTargetNamespace,\s*expressReuseGatewayTarget,/,
    );
    assert.match(source, /\{reuseCheckStatus === 'checking' && \(/);
    assert.match(source, /Could not check reusable resources\./);
    assert.match(
        source,
        /expressAutoCreateFailedKeyRef\.current = null;\s*setReuseCheckAttempt\(\(n\) => n \+ 1\);/,
    );
    // A draft created in the failed attempt is deleted and detached from local
    // resume/reuse state before the plan-save error is reported. Only the draft
    // id is cleared, so Retry/refresh keeps the Basic mode and current step,
    // and the typed HF token is preserved for Retry (not marked saved).
    assert.match(
        source,
        /} catch \(planError\) \{[\s\S]*?await deleteDraftRecord\(created\.id\);\s*clearResumeDraftId\(\);\s*reuseInspectionKeyRef\.current = null;\s*setCluster\(null\);\s*setK8sCheck\(null\);\s*setK8sWarning\(''\);\s*setHfTokenSaved\(false\);[\s\S]*?reportPlanSaveError\(planError\);\s*return null;\s*\}/,
    );
    const innerCatch = source.slice(
        source.indexOf('} catch (planError) {'),
        source.indexOf('} catch (nextError) {', source.indexOf('} catch (planError) {')),
    );
    assert.equal(innerCatch.includes('clearResumeState('), false);
    assert.equal(innerCatch.includes("setHfToken('')"), false);
    // The saved-token UI state commits only after the plan is saved, in both
    // draft creation and the existing-draft express path.
    assert.match(
        source,
        /await savePlan\(stateForPlan, created\.id\);\s*if \(tokenSaved\) markExpressDraftTokenSaved\(\);/,
    );
    assert.match(
        source,
        /await savePlan\(stateForPlan, cluster\.id, \{ ifMatch: settingsResult\.ifMatch \}\);\s*if \(tokenSaved\) markExpressDraftTokenSaved\(\);/,
    );
    assert.match(
        source,
        /const persistExpressDraftToken = async \(clusterId\) => \{\s*const trimmed = hfToken\.trim\(\);\s*if \(!trimmed \|\| !clusterId\) return false;\s*await saveDraftHfToken\(clusterId, trimmed, \{ executionToken \}\);\s*return true;\s*\};/,
    );
    const persistTokenBody = source.slice(
        source.indexOf('const persistExpressDraftToken = async'),
        source.indexOf('const markExpressDraftTokenSaved = () =>'),
    );
    assert.equal(persistTokenBody.includes('setHfTokenSaved(true)'), false);
    assert.equal(persistTokenBody.includes("setHfToken('')"), false);
});

test('mergeExpressAppliedFields keeps auto-adopted storage refreshable unless storage flags are set', () => {
    const applied = {
        storageAdoptExisting: { pvcName: 'pvc-new' },
        storageAdoptSourceUnknown: false,
        storageAdoptSourceOrigin: 'admin-record',
        storageAdoptSourceVerified: true,
        storageKind: 'local-disk',
        storageNamespace: 'lens-a',
        storageNamespaceMode: 'existing',
        storageCapacity: '50Gi',
        storageName: 'pvc-new',
        hostPath: '/mnt/new',
        lensNamespaceReused: true,
        monitoringMode: 'existing',
    };
    const auto = mergeExpressAppliedFields({
        storageCapacity: '1Ti',
        storageKind: 'local-disk',
        storageAdoptExisting: { pvcName: 'manual-looking' },
        storageVolumeId: 'vol-1',
        storageName: 'manual',
        hostPath: '/manual',
        monitoringMode: 'managed',
    }, applied);
    assert.deepEqual(auto.storageAdoptExisting, { pvcName: 'pvc-new' });
    assert.equal(auto.storageAdoptSourceUnknown, false);
    assert.equal(auto.storageAdoptSourceOrigin, 'admin-record');
    assert.equal(auto.storageAdoptSourceVerified, true);
    assert.equal(auto.storageKind, 'local-disk');
    assert.equal(auto.storageNamespace, 'lens-a');
    assert.equal(auto.storageNamespaceMode, 'existing');
    assert.equal(auto.storageCapacity, '50Gi');
    assert.equal(auto.storageName, 'pvc-new');
    assert.equal(auto.hostPath, '/mnt/new');
    assert.equal(auto.lensNamespaceReused, true);
    assert.equal(auto.monitoringMode, 'existing');

    for (const flags of [
        { storageTouched: true },
        { storageEdited: true },
        { storageTouched: true, storageEdited: true },
    ]) {
        const manualState = {
            ...flags,
            storageCapacity: '1Ti',
            storageKind: 'local-disk',
            storageAdoptExisting: { pvcName: 'manual-pvc' },
            storageName: 'manual',
            hostPath: '/manual',
            storageVolumeId: 'vol-1',
        };
        const manual = mergeExpressAppliedFields(manualState, applied);
        assert.deepEqual(manual.storageAdoptExisting, { pvcName: 'manual-pvc' });
        assert.equal(manual.storageCapacity, '1Ti');
        assert.equal(manual.storageName, 'manual');
        assert.equal(manual.hostPath, '/manual');
        assert.equal(manual.storageVolumeId, 'vol-1');
        assert.equal(manual.lensNamespaceReused, true);
        assert.equal(manual.monitoringMode, 'existing');
    }
});

test('mergeExpressAppliedFields keeps explicit monitoring, accelerator and HF inputs', () => {
    const applied = {
        lensNamespaceReused: true,
        gatewayNamespaceMode: 'existing',
        gatewayProvider: 'istio',
        gatewayName: 'detected',
        gatewayClassName: 'class',
        gatewayAuthzHost: 'authz.local',
        monitoringMode: 'existing',
        monitoringNamespace: 'monitoring',
        grafanaNamespace: 'grafana',
        prometheusUrl: 'http://prom.example.com',
        grafanaUrl: 'http://graf.example.com',
        prometheusNodePort: '30090',
        grafanaNodePort: '30030',
        monitoringHost: 'monitoring.example.com',
        installAcceleratorExporters: false,
        selectedAccelerators: { intel: ['dra'] },
        hfTokenExternal: true,
        secretName: 'hf-detected',
        secretNamespace: 'lens-a',
        secretNamespaceMode: 'existing',
        unknownApplied: 'value',
        omitted: undefined,
    };

    const edited = mergeExpressAppliedFields({
        monitoringMode: 'managed',
        monitoringModeEdited: true,
        monitoringNamespace: 'team-mon',
        monitoringNamespaceEdited: true,
        grafanaNamespace: 'team-graf',
        grafanaNamespaceEdited: true,
    }, applied);
    assert.equal(edited.monitoringMode, 'managed');
    assert.equal(edited.monitoringNamespace, 'team-mon');
    assert.equal(edited.grafanaNamespace, 'team-graf');
    assert.equal(edited.prometheusNodePort, '30090');

    const auto = mergeExpressAppliedFields({}, applied);
    assert.equal(auto.monitoringMode, 'existing');
    assert.equal(auto.monitoringNamespace, 'monitoring');
    assert.equal(auto.grafanaNamespace, 'grafana');
    assert.equal(auto.monitoringModeEdited, undefined);
    assert.equal(auto.monitoringNamespaceEdited, undefined);
    assert.equal(auto.grafanaNamespaceEdited, undefined);
    assert.equal(auto.unknownApplied, 'value');
    assert.equal('omitted' in auto, false);

    const monitoringKeys = [
        'monitoringMode',
        'monitoringNamespace',
        'grafanaNamespace',
        'prometheusUrl',
        'grafanaUrl',
        'prometheusNodePort',
        'grafanaNodePort',
        'monitoringHost',
        'installAcceleratorExporters',
    ];
    for (const reuseScopeOverrides of [
        { monitoring: true },
        ['monitoring'],
        new Set(['monitoring']),
    ]) {
        const overridden = mergeExpressAppliedFields({
            reuseScopeOverrides,
            monitoringMode: 'managed',
            monitoringNamespace: 'team-mon',
            grafanaNamespace: 'team-graf',
            prometheusNodePort: '',
            installAcceleratorExporters: true,
        }, applied);
        for (const key of monitoringKeys) {
            assert.notEqual(overridden[key], applied[key], `${key} skipped`);
        }
        assert.equal(overridden.monitoringMode, 'managed');
        assert.equal(overridden.lensNamespaceReused, true);
    }

    for (const source of ['reuse', 'default']) {
        const refreshed = mergeExpressAppliedFields({
            selectedAccelerators: { nvidia: ['plugin'] },
            acceleratorSelectionSource: source,
        }, applied);
        assert.deepEqual(refreshed.selectedAccelerators, { intel: ['dra'] }, source);
    }
    for (const source of ['user', 'resume']) {
        const kept = mergeExpressAppliedFields({
            selectedAccelerators: { nvidia: ['plugin'] },
            acceleratorSelectionSource: source,
        }, applied);
        assert.deepEqual(kept.selectedAccelerators, { nvidia: ['plugin'] }, source);
    }
    const touched = mergeExpressAppliedFields({
        selectedAccelerators: { nvidia: ['plugin'] },
        selectedAcceleratorsTouched: true,
    }, applied);
    assert.deepEqual(touched.selectedAccelerators, { nvidia: ['plugin'] });

    for (const manual of [{ hfTokenManual: true }, { hfToken: 'hf_typed' }]) {
        const kept = mergeExpressAppliedFields({
            ...manual,
            hfTokenExternal: false,
            secretName: 'lens-hf-token',
            secretNamespace: '',
            secretNamespaceMode: '',
        }, applied);
        assert.equal(kept.hfTokenExternal, false);
        assert.equal(kept.secretName, 'lens-hf-token');
        assert.equal(kept.secretNamespace, '');
        assert.equal(kept.secretNamespaceMode, '');
        assert.equal(kept.lensNamespaceReused, true);
    }
    const hfOverride = mergeExpressAppliedFields({
        reuseScopeOverrides: { hfSecret: true },
        hfTokenExternal: false,
        secretName: 'lens-hf-token',
    }, applied);
    assert.equal(hfOverride.hfTokenExternal, false);
    assert.equal(hfOverride.secretName, 'lens-hf-token');

    const gateway = mergeExpressAppliedFields({
        gatewayProvider: 'agentgateway',
        gatewayName: 'manual',
        gatewayClassName: 'manual-class',
        gatewayAuthzHost: 'manual-authz',
    }, applied);
    assert.equal(gateway.gatewayProvider, 'istio');
    assert.equal(gateway.gatewayName, 'detected');
    assert.equal(gateway.gatewayClassName, 'class');
    assert.equal(gateway.gatewayAuthzHost, 'authz.local');
    const clearedAuthz = mergeExpressAppliedFields(
        { gatewayAuthzHost: 'manual-authz' },
        { gatewayAuthzHost: '' },
    );
    assert.equal(clearedAuthz.gatewayAuthzHost, '');
});

test('reuseDisplay respects per-scope applied markers and overrides', () => {
    const evidence = reuseSummaries(EXPRESS_REUSE_INSPECTION);
    const lensKey = reuseInspectionKey('cluster-1', 'lens-system-josh-1');
    const pairKey = reuseInspectionKey('cluster-1', 'lens-system-josh-1');
    const baseArgs = { evidence, applied: { lensKey, pairKey }, lensKey, pairKey };

    const marked = reuseDisplay({
        ...baseArgs,
        reuseAppliedScopes: {
            gateway: true,
            lens: true,
            inotify: true,
            monitoring: false,
            accelerators: true,
            hfSecret: false,
            storage: false,
        },
    });
    assert.equal(marked.summaries.gateway?.name, 'shared-gateway');
    assert.equal(marked.summaries.inotify?.namespace, 'lens-system-josh-1');
    assert.ok(marked.summaries.accelerators);
    assert.equal(marked.summaries.monitoring, null);
    assert.equal(marked.summaries.hfSecret, null);
    assert.equal(marked.summaries.storage, null);
    assert.deepEqual(marked.summaries.storageCandidates, []);
    assert.deepEqual(marked.banner.scopes, ['Gateway', 'Accelerator']);
    assert.equal(marked.banner.state, 'reused');

    const arrayMarked = reuseDisplay({
        ...baseArgs,
        reuseAppliedScopes: ['lens', 'monitoring'],
    });
    assert.ok(arrayMarked.summaries.monitoring);
    assert.equal(arrayMarked.summaries.gateway, null);
    assert.equal(arrayMarked.summaries.storage, null);
    assert.equal(arrayMarked.banner.state, 'reused');
    assert.deepEqual(arrayMarked.banner.scopes, ['Monitoring']);

    const setMarked = reuseDisplay({
        ...baseArgs,
        reuseAppliedScopes: new Set(['lens', 'gateway', 'storage']),
    });
    assert.equal(setMarked.summaries.gateway?.name, 'shared-gateway');
    assert.ok(setMarked.summaries.storage);
    assert.equal(setMarked.summaries.monitoring, null);
    assert.deepEqual(setMarked.banner.scopes, ['Gateway', 'Model Storage']);

    for (const overriddenScopes of [
        ['monitoring', 'storage'],
        new Set(['monitoring', 'storage']),
        { monitoring: true, storage: true },
    ]) {
        const hidden = reuseDisplay({
            ...baseArgs,
            reuseAppliedScopes: {
                gateway: true,
                lens: true,
                inotify: true,
                monitoring: true,
                accelerators: true,
                hfSecret: true,
                storage: true,
            },
            overriddenScopes,
        });
        assert.equal(hidden.summaries.monitoring, null);
        assert.deepEqual(hidden.summaries.monitoringCandidates, []);
        assert.equal(hidden.summaries.storage, null);
        assert.deepEqual(hidden.summaries.storageCandidates, []);
        assert.ok(hidden.summaries.gateway);
        assert.ok(hidden.summaries.accelerators);
        assert.ok(hidden.summaries.hfSecret);
        assert.deepEqual(hidden.banner.scopes, ['Gateway', 'Accelerator', 'HF token']);
    }

    const inotifyHidden = reuseDisplay({ ...baseArgs, overriddenScopes: ['inotify'] });
    assert.equal(inotifyHidden.summaries.inotify, null);
    assert.deepEqual(
        inotifyHidden.banner.scopes,
        ['Gateway', 'Accelerator', 'Monitoring', 'HF token', 'Model Storage'],
    );

    const gatewayHidden = reuseDisplay({
        ...baseArgs,
        overriddenScopes: { gateway: true, accelerators: true },
    });
    assert.equal(gatewayHidden.summaries.gateway, null);
    assert.equal(gatewayHidden.summaries.authz, null);
    assert.equal(gatewayHidden.summaries.accelerators, null);
    assert.deepEqual(gatewayHidden.banner.scopes, ['Monitoring', 'HF token', 'Model Storage']);

    // Cleared-to-empty inputs stay hidden while the scope override holds.
    const clearedToEmpty = reuseDisplay({
        ...baseArgs,
        reuseAppliedScopes: {
            gateway: true,
            lens: true,
            monitoring: true,
            accelerators: true,
            hfSecret: true,
            storage: true,
        },
        overriddenScopes: new Set(['monitoring', 'storage']),
    });
    assert.equal(clearedToEmpty.summaries.monitoring, null);
    assert.equal(clearedToEmpty.summaries.storage, null);

    const lensNotApplied = reuseDisplay({
        ...baseArgs,
        applied: { lensKey: null, pairKey },
        reuseAppliedScopes: {
            gateway: true,
            lens: false,
            monitoring: true,
            accelerators: true,
            hfSecret: true,
            storage: true,
        },
    });
    assert.ok(lensNotApplied.summaries.gateway);
    assert.equal(lensNotApplied.summaries.monitoring, null);
    assert.equal(lensNotApplied.summaries.storage, null);
    assert.equal(lensNotApplied.banner.state, 'reused');
    assert.deepEqual(lensNotApplied.banner.scopes, ['Gateway']);

    const noneApplied = reuseDisplay({
        ...baseArgs,
        optedOut: true,
        clearedScopes: ['Gateway', 'Model Storage'],
        overriddenScopes: { lens: true, gateway: true },
    });
    assert.equal(noneApplied.summaries.gateway, null);
    assert.equal(noneApplied.summaries.storage, null);
    assert.equal(noneApplied.banner.state, 'cleared');
    assert.deepEqual(noneApplied.banner.scopes, ['Gateway', 'Model Storage']);
    assert.equal(noneApplied.banner.remembered, true);
});

test('reuseSummariesForAppliedScopes empties each suppressed per-scope summary', () => {
    const all = reuseSummaries(REUSABLE_INSPECTION);
    const keptGateway = reuseSummariesForAppliedScopes(all, {
        gateway: true,
        lens: true,
        inotify: false,
        accelerators: false,
        monitoring: false,
        hfSecret: false,
        storage: false,
    });
    assert.ok(keptGateway.gateway);
    assert.ok(keptGateway.authz);
    assert.equal(keptGateway.inotify, null);
    assert.equal(keptGateway.accelerators, null);
    assert.equal(keptGateway.monitoring, null);
    assert.deepEqual(keptGateway.monitoringCandidates, []);
    assert.equal(keptGateway.hfSecret, null);
    assert.equal(keptGateway.storage, null);
    assert.deepEqual(keptGateway.storageCandidates, []);

    const lensOnly = reuseSummariesForAppliedScopes(all, {
        gateway: false,
        lens: true,
        inotify: true,
        accelerators: true,
        monitoring: true,
        hfSecret: true,
        storage: true,
    });
    assert.equal(lensOnly.gateway, null);
    assert.deepEqual(lensOnly.gatewayCandidates, []);
    assert.equal(lensOnly.gatewayProviderKnown, false);
    assert.equal(lensOnly.authz, null);
    assert.deepEqual(lensOnly.inotify, all.inotify);
    assert.deepEqual(lensOnly.accelerators, all.accelerators);
    assert.deepEqual(lensOnly.monitoring, all.monitoring);
    assert.deepEqual(lensOnly.hfSecret, all.hfSecret);
    assert.deepEqual(lensOnly.storage, all.storage);
});

test('resolveResumeSession opens Basic for partial express plans and Review for complete ones', () => {
    const source = readFileSync(new URL('./CreateClusterWizard.jsx', import.meta.url), 'utf8');
    assert.match(
        source,
        /const resumeSession = resolveResumeSession\(\{\s*mode: loadResumeMode\(\),\s*step: loadResumeStep\(\),\s*plan: detail\?\.plan,\s*finished: resumedFinished,\s*draftHfTokenSaved,\s*\}\);/,
    );

    const completeState = {
        ...EXPRESS_REUSE_BASE,
        storageKind: 'local-disk',
        storageCapacity: '10Gi',
        hostPath: '/data/models',
        selectedAccelerators: { intel: ['dra'] },
        hfTokenExternal: true,
        secretName: 'hf-secret',
        secretNamespace: EXPRESS_REUSE_BASE.lensNamespace,
        secretNamespaceMode: 'existing',
        monitoringMode: 'managed',
    };
    const completePlan = planConfigFromWizardState(completeState);
    assert.equal(expressPlanReadyForReview(completePlan), true);
    assert.deepEqual(
        resolveResumeSession({ mode: 'express', step: 'review', plan: completePlan }),
        { mode: 'express', step: 'review' },
    );
    assert.deepEqual(
        resolveResumeSession({ mode: 'express', step: 'gateway', plan: completePlan }),
        { mode: 'express', step: 'review' },
    );

    const partials = [
        ['empty plan', null],
        ['empty object', {}],
        [
            'missing storage',
            planConfigFromWizardState({
                ...completeState,
                storageKind: '',
                storageCapacity: '',
                hostPath: '',
            }),
        ],
        [
            'missing accelerator',
            planConfigFromWizardState({ ...completeState, selectedAccelerators: {} }),
        ],
        [
            'missing hf token source',
            planConfigFromWizardState({
                ...completeState,
                hfTokenExternal: false,
                secretName: 'lens-hf-token',
                secretNamespace: '',
                secretNamespaceMode: '',
            }),
        ],
        ['missing monitoring', { ...completePlan, monitoring: null }],
        ['missing gateway', { ...completePlan, gateway: {} }],
        ['missing lens namespace', { ...completePlan, lensNamespace: '' }],
    ];
    for (const [label, plan] of partials) {
        assert.equal(expressPlanReadyForReview(plan), false, label);
        assert.deepEqual(
            resolveResumeSession({ mode: 'express', step: 'review', plan }),
            { mode: 'express', step: 'express' },
            label,
        );
    }

    const createSecretPlan = planConfigFromWizardState({
        ...completeState,
        hfTokenExternal: false,
        secretName: 'lens-hf-token',
        secretNamespace: '',
        secretNamespaceMode: '',
    });
    assert.equal(expressPlanReadyForReview(createSecretPlan), false);
    assert.equal(
        expressPlanReadyForReview(createSecretPlan, { draftHfTokenSaved: true }),
        true,
    );
    assert.deepEqual(
        resolveResumeSession({
            mode: 'express',
            step: 'express',
            plan: createSecretPlan,
            draftHfTokenSaved: true,
        }),
        { mode: 'express', step: 'review' },
    );
    assert.deepEqual(
        resolveResumeSession({ mode: 'express', step: 'express', plan: createSecretPlan }),
        { mode: 'express', step: 'express' },
    );

    const partialPlan = planConfigFromWizardState({ ...completeState, storageKind: '' });
    assert.deepEqual(
        resolveResumeSession({ mode: 'express', step: 'express', plan: partialPlan, finished: true }),
        { mode: 'express', step: 'execute' },
    );
    assert.deepEqual(
        resolveResumeSession({ mode: 'custom', step: 'gateway', plan: partialPlan, finished: true }),
        { mode: 'custom', step: 'execute' },
    );
    assert.deepEqual(
        resolveResumeSession({ mode: 'custom', step: 'gateway', plan: partialPlan }),
        { mode: 'custom', step: resumeStepForPlan(partialPlan, { lastStep: 'gateway' }) },
    );
    assert.deepEqual(
        resolveResumeSession({ mode: 'custom', step: 'basics', plan: completePlan }),
        { mode: 'custom', step: 'review' },
    );
    assert.deepEqual(
        resolveResumeSession({ mode: 'custom', step: 'onboard', plan: null }),
        { mode: 'custom', step: 'onboard' },
    );
});
