import { downloadBlob } from '../../../shared/lib/download';
import { evaluationApi as api, confirmEvaluationPlans, evaluationPlanReview, retryEvaluationWorkflow } from '../model/client';
import { DeploymentPlanReview } from './EvaluationTaskWizard';
import { DeploymentPermissionHandoff, NamespacePoolHandoff } from '../../deployment/ui/DeploymentPlanReview';
import {
    deploymentPermissionPayload,
    formatHandoffNamespace,
    generateDeploymentBootstrapScript,
    isDeploymentAdminSetupError,
    isNamespacePoolExhaustedError,
    mergeBootstrapRemediationTargets,
    namespacePoolHandoff,
    parseDeploymentAdminSetupError,
    verifiedTargetNamespacesMap,
    verifyDeploymentBootstrap,
} from '../../deployment/api/agenticDeploymentBackend';
import { Badge, Button } from '../../../shared/ui';
import { useAuth } from '../../auth';
import { TERMINAL_EVALUATION_STATUSES as terminalStatuses, evaluationStatusTone } from '../model/domain';
import { usePolling } from '../../../shared/lib/usePolling';
import { confirmDelete } from "../../../shared/ui/confirmDelete";
import { PageHeading } from "../../../shared/ui/PageHeader";
import { Panel } from "../../../shared/ui/Panel";
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { historicalFlows } from "./benchmark-results/historicalFlow.js";
import { liveDeployments } from "./benchmark-results/deploymentEvidence.js";
import { benchmarkDetails } from "./benchmark-results/benchmarkDetails.js";
import BenchmarkLiveFlow from "./benchmark-results/BenchmarkLiveFlow.jsx";
import BenchmarkTiming from "./evaluation/BenchmarkTiming.jsx";
import GuideResultExplorer from "./benchmark-results/GuideResultExplorer.jsx";
import SliceOptimizationResults from "./SliceOptimizationResults.jsx";
import { sliceOptimizationGroups } from "../model/configuration";
import { storeEvaluationIntent } from "../model/transfer";
import { Layers, BarChart3, FileCode2, Search, Check } from "lucide-react";
import { buildHtmlResultReport, buildResultReport } from "./benchmark-results/resultReport.js";
import { resolveExplorerGuide } from "./benchmark-results/resultExplorer.js";
import { Activity, AlertTriangle, ArrowLeft, ChevronDown, ChevronLeft, ChevronRight, Copy, Cpu, Download, FileText, Gauge, RefreshCw, RotateCcw, Send, Server, Sparkles, Square, Terminal, Trash2 } from "lucide-react";

import { evaluationReportFilename } from "../../../shared/lib/evaluationReport";
import { guideResultProfile } from "./benchmark-results/guideProfiles";
import { cn } from "../../../shared/lib/cn";

const ANSI_PATTERN = /\u001b\[[0-9;]*[a-zA-Z]/g;
const LOG_ERROR_PATTERN = /\b(ERROR|CRITICAL|FATAL|EXCEPTION|TRACEBACK|OOM|OUT OF MEMORY|FAILED|TIMEOUT|50[0-9]|429)\b/i;
const LOG_WARN_PATTERN = /\b(WARN|WARNING|RETRY|THROTTL|DEGRADED|SLOW)\b/i;

function stripAnsi(text) {
    return String(text || "").replace(ANSI_PATTERN, "");
}

function classifyLogLine(line) {
    if (LOG_ERROR_PATTERN.test(line)) return "error";
    if (LOG_WARN_PATTERN.test(line)) return "warn";
    return "info";
}

function comparisonName(type) {
    return {
        'direct-vllm': 'Prism plain vLLM reference',
        'router-neutral': 'Prism neutral-router reference',
        'load-only': 'Load-only',
        'affinity-only': 'Affinity Policy Only',
        'optimized-baseline': 'llm-d optimized-baseline Guide',
        'kubernetes-service': 'Kubernetes Service round-robin',
    }[type] || type;
}

function DiagnosticBlock({ title, value }) {
    const [severityFilter, setSeverityFilter] = useState("all");
    const [searchQuery, setSearchQuery] = useState("");
    const [copied, setCopied] = useState(false);

    const rawText = useMemo(
        () => (value == null ? "" : stripAnsi(typeof value === "string" ? value : JSON.stringify(value, null, 2))),
        [value],
    );
    const parsedLines = useMemo(() => {
        if (!rawText) return [];
        return rawText.split(/\r?\n/).map((text, index) => ({
            num: index + 1,
            text,
            severity: classifyLogLine(text),
        }));
    }, [rawText]);
    const counts = useMemo(() => ({
        total: parsedLines.length,
        error: parsedLines.filter((l) => l.severity === "error").length,
        warn: parsedLines.filter((l) => l.severity === "warn").length,
    }), [parsedLines]);
    const filteredLines = useMemo(() => {
        const q = searchQuery.trim().toLowerCase();
        return parsedLines.filter((line) => {
            if (severityFilter !== "all" && line.severity !== severityFilter) return false;
            if (q && !line.text.toLowerCase().includes(q)) return false;
            return true;
        });
    }, [parsedLines, severityFilter, searchQuery]);

    if (!value) return null;

    const copyLogs = async () => {
        try {
            await navigator.clipboard.writeText(rawText);
            setCopied(true);
            setTimeout(() => setCopied(false), 1800);
        } catch {
            // Clipboard unavailable
        }
    };

    const downloadLogs = () => {
        const slug = String(title || "logs").toLowerCase().replace(/[^a-z0-9]+/g, "-");
        downloadBlob(new Blob([rawText], { type: "text/plain;charset=utf-8" }), `${slug}.log`);
    };

    return (
        <div className="min-w-0 max-w-full rounded-xl border border-theme-border bg-theme-card p-4">
            <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
                <h3 className="flex items-center gap-2 text-xs font-semibold text-theme-text">
                    <Terminal className="h-3.5 w-3.5 text-sky-500 dark:text-cyan-300" />
                    {title}
                    <span className="font-mono text-[10px] font-normal text-theme-muted">{counts.total} lines</span>
                </h3>
                <div className="flex flex-wrap items-center gap-1.5">
                    {[
                        ["all", `All (${counts.total})`, "neutral"],
                        ["error", `Errors (${counts.error})`, counts.error > 0 ? "danger" : "neutral"],
                        ["warn", `Warnings (${counts.warn})`, counts.warn > 0 ? "warning" : "neutral"],
                    ].map(([key, label, tone]) => (
                        <button
                            key={key}
                            type="button"
                            aria-pressed={severityFilter === key}
                            onClick={() => setSeverityFilter(key)}
                            className={cn(
                                "rounded-md border px-2 py-1 text-[10px] font-medium transition",
                                severityFilter === key
                                    ? "border-sky-500 bg-sky-500/15 text-sky-600 dark:text-cyan-200"
                                    : tone === "danger"
                                        ? "border-rose-500/40 bg-rose-500/10 text-rose-600 dark:text-rose-300"
                                        : tone === "warning"
                                            ? "border-amber-500/40 bg-amber-500/10 text-amber-700 dark:text-amber-300"
                                            : "border-theme-border bg-theme-bg text-theme-muted hover:text-theme-text",
                            )}
                        >
                            {label}
                        </button>
                    ))}
                    <div className="relative">
                        <Search className="pointer-events-none absolute left-2 top-1/2 h-3 w-3 -translate-y-1/2 text-theme-muted" />
                        <input
                            type="text"
                            aria-label={`Search ${title}`}
                            placeholder="Filter logs…"
                            value={searchQuery}
                            onChange={(e) => setSearchQuery(e.target.value)}
                            className="h-7 w-40 rounded-md border border-theme-border bg-theme-bg pl-6 pr-2 text-[11px] text-theme-text outline-none focus:border-sky-500"
                        />
                    </div>
                    <Button type="button" variant="ghost" size="xs" onClick={copyLogs} title="Copy log text">
                        {copied ? <Check className="h-3.5 w-3.5 text-emerald-500" /> : <Copy className="h-3.5 w-3.5" />}
                    </Button>
                    <Button type="button" variant="ghost" size="xs" onClick={downloadLogs} title="Download log file">
                        <Download className="h-3.5 w-3.5" />
                    </Button>
                </div>
            </div>
            <div className="max-h-80 max-w-full overflow-auto rounded-lg border border-theme-border bg-theme-bg p-2 font-mono text-[11px] leading-5">
                {filteredLines.length ? filteredLines.map((line) => (
                    <div
                        key={line.num}
                        className={cn(
                            "flex gap-3 px-1.5 py-0.5 rounded",
                            line.severity === "error" && "bg-rose-500/10 text-rose-700 dark:text-rose-300",
                            line.severity === "warn" && "bg-amber-500/10 text-amber-800 dark:text-amber-200",
                            line.severity === "info" && "text-theme-text",
                        )}
                    >
                        <span className="w-9 shrink-0 select-none text-right text-[10px] text-theme-muted tabular-nums">{line.num}</span>
                        <span className="whitespace-pre-wrap break-all">{line.text || " "}</span>
                    </div>
                )) : (
                    <p className="py-6 text-center text-xs text-theme-muted">No log lines match the current filter.</p>
                )}
            </div>
        </div>
    );
}

export function RuntimeVerificationResults({ report }) {
    if (!report) return null;
    return <section aria-label="Runtime verification" className="min-w-0 border-t border-theme-border py-3 text-theme-text">
        <h3 className="text-sm font-semibold">Runtime verification</h3>
        {report.observedAt && <p className="mt-1 break-all text-xs text-theme-muted">{report.observedAt}</p>}
        <dl className="mt-3 divide-y divide-theme-border">
            {[
                ['kubernetes', 'Kubernetes readiness'],
                ['placement', 'Slice placement'],
                ['routing', 'P/D routing'],
                ['kvTransfer', 'KV transfer'],
            ].map(([key, label]) => {
                const evidence = report[key];
                const status = evidence?.status || 'unknown';
                return <div key={key} className="grid gap-2 py-2 sm:grid-cols-[160px_minmax(0,1fr)]">
                    <dt className="text-xs font-medium">{label}</dt>
                    <dd className="min-w-0 space-y-1">
                        <Badge tone={status === 'pass' ? 'success' : status === 'fail' ? 'danger' : 'warning'}>{status === 'pass' ? 'Passed' : status === 'fail' ? 'Failed' : 'Unknown'}</Badge>
                        {(evidence?.reasons || []).map((reason, index) => <p key={index} className="break-words text-xs text-theme-muted">{reason}</p>)}
                    </dd>
                </div>;
            })}
        </dl>
        <details className="mt-2 text-xs"><summary>Recorded evidence</summary><pre className="mt-2 max-h-64 overflow-auto whitespace-pre-wrap break-all">{JSON.stringify(report, null, 2)}</pre></details>
    </section>;
}

function modelFromText(value) {
    const match = value && String(value).match(/(?:model_name|model)\s*[=:]\s*["']?([^,\s}']+)/i);
    return match ? match[1] : "";
}



function deploymentCases(details) {
    if (details.cases) {
        return details.cases.flatMap((entry) => {
            const deploymentRunId = entry.case.deployment_run_id;
            const cases = entry.deployment_cases || [];
            if (!cases.length) return [{
                id: entry.case.id,
                guide: entry.case.kind === "baseline" ? "baseline-vllm" : entry.case.configuration?.guide || entry.case.spec?.guide,
                status: entry.case.status,
                deploymentRunId,
                evaluationCase: entry.case,
                deploymentOwned: details.workflow.deployment_ownership !== "existing-endpoint" && entry.case.deployment_ownership !== "existing-endpoint",
                failure: entry.case.error ? { detail: entry.case.error } : undefined,
                pendingDeployment: !deploymentRunId && !entry.case.error,
            }];
            return cases.map((item) => ({
                ...item,
                deploymentStatus: item.status,
                status: item.status,
                deploymentRunId,
                evaluationCase: entry.case,
                deploymentOwned: details.workflow.deployment_ownership !== "existing-endpoint" && entry.case.deployment_ownership !== "existing-endpoint",
                usedByEvaluation: item.id === entry.case.deployment_case_id,
            }));
        });
    }
    return (details.deployment?.cases || []).map((item) => ({
        ...item,
        deploymentRunId: details.deployment.id,
        evaluationCase: details.workflow,
        deploymentOwned: details.workflow.deployment_ownership !== "existing-endpoint" && Boolean(details.workflow.deployment_run_id),
    }));
}

function extractBenchmarks(details) {
    const items = [];
    if (details.cases) {
        for (const entry of details.cases) {
            const caseMetrics = entry.case?.metrics || entry.evaluation?.metrics || {};
            const matrixResults = entry.case?.matrix_results || entry.evaluation?.matrix_results || [];
            const rateStageResults = entry.case?.rate_stage_results || entry.evaluation?.rate_stage_results || [];
            const spec = entry.case.configuration || entry.case.spec || {};
            const benchmark = entry.case.benchmark || spec.benchmark || {};
            const isBaseline = entry.case.kind === "baseline";
            const deploymentKind = isBaseline ? comparisonName(entry.case.baseline_type || "direct-vllm") : spec.guide;
            const deploymentLabel = spec.guide_variant ? `${deploymentKind} · ${spec.guide_variant}` : deploymentKind;
            const usedDeployment = (entry.deployment_cases || []).find((candidate) => candidate.id === entry.case.deployment_case_id)
                || entry.deployment_cases?.[0];
            const common = {
                id: entry.case.id,
                name: `${spec.model || "model"} · ${deploymentLabel || "guide"}`.trim(),
                model: spec.model || entry.case.model || entry.evaluation?.model || modelFromText(entry.evaluation?.harness_logs || entry.evaluation?.stdout),
                runtime: spec.runtime,
                accelerator: spec.accelerator,
                guide: deploymentLabel,
                policyId: entry.case.baseline_type || spec.guide,
                guideVariant: spec.guide_variant,
                kind: entry.case.kind,
                replicas: spec.decode_replicas || spec.replicas,
                tp: spec.decode_tensor_parallel_size || spec.tensor_parallel_size,
                prefillReplicas: spec.prefill_replicas,
                prefillTp: spec.prefill_tensor_parallel_size,
                decodeReplicas: spec.decode_replicas,
                decodeTp: spec.decode_tensor_parallel_size,
                parallelism: benchmark.parallelism,
                workload: benchmark.workload,
                endpointKind: entry.case.endpoint_kind || (isBaseline && entry.case.baseline_type === "direct-vllm" ? "direct" : "routed"),
                resources: usedDeployment?.resource_snapshot,
            };
            if (rateStageResults.length) {
                for (const [stageIndex, stage] of rateStageResults.entries()) {
                    if (!stage.metrics) continue;
                    items.push({
                        ...common,
                        id: `${entry.case.id}:rate-stage-${stageIndex}`,
                        name: `${common.name} · ${stage.rate} req/s offered`,
                        offeredRate: stage.rate,
                        parallelism: stage.rate,
                        metrics: { ...caseMetrics, ...stage.metrics },
                    });
                }
            } else if (matrixResults.length) {
                for (const [pointIndex, point] of matrixResults.entries()) {
                    const stages = point.stage_metrics?.length ? point.stage_metrics : [{ metrics: point.metrics }];
                    for (const [stageIndex, stage] of stages.entries()) {
                        if (!stage.metrics) continue;
                        const dimensions = [`ISL ${point.isl}`, `OSL ${point.osl}`];
                        if (stage.concurrency != null) dimensions.push(`C ${stage.concurrency}`);
                        items.push({
                            ...common,
                            id: `${entry.case.id}:matrix-${pointIndex}:stage-${stageIndex}`,
                            name: `${common.name} · ${dimensions.join(" · ")}`,
                            parallelism: stage.concurrency ?? common.parallelism,
                            metrics: { ...caseMetrics, ...point.metrics, ...stage.metrics },
                        });
                    }
                }
            } else if (Object.keys(caseMetrics).length) {
                items.push({ ...common, metrics: caseMetrics });
            }
        }
    } else if (details.evaluation?.metrics) {
        const workflow = details.workflow || {};
        items.push({
            id: details.evaluation.id || workflow.id,
            name: `${workflow.model || "model"} · ${workflow.harness || ""}`.trim(),
            model: workflow.model,
            guide: workflow.harness,
            replicas: workflow.replicas,
            tp: workflow.tensor_parallel_size,
            metrics: details.evaluation.metrics,
        });
    }
    return items;
}

function resolveGuideType(details) {
    return resolveExplorerGuide(details);
}

// eslint-disable-next-line react-refresh/only-export-components
export function deploymentDeleteConfirmation(item) {
    const namespace = item?.namespace || "";
    if (!item?.namespace_pool || !namespace) {
        return `Delete deployment ${item.id} and its Kubernetes namespace? This cannot be undone.`;
    }
    return item?.namespace_released === true
        ? `Delete deployment ${item.id}? Namespace ${namespace} was already returned to the deployment pool; this removes only the Lens record.`
        : `Delete deployment ${item.id}? Namespace ${namespace} returns to the deployment pool.`;
}

export default function OptimizationEvaluationDetails({ onNavigate }) {
    const params = new URLSearchParams(window.location.search);
    const evaluationId = params.get("evaluationId") || "";
    const runKind = params.get("runKind") || "workflow";
    const [details, setDetails] = useState(null);
    const [error, setError] = useState("");
    const [loading, setLoading] = useState(true);
    const [logs, setLogs] = useState({});
    const [expandedLogs, setExpandedLogs] = useState({});
    const [caseActions, setCaseActions] = useState({});
    const [caseActionErrors, setCaseActionErrors] = useState({});
    const [retryTokens, setRetryTokens] = useState({});
    const [requestedSection, setActiveSection] = useState("overview");
    const [caseStatusFilter, setCaseStatusFilter] = useState("all");
    const [showCaseHistory, setShowCaseHistory] = useState(false);
    const [casePage, setCasePage] = useState(1);
    const [preparedReview, setPreparedReview] = useState(null);
    const [reviewBusy, setReviewBusy] = useState(false);
    const [reviewError, setReviewError] = useState('');
    const [acknowledgeUnknown, setAcknowledgeUnknown] = useState(false);
    const [adminHandoff, setAdminHandoff] = useState(null);
    const [poolHandoff, setPoolHandoff] = useState(null);
    const mountedRef = useRef(true);
    const handoffVersionRef = useRef(0);
    const resetAdminHandoff = useCallback(() => {
        handoffVersionRef.current += 1;
        setAdminHandoff(null);
    }, []);
    useEffect(() => {
        mountedRef.current = true;
        return () => {
            mountedRef.current = false;
            handoffVersionRef.current += 1;
        };
    }, []);
    const { can } = useAuth();

    function buildDetailsPermissionPayload(handoffSeed = null, extra = {}) {
        const { includeExpectedDigest = false, ...restExtra } = extra;
        const activePlan = handoffSeed?.plan || preparedReview?.plan || null;
        const seedTargets = Array.isArray(handoffSeed?.targets) && handoffSeed.targets.length
            ? handoffSeed.targets.map((target) => ({
                ...target,
                ...(includeExpectedDigest && !target.alreadySufficient && (target.expected_digest || target.expectedDigest || target.bootstrapDigest)
                    ? { expectedDigest: target.expected_digest || target.expectedDigest || target.bootstrapDigest }
                    : {}),
            }))
            : null;
        return deploymentPermissionPayload({
            clusterId: handoffSeed?.clusterId || details?.workflow?.cluster_id || '',
            namespace: seedTargets?.length ? null : (handoffSeed?.namespace || activePlan?.cases?.[0]?.namespace || null),
            manifest: seedTargets?.length ? '' : (activePlan?.cases?.[0]?.manifest || ''),
            preparedPlanId: seedTargets?.length ? null : (activePlan?.id || null),
            ...(seedTargets ? { targets: seedTargets } : {}),
            ...restExtra,
        });
    }

    async function generateDetailsBootstrapScript(overrideArg = null, seed = null, expectedVersion = handoffVersionRef.current) {
        const current = seed || adminHandoff;
        const override = overrideArg || current?.subjectOverride || null;
        const validOverride = override?.name?.trim()
            ? {
                kind: override.kind || 'ServiceAccount',
                name: override.name.trim(),
                ...(override.kind === 'ServiceAccount' && override.namespace?.trim()
                    ? { namespace: override.namespace.trim() }
                    : {}),
            }
            : null;
        setAdminHandoff(prev => (prev ? { ...prev, generating: true, error: '', ...(validOverride ? { subjectOverride: validOverride } : {}) } : prev));
        try {
            const remediation = await generateDeploymentBootstrapScript(buildDetailsPermissionPayload(current, {
                subjectOverride: validOverride,
            }));
            if (!mountedRef.current || expectedVersion !== handoffVersionRef.current) return;
            setAdminHandoff(prev => (prev ? {
                ...prev,
                generating: false,
                verifyResult: null,
                script: remediation.script || '',
                filename: remediation.scriptFilename || remediation.filename || 'lens-deployment-bootstrap.sh',
                instructions: remediation.instructions || '',
                bootstrapDigest: remediation.bootstrapDigest || remediation.digest || null,
                namespace: remediation.namespace || prev.namespace,
                namespaces: Array.isArray(remediation.namespaces) && remediation.namespaces.length
                    ? remediation.namespaces
                    : prev.namespaces,
                targets: Array.isArray(prev.targets) && prev.targets.length
                    ? mergeBootstrapRemediationTargets(prev.targets, remediation.targets)
                    : (Array.isArray(remediation.targets) ? remediation.targets : prev.targets),
                identity: remediation.identity || prev.identity,
                warnings: Array.isArray(remediation.warnings) ? remediation.warnings : prev.warnings,
            } : prev));
        } catch (failure) {
            if (!mountedRef.current || expectedVersion !== handoffVersionRef.current) return;
            setAdminHandoff(prev => (prev ? { ...prev, generating: false, error: failure.message || 'Could not generate Orchestration administrator script.' } : prev));
        }
    }

    async function openDetailsAdminSetupFromError(failure, context = {}) {
        const version = context.handoffVersion ?? ++handoffVersionRef.current;
        if (!mountedRef.current || version !== handoffVersionRef.current) return null;
        const parsed = parseDeploymentAdminSetupError(failure);
        const fallbackNamespace = context.plan?.cases?.[0]?.namespace || preparedReview?.plan?.cases?.[0]?.namespace || '';
        const targets = Array.isArray(parsed?.targets) && parsed.targets.length
            ? parsed.targets
            : (Array.isArray(context.targets) && context.targets.length ? context.targets : null);
        const namespaces = Array.isArray(parsed?.namespaces) && parsed.namespaces.length
            ? parsed.namespaces
            : (targets?.length
                ? targets.map((item) => item?.namespace).filter(Boolean)
                : (parsed?.namespace ? [parsed.namespace] : (fallbackNamespace ? [fallbackNamespace] : [])));
        const seed = {
            mode: context.mode || (context.workflow || preparedReview?.workflow ? 'evaluation-confirm' : 'evaluation-retry'),
            workflow: context.workflow || preparedReview?.workflow || null,
            plan: context.plan || preparedReview?.plan || null,
            acknowledgeUnknown: context.acknowledgeUnknown ?? acknowledgeUnknown,
            clusterId: parsed?.clusterId || context.clusterId || context.workflow?.cluster_id || details?.workflow?.cluster_id || '',
            report: parsed?.report || {},
            verifyResult: null,
            namespace: parsed?.namespace || namespaces[0] || fallbackNamespace || '',
            namespaces,
            targets,
            identity: parsed?.identity || null,
            subjectOverride: context.subjectOverride !== undefined
                ? context.subjectOverride
                : (context.preserveOverride ? (adminHandoff?.subjectOverride || null) : null),
            script: parsed?.script || '',
            filename: parsed?.scriptFilename || 'lens-deployment-bootstrap.sh',
            instructions: parsed?.instructions || '',
            bootstrapDigest: parsed?.bootstrapDigest || null,
            warnings: Array.isArray(parsed?.warnings) ? parsed.warnings : [],
            generating: false,
            verifying: false,
            error: context.showFailureError ? (failure.message || parsed?.detail || '') : '',
        };
        setReviewError('');
        setAdminHandoff(seed);
        if (!seed.script && (seed.subjectOverride?.name || (!seed.identity?.overrideRequired && seed.identity?.kind !== 'unknown'))) {
            await generateDetailsBootstrapScript(seed.subjectOverride || null, seed, version);
        }
        return seed;
    }

    async function verifyDetailsBootstrapAndSubmit() {
        if (!adminHandoff || adminHandoff.verifying) return;
        const version = ++handoffVersionRef.current;
        const handoffSnapshot = adminHandoff;
        const override = handoffSnapshot.subjectOverride?.name?.trim()
            ? {
                kind: handoffSnapshot.subjectOverride.kind || 'ServiceAccount',
                name: handoffSnapshot.subjectOverride.name.trim(),
                ...(handoffSnapshot.subjectOverride.kind === 'ServiceAccount' && handoffSnapshot.subjectOverride.namespace?.trim()
                    ? { namespace: handoffSnapshot.subjectOverride.namespace.trim() }
                    : {}),
            }
            : null;
        setReviewBusy(true);
        setReviewError('');
        setError('');
        setAdminHandoff(prev => (prev ? { ...prev, verifying: true, error: '' } : prev));
        let verifyResult = null;
        try {
            const hasMultiTargets = Array.isArray(handoffSnapshot.targets) && handoffSnapshot.targets.length > 0;
            verifyResult = await verifyDeploymentBootstrap(buildDetailsPermissionPayload(handoffSnapshot, {
                ...(hasMultiTargets ? { includeExpectedDigest: true } : {
                    ...(handoffSnapshot.namespace ? { namespace: handoffSnapshot.namespace } : {}),
                    expectedDigest: handoffSnapshot.bootstrapDigest || undefined,
                }),
                subjectOverride: override,
            }));
            if (!mountedRef.current || version !== handoffVersionRef.current) return;
            if (verifyResult?.verified) {
                setAdminHandoff(null);
                const verifiedTargetNamespaces = verifiedTargetNamespacesMap(verifyResult, handoffSnapshot.targets);
                if (handoffSnapshot.mode === 'evaluation-retry') {
                    const workflow = await retryEvaluationWorkflow(evaluationId, verifiedTargetNamespaces);
                    if (!mountedRef.current || version !== handoffVersionRef.current) return;
                    if (workflow?.status === 'awaiting_review') {
                        setAcknowledgeUnknown(false);
                        setReviewError('');
                        setPreparedReview(evaluationPlanReview(workflow));
                    }
                    await loadDetails();
                    return;
                }
                const activeWorkflow = preparedReview?.workflow || handoffSnapshot.workflow;
                if (!activeWorkflow) throw new Error('Evaluation review session is no longer active.');
                await confirmEvaluationPlans(activeWorkflow, handoffSnapshot.acknowledgeUnknown ?? acknowledgeUnknown, verifiedTargetNamespaces);
                if (!mountedRef.current || version !== handoffVersionRef.current) return;
                setPreparedReview(null);
                await loadDetails();
                return;
            }
            setAdminHandoff(prev => (prev ? {
                ...prev,
                verifying: false,
                verifyResult,
                namespace: verifyResult?.namespace || prev.namespace,
                namespaces: Array.isArray(verifyResult?.namespaces) && verifyResult.namespaces.length
                    ? verifyResult.namespaces
                    : prev.namespaces,
                identity: verifyResult?.identity || prev.identity,
                warnings: Array.isArray(verifyResult?.warnings) ? verifyResult.warnings : prev.warnings,
                error: verifyResult?.message || 'Orchestration administrator namespace setup is not yet verified. Run the script and try again.',
            } : prev));
        } catch (nextError) {
            if (!mountedRef.current || version !== handoffVersionRef.current) return;
            if (isDeploymentAdminSetupError(nextError)) {
                await openDetailsAdminSetupFromError(nextError, {
                    ...handoffSnapshot,
                    handoffVersion: version,
                    subjectOverride: handoffSnapshot.subjectOverride || null,
                    preserveOverride: true,
                    showFailureError: true,
                });
                return;
            }
            if (verifyResult?.verified) {
                setAdminHandoff(null);
                if (handoffSnapshot.mode === 'evaluation-retry' || !preparedReview?.plan) {
                    setError(nextError.message);
                } else {
                    setReviewError(nextError.message);
                }
                return;
            }
            setAdminHandoff(prev => (prev ? { ...prev, verifying: false, error: nextError.message || 'Verification failed.' } : prev));
        } finally {
            if (mountedRef.current) setReviewBusy(false);
        }
    }

    async function confirmReview() {
        if (reviewBusy || !preparedReview?.workflow) return;
        const version = ++handoffVersionRef.current;
        setReviewBusy(true);
        setReviewError('');
        try {
            await confirmEvaluationPlans(preparedReview.workflow, acknowledgeUnknown);
            if (!mountedRef.current || version !== handoffVersionRef.current) return;
            setPreparedReview(null);
            setAdminHandoff(null);
            await loadDetails();
        } catch (failure) {
            if (!mountedRef.current || version !== handoffVersionRef.current) return;
            if (isNamespacePoolExhaustedError(failure)) {
                setPoolHandoff({ ...namespacePoolHandoff(failure), retry: 'confirm' });
                return;
            }
            if (isDeploymentAdminSetupError(failure)) {
                await openDetailsAdminSetupFromError(failure, {
                    mode: 'evaluation-confirm',
                    handoffVersion: version,
                    workflow: preparedReview.workflow,
                    plan: preparedReview.plan,
                    acknowledgeUnknown,
                });
                return;
            }
            setReviewError(failure.message);
        } finally {
            if (mountedRef.current) setReviewBusy(false);
        }
    }

    const refreshDeployments = useCallback(async (currentDetails) => {
        const refreshes = deploymentCases(currentDetails)
            .filter((item) => item.deploymentOwned && item.deploymentRunId && item.execution_id && !terminalStatuses.has(item.evaluationCase?.status))
            .map((item) => api(
                `/api/v1/deployments/runs/${encodeURIComponent(item.deploymentRunId)}/cases/${encodeURIComponent(item.id)}/refresh`,
                { method: "POST" },
            ));
        await Promise.allSettled(refreshes);
    }, []);

    const loadDetails = useCallback(async ({ refreshDeployments: shouldRefreshDeployments = false, quiet = false } = {}) => {
        if (!evaluationId) {
            setError("An evaluation ID is required.");
            setLoading(false);
            return;
        }
        if (!quiet) setLoading(true);
        try {
            let nextDetails = runKind === "benchmark"
                ? await api(`/api/v1/evaluate/runs/${encodeURIComponent(evaluationId)}`).then(benchmarkDetails)
                : await api(`/api/v1/evaluate/workflow-runs/${encodeURIComponent(evaluationId)}/details`);
            if (shouldRefreshDeployments) {
                await refreshDeployments(nextDetails);
                nextDetails = runKind === "benchmark"
                    ? await api(`/api/v1/evaluate/runs/${encodeURIComponent(evaluationId)}`).then(benchmarkDetails)
                    : await api(`/api/v1/evaluate/workflow-runs/${encodeURIComponent(evaluationId)}/details`);
            }
            setDetails(nextDetails);
            setError("");
        } catch (nextError) {
            setError(nextError.message);
        } finally {
            setLoading(false);
        }
    }, [evaluationId, runKind, refreshDeployments]);

    useEffect(() => { loadDetails(); }, [loadDetails]);
    const workflowStatus = details?.workflow.status;
    const standalone = runKind === "benchmark";

    usePolling(() => loadDetails({ quiet: true }), {
        enabled: Boolean(workflowStatus) && !terminalStatuses.has(workflowStatus),
    });

    const loadLogs = async (item) => {
        if (!item.deploymentRunId || !item.execution_id) return;
        const key = `${item.deploymentRunId}:${item.id}`;
        try {
            setLogs((current) => ({ ...current, [key]: { loading: true } }));
            const payload = await api(`/api/v1/deployments/runs/${encodeURIComponent(item.deploymentRunId)}/cases/${encodeURIComponent(item.id)}/logs`);
            setLogs((current) => ({ ...current, [key]: payload }));
        } catch (nextError) {
            setLogs((current) => ({ ...current, [key]: { error: nextError.message } }));
        }
    };

    const cases = useMemo(() => details ? deploymentCases(details) : [], [details]);
    const hasLiveDeployment = liveDeployments(cases).some(item => item.liveAvailable);
    const hasMonitoring = hasLiveDeployment || historicalFlows(details).length > 0;
    const activeSection = requestedSection === "live" && !hasMonitoring ? "overview" : requestedSection;
    const benchmarks = useMemo(() => details ? extractBenchmarks(details) : [], [details]);
    const guideType = useMemo(() => resolveGuideType(details), [details]);
    const sliceGroups = useMemo(() => sliceOptimizationGroups(details?.cases || []), [details]);
    const openSliceConfiguration = (row) => {
        const runtime = details.cases.find((entry) => entry.case.id === row.caseId)?.case.deployment_configuration?.content?.runtime || {};
        storeEvaluationIntent({
            entrySource: 'model-market',
            operation: 'create-evaluation',
            initial_step: 'configurations',
            initial_artifact_id: row.artifactId,
            return_target: 'optimization-evaluate',
            cluster_id: details.workflow.cluster_id,
            workloads: [{ model: row.model, guide: row.guide }],
            runtime: {
                model_server: runtime.modelServer || 'vllm',
                model_source: runtime.storageVolumeId ? 'auto-cache' : 'huggingface',
                storage_volume_id: runtime.storageVolumeId || '',
            },
        });
        onNavigate('optimization-evaluate-new');
    };
    const guideProfile = useMemo(() => guideResultProfile(guideType), [guideType]);
    const caseSummary = useMemo(() => ({
        failed: cases.filter((item) => ["failed", "cancelled"].includes(item.status)).length,
        active: cases.filter((item) => ["queued", "rendering", "deploying", "running", "benchmarking"].includes(item.status)).length,
        ready: cases.filter((item) => ["ready", "succeeded"].includes(item.status)).length,
    }), [cases]);
    const visibleCases = useMemo(() => {
        const latestAttempts = new Map();
        cases.forEach((item) => {
            const family = `${item.deploymentRunId}:${item.parent_case_id || item.id}`;
            const current = latestAttempts.get(family);
            if (!current || (item.attempt || 0) >= (current.attempt || 0)) latestAttempts.set(family, item);
        });
        const source = showCaseHistory ? cases : [...latestAttempts.values()];
        return source.filter((item) => {
            if (caseStatusFilter === "failed") return ["failed", "cancelled"].includes(item.status);
            if (caseStatusFilter === "active") return ["queued", "rendering", "deploying", "running", "benchmarking"].includes(item.status);
            if (caseStatusFilter === "ready") return ["ready", "succeeded"].includes(item.status);
            return true;
        });
    }, [cases, caseStatusFilter, showCaseHistory]);
    const casePageSize = 6;
    const casePageCount = Math.max(1, Math.ceil(visibleCases.length / casePageSize));
    const pagedCases = visibleCases.slice((casePage - 1) * casePageSize, casePage * casePageSize);
    useEffect(() => { setCasePage(1); }, [caseStatusFilter, showCaseHistory]);
    useEffect(() => { if (casePage > casePageCount) setCasePage(casePageCount); }, [casePage, casePageCount]);
    const sendToSimulate = () => {
        if (!benchmarks.length) return;
        sessionStorage.setItem("prism_simulate_benchmarks", JSON.stringify(benchmarks));
        onNavigate("optimization-simulate");
    };
    const downloadReport = () => {
        if (!details) return;
        const markdown = buildResultReport(details, guideType);
        downloadBlob(new Blob([markdown], { type: "text/markdown;charset=utf-8" }), evaluationReportFilename(details));
    };
    const downloadHtmlReport = () => {
        if (!details) return;
        const html = buildHtmlResultReport(details, guideType);
        const filename = evaluationReportFilename(details).replace(/\.md$/i, "") + ".html";
        downloadBlob(new Blob([html], { type: "text/html;charset=utf-8" }), filename);
    };
    const cloneEvaluation = () => {
        if (!details) return;
        const entries = Array.isArray(details.cases) ? details.cases : [];
        const candidateEntries = entries.filter((e) => (e.case || e).kind !== "baseline");
        const firstCase = (candidateEntries[0] || entries[0])?.case || details.evaluation || details.workflow || {};
        const artifactIds = [...new Set(candidateEntries.map((e) => (e.case || e).configuration_artifact_id).filter(Boolean))];
        const config = firstCase.configuration || firstCase.deployment_configuration?.content || {};
        const runtime = config.runtime || {};
        const model = typeof config.model === "string" ? config.model : (config.model?.name || details.workflow?.model || "");
        storeEvaluationIntent({
            entrySource: "evaluation-setup",
            operation: "create-evaluation",
            initial_step: artifactIds.length ? "configurations" : undefined,
            return_target: "optimization-evaluate-new",
            name: `${details.workflow?.name || "Evaluation"} (copy)`,
            cluster_id: details.workflow?.cluster_id || "",
            selected_artifact_ids: artifactIds,
            workloads: [{ guide: config.guide || firstCase.deployment_configuration?.provider_ref || guideType, model }],
            runtime: {
                model_server: runtime.modelServer || "vllm",
                storage_volume_id: runtime.storageVolumeId || "",
                image: runtime.image || "",
            },
            cloned_benchmark: firstCase.benchmark || details.workflow?.benchmark || null,
            cloned_sla_targets: firstCase.sla_targets || details.evaluation?.sla_targets || null,
        });
        onNavigate("optimization-evaluate-new");
    };
    const toggleLogs = (item) => {
        const key = `${item.deploymentRunId}:${item.id}`;
        setExpandedLogs((current) => ({ ...current, [key]: !current[key] }));
        if (!logs[key]) loadLogs(item);
    };

    const runCaseAction = async (item, action) => {
        if (action === "cancel") {
            const key = `${item.deploymentRunId}:${item.id}`;
            setCaseActions(current => ({ ...current, [key]: action }));
            setCaseActionErrors(current => ({ ...current, [key]: "" }));
            try {
                const endpoint = standalone
                    ? `/api/v1/evaluate/runs/${encodeURIComponent(evaluationId)}/cancel`
                    : details.cases
                    ? `/api/v1/evaluate/workflow-runs/${encodeURIComponent(evaluationId)}/cases/${encodeURIComponent(item.evaluationCase.id)}/cancel`
                    : details.workflow.deployment_ownership === 'existing-endpoint'
                        ? `/api/v1/evaluate/runs/${encodeURIComponent(details.evaluation?.id || evaluationId)}/cancel`
                        : `/api/v1/evaluate/workflow-runs/${encodeURIComponent(evaluationId)}/cancel`;
                await api(endpoint, { method: 'POST' });
            } catch (error) {
                setCaseActionErrors(current => ({ ...current, [key]: error.message }));
            } finally {
                await loadDetails();
                setCaseActions(current => ({ ...current, [key]: "" }));
            }
            return;
        }
        if (!item.deploymentRunId || !item.deploymentOwned) return;
        if (action === "delete" && !await confirmDelete(deploymentDeleteConfirmation(item))) return;
        const key = `${item.deploymentRunId}:${item.id}`;
        setCaseActions((current) => ({ ...current, [key]: action }));
        setCaseActionErrors((current) => ({ ...current, [key]: "" }));
        try {
            if (action === 'restart' && (item.evaluationCase?.prepared_plan_id || item.evaluationCase?.cleanup_status === 'pending_admin_cleanup')) {
                const workflow = await retryEvaluationWorkflow(evaluationId);
                if (workflow?.status === 'awaiting_review') {
                    setAcknowledgeUnknown(false);
                    setReviewError('');
                    setPreparedReview(evaluationPlanReview(workflow));
                }
                await loadDetails();
                return;
            }
            const clusterSessionId = sessionStorage.getItem("prism_cluster_session_id");
            if (clusterSessionId) {
                await api(`/api/v1/deployments/runs/${encodeURIComponent(item.deploymentRunId)}/cluster-session`, {
                    method: "POST",
                    body: JSON.stringify({ cluster_session_id: clusterSessionId }),
                });
            }
            const endpoint = `/api/v1/deployments/runs/${encodeURIComponent(item.deploymentRunId)}/cases/${encodeURIComponent(item.id)}/${action === "delete" ? "clean" : action}`;
            const modelToken = action === "restart" ? (retryTokens[key] || "").trim() : "";
            await api(endpoint, {
                method: "POST",
                body: action === "delete"
                    ? JSON.stringify({ preserve_rendered_overlay: false })
                    : action === "restart" ? JSON.stringify({ model_token: modelToken || null }) : undefined,
            });
            if (modelToken) setRetryTokens((current) => ({ ...current, [key]: "" }));
            await loadDetails();
        } catch (nextError) {
            if (action === 'restart' && isNamespacePoolExhaustedError(nextError)) {
                setPoolHandoff({ ...namespacePoolHandoff(nextError), retry: 'retry' });
                return;
            }
            if (action === 'restart' && isDeploymentAdminSetupError(nextError)) {
                await openDetailsAdminSetupFromError(nextError, {
                    mode: 'evaluation-retry',
                    handoffVersion: ++handoffVersionRef.current,
                });
                return;
            }
            setCaseActionErrors((current) => ({ ...current, [key]: nextError.message }));
        } finally {
            setCaseActions((current) => ({ ...current, [key]: "" }));
        }
    };
    const handoffNamespaceBadge = formatHandoffNamespace(adminHandoff);
    const workflowPoolExhausted = details?.workflow?.pool_exhausted
        || (details?.cases || []).find((item) => item?.case?.pool_exhausted)?.case?.pool_exhausted;
    const openWorkflowPoolHandoff = () => setPoolHandoff({
        ...namespacePoolHandoff(workflowPoolExhausted),
        clusterId: details?.workflow?.cluster_id || '',
        retry: 'retry',
    });
    const workflowAdminHandoff = details?.workflow?.admin_handoff
        || (details?.cases || []).find((item) => item?.case?.admin_handoff)?.case?.admin_handoff;
    const openWorkflowAdminHandoff = () => openDetailsAdminSetupFromError(
        {
            status: 403,
            code: 'deployment_admin_setup_required',
            body: workflowAdminHandoff,
            message: workflowAdminHandoff?.detail || '',
        },
        { mode: 'evaluation-retry', handoffVersion: ++handoffVersionRef.current },
    );
    return <section className="evaluation-details-page mx-auto flex w-full min-w-0 max-w-[1560px] flex-col gap-4 px-4 py-6 text-theme-text sm:px-6 lg:px-12 lg:py-10">
        <PageHeading title={details?.workflow.name || details?.workflow.id || evaluationId || "Benchmark details"} subtitle="Benchmark" />
        <DeploymentPlanReview
            preparedReview={preparedReview}
            busy={reviewBusy}
            error={reviewError}
            acknowledgeUnknown={acknowledgeUnknown}
            setAcknowledgeUnknown={setAcknowledgeUnknown}
            onClose={() => { setPreparedReview(null); resetAdminHandoff(); }}
            onConfirm={confirmReview}
            adminHandoff={adminHandoff}
            handoffNamespace={handoffNamespaceBadge}
            handoffActionLabel="Re-check & Start Evaluation"
            onVerifyBootstrap={verifyDetailsBootstrapAndSubmit}
            onRegenerateBootstrap={(overrideArg) => generateDetailsBootstrapScript(overrideArg)}
            onSubjectOverrideChange={(next) => setAdminHandoff(prev => (prev ? { ...prev, subjectOverride: next } : prev))}
            onDismissAdminHandoff={resetAdminHandoff}
        />
        {poolHandoff && (
            <NamespacePoolHandoff
                clusterId={poolHandoff.clusterId || details?.workflow?.cluster_id || ''}
                handoff={poolHandoff}
                onHandoffChange={setPoolHandoff}
                busy={reviewBusy}
                actionLabel={
                    poolHandoff.retry === 'confirm'
                        ? 'Verify pool & start evaluation'
                        : poolHandoff.retry === 'retry'
                            ? 'Verify pool & retry evaluation'
                            : 'Verify pool'
                }
                onDismiss={() => setPoolHandoff(null)}
                onVerified={async () => {
                    const retry = poolHandoff.retry;
                    setPoolHandoff(null);
                    if (retry === 'confirm' && preparedReview?.workflow) {
                        await confirmReview();
                    } else if (retry === 'retry') {
                        try {
                            const workflow = await retryEvaluationWorkflow(evaluationId);
                            if (!mountedRef.current) return;
                            if (workflow?.status === 'awaiting_review') {
                                setAcknowledgeUnknown(false);
                                setReviewError('');
                                setPreparedReview(evaluationPlanReview(workflow));
                            }
                            await loadDetails();
                        } catch (failure) {
                            if (!mountedRef.current) return;
                            if (isNamespacePoolExhaustedError(failure)) {
                                setPoolHandoff({ ...namespacePoolHandoff(failure), retry: 'retry' });
                            } else if (isDeploymentAdminSetupError(failure)) {
                                await openDetailsAdminSetupFromError(failure, {
                                    mode: 'evaluation-retry',
                                    handoffVersion: ++handoffVersionRef.current,
                                });
                            } else {
                                setError(failure.message);
                            }
                        }
                    } else {
                        await loadDetails();
                    }
                }}
            />
        )}
        {!preparedReview?.plan && adminHandoff && (
            <DeploymentPermissionHandoff
                mode="bootstrap"
                report={adminHandoff.report}
                handoff={adminHandoff.verifyResult}
                namespace={handoffNamespaceBadge}
                script={adminHandoff.script}
                filename={adminHandoff.filename}
                instructions={adminHandoff.instructions}
                warnings={adminHandoff.warnings}
                error={adminHandoff.error}
                busy={reviewBusy}
                verifying={Boolean(adminHandoff.verifying)}
                generating={Boolean(adminHandoff.generating)}
                identity={adminHandoff.identity}
                subjectOverride={adminHandoff.subjectOverride}
                onSubjectOverrideChange={(next) => setAdminHandoff(prev => (prev ? { ...prev, subjectOverride: next } : prev))}
                onGenerateScript={(overrideArg) => generateDetailsBootstrapScript(overrideArg)}
                onPrimaryAction={verifyDetailsBootstrapAndSubmit}
                primaryActionLabel="Re-check & Retry Evaluation"
                onDismiss={resetAdminHandoff}
            />
        )}
        {details?.workflow.status === 'awaiting_review' && can('evaluate:workflow:create') && <div className="flex gap-2"><Button onClick={() => { setAcknowledgeUnknown(false); setReviewError(''); resetAdminHandoff(); setPreparedReview(evaluationPlanReview(details.workflow)); }}><FileText className="h-4 w-4" />Review deployment plans</Button></div>}
        <Panel padding="none" className="rounded-b-none border-b-0 shadow-none">
        <header className="grid gap-4 border-b border-theme-border p-4 lg:grid-cols-[minmax(0,1fr)_auto] lg:items-start">
            <div className="flex min-w-0 flex-1 items-start gap-3">
                <button title="Back to evaluations" onClick={() => onNavigate("optimization-evaluate")} className="inline-flex h-9 w-9 items-center justify-center rounded-lg border border-theme-border bg-theme-bg text-theme-text hover:border-sky-500 hover:text-sky-600 dark:hover:text-cyan-200"><ArrowLeft className="h-4 w-4" /></button>
                <div className="min-w-0">{details && <><div className="flex flex-wrap items-center gap-3 text-xs"><span data-status={details.workflow.status} className={`evaluation-status-label rounded-full border px-2.5 py-1 ${evaluationStatusTone(details.workflow.status)}`}>{details.workflow.status}</span><span className="text-theme-muted">{details.cases?.length ?? cases.length} cases</span><span className="text-theme-muted">{guideProfile.label}</span></div><dl className="mt-3 flex flex-wrap gap-x-5 gap-y-1 text-[11px] text-theme-muted"><div className="flex min-w-0 gap-2"><dt>Task ID</dt><dd className="break-all font-mono text-theme-text">{details.workflow.id}</dd></div><div className="flex gap-2"><dt>Created</dt><dd className="text-theme-text">{details.workflow.created_at || '—'}</dd></div></dl></>}</div>
            </div>
            <div className="flex flex-wrap items-center gap-2">
                <button title="Clone this evaluation into the wizard" disabled={!details} onClick={cloneEvaluation} className="details-header-action inline-flex h-9 items-center gap-2 rounded-lg border border-theme-border bg-theme-bg px-3 text-xs font-semibold text-theme-text hover:border-sky-500 hover:text-sky-600 dark:hover:text-cyan-200 disabled:opacity-40"><Copy className="h-4 w-4" /> Clone</button>
                <button title="Download self-contained HTML report" disabled={!details} onClick={downloadHtmlReport} className="details-header-action inline-flex h-9 items-center gap-2 rounded-lg border border-violet-500/40 bg-violet-500/10 px-3 text-xs font-semibold text-violet-700 dark:text-violet-200 hover:border-violet-400 disabled:opacity-40"><FileText className="h-4 w-4" /> HTML Report</button>
                <button title="Download the complete benchmark report" disabled={!details} onClick={downloadReport} className="details-header-action inline-flex h-9 items-center gap-2 rounded-lg border border-sky-500/40 bg-sky-500/10 px-3 text-xs font-semibold text-sky-700 dark:text-cyan-100 hover:border-sky-400 disabled:opacity-40"><Download className="h-4 w-4" /> Download Report</button>
                <button title="Send benchmark results to Simulate & TCO" disabled={!benchmarks.length} onClick={sendToSimulate} className="details-header-action inline-flex h-9 items-center gap-2 rounded-lg border border-emerald-500/40 bg-emerald-500/10 px-3 text-xs font-semibold text-emerald-700 dark:text-emerald-200 hover:border-emerald-400 disabled:opacity-40"><Send className="h-4 w-4" /> Send to Simulate &amp; TCO</button>
                <button title="Refresh deployment status and details" onClick={() => loadDetails({ refreshDeployments: true })} className="inline-flex h-9 w-9 items-center justify-center rounded-lg border border-theme-border bg-theme-bg text-theme-text hover:border-sky-500 hover:text-sky-600 dark:hover:text-cyan-200"><RefreshCw className={`h-4 w-4 ${loading ? "animate-pulse" : ""}`} /></button>
            </div>
        </header>
        {details?.workflow?.endpoint_used && <div className="border-b border-theme-border p-4 text-[10px] text-theme-muted">
            <div className="flex flex-wrap items-center justify-between gap-2"><span className="font-semibold uppercase tracking-wider text-sky-600 dark:text-cyan-300">Actual benchmark target</span><span>{details.workflow.endpoint_preflight?.status === "reachable" ? `Reachable (HTTP ${details.workflow.endpoint_preflight.http_status})` : "Target recorded by benchmark runner"}</span></div>
            <p className="mt-1 break-all font-mono text-theme-text">{details.workflow.endpoint_used}</p>
            {details.workflow.workload_summary && <p className="mt-2">{details.workflow.workload_summary.matrix_points || 0} matrix points · {(details.workflow.workload_summary.concurrency_stages || []).length} concurrency stages · {details.workflow.workload_summary.parallelism ?? 1} worker(s) · timeout {details.workflow.workload_summary.wait_timeout_seconds ?? "—"}s</p>}
        </div>}
        {details?.workflow && <div className="grid gap-3 p-4 text-[10px] text-theme-muted sm:grid-cols-2 lg:grid-cols-4">
            <div><span className="block uppercase tracking-wider text-theme-muted">Phase</span><b className="mt-1 block text-sm text-sky-600 dark:text-cyan-200">{details.workflow.phase || details.workflow.status || "—"}</b></div>
            <div title={details.workflow.phase_started_at || details.workflow.started_at || ""}><span className="block uppercase tracking-wider text-theme-muted">Started</span><b className="mt-1 block truncate text-theme-text">{details.workflow.phase_started_at || details.workflow.started_at || "—"}</b></div>
            <div title="Heartbeat shows runner liveness; it does not represent request progress"><span className="block uppercase tracking-wider text-theme-muted">Runner heartbeat</span><b className="mt-1 block truncate text-theme-text">{details.workflow.heartbeat_at || "—"}</b></div>
            <div title={details.workflow.last_log_at || ""}><span className="block uppercase tracking-wider text-theme-muted">Last output</span><b className="mt-1 block truncate text-theme-text">{details.workflow.last_log_at || "—"}</b></div>
        </div>}
        {details && <div className="flex flex-wrap items-center gap-2 border-t border-theme-border p-4 empty:hidden">{(details.cases ? details.cases.map(entry => entry.evaluation).filter(Boolean) : [details.evaluation || details.workflow]).map(run => <BenchmarkTiming key={run.id} run={run} compact />)}</div>}
        </Panel>
        <nav aria-label="Benchmark detail sections" className="sticky top-0 z-30 -mt-4 flex gap-1 overflow-x-auto rounded-b-xl border border-theme-border bg-theme-card p-1">{[
            ["overview", "Benchmark results", <Gauge key="overview-icon" className="h-3.5 w-3.5" />],
            ["requests", "Requests", <BarChart3 key="requests-icon" className="h-3.5 w-3.5" />],
            ["bottlenecks", "Bottlenecks & AI", <Sparkles key="bottlenecks-icon" className="h-3.5 w-3.5" />],
            ["compare", "Compare", <Gauge key="compare-icon" className="h-3.5 w-3.5" />],
            ["slices", "Slice optimization", <Layers key="slices-icon" className="h-3.5 w-3.5" />],
            ["live", hasLiveDeployment ? "Live monitoring" : "Recorded monitoring", <Activity key="live-icon" className="h-3.5 w-3.5" />],
            ["resources", "Resources", <Cpu key="resources-icon" className="h-3.5 w-3.5" />],
            ["config", "Run snapshot", <FileCode2 key="config-icon" className="h-3.5 w-3.5" />],
            ["logs", "Benchmark logs", <Terminal key="logs-icon" className="h-3.5 w-3.5" />],
            ["deployments", "Deployments", <Server key="deployments-icon" className="h-3.5 w-3.5" />],
        ].filter(([key]) => (key !== "live" || hasMonitoring) && (key !== "slices" || sliceGroups.length > 0)).map(([key, label, icon]) => <button key={key} aria-current={activeSection === key ? "page" : undefined} onClick={() => setActiveSection(key)} className={cn("inline-flex h-9 min-w-max items-center gap-2 rounded-lg px-3 text-[11px] font-semibold transition", activeSection === key ? "bg-sky-500/15 text-sky-600 dark:text-cyan-300 shadow-[inset_0_0_0_1px_rgba(14,165,233,.3)]" : "text-theme-muted hover:bg-theme-bg hover:text-theme-text")}>{icon}{label}</button>)}</nav>
        {error && <div className="flex gap-2 border border-red-500/30 bg-red-500/10 p-3 text-sm text-red-200"><AlertTriangle className="h-4 w-4" />{error}</div>}
        {loading && !details ? <p className="text-sm text-slate-500">Loading evaluation details...</p> : details && <>

            {details.workflow.cancellation_error && <div role="alert" className="border border-amber-500/30 p-3 text-sm text-amber-200">{details.workflow.cancellation_error}</div>}
            {details.workflow.error && <div role="alert" className="border border-red-500/30 bg-red-500/10 p-3 text-sm text-red-200">{details.workflow.error}</div>}
            {workflowPoolExhausted && <div role="alert" className="flex items-start gap-3 border border-amber-500/30 bg-amber-500/10 p-3 text-sm text-amber-100">
                <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0" />
                <div className="min-w-0 flex-1">
                    <p className="font-semibold">Deployment namespace pool needs expansion</p>
                    <p className="mt-1 break-words text-xs leading-6">{workflowPoolExhausted.detail || 'An Orchestration administrator must run the pool expansion script before this evaluation can continue.'}</p>
                    <Button variant="secondary" size="sm" className="mt-3" onClick={openWorkflowPoolHandoff}>Review pool expansion script</Button>
                </div>
            </div>}
            {workflowAdminHandoff && <div role="alert" className="flex items-start gap-3 border border-amber-500/30 bg-amber-500/10 p-3 text-sm text-amber-100">
                <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0" />
                <div className="min-w-0 flex-1">
                    <p className="font-semibold">Deployment namespace setup needs an administrator</p>
                    <p className="mt-1 break-words text-xs leading-6">{workflowAdminHandoff.detail || 'An Orchestration administrator must bootstrap the deployment namespace before this evaluation can continue.'}</p>
                    <Button variant="secondary" size="sm" className="mt-3" onClick={openWorkflowAdminHandoff}>Review administrator handoff</Button>
                </div>
            </div>}
            {activeSection === "logs" && <div className="space-y-3">
            {(standalone ? [details.workflow] : (details.cases || []).map(entry => entry.evaluation).filter(Boolean)).map(run => <section key={run.id} aria-label="Benchmark pod diagnostics">
                {!error && !details.workflow.error && (run.error || run.harness_warning) && <div role="alert" className="border border-red-500/30 bg-red-500/10 p-3 text-sm text-red-200">{run.error || run.harness_warning}</div>}
                <div className="my-3 space-y-3 text-xs text-slate-400">
                    {run.harness_logs && <DiagnosticBlock title="Harness pod logs" value={run.harness_logs} />}
                    <DiagnosticBlock title="Benchmark output" value={run.stdout || 'No runner output received yet.'} />
                    {run.stderr && <DiagnosticBlock title="Benchmark diagnostics" value={run.stderr} />}
                </div>
            </section>)}
            </div>}
            <div hidden={["deployments", "live", "logs", "slices"].includes(activeSection)}><GuideResultExplorer key={evaluationId} details={details} guideType={guideType} view={["deployments", "live", "logs", "slices"].includes(activeSection) ? "overview" : activeSection} onViewChange={setActiveSection} /></div>
            {activeSection === "slices" && <SliceOptimizationResults groups={sliceGroups} canDeploy={can("deployment:run:create")} onUseConfiguration={openSliceConfiguration} />}
            {activeSection === "deployments" && <section className="min-w-0 space-y-4">
                {(details.cases || []).filter(entry => entry.case.runtime_verification).map(entry => <section key={entry.case.id} aria-label={`Verification for ${entry.case.id}`}>
                    <h2 className="break-all text-sm font-semibold text-theme-text">{entry.case.configuration?.display_name || entry.case.id}</h2>
                    <RuntimeVerificationResults report={entry.case.runtime_verification} />
                </section>)}
                <div className="rounded-2xl border border-theme-border bg-theme-card p-4 shadow-sm"><div className="flex flex-col gap-4 xl:flex-row xl:items-center xl:justify-between"><div><h2 className="flex items-center gap-2 text-sm font-semibold text-theme-text"><Server className="h-4 w-4 text-emerald-500 dark:text-emerald-300" />Deployment cases</h2><p className="mt-1 text-[10px] text-theme-muted">Latest attempts · Open a case’s logs to inspect deployment progress.</p></div><div className="flex flex-wrap items-center gap-2">{[["all", "All", cases.length, "text-theme-text"], ["failed", "Failed", caseSummary.failed, "text-rose-600 dark:text-red-300"], ["active", "Active", caseSummary.active, "text-sky-600 dark:text-cyan-300"], ["ready", "Ready", caseSummary.ready, "text-emerald-600 dark:text-emerald-300"]].map(([key, label, count, color]) => <button key={key} onClick={() => setCaseStatusFilter(key)} className={`case-filter-chip inline-flex h-8 items-center gap-2 rounded-lg border px-3 text-[10px] font-semibold transition ${caseStatusFilter === key ? 'case-filter-chip-active border-sky-500/40 bg-sky-500/10' : 'border-theme-border bg-theme-bg hover:border-sky-500/30'} ${color}`}>{label}<span className="rounded bg-theme-card px-1.5 py-0.5">{count}</span></button>)}<button title={showCaseHistory ? "Hide older retry attempts and keep only the latest attempt" : "Include older retry attempts for each deployment case"} onClick={() => setShowCaseHistory((current) => !current)} className={`h-8 rounded-lg border px-3 text-[10px] ${showCaseHistory ? "border-violet-500/40 bg-violet-500/10 text-violet-700 dark:text-violet-200" : "border-theme-border bg-theme-bg text-theme-muted"}`}>{showCaseHistory ? "Hide history" : "Retry history"}</button></div></div></div>
                {visibleCases.length ? pagedCases.map((item) => {
                    const key = `${item.deploymentRunId}:${item.id}`;
                    const diagnostics = item.diagnostics?.value || {};
                    const snapshot = diagnostics.snapshot || diagnostics;
                    const log = logs[key];
                    const readiness = diagnostics.readiness || diagnostics.reasons || diagnostics.reason;
                    const logsExpanded = expandedLogs[key];
                    const actionInProgress = caseActions[key];
                    const actionError = caseActionErrors[key];
                    const hasQueuedRetry = cases.some((candidate) => candidate.deploymentRunId === item.deploymentRunId
                        && (candidate.parent_case_id || candidate.id) === (item.parent_case_id || item.id)
                        && candidate.attempt > item.attempt
                        && ["queued", "rendering", "deploying"].includes(candidate.status));
                    const isFailed = ["failed", "cancelled"].includes(item.status);
                    return <article key={key} className={`relative overflow-hidden rounded-xl border p-4 shadow-lg ${isFailed ? "border-red-500/45 bg-gradient-to-r from-red-950/35 via-[#0b0d15] to-[#0b0d15] shadow-red-950/20" : "border-slate-800 bg-[#090e18]"}`}>
                        {isFailed && <span className="absolute inset-y-0 left-0 w-1 bg-red-500" />}
                        <div className="flex flex-wrap items-center gap-2">{isFailed && <span className="flex h-7 w-7 items-center justify-center rounded-lg bg-red-500/15 text-red-300"><AlertTriangle className="h-4 w-4" /></span>}<b className="min-w-0 flex-1 truncate text-sm">{item.guide || item.id}</b>{Number.isInteger(item.attempt) && <span className="rounded border border-slate-600 bg-slate-900 px-2 py-0.5 text-[10px] text-slate-300">Attempt {item.attempt}</span>}<span className="text-xs text-slate-400">Benchmark: {item.evaluationCase?.status} · {item.deploymentOwned ? "Evaluation-created service" : "Existing endpoint · service retained"}</span>{item.usedByEvaluation && <span className="rounded border border-cyan-500/40 bg-cyan-500/10 px-2 py-0.5 text-[10px] text-cyan-200">Used by this evaluation</span>}<span data-status={item.status} className={`evaluation-status-label rounded border px-2 py-0.5 text-[10px] font-bold uppercase tracking-wide ${evaluationStatusTone(item.status)}`}>{item.status}</span>{item.deploymentStatus && item.deploymentStatus !== item.status && <span className="rounded border border-slate-700 px-2 py-0.5 text-[10px] text-slate-400">Lifecycle {item.deploymentStatus}</span>}</div>
                        <div className="mt-3 grid gap-3 text-xs text-slate-400 md:grid-cols-3"><div><span className="text-slate-600">Namespace</span><p className="mt-1 break-all font-mono text-slate-300">{item.namespace || "-"}</p></div><div><span className="text-slate-600">Endpoint</span><p className="mt-1 break-all font-mono text-slate-300">{item.endpoint || "-"}</p></div><div><span className="text-slate-600">Execution</span><p className="mt-1 font-mono text-slate-300">{item.execution_status || "-"}</p></div></div>
                        {item.status === "failed" && item.failure?.code === "model_access_failed" && <div className="mt-3 rounded-lg border border-amber-500/30 bg-amber-500/10 p-3"><label className="text-[9px] font-bold uppercase tracking-wider text-amber-300" htmlFor={`model-token-${key}`}>Hugging Face token for this retry</label><input id={`model-token-${key}`} type="password" autoComplete="off" value={retryTokens[key] || ""} onChange={(event) => setRetryTokens((current) => ({ ...current, [key]: event.target.value }))} placeholder="hf_…" className="mt-2 h-9 w-full border border-amber-500/30 bg-slate-950 px-3 text-xs text-slate-100 outline-none focus:border-amber-400" /><p className="mt-2 text-[10px] leading-4 text-amber-100/70">Optional. Use only for a private or gated model. The token is sent to this deployment namespace for the next attempt and is not saved in the configuration artifact or retry history.</p></div>}
                        {item.evaluationCase?.cleanup_status === "pending_admin_cleanup" && (
                            <div className="mt-3 flex flex-wrap items-start gap-2 rounded-lg border border-amber-500/30 bg-amber-500/10 p-3 text-xs text-amber-800 dark:text-amber-200">
                                <Badge tone="warning" size="xs">Pending admin cleanup</Badge>
                                <span className="min-w-0 flex-1 leading-5">
                                    In-namespace workloads were removed and accelerators are freed. Complete namespace deletion for{' '}
                                    <span className="font-mono">{item.evaluationCase?.cleanup_handoff?.namespace || item.namespace || 'this case'}</span>{' '}
                                    from Deployments when an Orchestration administrator is available.
                                </span>
                            </div>
                        )}
                        {item.pendingDeployment ? <p className="mt-4 border-t border-slate-800 pt-3 text-xs text-amber-200">This deployment has not started because the preceding baseline case did not complete successfully.</p> : <div className="mt-4 flex flex-wrap gap-2 border-t border-slate-800 pt-3">{item.execution_id ? <button onClick={() => toggleLogs(item)} className="inline-flex h-8 items-center gap-2 border border-cyan-500/40 px-3 text-xs text-cyan-200"><FileText className="h-3.5 w-3.5" />{log?.loading ? "Loading logs..." : "Deploy logs"}{logsExpanded ? <ChevronDown className="h-3.5 w-3.5" /> : <ChevronRight className="h-3.5 w-3.5" />}</button> : <span className="inline-flex h-8 items-center border border-slate-700 px-3 text-xs text-slate-500">Starting deployment...</span>}{hasQueuedRetry && <span className="inline-flex h-8 items-center border border-cyan-500/40 px-3 text-xs text-cyan-200">Retry attempt is pending</span>}{item.deploymentOwned && (item.status === "failed" || (item.evaluationCase?.cleanup_status === "pending_admin_cleanup" && item.evaluationCase?.status === "failed")) && !hasQueuedRetry && <button title="Retry deployment" disabled={actionInProgress} onClick={() => runCaseAction(item, "restart")} className="inline-flex h-8 items-center gap-2 border border-emerald-500/40 px-3 text-xs text-emerald-200"><RotateCcw className="h-3.5 w-3.5" />Retry</button>}{item.deploymentOwned && item.status === "stopped" && !hasQueuedRetry && <button title="Redeploy this paused service" disabled={actionInProgress} onClick={() => runCaseAction(item, "restart")} className="inline-flex h-8 items-center gap-2 border border-emerald-500/40 px-3 text-xs text-emerald-200"><RotateCcw className="h-3.5 w-3.5" />Resume</button>}{(!terminalStatuses.has(item.evaluationCase?.status) || (item.deploymentOwned && ['ready','deploying','rendering','queued'].includes(item.status))) && <button title={item.deploymentOwned ? 'Cancel benchmark and its Evaluation-created deployment' : 'Cancel benchmark only; the existing service keeps running'} disabled={actionInProgress} onClick={() => runCaseAction(item, "cancel")} className="inline-flex h-8 items-center gap-2 border border-amber-500/40 px-3 text-xs text-amber-100"><Square className="h-3.5 w-3.5" />{actionInProgress === 'cancel' ? 'Cancelling…' : item.deploymentOwned ? 'Cancel benchmark & deployment' : 'Cancel benchmark'}</button>}{item.deploymentOwned && ["failed", "stopped", "cleaned", "cleaned_up"].includes(item.status) && <button title="Delete deployment and namespace" disabled={actionInProgress} onClick={() => runCaseAction(item, "delete")} className="inline-flex h-8 items-center gap-2 border border-red-500/40 px-3 text-xs text-red-200"><Trash2 className="h-3.5 w-3.5" />Delete</button>}</div>}{actionError && <p className="mt-3 border border-red-500/30 bg-red-500/10 p-3 text-xs text-red-200">Deployment action failed: {actionError}</p>}
                        {logsExpanded && <><>{log?.error && <div className="mt-3 flex items-center justify-between gap-3 border border-amber-500/30 bg-amber-500/10 p-3 text-xs text-amber-100"><span>Log retrieval failed: {log.error}</span><button onClick={() => loadLogs(item)} className="border border-amber-400/40 px-2 py-1 text-amber-100">Retry</button></div>}</>{log && !log.error && <DiagnosticBlock title="Deploy and Kubernetes logs" value={log.entries?.map((entry) => entry.message).join("\n") || "No deployment log entries are available yet."} />}<div className="mt-4 grid gap-4 xl:grid-cols-3"><DiagnosticBlock title="Kubernetes pods" value={snapshot.pods} /><DiagnosticBlock title="Kubernetes events" value={snapshot.events} /><DiagnosticBlock title="Modelserver logs" value={snapshot.modelserver_logs} /></div>{readiness && <DiagnosticBlock title="Latest readiness check" value={readiness} />}</>}
                    </article>;
                }) : <p className="rounded-xl border border-slate-800 bg-slate-950/40 p-8 text-center text-sm text-slate-500">{cases.length ? "No deployment cases match this filter." : "No deployment cases are available for this evaluation."}</p>}
                {visibleCases.length > casePageSize && <div className="flex items-center justify-between border-t border-slate-800/60 pt-3"><span className="text-[10px] text-slate-500">Showing {(casePage - 1) * casePageSize + 1}–{Math.min(casePage * casePageSize, visibleCases.length)} of {visibleCases.length}</span><div className="flex items-center gap-1"><button disabled={casePage === 1} onClick={() => setCasePage((page) => page - 1)} className="inline-flex h-8 items-center gap-1 rounded-lg border border-slate-800 px-2.5 text-[10px] text-slate-300 disabled:opacity-30"><ChevronLeft className="h-3.5 w-3.5" />Previous</button><span className="min-w-16 text-center text-[10px] text-slate-400">{casePage} / {casePageCount}</span><button disabled={casePage === casePageCount} onClick={() => setCasePage((page) => page + 1)} className="inline-flex h-8 items-center gap-1 rounded-lg border border-slate-800 px-2.5 text-[10px] text-slate-300 disabled:opacity-30">Next<ChevronRight className="h-3.5 w-3.5" /></button></div></div>}

            </section>}
            {activeSection === "live" && <BenchmarkLiveFlow cases={cases} details={details} onShowResources={() => setActiveSection("resources")} />}
        </>}
    </section>;
}
