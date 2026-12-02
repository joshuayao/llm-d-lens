// Copyright 2026 Google LLC
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     https://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

import React, { useMemo } from 'react';
import { ArrowUpRight, CheckCircle2, Sparkles } from 'lucide-react';
import { cn } from '../../../../shared/lib/cn';
import {
    Badge,
    Button,
    EmptyState,
    HelpTooltip,
    Panel,
    SectionLabel,
} from '../../../../shared/ui';
import {
    buildModelServicePoolSummary,
    displayName,
    formatCount,
    formatMilliseconds,
    formatNumber,
    formatPostRunTabLabel,
    formatStageName,
    resolvePostRunTabNavigation,
    verdictBadgeProps,
} from '../../model/presentation';

const EMPTY_OBJ = {};

const FINDING_ROLE_BADGES = {
    prefill: { label: 'Prefill (P)', tone: 'info' },
    decode: { label: 'Decode (D)', tone: 'violet' },
    both: { label: 'P + D', tone: 'neutral' },
};

function severityTone(severity) {
    const normalized = String(severity || '').toLowerCase();
    if (normalized === 'critical' || normalized === 'crit' || normalized === 'high') return 'danger';
    if (normalized === 'warning' || normalized === 'warn' || normalized === 'medium') return 'warning';
    if (normalized === 'healthy' || normalized === 'ok') return 'success';
    return 'info';
}

function severityBucket(severity) {
    const normalized = String(severity || '').toLowerCase();
    if (normalized === 'critical' || normalized === 'crit' || normalized === 'high') return 'critical';
    if (normalized === 'warning' || normalized === 'warn' || normalized === 'medium') return 'warning';
    if (normalized === 'healthy' || normalized === 'ok') return 'healthy';
    return 'info';
}

function findingRoleBadge(role) {
    if (typeof role !== 'string') return null;
    return FINDING_ROLE_BADGES[role.trim().toLowerCase()] || null;
}

function normalizeFindings(rawFindings) {
    const raw = Array.isArray(rawFindings) ? rawFindings : [];
    const order = { critical: 0, crit: 0, high: 0, warning: 1, warn: 1, medium: 1, info: 2, low: 2, healthy: 3, ok: 3 };
    return [...raw].sort(
        (a, b) => (order[String(a?.severity || '').toLowerCase()] ?? 2) - (order[String(b?.severity || '').toLowerCase()] ?? 2),
    );
}

// Service-level pool split shared by Overview and Bottlenecks (Model Service scope only).
export function ModelServicePoolsPanel({ forensics, onSelectPool = null }) {
    const summary = useMemo(() => buildModelServicePoolSummary(forensics), [forensics]);
    if (!summary.isMultiPool) return null;
    const caveat = summary.attribution === 'namespace_inferred'
        ? 'Pools were inferred by namespace from an artifact collected before per-pool telemetry; its EPP metrics are a Model Service aggregate.'
        : null;
    return (
        <Panel
            id="b-pools"
            title="Model Service Pools"
            tone="subtle"
            className="scroll-mt-16"
            help="Each InferencePool behind the route has its own EPP and topology. EPP latency, engine stages, TTFT decomposition and saturation are analyzed per pool; the bottleneck pool ranks first by verdict severity weighted by its request share. Client metrics cover the whole Model Service."
            helpAlign="start"
        >
            <div className="space-y-3">
                {summary.reason && <p className="text-sm text-theme-text">{summary.reason}</p>}
                <div className="overflow-x-auto">
                    <table className="w-full text-xs">
                        <thead>
                            <tr className="text-left text-theme-muted">
                                <th className="py-1 pr-3 font-semibold">Pool</th>
                                <th className="py-1 pr-3 font-semibold">Topology</th>
                                <th className="py-1 pr-3 text-right font-semibold">Request share</th>
                                <th className="py-1 pr-3 font-semibold">Verdict</th>
                                <th className="py-1 pr-3 font-semibold">Dominant TTFT stage</th>
                                <th className="py-1 pr-3 text-right font-semibold">Pool EPP TTFT (mean)</th>
                                <th className="py-1 text-right font-semibold">Stage TTFT (mean)</th>
                            </tr>
                        </thead>
                        <tbody>
                            {summary.rows.map((row) => {
                                const badge = verdictBadgeProps({ code: row.verdict_code, label: row.verdict_label, severity: row.severity });
                                const isPd = row.topology_mode === 'disaggregated';
                                const name = row.name || row.id;
                                return (
                                    <tr key={row.id} className="border-t border-theme-border" data-pool-row={row.id}>
                                        <td className="py-1.5 pr-3 font-semibold text-theme-text">
                                            <span className="inline-flex items-center gap-1.5">
                                                {onSelectPool ? (
                                                    <button
                                                        type="button"
                                                        className="font-semibold underline decoration-dotted underline-offset-2 hover:text-emerald-600 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-emerald-500/50 dark:hover:text-emerald-300"
                                                        onClick={() => onSelectPool(String(row.id))}
                                                    >
                                                        {name}
                                                    </button>
                                                ) : name}
                                                {row.id === summary.bottleneckPoolId && <Badge tone="warning" size="sm">Bottleneck</Badge>}
                                            </span>
                                        </td>
                                        <td className="py-1.5 pr-3">{isPd ? 'P/D' : 'Aggregated'}</td>
                                        <td className="py-1.5 pr-3 text-right font-mono">{formatNumber(row.request_share_pct, '%')}</td>
                                        <td className="py-1.5 pr-3"><Badge tone={badge.tone} size="sm">{badge.label}</Badge></td>
                                        <td className="py-1.5 pr-3">{formatStageName(row.dominant_ttft_stage, 'server_telemetry', { isRoleSeparatedPd: isPd })}</td>
                                        <td className="py-1.5 pr-3 text-right font-mono">{formatMilliseconds(row.epp_ttft_mean_ms)}</td>
                                        <td className="py-1.5 text-right font-mono">{formatMilliseconds(row.ttft_stage_mean_ms)}</td>
                                    </tr>
                                );
                            })}
                        </tbody>
                    </table>
                </div>
                {caveat && <p className="text-xs text-theme-muted">{caveat}</p>}
            </div>
        </Panel>
    );
}

export function BottlenecksTab({ telemetry, computing = false, telemetryLoading = false, onSelectTab, onAskAiBottleneck, onSelectPool = null }) {
    const isComputing = Boolean(computing || telemetryLoading);
    const forensics = telemetry?.forensics ?? EMPTY_OBJ;
    // In a pool scope the workspace already swapped verdict/findings for that pool's analysis.
    const selectedPool = telemetry?.pool_scope ?? null;
    const verdict = forensics.verdict ?? EMPTY_OBJ;
    const verdictPool = !selectedPool && verdict.pool && typeof verdict.pool === 'object' ? verdict.pool : null;
    const serverTelemetry = telemetry?.server_telemetry ?? EMPTY_OBJ;
    const capabilities = telemetry?.capabilities ?? EMPTY_OBJ;

    const serverAvailable = serverTelemetry?.status === 'available'
        || (serverTelemetry?.available === true && serverTelemetry?.status !== 'unavailable');
    const scope = forensics.telemetry_scope
        || telemetry?.telemetry_scope
        || (serverAvailable ? 'full' : 'client_only');
    const isClientOnly = String(scope).includes('client_only') || !serverAvailable;
    const isPartial = Boolean(forensics.partial || telemetry?.partial || capabilities?.partial);
    const isLegacy = Boolean(forensics.legacy || scope === 'client_only_legacy');

    const verdictBadge = verdictBadgeProps(verdict);
    const verdictRoleBadge = findingRoleBadge(verdict.role);
    const findings = useMemo(() => normalizeFindings(forensics.findings), [forensics.findings]);

    const counts = useMemo(() => {
        const next = { critical: 0, warning: 0, info: 0, healthy: 0 };
        for (const item of findings) {
            const bucket = severityBucket(item?.severity);
            const code = String(item?.code || '').trim().toLowerCase();
            if (code === 'healthy' || bucket === 'healthy') {
                next.healthy += 1;
            } else {
                next[bucket] += 1;
            }
        }
        return next;
    }, [findings]);

    const hasActiveIssues = counts.critical > 0 || counts.warning > 0 || counts.info > 0;
    const hasOnlyHealthyFinding = findings.length > 0 && findings.every((f) => (
        String(f?.code || '').trim().toLowerCase() === 'healthy'
        || String(f?.severity || '').trim().toLowerCase() === 'healthy'
    ));

    return (
        <div className="space-y-6">
            {!selectedPool && !isComputing && (
                <ModelServicePoolsPanel forensics={forensics} onSelectPool={onSelectPool} />
            )}
            {/* Automated Forensics Verdict & Diagnosis Summary Header */}
            <Panel
                id="b-verdict"
                tone="soft"
                computing={isComputing}
                computingLabel="Analyzing bottlenecks & forensics…"
                className="scroll-mt-16 space-y-3"
            >
                <div className="flex flex-wrap items-start justify-between gap-4">
                    <div className="min-w-0 flex-1 space-y-2">
                        <div className="flex flex-wrap items-center gap-1.5">
                            <SectionLabel tone="cyan" className="mb-0">Bottlenecks · Automated Forensics Verdict</SectionLabel>
                            <HelpTooltip
                                label="Automated forensics verdict help"
                                align="start"
                                iconSize={13}
                                formula="Verdict = ArgMaxSeverity(SLO_Attainment, Error_Rate, Stage_Breakdown, KV_Usage, Pod_Skew)"
                            >
                                Rule-based bottleneck classification combining client SLO attainment, stage breakdown shares, and Prometheus server telemetry. Summarizes the primary limit constraining throughput or tail latency.
                            </HelpTooltip>
                        </div>
                        {!isComputing && (
                            <div className="flex flex-wrap items-center gap-2">
                                <span className="inline-flex items-center gap-1">
                                    <Badge tone={verdictBadge.tone} size="md">
                                        {verdictBadge.label}
                                    </Badge>
                                    <HelpTooltip
                                        label="Primary limit help"
                                        align="start"
                                        iconSize={12}
                                        formula="Primary_Limit = TopRankedFinding(Bottleneck_Rules) | 'Healthy'"
                                    >
                                        Dominant bottleneck category identified for this run (for example Healthy, Queueing, KV Pressure, or Gateway &amp; Network Bound) from forensic thresholds.
                                    </HelpTooltip>
                                </span>
                                {verdict.severity && (
                                    <span className="inline-flex items-center gap-1">
                                        <Badge tone={severityTone(verdict.severity)} size="sm">
                                            {displayName(verdict.severity)}
                                        </Badge>
                                        <HelpTooltip
                                            label="Verdict severity help"
                                            align="start"
                                            iconSize={12}
                                            formula="Severity = max_i Severity(Finding_i) ∈ {Healthy, Warning, Critical}"
                                        >
                                            Overall impact level of the dominant limit (Healthy, Warning, or Critical) across all evaluated forensic findings.
                                        </HelpTooltip>
                                    </span>
                                )}
                                {verdictRoleBadge && (
                                    <Badge tone={verdictRoleBadge.tone} size="sm">
                                        {verdictRoleBadge.label}
                                    </Badge>
                                )}
                                {verdictPool && (
                                    <Badge tone="info" size="sm">
                                        Bottleneck pool: {verdictPool.name || verdictPool.id}
                                    </Badge>
                                )}
                                {selectedPool && (
                                    <Badge tone="info" size="sm">
                                        Pool: {selectedPool.name || selectedPool.id}
                                    </Badge>
                                )}
                                {isClientOnly && (
                                    <span className="inline-flex items-center gap-1">
                                        <Badge tone="warning" size="sm">Client-only verdict</Badge>
                                        <HelpTooltip
                                            label="Client-only verdict help"
                                            align="start"
                                            iconSize={12}
                                            formula="Scope = 'client_only' iff Server_Telemetry = Unavailable"
                                        >
                                            Server-side Prometheus metrics were unavailable, so this verdict relies solely on client benchmark runner timing and error outcomes.
                                        </HelpTooltip>
                                    </span>
                                )}
                                {isPartial && (
                                    <span className="inline-flex items-center gap-1">
                                        <Badge tone="warning" size="sm">Partial Results</Badge>
                                        <HelpTooltip
                                            label="Partial results help"
                                            align="start"
                                            iconSize={12}
                                            formula="Partial iff any Expected_Telemetry_Stream = Missing"
                                        >
                                            One or more telemetry artifacts were incomplete or omitted for this run; unaffected metrics remain valid.
                                        </HelpTooltip>
                                    </span>
                                )}
                                {isLegacy && (
                                    <span className="inline-flex items-center gap-1">
                                        <Badge tone="neutral" size="sm">Legacy run</Badge>
                                        <HelpTooltip
                                            label="Legacy run help"
                                            align="start"
                                            iconSize={12}
                                            formula="Legacy iff Per_Bucket_Forensic_Streams = Absent"
                                        >
                                            Telemetry was reconstructed from a legacy task summary format without full per-bucket client or cluster forensic streams.
                                        </HelpTooltip>
                                    </span>
                                )}
                            </div>
                        )}
                        <p className="text-sm leading-relaxed text-theme-text">
                            {isComputing
                                ? 'Analyzing client SLO attainment, stage breakdown, and serving telemetry rules…'
                                : (verdict.reason || 'Diagnostic verdict summarized from automated client SLO, stage breakdown, and serving telemetry rules.')}
                        </p>
                    </div>
                    {!isComputing && (
                        <div className="flex flex-wrap items-center gap-2 shrink-0">
                            {hasActiveIssues ? (
                                <>
                                    <Badge tone={counts.critical > 0 ? 'danger' : 'neutral'} size="sm">
                                        Critical: {formatCount(counts.critical)}
                                    </Badge>
                                    <Badge tone={counts.warning > 0 ? 'warning' : 'neutral'} size="sm">
                                        Warning: {formatCount(counts.warning)}
                                    </Badge>
                                    <Badge tone={counts.info > 0 ? 'info' : 'neutral'} size="sm">
                                        Info: {formatCount(counts.info)}
                                    </Badge>
                                </>
                            ) : (
                                <Badge tone="success" size="sm">
                                    Healthy
                                </Badge>
                            )}
                        </div>
                    )}
                </div>
            </Panel>

            {/* Ranked Bottleneck Findings */}
            <Panel
                title="Ranked Bottleneck Findings"
                tone="subtle"
                computing={isComputing}
                computingLabel="Analyzing bottlenecks…"
                help="Automated diagnostic findings ranked by severity (Critical to Healthy) using client latency, stage breakdown shares, queueing, KV cache, and routing rules."
                helpFormula="Findings = Sort_by_Severity(Evaluate_Rules(Client_SLOs, Stage_Breakdown, KV_Cache, Pod_Skew))"
                helpAlign="start"
            >
                {findings.length > 0 && !(isComputing && hasOnlyHealthyFinding) ? (
                    <div className="space-y-3">
                        {findings.map((finding, idx) => {
                            const jumpTab = finding.tab ?? finding.target_tab ?? null;
                            const rawAnchor = finding.anchor ?? finding.target_anchor ?? null;
                            const resolvedJump = jumpTab
                                ? resolvePostRunTabNavigation(jumpTab, rawAnchor, finding.code ?? null)
                                : null;
                            const showJumpButton = Boolean(
                                resolvedJump?.tab
                                && resolvedJump.tab !== 'bottlenecks'
                                && onSelectTab,
                            );
                            const showAskAiButton = typeof onAskAiBottleneck === 'function';
                            const findingTitle = String(finding.title || '').trim() || displayName(finding.code || `Finding ${idx + 1}`);
                            const roleBadge = findingRoleBadge(finding.role);
                            const isHealthyFinding = String(finding.code || '').trim().toLowerCase() === 'healthy'
                                || String(finding.severity || '').trim().toLowerCase() === 'healthy';
                            const evidenceList = Array.isArray(finding.evidence) && finding.evidence.length > 0
                                ? finding.evidence
                                : (finding.metric && finding.value != null ? [{ metric: finding.metric, value: finding.value }] : []);
                            return (
                                <div
                                    key={finding.id || (finding.code ? `${finding.code}-${idx}` : idx)}
                                    className={cn(
                                        'rounded-xl border p-4 space-y-2',
                                        isHealthyFinding
                                            ? 'border-emerald-500/30 bg-emerald-500/5'
                                            : 'border-theme-border bg-theme-card',
                                    )}
                                >
                                    <div className="flex flex-wrap items-center justify-between gap-2">
                                        <div className="flex flex-wrap items-center gap-2">
                                            <span className="inline-flex items-center gap-1">
                                                <Badge tone={severityTone(finding.severity)} size="sm">
                                                    {displayName(finding.severity || 'info')}
                                                </Badge>
                                                <HelpTooltip
                                                    label="Finding severity help"
                                                    align="start"
                                                    iconSize={12}
                                                    formula="Severity ∈ {Critical, Warning, Info} from forensic threshold rules"
                                                >
                                                    Forensic severity rank (Critical, Warning, or Info) reflecting how strongly this bottleneck degrades SLO attainment or stability.
                                                </HelpTooltip>
                                            </span>
                                            {finding.category && (
                                                <Badge tone="neutral" size="sm">
                                                    {displayName(finding.category)}
                                                </Badge>
                                            )}
                                            {roleBadge && (
                                                <Badge tone={roleBadge.tone} size="sm">
                                                    {roleBadge.label}
                                                </Badge>
                                            )}
                                            {finding.pool_name && !selectedPool && (
                                                <Badge tone="neutral" size="sm">
                                                    Pool: {finding.pool_name}
                                                </Badge>
                                            )}
                                            <h4 className="text-sm font-semibold text-theme-text">
                                                {findingTitle}
                                            </h4>
                                        </div>
                                        {(showJumpButton || showAskAiButton) && (
                                            <div className="flex flex-wrap items-center gap-1.5">
                                                {showAskAiButton && (
                                                    <Button
                                                        variant="secondary"
                                                        size="xs"
                                                        data-ask-ai-finding={finding.code || idx}
                                                        aria-label={`Ask AI about ${findingTitle}`}
                                                        onClick={() => onAskAiBottleneck(finding)}
                                                    >
                                                        <Sparkles className="h-3.5 w-3.5" aria-hidden="true" />
                                                        Ask AI
                                                    </Button>
                                                )}
                                                {showJumpButton && (
                                                    <Button
                                                        variant="ghost"
                                                        size="xs"
                                                        onClick={() => (
                                                            resolvedJump.anchor
                                                                ? onSelectTab(resolvedJump.tab, resolvedJump.anchor, { findingCode: finding.code ?? null })
                                                                : onSelectTab(resolvedJump.tab, null, { findingCode: finding.code ?? null })
                                                        )}
                                                    >
                                                        Open {formatPostRunTabLabel(resolvedJump.tab)}
                                                        <ArrowUpRight className="h-3.5 w-3.5" aria-hidden="true" />
                                                    </Button>
                                                )}
                                            </div>
                                        )}
                                    </div>
                                    {finding.description && (
                                        <p className="text-xs leading-relaxed text-theme-muted">{finding.description}</p>
                                    )}
                                    {evidenceList.length > 0 && (
                                        <div className="flex flex-wrap items-center gap-2 pt-1">
                                            <span className="inline-flex items-center gap-1 text-[11px] font-semibold text-theme-muted">
                                                <span>Evidence:</span>
                                                <HelpTooltip
                                                    label="Finding evidence help"
                                                    align="start"
                                                    iconSize={11}
                                                    formula="Observed_Metric vs Forensic_Rule_Threshold"
                                                >
                                                    Measured client or Prometheus telemetry values that crossed the rule threshold and triggered this finding.
                                                </HelpTooltip>
                                            </span>
                                            {evidenceList.map((ev, evIdx) => (
                                                <span
                                                    key={evIdx}
                                                    className="rounded border border-theme-border bg-slate-100/70 dark:bg-slate-900/60 px-2 py-0.5 font-mono text-[11px] text-theme-text"
                                                >
                                                    {typeof ev === 'string' ? ev : `${ev.metric}: ${ev.value}`}
                                                </span>
                                            ))}
                                        </div>
                                    )}
                                    {finding.recommendation && (
                                        <div className="simulation-recommendation-box rounded-lg border border-emerald-500/20 bg-emerald-500/5 px-3 py-2 text-xs text-theme-text">
                                            <span className="simulation-recommendation-label font-semibold text-emerald-700 dark:text-emerald-300">Recommendation: </span>
                                            {finding.recommendation}
                                        </div>
                                    )}
                                </div>
                            );
                        })}
                    </div>
                ) : isComputing ? (
                    <div className="min-h-[160px]" />
                ) : (
                    <EmptyState
                        icon={<CheckCircle2 className="h-6 w-6" />}
                        tone="success"
                        title="No critical bottlenecks detected"
                        message="All evaluated bottleneck rules were within nominal thresholds for this run."
                    />
                )}
            </Panel>
        </div>
    );
}

export default BottlenecksTab;
