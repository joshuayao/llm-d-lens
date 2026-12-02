"""Deterministic post-run bottleneck attribution and forensics analyzer."""

from __future__ import annotations

import logging
import math
import statistics
from datetime import datetime
from typing import Any

from .models import SimulationTask
from .telemetry_post import (
    FORENSICS_SCHEMA_VERSION,
    is_client_job_pod,
    is_epp_pod,
    resolve_pool_views,
    sanitize_server_telemetry,
)

logger = logging.getLogger(__name__)

_VERDICT_LABELS: dict[str, tuple[str, str, str]] = {
    "error_saturation": ("Error / Saturation Failure", "critical", "Client / Serving Errors"),
    "client_schedule_drift": ("Client Schedule-Drift Bound", "warning", "Client Replay Scheduler"),
    "kv_cache_eviction": ("KV Cache & Eviction Bound", "critical", "KV Cache"),
    "queue_bound": ("Queue / Admission Bound", "warning", "Engine Queue"),
    "prefill_bound": ("Prefill Compute Bound", "warning", "Prefill Compute"),
    "decode_bound": ("Decode Bound", "warning", "Decode Generation"),
    "routing_cache_miss": ("Routing / Cache-Miss Bound", "warning", "EPP / Load Balancing"),
    "healthy": ("Healthy / Within SLO", "healthy", "Balanced"),
}

_BREAKDOWN_VERDICT_LABELS: dict[str, str] = {
    "ttft_gateway_overhead": "Gateway & Network Bound",
    "ttft_epp_overhead": "EPP Routing Bound",
    "ttft_in_cluster_routing": "In-Cluster Routing Bound",
    "ttft_prefill_api_overhead": "Engine API Overhead Bound",
    "ttft_queue_share": "Queue / Admission Bound",
    "ttft_kv_transfer_share": "KV Transfer (NIXL) Bound",
    "nixl_backpressure": "KV Transfer (NIXL) Bound",
    "nixl_bandwidth_saturation": "KV Transfer (NIXL) Bound",
    "nixl_slow_transport": "KV Transfer (NIXL) Bound",
    "ttft_decode_handoff": "Decode First-Token Bound",
    "e2e_client_gateway_overhead": "Stage Overhead Bound",
    "e2e_non_compute_overhead": "Stage Overhead Bound",
    "recomputed_prefix_waste": "Prefix Recomputation Waste",
    "kv_offload_overhead": "KV Offload Bound",
}

_SEVERITY_ORDER: dict[str, int] = {
    "critical": 0,
    "warning": 1,
    "healthy": 2,
    "info": 3,
}


_MAX_EPP_TTFT_MS = 600_000.0

_STAGE_E2E_KEYS = (
    "epp_processing",
    "epp_scheduling",
    "queue_time",
    "prefill_time",
    "prefill_api_overhead",
    "in_cluster_routing",
    "kv_transfer",
    "decode_ttft_step",
    "gateway_overhead",
    "decode_time",
)
_STAGE_TTFT_KEYS = (
    "epp_processing",
    "epp_scheduling",
    "queue_time",
    "prefill_time",
    "prefill_api_overhead",
    "in_cluster_routing",
    "kv_transfer",
    "decode_ttft_step",
    "gateway_overhead",
)
_STAGE_TIE_ORDER_E2E = (
    "queue_time",
    "prefill_time",
    "prefill_api_overhead",
    "in_cluster_routing",
    "kv_transfer",
    "decode_ttft_step",
    "decode_time",
    "gateway_overhead",
    "epp_processing",
    "epp_scheduling",
)
_STAGE_TIE_ORDER_TTFT = (
    "queue_time",
    "prefill_time",
    "prefill_api_overhead",
    "in_cluster_routing",
    "kv_transfer",
    "decode_ttft_step",
    "gateway_overhead",
    "epp_processing",
    "epp_scheduling",
)
_STAGE_LABELS: dict[str, str] = {
    "epp_processing": "EPP Processing",
    "epp_scheduling": "EPP Scheduling",
    "queue_time": "Queue Wait",
    "prefill_time": "Prefill Execution",
    "prefill_api_overhead": "Prefill API & HTTP Overhead",
    "in_cluster_routing": "In-Cluster P/D Routing & Sidecar",
    "kv_transfer": "KV Transfer (NIXL)",
    "decode_ttft_step": "Decode First-Token",
    "gateway_overhead": "External Gateway, AuthZ & Network",
    "decode_time": "Decode Generation",
    "ttft_unattributed": "P/D Engine & Gateway TTFT",
}
_UNBOUNDED_RESIDUAL_CAVEAT_PD = (
    "EPP request TTFT and EPP processing duration were not collected in this snapshot; "
    "Ingress, AuthZ & Proxy Residual bundles external gateway, authentication, and network "
    "latency together with EPP processing, Prefill HTTP overhead, and in-cluster routing "
    "sidecar hops. Refresh telemetry or re-run to separate them."
)
_UNBOUNDED_RESIDUAL_CAVEAT_AGG = (
    "EPP request TTFT and EPP processing duration were not collected in this snapshot; "
    "Ingress, AuthZ & Proxy Residual bundles external gateway, authentication, and network "
    "latency together with EPP processing and in-cluster routing hops. Refresh telemetry "
    "or re-run to separate them."
)


def _stage_label(
    stage_key: str,
    *,
    gateway_attribution_mode: str | None = None,
    is_role_separated_pd: bool = False,
) -> str:
    if stage_key == "gateway_overhead":
        if gateway_attribution_mode == "epp_bounded":
            return "External Gateway, AuthZ & Network"
        if gateway_attribution_mode == "unbounded_residual":
            return "Ingress, AuthZ & Proxy Residual"
        return "Gateway & Routing Overhead"
    if stage_key == "prefill_api_overhead":
        return "Prefill API & HTTP Overhead" if is_role_separated_pd else "Engine API & Tokenization"
    if stage_key == "in_cluster_routing":
        return "In-Cluster P/D Routing & Sidecar" if is_role_separated_pd else "In-Cluster Routing"
    if stage_key == "queue_time" and is_role_separated_pd:
        return "Prefill Queue"
    return _STAGE_LABELS.get(stage_key, stage_key)


def _is_decode_e2e_slo_breach(
    *,
    e2e_slo_ms: float | None,
    e2e_p90: float | None,
    e2e_avg: float | None,
    e2e_max: float | None,
    decode_ms: float | None,
    attainment_pct: float | None,
) -> bool:
    """Return True when client E2E latency or corroborating Decode duration breaches E2E SLO."""
    if e2e_slo_ms is None:
        return False
    if (e2e_p90 is not None and e2e_p90 > e2e_slo_ms) or (e2e_avg is not None and e2e_avg > e2e_slo_ms):
        return True
    if e2e_max is not None and e2e_max <= e2e_slo_ms:
        return False
    if decode_ms is None:
        return False
    low_attainment = attainment_pct is not None and attainment_pct < 95.0
    if decode_ms > e2e_slo_ms and (e2e_p90 is None or low_attainment):
        return True
    return bool(low_attainment and decode_ms >= 0.8 * e2e_slo_ms)


_PD_POOLED_CAVEAT = (
    "Legacy P/D server telemetry pooled Prefill and Decode histograms together, "
    "distorting per-stage quantiles. Showing Client E2E/TTFT split with measured EPP "
    "Scheduling and NIXL KV Transfer; refresh telemetry against Prometheus or re-run "
    "for role-separated Queue/Prefill/Decode attribution."
)
_ROLE_LATENCY_PREFIXES = ("vllm_queue_time_", "vllm_prefill_time_", "vllm_decode_time_", "vllm_ttft_")


def _finite(value: Any) -> float | None:
    if isinstance(value, bool):
        return None
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return None
    return parsed if math.isfinite(parsed) else None


def _nonneg(value: Any) -> float | None:
    parsed = _finite(value)
    return round(max(0.0, parsed), 3) if parsed is not None else None


def _valid_epp_ttft(value: Any) -> float | None:
    parsed = _finite(value)
    if parsed is None or parsed < 0.0 or parsed > _MAX_EPP_TTFT_MS:
        return None
    return round(parsed, 3)


def _parse_iso_ts(value: str | None) -> float | None:
    if not value:
        return None
    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00")).timestamp()
    except ValueError:
        return None


def _stat_mean(summary: dict[str, Any], key: str) -> float | None:
    entry = summary.get(key)
    if isinstance(entry, dict):
        return _finite(entry.get("mean"))
    return None


def _stat_max(summary: dict[str, Any], key: str) -> float | None:
    entry = summary.get(key)
    if isinstance(entry, dict):
        return _finite(entry.get("max"))
    return None


def _stat_pick(summary: dict[str, Any], key: str, stat_keys: tuple[str, ...]) -> float | None:
    entry = summary.get(key)
    if isinstance(entry, dict):
        for stat_key in stat_keys:
            val = _finite(entry.get(stat_key))
            if val is not None:
                return val
    return None


def _percentile(values: list[float], pct: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, math.ceil(len(ordered) * pct / 100.0) - 1))
    return ordered[idx]


def _agg_vals(values: list[float], agg: str) -> float | None:
    if not values:
        return None
    if agg == "p99":
        val = _percentile(values, 99.0)
        return round(val, 3) if val is not None else None
    if agg == "max":
        return round(max(values), 3)
    return round(sum(values) / len(values), 3)


def _join_clauses(clauses: list[str]) -> str:
    if not clauses:
        return ""
    if len(clauses) == 1:
        return clauses[0]
    if len(clauses) == 2:
        return f"{clauses[0]} or {clauses[1]}"
    return f"{', '.join(clauses[:-1])}, or {clauses[-1]}"


def _router_stat(router: dict[str, Any], keys: tuple[str, ...], stat_keys: tuple[str, ...]) -> float | None:
    for key in keys:
        entry = router.get(key)
        if isinstance(entry, dict):
            for stat_key in stat_keys:
                val = _nonneg(entry.get(stat_key))
                if val is not None:
                    return val
        else:
            val = _nonneg(entry)
            if val is not None:
                return val
    return None


def _client_dist_val(window: dict[str, Any], metric_key: str, stat_keys: tuple[str, ...]) -> float | None:
    dist = window.get(metric_key)
    if not isinstance(dist, dict):
        return None
    for stat_key in stat_keys:
        val = _nonneg(dist.get(stat_key))
        if val is not None:
            return val
    return None


def _effective_role_queue(
    q_val: float | None,
    q_mean_val: float | None,
    q: str,
    ttft_q: float | None = None,
    ttft_mean: float | None = None,
) -> float | None:
    """Bypass coarse le=0.3s histogram floor (~150ms p50 / ~270ms p90 / ~297ms p99) inside lowest bucket."""
    if q_val is None:
        return None
    if q == "mean":
        return q_mean_val if q_mean_val is not None else q_val
    if q not in ("p50", "p90", "p99", "max"):
        return q_mean_val if q_mean_val is not None else q_val
    ceiling = 160.0 if q == "p50" else (280.0 if q == "p90" else 305.0)
    if q_mean_val is not None and q_val <= ceiling:
        if q_mean_val < 25.0:
            return q_mean_val
        if ttft_q is not None and ttft_mean is not None and ttft_mean > 0.0:
            ratio = min(1.0, max(0.0, q_mean_val / ttft_mean))
            return min(q_val, round(ttft_q * ratio, 3))
    return q_val


def _role_dict_has_latency(role_dict: Any) -> bool:
    if not isinstance(role_dict, dict):
        return False
    for key, val in role_dict.items():
        if not str(key).startswith(_ROLE_LATENCY_PREFIXES):
            continue
        parsed = _nonneg(val.get("mean") if isinstance(val, dict) else val)
        if parsed is not None:
            return True
    return False


_ROLE_DISPLAY_LABELS: dict[str, str] = {
    "prefill": "Prefill (P)",
    "decode": "Decode (D)",
    "both": "Prefill & Decode (P/D)",
}


def _role_display_label(role: str) -> str:
    """Return human-readable P/D role label."""
    return _ROLE_DISPLAY_LABELS.get(role, role)


def _pod_role(pod: Any) -> str:
    """Return normalized lowercase pod role."""
    return str(pod.get("role") or "").strip().lower() if isinstance(pod, dict) else ""


def _calc_pod_skew_stats(
    pods: list[dict[str, Any]], *, allow_running_fallback: bool = True
) -> tuple[float | None, int, float | None, float | None, tuple[float, float] | None]:
    """Compute (max/mean ratio, pod count, total load, max/min ratio, N=2 share split) across >= 2 pods."""
    loads: list[float] = []
    for pod in pods:
        rate = _finite((pod.get("request_rate_rps") or {}).get("mean"))
        val = (
            rate
            if rate is not None
            else (_finite((pod.get("running_requests") or {}).get("mean")) if allow_running_fallback else None)
        )
        if val is not None and val >= 0.0:
            loads.append(val)
    n = len(loads)
    if n < 2:
        return None, n, None, None, None
    total_load = sum(loads)
    mean_load = total_load / n
    if mean_load <= 0.0:
        return None, n, total_load, None, None
    max_load = max(loads)
    min_load = min(loads)
    skew_ratio = max_load / mean_load
    max_min_ratio = (max_load / min_load) if min_load > 0.0 else None
    top2_share = (
        (max_load / total_load * 100.0, min_load / total_load * 100.0) if (n == 2 and total_load > 0.0) else None
    )
    return skew_ratio, n, total_load, max_min_ratio, top2_share


def _calc_pod_skew_ratio(pods: list[dict[str, Any]], *, allow_running_fallback: bool = True) -> float | None:
    """Compute max/mean load skew ratio across two or more pods."""
    return _calc_pod_skew_stats(pods, allow_running_fallback=allow_running_fallback)[0]


def pod_skew_triggered(
    skew_ratio: float | None,
    pod_count: int | None,
    total_scope_load: float | None,
) -> bool:
    """Evaluate N-aware pod skew threshold (N >= 3: >= 2.0x; N == 2: >= 1.50x & total_scope_load >= 0.2)."""
    if skew_ratio is None or pod_count is None or pod_count < 2:
        return False
    if pod_count >= 3:
        return skew_ratio >= 2.0
    return skew_ratio >= 1.50 and (total_scope_load is not None and total_scope_load >= 0.2)


def _format_role_wait_clause(stats: dict[str, Any] | None, *, include_queue_ms: bool = False) -> str | None:
    """Format concise waiting/queue telemetry clause for a single P or D role."""
    if not stats:
        return None
    w_frac = stats.get("waiting_sustained_frac")
    w_mean = stats.get("waiting_mean")
    w_max = stats.get("waiting_max")
    q_ms = stats.get("queue_ms") if include_queue_ms else None
    parts: list[str] = []
    if w_frac is not None:
        parts.append(f"{w_frac * 100:.0f}% of samples")
    sub: list[str] = []
    if w_mean is not None:
        sub.append(f"avg {w_mean:.2f} reqs")
    if w_max is not None:
        sub.append(f"max {w_max:.0f}")
    if q_ms is not None:
        sub.append(f"queue {q_ms:.0f} ms")
    if parts and sub:
        return f"{parts[0]} ({', '.join(sub)})"
    if parts:
        return parts[0]
    if sub:
        return ", ".join(sub)
    return None


def _format_role_kv_clause(stats: dict[str, Any] | None) -> str | None:
    """Format concise KV cache peak and preemption telemetry clause for a single role."""
    if not stats:
        return None
    kv_peak = stats.get("kv_peak_pct")
    preempt = stats.get("preemptions") or 0.0
    if kv_peak is None and preempt <= 0.0:
        return None
    if kv_peak is not None:
        return f"peak {kv_peak:.1f}%, preemptions {preempt:.0f}"
    return f"preemptions {preempt:.0f}"


def _classify_queue_role(pd_role_ctx: dict[str, dict[str, Any]] | None) -> str | None:
    """Attribute disaggregated P/D queueing to 'prefill', 'decode', 'both', or None."""
    if not pd_role_ctx:
        return None
    p = pd_role_ctx["prefill"]
    d = pd_role_ctx["decode"]
    p_frac, d_frac = p.get("waiting_sustained_frac"), d.get("waiting_sustained_frac")
    p_mean, d_mean = p.get("waiting_mean"), d.get("waiting_mean")
    p_qms, d_qms = p.get("queue_ms"), d.get("queue_ms")
    if all(v is None for v in (p_frac, d_frac, p_mean, d_mean, p_qms, d_qms)):
        return None

    def _is_active(frac: float | None, mean: float | None, qms: float | None) -> bool:
        return (
            (frac is not None and frac >= 0.25)
            or (mean is not None and mean >= 0.5)
            or (qms is not None and qms >= 500.0)
        )

    def _is_low(frac: float | None, mean: float | None, qms: float | None) -> bool:
        return (frac is None or frac < 0.20) and (mean is None or mean < 0.5) and (qms is None or qms < 500.0)

    def _dominates(
        hi_frac: float | None,
        lo_frac: float | None,
        hi_mean: float | None,
        lo_mean: float | None,
        hi_qms: float | None,
        lo_qms: float | None,
    ) -> bool:
        for hi, lo in ((hi_frac, lo_frac), (hi_mean, lo_mean), (hi_qms, lo_qms)):
            if hi is not None and hi > 0.0 and (lo is None or lo <= 0.0 or hi >= 2.0 * lo):
                return True
        return False

    p_active = _is_active(p_frac, p_mean, p_qms)
    d_active = _is_active(d_frac, d_mean, d_qms)
    if p_active and d_active:
        return "both"
    if d_active and _is_low(p_frac, p_mean, p_qms):
        return "decode"
    if p_active and _is_low(d_frac, d_mean, d_qms):
        return "prefill"
    if d_active:
        return "decode" if _dominates(d_frac, p_frac, d_mean, p_mean, d_qms, p_qms) else "both"
    if p_active:
        return "prefill" if _dominates(p_frac, d_frac, p_mean, d_mean, p_qms, d_qms) else "both"

    for p_val, d_val in ((p_frac, d_frac), (p_mean, d_mean), (p_qms, d_qms)):
        pv = p_val or 0.0
        dv = d_val or 0.0
        if pv <= 0.0 and dv <= 0.0:
            continue
        if dv >= 2.0 * pv:
            return "decode"
        if pv >= 2.0 * dv:
            return "prefill"
        return "both"
    return None


def _classify_kv_role(pd_role_ctx: dict[str, dict[str, Any]] | None) -> str | None:
    """Attribute disaggregated P/D KV cache pressure or preemptions to 'prefill', 'decode', 'both', or None."""
    if not pd_role_ctx:
        return None

    def _is_kv_hot(stats: dict[str, Any]) -> bool:
        kv_peak = stats.get("kv_peak_pct")
        kv_high_frac = stats.get("kv_high_frac")
        preempt = stats.get("preemptions") or 0.0
        return (
            (kv_peak is not None and kv_peak >= 85.0)
            or (kv_high_frac is not None and kv_high_frac >= 0.20)
            or preempt > 0.0
        )

    p_hot = _is_kv_hot(pd_role_ctx["prefill"])
    d_hot = _is_kv_hot(pd_role_ctx["decode"])
    if d_hot and not p_hot:
        return "decode"
    if p_hot and not d_hot:
        return "prefill"
    if p_hot and d_hot:
        return "both"
    return None


def _pick_dominant_stage(
    shares: dict[str, float | None] | None,
    order: tuple[str, ...],
    *,
    client_fallback: bool = False,
) -> str | None:
    if not isinstance(shares, dict):
        return None
    if client_fallback:
        dec_share = shares.get("decode_time")
        ttft_share = shares.get("ttft_unattributed")
        if dec_share is not None and dec_share > (ttft_share or 0.0):
            return "decode_time"
        return None
    best_stage: str | None = None
    best_val = 0.0
    for key in order:
        val = shares.get(key)
        if val is not None and val > 0.0 and val > best_val:
            best_val = val
            best_stage = key
    return best_stage


def _downsample_stage_series(rows: list[dict[str, Any]], max_points: int = 120) -> list[dict[str, Any]]:
    if len(rows) <= max_points or max_points < 3:
        return rows[:max_points] if len(rows) > max_points else rows

    def _row_total(row: dict[str, Any]) -> float:
        p90_keys = (
            "epp_sched_p90_ms",
            "queue_p90_ms",
            "prefill_p90_ms",
            "kv_transfer_p90_ms",
            "decode_ttft_step_p90_ms",
            "decode_p90_ms",
            "ttft_unattributed_p90_ms",
        ) + (() if row.get("ttft_unattributed_p90_ms") is not None else ("ttft_p90_ms",))
        p90_vals = [row.get(k) for k in p90_keys if row.get(k) is not None]
        if p90_vals:
            return sum(float(v) for v in p90_vals)
        p50_keys = (
            "epp_sched_ms",
            "queue_ms",
            "prefill_ms",
            "kv_transfer_ms",
            "decode_ttft_step_ms",
            "decode_ms",
            "ttft_unattributed_ms",
        ) + (() if row.get("ttft_unattributed_ms") is not None else ("ttft_ms",))
        p50_vals = [row.get(k) for k in p50_keys if row.get(k) is not None]
        return sum(float(v) for v in p50_vals)

    peak_idx = max(range(len(rows)), key=lambda i: _row_total(rows[i]))
    selected = [int(round(i * (len(rows) - 1) / (max_points - 1))) for i in range(max_points)]
    # Deduplicate while keeping order
    selected = list(dict.fromkeys(selected))
    if peak_idx not in selected:
        interior = [pos for pos, idx in enumerate(selected) if idx not in (0, len(rows) - 1)]
        if interior:
            replace_pos = min(interior, key=lambda pos: abs(selected[pos] - peak_idx))
            selected[replace_pos] = peak_idx
            selected.sort()
    return [rows[i] for i in selected]


def _summary_mean_or_scalar(summary: dict[str, Any], key: str) -> float | None:
    """Return a summary metric's finite mean or direct scalar value."""
    val = _stat_mean(summary, key)
    if val is not None:
        return val
    raw = summary.get(key)
    return _finite(raw) if not isinstance(raw, dict) else None


def _exec_duration_s(
    role: str,
    e2e_ms: float | None,
    queue_ms: float | None,
    prefill_ms: float | None,
    decode_ms: float | None,
) -> float | None:
    """Estimate server execution duration W_step (s), guarding against rate-window skew."""
    if e2e_ms is not None:
        q_pos = queue_ms if queue_ms is not None and queue_ms > 0.0 else 0.0
        exec_ms = e2e_ms - q_pos
        if exec_ms > 0.0:
            return exec_ms / 1000.0
    if role == "prefill":
        if prefill_ms is not None and prefill_ms > 0.0:
            return prefill_ms / 1000.0
    elif decode_ms is not None:
        stage_ms = (prefill_ms if prefill_ms is not None and prefill_ms > 0.0 else 0.0) + decode_ms
        if stage_ms > 0.0:
            return stage_ms / 1000.0
    if e2e_ms is not None and e2e_ms > 0.0:
        return e2e_ms / 1000.0
    return None


def _is_prefill_offload_ok(
    *,
    derived: dict[str, Any],
    summary_by_role: dict[str, Any],
    role_series: list[dict[str, Any]],
) -> bool:
    """Return True when disaggregated runs route at least 80% of requests through Prefill."""
    pd_ratio = _finite(derived.get("pd_decision_ratio"))
    if pd_ratio is not None:
        return pd_ratio >= 80.0
    p_sbr = summary_by_role.get("prefill") if isinstance(summary_by_role.get("prefill"), dict) else {}
    d_sbr = summary_by_role.get("decode") if isinstance(summary_by_role.get("decode"), dict) else {}
    p_rps = _summary_mean_or_scalar(p_sbr, "request_rate_rps")
    d_rps = _summary_mean_or_scalar(d_sbr, "request_rate_rps")
    if p_rps is None:
        p_vals = [v for p in role_series if (v := _finite(p.get("prefill_request_rate_rps"))) is not None]
        p_rps = (sum(p_vals) / len(p_vals)) if p_vals else None
    if d_rps is None:
        d_vals = [v for p in role_series if (v := _finite(p.get("decode_request_rate_rps"))) is not None]
        d_rps = (sum(d_vals) / len(d_vals)) if d_vals else None
    if p_rps is not None and d_rps is not None and d_rps > 0.0:
        return (p_rps / d_rps) >= 0.8
    return False


def _compute_server_scaled_burst_peaks(
    *,
    role: str,
    slot_items: list[dict[str, Any]],
    client_buckets: list[dict[str, Any]],
    w_by_bucket: list[float | None],
    p99_by_bucket: list[float | None],
    stroboscopic_thresh_s: float,
    width: float,
    num_buckets: int,
) -> list[float]:
    """Compute per-bucket peak concurrency from arrival bursts scaled to server execution time W_b."""
    peaks = [0.0] * num_buckets
    if role not in {"prefill", "worker"} or not slot_items or width <= 0.0 or num_buckets <= 0:
        return peaks

    eligible = [(w is not None and w > 0.0 and w < stroboscopic_thresh_s) for w in w_by_bucket]
    if not any(eligible):
        return peaks

    inflight_cap_by_b: dict[int, float] = {}
    for cb in client_buckets:
        if not isinstance(cb, dict):
            continue
        inf_max = _finite(cb.get("in_flight_max"))
        if inf_max is None or inf_max < 0.0:
            continue
        mid = _finite(cb.get("mid_seconds")) or 0.0
        idx = min(num_buckets - 1, max(0, int(mid / width)))
        prev = inflight_cap_by_b.get(idx)
        inflight_cap_by_b[idx] = inf_max if prev is None else max(prev, inf_max)

    items_by_b: list[list[tuple[float, float | None]]] = [[] for _ in range(num_buckets)]
    lat_by_b: list[list[float]] = [[] for _ in range(num_buckets)]
    for item in slot_items:
        if not isinstance(item, dict):
            continue
        start_s = _finite(item.get("start_s"))
        if start_s is None or start_s < 0.0:
            continue
        idx = min(num_buckets - 1, max(0, int(start_s / width)))
        if not eligible[idx]:
            continue
        if role == "prefill":
            ttft_ms = _finite(item.get("ttft_ms"))
            req_lat_s = ttft_ms / 1000.0 if ttft_ms is not None and ttft_ms > 0.0 else None
        else:
            end_s = _finite(item.get("end_s"))
            req_lat_s = (end_s - start_s) if end_s is not None and end_s > start_s else None
        items_by_b[idx].append((start_s, req_lat_s))
        if req_lat_s is not None:
            lat_by_b[idx].append(req_lat_s)

    events: list[tuple[float, int]] = []
    for idx in range(num_buckets):
        if not eligible[idx] or not items_by_b[idx]:
            continue
        w_b = w_by_bucket[idx]
        if w_b is None or w_b <= 0.0:
            continue
        p99_s = p99_by_bucket[idx]
        cap_s = p99_s if (p99_s is not None and p99_s > w_b) else (3.0 * w_b)

        lats = lat_by_b[idx]
        clip_b: float | None = None
        if len(lats) >= 3:
            med_lat = statistics.median(lats)
            if med_lat > 0.0:
                clip_b = 3.0 * med_lat
        clipped_lats = [min(lat, clip_b) if clip_b is not None else lat for lat in lats]
        mean_lat_b = (sum(clipped_lats) / len(clipped_lats)) if clipped_lats else None
        scale_b = min(1.0, w_b / mean_lat_b) if (mean_lat_b is not None and mean_lat_b > 0.0) else 1.0

        for start_s, req_lat_s in items_by_b[idx]:
            if req_lat_s is not None:
                eff_lat = min(req_lat_s, clip_b) if clip_b is not None else req_lat_s
                dur_s = min(req_lat_s, cap_s, eff_lat * scale_b)
            else:
                dur_s = min(cap_s, w_b)
            if dur_s <= 0.0:
                continue
            events.append((start_s, 1))
            events.append((start_s + dur_s, -1))

    if not events:
        return peaks

    # Sort end events (-1) strictly before start events (+1) at identical timestamps.
    events.sort(key=lambda e: (e[0], e[1]))
    active = 0
    for ts_s, delta in events:
        active += delta
        if delta > 0:
            ev_idx = min(num_buckets - 1, max(0, int(ts_s / width)))
            if eligible[ev_idx] and active > peaks[ev_idx]:
                peaks[ev_idx] = float(active)

    for idx, cap in inflight_cap_by_b.items():
        if peaks[idx] > cap:
            peaks[idx] = float(cap)
    return peaks


def _nixl_eff_bw_retention_ratio(coupling_buckets: list[dict[str, Any]]) -> float | None:
    """Return high-load vs low-load effective bandwidth retention ratio across coupling buckets."""
    eff_buckets: list[tuple[float, float]] = []
    for bucket in coupling_buckets:
        if not isinstance(bucket, dict):
            continue
        ebw = _finite(bucket.get("effective_bw_gbps"))
        if ebw is None or ebw <= 0.0:
            continue
        sc = _finite(bucket.get("sample_count"))
        weight = sc if (sc is not None and sc > 0.0) else 1.0
        eff_buckets.append((ebw, weight))

    if len(eff_buckets) < 2:
        return None

    total_n = sum(w for _, w in eff_buckets)
    if len(eff_buckets) >= 3 and eff_buckets[-1][1] < 2.0 and total_n >= 8.0:
        high_buckets = eff_buckets[-2:]
        low_buckets = eff_buckets[:-2]
    else:
        high_buckets = eff_buckets[-1:]
        low_buckets = eff_buckets[:-1]

    def _wmean(items: list[tuple[float, float]]) -> float:
        total_w = sum(w for _, w in items)
        return sum(ebw * w for ebw, w in items) / total_w

    eff_high = _wmean(high_buckets)
    low_wmean = _wmean(low_buckets)
    first_low = (
        next((ebw for ebw, w in low_buckets if w >= 2.0), low_buckets[0][0]) if total_n >= 8.0 else low_buckets[0][0]
    )
    eff_ref = max(low_wmean, first_low)
    return round(eff_high / eff_ref, 3) if eff_ref > 0.0 else None


def _is_nixl_bandwidth_saturated(
    *,
    summary: dict[str, Any],
    coupling_buckets: list[dict[str, Any]],
    per_pod: dict[str, Any] | None,
    has_series: bool,
) -> tuple[bool, float | None]:
    """Return ``(is_saturated, eff_bw_retention_ratio)`` using contention-aware NIXL rules."""
    kv_share = _finite(summary.get("kv_transfer_share_ttft_pct"))
    lat_p99 = _finite(summary.get("latency_p99_ms"))
    tail_amp = _finite(summary.get("tail_amplification"))
    slope = _finite(summary.get("bw_latency_slope_ratio"))
    agg_p95 = _finite(summary.get("agg_bw_p95_gbps"))
    agg_max = _finite(summary.get("agg_bw_max_gbps"))
    eff_bw = _finite(summary.get("effective_bw_gbps"))
    conc = _finite(summary.get("concurrent_transfers_mean"))
    sample_count = int(_finite(summary.get("active_sample_count")) or 0)
    if sample_count == 0 and eff_bw is None:
        sample_count = sum(int(_finite(b.get("sample_count")) or 0) for b in coupling_buckets if isinstance(b, dict))

    retention = _nixl_eff_bw_retention_ratio(coupling_buckets)

    # Node-normalized load & concurrency when per_pod reports >= 2 distinct active nodes.
    node_peaks: dict[str, float] = {}
    node_means: dict[str, float] = {}
    pods = (per_pod.get("pods") if isinstance(per_pod, dict) else None) or []
    for pod in pods:
        if not isinstance(pod, dict):
            continue
        p_mean = _finite(pod.get("mean_gbps"))
        p_peak = _finite(pod.get("peak_gbps"))
        if not ((p_mean is not None and p_mean > 0.0) or (p_peak is not None and p_peak > 0.0)):
            continue
        raw_node = pod.get("node")
        if not isinstance(raw_node, str) or not raw_node.strip():
            continue
        node_key = raw_node.strip()
        pod_peak = max(0.0, p_peak if p_peak is not None else (p_mean or 0.0))
        pod_mean = max(0.0, p_mean if p_mean is not None else 0.0)
        node_peaks[node_key] = node_peaks.get(node_key, 0.0) + pod_peak
        node_means[node_key] = node_means.get(node_key, 0.0) + pod_mean

    if len(node_peaks) >= 2 and max(node_peaks.values()) > 0.0:
        peak_load: float | None = max(node_peaks.values())
        p95_load: float | None = (
            peak_load * (agg_p95 / agg_max)
            if (agg_max is not None and agg_max > 0.0 and agg_p95 is not None)
            else peak_load
        )
        total_pod_mean = sum(node_means.values())
        if conc is not None:
            eff_conc: float | None = (
                conc * (max(node_means.values()) / total_pod_mean) if total_pod_mean > 0.0 else conc / len(node_peaks)
            )
        else:
            eff_conc = None
    else:
        peak_load = agg_max
        p95_load = agg_p95 if agg_p95 is not None else agg_max
        eff_conc = conc

    if eff_bw is not None and eff_bw > 0.0:
        peak_eff_ratio: float | None = (peak_load / eff_bw) if peak_load is not None else None
        p95_eff_ratio: float | None = (p95_load / eff_bw) if p95_load is not None else None
    else:
        peak_eff_ratio = None
        p95_eff_ratio = None

    has_multi_samples = (sample_count >= 2) or (
        not has_series and agg_p95 is not None and agg_max is not None and agg_max > 0.0
    )
    has_plateau = (
        has_multi_samples
        and agg_max is not None
        and agg_max > 0.0
        and agg_p95 is not None
        and (agg_p95 / agg_max) >= 0.90
    )

    has_latency_impact = (kv_share is not None and kv_share >= 20.0) or (lat_p99 is not None and lat_p99 >= 50.0)

    # Mode 1: Effective BW degrades under higher load
    eff_bw_degraded = retention is not None and (
        (
            retention <= 0.75
            and ((peak_eff_ratio is not None and peak_eff_ratio >= 0.35) or (eff_conc is not None and eff_conc >= 0.25))
        )
        or (
            retention <= 0.85
            and ((peak_eff_ratio is not None and peak_eff_ratio >= 0.85) or (eff_conc is not None and eff_conc >= 0.75))
            and ((slope is not None and slope >= 1.8) or (tail_amp is not None and tail_amp >= 2.5))
        )
    )

    # Mode 2a: Sustained wire-ceiling plateau with high overlap (no eff_bw climb contradiction)
    sustained_plateau_contention = (
        eff_bw is not None
        and eff_bw > 0.0
        and has_plateau
        and (
            (p95_eff_ratio is not None and p95_eff_ratio >= 0.75)
            or (peak_eff_ratio is not None and peak_eff_ratio >= 0.85)
            or (eff_conc is not None and eff_conc >= 0.75)
        )
        and (retention is None or retention <= 1.05)
        and (
            (
                kv_share is not None
                and kv_share >= 20.0
                and (
                    (lat_p99 is not None and lat_p99 >= 50.0)
                    or (tail_amp is not None and tail_amp >= 2.5)
                    or (slope is not None and slope >= 1.8)
                )
            )
            or (kv_share is None and lat_p99 is not None and lat_p99 >= 50.0)
            or (lat_p99 is not None and lat_p99 >= 50.0 and eff_bw < 32.0)
        )
    )

    # Mode 2b: Bursty/wave collapsed-effective-BW contention (eff_bw < 32 Gb/s across all buckets with >=1.5x overlap)
    collapsed_eff_bw_contention = (
        eff_bw is not None
        and 0.0 < eff_bw < 32.0
        and has_multi_samples
        and ((eff_conc is not None and eff_conc >= 1.5) or (peak_eff_ratio is not None and peak_eff_ratio >= 1.5))
        and (retention is None or retention <= 1.05)
        and (lat_p99 is not None and lat_p99 >= 50.0)
        and (kv_share is None or kv_share >= 20.0)
    )

    # Mode 3: Telemetry-degraded fallback when effective_bw_gbps is None
    no_eff_bw_fallback_saturated = eff_bw is None and (
        (
            kv_share is not None
            and kv_share >= 20.0
            and (
                (slope is not None and slope >= 1.8 and tail_amp is not None and tail_amp >= 2.5)
                or (has_plateau and lat_p99 is not None and lat_p99 >= 50.0)
            )
        )
        or (
            kv_share is None
            and has_plateau
            and lat_p99 is not None
            and lat_p99 >= 50.0
            and ((tail_amp is not None and tail_amp >= 2.5) or (slope is not None and slope >= 1.8))
        )
    )

    is_saturated = has_latency_impact and (
        eff_bw_degraded or sustained_plateau_contention or collapsed_eff_bw_contention or no_eff_bw_fallback_saturated
    )
    return is_saturated, retention


class ForensicsAnalyzer:
    """Deterministic 8-priority rule engine producing ``forensics.json``."""

    def analyze(
        self,
        task: SimulationTask,
        *,
        client_series: dict[str, Any],
        server_telemetry: dict[str, Any] | None = None,
        sessions_summary: dict[str, Any] | None = None,
        warmup_seconds: float | None = None,
        partial: bool = False,
        legacy: bool = False,
        pool_scope: bool = False,
    ) -> dict[str, Any]:
        options = task.simulation.backend_options
        eff_warmup = (
            float(warmup_seconds)
            if warmup_seconds is not None
            else float(client_series.get("warmup_seconds", options.get("warmup_seconds", 0.0)) or 0.0)
        )
        windows = client_series.get("windows") or {}
        if eff_warmup <= 0.0:
            steady = windows.get("full") or windows.get("profiling") or {}
        else:
            steady = windows.get("profiling") or windows.get("full") or {}
        full_win = windows.get("full") or steady

        server = sanitize_server_telemetry(server_telemetry) or {}
        server_available = server.get("status") == "available" and bool(server.get("series") or server.get("summary"))
        summary = server.get("summary") if isinstance(server.get("summary"), dict) else {}
        summary_by_role = server.get("summary_by_role") if isinstance(server.get("summary_by_role"), dict) else {}
        router = server.get("router") if isinstance(server.get("router"), dict) else {}
        derived = server.get("derived") if isinstance(server.get("derived"), dict) else {}
        per_pod = server.get("per_pod") if isinstance(server.get("per_pod"), list) else []
        srv_series = server.get("series") if isinstance(server.get("series"), list) else []
        role_series = server.get("role_series") if isinstance(server.get("role_series"), list) else []
        availability = server.get("availability") if isinstance(server.get("availability"), dict) else {}
        avail_metrics = availability.get("metrics") if isinstance(availability.get("metrics"), dict) else {}
        cache_config = server.get("cache_config") if isinstance(server.get("cache_config"), dict) else {}
        metric_sources = server.get("metric_sources") if isinstance(server.get("metric_sources"), dict) else {}
        components = server.get("components") if isinstance(server.get("components"), dict) else {}
        topology_mode = server.get("topology_mode") or "aggregated"
        is_disaggregated = topology_mode == "disaggregated"
        backend_name = str(task.simulation.backend or "").strip().lower()

        has_prefill_role_lat_series = any(
            isinstance(pt, dict)
            and any(
                str(k).startswith("prefill_")
                and str(k)[len("prefill_") :].startswith(_ROLE_LATENCY_PREFIXES)
                and _nonneg(pt.get(k)) is not None
                for k in pt
            )
            for pt in role_series
        )
        has_decode_role_lat_series = any(
            isinstance(pt, dict)
            and any(
                str(k).startswith("decode_")
                and str(k)[len("decode_") :].startswith(_ROLE_LATENCY_PREFIXES)
                and _nonneg(pt.get(k)) is not None
                for k in pt
            )
            for pt in role_series
        )
        has_role_separated_latency = (
            metric_sources.get("vllm_stage_latencies") == "role_separated"
            or (
                _role_dict_has_latency(summary_by_role.get("prefill"))
                and _role_dict_has_latency(summary_by_role.get("decode"))
            )
            or (has_prefill_role_lat_series and has_decode_role_lat_series)
        )
        derived_role_summary = derived.get("role_summary") if isinstance(derived.get("role_summary"), dict) else {}
        has_prefill_role = (
            any(
                isinstance(p, dict)
                and not is_client_job_pod(p.get("pod"))
                and str(p.get("role") or "").strip().lower() == "prefill"
                for p in per_pod
            )
            or any(
                isinstance(pt, dict) and any(str(k).startswith("prefill_") and pt.get(k) is not None for k in pt)
                for pt in role_series
            )
            or bool(derived_role_summary.get("prefill"))
            or bool(summary_by_role.get("prefill"))
            or bool(components.get("prefill"))
        )
        has_decode_role = (
            any(
                isinstance(p, dict)
                and not is_client_job_pod(p.get("pod"))
                and str(p.get("role") or "").strip().lower() == "decode"
                for p in per_pod
            )
            or any(
                isinstance(pt, dict) and any(str(k).startswith("decode_") and pt.get(k) is not None for k in pt)
                for pt in role_series
            )
            or bool(derived_role_summary.get("decode"))
            or bool(summary_by_role.get("decode"))
            or bool(components.get("decode"))
        )
        has_both_pd_roles = has_prefill_role and has_decode_role
        is_legacy_pooled_pd = is_disaggregated and has_both_pd_roles and not has_role_separated_latency

        error_rate_slo = _finite(options.get("error_rate_slo"))
        eff_error_slo = error_rate_slo if error_rate_slo is not None else 5.0
        ttft_slo_s = _finite(options.get("ttft_slo"))
        tpot_slo_s = _finite(options.get("tpot_slo"))
        e2e_slo_s = _finite(options.get("e2e_slo"))
        ttft_slo_ms = ttft_slo_s * 1000.0 if ttft_slo_s is not None else None
        tpot_slo_ms = tpot_slo_s * 1000.0 if tpot_slo_s is not None else None
        e2e_slo_ms = e2e_slo_s * 1000.0 if e2e_slo_s is not None else None

        req_count = int(steady.get("request_count") or 0)
        succ_count = int(steady.get("successful_requests") or 0)
        err_rate_pct = _finite(steady.get("error_rate_pct")) or 0.0
        attainment_pct = _finite(steady.get("slo_attainment_pct")) or 0.0
        ttft_dist = steady.get("ttft_ms") or {}
        ttft_min = _finite(ttft_dist.get("min"))
        ttft_p50 = _finite(ttft_dist.get("p50"))
        ttft_avg = _finite(ttft_dist.get("avg"))
        if ttft_avg is None:
            ttft_avg = _finite(ttft_dist.get("mean"))
        ttft_p90 = _finite(ttft_dist.get("p90"))
        ttft_p99 = _finite(ttft_dist.get("p99"))
        ttft_max = _finite(ttft_dist.get("max"))
        tpot_p90 = _finite((steady.get("tpot_ms") or {}).get("p90"))
        e2e_dist = steady.get("e2e_ms") or {}
        e2e_avg = _finite(e2e_dist.get("avg"))
        if e2e_avg is None:
            e2e_avg = _finite(e2e_dist.get("mean"))
        e2e_p90 = _finite(e2e_dist.get("p90"))
        e2e_max = _finite(e2e_dist.get("max"))
        drift_p90 = _finite((steady.get("drift_ms") or {}).get("p90"))

        # Filter server series to steady-state window where timestamps align
        origin_epoch = _finite(client_series.get("origin_epoch"))
        if origin_epoch is None:
            origin_epoch = _parse_iso_ts((server.get("window") or {}).get("start"))
        if origin_epoch is None:
            for pt in srv_series:
                candidate = _parse_iso_ts(pt.get("timestamp"))
                if candidate is not None:
                    origin_epoch = candidate
                    break
        steady_srv_points = []
        for pt in srv_series:
            ts = _parse_iso_ts(pt.get("timestamp"))
            if origin_epoch is not None and ts is not None and eff_warmup > 0 and (ts - origin_epoch) < eff_warmup:
                continue
            steady_srv_points.append(pt)
        if not steady_srv_points:
            steady_srv_points = srv_series

        steady_role_points = []
        for pt in role_series:
            if not isinstance(pt, dict):
                continue
            ts = _parse_iso_ts(pt.get("timestamp"))
            if origin_epoch is not None and ts is not None and eff_warmup > 0 and (ts - origin_epoch) < eff_warmup:
                continue
            steady_role_points.append(pt)
        if not steady_role_points:
            steady_role_points = [pt for pt in role_series if isinstance(pt, dict)]

        # Pod skew & routing cache view (engine worker/prefill/decode pods only; exclude client jobs and EPP)
        engine_pods = [
            p
            for p in per_pod
            if isinstance(p, dict)
            and not is_client_job_pod(p.get("pod"))
            and not is_epp_pod(p.get("pod"), p.get("role"))
        ]
        raw_step = _finite(server.get("step_seconds"))
        step_seconds = max(1.0, raw_step if raw_step is not None and raw_step > 0.0 else 5.0)
        raw_marginal_inputs: dict[str, Any] = {}
        ttft_window_summary = (
            server.get("ttft_window_summary") if isinstance(server.get("ttft_window_summary"), dict) else None
        )
        stage_latency_breakdown = self._build_stage_latency_breakdown(
            server_available=server_available,
            topology_mode=topology_mode,
            summary=summary,
            summary_by_role=summary_by_role,
            derived=derived,
            derived_role_summary=derived_role_summary,
            router=router,
            srv_series=srv_series,
            role_series=role_series,
            steady_srv_points=steady_srv_points,
            steady_role_points=steady_role_points,
            steady=steady,
            client_series=client_series,
            eff_warmup=eff_warmup,
            origin_epoch=origin_epoch,
            step_seconds=step_seconds,
            is_disaggregated=is_disaggregated,
            has_role_separated_latency=has_role_separated_latency,
            is_legacy_pooled_pd=is_legacy_pooled_pd,
            per_pod=per_pod,
            raw_marginal_out=raw_marginal_inputs,
            ttft_window_summary=ttft_window_summary,
            pool_scope=pool_scope,
        )
        slb_primary_key = stage_latency_breakdown.get("primary_slice")
        slb_primary = (
            stage_latency_breakdown.get(slb_primary_key) if slb_primary_key in {"p50", "p90", "mean"} else {}
        ) or {}
        slb_p50 = stage_latency_breakdown.get("p50") or {}
        slb_mean = stage_latency_breakdown.get("mean") or {}
        slb_p90 = stage_latency_breakdown.get("p90") or {}
        slb_dom_e2e = stage_latency_breakdown.get("dominant_e2e_stage")
        slb_dom_ttft = stage_latency_breakdown.get("dominant_ttft_stage")
        slb_shift = stage_latency_breakdown.get("peak_window_shift") or {}
        slb_source = stage_latency_breakdown.get("source")
        duration_seconds = float(client_series.get("duration_seconds") or 0.0)
        pd_role_ctx = self._build_pd_role_context(
            is_disaggregated=is_disaggregated,
            has_role_separated_latency=has_role_separated_latency,
            is_legacy_pooled_pd=is_legacy_pooled_pd,
            role_breakdown=stage_latency_breakdown.get("role_breakdown"),
            steady_role_points=steady_role_points,
            summary_by_role=summary_by_role,
            derived_role_summary=derived_role_summary,
            engine_pods=engine_pods,
            components=components,
            duration_seconds=duration_seconds,
        )

        kv_vals = [
            _finite(pt.get("kv_cache_usage_percent"))
            for pt in steady_srv_points
            if _finite(pt.get("kv_cache_usage_percent")) is not None
        ]
        kv_peak_pct = max([v for v in kv_vals if v is not None], default=_stat_max(summary, "kv_cache_usage_percent"))
        kv_high_frac = sum(1 for v in kv_vals if v is not None and v >= 90.0) / len(kv_vals) if kv_vals else 0.0

        wait_vals = [
            _finite(pt.get("queue_depth")) for pt in steady_srv_points if _finite(pt.get("queue_depth")) is not None
        ]
        waiting_sustained_frac = (
            sum(1 for v in wait_vals if v is not None and v > 0.0) / len(wait_vals) if wait_vals else 0.0
        )
        queue_depth_max = (
            max((v for v in wait_vals if v is not None), default=None)
            if wait_vals
            else _stat_max(summary, "queue_depth")
        )
        if queue_depth_max is None:
            queue_depth_max = _stat_mean(summary, "queue_depth") or 0.0
        pooled_queue_depth_mean = _stat_mean(summary, "queue_depth")

        preempt_rate = _stat_mean(summary, "vllm_preemptions_per_second") or 0.0
        preempt_series_vals = [
            _finite(pt.get("vllm_preemptions_total"))
            for pt in srv_series
            if _finite(pt.get("vllm_preemptions_total")) is not None
        ]
        total_preemptions = (
            max(0.0, preempt_series_vals[-1] - preempt_series_vals[0])
            if len(preempt_series_vals) >= 2
            else (preempt_rate * duration_seconds)
        )
        nixl_failed_rate = _stat_mean(summary, "nixl_failed_transfer_rate_rps") or 0.0
        nixl_failed_transfers = nixl_failed_rate * duration_seconds

        # In disaggregated P/D runs, check per-role metrics too so saturated P or D isn't masked by pooling.
        eff_kv_peak_pct = kv_peak_pct
        eff_kv_high_frac = kv_high_frac
        eff_total_preemptions = total_preemptions
        eff_waiting_sustained_frac = waiting_sustained_frac
        eff_queue_depth_mean = pooled_queue_depth_mean
        eff_queue_depth_max = queue_depth_max
        if pd_role_ctx is not None:
            p_ctx, d_ctx = pd_role_ctx["prefill"], pd_role_ctx["decode"]
            role_kv_peaks = [
                v for v in (kv_peak_pct, p_ctx.get("kv_peak_pct"), d_ctx.get("kv_peak_pct")) if v is not None
            ]
            if role_kv_peaks:
                eff_kv_peak_pct = max(role_kv_peaks)
            role_kv_fracs = [
                v for v in (kv_high_frac, p_ctx.get("kv_high_frac"), d_ctx.get("kv_high_frac")) if v is not None
            ]
            if role_kv_fracs:
                eff_kv_high_frac = max(role_kv_fracs)
            role_preempt_sum = (p_ctx.get("preemptions") or 0.0) + (d_ctx.get("preemptions") or 0.0)
            eff_total_preemptions = max(total_preemptions, role_preempt_sum)

            role_wait_fracs = [
                v
                for v in (
                    waiting_sustained_frac,
                    p_ctx.get("waiting_sustained_frac"),
                    d_ctx.get("waiting_sustained_frac"),
                )
                if v is not None
            ]
            if role_wait_fracs:
                eff_waiting_sustained_frac = max(role_wait_fracs)
            role_wait_means = [
                v
                for v in (pooled_queue_depth_mean, p_ctx.get("waiting_mean"), d_ctx.get("waiting_mean"))
                if v is not None
            ]
            if role_wait_means:
                eff_queue_depth_mean = max(role_wait_means)
            role_wait_maxes = [
                v for v in (queue_depth_max, p_ctx.get("waiting_max"), d_ctx.get("waiting_max")) if v is not None
            ]
            if role_wait_maxes:
                eff_queue_depth_max = max(role_wait_maxes)

        queue_backlog = eff_waiting_sustained_frac >= 0.25 or ((eff_queue_depth_mean or 0.0) > 1.0)

        accel_util = _stat_mean(summary, "gpu_utilization_percent")
        if is_legacy_pooled_pd:
            # Corrupted pooled P/D histograms must never leak into Rules 4/5/6 or TTFT shares
            vllm_queue_p90 = None
            vllm_prefill_p90 = None
            vllm_decode_p90 = None
            vllm_ttft_p90 = None
            ttft_denom = ttft_p90
            queue_wait_share = None
            prefill_share = None
            decode_share = None
            prefill_stage_share = None
        else:
            vllm_queue_p90 = _stat_mean(summary, "vllm_queue_time_p90_ms") or _stat_mean(
                summary, "vllm_queue_time_p50_ms"
            )
            vllm_prefill_p90 = _stat_mean(summary, "vllm_prefill_time_p90_ms") or _stat_mean(
                summary, "vllm_prefill_time_p50_ms"
            )
            vllm_decode_p90 = _stat_mean(summary, "vllm_decode_time_p90_ms") or _stat_mean(
                summary, "vllm_decode_time_p50_ms"
            )
            vllm_ttft_p90 = _stat_mean(summary, "vllm_ttft_p90_ms")
            ttft_denom = vllm_ttft_p90 or ttft_p90
            queue_wait_share = (
                (vllm_queue_p90 / ttft_denom)
                if (vllm_queue_p90 is not None and ttft_denom and ttft_denom > 0)
                else None
            )
            prefill_share = (
                (vllm_prefill_p90 / ttft_denom)
                if (vllm_prefill_p90 is not None and ttft_denom and ttft_denom > 0)
                else None
            )
            decode_share = (
                (vllm_decode_p90 / (vllm_prefill_p90 + vllm_decode_p90))
                if (
                    vllm_decode_p90 is not None
                    and vllm_prefill_p90 is not None
                    and (vllm_prefill_p90 + vllm_decode_p90) > 0
                )
                else None
            )
            prefill_stage_share = (1.0 - decode_share) if decode_share is not None else None

        skew_role: str | None = None
        pod_skew_is_triggered = False
        pod_skew_detail: dict[str, Any] = {}
        if pd_role_ctx is not None:
            p_ctx_skew = pd_role_ctx["prefill"]
            d_ctx_skew = pd_role_ctx["decode"]
            p_skew = p_ctx_skew.get("pod_skew_ratio")
            d_skew = d_ctx_skew.get("pod_skew_ratio")
            if p_skew is not None or d_skew is not None:
                pod_skew_ratio = max(v for v in (p_skew, d_skew) if v is not None)
                p_trig = pod_skew_triggered(
                    p_skew, p_ctx_skew.get("pod_skew_count"), p_ctx_skew.get("pod_skew_total_load")
                )
                d_trig = pod_skew_triggered(
                    d_skew, d_ctx_skew.get("pod_skew_count"), d_ctx_skew.get("pod_skew_total_load")
                )
                pod_skew_is_triggered = p_trig or d_trig
                if p_trig and d_trig:
                    skew_role = "both"
                elif d_trig:
                    skew_role = "decode"
                elif p_trig:
                    skew_role = "prefill"
            else:
                pod_skew_ratio, skew_cnt, skew_load, skew_mm, skew_split = _calc_pod_skew_stats(
                    engine_pods, allow_running_fallback=False
                )
                pod_skew_is_triggered = pod_skew_triggered(pod_skew_ratio, skew_cnt, skew_load)
                pod_skew_detail = {"count": skew_cnt, "max_min_ratio": skew_mm, "top2_share": skew_split}
        else:
            pod_skew_ratio, skew_cnt, skew_load, skew_mm, skew_split = _calc_pod_skew_stats(
                engine_pods, allow_running_fallback=True
            )
            pod_skew_is_triggered = pod_skew_triggered(pod_skew_ratio, skew_cnt, skew_load)
            pod_skew_detail = {"count": skew_cnt, "max_min_ratio": skew_mm, "top2_share": skew_split}

        epp_expected_hit = _finite(derived.get("avoided_prefill_ratio"))
        prefix_hit_mean_pct = _stat_mean(summary, "prefix_cache_hit_percent")
        role_src_rows = (
            derived.get("prompt_tokens_by_role_source")
            if isinstance(derived.get("prompt_tokens_by_role_source"), list)
            else []
        )
        p_src_row = next(
            (r for r in role_src_rows if isinstance(r, dict) and str(r.get("role") or "").strip().lower() == "prefill"),
            None,
        )
        d_src_row = next(
            (r for r in role_src_rows if isinstance(r, dict) and str(r.get("role") or "").strip().lower() == "decode"),
            None,
        )
        is_pd_scope = is_disaggregated and (has_prefill_role or p_src_row is not None)
        is_pd_canonical = metric_sources.get("pd_canonical_metrics") == "role_separated"
        p_sbr = summary_by_role.get("prefill") if isinstance(summary_by_role.get("prefill"), dict) else {}
        p_drv = derived_role_summary.get("prefill") if isinstance(derived_role_summary.get("prefill"), dict) else {}

        if is_pd_scope:
            prefill_source_hit_pct: float | None = None
            if p_src_row is not None:
                p_tot = _finite(p_src_row.get("total_tokens"))
                if p_tot is not None and p_tot > 0.0:
                    p_lc_tok = _finite(p_src_row.get("local_cache_tokens")) or 0.0
                    p_ek_tok = _finite(p_src_row.get("external_kv_tokens")) or 0.0
                    prefill_source_hit_pct = (p_lc_tok + p_ek_tok) / p_tot * 100.0

            prefill_local_cache_share = 1.0
            if p_src_row is not None and d_src_row is not None:
                p_lc = _finite(p_src_row.get("local_cache_tokens")) or 0.0
                d_lc = _finite(d_src_row.get("local_cache_tokens")) or 0.0
                if (p_lc + d_lc) > 0.0:
                    prefill_local_cache_share = p_lc / (p_lc + d_lc)

            vllm_actual_hit = next(
                (
                    val
                    for val in (
                        _stat_mean(p_sbr, "prefix_cache_hit_percent"),
                        prefix_hit_mean_pct if is_pd_canonical else prefill_source_hit_pct,
                        _finite(p_drv.get("prefix_cache_hit_percent")),
                        prefix_hit_mean_pct,
                    )
                    if val is not None
                ),
                None,
            )
            rvc_engine_sent_tok_s = next(
                (
                    val
                    for val in (
                        _stat_mean(p_sbr, "input_token_rate_tps"),
                        _finite(p_drv.get("input_token_rate_tps")),
                        _stat_mean(summary, "input_token_rate_tps"),
                    )
                    if val is not None
                ),
                None,
            )
            rvc_engine_fresh_tok_s = next(
                (
                    val
                    for val in (
                        _stat_mean(p_sbr, "engine_prompt_local_compute_tps"),
                        _finite(p_drv.get("engine_prompt_local_compute_tps")),
                        _stat_mean(summary, "engine_prompt_local_compute_tps"),
                    )
                    if val is not None
                ),
                None,
            )
            raw_summary_cached_tps = _stat_mean(summary, "engine_prompt_local_cache_tps")
            scaled_cached_tps = (
                raw_summary_cached_tps
                if is_pd_canonical or raw_summary_cached_tps is None
                else raw_summary_cached_tps * prefill_local_cache_share
            )
            rvc_engine_cached_tok_s = next(
                (
                    val
                    for val in (
                        _stat_mean(p_sbr, "engine_prompt_local_cache_tps"),
                        _finite(p_drv.get("engine_prompt_local_cache_tps")),
                        scaled_cached_tps,
                    )
                    if val is not None
                ),
                None,
            )
            rvc_engine_recomputed_tok_s = next(
                (
                    val
                    for val in (
                        _stat_mean(p_sbr, "engine_prompt_recomputed_tps"),
                        _stat_mean(summary, "engine_prompt_recomputed_tps"),
                    )
                    if val is not None
                ),
                None,
            )
        else:
            vllm_actual_hit = prefix_hit_mean_pct
            rvc_engine_sent_tok_s = _stat_mean(summary, "input_token_rate_tps")
            rvc_engine_fresh_tok_s = _stat_mean(summary, "engine_prompt_local_compute_tps")
            rvc_engine_cached_tok_s = _stat_mean(summary, "engine_prompt_local_cache_tps")
            rvc_engine_recomputed_tok_s = _stat_mean(summary, "engine_prompt_recomputed_tps")

        cache_gap_pct = (
            (epp_expected_hit - vllm_actual_hit)
            if (epp_expected_hit is not None and vllm_actual_hit is not None)
            else None
        )

        # Observed deployment feature flags and config context for recommendations
        cpu_kv_peak_pct = _stat_max(summary, "cpu_cache_usage_percent")
        cpu_kv_offload_active = (
            avail_metrics.get("cpu_cache_usage_percent") == "available"
            or avail_metrics.get("kv_offload_bytes_per_second") == "available"
            or cpu_kv_peak_pct is not None
            or _stat_mean(summary, "cpu_cache_usage_percent") is not None
            or _stat_max(summary, "kv_offload_bytes_per_second") is not None
            or _stat_mean(summary, "kv_offload_bytes_per_second") is not None
            or (_finite(derived.get("offloaded_bytes")) or 0.0) > 0.0
            or (_finite(derived.get("restored_bytes")) or 0.0) > 0.0
            or (_finite(cache_config.get("cpu_capacity_tokens")) or 0.0) > 0.0
        )
        raw_engines = cache_config.get("engines")
        gpu_mem_vals = [
            val
            for engine in (raw_engines if isinstance(raw_engines, list) else [])
            if isinstance(engine, dict) and (val := _finite(engine.get("gpu_memory_utilization"))) is not None
        ]
        gpu_mem_util = max(gpu_mem_vals) if gpu_mem_vals else None
        prefix_hit_max = _stat_max(summary, "prefix_cache_hit_percent")
        local_cache_tps_max = _stat_max(summary, "engine_prompt_local_cache_tps")
        local_cache_tps_mean = _stat_mean(summary, "engine_prompt_local_cache_tps")
        prefix_caching_active = (
            avail_metrics.get("prefix_cache_hit_percent") == "available"
            or ((prefix_hit_max if prefix_hit_max is not None else prefix_hit_mean_pct) or 0.0) > 0.0
            or ((local_cache_tps_max if local_cache_tps_max is not None else local_cache_tps_mean) or 0.0) > 0.0
        )
        serving_pods = [
            p
            for p in engine_pods
            if str(p.get("role") or "").strip().lower() in {"", "worker", "model-server", "prefill", "decode"}
        ]
        serving_replica_count: int | None = len(serving_pods)
        if serving_replica_count == 0:
            ready_endpoints = _stat_max(router, "ready_endpoints")
            if ready_endpoints is None:
                ready_endpoints = _stat_mean(router, "ready_endpoints")
            if ready_endpoints is not None and ready_endpoints > 0.0:
                serving_replica_count = int(round(ready_endpoints))
            else:
                serving_replica_count = None
        epp_present = bool(router) or any(
            isinstance(p, dict) and is_epp_pod(p.get("pod"), p.get("role")) for p in per_pod
        )

        # Override Rule 4 queue metrics with total non-NIXL queue (Prefill + Decode excl. NIXL) in role-separated P/D
        if is_disaggregated and has_role_separated_latency:
            rb_r4 = stage_latency_breakdown.get("role_breakdown") or {}
            p_rb_r4 = rb_r4.get("prefill") if isinstance(rb_r4.get("prefill"), dict) else {}
            d_rb_r4 = rb_r4.get("decode") if isinstance(rb_r4.get("decode"), dict) else {}
            alpha_r4 = _finite(stage_latency_breakdown.get("pd_offload_ratio"))
            if alpha_r4 is None:
                alpha_r4 = 1.0
            p_q_mean_r4 = _finite(p_rb_r4.get("queue_mean_ms"))
            p_q_p90_eff_r4 = _effective_role_queue(
                _finite(p_rb_r4.get("queue_p90_ms")),
                p_q_mean_r4,
                "p90",
                _finite(p_rb_r4.get("ttft_p90_ms")),
                _finite(p_rb_r4.get("ttft_mean_ms")),
            )
            d_q_p90_excl_r4 = _finite(d_rb_r4.get("queue_excl_kv_p90_ms"))
            d_q_mean_excl_r4 = _finite(d_rb_r4.get("queue_excl_kv_mean_ms"))
            if p_q_p90_eff_r4 is not None or d_q_p90_excl_r4 is not None:
                vllm_queue_p90 = round(
                    (alpha_r4 * p_q_p90_eff_r4 if p_q_p90_eff_r4 is not None else 0.0) + (d_q_p90_excl_r4 or 0.0),
                    3,
                )
                r4_p90_denom = (
                    ttft_denom or _finite(slb_p90.get("server_ttft_ms")) or _finite(slb_p90.get("client_ttft_ms"))
                )
                queue_wait_share = (vllm_queue_p90 / r4_p90_denom) if (r4_p90_denom and r4_p90_denom > 0.0) else None
            elif p_q_mean_r4 is not None or d_q_mean_excl_r4 is not None:
                vllm_queue_p90 = round(
                    (alpha_r4 * p_q_mean_r4 if p_q_mean_r4 is not None else 0.0) + (d_q_mean_excl_r4 or 0.0),
                    3,
                )
                slb_mean_r4 = stage_latency_breakdown.get("mean") or {}
                r4_mean_denom = (
                    _finite(slb_mean_r4.get("server_ttft_ms"))
                    or _finite(slb_mean_r4.get("client_ttft_ms"))
                    or ttft_avg
                    or ttft_denom
                )
                queue_wait_share = (vllm_queue_p90 / r4_mean_denom) if (r4_mean_denom and r4_mean_denom > 0.0) else None

        queue_role = _classify_queue_role(pd_role_ctx) if is_disaggregated else None
        kv_role = _classify_kv_role(pd_role_ctx) if is_disaggregated else None
        d_ctx_q = pd_role_ctx["decode"] if pd_role_ctx is not None else {}
        p_ctx_q = pd_role_ctx["prefill"] if pd_role_ctx is not None else {}
        decode_queue_active = (d_ctx_q.get("waiting_sustained_frac") or 0.0) >= 0.25 or (
            d_ctx_q.get("waiting_mean") or 0.0
        ) >= 0.5
        p_gpu_util_q = p_ctx_q.get("gpu_util_mean")
        pd_decode_queued_ttft = (
            is_disaggregated
            and server_available
            and slb_source == "pd_pooled_fallback"
            and queue_role == "decode"
            and decode_queue_active
            and (p_ctx_q.get("waiting_sustained_frac") or 0.0) < 0.20
            and (p_gpu_util_q is None or p_gpu_util_q < 75.0)
        )

        # Evaluate 8 deterministic priority rules
        rules_evaluated: list[dict[str, Any]] = []
        triggered_code: str | None = None

        def _record_rule(
            priority: int,
            code: str,
            triggered: bool,
            thresholds: dict[str, Any],
            observed: dict[str, Any],
            reason: str,
        ) -> None:
            nonlocal triggered_code
            rules_evaluated.append(
                {
                    "priority": priority,
                    "code": code,
                    "triggered": triggered,
                    "thresholds": thresholds,
                    "observed": observed,
                    "reason": reason,
                }
            )
            if triggered and triggered_code is None:
                triggered_code = code

        # 1. error_saturation
        err_thresh = max(5.0, eff_error_slo)
        r1 = (req_count > 0 and succ_count == 0) or err_rate_pct >= err_thresh
        _record_rule(
            1,
            "error_saturation",
            r1,
            {"error_rate_pct_min": err_thresh, "successful_requests_min": 1},
            {"error_rate_pct": err_rate_pct, "successful_requests": succ_count, "request_count": req_count},
            (
                f"Error rate {err_rate_pct:.1f}% reached threshold {err_thresh:.1f}% "
                f"(successful: {succ_count}/{req_count})."
                if r1
                else "Error rate within acceptable threshold."
            ),
        )

        # 2. client_schedule_drift
        r2 = (
            drift_p90 is not None
            and drift_p90 > 500.0
            and (not server_available or not queue_backlog or (accel_util is not None and accel_util < 60.0))
        )
        _record_rule(
            2,
            "client_schedule_drift",
            r2,
            {"s_time_drift_p90_ms_gt": 500.0, "accel_util_lt": 60.0},
            {"s_time_drift_p90_ms": drift_p90, "queue_backlog": queue_backlog, "accel_util_pct": accel_util},
            (
                f"Client schedule drift P90 reached +{drift_p90:.0f} ms without server saturation."
                if r2
                else "Client replay schedule kept pace within tolerance."
            ),
        )

        # 3. kv_cache_eviction
        r3 = server_available and (eff_kv_high_frac >= 0.20 or eff_total_preemptions > 0 or nixl_failed_transfers > 0)
        r3_observed: dict[str, Any] = {
            "kv_peak_pct": eff_kv_peak_pct,
            "kv_high_fraction": round(eff_kv_high_frac, 3),
            "total_preemptions": round(eff_total_preemptions, 2),
            "nixl_failed_transfers": round(nixl_failed_transfers, 2),
        }
        if pd_role_ctx is not None:
            if kv_role is not None:
                r3_observed["kv_role"] = kv_role
            r3_observed["prefill_kv_peak_pct"] = pd_role_ctx["prefill"].get("kv_peak_pct")
            r3_observed["decode_kv_peak_pct"] = pd_role_ctx["decode"].get("kv_peak_pct")
        if r3:
            if kv_role is not None and pd_role_ctx is not None:
                d_kv_clause = _format_role_kv_clause(pd_role_ctx["decode"])
                p_kv_clause = _format_role_kv_clause(pd_role_ctx["prefill"])
                role_parts = []
                if d_kv_clause:
                    role_parts.append(f"Decode (D): {d_kv_clause}")
                if p_kv_clause:
                    role_parts.append(f"Prefill (P): {p_kv_clause}")
                detail = f" ({'; '.join(role_parts)})" if role_parts else ""
                r3_reason = f"{_role_display_label(kv_role)} KV cache pressure{detail} caused eviction/recompute."
            else:
                r3_reason = (
                    f"KV cache pressure (peak {eff_kv_peak_pct or 0:.1f}%, high fraction "
                    f"{eff_kv_high_frac * 100:.0f}%, preemptions {eff_total_preemptions:.0f}) "
                    "caused eviction/recompute."
                )
        else:
            r3_reason = "No sustained KV cache eviction pressure observed."
        _record_rule(
            3,
            "kv_cache_eviction",
            r3,
            {"kv_peak_sustained_fraction_gte": 0.20, "kv_threshold_pct": 90.0, "preemptions_gt": 0},
            r3_observed,
            r3_reason,
        )

        # 4. queue_bound
        # Prometheus histogram_quantile over the lowest le="0.3" bucket linearly interpolates
        # 0ms queue wait up to 150ms p50 / 270ms p90 even when zero requests actually queued.
        # Only attribute queue_bound from queue_wait_share when queue time is genuinely above
        # bucket-floor quantization AND either queue depth > 0 or client TTFT breaches SLO/1000ms.
        ttft_breach_ms = ttft_slo_ms if ttft_slo_ms is not None else 1000.0
        queue_share_real = (
            queue_wait_share is not None
            and queue_wait_share >= 0.45
            and (vllm_queue_p90 or 0.0) >= 500.0
            and (eff_queue_depth_max > 0.0 or (ttft_p90 is not None and ttft_p90 > ttft_breach_ms))
        )
        r4 = server_available and (eff_waiting_sustained_frac >= 0.50 or queue_share_real)
        r4_slice = slb_p90 if (slb_p90.get("available") and slb_p90.get("queue_time_ms") is not None) else slb_primary
        if is_disaggregated and has_role_separated_latency and vllm_queue_p90 is not None and queue_role != "prefill":
            r4_queue_ms = vllm_queue_p90
            r4_queue_share_e2e = None
            r4_queue_share_ttft = round(queue_wait_share * 100.0, 1) if queue_wait_share is not None else None
        else:
            r4_queue_ms = r4_slice.get("queue_time_ms")
            r4_queue_share_e2e = (r4_slice.get("share_of_e2e_pct") or {}).get("queue_time")
            r4_queue_share_ttft = (r4_slice.get("share_of_ttft_pct") or {}).get("queue_time")
        r4_reported_wait_frac = eff_waiting_sustained_frac
        if pd_role_ctx is not None and queue_role in {"prefill", "decode"}:
            role_w_frac = pd_role_ctx[queue_role].get("waiting_sustained_frac")
            if role_w_frac is not None:
                r4_reported_wait_frac = role_w_frac
        if r4:
            q_ttft_pct = (
                r4_queue_share_ttft
                if r4_queue_share_ttft is not None
                else ((queue_wait_share * 100.0) if queue_wait_share is not None else None)
            )
            e2e_note = f", {r4_queue_share_e2e:.1f}% of E2E" if r4_queue_share_e2e is not None else ""
            if queue_role is not None and pd_role_ctx is not None:
                d_clause = _format_role_wait_clause(pd_role_ctx["decode"], include_queue_ms=True)
                p_clause = _format_role_wait_clause(pd_role_ctx["prefill"], include_queue_ms=True)
                role_clauses = []
                if d_clause:
                    role_clauses.append(f"Decode waiting: {d_clause}")
                if p_clause:
                    role_clauses.append(f"Prefill waiting: {p_clause}")
                q_time_note = ""
                if r4_queue_ms is not None:
                    q_pct_note = f", {q_ttft_pct:.1f}% of TTFT" if q_ttft_pct is not None else ""
                    q_time_note = f"; Queue Time {r4_queue_ms:.0f} ms{q_pct_note}{e2e_note}"
                prefix = (
                    "Requests queued across both Prefill & Decode (P/D) pods in vLLM"
                    if queue_role == "both"
                    else f"Requests queued on {_role_display_label(queue_role)} pods in vLLM"
                )
                r4_reason = f"{prefix} ({'; '.join(role_clauses)}{q_time_note})."
            elif r4_queue_ms is None:
                r4_reason = (
                    f"Requests queued in vLLM ({r4_reported_wait_frac * 100:.0f}% of samples waiting; "
                    f"peak depth {eff_queue_depth_max:.0f})."
                )
            elif r4_reported_wait_frac > 0.0:
                q_pct_note = f", {q_ttft_pct:.1f}% of TTFT" if q_ttft_pct is not None else ""
                r4_reason = (
                    f"Requests queued in vLLM ({r4_reported_wait_frac * 100:.0f}% of samples waiting; "
                    f"Queue Time {r4_queue_ms:.0f} ms{q_pct_note}{e2e_note})."
                )
            else:
                r4_reason = (
                    f"vLLM queue wait dominated TTFT (Queue Time {r4_queue_ms:.0f} ms, "
                    f"{q_ttft_pct or 0.0:.1f}% of TTFT{e2e_note})."
                )
        else:
            r4_reason = "Server admission queue did not dominate latency."
        r4_observed: dict[str, Any] = {
            "queue_wait_share": round(queue_wait_share, 3) if queue_wait_share is not None else None,
            "vllm_queue_p90_ms": round(vllm_queue_p90, 2) if vllm_queue_p90 is not None else None,
            "waiting_sustained_fraction": round(r4_reported_wait_frac, 3),
            "queue_depth_mean": round(eff_queue_depth_mean, 3) if eff_queue_depth_mean is not None else None,
            "queue_depth_max": round(eff_queue_depth_max, 3),
            "queue_share_of_e2e_pct": r4_queue_share_e2e,
            "queue_share_of_ttft_pct": r4_queue_share_ttft,
            "dominant_ttft_stage": slb_dom_ttft,
            "peak_window_shift_detected": bool(slb_shift.get("detected")),
        }
        if pd_role_ctx is not None:
            if queue_role is not None:
                r4_observed["queue_role"] = queue_role
            r4_observed["prefill_waiting_sustained_fraction"] = pd_role_ctx["prefill"].get("waiting_sustained_frac")
            r4_observed["decode_waiting_sustained_fraction"] = pd_role_ctx["decode"].get("waiting_sustained_frac")
            r4_observed["prefill_waiting_mean"] = pd_role_ctx["prefill"].get("waiting_mean")
            r4_observed["decode_waiting_mean"] = pd_role_ctx["decode"].get("waiting_mean")
        _record_rule(
            4,
            "queue_bound",
            r4,
            {
                "queue_wait_share_gte": 0.45,
                "vllm_queue_p90_ms_gte": 500.0,
                "waiting_sustained_fraction_gte": 0.50,
            },
            r4_observed,
            r4_reason,
        )

        # 5. prefill_bound
        ttft_ratio = (ttft_p90 / e2e_p90) if (ttft_p90 is not None and e2e_p90 and e2e_p90 > 0) else None
        slb_e2e_slice = (
            slb_p90
            if (
                slb_p90.get("available")
                and any(
                    (slb_p90.get("share_of_e2e_pct") or {}).get(k) is not None for k in ("decode_time", "prefill_time")
                )
            )
            else slb_primary
            if (
                slb_primary.get("available")
                and any(
                    (slb_primary.get("share_of_e2e_pct") or {}).get(k) is not None
                    for k in ("decode_time", "prefill_time")
                )
            )
            else slb_p50
        )
        slb_e2e_shares = slb_e2e_slice.get("share_of_e2e_pct") or {}
        decode_e2e_pct = _finite(slb_e2e_shares.get("decode_time"))
        prefill_e2e_pct = _finite(slb_e2e_shares.get("prefill_time"))
        if decode_e2e_pct is None:
            if decode_share is not None:
                decode_e2e_pct = round(decode_share * 100.0, 1)
            elif ttft_ratio is not None:
                decode_e2e_pct = round(max(0.0, 1.0 - ttft_ratio) * 100.0, 1)
        if prefill_e2e_pct is None:
            if prefill_stage_share is not None:
                prefill_e2e_pct = round(prefill_stage_share * 100.0, 1)
            elif stage_latency_breakdown.get("source") != "server_telemetry" and ttft_ratio is not None:
                prefill_e2e_pct = round(ttft_ratio * 100.0, 1)
        is_decode_dominated_ttft_tail = (
            decode_e2e_pct is not None
            and decode_e2e_pct >= 80.0
            and (
                (prefill_e2e_pct is not None and prefill_e2e_pct <= 15.0)
                or (ttft_ratio is not None and ttft_ratio < 0.15)
            )
        )

        if ttft_slo_ms is not None:
            r5 = ttft_p90 is not None and ttft_p90 > ttft_slo_ms
        else:
            r5 = (
                ttft_p90 is not None
                and ttft_p90 > 2000.0
                and (
                    (ttft_ratio is not None and ttft_ratio >= 0.50)
                    or (prefill_share is not None and prefill_share >= 0.50)
                )
            )
        r5_slice = slb_p90 if (slb_p90.get("available") and slb_p90.get("prefill_time_ms") is not None) else slb_primary
        r5_prefill_ms = r5_slice.get("prefill_time_ms")
        r5_prefill_share_ttft = (r5_slice.get("share_of_ttft_pct") or {}).get("prefill_time")
        r5_prefill_share_e2e = (r5_slice.get("share_of_e2e_pct") or {}).get("prefill_time")
        r5_dom_ttft_share = (slb_primary.get("share_of_ttft_pct") or {}).get(slb_dom_ttft) if slb_dom_ttft else None
        r5_ttft_budget_ms = ttft_slo_ms if ttft_slo_ms is not None else 2000.0
        slb_gw_mode = slb_primary.get("gateway_attribution_mode")
        slb_is_pd = bool(stage_latency_breakdown.get("is_role_separated_pd"))
        r5_gw_dominated = (
            stage_latency_breakdown.get("source") == "server_telemetry"
            and slb_dom_ttft in {"gateway_overhead", "epp_scheduling", "epp_processing", "in_cluster_routing"}
            and r5_dom_ttft_share is not None
            and r5_dom_ttft_share >= 45.0
            and not bool(slb_primary.get("server_ttft_clamped"))
            and r5_prefill_ms is not None
            and r5_prefill_ms <= r5_ttft_budget_ms
        )
        r5_decode_dominated = (
            ttft_slo_ms is not None
            and ttft_p90 is not None
            and ttft_p90 > ttft_slo_ms
            and decode_e2e_pct is not None
            and decode_e2e_pct >= 85.0
            and prefill_e2e_pct is not None
            and prefill_e2e_pct <= 10.0
            and r5_prefill_ms is not None
            and r5_prefill_ms <= ttft_slo_ms
        )
        if r5 and ttft_p90 is not None:
            if r5_gw_dominated:
                r5 = False
                dom_lbl = _stage_label(
                    slb_dom_ttft or "",
                    gateway_attribution_mode=slb_gw_mode,
                    is_role_separated_pd=slb_is_pd,
                )
                dom_kind = (
                    dom_lbl
                    if slb_dom_ttft in {"epp_scheduling", "epp_processing", "in_cluster_routing"}
                    else "Client / Gateway / Network overhead"
                )
                r5_reason = (
                    f"TTFT P90 ({ttft_p90:.0f} ms) was dominated by {dom_kind} "
                    f"({dom_lbl} {r5_dom_ttft_share:.1f}% of TTFT) "
                    f"while engine Prefill Time stayed within budget ({r5_prefill_ms:.0f} ms)."
                )
            elif r5_decode_dominated:
                r5 = False
                r5_reason = (
                    f"TTFT P90 ({ttft_p90:.0f} ms) exceeded SLO, but engine Prefill Time P90 remained within budget "
                    f"({r5_prefill_ms:.0f} ms, {prefill_e2e_pct:.1f}% of E2E) while Decode Time dominated "
                    f"{decode_e2e_pct:.1f}% of E2E."
                )
            elif (
                stage_latency_breakdown.get("source") == "server_telemetry"
                and slb_dom_ttft in {"epp_scheduling", "epp_processing", "in_cluster_routing", "gateway_overhead"}
                and r5_dom_ttft_share is not None
                and r5_dom_ttft_share >= 45.0
                and not bool(slb_primary.get("server_ttft_clamped"))
            ):
                dom_lbl = _stage_label(
                    slb_dom_ttft,
                    gateway_attribution_mode=slb_gw_mode,
                    is_role_separated_pd=slb_is_pd,
                )
                dom_kind = (
                    dom_lbl
                    if slb_dom_ttft in {"epp_scheduling", "epp_processing", "in_cluster_routing"}
                    else "Client / Gateway / Network overhead"
                )
                r5_reason = (
                    f"TTFT P90 ({ttft_p90:.0f} ms) was dominated by {dom_kind} "
                    f"({dom_lbl} {r5_dom_ttft_share:.1f}% of TTFT) "
                    f"rather than engine prefill compute."
                )
            elif (
                stage_latency_breakdown.get("source") in {"server_telemetry", "pd_pooled_fallback"}
                and slb_dom_ttft == "kv_transfer"
                and r5_dom_ttft_share is not None
                and r5_dom_ttft_share >= 45.0
            ):
                r5_reason = (
                    f"TTFT P90 ({ttft_p90:.0f} ms) was dominated by KV Transfer (NIXL) "
                    f"({r5_dom_ttft_share:.1f}% of TTFT) rather than engine prefill compute."
                )
            elif (
                stage_latency_breakdown.get("source") == "server_telemetry"
                and slb_dom_ttft == "decode_ttft_step"
                and r5_dom_ttft_share is not None
                and r5_dom_ttft_share >= 45.0
            ):
                d_ft_ms = slb_primary.get("decode_ttft_step_ms")
                ft_note = f"Decode First-Token {d_ft_ms:.0f} ms, " if d_ft_ms is not None else ""
                r5_reason = (
                    f"TTFT P90 ({ttft_p90:.0f} ms) was dominated by Decode First-Token "
                    f"({ft_note}{r5_dom_ttft_share:.1f}% of TTFT) rather than Prefill (P) compute."
                )
            elif pd_decode_queued_ttft and pd_role_ctx is not None:
                d_clause = _format_role_wait_clause(pd_role_ctx["decode"]) or "active queueing"
                p_gpu = pd_role_ctx["prefill"].get("gpu_util_mean")
                p_note = f" while Prefill (P) GPU utilization averaged {p_gpu:.1f}%" if p_gpu is not None else ""
                r5_reason = (
                    f"TTFT P90 ({ttft_p90:.0f} ms) breached SLO in pooled P/D telemetry; "
                    f"Decode (D) experienced queueing ({d_clause}){p_note}."
                )
            elif is_decode_dominated_ttft_tail:
                dec_lbl = (
                    "Decode (D) Time" if (is_disaggregated and has_decode_role and server_available) else "Decode Time"
                )
                if r5_prefill_ms is not None and r5_prefill_share_ttft is not None:
                    e2e_note = f", {r5_prefill_share_e2e:.1f}% of E2E" if r5_prefill_share_e2e is not None else ""
                    pre_lbl = "Prefill (P) Time" if (is_disaggregated and has_prefill_role) else "Prefill Time"
                    pre_detail = f" ({pre_lbl} {r5_prefill_ms:.0f} ms, {r5_prefill_share_ttft:.1f}% of TTFT{e2e_note})"
                else:
                    pre_detail = ""
                if ttft_slo_ms is not None:
                    r5_reason = (
                        f"TTFT P90 ({ttft_p90:.0f} ms vs {ttft_slo_ms:.0f} ms SLO) exceeded the TTFT SLO{pre_detail}, "
                        f"while {dec_lbl} dominated {decode_e2e_pct:.1f}% of total E2E latency."
                    )
                else:
                    r5_reason = (
                        f"TTFT P90 ({ttft_p90:.0f} ms) exceeded the 2000 ms TTFT threshold{pre_detail}, "
                        f"while {dec_lbl} dominated {decode_e2e_pct:.1f}% of total E2E latency."
                    )
            elif r5_prefill_ms is not None and r5_prefill_share_ttft is not None:
                e2e_note = f", {r5_prefill_share_e2e:.1f}% of E2E" if r5_prefill_share_e2e is not None else ""
                role_prefix = "Prefill (P) compute" if (is_disaggregated and has_prefill_role) else "prefill compute"
                r5_reason = (
                    f"TTFT P90 ({ttft_p90:.0f} ms) indicates {role_prefix} bottleneck "
                    f"(Prefill Time {r5_prefill_ms:.0f} ms, {r5_prefill_share_ttft:.1f}% of TTFT{e2e_note})."
                )
            else:
                role_prefix = "Prefill (P) compute" if (is_disaggregated and has_prefill_role) else "prefill compute"
                r5_reason = f"TTFT P90 ({ttft_p90:.0f} ms) indicates {role_prefix} bottleneck."
        else:
            r5_reason = "Prefill latency remained within expected bounds."
        _record_rule(
            5,
            "prefill_bound",
            r5,
            {"ttft_slo_ms": ttft_slo_ms if ttft_slo_ms is not None else 2000.0, "ttft_e2e_share_gte": 0.50},
            {
                "ttft_p90_ms": ttft_p90,
                "ttft_e2e_ratio": round(ttft_ratio, 3) if ttft_ratio is not None else None,
                "prefill_share": round(prefill_share, 3) if prefill_share is not None else None,
                "prefill_time_p90_ms": slb_p90.get("prefill_time_ms"),
                "prefill_share_of_ttft_pct": r5_prefill_share_ttft,
                "prefill_share_of_e2e_pct": r5_prefill_share_e2e,
                "decode_share_of_e2e_pct": decode_e2e_pct,
                "dominant_ttft_stage": slb_dom_ttft,
            },
            r5_reason,
        )

        # 6. decode_bound
        ttft_ok = (
            (ttft_p90 <= ttft_slo_ms)
            if (ttft_slo_ms is not None and ttft_p90 is not None)
            else (ttft_p90 is None or ttft_p90 <= 2000.0)
        )
        ttft_slo_breached = ttft_p90 is not None and ttft_slo_ms is not None and ttft_p90 > ttft_slo_ms
        decode_dominant = (
            decode_share is not None and prefill_stage_share is not None and decode_share > prefill_stage_share
        )
        tpot_exceeded = (
            (tpot_p90 > tpot_slo_ms)
            if (tpot_slo_ms is not None and tpot_p90 is not None)
            else (tpot_p90 is not None and tpot_p90 > 100.0)
        )
        r6_slice = slb_p90 if (slb_p90.get("available") and slb_p90.get("decode_time_ms") is not None) else slb_primary
        r6_decode_ms = r6_slice.get("decode_time_ms")
        r6_decode_share_e2e = (r6_slice.get("share_of_e2e_pct") or {}).get("decode_time")
        r6_share_pct = r6_decode_share_e2e if r6_decode_share_e2e is not None else decode_e2e_pct
        r6_decode_mean_ms = _finite(slb_mean.get("decode_time_ms")) if slb_mean.get("available") else None
        r6_decode_p90_ms = _finite(slb_p90.get("decode_time_ms")) if slb_p90.get("available") else None
        r6_mean_share_pct = (
            _finite((slb_mean.get("share_of_e2e_pct") or {}).get("decode_time")) if slb_mean.get("available") else None
        )
        r6_p90_share_pct = (
            _finite((slb_p90.get("share_of_e2e_pct") or {}).get("decode_time")) if slb_p90.get("available") else None
        )
        r6_decode_batch_saturation = (
            decode_e2e_pct is not None
            and decode_e2e_pct >= 85.0
            and attainment_pct < 95.0
            and (
                tpot_exceeded
                or (
                    ttft_slo_breached
                    and (
                        r5_decode_dominated
                        or (r5_prefill_ms is None and prefill_e2e_pct is not None and prefill_e2e_pct <= 10.0)
                    )
                )
            )
        )
        r6_decode_e2e_breach = (
            decode_e2e_pct is not None
            and decode_e2e_pct >= 80.0
            and _is_decode_e2e_slo_breach(
                e2e_slo_ms=e2e_slo_ms,
                e2e_p90=e2e_p90,
                e2e_avg=e2e_avg,
                e2e_max=e2e_max,
                decode_ms=r6_decode_ms,
                attainment_pct=attainment_pct,
            )
        )
        r6 = (
            (tpot_exceeded and (ttft_ok or decode_dominant or (decode_e2e_pct is not None and decode_e2e_pct >= 65.0)))
            or r6_decode_batch_saturation
            or r6_decode_e2e_breach
        )
        if r6:
            ttft_tail_note = (
                f" with secondary TTFT tail interference ({ttft_p90:.0f} ms vs {ttft_slo_ms:.0f} ms SLO)"
                if ttft_slo_breached
                else ""
            )
            decode_lbl = "Decode (D)" if (is_disaggregated and has_decode_role and server_available) else "decode"
            if tpot_exceeded and tpot_p90 is not None:
                if r6_decode_ms is not None and r6_share_pct is not None:
                    r6_reason = (
                        f"TPOT P90 ({tpot_p90:.1f} ms) indicates {decode_lbl} throughput/bandwidth bottleneck "
                        f"(Decode Time {r6_decode_ms:.0f} ms, {r6_share_pct:.1f}% of E2E){ttft_tail_note}."
                    )
                elif r6_share_pct is not None:
                    r6_reason = (
                        f"TPOT P90 ({tpot_p90:.1f} ms) indicates {decode_lbl} throughput/bandwidth bottleneck "
                        f"(Decode accounted for {r6_share_pct:.1f}% of E2E){ttft_tail_note}."
                    )
                else:
                    r6_reason = (
                        f"TPOT P90 ({tpot_p90:.1f} ms) indicates {decode_lbl} throughput/bandwidth bottleneck"
                        f"{ttft_tail_note}."
                    )
            elif r6_decode_e2e_breach and e2e_slo_ms is not None:
                dec_gen_lbl = (
                    "Decode (D) generation"
                    if (is_disaggregated and has_decode_role and server_available)
                    else "Decode generation"
                )
                time_parts: list[str] = []
                if r6_decode_mean_ms is not None and r6_mean_share_pct is not None:
                    time_parts.append(f"mean {r6_decode_mean_ms:.0f} ms, {r6_mean_share_pct:.1f}% of E2E")
                elif r6_decode_mean_ms is not None:
                    time_parts.append(f"mean {r6_decode_mean_ms:.0f} ms")
                if r6_decode_p90_ms is not None and r6_p90_share_pct is not None:
                    time_parts.append(f"P90 {r6_decode_p90_ms:.0f} ms, {r6_p90_share_pct:.1f}% of E2E")
                elif r6_decode_p90_ms is not None:
                    time_parts.append(f"P90 {r6_decode_p90_ms:.0f} ms")
                elif not time_parts and r6_decode_ms is not None and r6_share_pct is not None:
                    slice_prefix = f"{slb_primary_key.upper()} " if slb_primary_key == "p50" else ""
                    time_parts.append(f"{slice_prefix}{r6_decode_ms:.0f} ms, {r6_share_pct:.1f}% of E2E")
                elif not time_parts and r6_share_pct is not None:
                    time_parts.append(f"{r6_share_pct:.1f}% of E2E")
                dec_paren = f" ({'; '.join(time_parts)})" if time_parts else ""
                e2e_actual = (
                    f"E2E P90 {e2e_p90:.0f} ms vs {e2e_slo_ms:.0f} ms"
                    if e2e_p90 is not None
                    else (
                        f"E2E mean {e2e_avg:.0f} ms vs {e2e_slo_ms:.0f} ms"
                        if e2e_avg is not None
                        else f"{e2e_slo_ms:.0f} ms"
                    )
                )
                if tpot_p90 is not None and tpot_slo_ms is not None:
                    tpot_clause = (
                        f" even though per-token TPOT P90 ({tpot_p90:.1f} ms) "
                        f"stayed within the {tpot_slo_ms:.0f} ms TPOT SLO"
                    )
                elif tpot_p90 is not None:
                    tpot_clause = f" while TPOT P90 stayed at {tpot_p90:.1f} ms"
                else:
                    tpot_clause = ""
                ttft_tail_clause = (
                    f"; secondary TTFT tail breach observed ({ttft_p90:.0f} ms vs {ttft_slo_ms:.0f} ms SLO)"
                    if ttft_slo_breached
                    else ""
                )
                client_e2e_breached = (e2e_p90 is not None and e2e_p90 > e2e_slo_ms) or (
                    e2e_avg is not None and e2e_avg > e2e_slo_ms
                )
                if client_e2e_breached:
                    e2e_impact = f"drove E2E latency past the E2E SLO ({e2e_actual}; attainment {attainment_pct:.1f}%)"
                elif e2e_max is not None and e2e_max > e2e_slo_ms:
                    e2e_impact = (
                        f"drove tail E2E latency (max {e2e_max:.0f} ms) past the {e2e_slo_ms:.0f} ms E2E SLO budget "
                        f"({e2e_actual}; attainment {attainment_pct:.1f}%)"
                    )
                else:
                    e2e_impact = (
                        f"pressured the {e2e_slo_ms:.0f} ms E2E SLO budget "
                        f"({e2e_actual}; attainment {attainment_pct:.1f}%)"
                    )
                r6_reason = f"{dec_gen_lbl} time{dec_paren} {e2e_impact}{tpot_clause}{ttft_tail_clause}."
            else:
                decode_detail = (
                    f"Decode Time {r6_decode_ms:.0f} ms, {r6_share_pct:.1f}% of E2E"
                    if (r6_decode_ms is not None and r6_share_pct is not None)
                    else f"Decode accounted for {r6_share_pct:.1f}% of E2E"
                    if r6_share_pct is not None
                    else "Decode dominated E2E latency"
                )
                tpot_note = f" while TPOT P90 stayed at {tpot_p90:.1f} ms" if tpot_p90 is not None else ""
                batch_lbl = (
                    "Decode (D) batch saturation"
                    if (is_disaggregated and has_decode_role and server_available)
                    else "Decode batch saturation"
                )
                r6_reason = (
                    f"{batch_lbl} dominated latency ({decode_detail}; attainment {attainment_pct:.1f}%)"
                    f"{ttft_tail_note}{tpot_note}."
                )
        else:
            r6_reason = "Decode token generation rate remained within bounds."
        _record_rule(
            6,
            "decode_bound",
            r6,
            {"tpot_slo_ms": tpot_slo_ms if tpot_slo_ms is not None else 100.0},
            {
                "tpot_p90_ms": tpot_p90,
                "ttft_ok": ttft_ok,
                "decode_dominant": decode_dominant,
                "decode_time_p50_ms": slb_p50.get("decode_time_ms"),
                "decode_time_p90_ms": slb_p90.get("decode_time_ms"),
                "decode_share_of_e2e_pct": r6_decode_share_e2e,
                "dominant_e2e_stage": slb_dom_e2e,
                "e2e_p90_ms": e2e_p90,
                "e2e_slo_ms": e2e_slo_ms,
                "decode_e2e_breach": r6_decode_e2e_breach,
            },
            r6_reason,
        )

        # General r5 vs r6 arbitration when both prefill_bound and decode_bound trigger
        if triggered_code == "prefill_bound" and r6:
            severe_ttft_mild_tpot = (
                ttft_slo_ms is not None
                and ttft_slo_ms > 0
                and ttft_p90 is not None
                and (ttft_p90 / ttft_slo_ms) > 2.5
                and tpot_slo_ms is not None
                and tpot_slo_ms > 0
                and tpot_p90 is not None
                and (tpot_p90 / tpot_slo_ms) < 1.15
            )
            if (
                (
                    decode_e2e_pct is not None
                    and decode_e2e_pct >= 80.0
                    and (
                        (prefill_e2e_pct is not None and prefill_e2e_pct <= 15.0)
                        or (prefill_e2e_pct is None and ttft_ratio is not None and ttft_ratio < 0.15)
                    )
                )
                or (not server_available and ttft_ratio is not None and ttft_ratio < 0.15)
                or (
                    decode_e2e_pct is not None
                    and prefill_e2e_pct is not None
                    and decode_e2e_pct >= 65.0
                    and decode_e2e_pct >= 2.0 * prefill_e2e_pct
                    and not severe_ttft_mild_tpot
                )
            ):
                triggered_code = "decode_bound"

        # 7. routing_cache_miss
        has_routing_scope = server_available and (len(per_pod) >= 2 or bool(router))
        r7 = has_routing_scope and (pod_skew_is_triggered or (cache_gap_pct is not None and cache_gap_pct >= 20.0))
        r7_observed: dict[str, Any] = {
            "pod_skew_ratio": round(pod_skew_ratio, 3) if pod_skew_ratio is not None else None,
            "pod_skew_triggered": pod_skew_is_triggered,
            "epp_expected_hit_pct": epp_expected_hit,
            "vllm_actual_hit_pct": vllm_actual_hit,
            "cache_gap_pct": round(cache_gap_pct, 2) if cache_gap_pct is not None else None,
        }
        if pd_role_ctx is not None:
            if skew_role is not None:
                r7_observed["skew_role"] = skew_role
            r7_observed["prefill_pod_skew_ratio"] = (
                round(pd_role_ctx["prefill"]["pod_skew_ratio"], 3)
                if pd_role_ctx["prefill"].get("pod_skew_ratio") is not None
                else None
            )
            r7_observed["decode_pod_skew_ratio"] = (
                round(pd_role_ctx["decode"]["pod_skew_ratio"], 3)
                if pd_role_ctx["decode"].get("pod_skew_ratio") is not None
                else None
            )
        r7_reason = (
            (
                f"{_role_display_label(skew_role)} pod load skew or EPP-to-vLLM prefix cache miss gap detected."
                if (r7 and skew_role is not None)
                else "Per-pod load skew or EPP-to-vLLM prefix cache miss gap detected."
            )
            if r7
            else "Routing balance and prefix cache alignment appear healthy."
        )
        _record_rule(
            7,
            "routing_cache_miss",
            r7,
            {
                "pod_skew_ratio_gte": 2.0,
                "pod_skew_ratio_n2_gte": 1.5,
                "pod_skew_n2_min_load": 0.2,
                "epp_vllm_cache_gap_pct_gte": 20.0,
            },
            r7_observed,
            r7_reason,
        )

        # 8. healthy
        r8 = triggered_code is None
        r8_dom_share = (slb_primary.get("share_of_e2e_pct") or {}).get(slb_dom_e2e) if slb_dom_e2e else None
        r8_dom_label = (
            _stage_label(
                slb_dom_e2e,
                gateway_attribution_mode=slb_gw_mode,
                is_role_separated_pd=slb_is_pd,
            )
            if slb_dom_e2e
            else ""
        )
        r8_dom_note = (
            f" (E2E latency led by {r8_dom_label} at {r8_dom_share:.1f}% share)"
            if (r8 and slb_dom_e2e and r8_dom_share is not None and r8_dom_share >= 50.0)
            else ""
        )
        _record_rule(
            8,
            "healthy",
            r8,
            {"attainment_pct_gte": 95.0, "error_rate_pct_lte": eff_error_slo},
            {"attainment_pct": attainment_pct, "error_rate_pct": err_rate_pct},
            (
                f"SLO attainment {attainment_pct:.1f}% with {err_rate_pct:.2f}% error rate "
                f"and no dominant bottleneck{r8_dom_note}."
                if r8
                else "Skipped because higher-priority bottleneck rule triggered."
            ),
        )

        verdict_code = triggered_code or "healthy"
        label, severity, primary_stage = _VERDICT_LABELS[verdict_code]
        if verdict_code == "healthy" and (attainment_pct < 95.0 or err_rate_pct > eff_error_slo):
            severity = "warning"
            label = "Marginal SLO Attainment"

        verdict_role: str | None = None
        if is_disaggregated and server_available:
            if verdict_code == "queue_bound" and queue_role is not None:
                verdict_role = queue_role
                role_lbl = _role_display_label(verdict_role)
                label = f"{role_lbl} Queue / Admission Bound"
                primary_stage = f"{role_lbl} Engine Queue"
            elif verdict_code == "kv_cache_eviction" and kv_role is not None:
                verdict_role = kv_role
                role_lbl = _role_display_label(verdict_role)
                label = f"{role_lbl} KV Cache & Eviction Bound"
                primary_stage = f"{role_lbl} KV Cache"
            elif verdict_code == "decode_bound" and has_decode_role:
                verdict_role = "decode"
                label = "Decode (D) Bound"
                primary_stage = "Decode (D) Generation"
            elif verdict_code == "prefill_bound":
                if slb_dom_ttft == "kv_transfer" and has_both_pd_roles:
                    verdict_role = "both"
                    label = "Prefill & Decode (P/D) KV Transfer Bound"
                    primary_stage = "KV Transfer (NIXL)"
                elif slb_dom_ttft == "decode_ttft_step" and has_decode_role:
                    verdict_role = "decode"
                    label = "Decode (D) First-Token Bound"
                    primary_stage = "Decode First-Token"
                elif pd_decode_queued_ttft:
                    verdict_role = "both"
                    label = "Prefill & Decode (P/D) TTFT Bound"
                    primary_stage = "P/D Engine & Gateway TTFT"
                elif has_prefill_role and slb_dom_ttft not in {
                    "epp_scheduling",
                    "epp_processing",
                    "in_cluster_routing",
                    "gateway_overhead",
                }:
                    verdict_role = "prefill"
                    if is_decode_dominated_ttft_tail:
                        label = "Prefill (P) TTFT Tail Bound"
                        primary_stage = "Prefill (P) TTFT Tail"
                    else:
                        label = "Prefill (P) Compute Bound"
                        primary_stage = "Prefill (P) Compute"
                elif is_decode_dominated_ttft_tail:
                    label = "TTFT Tail SLO Bound"
                    primary_stage = "TTFT Tail"
            elif verdict_code == "routing_cache_miss" and skew_role is not None:
                verdict_role = skew_role
                role_lbl = _role_display_label(verdict_role)
                label = f"{role_lbl} Routing / Load-Skew Bound"
                primary_stage = f"{role_lbl} EPP / Load Balancing"
        elif verdict_code == "prefill_bound" and is_decode_dominated_ttft_tail:
            label = "TTFT Tail SLO Bound"
            primary_stage = "TTFT Tail" if not server_available else "Prefill TTFT Tail"

        nixl_bandwidth = self._build_nixl_bandwidth(
            server_available=server_available,
            summary=summary,
            srv_series=srv_series,
            engine_pods=engine_pods,
            stage_latency_breakdown=stage_latency_breakdown,
            steady=steady,
            full_win=full_win,
            eff_warmup=eff_warmup,
            origin_epoch=origin_epoch,
            step_seconds=step_seconds,
            duration_seconds=duration_seconds,
            is_disaggregated=is_disaggregated,
        )

        followup_turn_miss_pct = _finite(
            ((sessions_summary or {}).get("followup_turn_stats") or {}).get("followup_regression_pct")
        )
        findings = self._build_findings(
            verdict_code=verdict_code,
            err_rate_pct=err_rate_pct,
            drift_p90=drift_p90,
            kv_peak_pct=eff_kv_peak_pct,
            total_preemptions=eff_total_preemptions,
            waiting_sustained_frac=eff_waiting_sustained_frac,
            queue_wait_share=queue_wait_share,
            queue_depth_max=eff_queue_depth_max,
            ttft_p90=ttft_p90,
            ttft_slo_ms=ttft_slo_ms,
            tpot_p90=tpot_p90,
            e2e_p90=e2e_p90,
            e2e_avg=e2e_avg,
            e2e_max=e2e_max,
            e2e_slo_ms=e2e_slo_ms,
            attainment_pct=attainment_pct,
            pod_skew_ratio=pod_skew_ratio,
            pod_skew_is_triggered=pod_skew_is_triggered,
            pod_skew_detail=pod_skew_detail,
            cache_gap_pct=cache_gap_pct,
            epp_expected_hit=epp_expected_hit,
            vllm_actual_hit=vllm_actual_hit,
            followup_turn_miss_pct=followup_turn_miss_pct,
            rvc_engine_recomputed_tok_s=rvc_engine_recomputed_tok_s,
            rvc_engine_fresh_tok_s=rvc_engine_fresh_tok_s,
            rvc_engine_cached_tok_s=rvc_engine_cached_tok_s,
            rvc_engine_sent_tok_s=rvc_engine_sent_tok_s,
            token_flow=derived.get("token_flow") if isinstance(derived.get("token_flow"), dict) else None,
            server_summary=summary,
            server_available=server_available,
            backend_name=backend_name,
            cpu_kv_offload_active=cpu_kv_offload_active,
            cpu_kv_peak_pct=cpu_kv_peak_pct,
            gpu_mem_util=gpu_mem_util,
            prefix_caching_active=prefix_caching_active,
            is_disaggregated=is_disaggregated,
            has_prefill_role=has_prefill_role,
            has_decode_role=has_decode_role,
            has_both_pd_roles=has_both_pd_roles,
            pd_role_ctx=pd_role_ctx,
            queue_role=queue_role,
            kv_role=kv_role,
            skew_role=skew_role,
            pd_decode_queued_ttft=pd_decode_queued_ttft,
            serving_replica_count=serving_replica_count,
            epp_present=epp_present,
            stage_latency_breakdown=stage_latency_breakdown,
            nixl_bandwidth=nixl_bandwidth,
        )

        has_stage_finding = any(f.get("code") in {"stage_dominance", "stage_shift"} for f in findings[:4])
        dom_share_primary = (slb_primary.get("share_of_e2e_pct") or {}).get(slb_dom_e2e) if slb_dom_e2e else None
        dom_ms_primary = slb_primary.get(f"{slb_dom_e2e}_ms") if slb_dom_e2e else None
        if (
            stage_latency_breakdown.get("available")
            and slb_dom_e2e
            and not has_stage_finding
            and slb_primary_key
            and dom_share_primary is not None
            and dom_ms_primary is not None
        ):
            stage_lbl = _stage_label(
                slb_dom_e2e,
                gateway_attribution_mode=slb_gw_mode,
                is_role_separated_pd=slb_is_pd,
            )
            stage_bullet = (
                f"Stage Breakdown ({slb_primary_key.upper()}): "
                f"{stage_lbl} {dom_share_primary:.1f}% of E2E "
                f"({dom_ms_primary:.0f} ms)"
            )
            verdict_evidence = [f["title"] + f" ({f['metric']}: {f['value']})" for f in findings[:3]] + [stage_bullet]
        else:
            verdict_evidence = [f["title"] + f" ({f['metric']}: {f['value']})" for f in findings[:4]]
        verdict_reason = next(
            (r["reason"] for r in rules_evaluated if r["code"] == verdict_code),
            "Completed analysis.",
        )
        if not server_available:
            verdict_reason = f"{verdict_reason} (Client-only verdict; server Prometheus telemetry unavailable.)"

        timeline_buckets = self._build_timeline_buckets(
            client_series=client_series,
            server_telemetry=server,
            topology_mode=topology_mode,
        )
        ttft_decomposition = self._build_ttft_decomposition(
            stage_latency_breakdown=stage_latency_breakdown,
            ttft_p50=ttft_p50,
            ttft_p90=ttft_p90,
            ttft_min=ttft_min,
            ttft_avg=ttft_avg,
            ttft_p99=ttft_p99,
            ttft_max=ttft_max,
            marginal_inputs=raw_marginal_inputs,
        )
        routing_vs_cache = {
            "available": server_available and (epp_expected_hit is not None or vllm_actual_hit is not None),
            "epp_expected_hit_pct": epp_expected_hit,
            "vllm_actual_hit_pct": vllm_actual_hit,
            "gap_pct": round(cache_gap_pct, 2) if cache_gap_pct is not None else None,
            "engine_sent_tok_s": rvc_engine_sent_tok_s,
            "engine_cached_tok_s": rvc_engine_cached_tok_s,
            "engine_fresh_tok_s": rvc_engine_fresh_tok_s,
            "engine_recomputed_tok_s": rvc_engine_recomputed_tok_s,
            "followup_turn_miss_pct": ((sessions_summary or {}).get("followup_turn_stats") or {}).get(
                "followup_regression_pct"
            ),
            **({"role_scope": "prefill"} if is_pd_scope else {}),
        }
        pod_skew = self._build_pod_skew(per_pod=per_pod, topology_mode=topology_mode, skew_ratio=pod_skew_ratio)

        telemetry_scope = (
            "client_only_legacy" if legacy else "partial" if partial else "full" if server_available else "client_only"
        )

        verdict_obj: dict[str, Any] = {
            "code": verdict_code,
            "label": label,
            "severity": severity,
            "attainment_pct": round(attainment_pct, 2),
            "goodput_rps": steady.get("goodput_rps") or 0.0,
            "goodput_per_hr": steady.get("goodput_per_hr") or 0.0,
            "throughput_rps": steady.get("throughput_rps") or 0.0,
            "throughput_per_hr": steady.get("throughput_per_hr") or 0.0,
            "slo": {
                "ttft_s": ttft_slo_s,
                "tpot_ms": tpot_slo_s * 1000.0 if tpot_slo_s is not None else None,
                "e2e_s": e2e_slo_s,
                "error_rate_pct": eff_error_slo,
            },
            "primary_stage": primary_stage,
            "reason": verdict_reason,
            "evidence": verdict_evidence,
        }
        if verdict_role is not None:
            verdict_obj["role"] = verdict_role

        top_issue = next((f for f in findings if f.get("severity") in {"critical", "warning"}), None)
        if verdict_code == "healthy" and top_issue is not None:
            verdict_obj["severity"] = top_issue["severity"]
            top_code = str(top_issue.get("code") or "")
            verdict_obj["label"] = _BREAKDOWN_VERDICT_LABELS.get(top_code, top_issue.get("title") or label)
            verdict_obj["primary_stage"] = top_issue.get("category") or primary_stage
            promoted_reason = top_issue.get("description") or top_issue.get("title") or verdict_reason
            if not server_available and "(Client-only verdict;" not in promoted_reason:
                promoted_reason = f"{promoted_reason} (Client-only verdict; server Prometheus telemetry unavailable.)"
            verdict_obj["reason"] = promoted_reason
            if top_issue.get("role") is not None:
                verdict_obj["role"] = top_issue["role"]
        elif (
            verdict_code != "healthy"
            and top_issue is not None
            and top_issue.get("severity") == "critical"
            and verdict_obj.get("severity") != "critical"
        ):
            verdict_obj["severity"] = "critical"

        return {
            "schema_version": FORENSICS_SCHEMA_VERSION,
            "task_id": task.id,
            "telemetry_scope": telemetry_scope,
            "verdict": verdict_obj,
            "findings": findings,
            "stage_latency_breakdown": stage_latency_breakdown,
            "timeline_buckets": timeline_buckets,
            "ttft_decomposition": ttft_decomposition,
            "routing_vs_cache": routing_vs_cache,
            "pod_skew": pod_skew,
            "nixl_bandwidth": nixl_bandwidth,
            "windows": {
                "warmup_seconds": eff_warmup,
                "profiling": steady,
                "warmup": windows.get("warmup"),
                "full": full_win,
            },
            "rules_evaluated": rules_evaluated,
        }

    def _build_pd_role_context(
        self,
        *,
        is_disaggregated: bool,
        has_role_separated_latency: bool,
        is_legacy_pooled_pd: bool,
        role_breakdown: dict[str, Any] | None,
        steady_role_points: list[dict[str, Any]],
        summary_by_role: dict[str, Any],
        derived_role_summary: dict[str, Any],
        engine_pods: list[dict[str, Any]],
        components: dict[str, Any],
        duration_seconds: float,
    ) -> dict[str, dict[str, Any]] | None:
        """Collect normalized per-role waiting, queue latency, KV, preemption, GPU, and skew metrics."""
        if not is_disaggregated:
            return None

        rb = role_breakdown if isinstance(role_breakdown, dict) else {}
        ctx: dict[str, dict[str, Any]] = {}
        for role in ("prefill", "decode"):
            role_pods = [p for p in engine_pods if _pod_role(p) == role]
            comp_pods = components.get(role)
            replica_count: int | None = (
                len(role_pods) if role_pods else (len(comp_pods) if isinstance(comp_pods, list) and comp_pods else None)
            )
            rb_role = rb.get(role) if isinstance(rb.get(role), dict) else {}
            sbr = summary_by_role.get(role) if isinstance(summary_by_role.get(role), dict) else {}
            drv = derived_role_summary.get(role) if isinstance(derived_role_summary.get(role), dict) else {}

            queue_ms: float | None = None
            if has_role_separated_latency and not is_legacy_pooled_pd:
                if role == "prefill":
                    q_mean = _finite(rb_role.get("queue_mean_ms"))
                    ttft_mean = _finite(rb_role.get("ttft_mean_ms"))
                    for s in ("p90", "p50", "mean"):
                        raw_q = _finite(rb_role.get(f"queue_{s}_ms"))
                        eff_q = _effective_role_queue(
                            raw_q,
                            q_mean,
                            s,
                            _finite(rb_role.get(f"ttft_{s}_ms")),
                            ttft_mean,
                        )
                        if eff_q is not None:
                            queue_ms = eff_q
                            break
                else:
                    for s in ("p90", "p50", "mean"):
                        val = _finite(rb_role.get(f"queue_excl_kv_{s}_ms"))
                        if val is None:
                            val = _finite(rb_role.get(f"queue_raw_{s}_ms"))
                        if val is not None:
                            queue_ms = val
                            break

            kv_vals = [
                v
                for pt in steady_role_points
                if (
                    (v := _finite(pt.get(f"{role}_kv_cache_usage_max_percent"))) is not None
                    or (v := _finite(pt.get(f"{role}_kv_cache_usage_percent"))) is not None
                )
            ]
            pod_kv_peaks = [
                v for p in role_pods if (v := _finite((p.get("kv_cache_usage_percent") or {}).get("max"))) is not None
            ]
            kv_candidates = [
                *kv_vals,
                *pod_kv_peaks,
                _stat_max(sbr, "kv_cache_usage_max_percent"),
                _stat_mean(sbr, "kv_cache_usage_max_percent"),
                _stat_max(sbr, "kv_cache_usage_percent"),
                _stat_mean(sbr, "kv_cache_usage_percent"),
                _finite(drv.get("kv_cache_usage_percent")),
            ]
            kv_finite = [v for v in kv_candidates if v is not None]
            kv_peak_pct = max(kv_finite) if kv_finite else None
            kv_high_frac = sum(1 for v in kv_vals if v >= 90.0) / len(kv_vals) if kv_vals else None

            preempt_tot_vals = [
                v for pt in steady_role_points if (v := _finite(pt.get(f"{role}_vllm_preemptions_total"))) is not None
            ]
            preempt_rate_vals = [
                v
                for pt in steady_role_points
                if (
                    (v := _finite(pt.get(f"{role}_preemptions_per_second"))) is not None
                    or (v := _finite(pt.get(f"{role}_vllm_preemptions_per_second"))) is not None
                )
            ]
            if len(preempt_tot_vals) >= 2:
                preemptions = max(0.0, preempt_tot_vals[-1] - preempt_tot_vals[0])
            elif preempt_rate_vals:
                preemptions = max(0.0, (sum(preempt_rate_vals) / len(preempt_rate_vals)) * duration_seconds)
            else:
                pod_preempt_deltas: list[float] = []
                for p in role_pods:
                    ptot = p.get("vllm_preemptions_total")
                    if isinstance(ptot, dict):
                        p_min = _finite(ptot.get("min"))
                        p_max = _finite(ptot.get("max"))
                        if p_min is not None and p_max is not None:
                            pod_preempt_deltas.append(max(0.0, p_max - p_min))
                pod_preempt_tot = sum(pod_preempt_deltas)
                pod_preempt_rates = [
                    v
                    for p in role_pods
                    if (
                        (v := _finite((p.get("preemptions_per_second") or {}).get("mean"))) is not None
                        or (v := _finite((p.get("vllm_preemptions_per_second") or {}).get("mean"))) is not None
                    )
                ]
                if pod_preempt_tot > 0.0:
                    preemptions = pod_preempt_tot
                elif pod_preempt_rates:
                    preemptions = max(0.0, sum(pod_preempt_rates) * duration_seconds)
                else:
                    sbr_rate = next(
                        (
                            val
                            for val in (
                                _stat_mean(sbr, "preemptions_per_second"),
                                _stat_mean(sbr, "vllm_preemptions_per_second"),
                                _finite(drv.get("preemptions_per_second")),
                            )
                            if val is not None
                        ),
                        0.0,
                    )
                    preemptions = max(0.0, sbr_rate * duration_seconds)

            gpu_vals = [
                v for pt in steady_role_points if (v := _finite(pt.get(f"{role}_gpu_utilization_percent"))) is not None
            ]
            pod_gpu_means = [
                v for p in role_pods if (v := _finite((p.get("gpu_utilization_percent") or {}).get("mean"))) is not None
            ]
            if gpu_vals:
                gpu_util_mean = sum(gpu_vals) / len(gpu_vals)
            else:
                gpu_util_mean = next(
                    (
                        val
                        for val in (
                            _stat_mean(sbr, "gpu_utilization_percent"),
                            _finite(drv.get("gpu_utilization_percent")),
                            (sum(pod_gpu_means) / len(pod_gpu_means) if pod_gpu_means else None),
                        )
                        if val is not None
                    ),
                    None,
                )

            role_skew_ratio, role_skew_count, role_skew_load, role_skew_mm, role_skew_split = _calc_pod_skew_stats(
                role_pods, allow_running_fallback=True
            )
            ctx[role] = {
                "replica_count": replica_count,
                "waiting_sustained_frac": _finite(rb_role.get("waiting_sustained_fraction")),
                "waiting_mean": _finite(rb_role.get("waiting_mean")),
                "waiting_max": _finite(rb_role.get("waiting_max")),
                "running_mean": _finite(rb_role.get("running_mean")),
                "queue_ms": queue_ms,
                "kv_peak_pct": kv_peak_pct,
                "kv_high_frac": kv_high_frac,
                "preemptions": preemptions,
                "gpu_util_mean": gpu_util_mean,
                "pod_skew_ratio": role_skew_ratio,
                "pod_skew_count": role_skew_count,
                "pod_skew_total_load": role_skew_load,
                "pod_skew_max_min_ratio": role_skew_mm,
                "pod_skew_top2_share": role_skew_split,
            }
        return ctx

    def _build_stage_latency_breakdown(
        self,
        *,
        server_available: bool,
        topology_mode: str = "aggregated",
        summary: dict[str, Any],
        summary_by_role: dict[str, Any],
        derived: dict[str, Any] | None = None,
        derived_role_summary: dict[str, Any],
        router: dict[str, Any],
        srv_series: list[dict[str, Any]],
        role_series: list[dict[str, Any]],
        steady_srv_points: list[dict[str, Any]],
        steady_role_points: list[dict[str, Any]],
        steady: dict[str, Any],
        client_series: dict[str, Any],
        eff_warmup: float,
        origin_epoch: float | None,
        step_seconds: float,
        is_disaggregated: bool,
        has_role_separated_latency: bool,
        is_legacy_pooled_pd: bool,
        per_pod: list[dict[str, Any]] | None = None,
        raw_marginal_out: dict[str, Any] | None = None,
        ttft_window_summary: dict[str, Any] | None = None,
        pool_scope: bool = False,
    ) -> dict[str, Any]:
        derived_map = derived if isinstance(derived, dict) else {}

        duration_s = _finite(client_series.get("duration_seconds"))
        drain_start = _finite(client_series.get("dispatch_duration_seconds"))
        has_drain_tail = (
            drain_start is not None
            and duration_s is not None
            and drain_start > eff_warmup + step_seconds
            and (duration_s - drain_start) > step_seconds
        )
        if has_drain_tail and origin_epoch is not None and drain_start is not None:
            filtered_srv = [
                pt
                for pt in steady_srv_points
                if (ts := _parse_iso_ts(pt.get("timestamp") if isinstance(pt, dict) else None)) is None
                or (ts - origin_epoch) <= drain_start
            ]
            ttft_steady_srv_points = filtered_srv if filtered_srv else steady_srv_points
            filtered_role = [
                pt
                for pt in steady_role_points
                if (ts := _parse_iso_ts(pt.get("timestamp") if isinstance(pt, dict) else None)) is None
                or (ts - origin_epoch) <= drain_start
            ]
            ttft_steady_role_points = filtered_role if filtered_role else steady_role_points
        else:
            ttft_steady_srv_points = steady_srv_points
            ttft_steady_role_points = steady_role_points

        tws = ttft_window_summary if isinstance(ttft_window_summary, dict) else None
        tws_win = tws.get("window") if (tws and isinstance(tws.get("window"), dict)) else {}
        tws_warmup = _finite(tws_win.get("warmup_seconds"))
        tws_means = tws.get("means_ms") if (tws and isinstance(tws.get("means_ms"), dict)) else {}
        tws_quantiles = tws.get("quantiles_ms") if (tws and isinstance(tws.get("quantiles_ms"), dict)) else {}
        tws_active = bool(
            tws
            and tws.get("source") == "prometheus_counter_delta"
            and tws_warmup is not None
            and abs(tws_warmup - eff_warmup) <= 1.0
            and (tws_means or tws_quantiles)
        )
        alignment_tiers_used: set[str] = set()
        if tws_active:
            alignment_tiers_used.add("prometheus_counter_delta")

        def _empty_slice(src: str = "unavailable") -> dict[str, Any]:
            return {
                "available": False,
                "source": src,
                "additive": False,
                "epp_processing_ms": None,
                "epp_scheduling_ms": None,
                "epp_stage_source": None,
                "epp_render_ms": None,
                "epp_framing_ms": None,
                "epp_ttft_ms": None,
                "queue_time_ms": None,
                "prefill_time_ms": None,
                "prefill_api_overhead_ms": None,
                "prefill_ipc_parse_ms": None,
                "prefill_http_asgi_ms": None,
                "in_cluster_routing_ms": None,
                "kv_transfer_ms": None,
                "decode_ttft_step_ms": None,
                "nixl_post_ms": None,
                "decode_queue_ms": None,
                "decode_prefill_ms": None,
                "gateway_overhead_ms": None,
                "gateway_attribution_mode": None,
                "ttft_unattributed_ms": None,
                "decode_time_ms": None,
                "ttft_stage_ms": None,
                "total_stage_ms": None,
                "client_ttft_ms": None,
                "client_e2e_ms": None,
                "server_ttft_ms": None,
                "server_e2e_ms": None,
                "ttft_skew_ms": None,
                "server_ttft_overrun_ms": None,
                "server_ttft_clamped": False,
                "caveat": None,
                "slice_note": None,
                "reconciliation": None,
                "share_of_e2e_pct": dict.fromkeys(_STAGE_E2E_KEYS),
                "share_of_ttft_pct": dict.fromkeys(_STAGE_TTFT_KEYS),
            }

        def _make_reconciliation(
            *,
            slice_name: str,
            client_e2e: float | None,
            total_stage: float | None,
        ) -> dict[str, Any] | None:
            if client_e2e is None or total_stage is None or client_e2e <= 0.0:
                return None
            e2e_gap = round(client_e2e - total_stage, 3)
            e2e_gap_pct = round(e2e_gap / client_e2e * 100.0, 1)
            return {
                "client_e2e_ms": client_e2e,
                "total_stage_ms": total_stage,
                "e2e_gap_ms": e2e_gap,
                "e2e_gap_pct": e2e_gap_pct,
                "quantile_non_additive": slice_name != "mean",
            }

        def _agg_stat_keys(agg: str) -> tuple[str, ...]:
            if agg == "p99":
                return ("p99", "max", "mean")
            if agg == "max":
                return ("max", "p99", "mean")
            return ("mean",)

        def _rate_weighted_mean(
            points: list[dict[str, Any]],
            value_keys: tuple[str, ...],
            weight_keys: tuple[str, ...],
            *,
            valid_fn: Any = _nonneg,
        ) -> float | None:
            for wk in weight_keys:
                pairs: list[tuple[float, float]] = []
                for pt in points:
                    if not isinstance(pt, dict):
                        continue
                    w = _finite(pt.get(wk))
                    if w is None or w <= 0.0:
                        continue
                    for sk in value_keys:
                        val = valid_fn(pt.get(sk))
                        if val is not None:
                            pairs.append((float(val), float(w)))
                            break
                if pairs:
                    total_w = sum(w for _, w in pairs)
                    if total_w > 0.0:
                        alignment_tiers_used.add("rate_weighted_series")
                        return round(sum(v * w for v, w in pairs) / total_w, 3)
            return None

        def _tws_lookup(tws_key: str, *, q_tag: str | None = None, valid_fn: Any = _nonneg) -> float | None:
            if not tws_active:
                return None
            if q_tag is None or q_tag == "mean":
                return valid_fn(tws_means.get(tws_key))
            q_map = tws_quantiles.get(tws_key)
            if isinstance(q_map, dict):
                return valid_fn(q_map.get(q_tag))
            return None

        srv_tws_and_weights: dict[str, tuple[str | None, tuple[str, ...], bool]] = {
            "nixl_transfer_latency": ("nixl_xfer", ("nixl_transfer_rate_rps",), True),
            "nixl_post_latency": ("nixl_post", ("nixl_transfer_rate_rps",), True),
            "vllm_queue_time": ("engine_queue", ("engine_ttft_rate_rps", "request_rate_rps"), True),
            "vllm_prefill_time": ("engine_exec", ("engine_ttft_rate_rps", "request_rate_rps"), True),
            "vllm_ttft": ("engine_ttft", ("engine_ttft_rate_rps", "request_rate_rps"), True),
        }

        def _srv_stage_val(
            series_keys: tuple[str, ...],
            summary_key: str,
            *,
            agg: str = "mean",
        ) -> float | None:
            tws_key: str | None = None
            q_tag: str | None = None
            weight_keys: tuple[str, ...] = ()
            use_ttft_win = False
            for prefix, (tk, wks, is_ttft) in srv_tws_and_weights.items():
                if summary_key.startswith(f"{prefix}_"):
                    tws_key = tk
                    weight_keys = wks
                    use_ttft_win = is_ttft
                    for qt in ("mean", "p50", "p90", "p99"):
                        if summary_key == f"{prefix}_{qt}_ms":
                            q_tag = qt
                            break
                    break

            if tws_key and q_tag in ("mean", "p50", "p90", "p99") and (q_tag != "mean" or agg == "mean"):
                tws_val = _tws_lookup(tws_key, q_tag=q_tag)
                if tws_val is not None:
                    return tws_val

            pts_src = ttft_steady_srv_points if use_ttft_win else steady_srv_points
            if agg == "mean" and q_tag == "mean" and weight_keys:
                rw_val = _rate_weighted_mean(pts_src, series_keys, weight_keys)
                if rw_val is not None:
                    return rw_val

            steady_vals = []
            for pt in pts_src:
                for sk in series_keys:
                    val = _nonneg(pt.get(sk))
                    if val is not None:
                        steady_vals.append(val)
                        break
            if (eff_warmup > 0.0 or (use_ttft_win and has_drain_tail)) and steady_vals:
                alignment_tiers_used.add("unweighted_series")
                return _agg_vals(steady_vals, agg)
            sum_val = _nonneg(_stat_pick(summary, summary_key, _agg_stat_keys(agg)))
            if sum_val is not None:
                alignment_tiers_used.add("summary_fallback")
                return sum_val
            if steady_vals:
                alignment_tiers_used.add("unweighted_series")
                return _agg_vals(steady_vals, agg)
            return None

        p_w = ("prefill_engine_ttft_rate_rps", "prefill_request_rate_rps")
        p_http_w = ("prefill_http_request_rate_rps", "prefill_request_rate_rps")
        d_w = ("decode_engine_ttft_rate_rps", "decode_request_rate_rps")
        role_tws_and_weights: dict[tuple[str, str], tuple[str | None, tuple[str, ...], bool]] = {
            ("prefill", "vllm_queue_time"): ("prefill_queue", p_w, True),
            ("prefill", "vllm_prefill_time"): ("prefill_exec", p_w, True),
            ("prefill", "vllm_ttft"): ("prefill_ttft", p_w, True),
            ("prefill", "http_request_latency"): ("prefill_http", p_http_w, True),
            ("decode", "vllm_ttft"): ("decode_ttft", d_w, True),
            ("decode", "vllm_queue_time"): ("decode_queue", d_w, True),
            ("decode", "vllm_prefill_time"): ("decode_prefill", d_w, True),
        }

        def _role_stage_val(role: str, metric_key: str, *, agg: str = "mean") -> float | None:
            tws_key: str | None = None
            q_tag: str | None = None
            weight_keys: tuple[str, ...] = ()
            use_ttft_win = False
            for (r_k, prefix), (tk, wks, is_ttft) in role_tws_and_weights.items():
                if r_k == role and metric_key.startswith(f"{prefix}_"):
                    tws_key = tk
                    weight_keys = wks
                    use_ttft_win = is_ttft
                    for qt in ("mean", "p50", "p90", "p99"):
                        if metric_key == f"{prefix}_{qt}_ms":
                            q_tag = qt
                            break
                    break

            if tws_key and q_tag in ("mean", "p50", "p90", "p99") and (q_tag != "mean" or agg == "mean"):
                tws_val = _tws_lookup(tws_key, q_tag=q_tag)
                if tws_val is not None:
                    return tws_val

            series_key = f"{role}_{metric_key}"
            pts_src = ttft_steady_role_points if use_ttft_win else steady_role_points
            if agg == "mean" and q_tag == "mean" and weight_keys:
                rw_val = _rate_weighted_mean(pts_src, (series_key,), weight_keys)
                if rw_val is not None:
                    return rw_val

            steady_vals = []
            for pt in pts_src:
                val = _nonneg(pt.get(series_key))
                if val is not None:
                    steady_vals.append(val)
            if (eff_warmup > 0.0 or (use_ttft_win and has_drain_tail)) and steady_vals:
                alignment_tiers_used.add("unweighted_series")
                return _agg_vals(steady_vals, agg)
            role_sum = summary_by_role.get(role) if isinstance(summary_by_role.get(role), dict) else {}
            sum_val = _nonneg(_stat_pick(role_sum, metric_key, _agg_stat_keys(agg)))
            if sum_val is not None:
                alignment_tiers_used.add("summary_fallback")
                return sum_val
            raw_scalar = role_sum.get(metric_key)
            if not isinstance(raw_scalar, dict):
                scalar_val = _nonneg(raw_scalar)
                if scalar_val is not None:
                    alignment_tiers_used.add("summary_fallback")
                    return scalar_val
            derived_role = derived_role_summary.get(role) if isinstance(derived_role_summary.get(role), dict) else {}
            drv_val = _nonneg(derived_role.get(metric_key))
            if drv_val is not None:
                alignment_tiers_used.add("summary_fallback")
                return drv_val
            if steady_vals:
                alignment_tiers_used.add("unweighted_series")
                return _agg_vals(steady_vals, agg)
            return None

        def _epp_stage_val(
            series_keys: tuple[str, ...],
            router_keys: tuple[str, ...],
            router_stat_keys: tuple[str, ...],
            *,
            agg: str = "mean",
            weight_keys: tuple[str, ...] = ("router_scheduler_attempt_rate_rps", "router_request_rate_rps"),
            tws_key: str | None = "epp_scheduler",
            q_tag: str | None = None,
            valid_fn: Any = _nonneg,
        ) -> float | None:
            if tws_key and q_tag in ("mean", "p50", "p90", "p99") and (q_tag != "mean" or agg == "mean"):
                tws_val = _tws_lookup(tws_key, q_tag=q_tag, valid_fn=valid_fn)
                if tws_val is not None:
                    return tws_val

            if agg == "mean" and q_tag == "mean" and weight_keys:
                rw_val = _rate_weighted_mean(ttft_steady_srv_points, series_keys, weight_keys, valid_fn=valid_fn)
                if rw_val is not None:
                    return rw_val

            steady_vals = []
            for pt in ttft_steady_srv_points:
                for sk in series_keys:
                    val = valid_fn(pt.get(sk))
                    if val is not None:
                        steady_vals.append(val)
                        break
            if (eff_warmup > 0.0 or has_drain_tail) and steady_vals:
                alignment_tiers_used.add("unweighted_series")
                return _agg_vals(steady_vals, agg)
            r_val = _router_stat(router, router_keys, router_stat_keys)
            if r_val is not None:
                r_checked = valid_fn(r_val)
                if r_checked is not None:
                    alignment_tiers_used.add("summary_fallback")
                    return r_checked
            if steady_vals:
                alignment_tiers_used.add("unweighted_series")
                return _agg_vals(steady_vals, agg)
            return None

        def _srv_p99_or_p90(prefix: str, agg: str) -> tuple[float | None, bool]:
            native = _srv_stage_val((f"{prefix}_p99_ms",), f"{prefix}_p99_ms", agg=agg)
            if native is not None:
                return native, False
            fb = _srv_stage_val((f"{prefix}_p90_ms",), f"{prefix}_p90_ms", agg=agg)
            return fb, (fb is not None)

        def _role_p99_or_p90(role: str, prefix: str, agg: str) -> tuple[float | None, bool]:
            native = _role_stage_val(role, f"{prefix}_p99_ms", agg=agg)
            if native is not None:
                return native, False
            fb = _role_stage_val(role, f"{prefix}_p90_ms", agg=agg)
            return fb, (fb is not None)

        def _epp_for_slice(slice_name: str) -> float | None:
            if slice_name == "p50":
                return _epp_stage_val(
                    ("router_scheduler_latency_p50_ms", "router_scheduler_e2e_p50_ms"),
                    ("scheduler_latency_p50_ms", "scheduler_e2e_p50_ms"),
                    ("mean", "p50"),
                    tws_key=None,
                    q_tag="p50",
                )
            if slice_name == "p90":
                return _epp_stage_val(
                    ("router_scheduler_latency_p90_ms", "router_scheduler_e2e_p90_ms"),
                    ("scheduler_latency_p90_ms", "scheduler_e2e_p90_ms", "scheduler_latency_p95_ms"),
                    ("mean", "p90", "p95"),
                    tws_key=None,
                    q_tag="p90",
                )
            if slice_name in ("p99", "max"):
                agg = "p99" if slice_name == "p99" else "max"
                r_stats = (
                    ("p99", "max", "p95", "p90", "mean")
                    if slice_name == "p99"
                    else ("max", "p99", "p95", "p90", "mean")
                )
                for q_tag in ("p99", "p95", "p90"):
                    val = _epp_stage_val(
                        (f"router_scheduler_latency_{q_tag}_ms", f"router_scheduler_e2e_{q_tag}_ms"),
                        (f"scheduler_latency_{q_tag}_ms", f"scheduler_e2e_{q_tag}_ms"),
                        r_stats,
                        agg=agg,
                        tws_key=None,
                        q_tag=q_tag,
                    )
                    if val is not None:
                        return val
                return None
            return _epp_stage_val(
                ("router_scheduler_latency_mean_ms", "router_scheduler_e2e_mean_ms"),
                ("scheduler_latency_mean_ms", "scheduler_e2e_mean_ms"),
                ("mean", "avg"),
                tws_key="epp_scheduler",
                q_tag="mean",
            )

        def _epp_proc_for_slice(slice_name: str) -> float | None:
            if slice_name in ("p50", "p90", "p99"):
                agg = "p99" if slice_name == "p99" else "mean"
                r_stats = ("p99", "max", "mean") if slice_name == "p99" else ("mean", slice_name)
                return _epp_stage_val(
                    (f"router_epp_processing_latency_{slice_name}_ms",),
                    (f"epp_processing_latency_{slice_name}_ms",),
                    r_stats,
                    agg=agg,
                    weight_keys=("router_epp_processing_rate_rps", "router_request_rate_rps"),
                    tws_key="epp_processing",
                    q_tag=slice_name,
                )
            if slice_name == "max":
                return _epp_stage_val(
                    ("router_epp_processing_latency_p99_ms",),
                    ("epp_processing_latency_p99_ms",),
                    ("max", "p99", "mean"),
                    agg="max",
                    weight_keys=("router_epp_processing_rate_rps", "router_request_rate_rps"),
                    tws_key=None,
                )
            return _epp_stage_val(
                ("router_epp_processing_latency_mean_ms",),
                ("epp_processing_latency_mean_ms",),
                ("mean", "avg"),
                weight_keys=("router_epp_processing_rate_rps", "router_request_rate_rps"),
                tws_key="epp_processing",
                q_tag="mean",
            )

        def _epp_render_mean() -> float | None:
            return _epp_stage_val(
                ("router_epp_render_latency_mean_ms",),
                ("epp_render_latency_mean_ms",),
                ("mean", "avg"),
                weight_keys=("router_epp_processing_rate_rps", "router_request_rate_rps"),
                tws_key="epp_render",
                q_tag="mean",
            )

        def _epp_ttft_for_slice(slice_name: str) -> float | None:
            if slice_name in ("p50", "p90", "p99"):
                agg = "p99" if slice_name == "p99" else "mean"
                r_stats = ("p99", "max", "mean") if slice_name == "p99" else ("mean", slice_name)
                return _epp_stage_val(
                    (f"router_epp_ttft_{slice_name}_ms",),
                    (f"epp_ttft_{slice_name}_ms",),
                    r_stats,
                    agg=agg,
                    weight_keys=("router_epp_ttft_rate_rps", "router_request_rate_rps"),
                    tws_key="epp_ttft",
                    q_tag=slice_name,
                    valid_fn=_valid_epp_ttft,
                )
            if slice_name == "max":
                return None
            return _epp_stage_val(
                ("router_epp_ttft_mean_ms",),
                ("epp_ttft_mean_ms",),
                ("mean", "avg"),
                weight_keys=("router_epp_ttft_rate_rps", "router_request_rate_rps"),
                tws_key="epp_ttft",
                q_tag="mean",
                valid_fn=_valid_epp_ttft,
            )

        def _resolve_pd_offload_ratio() -> float:
            if not is_disaggregated:
                return 1.0
            if tws_active:
                tws_alpha = _finite(tws.get("alpha") if tws else None)
                if tws_alpha is not None:
                    return min(1.0, max(0.0, tws_alpha))

            def _series_alpha() -> float | None:
                pd_sum = 0.0
                r_sum = 0.0
                count = 0
                for pt in ttft_steady_srv_points:
                    if not isinstance(pt, dict):
                        continue
                    pd_v = _finite(pt.get("router_pd_decision_rate_rps"))
                    r_v = _finite(pt.get("router_request_rate_rps"))
                    if pd_v is not None and pd_v >= 0.0 and r_v is not None and r_v > 0.0:
                        pd_sum += pd_v
                        r_sum += r_v
                        count += 1
                if count > 0 and r_sum > 0.0:
                    return min(1.0, max(0.0, pd_sum / r_sum))
                return None

            if eff_warmup > 0.0 or has_drain_tail:
                s_alpha = _series_alpha()
                if s_alpha is not None:
                    return s_alpha
            pd_mean = _router_stat(router, ("pd_decision_rate_rps",), ("mean", "avg"))
            r_mean = _router_stat(router, ("request_rate_rps",), ("mean", "avg"))
            if pd_mean is not None and r_mean is not None and r_mean > 0.0:
                return min(1.0, max(0.0, pd_mean / r_mean))
            drv_ratio = _finite(derived_map.get("pd_decision_ratio"))
            if drv_ratio is not None:
                return min(1.0, max(0.0, drv_ratio / 100.0))
            s_alpha = _series_alpha()
            if s_alpha is not None:
                return s_alpha
            return 1.0

        alpha = _resolve_pd_offload_ratio()

        def _alpha_at_pt(pt: dict[str, Any] | None) -> float:
            if not isinstance(pt, dict):
                return alpha
            pd_v = _finite(pt.get("router_pd_decision_rate_rps"))
            r_v = _finite(pt.get("router_request_rate_rps"))
            if pd_v is not None and pd_v >= 0.0 and r_v is not None and r_v > 0.0:
                return min(1.0, max(0.0, pd_v / r_v))
            return alpha

        def _compute_role_separated_stages(slice_name: str) -> dict[str, Any]:
            is_p99 = slice_name == "p99"
            metric_q = slice_name
            agg = "p99" if is_p99 else "mean"
            used_p90_fallback = False

            nixl_ms = _srv_stage_val(
                (f"nixl_transfer_latency_{metric_q}_ms",),
                f"nixl_transfer_latency_{metric_q}_ms",
                agg=agg,
            )
            if is_p99:
                p_ttft, p_ttft_fb = _role_p99_or_p90("prefill", "vllm_ttft", agg)
                d_ttft, d_ttft_fb = _role_p99_or_p90("decode", "vllm_ttft", agg)
                p_q_raw, p_q_fb = _role_p99_or_p90("prefill", "vllm_queue_time", agg)
                used_p90_fallback = used_p90_fallback or p_ttft_fb or d_ttft_fb or p_q_fb
            else:
                p_ttft = _role_stage_val("prefill", f"vllm_ttft_{metric_q}_ms", agg=agg)
                d_ttft = _role_stage_val("decode", f"vllm_ttft_{metric_q}_ms", agg=agg)
                p_q_raw = _role_stage_val("prefill", f"vllm_queue_time_{slice_name}_ms")

            p_ttft_mean = _role_stage_val("prefill", "vllm_ttft_mean_ms")
            p_q_mean = _role_stage_val("prefill", "vllm_queue_time_mean_ms")
            p_queue_eff = (
                (p_q_mean if p_q_mean is not None else p_q_raw)
                if slice_name == "mean"
                else _effective_role_queue(p_q_raw, p_q_mean, slice_name, p_ttft, p_ttft_mean)
            )

            if p_queue_eff is not None and p_ttft is not None:
                queue_ms: float | None = round(min(alpha * p_queue_eff, alpha * p_ttft), 3)
            elif p_queue_eff is not None:
                queue_ms = round(alpha * p_queue_eff, 3)
            else:
                queue_ms = None

            prefill_api_overhead_ms: float | None = None
            prefill_ipc_parse_ms: float | None = None
            prefill_http_asgi_ms: float | None = None
            nixl_post_ms: float | None = None
            decode_queue_ms: float | None = None
            decode_prefill_ms: float | None = None

            if slice_name == "mean":
                p_prefill_exec = _role_stage_val("prefill", "vllm_prefill_time_mean_ms")
                p_http = _role_stage_val("prefill", "http_request_latency_mean_ms")
                if p_prefill_exec is not None:
                    if p_ttft is not None:
                        prefill_ms = round(min(alpha * p_prefill_exec, max(0.0, alpha * p_ttft - (queue_ms or 0.0))), 3)
                    else:
                        prefill_ms = round(alpha * p_prefill_exec, 3)
                    if p_http is not None or p_ttft is not None:
                        p_total = (
                            max(p_http, p_ttft)
                            if (p_http is not None and p_ttft is not None)
                            else (p_http if p_http is not None else p_ttft)
                        )
                        if p_total is not None:
                            prefill_api_overhead_ms = round(
                                max(0.0, alpha * p_total - (queue_ms or 0.0) - (prefill_ms or 0.0)),
                                3,
                            )
                        if p_ttft is not None:
                            prefill_ipc_parse_ms = round(
                                max(0.0, alpha * p_ttft - (queue_ms or 0.0) - (prefill_ms or 0.0)),
                                3,
                            )
                        if p_http is not None and p_ttft is not None:
                            prefill_http_asgi_ms = round(max(0.0, alpha * (p_http - p_ttft)), 3)
                elif p_ttft is not None:
                    prefill_ms = round(max(0.0, alpha * p_ttft - (queue_ms or 0.0)), 3)
                else:
                    prefill_ms = None
                nixl_post_ms = _srv_stage_val(("nixl_post_latency_mean_ms",), "nixl_post_latency_mean_ms")
                decode_queue_ms = _role_stage_val("decode", "vllm_queue_time_mean_ms")
                decode_prefill_ms = _role_stage_val("decode", "vllm_prefill_time_mean_ms")
            elif p_ttft is not None:
                prefill_ms = round(max(0.0, alpha * p_ttft - (queue_ms or 0.0)), 3)
            else:
                if is_p99:
                    p_prefill_raw, p_pre_fb = _role_p99_or_p90("prefill", "vllm_prefill_time", agg)
                    used_p90_fallback = used_p90_fallback or p_pre_fb
                else:
                    p_prefill_raw = _role_stage_val("prefill", f"vllm_prefill_time_{slice_name}_ms")
                prefill_ms = round(alpha * p_prefill_raw, 3) if p_prefill_raw is not None else None

            if nixl_ms is not None:
                if d_ttft is not None:
                    kv_transfer_ms: float | None = round(min(alpha * nixl_ms, d_ttft), 3)
                else:
                    kv_transfer_ms = round(alpha * nixl_ms, 3)
            else:
                kv_transfer_ms = None

            decode_ttft_step_ms: float | None = (
                round(max(0.0, d_ttft - (kv_transfer_ms or 0.0)), 3) if d_ttft is not None else None
            )

            if is_p99:
                decode_ms, dec_fb = _role_p99_or_p90("decode", "vllm_decode_time", agg)
                used_p90_fallback = used_p90_fallback or dec_fb
                if decode_ms is None:
                    decode_ms, dec_srv_fb = _srv_p99_or_p90("vllm_decode_time", agg)
                    used_p90_fallback = used_p90_fallback or dec_srv_fb
            else:
                decode_ms = _role_stage_val("decode", f"vllm_decode_time_{slice_name}_ms")
                if decode_ms is None:
                    decode_ms = _srv_stage_val(
                        (f"vllm_decode_time_{slice_name}_ms",),
                        f"vllm_decode_time_{slice_name}_ms",
                    )

            if p_ttft is not None or d_ttft is not None:
                server_ttft: float | None = round(
                    (alpha * p_ttft if p_ttft is not None else 0.0) + (d_ttft if d_ttft is not None else 0.0),
                    3,
                )
            else:
                server_ttft = _srv_stage_val((f"vllm_ttft_{metric_q}_ms",), f"vllm_ttft_{metric_q}_ms", agg=agg)

            return {
                "queue_ms": queue_ms,
                "prefill_ms": prefill_ms,
                "prefill_api_overhead_ms": prefill_api_overhead_ms,
                "prefill_ipc_parse_ms": prefill_ipc_parse_ms,
                "prefill_http_asgi_ms": prefill_http_asgi_ms,
                "kv_transfer_ms": kv_transfer_ms,
                "decode_ttft_step_ms": decode_ttft_step_ms,
                "nixl_post_ms": nixl_post_ms,
                "decode_queue_ms": decode_queue_ms,
                "decode_prefill_ms": decode_prefill_ms,
                "decode_ms": decode_ms,
                "server_ttft": server_ttft,
                "p_ttft": p_ttft,
                "d_ttft": d_ttft,
                "used_p90_fallback": used_p90_fallback,
            }

        def _assemble_server_slice_dict(
            *,
            slice_name: str,
            epp_proc_ms: float | None,
            epp_sched_ms: float | None,
            epp_stage_source: str | None,
            epp_render_ms: float | None,
            epp_framing_ms: float | None,
            epp_ttft_ms: float | None,
            queue_ms: float | None,
            prefill_ms: float | None,
            prefill_api_overhead_ms: float | None,
            prefill_ipc_parse_ms: float | None,
            prefill_http_asgi_ms: float | None,
            in_cluster_routing_ms: float | None,
            kv_transfer_ms: float | None,
            decode_ttft_step_ms: float | None,
            nixl_post_ms: float | None,
            decode_queue_ms: float | None,
            decode_prefill_ms: float | None,
            gw_ms: float | None,
            gateway_attribution_mode: str,
            decode_ms: float | None,
            client_ttft: float | None,
            client_e2e: float | None,
            server_ttft: float | None,
            server_e2e: float | None,
            ttft_skew_ms: float | None,
            server_ttft_overrun_ms: float | None,
            server_ttft_clamped: bool,
            slice_caveat: str | None,
            slice_note: str | None,
        ) -> dict[str, Any]:
            epp_eff_ms = epp_proc_ms if epp_stage_source == "epp_processing" else epp_sched_ms
            ttft_parts = [
                v
                for v in (
                    epp_eff_ms,
                    queue_ms,
                    prefill_ms,
                    prefill_api_overhead_ms,
                    in_cluster_routing_ms,
                    kv_transfer_ms,
                    decode_ttft_step_ms,
                    gw_ms,
                )
                if v is not None
            ]
            ttft_stage = round(sum(ttft_parts), 3) if ttft_parts else None
            total_parts = [
                v
                for v in (
                    epp_eff_ms,
                    queue_ms,
                    prefill_ms,
                    prefill_api_overhead_ms,
                    in_cluster_routing_ms,
                    kv_transfer_ms,
                    decode_ttft_step_ms,
                    gw_ms,
                    decode_ms,
                )
                if v is not None
            ]
            total_stage = round(sum(total_parts), 3) if total_parts else None

            e2e_map = {
                "epp_processing": epp_proc_ms if epp_stage_source == "epp_processing" else None,
                "epp_scheduling": epp_sched_ms if epp_stage_source == "epp_scheduling" else None,
                "queue_time": queue_ms,
                "prefill_time": prefill_ms,
                "prefill_api_overhead": prefill_api_overhead_ms,
                "in_cluster_routing": in_cluster_routing_ms,
                "kv_transfer": kv_transfer_ms,
                "decode_ttft_step": decode_ttft_step_ms,
                "gateway_overhead": gw_ms,
                "decode_time": decode_ms,
            }
            # A pool-scoped slice without its own decode stage cannot attribute E2E shares.
            if total_stage is not None and total_stage > 0.0 and not (pool_scope and decode_ms is None):
                share_e2e = {
                    k: (round(v / total_stage * 100.0, 1) if v is not None else None) for k, v in e2e_map.items()
                }
            else:
                share_e2e = dict.fromkeys(_STAGE_E2E_KEYS)

            ttft_map = {
                "epp_processing": epp_proc_ms if epp_stage_source == "epp_processing" else None,
                "epp_scheduling": epp_sched_ms if epp_stage_source == "epp_scheduling" else None,
                "queue_time": queue_ms,
                "prefill_time": prefill_ms,
                "prefill_api_overhead": prefill_api_overhead_ms,
                "in_cluster_routing": in_cluster_routing_ms,
                "kv_transfer": kv_transfer_ms,
                "decode_ttft_step": decode_ttft_step_ms,
                "gateway_overhead": gw_ms,
            }
            if ttft_stage is not None and ttft_stage > 0.0:
                share_ttft = {
                    k: (round(v / ttft_stage * 100.0, 1) if v is not None else None) for k, v in ttft_map.items()
                }
            else:
                share_ttft = dict.fromkeys(_STAGE_TTFT_KEYS)

            return {
                "available": True,
                "source": "server_telemetry",
                "additive": slice_name == "mean",
                "epp_processing_ms": epp_proc_ms,
                "epp_scheduling_ms": epp_sched_ms,
                "epp_stage_source": epp_stage_source,
                "epp_render_ms": epp_render_ms,
                "epp_framing_ms": epp_framing_ms,
                "epp_ttft_ms": epp_ttft_ms,
                "queue_time_ms": queue_ms,
                "prefill_time_ms": prefill_ms,
                "prefill_api_overhead_ms": prefill_api_overhead_ms,
                "prefill_ipc_parse_ms": prefill_ipc_parse_ms,
                "prefill_http_asgi_ms": prefill_http_asgi_ms,
                "in_cluster_routing_ms": in_cluster_routing_ms,
                "kv_transfer_ms": kv_transfer_ms,
                "decode_ttft_step_ms": decode_ttft_step_ms,
                "nixl_post_ms": nixl_post_ms,
                "decode_queue_ms": decode_queue_ms,
                "decode_prefill_ms": decode_prefill_ms,
                "gateway_overhead_ms": gw_ms,
                "gateway_attribution_mode": gateway_attribution_mode,
                "ttft_unattributed_ms": None,
                "decode_time_ms": decode_ms,
                "ttft_stage_ms": ttft_stage,
                "total_stage_ms": total_stage,
                "client_ttft_ms": client_ttft,
                "client_e2e_ms": client_e2e,
                "server_ttft_ms": server_ttft,
                "server_e2e_ms": server_e2e,
                "ttft_skew_ms": ttft_skew_ms,
                "server_ttft_overrun_ms": server_ttft_overrun_ms,
                "server_ttft_clamped": server_ttft_clamped,
                "caveat": slice_caveat,
                "slice_note": slice_note,
                "reconciliation": _make_reconciliation(
                    slice_name=slice_name,
                    client_e2e=client_e2e,
                    total_stage=total_stage,
                ),
                "share_of_e2e_pct": share_e2e,
                "share_of_ttft_pct": share_ttft,
            }

        def _build_server_slice(
            *,
            slice_name: str,
            epp_sched_ms: float | None,
            epp_proc_ms: float | None = None,
            epp_render_ms: float | None = None,
            epp_ttft_ms: float | None = None,
            queue_ms: float | None,
            prefill_ms: float | None,
            prefill_api_overhead_ms: float | None = None,
            prefill_ipc_parse_ms: float | None = None,
            prefill_http_asgi_ms: float | None = None,
            kv_transfer_ms: float | None,
            decode_ttft_step_ms: float | None,
            nixl_post_ms: float | None = None,
            decode_queue_ms: float | None = None,
            decode_prefill_ms: float | None = None,
            decode_ms: float | None,
            client_ttft: float | None,
            client_e2e: float | None,
            server_ttft: float | None,
            server_e2e: float | None,
            p_ttft: float | None = None,
            d_ttft: float | None = None,
            is_pd_role_separated: bool = False,
            slice_note: str | None = None,
        ) -> dict[str, Any]:
            if (
                queue_ms is None
                and prefill_ms is None
                and kv_transfer_ms is None
                and decode_ttft_step_ms is None
                and decode_ms is None
            ):
                return _empty_slice("unavailable")

            has_engine_ttft = (
                queue_ms is not None
                or prefill_ms is not None
                or prefill_api_overhead_ms is not None
                or kv_transfer_ms is not None
                or decode_ttft_step_ms is not None
            )
            server_ttft_clamped = (
                (slice_name != "mean")
                and (
                    (
                        is_pd_role_separated
                        and ((alpha > 0.0 and (p_ttft or 0.0) >= 9500.0) or (d_ttft or 0.0) >= 9500.0)
                    )
                    or (not is_pd_role_separated and (server_ttft or 0.0) >= 9500.0)
                )
                and (client_ttft is not None and server_ttft is not None and client_ttft > server_ttft + 500.0)
            )

            epp_stage_source = (
                "epp_processing"
                if epp_proc_ms is not None
                else ("epp_scheduling" if epp_sched_ms is not None else None)
            )
            epp_eff_ms = epp_proc_ms if epp_stage_source == "epp_processing" else epp_sched_ms
            epp_framing_ms: float | None = None
            if (
                slice_name == "mean"
                and epp_proc_ms is not None
                and (epp_render_ms is not None or epp_sched_ms is not None)
            ):
                epp_framing_ms = round(max(0.0, epp_proc_ms - (epp_render_ms or 0.0) - (epp_sched_ms or 0.0)), 3)

            valid_epp_ttft = _valid_epp_ttft(epp_ttft_ms)
            gateway_attribution_mode = (
                "epp_bounded" if (valid_epp_ttft is not None and has_engine_ttft) else "unbounded_residual"
            )

            inner_sum = round(
                (epp_eff_ms or 0.0)
                + (queue_ms or 0.0)
                + (prefill_ms or 0.0)
                + (prefill_api_overhead_ms or 0.0)
                + (kv_transfer_ms or 0.0)
                + (decode_ttft_step_ms or 0.0),
                3,
            )
            in_cluster_routing_ms: float | None = (
                round(max(0.0, valid_epp_ttft - inner_sum), 3)
                if gateway_attribution_mode == "epp_bounded" and valid_epp_ttft is not None
                else None
            )

            gw_ms: float | None = None
            ttft_skew_ms: float | None = None
            server_ttft_overrun_ms: float | None = None
            slice_caveat: str | None = None
            eff_note = slice_note

            measured_ttft_sum = round(inner_sum + (in_cluster_routing_ms or 0.0), 3)

            if server_ttft_clamped:
                gw_ms = None
                slice_caveat = (
                    "Server TTFT quantile hit the 10 s Prometheus histogram ceiling; "
                    "see Mean slice for unclamped exact additive attribution."
                )
            elif client_ttft is not None and has_engine_ttft:
                delta = round(client_ttft - measured_ttft_sum, 3)
                if delta >= 0.0:
                    gw_ms = delta
                else:
                    gw_ms = 0.0
                    ttft_skew_ms = delta
                    server_ttft_overrun_ms = round(-delta, 3)
                    if (
                        slice_name == "mean"
                        and measured_ttft_sum > client_ttft + max(1.0, 0.05 * client_ttft)
                        and eff_note is None
                    ):
                        eff_note = (
                            f"Measured server stages ({measured_ttft_sum:.1f} ms) exceed Client Mean TTFT "
                            f"({client_ttft:.1f} ms) by {server_ttft_overrun_ms:.1f} ms due to scrape-window skew; "
                            "measured values are preserved without rescaling."
                        )

            if (
                slice_caveat is None
                and gateway_attribution_mode == "unbounded_residual"
                and gw_ms is not None
                and gw_ms > 0.0
            ):
                slice_caveat = _UNBOUNDED_RESIDUAL_CAVEAT_PD if is_pd_role_separated else _UNBOUNDED_RESIDUAL_CAVEAT_AGG

            return _assemble_server_slice_dict(
                slice_name=slice_name,
                epp_proc_ms=round(epp_proc_ms, 3) if epp_proc_ms is not None else None,
                epp_sched_ms=round(epp_sched_ms, 3) if epp_sched_ms is not None else None,
                epp_stage_source=epp_stage_source,
                epp_render_ms=round(epp_render_ms, 3) if (slice_name == "mean" and epp_render_ms is not None) else None,
                epp_framing_ms=epp_framing_ms,
                epp_ttft_ms=valid_epp_ttft,
                queue_ms=queue_ms,
                prefill_ms=prefill_ms,
                prefill_api_overhead_ms=prefill_api_overhead_ms,
                prefill_ipc_parse_ms=prefill_ipc_parse_ms,
                prefill_http_asgi_ms=prefill_http_asgi_ms,
                in_cluster_routing_ms=in_cluster_routing_ms,
                kv_transfer_ms=kv_transfer_ms,
                decode_ttft_step_ms=decode_ttft_step_ms,
                nixl_post_ms=round(nixl_post_ms, 3) if (slice_name == "mean" and nixl_post_ms is not None) else None,
                decode_queue_ms=(
                    round(decode_queue_ms, 3) if (slice_name == "mean" and decode_queue_ms is not None) else None
                ),
                decode_prefill_ms=(
                    round(decode_prefill_ms, 3) if (slice_name == "mean" and decode_prefill_ms is not None) else None
                ),
                gw_ms=gw_ms,
                gateway_attribution_mode=gateway_attribution_mode,
                decode_ms=decode_ms,
                client_ttft=client_ttft,
                client_e2e=client_e2e,
                server_ttft=server_ttft,
                server_e2e=server_e2e,
                ttft_skew_ms=ttft_skew_ms,
                server_ttft_overrun_ms=server_ttft_overrun_ms,
                server_ttft_clamped=server_ttft_clamped,
                slice_caveat=slice_caveat,
                slice_note=eff_note,
            )

        def _build_pd_pooled_fallback_slice(
            *,
            slice_name: str,
            epp_ms: float | None,
            epp_proc_ms: float | None = None,
            nixl_ms: float | None,
            obs_ttft: float | None,
            obs_e2e: float | None,
            slice_note: str | None = None,
        ) -> dict[str, Any]:
            decode_ms = (
                round(max(0.0, obs_e2e - obs_ttft), 3) if (obs_ttft is not None and obs_e2e is not None) else None
            )
            ttft_stage = round(obs_ttft, 3) if obs_ttft is not None else None
            available = ttft_stage is not None or decode_ms is not None
            if not available:
                return _empty_slice("unavailable")

            epp_stage_source = (
                "epp_processing" if epp_proc_ms is not None else ("epp_scheduling" if epp_ms is not None else None)
            )
            epp_eff_ms = epp_proc_ms if epp_stage_source == "epp_processing" else epp_ms

            kv_ms: float | None = None
            if nixl_ms is not None:
                scaled_nixl = alpha * nixl_ms
                if obs_ttft is not None:
                    kv_ms = round(min(scaled_nixl, max(0.0, obs_ttft - (epp_eff_ms or 0.0))), 3)
                else:
                    kv_ms = round(scaled_nixl, 3)

            ttft_unattr_ms = (
                round(max(0.0, obs_ttft - ((epp_eff_ms or 0.0) + (kv_ms or 0.0))), 3) if obs_ttft is not None else None
            )
            total_stage = (
                round((ttft_stage or 0.0) + (decode_ms or 0.0), 3)
                if (ttft_stage is not None or decode_ms is not None)
                else None
            )

            if total_stage is not None and total_stage > 0.0:
                share_e2e: dict[str, float | None] = {
                    **dict.fromkeys(_STAGE_E2E_KEYS),
                    **(
                        {epp_stage_source: round(epp_eff_ms / total_stage * 100.0, 1)}
                        if (epp_stage_source and epp_eff_ms is not None)
                        else {}
                    ),
                    "kv_transfer": round(kv_ms / total_stage * 100.0, 1) if kv_ms is not None else None,
                    "decode_time": round(decode_ms / total_stage * 100.0, 1) if decode_ms is not None else None,
                    "ttft_unattributed": round(ttft_unattr_ms / total_stage * 100.0, 1)
                    if ttft_unattr_ms is not None
                    else None,
                }
            else:
                share_e2e = {**dict.fromkeys(_STAGE_E2E_KEYS), "ttft_unattributed": None}

            if ttft_stage is not None and ttft_stage > 0.0:
                share_ttft: dict[str, float | None] = {
                    **dict.fromkeys(_STAGE_TTFT_KEYS),
                    **(
                        {epp_stage_source: round(epp_eff_ms / ttft_stage * 100.0, 1)}
                        if (epp_stage_source and epp_eff_ms is not None)
                        else {}
                    ),
                    "kv_transfer": round(kv_ms / ttft_stage * 100.0, 1) if kv_ms is not None else None,
                    "ttft_unattributed": round(ttft_unattr_ms / ttft_stage * 100.0, 1)
                    if ttft_unattr_ms is not None
                    else None,
                }
            else:
                share_ttft = {**dict.fromkeys(_STAGE_TTFT_KEYS), "ttft_unattributed": None}

            return {
                "available": True,
                "source": "pd_pooled_fallback",
                "additive": slice_name == "mean",
                "epp_processing_ms": round(epp_proc_ms, 3) if epp_proc_ms is not None else None,
                "epp_scheduling_ms": epp_ms,
                "epp_stage_source": epp_stage_source,
                "epp_render_ms": None,
                "epp_framing_ms": None,
                "epp_ttft_ms": None,
                "queue_time_ms": None,
                "prefill_time_ms": None,
                "prefill_api_overhead_ms": None,
                "prefill_ipc_parse_ms": None,
                "prefill_http_asgi_ms": None,
                "in_cluster_routing_ms": None,
                "kv_transfer_ms": kv_ms,
                "decode_ttft_step_ms": None,
                "nixl_post_ms": None,
                "decode_queue_ms": None,
                "decode_prefill_ms": None,
                "gateway_overhead_ms": None,
                "gateway_attribution_mode": None,
                "ttft_unattributed_ms": ttft_unattr_ms,
                "decode_time_ms": decode_ms,
                "ttft_stage_ms": ttft_stage,
                "total_stage_ms": total_stage,
                "client_ttft_ms": obs_ttft,
                "client_e2e_ms": obs_e2e,
                "server_ttft_ms": None,
                "server_e2e_ms": None,
                "ttft_skew_ms": None,
                "server_ttft_overrun_ms": None,
                "server_ttft_clamped": False,
                "caveat": None,
                "slice_note": slice_note,
                "reconciliation": _make_reconciliation(
                    slice_name=slice_name,
                    client_e2e=obs_e2e,
                    total_stage=total_stage,
                ),
                "share_of_e2e_pct": share_e2e,
                "share_of_ttft_pct": share_ttft,
            }

        def _build_client_fallback_slice(
            obs_ttft: float | None,
            obs_e2e: float | None,
            *,
            slice_name: str = "p50",
            slice_note: str | None = None,
        ) -> dict[str, Any]:
            decode_ms = (
                round(max(0.0, obs_e2e - obs_ttft), 3) if (obs_ttft is not None and obs_e2e is not None) else None
            )
            ttft_stage = obs_ttft
            total_stage = (
                round((ttft_stage or 0.0) + (decode_ms or 0.0), 3)
                if (ttft_stage is not None or decode_ms is not None)
                else None
            )
            available = ttft_stage is not None or decode_ms is not None
            if not available:
                return _empty_slice("unavailable")
            share_e2e: dict[str, float | None] = {
                **dict.fromkeys(_STAGE_E2E_KEYS),
                "decode_time": (
                    round(decode_ms / total_stage * 100.0, 1)
                    if (total_stage is not None and total_stage > 0.0 and decode_ms is not None)
                    else None
                ),
                "ttft_unattributed": (
                    round(ttft_stage / total_stage * 100.0, 1)
                    if (total_stage is not None and total_stage > 0.0 and ttft_stage is not None)
                    else None
                ),
            }
            return {
                "available": True,
                "source": "client_fallback",
                "additive": slice_name == "mean",
                "epp_processing_ms": None,
                "epp_scheduling_ms": None,
                "epp_stage_source": None,
                "epp_render_ms": None,
                "epp_framing_ms": None,
                "epp_ttft_ms": None,
                "queue_time_ms": None,
                "prefill_time_ms": None,
                "prefill_api_overhead_ms": None,
                "prefill_ipc_parse_ms": None,
                "prefill_http_asgi_ms": None,
                "in_cluster_routing_ms": None,
                "kv_transfer_ms": None,
                "decode_ttft_step_ms": None,
                "nixl_post_ms": None,
                "decode_queue_ms": None,
                "decode_prefill_ms": None,
                "gateway_overhead_ms": None,
                "gateway_attribution_mode": None,
                "ttft_unattributed_ms": ttft_stage,
                "decode_time_ms": decode_ms,
                "ttft_stage_ms": ttft_stage,
                "total_stage_ms": total_stage,
                "client_ttft_ms": obs_ttft,
                "client_e2e_ms": obs_e2e,
                "server_ttft_ms": None,
                "server_e2e_ms": None,
                "ttft_skew_ms": None,
                "server_ttft_overrun_ms": None,
                "server_ttft_clamped": False,
                "caveat": None,
                "slice_note": slice_note,
                "reconciliation": _make_reconciliation(
                    slice_name=slice_name,
                    client_e2e=obs_e2e,
                    total_stage=total_stage,
                ),
                "share_of_e2e_pct": share_e2e,
                "share_of_ttft_pct": dict.fromkeys(_STAGE_TTFT_KEYS),
            }

        server_hist_keys = (
            "vllm_queue_time_p50_ms",
            "vllm_queue_time_p90_ms",
            "vllm_queue_time_p99_ms",
            "vllm_prefill_time_p50_ms",
            "vllm_prefill_time_p90_ms",
            "vllm_prefill_time_p99_ms",
            "vllm_decode_time_p50_ms",
            "vllm_decode_time_p90_ms",
            "vllm_decode_time_p99_ms",
            "vllm_ttft_p50_ms",
            "vllm_ttft_p90_ms",
            "vllm_ttft_p99_ms",
            "vllm_ttft_mean_ms",
        )
        has_server_histograms = (
            server_available
            and not is_legacy_pooled_pd
            and (
                has_role_separated_latency
                or tws_active
                or any(_nonneg(_stat_mean(summary, k)) is not None for k in server_hist_keys)
                or any(
                    _nonneg(pt.get(k)) is not None
                    for pt in steady_srv_points
                    if isinstance(pt, dict)
                    for k in server_hist_keys
                )
            )
        )

        client_ttft_min = _client_dist_val(steady, "ttft_ms", ("min",))
        client_ttft_p50 = _client_dist_val(steady, "ttft_ms", ("p50",))
        client_ttft_avg = _client_dist_val(steady, "ttft_ms", ("avg", "mean"))
        client_ttft_p90 = _client_dist_val(steady, "ttft_ms", ("p90",))
        client_ttft_p99 = _client_dist_val(steady, "ttft_ms", ("p99",))
        client_ttft_max = _client_dist_val(steady, "ttft_ms", ("max",))
        client_e2e_min = _client_dist_val(steady, "e2e_ms", ("min",))
        client_e2e_p50 = _client_dist_val(steady, "e2e_ms", ("p50",))
        client_e2e_avg = _client_dist_val(steady, "e2e_ms", ("avg", "mean"))
        client_e2e_p90 = _client_dist_val(steady, "e2e_ms", ("p90",))
        client_e2e_p99 = _client_dist_val(steady, "e2e_ms", ("p99",))
        client_e2e_max = _client_dist_val(steady, "e2e_ms", ("max",))

        has_client_latencies = any(
            v is not None
            for v in (
                client_ttft_min,
                client_ttft_p50,
                client_ttft_avg,
                client_ttft_p90,
                client_ttft_p99,
                client_ttft_max,
                client_e2e_min,
                client_e2e_p50,
                client_e2e_avg,
                client_e2e_p90,
                client_e2e_p99,
                client_e2e_max,
            )
        )

        top_caveat: str | None = None
        use_role_pd = False

        if is_legacy_pooled_pd and has_client_latencies:
            source = "pd_pooled_fallback"
            top_caveat = _PD_POOLED_CAVEAT
            min_slice = _build_client_fallback_slice(
                client_ttft_min,
                client_e2e_min,
                slice_name="min",
                slice_note=(
                    "Server stage histograms do not expose single-request minimums; showing exact client Min TTFT."
                ),
            )
            p50_slice = _build_pd_pooled_fallback_slice(
                slice_name="p50",
                epp_ms=_epp_for_slice("p50"),
                epp_proc_ms=_epp_proc_for_slice("p50"),
                nixl_ms=_srv_stage_val(("nixl_transfer_latency_p50_ms",), "nixl_transfer_latency_p50_ms"),
                obs_ttft=client_ttft_p50,
                obs_e2e=client_e2e_p50,
            )
            p90_slice = _build_pd_pooled_fallback_slice(
                slice_name="p90",
                epp_ms=_epp_for_slice("p90"),
                epp_proc_ms=_epp_proc_for_slice("p90"),
                nixl_ms=_srv_stage_val(("nixl_transfer_latency_p90_ms",), "nixl_transfer_latency_p90_ms"),
                obs_ttft=client_ttft_p90,
                obs_e2e=client_e2e_p90,
            )
            mean_slice = _build_pd_pooled_fallback_slice(
                slice_name="mean",
                epp_ms=_epp_for_slice("mean"),
                epp_proc_ms=_epp_proc_for_slice("mean"),
                nixl_ms=_srv_stage_val(("nixl_transfer_latency_mean_ms",), "nixl_transfer_latency_mean_ms"),
                obs_ttft=client_ttft_avg,
                obs_e2e=client_e2e_avg,
            )
            p99_slice = _build_pd_pooled_fallback_slice(
                slice_name="p99",
                epp_ms=_epp_for_slice("p99"),
                epp_proc_ms=_epp_proc_for_slice("p99"),
                nixl_ms=_srv_stage_val(("nixl_transfer_latency_p99_ms",), "nixl_transfer_latency_p99_ms", agg="p99"),
                obs_ttft=client_ttft_p99,
                obs_e2e=client_e2e_p99,
            )
            max_slice = _build_client_fallback_slice(
                client_ttft_max,
                client_e2e_max,
                slice_name="max",
                slice_note=(
                    "Server stage histograms do not expose per-request maximums; showing exact client Max TTFT."
                ),
            )
        elif has_server_histograms:
            source = "server_telemetry"
            use_role_pd = is_disaggregated and has_role_separated_latency

            def _slice_from_mode(
                slice_name: str,
                client_ttft: float | None,
                client_e2e: float | None,
            ) -> dict[str, Any]:
                is_p99 = slice_name == "p99"
                metric_q = slice_name
                agg = "p99" if is_p99 else "mean"
                epp_sched_ms = _epp_for_slice(slice_name)
                epp_proc_ms = _epp_proc_for_slice(slice_name)
                epp_render_ms = _epp_render_mean() if slice_name == "mean" else None
                epp_ttft_ms = _epp_ttft_for_slice(slice_name)
                used_p90_fallback = False
                slice_note: str | None = None
                pre_api_ms: float | None = None
                pre_ipc_ms: float | None = None
                pre_http_asgi_ms: float | None = None
                nixl_post_ms: float | None = None
                d_queue_ms: float | None = None
                d_prefill_ms: float | None = None

                if use_role_pd:
                    pd_stages = _compute_role_separated_stages(slice_name)
                    q_ms = pd_stages["queue_ms"]
                    pre_ms = pd_stages["prefill_ms"]
                    pre_api_ms = pd_stages["prefill_api_overhead_ms"]
                    pre_ipc_ms = pd_stages["prefill_ipc_parse_ms"]
                    pre_http_asgi_ms = pd_stages["prefill_http_asgi_ms"]
                    kv_ms = pd_stages["kv_transfer_ms"]
                    d_ft_ms = pd_stages["decode_ttft_step_ms"]
                    nixl_post_ms = pd_stages["nixl_post_ms"]
                    d_queue_ms = pd_stages["decode_queue_ms"]
                    d_prefill_ms = pd_stages["decode_prefill_ms"]
                    dec_ms = pd_stages["decode_ms"]
                    srv_ttft = pd_stages["server_ttft"]
                    p_ttft = pd_stages["p_ttft"]
                    d_ttft = pd_stages["d_ttft"]
                    used_p90_fallback = bool(pd_stages.get("used_p90_fallback"))
                    if d_ttft is None and (q_ms is not None or pre_ms is not None or kv_ms is not None):
                        gw_note_lbl = _stage_label(
                            "gateway_overhead",
                            gateway_attribution_mode="epp_bounded" if epp_ttft_ms is not None else "unbounded_residual",
                        )
                        slice_note = (
                            f"Decode pod TTFT histogram unavailable; Decode First-Token is omitted and "
                            f"{gw_note_lbl} includes Decode first-token time."
                        )
                else:
                    if is_p99:
                        srv_ttft, ttft_fb = _srv_p99_or_p90("vllm_ttft", agg)
                        q_raw, q_fb = _srv_p99_or_p90("vllm_queue_time", agg)
                        dec_ms, dec_fb = _srv_p99_or_p90("vllm_decode_time", agg)
                        used_p90_fallback = ttft_fb or q_fb or dec_fb
                    else:
                        srv_ttft = _srv_stage_val((f"vllm_ttft_{metric_q}_ms",), f"vllm_ttft_{metric_q}_ms", agg=agg)
                        q_raw = _srv_stage_val(
                            (f"vllm_queue_time_{slice_name}_ms",),
                            f"vllm_queue_time_{slice_name}_ms",
                        )
                        dec_ms = _srv_stage_val(
                            (f"vllm_decode_time_{slice_name}_ms",),
                            f"vllm_decode_time_{slice_name}_ms",
                        )
                    srv_ttft_mean = _srv_stage_val(("vllm_ttft_mean_ms",), "vllm_ttft_mean_ms")
                    q_mean = _srv_stage_val(("vllm_queue_time_mean_ms",), "vllm_queue_time_mean_ms")
                    q_eff = (
                        (q_mean if q_mean is not None else q_raw)
                        if slice_name == "mean"
                        else _effective_role_queue(q_raw, q_mean, slice_name, srv_ttft, srv_ttft_mean)
                    )
                    if q_eff is not None and srv_ttft is not None:
                        q_ms = round(min(q_eff, srv_ttft), 3)
                    elif q_eff is not None:
                        q_ms = round(q_eff, 3)
                    else:
                        q_ms = None

                    if slice_name == "mean":
                        eng_exec = _srv_stage_val(("vllm_prefill_time_mean_ms",), "vllm_prefill_time_mean_ms")
                        if eng_exec is not None and srv_ttft is not None:
                            pre_ms = round(min(eng_exec, max(0.0, srv_ttft - (q_ms or 0.0))), 3)
                            pre_api_ms = round(max(0.0, srv_ttft - (q_ms or 0.0) - pre_ms), 3)
                            pre_ipc_ms = pre_api_ms
                        elif srv_ttft is not None:
                            pre_ms = round(max(0.0, srv_ttft - (q_ms or 0.0)), 3)
                        elif eng_exec is not None:
                            pre_ms = round(eng_exec, 3)
                        else:
                            pre_ms = None
                    elif srv_ttft is not None:
                        pre_ms = round(max(0.0, srv_ttft - (q_ms or 0.0)), 3)
                    else:
                        if is_p99:
                            pre_raw, pre_fb = _srv_p99_or_p90("vllm_prefill_time", agg)
                            used_p90_fallback = used_p90_fallback or pre_fb
                        else:
                            pre_raw = _srv_stage_val(
                                (f"vllm_prefill_time_{slice_name}_ms",),
                                f"vllm_prefill_time_{slice_name}_ms",
                            )
                        pre_ms = round(pre_raw, 3) if pre_raw is not None else None
                    kv_ms = None
                    d_ft_ms = None
                    p_ttft = None
                    d_ttft = None

                if is_p99 and used_p90_fallback:
                    fallback_note = (
                        "Prefill/Queue P99 estimated from peak-window P90 histograms "
                        "(re-run to collect native P99 stage histograms)."
                    )
                    slice_note = f"{fallback_note} {slice_note}" if slice_note else fallback_note

                return _build_server_slice(
                    slice_name=slice_name,
                    epp_sched_ms=epp_sched_ms,
                    epp_proc_ms=epp_proc_ms,
                    epp_render_ms=epp_render_ms,
                    epp_ttft_ms=epp_ttft_ms,
                    queue_ms=q_ms,
                    prefill_ms=pre_ms,
                    prefill_api_overhead_ms=pre_api_ms,
                    prefill_ipc_parse_ms=pre_ipc_ms,
                    prefill_http_asgi_ms=pre_http_asgi_ms,
                    kv_transfer_ms=kv_ms,
                    decode_ttft_step_ms=d_ft_ms,
                    nixl_post_ms=nixl_post_ms,
                    decode_queue_ms=d_queue_ms,
                    decode_prefill_ms=d_prefill_ms,
                    decode_ms=dec_ms,
                    client_ttft=client_ttft,
                    client_e2e=client_e2e,
                    server_ttft=srv_ttft,
                    server_e2e=_srv_stage_val((f"vllm_e2e_{metric_q}_ms",), f"vllm_e2e_{metric_q}_ms", agg=agg),
                    p_ttft=p_ttft,
                    d_ttft=d_ttft,
                    is_pd_role_separated=use_role_pd,
                    slice_note=slice_note,
                )

            mean_server_keys = (
                "vllm_prefill_time_mean_ms",
                "vllm_decode_time_mean_ms",
                "vllm_ttft_mean_ms",
            )
            has_server_mean = (
                tws_active
                or any(_nonneg(_stat_mean(summary, k)) is not None for k in mean_server_keys)
                or any(
                    _nonneg(pt.get(k)) is not None
                    for pt in steady_srv_points
                    if isinstance(pt, dict)
                    for k in mean_server_keys
                )
                or (
                    use_role_pd
                    and any(_role_stage_val(r, k) is not None for r in ("prefill", "decode") for k in mean_server_keys)
                )
            )

            # Client latencies cover every pool of the Model Service, so a pool-scoped
            # breakdown is bounded by the pool's own EPP TTFT, never by the client residual.
            def _srv_client(value: float | None) -> float | None:
                return None if pool_scope else value

            if has_server_mean:
                mean_slice = _slice_from_mode("mean", _srv_client(client_ttft_avg), _srv_client(client_e2e_avg))
            elif client_ttft_avg is not None:
                mean_slice = _build_client_fallback_slice(
                    client_ttft_avg,
                    client_e2e_avg,
                    slice_name="mean",
                    slice_note="Server mean stage histograms were not recorded; showing exact client Mean TTFT.",
                )
            else:
                mean_slice = _empty_slice("unavailable")

            p50_slice = _slice_from_mode("p50", _srv_client(client_ttft_p50), _srv_client(client_e2e_p50))
            p90_slice = _slice_from_mode("p90", _srv_client(client_ttft_p90), _srv_client(client_e2e_p90))
            p99_slice = _slice_from_mode("p99", _srv_client(client_ttft_p99), _srv_client(client_e2e_p99))
            if not p99_slice["available"] and client_ttft_p99 is not None:
                p99_slice = _build_client_fallback_slice(
                    client_ttft_p99,
                    client_e2e_p99,
                    slice_name="p99",
                    slice_note="Server P99 stage histograms were not recorded; showing exact client P99 TTFT.",
                )

            min_slice = _build_client_fallback_slice(
                client_ttft_min,
                client_e2e_min,
                slice_name="min",
                slice_note=(
                    "Server stage histograms do not expose single-request minimums; showing exact client Min TTFT."
                ),
            )
            max_slice = _build_client_fallback_slice(
                client_ttft_max,
                client_e2e_max,
                slice_name="max",
                slice_note=(
                    "Server stage histograms do not expose per-request maximums; showing exact client Max TTFT."
                ),
            )
        elif has_client_latencies:
            source = "client_fallback"
            min_slice = _build_client_fallback_slice(client_ttft_min, client_e2e_min, slice_name="min")
            p50_slice = _build_client_fallback_slice(client_ttft_p50, client_e2e_p50, slice_name="p50")
            p90_slice = _build_client_fallback_slice(client_ttft_p90, client_e2e_p90, slice_name="p90")
            mean_slice = _build_client_fallback_slice(client_ttft_avg, client_e2e_avg, slice_name="mean")
            p99_slice = _build_client_fallback_slice(client_ttft_p99, client_e2e_p99, slice_name="p99")
            max_slice = _build_client_fallback_slice(client_ttft_max, client_e2e_max, slice_name="max")
        else:
            source = "unavailable"
            min_slice = _empty_slice("unavailable")
            p50_slice = _empty_slice("unavailable")
            p90_slice = _empty_slice("unavailable")
            mean_slice = _empty_slice("unavailable")
            p99_slice = _empty_slice("unavailable")
            max_slice = _empty_slice("unavailable")

        is_role_separated_pd = bool(source == "server_telemetry" and use_role_pd)
        pd_offload_ratio = round(alpha, 4) if is_role_separated_pd else None

        primary_slice: str | None = (
            "mean"
            if (mean_slice["available"] and mean_slice["source"] == "server_telemetry")
            else "p50"
            if p50_slice["available"]
            else "p90"
            if p90_slice["available"]
            else "mean"
            if mean_slice["available"]
            else "p99"
            if p99_slice["available"]
            else "min"
            if min_slice["available"]
            else "max"
            if max_slice["available"]
            else None
        )
        primary_obj = {
            "min": min_slice,
            "p50": p50_slice,
            "mean": mean_slice,
            "p90": p90_slice,
            "p99": p99_slice,
            "max": max_slice,
        }.get(primary_slice or "")

        def _dom_e2e_for(sl: dict[str, Any] | None) -> str | None:
            if not sl or not sl.get("available"):
                return None
            sl_src = sl.get("source")
            if sl_src == "pd_pooled_fallback":
                dec = sl.get("decode_time_ms")
                unattr = sl.get("ttft_unattributed_ms")
                kv = sl.get("kv_transfer_ms")
                if dec is not None and dec > (unattr or 0.0) and dec > (kv or 0.0):
                    return "decode_time"
                if kv is not None and kv > (dec or 0.0) and kv > (unattr or 0.0):
                    return "kv_transfer"
                return None
            return _pick_dominant_stage(
                sl.get("share_of_e2e_pct"),
                _STAGE_TIE_ORDER_E2E,
                client_fallback=(sl_src == "client_fallback"),
            )

        def _dom_ttft_for(sl: dict[str, Any] | None) -> str | None:
            if not sl or not sl.get("available"):
                return None
            sl_src = sl.get("source")
            if sl_src == "client_fallback":
                return None
            if sl_src == "pd_pooled_fallback":
                kv_share = (sl.get("share_of_ttft_pct") or {}).get("kv_transfer")
                return "kv_transfer" if (kv_share is not None and kv_share >= 50.0) else None
            return _pick_dominant_stage(
                sl.get("share_of_ttft_pct"),
                _STAGE_TIE_ORDER_TTFT,
                client_fallback=False,
            )

        dominant_e2e_stage = _dom_e2e_for(primary_obj)
        dominant_ttft_stage = _dom_ttft_for(primary_obj)
        dominant_e2e_stage_p90 = _dom_e2e_for(p90_slice)
        dominant_ttft_stage_p90 = _dom_ttft_for(p90_slice)

        if top_caveat is None:
            for sl in (p90_slice, p99_slice, mean_slice, p50_slice, max_slice):
                if sl.get("server_ttft_clamped") and sl.get("caveat"):
                    top_caveat = sl["caveat"]
                    break
        if top_caveat is None:
            for sl in (mean_slice, p50_slice, p90_slice, p99_slice, max_slice):
                if sl.get("caveat"):
                    top_caveat = sl["caveat"]
                    break

        if raw_marginal_out is not None:
            raw_marginal_out["epp"] = {
                "p50": _epp_for_slice("p50"),
                "mean": _epp_for_slice("mean"),
                "p90": _epp_for_slice("p90"),
                "p99": _epp_stage_val(
                    ("router_scheduler_latency_p99_ms", "router_scheduler_e2e_p99_ms"),
                    ("scheduler_latency_p99_ms", "scheduler_e2e_p99_ms"),
                    ("p99", "max", "mean"),
                    agg="p99",
                    tws_key=None,
                ),
            }
            raw_marginal_out["epp_processing"] = {s: _epp_proc_for_slice(s) for s in ("p50", "mean", "p90", "p99")}
            raw_marginal_out["epp_ttft"] = {s: _epp_ttft_for_slice(s) for s in ("p50", "mean", "p90", "p99")}
            raw_marginal_out["prefill_http"] = (
                {
                    s: _role_stage_val(
                        "prefill",
                        f"http_request_latency_{s}_ms",
                        agg=("p99" if s == "p99" else "mean"),
                    )
                    for s in ("p50", "mean", "p90", "p99")
                }
                if is_role_separated_pd
                else {}
            )
            raw_marginal_out["nixl"] = {
                s: _srv_stage_val(
                    (f"nixl_transfer_latency_{s}_ms",),
                    f"nixl_transfer_latency_{s}_ms",
                    agg=("p99" if s == "p99" else "mean"),
                )
                for s in ("p50", "mean", "p90", "p99")
            }
            raw_marginal_out["server_ttft"] = {
                s: _srv_stage_val(
                    (f"vllm_ttft_{s}_ms",),
                    f"vllm_ttft_{s}_ms",
                    agg=("p99" if s == "p99" else "mean"),
                )
                for s in ("p50", "mean", "p90", "p99")
            }

        # Build role_breakdown (for t96 + t97) whenever disaggregated
        role_breakdown: dict[str, Any] | None = None
        if is_disaggregated:

            def _role_wait_run_stats(role: str) -> dict[str, float | None]:
                wait_vals = [
                    _finite(pt.get(f"{role}_waiting_requests"))
                    for pt in steady_role_points
                    if _finite(pt.get(f"{role}_waiting_requests")) is not None
                ]
                run_vals = [
                    _finite(pt.get(f"{role}_running_requests"))
                    for pt in steady_role_points
                    if _finite(pt.get(f"{role}_running_requests")) is not None
                ]
                sbr = summary_by_role.get(role) if isinstance(summary_by_role.get(role), dict) else {}
                drv = derived_role_summary.get(role) if isinstance(derived_role_summary.get(role), dict) else {}
                role_pods = [
                    p
                    for p in (per_pod or [])
                    if isinstance(p, dict)
                    and not is_client_job_pod(p.get("pod"))
                    and not is_epp_pod(p.get("pod"), p.get("role"))
                    and _pod_role(p) == role
                ]
                pod_w_means = [
                    v for p in role_pods if (v := _nonneg((p.get("waiting_requests") or {}).get("mean"))) is not None
                ]
                pod_w_maxes = [
                    v for p in role_pods if (v := _nonneg((p.get("waiting_requests") or {}).get("max"))) is not None
                ]
                pod_r_means = [
                    v for p in role_pods if (v := _nonneg((p.get("running_requests") or {}).get("mean"))) is not None
                ]
                pod_r_maxes = [
                    v for p in role_pods if (v := _nonneg((p.get("running_requests") or {}).get("max"))) is not None
                ]
                sbr_w = _stat_mean(sbr, "waiting_requests")
                w_mean = (
                    round(sum(v for v in wait_vals if v is not None) / len(wait_vals), 3)
                    if wait_vals
                    else _nonneg(sbr_w if sbr_w is not None else drv.get("waiting_requests"))
                )
                if w_mean is None and pod_w_means:
                    w_mean = round(sum(pod_w_means), 3)
                w_max = (
                    round(max(v for v in wait_vals if v is not None), 3)
                    if wait_vals
                    else _nonneg(_stat_max(sbr, "waiting_requests"))
                )
                if w_max is None and pod_w_maxes:
                    w_max = round(max(pod_w_maxes), 3)
                w_frac = (
                    round(sum(1 for v in wait_vals if v is not None and v > 0.0) / len(wait_vals), 3)
                    if wait_vals
                    else None
                )
                sbr_r = _stat_mean(sbr, "running_requests")
                r_mean = (
                    round(sum(v for v in run_vals if v is not None) / len(run_vals), 3)
                    if run_vals
                    else _nonneg(sbr_r if sbr_r is not None else drv.get("running_requests"))
                )
                if r_mean is None and pod_r_means:
                    r_mean = round(sum(pod_r_means), 3)
                r_max = (
                    round(max(v for v in run_vals if v is not None), 3)
                    if run_vals
                    else _nonneg(_stat_max(sbr, "running_requests"))
                )
                if r_max is None and pod_r_maxes:
                    r_max = round(max(pod_r_maxes), 3)
                return {
                    "waiting_mean": w_mean,
                    "waiting_max": w_max,
                    "waiting_sustained_fraction": w_frac,
                    "running_mean": r_mean,
                    "running_max": r_max,
                }

            prefill_rb: dict[str, Any] = {}
            decode_rb: dict[str, Any] = {}
            d_ttft_mean_rb = _role_stage_val("decode", "vllm_ttft_mean_ms")
            d_q_mean_rb = _role_stage_val("decode", "vllm_queue_time_mean_ms")
            for s in ("p50", "p90", "p99", "mean"):
                rb_agg = "p99" if s == "p99" else "mean"
                if has_role_separated_latency and not is_legacy_pooled_pd:
                    p_q = _role_stage_val("prefill", f"vllm_queue_time_{s}_ms", agg=rb_agg)
                    p_pre = _role_stage_val("prefill", f"vllm_prefill_time_{s}_ms", agg=rb_agg)
                    p_dec = _role_stage_val("prefill", f"vllm_decode_time_{s}_ms", agg=rb_agg)
                    p_ttft = _role_stage_val("prefill", f"vllm_ttft_{s}_ms", agg=rb_agg)
                    p_e2e = _role_stage_val("prefill", f"vllm_e2e_{s}_ms", agg=rb_agg)

                    d_ttft = _role_stage_val("decode", f"vllm_ttft_{s}_ms", agg=rb_agg)
                    d_q_raw = _role_stage_val("decode", f"vllm_queue_time_{s}_ms", agg=rb_agg)
                    d_q_eff = (
                        d_q_mean_rb
                        if (s == "mean" and d_q_mean_rb is not None)
                        else _effective_role_queue(d_q_raw, d_q_mean_rb, s, d_ttft, d_ttft_mean_rb)
                    )
                    nixl_s = _srv_stage_val(
                        (f"nixl_transfer_latency_{s}_ms",),
                        f"nixl_transfer_latency_{s}_ms",
                        agg=rb_agg,
                    )
                    if d_q_eff is not None and nixl_s is not None:
                        kv_s = round(min(alpha * nixl_s, d_q_eff), 3)
                        d_q_excl = round(max(0.0, d_q_eff - kv_s), 3)
                    else:
                        d_q_excl = d_q_eff
                    d_pre = _role_stage_val("decode", f"vllm_prefill_time_{s}_ms", agg=rb_agg)
                    d_dec = _role_stage_val("decode", f"vllm_decode_time_{s}_ms", agg=rb_agg)
                    d_e2e = _role_stage_val("decode", f"vllm_e2e_{s}_ms", agg=rb_agg)
                else:
                    p_q = p_pre = p_dec = p_ttft = p_e2e = None
                    d_q_raw = d_q_excl = d_pre = d_dec = d_ttft = d_e2e = None

                prefill_rb[f"queue_{s}_ms"] = p_q
                prefill_rb[f"prefill_{s}_ms"] = p_pre
                prefill_rb[f"decode_{s}_ms"] = p_dec
                prefill_rb[f"ttft_{s}_ms"] = p_ttft
                prefill_rb[f"e2e_{s}_ms"] = p_e2e

                decode_rb[f"queue_raw_{s}_ms"] = d_q_raw
                decode_rb[f"queue_excl_kv_{s}_ms"] = d_q_excl
                decode_rb[f"prefill_{s}_ms"] = d_pre
                decode_rb[f"decode_{s}_ms"] = d_dec
                decode_rb[f"ttft_{s}_ms"] = d_ttft
                decode_rb[f"e2e_{s}_ms"] = d_e2e

            prefill_rb.update(_role_wait_run_stats("prefill"))
            decode_rb.update(_role_wait_run_stats("decode"))
            role_breakdown = {"prefill": prefill_rb, "decode": decode_rb}

        # Build aligned role_series lookup for per-timestamp role-separated P/D
        role_by_ts: dict[str, dict[str, Any]] = {}
        role_timed: list[tuple[float, dict[str, Any]]] = []
        for r_pt in role_series:
            if not isinstance(r_pt, dict):
                continue
            raw_ts = r_pt.get("timestamp")
            if isinstance(raw_ts, str) and raw_ts:
                role_by_ts[raw_ts] = r_pt
            ts_r = _parse_iso_ts(raw_ts)
            if ts_r is not None and origin_epoch is not None:
                role_timed.append((max(0.0, ts_r - origin_epoch), r_pt))

        def _match_role_pt(pt: dict[str, Any], t_rel: float, idx: int) -> dict[str, Any] | None:
            raw_ts = pt.get("timestamp")
            if isinstance(raw_ts, str) and raw_ts in role_by_ts:
                return role_by_ts[raw_ts]
            if role_timed:
                nearest_t, nearest_pt = min(role_timed, key=lambda item: abs(item[0] - t_rel))
                if abs(nearest_t - t_rel) <= max(step_seconds, 5.0):
                    return nearest_pt
            if not role_by_ts and not role_timed and 0 <= idx < len(role_series) and isinstance(role_series[idx], dict):
                return role_series[idx]
            return None

        def _per_point_stages(
            pt: dict[str, Any],
            r_pt: dict[str, Any] | None,
            q: str,
        ) -> tuple[float | None, float | None, float | None, float | None, float | None, float | None]:
            epp_v = _nonneg(pt.get(f"router_scheduler_latency_{q}_ms"))
            if epp_v is None:
                epp_v = _nonneg(pt.get(f"router_scheduler_e2e_{q}_ms"))

            if is_disaggregated and has_role_separated_latency:
                alpha_pt = _alpha_at_pt(pt)
                nixl_t = _nonneg(pt.get(f"nixl_transfer_latency_{q}_ms"))
                if r_pt is not None:
                    p_ttft_t = _nonneg(r_pt.get(f"prefill_vllm_ttft_{q}_ms"))
                    p_ttft_mean_t = _nonneg(r_pt.get("prefill_vllm_ttft_mean_ms"))
                    d_ttft_t = _nonneg(r_pt.get(f"decode_vllm_ttft_{q}_ms"))
                    p_q_raw_t = _nonneg(r_pt.get(f"prefill_vllm_queue_time_{q}_ms"))
                    p_q_mean_t = _nonneg(r_pt.get("prefill_vllm_queue_time_mean_ms"))
                    p_q_eff_t = _effective_role_queue(p_q_raw_t, p_q_mean_t, q, p_ttft_t, p_ttft_mean_t)

                    if p_q_eff_t is not None and p_ttft_t is not None:
                        q_v: float | None = round(min(alpha_pt * p_q_eff_t, alpha_pt * p_ttft_t), 3)
                    elif p_q_eff_t is not None:
                        q_v = round(alpha_pt * p_q_eff_t, 3)
                    else:
                        q_v = None

                    if p_ttft_t is not None:
                        pre_v: float | None = round(max(0.0, alpha_pt * p_ttft_t - (q_v or 0.0)), 3)
                    else:
                        p_pre_raw_t = _nonneg(r_pt.get(f"prefill_vllm_prefill_time_{q}_ms"))
                        if p_pre_raw_t is None:
                            p_pre_raw_t = _nonneg(pt.get(f"vllm_prefill_time_{q}_ms"))
                        pre_v = round(alpha_pt * p_pre_raw_t, 3) if p_pre_raw_t is not None else None

                    if nixl_t is not None:
                        kv_v: float | None = (
                            round(min(alpha_pt * nixl_t, d_ttft_t), 3)
                            if d_ttft_t is not None
                            else round(alpha_pt * nixl_t, 3)
                        )
                    else:
                        kv_v = None

                    d_ft_v: float | None = (
                        round(max(0.0, d_ttft_t - (kv_v or 0.0)), 3) if d_ttft_t is not None else None
                    )
                    dec_v = _nonneg(r_pt.get(f"decode_vllm_decode_time_{q}_ms"))
                    if dec_v is None:
                        dec_v = _nonneg(pt.get(f"vllm_decode_time_{q}_ms"))
                else:
                    srv_ttft_t = _nonneg(pt.get(f"vllm_ttft_{q}_ms"))
                    srv_ttft_mean_t = _nonneg(pt.get("vllm_ttft_mean_ms"))
                    q_raw_t = _nonneg(pt.get(f"vllm_queue_time_{q}_ms"))
                    q_mean_t = _nonneg(pt.get("vllm_queue_time_mean_ms"))
                    q_eff_t = _effective_role_queue(q_raw_t, q_mean_t, q, srv_ttft_t, srv_ttft_mean_t)
                    kv_v = round(alpha_pt * nixl_t, 3) if nixl_t is not None else None
                    q_v = (
                        round(min(q_eff_t, srv_ttft_t), 3)
                        if (q_eff_t is not None and srv_ttft_t is not None)
                        else q_eff_t
                    )
                    pre_v = (
                        round(max(0.0, srv_ttft_t - (q_v or 0.0)), 3)
                        if srv_ttft_t is not None
                        else _nonneg(pt.get(f"vllm_prefill_time_{q}_ms"))
                    )
                    d_ft_v = None
                    dec_v = _nonneg(pt.get(f"vllm_decode_time_{q}_ms"))
            else:
                srv_ttft_t = _nonneg(pt.get(f"vllm_ttft_{q}_ms"))
                srv_ttft_mean_t = _nonneg(pt.get("vllm_ttft_mean_ms"))
                q_raw_t = _nonneg(pt.get(f"vllm_queue_time_{q}_ms"))
                q_mean_t = _nonneg(pt.get("vllm_queue_time_mean_ms"))
                q_eff_t = _effective_role_queue(q_raw_t, q_mean_t, q, srv_ttft_t, srv_ttft_mean_t)
                kv_v = None
                d_ft_v = None
                q_v = (
                    round(min(q_eff_t, srv_ttft_t), 3) if (q_eff_t is not None and srv_ttft_t is not None) else q_eff_t
                )
                pre_v = (
                    round(max(0.0, srv_ttft_t - (q_v or 0.0)), 3)
                    if srv_ttft_t is not None
                    else _nonneg(pt.get(f"vllm_prefill_time_{q}_ms"))
                )
                dec_v = _nonneg(pt.get(f"vllm_decode_time_{q}_ms"))

            return epp_v, q_v, pre_v, kv_v, d_ft_v, dec_v

        # Build compact <= 120-pt series
        raw_series: list[dict[str, Any]] = []
        has_p90_series = False
        has_epp_series = False
        if source == "server_telemetry":
            for idx, pt in enumerate(srv_series):
                if not isinstance(pt, dict):
                    continue
                ts = _parse_iso_ts(pt.get("timestamp"))
                t_val = (
                    round(max(0.0, ts - origin_epoch), 2)
                    if (ts is not None and origin_epoch is not None)
                    else round(idx * step_seconds, 2)
                )
                r_pt = _match_role_pt(pt, t_val, idx) if (is_disaggregated and has_role_separated_latency) else None
                epp_p50, q_p50, pre_p50, kv_p50, d_ft_p50, dec_p50 = _per_point_stages(pt, r_pt, "p50")
                epp_p90, q_p90, pre_p90, kv_p90, d_ft_p90, dec_p90 = _per_point_stages(pt, r_pt, "p90")

                if any(v is not None for v in (q_p90, pre_p90, kv_p90, d_ft_p90, dec_p90, epp_p90)):
                    has_p90_series = True
                if epp_p50 is not None or epp_p90 is not None:
                    has_epp_series = True
                if not any(
                    v is not None
                    for v in (
                        epp_p50,
                        q_p50,
                        pre_p50,
                        kv_p50,
                        d_ft_p50,
                        dec_p50,
                        epp_p90,
                        q_p90,
                        pre_p90,
                        kv_p90,
                        d_ft_p90,
                        dec_p90,
                    )
                ):
                    continue
                row: dict[str, Any] = {
                    "t": t_val,
                    "epp_sched_ms": epp_p50,
                    "queue_ms": q_p50,
                    "prefill_ms": pre_p50,
                    "decode_ms": dec_p50,
                    "epp_sched_p90_ms": epp_p90,
                    "queue_p90_ms": q_p90,
                    "prefill_p90_ms": pre_p90,
                    "decode_p90_ms": dec_p90,
                }
                if kv_p50 is not None:
                    row["kv_transfer_ms"] = kv_p50
                if kv_p90 is not None:
                    row["kv_transfer_p90_ms"] = kv_p90
                if d_ft_p50 is not None:
                    row["decode_ttft_step_ms"] = d_ft_p50
                if d_ft_p90 is not None:
                    row["decode_ttft_step_p90_ms"] = d_ft_p90
                raw_series.append(row)
            if not has_p90_series:
                for row in raw_series:
                    row.pop("epp_sched_p90_ms", None)
                    row.pop("queue_p90_ms", None)
                    row.pop("prefill_p90_ms", None)
                    row.pop("kv_transfer_p90_ms", None)
                    row.pop("decode_ttft_step_p90_ms", None)
                    row.pop("decode_p90_ms", None)
        elif source == "pd_pooled_fallback":
            srv_timed: list[tuple[float, dict[str, Any]]] = []
            for idx, pt in enumerate(srv_series):
                if not isinstance(pt, dict):
                    continue
                ts = _parse_iso_ts(pt.get("timestamp"))
                t_srv = (
                    max(0.0, ts - origin_epoch) if (ts is not None and origin_epoch is not None) else idx * step_seconds
                )
                srv_timed.append((t_srv, pt))

            buckets = client_series.get("buckets") or []
            for idx, bucket in enumerate(buckets):
                if not isinstance(bucket, dict):
                    continue
                t_raw = _nonneg(bucket.get("mid_seconds"))
                t_val = round(t_raw if t_raw is not None else idx * step_seconds, 2)
                ttft_b = bucket.get("ttft") if isinstance(bucket.get("ttft"), dict) else bucket.get("ttft_ms")
                e2e_b = bucket.get("e2e") if isinstance(bucket.get("e2e"), dict) else bucket.get("e2e_ms")
                ttft_p50_b = _nonneg(ttft_b.get("p50")) if isinstance(ttft_b, dict) else None
                e2e_p50_b = _nonneg(e2e_b.get("p50")) if isinstance(e2e_b, dict) else None
                ttft_p90_b = _nonneg(ttft_b.get("p90")) if isinstance(ttft_b, dict) else None
                e2e_p90_b = _nonneg(e2e_b.get("p90")) if isinstance(e2e_b, dict) else None
                dec_p50_b = (
                    round(max(0.0, e2e_p50_b - ttft_p50_b), 3)
                    if (ttft_p50_b is not None and e2e_p50_b is not None)
                    else None
                )
                dec_p90_b = (
                    round(max(0.0, e2e_p90_b - ttft_p90_b), 3)
                    if (ttft_p90_b is not None and e2e_p90_b is not None)
                    else None
                )
                if not any(v is not None for v in (ttft_p50_b, dec_p50_b, ttft_p90_b, dec_p90_b)):
                    continue

                matched_srv: dict[str, Any] | None = None
                if srv_timed:
                    nearest_t, nearest_pt = min(srv_timed, key=lambda item: abs(item[0] - t_val))
                    if abs(nearest_t - t_val) <= max(step_seconds * 2.0, 15.0):
                        matched_srv = nearest_pt

                epp_p50_b: float | None = None
                epp_p90_b: float | None = None
                kv_p50_b: float | None = None
                kv_p90_b: float | None = None
                if matched_srv is not None:
                    alpha_b = _alpha_at_pt(matched_srv)
                    epp_p50_b = _nonneg(matched_srv.get("router_scheduler_latency_p50_ms"))
                    if epp_p50_b is None:
                        epp_p50_b = _nonneg(matched_srv.get("router_scheduler_e2e_p50_ms"))
                    epp_p90_b = _nonneg(matched_srv.get("router_scheduler_latency_p90_ms"))
                    if epp_p90_b is None:
                        epp_p90_b = _nonneg(matched_srv.get("router_scheduler_e2e_p90_ms"))
                    kv_p50_raw = _nonneg(matched_srv.get("nixl_transfer_latency_p50_ms"))
                    kv_p90_raw = _nonneg(matched_srv.get("nixl_transfer_latency_p90_ms"))
                    if kv_p50_raw is not None:
                        kv_p50_scaled = alpha_b * kv_p50_raw
                        kv_p50_b = (
                            round(min(kv_p50_scaled, max(0.0, ttft_p50_b - (epp_p50_b or 0.0))), 3)
                            if ttft_p50_b is not None
                            else round(kv_p50_scaled, 3)
                        )
                    if kv_p90_raw is not None:
                        kv_p90_scaled = alpha_b * kv_p90_raw
                        kv_p90_b = (
                            round(min(kv_p90_scaled, max(0.0, ttft_p90_b - (epp_p90_b or 0.0))), 3)
                            if ttft_p90_b is not None
                            else round(kv_p90_scaled, 3)
                        )

                unattr_p50_b = (
                    round(max(0.0, ttft_p50_b - ((epp_p50_b or 0.0) + (kv_p50_b or 0.0))), 3)
                    if ttft_p50_b is not None
                    else None
                )
                unattr_p90_b = (
                    round(max(0.0, ttft_p90_b - ((epp_p90_b or 0.0) + (kv_p90_b or 0.0))), 3)
                    if ttft_p90_b is not None
                    else None
                )

                if ttft_p90_b is not None or dec_p90_b is not None:
                    has_p90_series = True
                if epp_p50_b is not None or epp_p90_b is not None:
                    has_epp_series = True

                raw_series.append(
                    {
                        "t": t_val,
                        "epp_sched_ms": epp_p50_b,
                        "queue_ms": None,
                        "kv_transfer_ms": kv_p50_b,
                        "prefill_ms": None,
                        "ttft_unattributed_ms": unattr_p50_b,
                        "ttft_ms": ttft_p50_b,
                        "decode_ms": dec_p50_b,
                        "epp_sched_p90_ms": epp_p90_b,
                        "kv_transfer_p90_ms": kv_p90_b,
                        "ttft_unattributed_p90_ms": unattr_p90_b,
                        "ttft_p90_ms": ttft_p90_b,
                        "decode_p90_ms": dec_p90_b,
                    }
                )
            if not has_p90_series:
                for row in raw_series:
                    row.pop("epp_sched_p90_ms", None)
                    row.pop("kv_transfer_p90_ms", None)
                    row.pop("ttft_unattributed_p90_ms", None)
                    row.pop("ttft_p90_ms", None)
                    row.pop("decode_p90_ms", None)
        elif source == "client_fallback":
            buckets = client_series.get("buckets") or []
            for idx, bucket in enumerate(buckets):
                if not isinstance(bucket, dict):
                    continue
                t_raw = _nonneg(bucket.get("mid_seconds"))
                t_val = round(t_raw if t_raw is not None else idx * step_seconds, 2)
                ttft_b = bucket.get("ttft") if isinstance(bucket.get("ttft"), dict) else bucket.get("ttft_ms")
                e2e_b = bucket.get("e2e") if isinstance(bucket.get("e2e"), dict) else bucket.get("e2e_ms")
                ttft_p50_b = _nonneg(ttft_b.get("p50")) if isinstance(ttft_b, dict) else None
                e2e_p50_b = _nonneg(e2e_b.get("p50")) if isinstance(e2e_b, dict) else None
                ttft_p90_b = _nonneg(ttft_b.get("p90")) if isinstance(ttft_b, dict) else None
                e2e_p90_b = _nonneg(e2e_b.get("p90")) if isinstance(e2e_b, dict) else None
                dec_p50_b = (
                    round(max(0.0, e2e_p50_b - ttft_p50_b), 3)
                    if (ttft_p50_b is not None and e2e_p50_b is not None)
                    else None
                )
                dec_p90_b = (
                    round(max(0.0, e2e_p90_b - ttft_p90_b), 3)
                    if (ttft_p90_b is not None and e2e_p90_b is not None)
                    else None
                )
                if ttft_p90_b is not None or dec_p90_b is not None:
                    has_p90_series = True
                if not any(v is not None for v in (ttft_p50_b, dec_p50_b, ttft_p90_b, dec_p90_b)):
                    continue
                raw_series.append(
                    {
                        "t": t_val,
                        "epp_sched_ms": None,
                        "queue_ms": None,
                        "prefill_ms": None,
                        "ttft_ms": ttft_p50_b,
                        "decode_ms": dec_p50_b,
                        "ttft_p90_ms": ttft_p90_b,
                        "decode_p90_ms": dec_p90_b,
                    }
                )
            if not has_p90_series:
                for row in raw_series:
                    row.pop("ttft_p90_ms", None)
                    row.pop("decode_p90_ms", None)

        compact_series = _downsample_stage_series(raw_series, max_points=120)

        # Peak-window shift detection
        peak_window_shift: dict[str, Any] = {
            "detected": False,
            "baseline_stage": dominant_e2e_stage,
            "peak_stage": None,
            "peak_t_seconds": None,
            "peak_total_ms": None,
            "peak_stage_ms": None,
            "peak_stage_share_pct": None,
            "queue_peak_ms": None,
            "queue_peak_t_seconds": None,
            "tail_p90_stage": dominant_e2e_stage_p90,
            "summary": None,
        }
        if source == "server_telemetry" and len(steady_srv_points) >= 2:
            sample_metrics: list[tuple[float, float | None, bool, dict[str, float | None]]] = []
            for idx, pt in enumerate(steady_srv_points):
                if not isinstance(pt, dict):
                    continue
                ts = _parse_iso_ts(pt.get("timestamp"))
                t_sec = (
                    round(max(0.0, ts - origin_epoch), 1)
                    if (ts is not None and origin_epoch is not None)
                    else round(idx * step_seconds, 1)
                )
                r_pt = _match_role_pt(pt, t_sec, idx) if (is_disaggregated and has_role_separated_latency) else None
                has_pt_p90 = any(
                    _nonneg(pt.get(k)) is not None
                    for k in (
                        "vllm_queue_time_p90_ms",
                        "vllm_prefill_time_p90_ms",
                        "vllm_decode_time_p90_ms",
                        "vllm_ttft_p90_ms",
                    )
                ) or (
                    r_pt is not None
                    and any(
                        _nonneg(r_pt.get(k)) is not None
                        for k in (
                            "prefill_vllm_queue_time_p90_ms",
                            "prefill_vllm_prefill_time_p90_ms",
                            "prefill_vllm_ttft_p90_ms",
                            "decode_vllm_ttft_p90_ms",
                            "decode_vllm_decode_time_p90_ms",
                        )
                    )
                )
                q_key = "p90" if has_pt_p90 else "p50"
                epp_v, q_v, pre_v, kv_v, d_ft_v, dec_v = _per_point_stages(pt, r_pt, q_key)
                if q_v is None and pre_v is None and kv_v is None and d_ft_v is None and dec_v is None:
                    continue
                pt_total = sum(v for v in (epp_v, q_v, pre_v, kv_v, d_ft_v, dec_v) if v is not None)
                sample_metrics.append(
                    (
                        pt_total,
                        t_sec,
                        has_pt_p90,
                        {
                            "queue_time": q_v,
                            "prefill_time": pre_v,
                            "kv_transfer": kv_v,
                            "decode_ttft_step": d_ft_v,
                            "decode_time": dec_v,
                            "epp_scheduling": epp_v,
                        },
                    )
                )
            if sample_metrics:
                peak_total_ms_raw, peak_t, peak_used_p90, peak_stages = max(sample_metrics, key=lambda item: item[0])
                peak_stage: str | None = None
                peak_stage_val = 0.0
                for stage_key in _STAGE_TIE_ORDER_E2E:
                    val = peak_stages.get(stage_key)
                    if val is not None and val > 0.0 and val > peak_stage_val:
                        peak_stage_val = val
                        peak_stage = stage_key
                peak_total_ms = round(peak_total_ms_raw, 3)
                peak_stage_ms = round(peak_stage_val, 3) if peak_stage is not None else None
                peak_stage_share_pct = (
                    round(peak_stage_val / peak_total_ms_raw * 100.0, 1)
                    if (peak_stage is not None and peak_total_ms_raw > 0.0)
                    else None
                )
                baseline_total_ms = (
                    p90_slice["total_stage_ms"]
                    if (peak_used_p90 and p90_slice["available"] and p90_slice["total_stage_ms"])
                    else (p50_slice["total_stage_ms"] if p50_slice["available"] else mean_slice["total_stage_ms"])
                )

                queue_samples = [
                    (item[3]["queue_time"], item[1], item[0])
                    for item in sample_metrics
                    if item[3]["queue_time"] is not None
                ]
                queue_peak_ms: float | None = None
                queue_peak_t: float | None = None
                queue_peak_share_pct = 0.0
                if queue_samples:
                    q_val, q_t, q_pt_total = max(queue_samples, key=lambda item: item[0])
                    queue_peak_ms = round(q_val, 3)
                    queue_peak_t = q_t
                    if q_pt_total > 0.0:
                        queue_peak_share_pct = round(q_val / q_pt_total * 100.0, 1)

                cond_peak_shift = (
                    peak_stage is not None
                    and dominant_e2e_stage is not None
                    and peak_stage != dominant_e2e_stage
                    and peak_stage_share_pct is not None
                    and peak_stage_share_pct >= 35.0
                    and baseline_total_ms is not None
                    and baseline_total_ms > 0.0
                    and peak_total_ms >= 1.25 * baseline_total_ms
                )
                cond_tail_shift = (
                    dominant_e2e_stage_p90 is not None
                    and dominant_e2e_stage is not None
                    and dominant_e2e_stage_p90 != dominant_e2e_stage
                )
                cond_queue_spike = (
                    queue_peak_ms is not None
                    and queue_peak_ms >= 500.0
                    and (p50_slice.get("queue_time_ms") or 0.0) < 250.0
                    and queue_peak_share_pct >= 30.0
                )
                detected = bool(cond_peak_shift or cond_tail_shift or cond_queue_spike)
                summary_text: str | None = None
                if detected:
                    gw_mode_shift = (primary_obj or {}).get("gateway_attribution_mode") or mean_slice.get(
                        "gateway_attribution_mode"
                    )
                    base_label = (
                        _stage_label(
                            dominant_e2e_stage or "",
                            gateway_attribution_mode=gw_mode_shift,
                            is_role_separated_pd=is_role_separated_pd,
                        )
                        or "Baseline"
                    )
                    if (
                        cond_peak_shift
                        and peak_stage is not None
                        and peak_stage_share_pct is not None
                        and peak_stage_ms is not None
                    ):
                        t_label = f"{peak_t:.0f}s" if peak_t is not None else "peak"
                        peak_label = _stage_label(
                            peak_stage,
                            gateway_attribution_mode=gw_mode_shift,
                            is_role_separated_pd=is_role_separated_pd,
                        )
                        summary_text = (
                            f"Peak window at t={t_label} shifted dominant stage from {base_label} "
                            f"to {peak_label} ({peak_stage_share_pct:.1f}% share, {peak_stage_ms:.0f} ms)."
                        )
                    elif cond_queue_spike and queue_peak_ms is not None:
                        t_label = f"{queue_peak_t:.0f}s" if queue_peak_t is not None else "peak"
                        base_q_ms = p50_slice.get("queue_time_ms") or 0.0
                        summary_text = (
                            f"Peak queue spike at t={t_label} reached {queue_peak_ms:.0f} ms "
                            f"({queue_peak_share_pct:.1f}% share) vs {base_q_ms:.0f} ms P50 baseline."
                        )
                    elif cond_tail_shift and dominant_e2e_stage_p90 is not None:
                        p90_label = _stage_label(
                            dominant_e2e_stage_p90,
                            gateway_attribution_mode=gw_mode_shift,
                            is_role_separated_pd=is_role_separated_pd,
                        )
                        p90_share = (p90_slice.get("share_of_e2e_pct") or {}).get(dominant_e2e_stage_p90)
                        share_note = f" ({p90_share:.1f}% P90 share)" if p90_share is not None else ""
                        summary_text = f"Tail P90 shifted dominant stage from {base_label} to {p90_label}{share_note}."

                peak_window_shift = {
                    "detected": detected,
                    "baseline_stage": dominant_e2e_stage,
                    "peak_stage": peak_stage,
                    "peak_t_seconds": peak_t,
                    "peak_total_ms": peak_total_ms,
                    "peak_stage_ms": peak_stage_ms,
                    "peak_stage_share_pct": peak_stage_share_pct,
                    "queue_peak_ms": queue_peak_ms,
                    "queue_peak_t_seconds": queue_peak_t,
                    "tail_p90_stage": dominant_e2e_stage_p90,
                    "summary": summary_text,
                }

        if primary_slice is None:
            source = "unavailable"
            compact_series = []

        if "prometheus_counter_delta" in alignment_tiers_used:
            window_alignment = "prometheus_counter_delta"
        elif "rate_weighted_series" in alignment_tiers_used:
            window_alignment = "rate_weighted_series"
        elif "unweighted_series" in alignment_tiers_used:
            window_alignment = "unweighted_series"
        elif "summary_fallback" in alignment_tiers_used:
            window_alignment = "summary_fallback"
        else:
            window_alignment = "unavailable"

        top_gw_mode = (primary_obj or {}).get("gateway_attribution_mode") or mean_slice.get("gateway_attribution_mode")

        return {
            "decomposition_version": 3,
            "available": source != "unavailable" and primary_slice is not None,
            "source": source,
            "window_alignment": window_alignment,
            "gateway_attribution_mode": top_gw_mode,
            "topology_mode": topology_mode,
            "is_role_separated_pd": is_role_separated_pd,
            "pd_offload_ratio": pd_offload_ratio,
            "caveat": top_caveat,
            "has_p90_series": has_p90_series,
            "has_epp_series": has_epp_series,
            "primary_slice": primary_slice,
            "dominant_e2e_stage": dominant_e2e_stage,
            "dominant_ttft_stage": dominant_ttft_stage,
            "dominant_e2e_stage_p90": dominant_e2e_stage_p90,
            "dominant_ttft_stage_p90": dominant_ttft_stage_p90,
            "min": min_slice,
            "p50": p50_slice,
            "mean": mean_slice,
            "p90": p90_slice,
            "p99": p99_slice,
            "max": max_slice,
            "role_breakdown": role_breakdown,
            "peak_window_shift": peak_window_shift,
            "series": compact_series,
        }

    def _build_findings(
        self,
        *,
        verdict_code: str,
        err_rate_pct: float,
        drift_p90: float | None,
        kv_peak_pct: float | None,
        total_preemptions: float,
        waiting_sustained_frac: float,
        queue_wait_share: float | None,
        queue_depth_max: float = 0.0,
        ttft_p90: float | None,
        tpot_p90: float | None,
        e2e_p90: float | None = None,
        e2e_avg: float | None = None,
        e2e_max: float | None = None,
        e2e_slo_ms: float | None = None,
        attainment_pct: float | None = None,
        pod_skew_ratio: float | None,
        pod_skew_is_triggered: bool | None = None,
        pod_skew_detail: dict[str, Any] | None = None,
        cache_gap_pct: float | None,
        epp_expected_hit: float | None = None,
        vllm_actual_hit: float | None = None,
        followup_turn_miss_pct: float | None = None,
        rvc_engine_recomputed_tok_s: float | None = None,
        rvc_engine_fresh_tok_s: float | None = None,
        rvc_engine_cached_tok_s: float | None = None,
        rvc_engine_sent_tok_s: float | None = None,
        token_flow: dict[str, Any] | None = None,
        server_summary: dict[str, Any] | None = None,
        server_available: bool,
        ttft_slo_ms: float | None = None,
        backend_name: str = "aiperf",
        cpu_kv_offload_active: bool = False,
        cpu_kv_peak_pct: float | None = None,
        gpu_mem_util: float | None = None,
        prefix_caching_active: bool = False,
        is_disaggregated: bool = False,
        has_prefill_role: bool = False,
        has_decode_role: bool = False,
        has_both_pd_roles: bool = False,
        pd_role_ctx: dict[str, dict[str, Any]] | None = None,
        queue_role: str | None = None,
        kv_role: str | None = None,
        skew_role: str | None = None,
        pd_decode_queued_ttft: bool = False,
        serving_replica_count: int | None = None,
        epp_present: bool = False,
        stage_latency_breakdown: dict[str, Any] | None = None,
        nixl_bandwidth: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        slb = stage_latency_breakdown or {}
        slb_source = slb.get("source")
        slb_primary_key = slb.get("primary_slice")
        slb_primary = (slb.get(slb_primary_key) if slb_primary_key in {"p50", "p90", "mean"} else {}) or {}
        slb_p90 = slb.get("p90") or {}
        slb_dom_e2e = slb.get("dominant_e2e_stage")
        slb_dom_ttft = slb.get("dominant_ttft_stage")
        slb_shift = slb.get("peak_window_shift") or {}
        p_ctx = pd_role_ctx["prefill"] if pd_role_ctx else {}
        d_ctx = pd_role_ctx["decode"] if pd_role_ctx else {}

        nixl_finding: dict[str, Any] | None = None
        if isinstance(nixl_bandwidth, dict) and nixl_bandwidth.get("available"):
            nb_status = nixl_bandwidth.get("status")
            if nb_status in {"backpressure_or_errors", "bandwidth_saturated", "slow_path_suspected"}:
                nb_sum = nixl_bandwidth.get("summary") or {}
                nb_sev = nixl_bandwidth.get("severity") or "warning"
                nb_t_sig = (nixl_bandwidth.get("transport_signal") or {}).get("classification")
                nb_recs = nixl_bandwidth.get("recommendations") or []
                nb_ev: list[str] = []
                if nb_sum.get("agg_bw_mean_gbps") is not None:
                    peak_v = nb_sum.get("agg_bw_max_gbps")
                    peak_txt = f" (peak {peak_v:.2f} Gb/s)" if peak_v is not None else ""
                    nb_ev.append(f"Aggregate BW: {nb_sum['agg_bw_mean_gbps']:.2f} Gb/s{peak_txt}")
                if nb_sum.get("effective_bw_gbps") is not None:
                    nb_ev.append(f"Effective BW: {nb_sum['effective_bw_gbps']:.2f} Gb/s")
                if nb_sum.get("latency_p99_ms") is not None:
                    p50_v = nb_sum.get("latency_p50_ms")
                    p50_txt = f"P50 {p50_v:.1f} ms / " if p50_v is not None else ""
                    nb_ev.append(f"Latency: {p50_txt}P99 {nb_sum['latency_p99_ms']:.1f} ms")
                elif nb_sum.get("latency_mean_ms") is not None:
                    nb_ev.append(f"Latency mean: {nb_sum['latency_mean_ms']:.1f} ms")
                if nb_sum.get("kv_transfer_share_ttft_pct") is not None:
                    nb_ev.append(f"TTFT share: {nb_sum['kv_transfer_share_ttft_pct']:.1f}%")
                if nb_t_sig and nb_t_sig != "unavailable":
                    nb_ev.append(f"Transport signal: {nb_t_sig}")

                if nb_status == "backpressure_or_errors":
                    f_tot = nb_sum.get("failed_transfers_total") or 0.0
                    n_tot = nb_sum.get("failed_notifications_total") or 0.0
                    e_tot = nb_sum.get("expired_requests_total") or 0.0
                    if f_tot > 1e-6 or n_tot > 1e-6:
                        nb_metric = "nixl_failed_transfers_total"
                        nb_value = f"{f_tot + n_tot:.1f} (expired: {e_tot:.1f})"
                    else:
                        nb_metric = "nixl_expired_requests_total"
                        nb_value = f"{e_tot:.1f}"
                    nb_code = "nixl_backpressure"
                    nb_title = "NIXL KV transfer errors or expired requests detected"
                elif nb_status == "bandwidth_saturated":
                    nb_code = "nixl_bandwidth_saturation"
                    nb_title = "NIXL interconnect bandwidth saturation degraded transfer latency"
                    if nb_sum.get("latency_p99_ms") is not None:
                        nb_metric = "nixl_latency_p99_ms"
                        nb_value = f"{nb_sum['latency_p99_ms']:.1f} ms"
                    else:
                        nb_metric = "kv_transfer_share_ttft_pct"
                        nb_value = f"{nb_sum.get('kv_transfer_share_ttft_pct') or 0.0:.1f}%"
                else:
                    nb_code = "nixl_slow_transport"
                    nb_title = "Low effective NIXL KV transfer bandwidth (slow transport path suspected)"
                    nb_metric = "nixl_effective_bw_gbps"
                    nb_value = (
                        f"{nb_sum['effective_bw_gbps']:.2f} Gb/s"
                        if nb_sum.get("effective_bw_gbps") is not None
                        else "N/A"
                    )

                nixl_finding = {
                    "severity": nb_sev,
                    "code": nb_code,
                    "title": nb_title,
                    "category": "interconnect",
                    "tab": "transfer",
                    "anchor": "dt-nixl",
                    "metric": nb_metric,
                    "value": nb_value,
                    "recommendation": " ".join(nb_recs[:2]) if nb_recs else "Inspect NIXL interconnect health.",
                }
                if is_disaggregated and has_both_pd_roles:
                    nixl_finding["role"] = "both"
                if nixl_bandwidth.get("diagnosis"):
                    nixl_finding["description"] = nixl_bandwidth["diagnosis"]
                if nb_ev:
                    nixl_finding["evidence"] = nb_ev

        def _pd_queue_recommendation(role: str | None) -> str:
            if role == "decode":
                d_reps = d_ctx.get("replica_count")
                rep_note = " (currently 1 Decode replica)" if d_reps == 1 else ""
                return (
                    f"Scale Decode (D) replicas{rep_note}, tune Decode max_num_seqs / KV concurrency capacity "
                    "(gpu_memory_utilization or CPU KV offload), or rebalance EPP decode endpoint load; "
                    "Prefill (P) is not the queue bottleneck."
                )
            if role == "prefill":
                p_reps = p_ctx.get("replica_count")
                rep_note = " (currently 1 Prefill replica)" if p_reps == 1 else ""
                return (
                    f"Scale Prefill (P) replicas{rep_note}, tune Prefill max_num_batched_tokens / "
                    "chunked prefill, or improve prefix-cache hit routing; Decode (D) is not the queue bottleneck."
                )
            if role == "both":
                return (
                    "Scale both Prefill (P) and Decode (D) replicas, tune per-role concurrency limits "
                    "(Prefill max_num_batched_tokens, Decode max_num_seqs), and inspect EPP load balancing "
                    "across both pools."
                )
            return (
                "Scale serving replicas (currently 1) or tune vLLM max_num_seqs / "
                "max_num_batched_tokens concurrency limits."
                if serving_replica_count == 1
                else (
                    "Scale serving replicas, tune replica concurrency limits (max_num_seqs), "
                    "or inspect EPP load balancing across pods."
                )
            )

        findings: list[dict[str, Any]] = []
        if err_rate_pct > 0:
            findings.append(
                {
                    "severity": "critical" if err_rate_pct >= 5.0 else "warning",
                    "code": "error_rate",
                    "title": "Failed or timed-out requests observed",
                    "category": "Reliability",
                    "tab": "requests",
                    "anchor": "r-errors",
                    "metric": "error_rate_pct",
                    "value": f"{err_rate_pct:.2f}%",
                    "recommendation": "Inspect top failing HTTP status codes and transport errors in Requests.",
                }
            )
        if drift_p90 is not None and drift_p90 > 250.0:
            schedule_rec = (
                "Tune AIPerf concurrency / worker settings or reduce the target request rate."
                if backend_name == "aiperf"
                else "Reduce scale_factor or replay with AIPerf and tune concurrency / worker settings."
            )
            findings.append(
                {
                    "severity": "critical" if drift_p90 > 1000.0 else "warning",
                    "code": "schedule_drift",
                    "title": "Client request dispatch lagged behind trace schedule",
                    "category": "Replay Fidelity",
                    "tab": "requests",
                    "anchor": "r-fidelity",
                    "metric": "s_time_drift_p90_ms",
                    "value": f"+{drift_p90:.0f} ms",
                    "recommendation": schedule_rec,
                }
            )
        if server_available and ((kv_peak_pct is not None and kv_peak_pct >= 85.0) or total_preemptions > 0.5):
            eff_kv_role = kv_role if is_disaggregated else None
            if eff_kv_role in {"prefill", "decode"}:
                role_reps = (p_ctx if eff_kv_role == "prefill" else d_ctx).get("replica_count")
                role_lbl = _role_display_label(eff_kv_role)
                replica_note = f" (currently 1 {role_lbl} replica)" if role_reps == 1 else ""
                scale_target = f"scale {role_lbl} replicas{replica_note}"
            elif eff_kv_role == "both":
                scale_target = "scale Prefill (P) and Decode (D) replicas"
            else:
                replica_note = " (currently 1 replica)" if serving_replica_count == 1 else ""
                scale_target = f"scale serving replicas{replica_note}"
            gpu_mem_action: str | None = None
            if gpu_mem_util is None:
                gpu_mem_action = "raise --gpu-memory-utilization"
            elif gpu_mem_util < 0.92:
                gpu_mem_action = f"raise --gpu-memory-utilization (currently {gpu_mem_util:.2f})"

            kv_actions: list[str] = []
            if cpu_kv_offload_active:
                cpu_status = (
                    f"CPU KV offload is active (peak {cpu_kv_peak_pct:.1f}%)"
                    if cpu_kv_peak_pct is not None
                    else "CPU KV offload is active"
                )
                if cpu_kv_peak_pct is not None and cpu_kv_peak_pct >= 85.0:
                    kv_actions.append("increase CPU KV offload tier capacity (cpu_offload_gb / --kv-offloading-size)")
                if gpu_mem_action is not None:
                    kv_actions.append(gpu_mem_action)
                kv_actions.append(scale_target)
                kv_actions.append("tune max_num_seqs / max_model_len")
                joined_kv = _join_clauses(kv_actions)
                kv_rec = f"{cpu_status}. {joined_kv[0].upper()}{joined_kv[1:]}."
            else:
                if gpu_mem_action is not None:
                    kv_actions.append(gpu_mem_action)
                kv_actions.append("enable CPU KV offload")
                kv_actions.append(scale_target)
                kv_actions.append("tune max_num_seqs / max_model_len")
                joined_kv = _join_clauses(kv_actions)
                kv_rec = f"{joined_kv[0].upper()}{joined_kv[1:]}."
            if eff_kv_role == "decode":
                kv_rec = f"{kv_rec} Prefill (P) KV cache is not the bottleneck."
            elif eff_kv_role == "prefill":
                kv_rec = f"{kv_rec} Decode (D) KV cache is not the bottleneck."

            kv_evidence: list[str] = []
            kv_desc: str | None = None
            reported_kv_peak = kv_peak_pct
            reported_preemptions = total_preemptions
            if eff_kv_role is not None and pd_role_ctx is not None:
                d_kv_clause = _format_role_kv_clause(d_ctx)
                p_kv_clause = _format_role_kv_clause(p_ctx)
                if d_kv_clause:
                    kv_evidence.append(f"Decode KV: {d_kv_clause}")
                if p_kv_clause:
                    kv_evidence.append(f"Prefill KV: {p_kv_clause}")
                if eff_kv_role in {"prefill", "decode"}:
                    r_ctx = p_ctx if eff_kv_role == "prefill" else d_ctx
                    if r_ctx.get("kv_peak_pct") is not None:
                        reported_kv_peak = r_ctx["kv_peak_pct"]
                    if r_ctx.get("preemptions") is not None:
                        reported_preemptions = r_ctx["preemptions"]
                    other_lbl = "Prefill (P)" if eff_kv_role == "decode" else "Decode (D)"
                    hot_clause = d_kv_clause if eff_kv_role == "decode" else p_kv_clause
                    cool_clause = p_kv_clause if eff_kv_role == "decode" else d_kv_clause
                    if hot_clause and cool_clause:
                        kv_desc = (
                            f"{_role_display_label(eff_kv_role)} pods hit KV cache pressure ({hot_clause}) "
                            f"while {other_lbl} stayed lower ({cool_clause})."
                        )
                    elif hot_clause:
                        kv_desc = f"{_role_display_label(eff_kv_role)} pods hit KV cache pressure ({hot_clause})."
                elif d_kv_clause and p_kv_clause:
                    kv_desc = (
                        f"Both Prefill (P) ({p_kv_clause}) and Decode (D) ({d_kv_clause}) "
                        "experienced KV cache pressure."
                    )

            kv_title = (
                f"High {_role_display_label(eff_kv_role)} KV cache usage or request preemptions"
                if eff_kv_role is not None
                else "High KV cache usage or request preemptions"
            )
            kv_finding: dict[str, Any] = {
                "severity": "critical" if (reported_kv_peak or 0) >= 95.0 or reported_preemptions > 0.5 else "warning",
                "code": "kv_pressure",
                "title": kv_title,
                "category": "KV Cache",
                "tab": "serving",
                "anchor": "s-evict" if reported_preemptions > 0.5 else "s-cache",
                "metric": "kv_cache_peak_pct",
                "value": f"{reported_kv_peak or 0:.1f}% (preemptions: {reported_preemptions:.0f})",
                "recommendation": kv_rec,
            }
            if eff_kv_role is not None:
                kv_finding["role"] = eff_kv_role
            if kv_desc:
                kv_finding["description"] = kv_desc
            if kv_evidence:
                kv_finding["evidence"] = kv_evidence
            findings.append(kv_finding)
        if (
            nixl_finding is not None
            and nixl_finding.get("severity") == "critical"
            and nixl_finding.get("code") == "nixl_backpressure"
        ):
            findings.append(nixl_finding)
        if server_available and (waiting_sustained_frac >= 0.25 or verdict_code == "queue_bound"):
            eff_q_role = queue_role if is_disaggregated else None
            reported_wait_frac = waiting_sustained_frac
            if eff_q_role in {"prefill", "decode"} and pd_role_ctx is not None:
                role_w_frac = (p_ctx if eff_q_role == "prefill" else d_ctx).get("waiting_sustained_frac")
                if role_w_frac is not None:
                    reported_wait_frac = role_w_frac
            use_wait_frac = reported_wait_frac >= 0.25 or reported_wait_frac > 0.0
            queue_rec = _pd_queue_recommendation(eff_q_role)
            q_slice = (
                slb_p90 if (slb_p90.get("available") and slb_p90.get("queue_time_ms") is not None) else slb_primary
            )
            q_ms = q_slice.get("queue_time_ms")
            q_ttft_pct = (q_slice.get("share_of_ttft_pct") or {}).get("queue_time")
            q_e2e_pct = (q_slice.get("share_of_e2e_pct") or {}).get("queue_time")
            q_evidence: list[str] = []
            if eff_q_role is not None and pd_role_ctx is not None:
                d_clause = _format_role_wait_clause(d_ctx, include_queue_ms=True)
                p_clause = _format_role_wait_clause(p_ctx, include_queue_ms=True)
                if d_clause:
                    q_evidence.append(f"Decode waiting: {d_clause}")
                if p_clause:
                    q_evidence.append(f"Prefill waiting: {p_clause}")
            if q_ms is not None:
                q_evidence.append(f"Queue Time: {q_ms:.0f} ms")
            if q_ttft_pct is not None:
                q_evidence.append(f"TTFT share: {q_ttft_pct:.1f}%")
            if q_e2e_pct is not None:
                q_evidence.append(f"E2E share: {q_e2e_pct:.1f}%")
            if slb_shift.get("detected") and slb_shift.get("summary"):
                q_evidence.append(str(slb_shift["summary"]))

            q_desc_parts: list[str] = []
            if eff_q_role is not None and pd_role_ctx is not None:
                d_clause = _format_role_wait_clause(d_ctx, include_queue_ms=True)
                p_clause = _format_role_wait_clause(p_ctx, include_queue_ms=True)
                if eff_q_role == "decode" and d_clause:
                    p_note = f" while Prefill (P) stayed lightly queued ({p_clause})" if p_clause else ""
                    q_desc_parts.append(f"Decode (D) pods experienced sustained queueing ({d_clause}){p_note}.")
                elif eff_q_role == "prefill" and p_clause:
                    d_note = f" while Decode (D) stayed lightly queued ({d_clause})" if d_clause else ""
                    q_desc_parts.append(f"Prefill (P) pods experienced sustained queueing ({p_clause}){d_note}.")
                elif eff_q_role == "both" and (p_clause or d_clause):
                    both_parts = [
                        c
                        for c in (
                            f"Prefill (P) ({p_clause})" if p_clause else None,
                            f"Decode (D) ({d_clause})" if d_clause else None,
                        )
                        if c
                    ]
                    q_desc_parts.append(f"Both {' and '.join(both_parts)} experienced queueing.")
            if q_ms is not None:
                parts = [f"Queue Time averaged {q_ms:.0f} ms"]
                if q_ttft_pct is not None:
                    parts.append(f"{q_ttft_pct:.1f}% of TTFT")
                if q_e2e_pct is not None:
                    parts.append(f"{q_e2e_pct:.1f}% of E2E")
                q_desc_parts.append(", ".join(parts) + ".")
            elif not q_desc_parts and queue_depth_max > 0.0:
                q_desc_parts.append(f"Peak queue depth reached {queue_depth_max:.0f} requests.")
            if slb_shift.get("detected") and slb_shift.get("summary"):
                q_desc_parts.append(str(slb_shift["summary"]))
            q_desc = " ".join(q_desc_parts) if q_desc_parts else None

            if eff_q_role is not None:
                role_lbl = _role_display_label(eff_q_role)
                q_title = (
                    f"Sustained {role_lbl} vLLM request queueing"
                    if use_wait_frac
                    else f"Elevated {role_lbl} vLLM queue wait share"
                )
            else:
                q_title = "Sustained vLLM request queueing" if use_wait_frac else "Elevated vLLM queue wait share"

            q_finding: dict[str, Any] = {
                "severity": "warning" if verdict_code != "queue_bound" else "critical",
                "code": "queue_wait",
                "title": q_title,
                "category": "Engine Queue",
                "tab": "serving",
                "anchor": "s-saturation" if use_wait_frac else "s-latency",
                "metric": "waiting_sustained_fraction" if use_wait_frac else "queue_wait_share",
                "value": (
                    f"{reported_wait_frac * 100:.0f}%" if use_wait_frac else f"{(queue_wait_share or 0) * 100:.0f}%"
                ),
                "recommendation": queue_rec,
            }
            if eff_q_role is not None:
                q_finding["role"] = eff_q_role
            if q_desc:
                q_finding["description"] = q_desc
            if q_evidence:
                q_finding["evidence"] = q_evidence
            findings.append(q_finding)
        ttft_threshold_ms = ttft_slo_ms if ttft_slo_ms is not None else 2000.0
        if ttft_p90 is not None and ttft_p90 > ttft_threshold_ms:
            ttft_slice = slb_primary if slb_primary.get("available") else slb_p90
            dom_ttft_share = (ttft_slice.get("share_of_ttft_pct") or {}).get(slb_dom_ttft) if slb_dom_ttft else None
            q_ms_ttft = ttft_slice.get("queue_time_ms")
            kv_ms_ttft = ttft_slice.get("kv_transfer_ms")
            kv_pct_ttft = (ttft_slice.get("share_of_ttft_pct") or {}).get("kv_transfer")
            pre_ms_ttft = ttft_slice.get("prefill_time_ms")
            pre_pct_ttft = (ttft_slice.get("share_of_ttft_pct") or {}).get("prefill_time")
            pre_pct_e2e = (ttft_slice.get("share_of_e2e_pct") or {}).get("prefill_time")
            epp_src = ttft_slice.get("epp_stage_source") or (
                "epp_processing" if ttft_slice.get("epp_processing_ms") is not None else "epp_scheduling"
            )
            epp_ms_ttft = ttft_slice.get(f"{epp_src}_ms")
            epp_pct_ttft = (ttft_slice.get("share_of_ttft_pct") or {}).get(epp_src)
            epp_lbl_ttft = _stage_label(epp_src)
            gw_mode_ttft = ttft_slice.get("gateway_attribution_mode")
            gw_lbl_ttft = _stage_label("gateway_overhead", gateway_attribution_mode=gw_mode_ttft)
            ic_ms_ttft = ttft_slice.get("in_cluster_routing_ms")
            ic_pct_ttft = (ttft_slice.get("share_of_ttft_pct") or {}).get("in_cluster_routing")
            ic_lbl_ttft = _stage_label("in_cluster_routing", is_role_separated_pd=is_disaggregated)
            d_ft_ms_ttft = ttft_slice.get("decode_ttft_step_ms")
            d_ft_pct_ttft = (ttft_slice.get("share_of_ttft_pct") or {}).get("decode_ttft_step")
            gw_ms_ttft = ttft_slice.get("gateway_overhead_ms")
            gw_pct_ttft = (ttft_slice.get("share_of_ttft_pct") or {}).get("gateway_overhead")
            ttft_clamped = bool(ttft_slice.get("server_ttft_clamped"))

            ttft_evidence: list[str] = []
            ttft_desc: str | None = None
            ttft_role: str | None = None
            if (
                slb_source == "server_telemetry"
                and slb_dom_ttft == "queue_time"
                and dom_ttft_share is not None
                and dom_ttft_share >= 45.0
            ):
                eff_q_ttft_role = queue_role if is_disaggregated else None
                if eff_q_ttft_role is not None:
                    ttft_role = eff_q_ttft_role
                    ttft_title = (
                        f"Elevated Time to First Token (TTFT P90) — "
                        f"{_role_display_label(eff_q_ttft_role)} Queue Time Dominated"
                    )
                    ttft_rec = _pd_queue_recommendation(eff_q_ttft_role)
                else:
                    ttft_title = "Elevated Time to First Token (TTFT P90) — Queue Time Dominated"
                    ttft_rec = (
                        "Scale serving replicas (currently 1) or tune vLLM max_num_seqs / "
                        "max_num_batched_tokens concurrency limits to drain admission queue wait."
                        if serving_replica_count == 1
                        else (
                            "Scale serving replicas, tune replica concurrency limits (max_num_seqs), "
                            "or rebalance EPP queue-depth routing across pods."
                        )
                    )
                if q_ms_ttft is not None:
                    ttft_evidence.append(f"Queue Time: {q_ms_ttft:.0f} ms ({dom_ttft_share:.1f}% of TTFT)")
                if pre_ms_ttft is not None and pre_pct_ttft is not None:
                    ttft_evidence.append(f"Prefill Time: {pre_ms_ttft:.0f} ms ({pre_pct_ttft:.1f}% of TTFT)")
                if eff_q_ttft_role is not None and pd_role_ctx is not None:
                    if d_clause := _format_role_wait_clause(d_ctx, include_queue_ms=True):
                        ttft_evidence.append(f"Decode waiting: {d_clause}")
                    if p_clause := _format_role_wait_clause(p_ctx, include_queue_ms=True):
                        ttft_evidence.append(f"Prefill waiting: {p_clause}")
                ttft_desc = (
                    f"Queue Time ({q_ms_ttft or 0:.0f} ms, {dom_ttft_share:.1f}% of TTFT) exceeded "
                    f"Prefill Time ({pre_ms_ttft or 0:.0f} ms, {pre_pct_ttft or 0:.1f}% of TTFT) "
                    "as the primary TTFT driver."
                )
            elif (
                slb_source in {"server_telemetry", "pd_pooled_fallback"}
                and slb_dom_ttft == "kv_transfer"
                and dom_ttft_share is not None
                and dom_ttft_share >= 45.0
            ):
                if is_disaggregated and has_both_pd_roles:
                    ttft_role = "both"
                ttft_title = "Elevated Time to First Token (TTFT P90) — KV Transfer (NIXL) Dominated"
                ttft_rec = (
                    "Inspect NIXL KV transfer bandwidth/RDMA fabric, prefix cache reuse on decode pods, "
                    "and P:D replica placement to reduce cross-node KV transfer latency."
                )
                if kv_ms_ttft is not None:
                    ttft_evidence.append(f"KV Transfer (NIXL): {kv_ms_ttft:.0f} ms ({dom_ttft_share:.1f}% of TTFT)")
                if pre_ms_ttft is not None and pre_pct_ttft is not None:
                    ttft_evidence.append(f"Prefill Time: {pre_ms_ttft:.0f} ms ({pre_pct_ttft:.1f}% of TTFT)")
                elif (
                    ttft_slice.get("ttft_unattributed_ms") is not None
                    and (ttft_slice.get("share_of_ttft_pct") or {}).get("ttft_unattributed") is not None
                ):
                    unattr_ms = ttft_slice["ttft_unattributed_ms"]
                    unattr_pct = ttft_slice["share_of_ttft_pct"]["ttft_unattributed"]
                    ttft_evidence.append(
                        f"P/D Engine TTFT (Queue + Prefill): {unattr_ms:.0f} ms ({unattr_pct:.1f}% of TTFT)"
                    )
                ttft_desc = (
                    f"KV Transfer (NIXL) ({kv_ms_ttft or 0:.0f} ms, {dom_ttft_share:.1f}% of TTFT) "
                    "was the primary TTFT driver."
                )
            elif (
                slb_source == "server_telemetry"
                and slb_dom_ttft == "decode_ttft_step"
                and dom_ttft_share is not None
                and dom_ttft_share >= 45.0
            ):
                if is_disaggregated and has_decode_role:
                    ttft_role = "decode"
                ttft_title = "Elevated Time to First Token (TTFT P90) — Decode First-Token Dominated"
                ttft_rec = (
                    "Inspect Decode (D) scheduling queue, concurrency limits (max_num_seqs / max_num_batched_tokens), "
                    "and KV transfer handoff readiness; Prefill (P) compute was not the primary TTFT bottleneck."
                )
                if d_ft_ms_ttft is not None:
                    ttft_evidence.append(f"Decode First-Token · {d_ft_ms_ttft:.0f} ms ({dom_ttft_share:.1f}% of TTFT)")
                if kv_ms_ttft is not None and kv_pct_ttft is not None:
                    ttft_evidence.append(f"KV Transfer (NIXL): {kv_ms_ttft:.0f} ms ({kv_pct_ttft:.1f}% of TTFT)")
                if pre_ms_ttft is not None and pre_pct_ttft is not None:
                    ttft_evidence.append(f"Prefill Execution: {pre_ms_ttft:.0f} ms ({pre_pct_ttft:.1f}% of TTFT)")
                if (
                    is_disaggregated
                    and pd_role_ctx is not None
                    and (d_clause := _format_role_wait_clause(d_ctx, include_queue_ms=True))
                ):
                    ttft_evidence.append(f"Decode waiting: {d_clause}")
                ttft_desc = (
                    f"Decode First-Token ({d_ft_ms_ttft or 0:.0f} ms, {dom_ttft_share:.1f}% of TTFT) "
                    "was the primary TTFT driver."
                )
            elif (
                slb_source == "server_telemetry"
                and slb_dom_ttft in {"epp_scheduling", "epp_processing"}
                and dom_ttft_share is not None
                and dom_ttft_share >= 45.0
                and not ttft_clamped
            ):
                ttft_title = f"Elevated Time to First Token (TTFT P90) — {epp_lbl_ttft} Dominated"
                ttft_rec = (
                    "Inspect EPP scheduler latency, scorer plugins, and InferencePool endpoint selection; "
                    "engine prefill compute was not the primary TTFT bottleneck."
                )
                if epp_ms_ttft is not None:
                    epp_note = f" ({epp_pct_ttft:.1f}% of TTFT)" if epp_pct_ttft is not None else ""
                    ttft_evidence.append(f"{epp_lbl_ttft}: {epp_ms_ttft:.1f} ms{epp_note}")
                if gw_ms_ttft is not None:
                    gw_note = f" ({gw_pct_ttft:.1f}% of TTFT)" if gw_pct_ttft is not None else ""
                    ttft_evidence.append(f"{gw_lbl_ttft}: {gw_ms_ttft:.0f} ms{gw_note}")
                if pre_ms_ttft is not None and pre_pct_ttft is not None:
                    ttft_evidence.append(f"Prefill Execution: {pre_ms_ttft:.0f} ms ({pre_pct_ttft:.1f}% of TTFT)")
                ttft_desc = f"{epp_lbl_ttft} accounted for {dom_ttft_share:.1f}% of TTFT ({epp_ms_ttft or 0:.1f} ms)."
            elif (
                slb_source == "server_telemetry"
                and slb_dom_ttft == "in_cluster_routing"
                and dom_ttft_share is not None
                and dom_ttft_share >= 45.0
                and not ttft_clamped
            ):
                ttft_title = f"Elevated Time to First Token (TTFT P90) — {ic_lbl_ttft} Dominated"
                ttft_rec = (
                    "Inspect in-cluster routing sidecars, EPP-to-engine forwarding, and network policy hops; "
                    "engine prefill compute was not the primary TTFT bottleneck."
                )
                if ic_ms_ttft is not None:
                    ic_note = f" ({ic_pct_ttft:.1f}% of TTFT)" if ic_pct_ttft is not None else ""
                    ttft_evidence.append(f"{ic_lbl_ttft}: {ic_ms_ttft:.0f} ms{ic_note}")
                if epp_ms_ttft is not None:
                    epp_note = f" ({epp_pct_ttft:.1f}% of TTFT)" if epp_pct_ttft is not None else ""
                    ttft_evidence.append(f"{epp_lbl_ttft}: {epp_ms_ttft:.1f} ms{epp_note}")
                if pre_ms_ttft is not None and pre_pct_ttft is not None:
                    ttft_evidence.append(f"Prefill Execution: {pre_ms_ttft:.0f} ms ({pre_pct_ttft:.1f}% of TTFT)")
                ttft_desc = f"{ic_lbl_ttft} accounted for {dom_ttft_share:.1f}% of TTFT ({ic_ms_ttft or 0:.0f} ms)."
            elif (
                slb_source == "server_telemetry"
                and slb_dom_ttft == "gateway_overhead"
                and dom_ttft_share is not None
                and dom_ttft_share >= 45.0
                and not ttft_clamped
            ):
                ttft_title = f"Elevated Time to First Token (TTFT P90) — {gw_lbl_ttft} Dominated"
                ttft_rec = (
                    "Inspect Inference Gateway proxy, routing sidecar hop, client-to-cluster network path, "
                    "and request serialization; engine prefill compute was not the primary TTFT bottleneck."
                )
                if gw_ms_ttft is not None:
                    gw_note = f" ({gw_pct_ttft:.1f}% of TTFT)" if gw_pct_ttft is not None else ""
                    ttft_evidence.append(f"{gw_lbl_ttft}: {gw_ms_ttft:.0f} ms{gw_note}")
                if d_ft_ms_ttft is not None and d_ft_ms_ttft > 0.0:
                    d_ft_note = f" ({d_ft_pct_ttft:.1f}% of TTFT)" if d_ft_pct_ttft is not None else ""
                    ttft_evidence.append(f"Decode First-Token · {d_ft_ms_ttft:.0f} ms{d_ft_note}")
                if epp_ms_ttft is not None:
                    epp_note = f" ({epp_pct_ttft:.1f}% of TTFT)" if epp_pct_ttft is not None else ""
                    ttft_evidence.append(f"{epp_lbl_ttft}: {epp_ms_ttft:.1f} ms{epp_note}")
                if pre_ms_ttft is not None and pre_pct_ttft is not None:
                    ttft_evidence.append(f"Prefill Execution: {pre_ms_ttft:.0f} ms ({pre_pct_ttft:.1f}% of TTFT)")
                ttft_desc = (
                    f"{gw_lbl_ttft} accounted for {dom_ttft_share:.1f}% of TTFT "
                    f"({gw_ms_ttft or 0:.0f} ms; {epp_lbl_ttft} {epp_ms_ttft or 0:.1f} ms)."
                )
            else:
                if is_disaggregated and server_available:
                    if pd_decode_queued_ttft and has_both_pd_roles:
                        ttft_role = "both"
                    elif has_prefill_role:
                        ttft_role = "prefill"
                if ttft_role == "prefill":
                    ttft_title = "Elevated Time to First Token (TTFT P90) — Prefill (P)"
                elif pd_decode_queued_ttft:
                    ttft_title = "Elevated Time to First Token (TTFT P90) — P/D Engine (Decode Queue + Prefill)"
                else:
                    ttft_title = "Elevated Time to First Token (TTFT P90)"

                if prefix_caching_active:
                    ttft_rec = (
                        "Prefix caching and P/D disaggregation are active; scale prefill replicas (Prefill (P)) "
                        "or tune prefill max_num_batched_tokens."
                        if is_disaggregated
                        else (
                            "Prefix caching is active; tune chunked prefill (max_num_batched_tokens), "
                            "scale serving replicas, or evaluate P/D disaggregation for prefill-heavy workloads."
                        )
                    )
                else:
                    ttft_rec = (
                        "Enable prefix caching, scale prefill replicas (Prefill (P)), or tune chunked prefill "
                        "(max_num_batched_tokens)."
                        if is_disaggregated
                        else "Enable prefix caching, tune chunked prefill, or evaluate P/D disaggregation."
                    )
                if pd_decode_queued_ttft:
                    ttft_rec = (
                        f"Address Decode (D) queueing first ({_pd_queue_recommendation('decode')}) "
                        f"If TTFT remains high, {ttft_rec[0].lower()}{ttft_rec[1:]}"
                    )
                if pre_ms_ttft is not None:
                    ttft_evidence.append(f"Prefill Time: {pre_ms_ttft:.0f} ms")
                    if pre_pct_ttft is not None:
                        ttft_evidence.append(f"TTFT share: {pre_pct_ttft:.1f}%")
                    if pre_pct_e2e is not None:
                        ttft_evidence.append(f"E2E share: {pre_pct_e2e:.1f}%")
                    if pre_pct_ttft is not None:
                        e2e_suffix = f", {pre_pct_e2e:.1f}% of E2E" if pre_pct_e2e is not None else ""
                        pre_lbl = "Prefill (P) Time" if ttft_role == "prefill" else "Prefill Time"
                        ttft_desc = (
                            f"{pre_lbl} measured {pre_ms_ttft:.0f} ms ({pre_pct_ttft:.1f}% of TTFT{e2e_suffix})."
                        )
                elif slb_source == "pd_pooled_fallback":
                    unattr_ms = ttft_slice.get("ttft_unattributed_ms")
                    unattr_pct = (ttft_slice.get("share_of_ttft_pct") or {}).get("ttft_unattributed")
                    if kv_ms_ttft is not None and kv_pct_ttft is not None:
                        ttft_evidence.append(f"KV Transfer (NIXL): {kv_ms_ttft:.0f} ms ({kv_pct_ttft:.1f}% of TTFT)")
                    if unattr_ms is not None and unattr_pct is not None:
                        ttft_evidence.append(
                            f"P/D Engine TTFT (Queue + Prefill): {unattr_ms:.0f} ms ({unattr_pct:.1f}% of TTFT)"
                        )
                        kv_note = (
                            f" with KV Transfer (NIXL) at {kv_ms_ttft:.0f} ms ({kv_pct_ttft:.1f}% of TTFT)"
                            if (kv_ms_ttft is not None and kv_pct_ttft is not None)
                            else ""
                        )
                        ttft_desc = (
                            f"P/D Engine TTFT (Queue + Prefill) measured {unattr_ms:.0f} ms "
                            f"({unattr_pct:.1f}% of TTFT){kv_note}."
                        )
                    if pd_decode_queued_ttft and pd_role_ctx is not None:
                        if d_clause := _format_role_wait_clause(d_ctx):
                            ttft_evidence.append(f"Decode waiting: {d_clause}")
                        if p_clause := _format_role_wait_clause(p_ctx):
                            ttft_evidence.append(f"Prefill waiting: {p_clause}")
                        if ttft_desc:
                            ttft_desc = (
                                f"{ttft_desc} Decode (D) experienced queueing while pooled telemetry "
                                "prevented separating Queue vs Prefill latency."
                            )
            ttft_finding: dict[str, Any] = {
                "severity": "warning",
                "code": "high_ttft",
                "title": ttft_title,
                "category": "Prefill",
                "tab": "transfer" if slb_dom_ttft == "kv_transfer" else "serving",
                "anchor": "dt-nixl" if slb_dom_ttft == "kv_transfer" else "s-ttft-decomp",
                "metric": "ttft_p90_ms",
                "value": f"{ttft_p90:.0f} ms",
                "recommendation": ttft_rec,
            }
            if ttft_role is not None:
                ttft_finding["role"] = ttft_role
            if ttft_desc:
                ttft_finding["description"] = ttft_desc
            if ttft_evidence:
                ttft_finding["evidence"] = ttft_evidence
            findings.append(ttft_finding)
        if nixl_finding is not None and not (
            nixl_finding.get("severity") == "critical" and nixl_finding.get("code") == "nixl_backpressure"
        ):
            findings.append(nixl_finding)
        if tpot_p90 is not None and tpot_p90 > 100.0:
            tpot_role = "decode" if (is_disaggregated and has_decode_role and server_available) else None
            tpot_rec = (
                "Scale decode replicas (Decode (D)) or adjust Decode tensor parallelism, batching, or "
                "quantization to raise decode bandwidth."
                if is_disaggregated
                else "Adjust tensor parallelism, batching, or quantization to raise decode bandwidth."
            )
            dec_slice = (
                slb_p90 if (slb_p90.get("available") and slb_p90.get("decode_time_ms") is not None) else slb_primary
            )
            dec_ms_f = dec_slice.get("decode_time_ms")
            dec_e2e_pct_f = (dec_slice.get("share_of_e2e_pct") or {}).get("decode_time")
            tpot_evidence: list[str] = []
            if dec_ms_f is not None:
                tpot_evidence.append(f"Decode Time: {dec_ms_f:.0f} ms")
            if dec_e2e_pct_f is not None:
                tpot_evidence.append(f"E2E share: {dec_e2e_pct_f:.1f}%")
            if tpot_role == "decode":
                if d_ctx.get("running_mean") is not None:
                    tpot_evidence.append(f"Decode running: {d_ctx['running_mean']:.2f} reqs")
                if d_ctx.get("gpu_util_mean") is not None:
                    tpot_evidence.append(f"Decode GPU util: {d_ctx['gpu_util_mean']:.1f}%")
            tpot_desc = (
                f"{'Decode (D) Time' if tpot_role == 'decode' else 'Decode Time'} reached "
                f"{dec_ms_f:.0f} ms ({dec_e2e_pct_f:.1f}% of E2E stage total)."
                if (dec_ms_f is not None and dec_e2e_pct_f is not None)
                else None
            )
            tpot_finding: dict[str, Any] = {
                "severity": "warning",
                "code": "high_tpot",
                "title": (
                    "Elevated Decode (D) Time per Output Token (TPOT P90)"
                    if tpot_role == "decode"
                    else "Elevated Time per Output Token (TPOT P90)"
                ),
                "category": "Decode",
                "tab": "serving",
                "anchor": "s-latency",
                "metric": "tpot_p90_ms",
                "value": f"{tpot_p90:.1f} ms",
                "recommendation": tpot_rec,
            }
            if tpot_role is not None:
                tpot_finding["role"] = tpot_role
            if tpot_desc:
                tpot_finding["description"] = tpot_desc
            if tpot_evidence:
                tpot_finding["evidence"] = tpot_evidence
            findings.append(tpot_finding)
        skew_trig = (
            pod_skew_is_triggered
            if pod_skew_is_triggered is not None
            else bool(pod_skew_ratio is not None and pod_skew_ratio >= 2.0)
        )
        if skew_trig and pod_skew_ratio is not None:
            eff_skew_role = skew_role if is_disaggregated else None
            reported_skew = pod_skew_ratio
            if eff_skew_role in {"prefill", "decode"} and pd_role_ctx is not None:
                role_skew_val = (p_ctx if eff_skew_role == "prefill" else d_ctx).get("pod_skew_ratio")
                if role_skew_val is not None:
                    reported_skew = role_skew_val
            if eff_skew_role is not None:
                role_lbl = _role_display_label(eff_skew_role)
                skew_title = f"Uneven request distribution across {role_lbl} pods"
                skew_rec = (
                    f"Review EPP {eff_skew_role} scorer weights and {role_lbl} InferencePool endpoint readiness."
                    if epp_present
                    else f"Inspect request routing balance and endpoint readiness across {role_lbl} pods."
                )
            else:
                skew_title = "Uneven request distribution across serving pods"
                skew_rec = (
                    "Review EPP scorer weights and InferencePool endpoint readiness."
                    if epp_present
                    else "Inspect request routing balance and endpoint readiness across serving pods."
                )
            skew_finding: dict[str, Any] = {
                "severity": "warning",
                "code": "pod_skew",
                "title": skew_title,
                "category": "Routing",
                "tab": "serving",
                "anchor": "s-pods",
                "metric": "pod_skew_ratio",
                "value": f"{reported_skew:.2f}x",
                "recommendation": skew_rec,
            }
            skew_ev: list[str] = []
            if eff_skew_role is not None and pd_role_ctx is not None:
                skew_finding["role"] = eff_skew_role
                if d_ctx.get("pod_skew_ratio") is not None:
                    skew_ev.append(f"Decode skew: {d_ctx['pod_skew_ratio']:.2f}x")
                if p_ctx.get("pod_skew_ratio") is not None:
                    skew_ev.append(f"Prefill skew: {p_ctx['pod_skew_ratio']:.2f}x")
                for r_key, r_ctx in (("prefill", p_ctx), ("decode", d_ctx)):
                    if eff_skew_role in {r_key, "both"} and r_ctx.get("pod_skew_top2_share"):
                        hi, lo = r_ctx["pod_skew_top2_share"]
                        mm = r_ctx.get("pod_skew_max_min_ratio")
                        mm_txt = f" ({mm:.2f}x max/min)" if mm is not None else ""
                        skew_ev.append(f"{_role_display_label(r_key)} split (N=2): {hi:.0f}%/{lo:.0f}%{mm_txt}")
            elif pod_skew_detail and pod_skew_detail.get("top2_share"):
                hi, lo = pod_skew_detail["top2_share"]
                mm = pod_skew_detail.get("max_min_ratio")
                mm_txt = f" ({mm:.2f}x max/min)" if mm is not None else ""
                skew_ev.append(f"Load split (N=2): {hi:.0f}%/{lo:.0f}%{mm_txt}")
            if skew_ev:
                skew_finding["evidence"] = skew_ev
            findings.append(skew_finding)
        if cache_gap_pct is not None and cache_gap_pct >= 20.0:
            cache_gap_rec = (
                "Verify EPP KV-cache index synchronization and prefix block size alignment."
                if prefix_caching_active
                else "Verify that vLLM prefix caching is enabled and aligned with EPP KV-cache index block size."
            )
            cache_gap_ev: list[str] = []
            if epp_expected_hit is not None:
                cache_gap_ev.append(f"EPP Predicted: {epp_expected_hit:.1f}%")
            if vllm_actual_hit is not None:
                cache_gap_ev.append(f"vLLM Actual: {vllm_actual_hit:.1f}%")
            cache_gap_ev.append(f"Gap: {cache_gap_pct:.1f}%")
            if followup_turn_miss_pct is not None:
                cache_gap_ev.append(f"Follow-up regression: {followup_turn_miss_pct:.1f}%")
            cache_gap_finding: dict[str, Any] = {
                "severity": "warning",
                "code": "cache_miss_gap",
                "title": "EPP predicted prefix cache hit rate exceeded vLLM actual prefix cache hit rate",
                "category": "Prefix Cache",
                "tab": "serving",
                "anchor": "s-routing",
                "metric": "cache_gap_pct",
                "value": f"{cache_gap_pct:.1f}%",
                "evidence": cache_gap_ev,
                "recommendation": cache_gap_rec,
            }
            if epp_expected_hit is not None and vllm_actual_hit is not None:
                cache_gap_finding["description"] = (
                    f"EPP predicted {epp_expected_hit:.1f}% prefix cache hit rate while vLLM achieved "
                    f"{vllm_actual_hit:.1f}% (gap {cache_gap_pct:.1f}%)."
                )
            findings.append(cache_gap_finding)

        def _dual_gate_severity(
            share: float | None,
            ms: float | None,
            *,
            warn_share: float,
            warn_ms: float,
            crit_share: float,
            crit_ms: float,
        ) -> str | None:
            if share is None or ms is None:
                return None
            if share >= crit_share and ms >= crit_ms:
                return "critical"
            if share >= warn_share and ms >= warn_ms:
                return "warning"
            return None

        slb_mean = slb.get("mean") if isinstance(slb.get("mean"), dict) else {}
        slb_ttft_slice = (
            slb_mean if (slb_mean.get("available") and slb_mean.get("source") == "server_telemetry") else slb_primary
        )
        slb_ttft_is_srv = bool(slb_ttft_slice.get("available") and slb_ttft_slice.get("source") == "server_telemetry")
        slb_ttft_shares = slb_ttft_slice.get("share_of_ttft_pct") or {}
        slb_ttft_e2e_shares = slb_ttft_slice.get("share_of_e2e_pct") or {}
        slb_ttft_clamped = bool(slb_ttft_slice.get("server_ttft_clamped"))
        slb_ttft_skew_ms = _finite(slb_ttft_slice.get("ttft_skew_ms"))
        slb_ttft_gw_mode = slb_ttft_slice.get("gateway_attribution_mode")
        slb_is_pd = bool(slb.get("is_role_separated_pd") or is_disaggregated)

        pre_existing_codes = {f.get("code") for f in findings}
        high_ttft_fired = "high_ttft" in pre_existing_codes
        queue_wait_fired = "queue_wait" in pre_existing_codes
        kv_pressure_fired = "kv_pressure" in pre_existing_codes
        nixl_emitted = any(str(c or "").startswith("nixl_") for c in pre_existing_codes)

        # 1. ttft_gateway_overhead
        gw_ms_bd = _finite(slb_ttft_slice.get("gateway_overhead_ms"))
        gw_share_bd = _finite(slb_ttft_shares.get("gateway_overhead"))
        if (
            slb_ttft_is_srv
            and not slb_ttft_clamped
            and (slb_ttft_skew_ms is None or slb_ttft_skew_ms >= 0.0)
            and gw_ms_bd is not None
            and gw_share_bd is not None
            and not (high_ttft_fired and slb_dom_ttft == "gateway_overhead")
        ):
            if (gw_share_bd >= 35.0 and gw_ms_bd >= 30.0) or (gw_share_bd >= 25.0 and gw_ms_bd >= 100.0):
                gw_sev: str | None = "critical"
            elif gw_share_bd >= 20.0 and gw_ms_bd >= 15.0:
                gw_sev = "warning"
            else:
                gw_sev = None
            if gw_sev == "critical" and slb_ttft_gw_mode != "epp_bounded":
                gw_sev = "warning"
            if gw_sev is not None:
                gw_lbl = _stage_label("gateway_overhead", gateway_attribution_mode=slb_ttft_gw_mode)
                gw_ev: list[str] = [f"{gw_lbl}: {gw_ms_bd:.1f} ms ({gw_share_bd:.1f}% of TTFT)"]
                if (c_ttft_bd := _finite(slb_ttft_slice.get("client_ttft_ms"))) is not None:
                    gw_ev.append(f"Client TTFT: {c_ttft_bd:.1f} ms")
                if (s_ttft_bd := _finite(slb_ttft_slice.get("server_ttft_ms"))) is not None:
                    gw_ev.append(f"Server TTFT: {s_ttft_bd:.1f} ms")
                if (pre_bd := _finite(slb_ttft_slice.get("prefill_time_ms"))) is not None:
                    gw_ev.append(f"Prefill Execution: {pre_bd:.1f} ms")
                gw_mode_note = (
                    " Attribution mode is unbounded residual "
                    "(bundles unmeasured EPP and routing hops; capped at warning)."
                    if slb_ttft_gw_mode != "epp_bounded"
                    else ""
                )
                findings.append(
                    {
                        "severity": gw_sev,
                        "code": "ttft_gateway_overhead",
                        "title": f"{gw_lbl} accounted for {gw_share_bd:.1f}% of TTFT",
                        "category": "Gateway & Network",
                        "tab": "serving",
                        "anchor": "s-ttft-decomp",
                        "metric": "gateway_share_of_ttft_pct",
                        "value": f"{gw_share_bd:.1f}% ({gw_ms_bd:.0f} ms)",
                        "description": (
                            f"{gw_lbl} contributed {gw_ms_bd:.1f} ms ({gw_share_bd:.1f}% of TTFT).{gw_mode_note}"
                        ),
                        "evidence": gw_ev,
                        "recommendation": (
                            "Inspect Inference Gateway proxy, external AuthZ / ext_proc latency, TLS termination, "
                            "and client-to-cluster network path."
                        ),
                    }
                )

        # 2. ttft_epp_overhead
        epp_src_bd = slb_ttft_slice.get("epp_stage_source") or (
            "epp_processing" if slb_ttft_slice.get("epp_processing_ms") is not None else "epp_scheduling"
        )
        epp_ms_bd = _finite(slb_ttft_slice.get(f"{epp_src_bd}_ms"))
        epp_share_bd = _finite(slb_ttft_shares.get(epp_src_bd))
        if (
            slb_ttft_is_srv
            and epp_ms_bd is not None
            and epp_share_bd is not None
            and not (high_ttft_fired and slb_dom_ttft in {"epp_scheduling", "epp_processing"})
        ):
            epp_sev = _dual_gate_severity(
                epp_share_bd, epp_ms_bd, warn_share=15.0, warn_ms=10.0, crit_share=30.0, crit_ms=30.0
            )
            if epp_sev is not None:
                epp_lbl_bd = _stage_label(epp_src_bd)
                epp_sched_sub = _finite(slb_ttft_slice.get("epp_scheduling_ms"))
                epp_render_sub = _finite(slb_ttft_slice.get("epp_render_ms"))
                epp_framing_sub = _finite(slb_ttft_slice.get("epp_framing_ms"))
                epp_subs = [
                    (name, val)
                    for name, val in (
                        ("EPP Render", epp_render_sub),
                        ("EPP Scheduling", epp_sched_sub),
                        ("EPP Framing", epp_framing_sub),
                    )
                    if val is not None
                ]
                epp_ev = [f"{epp_lbl_bd}: {epp_ms_bd:.1f} ms ({epp_share_bd:.1f}% of TTFT)"]
                epp_ev.extend(f"{name}: {val:.1f} ms" for name, val in epp_subs)
                dom_sub_note = ""
                if epp_subs:
                    top_sub_name, top_sub_val = max(epp_subs, key=lambda x: x[1])
                    dom_sub_note = f" Primary driver: {top_sub_name} ({top_sub_val:.1f} ms)."
                findings.append(
                    {
                        "severity": epp_sev,
                        "code": "ttft_epp_overhead",
                        "title": f"{epp_lbl_bd} accounted for {epp_share_bd:.1f}% of TTFT",
                        "category": "Routing",
                        "tab": "serving",
                        "anchor": "s-ttft-decomp",
                        "metric": f"{epp_src_bd}_share_of_ttft_pct",
                        "value": f"{epp_share_bd:.1f}% ({epp_ms_bd:.1f} ms)",
                        "description": (
                            f"{epp_lbl_bd} contributed {epp_ms_bd:.1f} ms ({epp_share_bd:.1f}% of TTFT).{dom_sub_note}"
                        ),
                        "evidence": epp_ev,
                        "recommendation": (
                            "Inspect EPP scheduler latency, scorer plugins, chat-template rendering overhead, "
                            "and InferencePool endpoint selection."
                        ),
                    }
                )

        # 3. ttft_in_cluster_routing
        ic_ms_bd = _finite(slb_ttft_slice.get("in_cluster_routing_ms"))
        ic_share_bd = _finite(slb_ttft_shares.get("in_cluster_routing"))
        if (
            slb_ttft_is_srv
            and not slb_ttft_clamped
            and ic_ms_bd is not None
            and ic_share_bd is not None
            and not (high_ttft_fired and slb_dom_ttft == "in_cluster_routing")
        ):
            ic_sev = _dual_gate_severity(
                ic_share_bd, ic_ms_bd, warn_share=15.0, warn_ms=15.0, crit_share=30.0, crit_ms=30.0
            )
            if ic_sev is not None:
                ic_lbl_bd = _stage_label("in_cluster_routing", is_role_separated_pd=slb_is_pd)
                ic_ev = [f"{ic_lbl_bd}: {ic_ms_bd:.1f} ms ({ic_share_bd:.1f}% of TTFT)"]
                if epp_ms_bd is not None:
                    ic_ev.append(f"{_stage_label(epp_src_bd)}: {epp_ms_bd:.1f} ms")
                findings.append(
                    {
                        "severity": ic_sev,
                        "code": "ttft_in_cluster_routing",
                        "title": f"{ic_lbl_bd} accounted for {ic_share_bd:.1f}% of TTFT",
                        "category": "Routing",
                        "tab": "serving",
                        "anchor": "s-ttft-decomp",
                        "metric": "in_cluster_routing_share_of_ttft_pct",
                        "value": f"{ic_share_bd:.1f}% ({ic_ms_bd:.1f} ms)",
                        "description": f"{ic_lbl_bd} contributed {ic_ms_bd:.1f} ms ({ic_share_bd:.1f}% of TTFT).",
                        "evidence": ic_ev,
                        "recommendation": (
                            "Inspect in-cluster routing sidecars, EPP-to-engine forwarding, P/D prefill-to-decode "
                            "proxy hops, and network policy overhead."
                        ),
                    }
                )

        # 4. ttft_prefill_api_overhead
        api_ms_bd = _finite(slb_ttft_slice.get("prefill_api_overhead_ms"))
        api_share_bd = _finite(slb_ttft_shares.get("prefill_api_overhead"))
        if slb_ttft_is_srv and api_ms_bd is not None and api_share_bd is not None:
            api_sev = _dual_gate_severity(
                api_share_bd, api_ms_bd, warn_share=15.0, warn_ms=15.0, crit_share=30.0, crit_ms=30.0
            )
            if api_sev is not None:
                api_lbl_bd = _stage_label("prefill_api_overhead", is_role_separated_pd=slb_is_pd)
                ipc_ms_bd = _finite(slb_ttft_slice.get("prefill_ipc_parse_ms"))
                http_ms_bd = _finite(slb_ttft_slice.get("prefill_http_asgi_ms"))
                api_ev = [f"{api_lbl_bd}: {api_ms_bd:.1f} ms ({api_share_bd:.1f}% of TTFT)"]
                if ipc_ms_bd is not None:
                    api_ev.append(f"IPC / Tokenizer / Parse: {ipc_ms_bd:.1f} ms")
                if http_ms_bd is not None:
                    api_ev.append(f"HTTP / ASGI / FastAPI: {http_ms_bd:.1f} ms")
                api_finding: dict[str, Any] = {
                    "severity": api_sev,
                    "code": "ttft_prefill_api_overhead",
                    "title": f"{api_lbl_bd} accounted for {api_share_bd:.1f}% of TTFT",
                    "category": "Prefill",
                    "tab": "serving",
                    "anchor": "s-ttft-decomp",
                    "metric": "prefill_api_overhead_share_of_ttft_pct",
                    "value": f"{api_share_bd:.1f}% ({api_ms_bd:.1f} ms)",
                    "description": f"{api_lbl_bd} contributed {api_ms_bd:.1f} ms ({api_share_bd:.1f}% of TTFT).",
                    "evidence": api_ev,
                    "recommendation": (
                        "Inspect engine API server CPU saturation, HTTP/ASGI worker concurrency, "
                        "tokenization overhead, and IPC queue latency."
                    ),
                }
                if is_disaggregated and has_prefill_role:
                    api_finding["role"] = "prefill"
                findings.append(api_finding)

        # 5. ttft_queue_share
        q_prefill_bd = _finite(slb_ttft_slice.get("queue_time_ms"))
        d_queue_bd = _finite(slb_ttft_slice.get("decode_queue_ms")) if (is_disaggregated and has_decode_role) else None
        total_q_bd = (
            ((q_prefill_bd or 0.0) + (d_queue_bd or 0.0))
            if (q_prefill_bd is not None or d_queue_bd is not None)
            else None
        )
        q_denom_bd = (
            _finite(slb_ttft_slice.get("client_ttft_ms"))
            or _finite(slb_ttft_slice.get("ttft_stage_ms"))
            or _finite(slb_ttft_slice.get("server_ttft_ms"))
        )
        q_share_bd = (
            (total_q_bd / q_denom_bd * 100.0)
            if (total_q_bd is not None and q_denom_bd is not None and q_denom_bd > 0.0)
            else _finite(slb_ttft_shares.get("queue_time"))
        )
        if (
            slb_ttft_is_srv
            and total_q_bd is not None
            and q_share_bd is not None
            and not queue_wait_fired
            and not (high_ttft_fired and slb_dom_ttft == "queue_time")
        ):
            is_quantile_q = not bool(slb_ttft_slice.get("additive"))
            q_share_sev = _dual_gate_severity(
                q_share_bd,
                total_q_bd,
                warn_share=25.0,
                warn_ms=(300.0 if is_quantile_q else 20.0),
                crit_share=45.0,
                crit_ms=(500.0 if is_quantile_q else 100.0),
            )
            if q_share_sev is not None:
                q_share_role: str | None = None
                if is_disaggregated:
                    if queue_role in {"prefill", "decode", "both"}:
                        q_share_role = queue_role
                    elif d_queue_bd is not None and q_prefill_bd is not None:
                        if d_queue_bd > 0.0 and d_queue_bd >= 2.0 * max(q_prefill_bd, 1.0):
                            q_share_role = "decode"
                        elif q_prefill_bd > 0.0 and q_prefill_bd >= 2.0 * max(d_queue_bd, 1.0):
                            q_share_role = "prefill"
                        elif d_queue_bd > 0.0 and q_prefill_bd > 0.0:
                            q_share_role = "both"
                    elif d_queue_bd is not None and d_queue_bd > 0.0:
                        q_share_role = "decode"
                    elif has_prefill_role:
                        q_share_role = "prefill"
                q_role_prefix = f"{_role_display_label(q_share_role)} " if q_share_role else ""
                q_share_ev: list[str] = [f"Total Queue Wait: {total_q_bd:.1f} ms ({q_share_bd:.1f}% of TTFT)"]
                if q_prefill_bd is not None:
                    q_share_ev.append(f"{'Prefill Queue' if is_disaggregated else 'Queue Time'}: {q_prefill_bd:.1f} ms")
                if d_queue_bd is not None:
                    q_share_ev.append(f"Decode Queue: {d_queue_bd:.1f} ms")
                q_share_finding: dict[str, Any] = {
                    "severity": q_share_sev,
                    "code": "ttft_queue_share",
                    "title": f"{q_role_prefix}Queue Wait accounted for {q_share_bd:.1f}% of TTFT",
                    "category": "Engine Queue",
                    "tab": "serving",
                    "anchor": "s-ttft-decomp",
                    "metric": "queue_share_of_ttft_pct",
                    "value": f"{q_share_bd:.1f}% ({total_q_bd:.1f} ms)",
                    "description": (
                        f"{q_role_prefix}Queue Wait contributed {total_q_bd:.1f} ms ({q_share_bd:.1f}% of TTFT)."
                    ),
                    "evidence": q_share_ev,
                    "recommendation": _pd_queue_recommendation(q_share_role),
                }
                if q_share_role is not None:
                    q_share_finding["role"] = q_share_role
                findings.append(q_share_finding)

        # 6. ttft_kv_transfer_share
        kv_tr_ms_bd = _finite(slb_ttft_slice.get("kv_transfer_ms"))
        kv_tr_share_bd = _finite(slb_ttft_shares.get("kv_transfer"))
        if (
            slb_ttft_is_srv
            and kv_tr_ms_bd is not None
            and kv_tr_share_bd is not None
            and not nixl_emitted
            and not (high_ttft_fired and slb_dom_ttft == "kv_transfer")
        ):
            kv_tr_sev = _dual_gate_severity(
                kv_tr_share_bd, kv_tr_ms_bd, warn_share=25.0, warn_ms=25.0, crit_share=40.0, crit_ms=50.0
            )
            if kv_tr_sev is not None:
                nixl_post_bd = _finite(slb_ttft_slice.get("nixl_post_ms"))
                kv_tr_ev = [f"KV Transfer (NIXL): {kv_tr_ms_bd:.1f} ms ({kv_tr_share_bd:.1f}% of TTFT)"]
                if nixl_post_bd is not None:
                    kv_tr_ev.append(f"NIXL Post-Transfer Overhead: {nixl_post_bd:.1f} ms")
                kv_tr_finding: dict[str, Any] = {
                    "severity": kv_tr_sev,
                    "code": "ttft_kv_transfer_share",
                    "title": f"KV Transfer (NIXL) accounted for {kv_tr_share_bd:.1f}% of TTFT",
                    "category": "interconnect",
                    "tab": "transfer",
                    "anchor": "dt-nixl",
                    "metric": "kv_transfer_share_of_ttft_pct",
                    "value": f"{kv_tr_share_bd:.1f}% ({kv_tr_ms_bd:.1f} ms)",
                    "description": (
                        f"KV Transfer (NIXL) contributed {kv_tr_ms_bd:.1f} ms ({kv_tr_share_bd:.1f}% of TTFT)."
                    ),
                    "evidence": kv_tr_ev,
                    "recommendation": (
                        "Inspect NIXL KV transfer bandwidth, RDMA/interconnect transport path, "
                        "and P:D replica placement to reduce cross-pod KV transfer time."
                    ),
                }
                if is_disaggregated and has_both_pd_roles:
                    kv_tr_finding["role"] = "both"
                findings.append(kv_tr_finding)

        # 7. ttft_decode_handoff (pure non-compute decode_queue + nixl_post primary, decode_ttft_step fallback)
        ttft_q_decode_fired = any(f.get("code") == "ttft_queue_share" and f.get("role") == "decode" for f in findings)
        if slb_ttft_is_srv and not (high_ttft_fired and slb_dom_ttft == "decode_ttft_step") and not ttft_q_decode_fired:
            dq_h = _finite(slb_ttft_slice.get("decode_queue_ms"))
            np_h = _finite(slb_ttft_slice.get("nixl_post_ms"))
            dp_h = _finite(slb_ttft_slice.get("decode_prefill_ms"))
            dft_h = _finite(slb_ttft_slice.get("decode_ttft_step_ms"))
            h_denom = (
                _finite(slb_ttft_slice.get("client_ttft_ms"))
                or _finite(slb_ttft_slice.get("ttft_stage_ms"))
                or _finite(slb_ttft_slice.get("server_ttft_ms"))
            )
            if slb_ttft_slice.get("additive") and (dq_h is not None or np_h is not None) and h_denom and h_denom > 0.0:
                handoff_ms = (dq_h or 0.0) + (np_h or 0.0)
                handoff_share = handoff_ms / h_denom * 100.0
                handoff_sev = _dual_gate_severity(
                    handoff_share, handoff_ms, warn_share=20.0, warn_ms=25.0, crit_share=35.0, crit_ms=60.0
                )
                handoff_metric = "decode_handoff_share_of_ttft_pct"
                handoff_label = "Decode non-compute handoff (Queue + NIXL Post)"
            else:
                handoff_ms = dft_h
                handoff_share = _finite(slb_ttft_shares.get("decode_ttft_step"))
                handoff_sev = _dual_gate_severity(
                    handoff_share, handoff_ms, warn_share=30.0, warn_ms=60.0, crit_share=45.0, crit_ms=150.0
                )
                handoff_metric = "decode_ttft_step_share_of_ttft_pct"
                handoff_label = "Decode First-Token step"
            if handoff_sev is not None and handoff_ms is not None and handoff_share is not None:
                h_ev = [f"{handoff_label}: {handoff_ms:.1f} ms ({handoff_share:.1f}% of TTFT)"]
                if dq_h is not None:
                    h_ev.append(f"Decode Queue: {dq_h:.1f} ms")
                if np_h is not None:
                    h_ev.append(f"NIXL Post-Transfer: {np_h:.1f} ms")
                if dp_h is not None:
                    h_ev.append(f"Decode Prefill Step: {dp_h:.1f} ms")
                if dft_h is not None:
                    h_ev.append(f"Decode First-Token Total: {dft_h:.1f} ms")
                h_finding: dict[str, Any] = {
                    "severity": handoff_sev,
                    "code": "ttft_decode_handoff",
                    "title": f"Decode First-Token Handoff accounted for {handoff_share:.1f}% of TTFT",
                    "category": "Decode",
                    "tab": "serving",
                    "anchor": "s-ttft-decomp",
                    "metric": handoff_metric,
                    "value": f"{handoff_share:.1f}% ({handoff_ms:.1f} ms)",
                    "description": f"{handoff_label} contributed {handoff_ms:.1f} ms ({handoff_share:.1f}% of TTFT).",
                    "evidence": h_ev,
                    "recommendation": (
                        "Inspect Decode (D) scheduling queue, NIXL KV-receive readiness, and Decode "
                        "max_num_seqs / max_num_batched_tokens concurrency limits."
                    ),
                }
                if is_disaggregated and has_decode_role:
                    h_finding["role"] = "decode"
                findings.append(h_finding)

        # 8. e2e_client_gateway_overhead
        c_e2e_mean = _finite(slb_mean.get("client_e2e_ms"))
        s_e2e_mean = _finite(slb_mean.get("server_e2e_ms"))
        if (
            slb_mean.get("available")
            and slb_mean.get("source") == "server_telemetry"
            and bool(slb_mean.get("additive"))
            and not bool(slb_mean.get("server_ttft_clamped"))
            and c_e2e_mean is not None
            and s_e2e_mean is not None
            and c_e2e_mean > 0.0
        ):
            e2e_oh = c_e2e_mean - s_e2e_mean
            e2e_oh_share = (e2e_oh / c_e2e_mean * 100.0) if e2e_oh > 0.0 else None
            ttft_gw_fired = any(f.get("code") == "ttft_gateway_overhead" for f in findings)
            gw_ms_mean_chk = _finite(slb_mean.get("gateway_overhead_ms")) or 0.0
            if e2e_oh_share is not None and not (ttft_gw_fired and gw_ms_mean_chk >= 0.70 * e2e_oh):
                e2e_gw_sev = _dual_gate_severity(
                    e2e_oh_share, e2e_oh, warn_share=20.0, warn_ms=50.0, crit_share=35.0, crit_ms=250.0
                )
                if e2e_gw_sev is not None:
                    findings.append(
                        {
                            "severity": e2e_gw_sev,
                            "code": "e2e_client_gateway_overhead",
                            "title": f"Client/Gateway E2E overhead accounted for {e2e_oh_share:.1f}% of E2E latency",
                            "category": "Gateway & Network",
                            "tab": "serving",
                            "anchor": "s-latency",
                            "metric": "e2e_client_gateway_overhead_pct",
                            "value": f"{e2e_oh_share:.1f}% ({e2e_oh:.0f} ms)",
                            "description": (
                                f"Client E2E ({c_e2e_mean:.0f} ms) exceeded Server E2E ({s_e2e_mean:.0f} ms) by "
                                f"{e2e_oh:.0f} ms ({e2e_oh_share:.1f}% of E2E), indicating post-TTFT "
                                "streaming/egress overhead."
                            ),
                            "evidence": [
                                f"Client E2E Mean: {c_e2e_mean:.0f} ms",
                                f"Server E2E Mean: {s_e2e_mean:.0f} ms",
                                f"Gateway/Egress Residual: {e2e_oh:.0f} ms ({e2e_oh_share:.1f}% of E2E)",
                            ],
                            "recommendation": (
                                "Inspect streaming SSE/HTTP egress buffering, reverse-proxy flush intervals, "
                                "and client-to-gateway network latency."
                            ),
                        }
                    )

        # 9. e2e_non_compute_overhead (cumulative catch-all)
        non_compute_stage_keys = (
            "epp_processing",
            "epp_scheduling",
            "queue_time",
            "prefill_api_overhead",
            "in_cluster_routing",
            "kv_transfer",
            "gateway_overhead",
        )
        individual_non_compute_codes = {
            "queue_wait",
            "nixl_backpressure",
            "nixl_bandwidth_saturation",
            "nixl_slow_transport",
            "ttft_gateway_overhead",
            "ttft_epp_overhead",
            "ttft_in_cluster_routing",
            "ttft_prefill_api_overhead",
            "ttft_queue_share",
            "ttft_kv_transfer_share",
            "ttft_decode_handoff",
            "e2e_client_gateway_overhead",
        }
        any_indiv_non_compute = any(f.get("code") in individual_non_compute_codes for f in findings) or (
            high_ttft_fired and slb_dom_ttft in non_compute_stage_keys
        )
        if slb_ttft_is_srv and not slb_ttft_clamped and not any_indiv_non_compute:
            nc_parts: list[tuple[str, float, float]] = []
            for k in non_compute_stage_keys:
                k_ms = _finite(slb_ttft_slice.get(f"{k}_ms"))
                k_sh = _finite(slb_ttft_e2e_shares.get(k))
                if k_ms is not None and k_sh is not None:
                    nc_parts.append((k, k_ms, k_sh))
            if nc_parts:
                nc_ms = sum(x[1] for x in nc_parts)
                nc_share = sum(x[2] for x in nc_parts)
                nc_sev = _dual_gate_severity(
                    nc_share, nc_ms, warn_share=30.0, warn_ms=200.0, crit_share=50.0, crit_ms=500.0
                )
                if nc_sev is not None:
                    nc_parts_sorted = sorted(nc_parts, key=lambda x: x[1], reverse=True)
                    nc_ev = [
                        f"{_stage_label(k, gateway_attribution_mode=slb_ttft_gw_mode, is_role_separated_pd=slb_is_pd)}"
                        f": {k_ms:.1f} ms ({k_sh:.1f}%)"
                        for k, k_ms, k_sh in nc_parts_sorted
                        if k_ms > 0.0
                    ][:4]
                    findings.append(
                        {
                            "severity": nc_sev,
                            "code": "e2e_non_compute_overhead",
                            "title": f"Combined non-compute overhead accounted for {nc_share:.1f}% of E2E latency",
                            "category": "Stage Attribution",
                            "tab": "serving",
                            "anchor": "s-latency",
                            "metric": "non_compute_share_of_e2e_pct",
                            "value": f"{nc_share:.1f}% ({nc_ms:.0f} ms)",
                            "description": (
                                f"Cumulative non-compute stages totaled {nc_ms:.0f} ms ({nc_share:.1f}% of E2E) "
                                "even though no single non-compute stage breached its standalone threshold."
                            ),
                            "evidence": nc_ev,
                            "recommendation": (
                                "Inspect combined control-plane, queueing, gateway, and KV transfer stages in "
                                "Serving -> Latency to reduce cumulative non-compute overhead."
                            ),
                        }
                    )

        # 10. recomputed_prefix_waste (primary engine_prompt_recomputed_tps, fallback derived.token_flow.recomputed_pct)
        if server_available:
            recomp_pct_val: float | None = None
            recomp_value_str = ""
            recomp_ev: list[str] = []
            recomp_src_note = ""
            if rvc_engine_recomputed_tok_s is not None and rvc_engine_recomputed_tok_s > 0.0:
                comp_parts = [
                    v
                    for v in (rvc_engine_fresh_tok_s, rvc_engine_cached_tok_s, rvc_engine_recomputed_tok_s)
                    if v is not None and v >= 0.0
                ]
                tot_prompt_tps = (
                    rvc_engine_sent_tok_s
                    if (rvc_engine_sent_tok_s is not None and rvc_engine_sent_tok_s > 0.0)
                    else (sum(comp_parts) if comp_parts else None)
                )
                if rvc_engine_recomputed_tok_s >= 50.0 and tot_prompt_tps is not None and tot_prompt_tps > 0.0:
                    recomp_pct_val = (
                        rvc_engine_recomputed_tok_s / max(tot_prompt_tps, rvc_engine_recomputed_tok_s) * 100.0
                    )
                    recomp_value_str = f"{recomp_pct_val:.1f}% ({rvc_engine_recomputed_tok_s:.0f} tok/s)"
                    recomp_ev.append(f"Recomputed: {rvc_engine_recomputed_tok_s:.1f} tok/s")
                    recomp_ev.append(f"Total Prompt: {tot_prompt_tps:.1f} tok/s")
                    recomp_src_note = (
                        f"{rvc_engine_recomputed_tok_s:.1f} tok/s recomputed out of {tot_prompt_tps:.1f} tok/s"
                    )
            else:
                tf = token_flow if isinstance(token_flow, dict) else {}
                tf_pct = _finite(tf.get("recomputed_pct"))
                tf_recomp_tok = _finite(tf.get("recomputed_tokens"))
                tf_sent_tok = _finite(tf.get("sent_tokens"))
                if (
                    tf_pct is not None
                    and tf_recomp_tok is not None
                    and tf_recomp_tok >= 10_000.0
                    and tf_sent_tok is not None
                    and tf_sent_tok >= 20_000.0
                ):
                    recomp_pct_val = tf_pct
                    recomp_value_str = f"{recomp_pct_val:.1f}% ({tf_recomp_tok:.0f} tokens)"
                    recomp_ev.append(f"Recomputed tokens: {tf_recomp_tok:.0f}")
                    recomp_ev.append(f"Sent tokens: {tf_sent_tok:.0f}")
                    recomp_src_note = f"{tf_recomp_tok:.0f} recomputed tokens out of {tf_sent_tok:.0f} sent tokens"
            if recomp_pct_val is not None and recomp_pct_val >= 15.0:
                recomp_sev = "critical" if recomp_pct_val >= 30.0 else "warning"
                recomp_finding: dict[str, Any] = {
                    "severity": recomp_sev,
                    "code": "recomputed_prefix_waste",
                    "title": f"Prefix cache recomputation wasted {recomp_pct_val:.1f}% of prompt tokens",
                    "category": "Prefix Cache",
                    "tab": "serving",
                    "anchor": "s-kvreuse",
                    "metric": "recomputed_prefix_pct",
                    "value": recomp_value_str,
                    "description": (
                        f"Previously cached prompt prefixes were evicted and recomputed ({recomp_src_note}, "
                        f"{recomp_pct_val:.1f}%)."
                    ),
                    "evidence": recomp_ev,
                    "recommendation": (
                        "Increase KV cache headroom, enable or expand CPU KV offload, and align EPP "
                        "prefix-cache routing affinity to avoid evicting active prefixes."
                    ),
                }
                if is_disaggregated and has_prefill_role:
                    recomp_finding["role"] = "prefill"
                findings.append(recomp_finding)

        # 11. kv_offload_overhead
        if server_available:
            srv_sum = server_summary if isinstance(server_summary, dict) else {}
            off_duty = _stat_mean(srv_sum, "kv_offload_time_seconds_per_second")
            res_duty = _stat_mean(srv_sum, "kv_restore_time_seconds_per_second")
            has_off_duty = off_duty is not None or res_duty is not None
            off_duty_pct = ((off_duty or 0.0) + (res_duty or 0.0)) * 100.0
            off_bps = _stat_mean(srv_sum, "kv_offload_bytes_per_second") or 0.0
            res_bps = _stat_mean(srv_sum, "kv_restore_bytes_per_second") or 0.0
            off_mib_s = (off_bps + res_bps) / (1024.0 * 1024.0)
            lookup_p95 = _stat_mean(srv_sum, "kv_offload_lookup_latency_p95_ms")
            if lookup_p95 is None:
                lookup_p95 = _stat_max(srv_sum, "kv_offload_lookup_latency_p95_ms")

            off_triggers: list[tuple[str, str, str, str]] = []  # (sev, metric, value, desc_clause)
            if has_off_duty and off_mib_s >= 50.0:
                if off_duty_pct >= 60.0:
                    off_triggers.append(
                        (
                            "critical",
                            "kv_offload_duty_pct",
                            f"{off_duty_pct:.1f}% ({off_mib_s:.0f} MiB/s)",
                            f"offload/restore duty reached {off_duty_pct:.1f}% at {off_mib_s:.0f} MiB/s",
                        )
                    )
                elif off_duty_pct >= 30.0:
                    off_triggers.append(
                        (
                            "warning",
                            "kv_offload_duty_pct",
                            f"{off_duty_pct:.1f}% ({off_mib_s:.0f} MiB/s)",
                            f"offload/restore duty reached {off_duty_pct:.1f}% at {off_mib_s:.0f} MiB/s",
                        )
                    )
            if lookup_p95 is not None and off_mib_s >= 1.0:
                if lookup_p95 >= 100.0:
                    off_triggers.append(
                        (
                            "critical",
                            "kv_offload_lookup_latency_p95_ms",
                            f"{lookup_p95:.1f} ms",
                            f"external KV lookup P95 latency reached {lookup_p95:.1f} ms",
                        )
                    )
                elif lookup_p95 >= 25.0:
                    off_triggers.append(
                        (
                            "warning",
                            "kv_offload_lookup_latency_p95_ms",
                            f"{lookup_p95:.1f} ms",
                            f"external KV lookup P95 latency reached {lookup_p95:.1f} ms",
                        )
                    )
            if not kv_pressure_fired and cpu_kv_peak_pct is not None:
                if cpu_kv_peak_pct >= 98.0:
                    off_triggers.append(
                        (
                            "critical",
                            "cpu_cache_peak_pct",
                            f"{cpu_kv_peak_pct:.1f}%",
                            f"CPU KV cache tier reached {cpu_kv_peak_pct:.1f}% peak utilization",
                        )
                    )
                elif cpu_kv_peak_pct >= 90.0:
                    off_triggers.append(
                        (
                            "warning",
                            "cpu_cache_peak_pct",
                            f"{cpu_kv_peak_pct:.1f}%",
                            f"CPU KV cache tier reached {cpu_kv_peak_pct:.1f}% peak utilization",
                        )
                    )
            if off_triggers:
                best_trig = min(off_triggers, key=lambda t: 0 if t[0] == "critical" else 1)
                off_ev: list[str] = []
                if has_off_duty:
                    off_ev.append(f"Offload/Restore Duty: {off_duty_pct:.1f}%")
                if off_bps > 0.0 or res_bps > 0.0:
                    off_ev.append(f"Offload/Restore BW: {off_mib_s:.1f} MiB/s")
                if lookup_p95 is not None:
                    off_ev.append(f"Lookup P95: {lookup_p95:.1f} ms")
                if cpu_kv_peak_pct is not None:
                    off_ev.append(f"CPU KV Peak: {cpu_kv_peak_pct:.1f}%")
                findings.append(
                    {
                        "severity": best_trig[0],
                        "code": "kv_offload_overhead",
                        "title": "KV cache CPU/external offload overhead degraded serving throughput",
                        "category": "KV Offload",
                        "tab": "transfer",
                        "anchor": "dt-offload",
                        "metric": best_trig[1],
                        "value": best_trig[2],
                        "description": f"KV offload overhead observed: {best_trig[3]}.",
                        "evidence": off_ev,
                        "recommendation": (
                            "Increase CPU KV offload tier capacity, inspect host-to-device PCIe / store bandwidth, "
                            "or reduce offload pressure via replica scaling."
                        ),
                    }
                )

        has_issue = any(f["severity"] in {"critical", "warning"} for f in findings)
        existing_codes = {f.get("code") for f in findings}
        if slb.get("available") and slb_primary.get("available") and slb_dom_e2e in {"decode_time", "prefill_time"}:
            e2e_shares = slb_primary.get("share_of_e2e_pct") or {}
            ttft_shares = slb_primary.get("share_of_ttft_pct") or {}
            dom_share = e2e_shares.get(slb_dom_e2e)
            has_core_latency_issue = any(c in existing_codes for c in ("queue_wait", "high_ttft", "high_tpot"))
            dom_sev = "warning" if ((verdict_code != "healthy" or has_issue) and not has_core_latency_issue) else "info"
            dom_tab = "serving"
            dom_anchor = "s-latency"

            if slb_primary.get("source") == "client_fallback":
                breakdown_chips: list[str] = []
                if slb_primary.get("ttft_stage_ms") is not None and e2e_shares.get("ttft_unattributed") is not None:
                    breakdown_chips.append(
                        f"Client TTFT: {slb_primary['ttft_stage_ms']:.0f} ms ({e2e_shares['ttft_unattributed']:.1f}%)"
                    )
                if slb_primary.get("decode_time_ms") is not None and e2e_shares.get("decode_time") is not None:
                    dec_lbl = _STAGE_LABELS["decode_time"]
                    breakdown_chips.append(
                        f"{dec_lbl}: {slb_primary['decode_time_ms']:.0f} ms ({e2e_shares['decode_time']:.1f}%)"
                    )
            elif slb_primary.get("source") == "pd_pooled_fallback":
                gw_mode_chip = slb_primary.get("gateway_attribution_mode")
                is_pd_chip = bool(slb.get("is_role_separated_pd"))
                active_epp_chip = slb_primary.get("epp_stage_source") or (
                    "epp_processing" if slb_primary.get("epp_processing_ms") is not None else "epp_scheduling"
                )
                breakdown_chips = [
                    f"{_stage_label(k, gateway_attribution_mode=gw_mode_chip, is_role_separated_pd=is_pd_chip)}: "
                    f"{slb_primary[f'{k}_ms']:.0f} ms ({e2e_shares[k]:.1f}%)"
                    for k in (active_epp_chip, "kv_transfer", "ttft_unattributed", "decode_time")
                    if slb_primary.get(f"{k}_ms") is not None and e2e_shares.get(k) is not None
                ]
            else:
                gw_mode_chip = slb_primary.get("gateway_attribution_mode")
                is_pd_chip = bool(slb.get("is_role_separated_pd"))
                breakdown_chips = [
                    f"{_stage_label(k, gateway_attribution_mode=gw_mode_chip, is_role_separated_pd=is_pd_chip)}"
                    f"{' · ' if k == 'decode_ttft_step' else ': '}"
                    f"{slb_primary[f'{k}_ms']:.0f} ms ({e2e_shares[k]:.1f}%)"
                    for k in _STAGE_E2E_KEYS
                    if slb_primary.get(f"{k}_ms") is not None and e2e_shares.get(k) is not None
                ]

            if (
                slb_dom_e2e == "decode_time"
                and dom_share is not None
                and dom_share >= 70.0
                and "high_tpot" not in existing_codes
            ):
                dec_ms = slb_primary.get("decode_time_ms") or 0.0
                dec_p90_ms = _finite(slb_p90.get("decode_time_ms")) if slb_p90.get("available") else None
                p90_dec_share = (
                    _finite((slb_p90.get("share_of_e2e_pct") or {}).get("decode_time"))
                    if slb_p90.get("available")
                    else None
                )
                decode_e2e_breached = _is_decode_e2e_slo_breach(
                    e2e_slo_ms=e2e_slo_ms,
                    e2e_p90=e2e_p90,
                    e2e_avg=e2e_avg,
                    e2e_max=e2e_max,
                    decode_ms=dec_p90_ms if dec_p90_ms is not None else dec_ms,
                    attainment_pct=attainment_pct,
                )
                decode_e2e_severe = (
                    e2e_slo_ms is not None
                    and e2e_p90 is not None
                    and e2e_p90 > e2e_slo_ms
                    and ((attainment_pct is not None and attainment_pct < 80.0) or e2e_p90 >= 1.5 * e2e_slo_ms)
                )
                decode_is_80_plus = dom_share >= 80.0 or (p90_dec_share is not None and p90_dec_share >= 80.0)
                if (decode_is_80_plus and (verdict_code == "decode_bound" or decode_e2e_breached)) or (
                    verdict_code == "decode_bound"
                ):
                    dec_dom_sev = "critical" if (decode_is_80_plus and decode_e2e_severe) else "warning"
                else:
                    dec_dom_sev = dom_sev
                dom_role = "decode" if (is_disaggregated and has_decode_role and server_available) else None
                dom_evidence = list(breakdown_chips)
                if decode_e2e_breached and e2e_slo_ms is not None:
                    dec_stage_lbl = "Decode (D) Time" if dom_role == "decode" else "Decode Time"
                    p90_note = (
                        f", P90 {dec_p90_ms:.0f} ms" if (dec_p90_ms is not None and slb_primary_key != "p90") else ""
                    )
                    e2e_cmp = (
                        f"E2E P90 {e2e_p90:.0f} ms vs {e2e_slo_ms:.0f} ms E2E SLO"
                        if e2e_p90 is not None
                        else (
                            f"E2E mean {e2e_avg:.0f} ms vs {e2e_slo_ms:.0f} ms E2E SLO"
                            if e2e_avg is not None
                            else f"{e2e_slo_ms:.0f} ms E2E SLO"
                        )
                    )
                    client_e2e_breached = (e2e_p90 is not None and e2e_p90 > e2e_slo_ms) or (
                        e2e_avg is not None and e2e_avg > e2e_slo_ms
                    )
                    if client_e2e_breached:
                        dom_e2e_phrase = f"and drove requests past the {e2e_slo_ms:.0f} ms E2E SLO ({e2e_cmp})"
                        rec_e2e_prefix = f"exceeded the {e2e_slo_ms:.0f} ms E2E SLO"
                    elif e2e_max is not None and e2e_max > e2e_slo_ms:
                        dom_e2e_phrase = (
                            f"and drove tail E2E latency (max {e2e_max:.0f} ms) past the {e2e_slo_ms:.0f} ms "
                            f"E2E SLO budget ({e2e_cmp})"
                        )
                        rec_e2e_prefix = f"drove tail E2E latency past the {e2e_slo_ms:.0f} ms E2E SLO budget"
                    else:
                        dom_e2e_phrase = f"and pressured the {e2e_slo_ms:.0f} ms E2E SLO budget ({e2e_cmp})"
                        rec_e2e_prefix = f"pressured the {e2e_slo_ms:.0f} ms E2E SLO budget"
                    dom_desc = (
                        f"{dec_stage_lbl} ({dec_ms:.0f} ms{p90_note}) accounted for {dom_share:.1f}% of E2E latency "
                        f"{dom_e2e_phrase}."
                    )
                    if dec_p90_ms is not None and slb_primary_key != "p90":
                        p90_pct_txt = f" ({p90_dec_share:.1f}% of E2E)" if p90_dec_share is not None else ""
                        dom_evidence.append(f"Decode P90: {dec_p90_ms:.0f} ms{p90_pct_txt}")
                    if e2e_p90 is not None:
                        dom_evidence.append(f"E2E P90: {e2e_p90:.0f} ms vs {e2e_slo_ms:.0f} ms SLO")
                    dom_rec = (
                        f"Decode (D) generation time {rec_e2e_prefix}; boost Decode throughput "
                        "by scaling Decode (D) replicas, increasing tensor parallelism, enabling FP8/INT8 quantization "
                        "or speculative decoding, tuning batching (max_num_seqs), or capping max output tokens / "
                        "reasoning length."
                        if is_disaggregated
                        else (
                            f"Decode generation time {rec_e2e_prefix}; boost decode throughput "
                            "via higher tensor parallelism, FP8/INT8 quantization, speculative decoding, or P/D "
                            "disaggregation, tune batching (max_num_seqs), or cap max output tokens / reasoning length."
                            if server_available
                            else (
                                f"Decode generation time {rec_e2e_prefix}; boost decode "
                                "throughput (tensor parallelism, quantization, speculative decoding, batching), cap "
                                "max output tokens, and collect server stage metrics."
                            )
                        )
                    )
                else:
                    dom_desc = (
                        f"{'Decode (D) Time' if dom_role == 'decode' else 'Decode Time'} ({dec_ms:.0f} ms) "
                        f"contributed {dom_share:.1f}% of total E2E stage duration "
                        f"({slb_primary.get('total_stage_ms') or 0:.0f} ms)."
                    )
                    dom_rec = (
                        "Scale decode replicas (Decode (D)) or tune Decode tensor parallelism, batching, or "
                        "quantization if lower E2E latency is needed."
                        if is_disaggregated
                        else (
                            "Inspect Serving -> Latency stage breakdown; tune tensor parallelism, batching, "
                            "or P/D disaggregation if lower E2E latency is needed."
                            if server_available
                            else (
                                "Server histograms were unavailable; collect Prometheus stage metrics to isolate "
                                "prefill vs queue wait alongside Decode Time."
                            )
                        )
                    )
                dom_finding: dict[str, Any] = {
                    "severity": dec_dom_sev,
                    "code": "stage_dominance",
                    "title": (
                        f"Decode (D) Time accounted for {dom_share:.1f}% of E2E latency"
                        if dom_role == "decode"
                        else f"Decode Time accounted for {dom_share:.1f}% of E2E latency"
                    ),
                    "category": "Stage Attribution",
                    "tab": dom_tab,
                    "anchor": dom_anchor,
                    "metric": "decode_share_of_e2e_pct",
                    "value": f"{dom_share:.1f}% ({dec_ms:.0f} ms)",
                    "description": dom_desc,
                    "evidence": dom_evidence,
                    "recommendation": dom_rec,
                }
                if dom_role is not None:
                    dom_finding["role"] = dom_role
                findings.append(dom_finding)
            elif (
                slb_dom_e2e == "prefill_time"
                and dom_share is not None
                and dom_share >= 65.0
                and "high_ttft" not in existing_codes
            ):
                pre_ms = slb_primary.get("prefill_time_ms") or 0.0
                pre_ttft_pct = ttft_shares.get("prefill_time")
                ttft_part = f" and {pre_ttft_pct:.1f}% of TTFT" if pre_ttft_pct is not None else ""
                dom_role = "prefill" if (is_disaggregated and has_prefill_role and server_available) else None
                if prefix_caching_active:
                    dom_rec = (
                        "Prefix caching and P/D disaggregation are active; tune prefill "
                        "max_num_batched_tokens or scale prefill replicas (Prefill (P)) if faster TTFT is needed."
                        if is_disaggregated
                        else (
                            "Prefix caching is active; tune chunked prefill (max_num_batched_tokens) "
                            "or evaluate P/D disaggregation if faster TTFT is needed."
                        )
                    )
                else:
                    dom_rec = (
                        "Enable prefix caching, scale prefill replicas (Prefill (P)), or tune chunked prefill "
                        "(max_num_batched_tokens)."
                        if is_disaggregated
                        else "Enable prefix caching, tune chunked prefill, or evaluate P/D disaggregation."
                    )
                pre_dom_finding: dict[str, Any] = {
                    "severity": dom_sev,
                    "code": "stage_dominance",
                    "title": (
                        f"Prefill (P) Time accounted for {dom_share:.1f}% of E2E latency"
                        if dom_role == "prefill"
                        else f"Prefill Time accounted for {dom_share:.1f}% of E2E latency"
                    ),
                    "category": "Stage Attribution",
                    "tab": dom_tab,
                    "anchor": dom_anchor,
                    "metric": "prefill_share_of_e2e_pct",
                    "value": f"{dom_share:.1f}% ({pre_ms:.0f} ms)",
                    "description": (
                        f"{'Prefill (P) Time' if dom_role == 'prefill' else 'Prefill Time'} ({pre_ms:.0f} ms) "
                        f"contributed {dom_share:.1f}% of E2E stage duration{ttft_part}."
                    ),
                    "evidence": breakdown_chips,
                    "recommendation": dom_rec,
                }
                if dom_role is not None:
                    pre_dom_finding["role"] = dom_role
                findings.append(pre_dom_finding)

        if slb_shift.get("detected") and "queue_wait" not in existing_codes:
            shift_share = slb_shift.get("peak_stage_share_pct")
            shift_ms = slb_shift.get("peak_stage_ms")
            q_peak = slb_shift.get("queue_peak_ms")
            if shift_share is not None and shift_ms is not None:
                shift_metric = "peak_stage_share_pct"
                shift_value = f"{shift_share:.1f}% ({shift_ms:.0f} ms)"
            elif q_peak is not None:
                shift_metric = "queue_peak_ms"
                shift_value = f"{q_peak:.0f} ms"
            else:
                shift_metric = "peak_window_shift"
                shift_value = (
                    _stage_label(
                        slb_shift.get("tail_p90_stage") or "",
                        gateway_attribution_mode=slb_primary.get("gateway_attribution_mode"),
                        is_role_separated_pd=bool(slb.get("is_role_separated_pd")),
                    )
                    or "detected"
                )

            shift_evidence: list[str] = []
            if slb_shift.get("baseline_stage"):
                base_lbl = _stage_label(
                    slb_shift["baseline_stage"],
                    gateway_attribution_mode=slb_primary.get("gateway_attribution_mode"),
                    is_role_separated_pd=bool(slb.get("is_role_separated_pd")),
                )
                shift_evidence.append(f"Baseline: {base_lbl}")
            if slb_shift.get("peak_stage"):
                peak_lbl = _stage_label(
                    slb_shift["peak_stage"],
                    gateway_attribution_mode=slb_primary.get("gateway_attribution_mode"),
                    is_role_separated_pd=bool(slb.get("is_role_separated_pd")),
                )
                shift_evidence.append(f"Peak stage: {peak_lbl}")
            if slb_shift.get("peak_t_seconds") is not None:
                shift_evidence.append(f"Peak t={slb_shift['peak_t_seconds']:.0f}s")
            if q_peak is not None:
                shift_evidence.append(f"Queue peak: {q_peak:.0f} ms")
            shift_role: str | None = None
            if is_disaggregated and server_available:
                peak_stage = slb_shift.get("peak_stage") or slb_shift.get("tail_p90_stage")
                if peak_stage in ("decode_time", "decode_ttft_step") and has_decode_role:
                    shift_role = "decode"
                elif peak_stage == "prefill_time" and has_prefill_role:
                    shift_role = "prefill"
                elif peak_stage == "queue_time" and queue_role is not None:
                    shift_role = queue_role
                elif peak_stage == "kv_transfer" and has_both_pd_roles:
                    shift_role = "both"
            shift_finding: dict[str, Any] = {
                "severity": "warning",
                "code": "stage_shift",
                "title": "Peak-window stage bottleneck shift detected",
                "category": "Stage Attribution",
                "tab": "serving",
                "anchor": "s-latency",
                "metric": shift_metric,
                "value": shift_value,
                "description": slb_shift.get("summary") or "Dominant stage shifted during peak saturation window.",
                "evidence": shift_evidence,
                "recommendation": (
                    "Inspect Request Stage Latency Breakdown in Serving -> Latency to correlate peak-window saturation "
                    "with concurrency, queue depth, and KV cache pressure."
                ),
            }
            if shift_role is not None:
                shift_finding["role"] = shift_role
            findings.append(shift_finding)

        if not any(f["severity"] in {"critical", "warning"} for f in findings):
            findings.append(
                {
                    "severity": "healthy",
                    "code": "healthy",
                    "title": "No significant bottlenecks detected",
                    "category": "Overall",
                    "tab": "overview",
                    "anchor": "o-verdict",
                    "metric": "ttft_p90_ms",
                    "value": f"{ttft_p90:.0f} ms" if ttft_p90 is not None else "N/A",
                    "recommendation": "System is operating within thresholds with headroom for higher traffic.",
                }
            )

        def _finding_sort_key(f: dict[str, Any]) -> tuple[int, int]:
            sev_rank = _SEVERITY_ORDER.get(str(f.get("severity") or "info"), 3)
            code = str(f.get("code") or "")
            is_primary_decode = verdict_code == "decode_bound" and (
                code == "high_tpot" or (code == "stage_dominance" and f.get("metric") == "decode_share_of_e2e_pct")
            )
            return (sev_rank, 0 if is_primary_decode else 1)

        findings.sort(key=_finding_sort_key)
        return findings

    def _build_timeline_buckets(
        self,
        *,
        client_series: dict[str, Any],
        server_telemetry: dict[str, Any],
        topology_mode: str,
    ) -> list[dict[str, Any]]:
        duration = max(1.0, float(client_series.get("duration_seconds") or 60.0))
        raw_step = _finite(server_telemetry.get("step_seconds"))
        step_seconds = max(1.0, raw_step if raw_step is not None and raw_step > 0.0 else 5.0)
        # Ensure bucket width >= Prometheus step_seconds so 5s samples do not create empty-bucket sawtooths.
        num_buckets = min(24, max(1, int(duration // step_seconds))) if duration >= step_seconds else 1
        width = duration / num_buckets
        client_buckets = client_series.get("buckets") or []
        slot_lanes = client_series.get("slot_lanes")
        slot_items = (slot_lanes.get("items") or []) if isinstance(slot_lanes, dict) else []
        srv_series = server_telemetry.get("series") or []
        role_series = server_telemetry.get("role_series") or []
        per_pod = server_telemetry.get("per_pod") or []
        summary = server_telemetry.get("summary") if isinstance(server_telemetry.get("summary"), dict) else {}
        summary_by_role = (
            server_telemetry.get("summary_by_role") if isinstance(server_telemetry.get("summary_by_role"), dict) else {}
        )
        derived = server_telemetry.get("derived") if isinstance(server_telemetry.get("derived"), dict) else {}
        origin_epoch = _finite(client_series.get("origin_epoch"))
        if origin_epoch is None:
            origin_epoch = _parse_iso_ts((server_telemetry.get("window") or {}).get("start"))
        if origin_epoch is None:
            for pt in srv_series or role_series:
                candidate = _parse_iso_ts(pt.get("timestamp"))
                if candidate is not None:
                    origin_epoch = candidate
                    break
        epp_present = bool(server_telemetry.get("router")) or any(
            is_epp_pod(p.get("pod"), p.get("role")) for p in per_pod if isinstance(p, dict)
        )
        has_prefill_role = topology_mode == "disaggregated" and (
            any(
                isinstance(p, dict) and not is_client_job_pod(p.get("pod")) and p.get("role") == "prefill"
                for p in per_pod
            )
            or any(
                isinstance(pt, dict) and any(k.startswith("prefill_") and pt.get(k) is not None for k in pt)
                for pt in role_series
            )
        )
        if topology_mode == "disaggregated":
            role_suffix = ["prefill", "decode"] if has_prefill_role else ["decode"]
        else:
            role_suffix = ["worker"]
        roles = (
            (["epp"] if epp_present else []) + role_suffix
            if server_telemetry.get("status") == "available"
            else ["client"]
        )

        # Bucket client errors and total requests
        err_by_bucket = [0] * num_buckets
        total_by_bucket = [0] * num_buckets
        for cb in client_buckets:
            mid = _finite(cb.get("mid_seconds")) or 0.0
            idx = min(num_buckets - 1, max(0, int(mid / width)))
            cb_err = max(0, int(cb.get("failed_requests") or 0))
            if cb.get("completed_requests") is not None:
                cb_comp = max(0, int(cb.get("completed_requests") or 0))
                if cb.get("successful_requests") is not None:
                    cb_succ = max(0, int(cb.get("successful_requests") or 0))
                    cb_total = max(cb_err, cb_comp, cb_succ + cb_err)
                else:
                    cb_total = max(cb_err, cb_comp)
            elif cb.get("successful_requests") is not None:
                cb_succ = max(0, int(cb.get("successful_requests") or 0))
                cb_total = cb_succ + cb_err
            elif cb.get("arrived_requests") is not None:
                cb_arr = max(0, int(cb.get("arrived_requests") or 0))
                cb_total = max(cb_err, cb_arr)
            else:
                cb_total = cb_err
            err_by_bucket[idx] += cb_err
            total_by_bucket[idx] += cb_total

        run_total_reqs = sum(total_by_bucket)
        run_failed_reqs = sum(err_by_bucket)
        run_err_rate = run_failed_reqs / run_total_reqs if run_total_reqs > 0 else (1.0 if run_failed_reqs > 0 else 0.0)

        # Bucket server series and retain (rel, pt) for nearest-sample fallback within step_seconds
        srv_by_bucket: list[list[dict[str, Any]]] = [[] for _ in range(num_buckets)]
        srv_timed: list[tuple[float, dict[str, Any]]] = []
        for pt in srv_series:
            ts = _parse_iso_ts(pt.get("timestamp"))
            if ts is None or origin_epoch is None:
                continue
            rel = max(0.0, ts - origin_epoch)
            srv_timed.append((rel, pt))
            idx = min(num_buckets - 1, max(0, int(rel / width)))
            srv_by_bucket[idx].append(pt)

        role_by_bucket: list[list[dict[str, Any]]] = [[] for _ in range(num_buckets)]
        role_timed: list[tuple[float, dict[str, Any]]] = []
        for pt in role_series:
            ts = _parse_iso_ts(pt.get("timestamp"))
            if ts is None or origin_epoch is None:
                continue
            rel = max(0.0, ts - origin_epoch)
            role_timed.append((rel, pt))
            idx = min(num_buckets - 1, max(0, int(rel / width)))
            role_by_bucket[idx].append(pt)

        max_interp_gap = max(step_seconds, width)
        for idx in range(num_buckets):
            bucket_mid = (idx + 0.5) * width
            if not srv_by_bucket[idx] and srv_timed:
                nearest_rel, nearest_pt = min(srv_timed, key=lambda item: abs(item[0] - bucket_mid))
                if abs(nearest_rel - bucket_mid) <= max_interp_gap:
                    srv_by_bucket[idx].append(nearest_pt)
            if not role_by_bucket[idx] and role_timed:
                nearest_rel, nearest_pt = min(role_timed, key=lambda item: abs(item[0] - bucket_mid))
                if abs(nearest_rel - bucket_mid) <= max_interp_gap:
                    role_by_bucket[idx].append(nearest_pt)

        stroboscopic_thresh_s = max(2.0, step_seconds / 4.0)
        engine_ctx_by_role: dict[str, dict[str, Any]] = {}
        for role in roles:
            if role in {"prefill", "decode", "worker"}:
                engine_ctx_by_role[role] = self._prepare_engine_role_timeline_ctx(
                    role=role,
                    srv_series=srv_series,
                    role_series=role_series,
                    srv_by_bucket=srv_by_bucket,
                    role_by_bucket=role_by_bucket,
                    summary=summary,
                    summary_by_role=summary_by_role,
                    derived=derived,
                    slot_items=slot_items,
                    client_buckets=client_buckets,
                    stroboscopic_thresh_s=stroboscopic_thresh_s,
                    width=width,
                    num_buckets=num_buckets,
                )

        cells: list[dict[str, Any]] = []
        for idx in range(num_buckets):
            start_s = round(idx * width, 2)
            end_s = round((idx + 1) * width, 2)
            pts = srv_by_bucket[idx]
            errs = err_by_bucket[idx]
            total_reqs_in_bucket = max(errs, total_by_bucket[idx])
            bucket_err_pct = (
                round(100.0 * errs / total_reqs_in_bucket, 2)
                if total_reqs_in_bucket > 0
                else (100.0 if errs > 0 and run_total_reqs == run_failed_reqs else 0.0)
            )
            is_error_outage = (errs >= 2) and (
                (total_reqs_in_bucket > 0 and (errs / total_reqs_in_bucket) >= 0.50)
                or (total_reqs_in_bucket == 0 and run_err_rate >= 0.50)
            )
            error_metrics = {
                "failed_requests": errs,
                "client_failed_requests": errs,
                "total_requests": total_reqs_in_bucket,
                "error_rate_pct": bucket_err_pct,
            }
            for role in roles:
                if role == "client":
                    state = "error" if is_error_outage else "healthy"
                    cells.append(
                        {
                            "bucket_index": idx,
                            "start_seconds": start_s,
                            "end_seconds": end_s,
                            "role": "client",
                            "state": state,
                            "running": None,
                            "waiting": None,
                            "running_mean": None,
                            "waiting_mean": None,
                            "running_source": None,
                            "kv_cache_pct": None,
                            "prefix_hit_pct": None,
                            "preemptions": 0,
                            **error_metrics,
                        }
                    )
                    continue
                if role == "epp":
                    running_vals = [
                        _finite(p.get("router_request_rate_rps")) or _finite(p.get("epp_inflight_requests"))
                        for p in pts
                    ]
                    valid_run = [v for v in running_vals if v is not None]
                    run_avg = round(sum(valid_run) / len(valid_run), 2) if valid_run else 0.0
                    state = "error" if is_error_outage else "healthy"
                    cells.append(
                        {
                            "bucket_index": idx,
                            "start_seconds": start_s,
                            "end_seconds": end_s,
                            "role": "epp",
                            "state": state,
                            "running": run_avg,
                            "waiting": 0.0,
                            "running_mean": run_avg,
                            "waiting_mean": 0.0,
                            "running_source": "router_metric",
                            "kv_cache_pct": None,
                            "prefix_hit_pct": None,
                            "preemptions": 0,
                            **error_metrics,
                        }
                    )
                    continue

                cell = self._build_engine_timeline_cell(
                    idx=idx,
                    start_s=start_s,
                    end_s=end_s,
                    role=role,
                    ctx=engine_ctx_by_role[role],
                    pts=pts,
                    width=width,
                    is_error_outage=is_error_outage,
                    error_metrics=error_metrics,
                )
                cells.append(cell)
        return cells

    def _prepare_engine_role_timeline_ctx(
        self,
        *,
        role: str,
        srv_series: list[dict[str, Any]],
        role_series: list[dict[str, Any]],
        srv_by_bucket: list[list[dict[str, Any]]],
        role_by_bucket: list[list[dict[str, Any]]],
        summary: dict[str, Any],
        summary_by_role: dict[str, Any],
        derived: dict[str, Any],
        slot_items: list[dict[str, Any]],
        client_buckets: list[dict[str, Any]],
        stroboscopic_thresh_s: float,
        width: float,
        num_buckets: int,
    ) -> dict[str, Any]:
        """Precompute strict role-isolated series keys, stroboscopic flags, and burst peaks."""
        is_pd_role = role in {"prefill", "decode"}
        prefix = f"{role}_" if is_pd_role else ""
        all_pts = role_series if is_pd_role else srv_series
        bucket_series = role_by_bucket if is_pd_role else srv_by_bucket
        role_summary = (
            (summary_by_role.get(role) if isinstance(summary_by_role.get(role), dict) else {})
            if is_pd_role
            else summary
        )
        keys = {
            "run": f"{prefix}running_requests",
            "wait": f"{role}_waiting_requests" if is_pd_role else "queue_depth",
            "kv_max": f"{prefix}kv_cache_usage_max_percent",
            "kv": f"{prefix}kv_cache_usage_percent",
            "hit": f"{prefix}prefix_cache_hit_percent",
            "rps": f"{prefix}request_rate_rps",
            "in_tok": f"{prefix}input_token_rate_tps",
            "out_tok": f"{prefix}output_token_rate_tps",
            "e2e_mean": f"{prefix}vllm_e2e_mean_ms",
            "e2e_p99": f"{prefix}vllm_e2e_p99_ms",
            "prefill_mean": f"{prefix}vllm_prefill_time_mean_ms",
            "decode_mean": f"{prefix}vllm_decode_time_mean_ms",
            "queue_mean": f"{prefix}vllm_queue_time_mean_ms",
        }

        def _pt_w(pt: dict[str, Any]) -> float | None:
            return _exec_duration_s(
                role,
                _finite(pt.get(keys["e2e_mean"])),
                _finite(pt.get(keys["queue_mean"])),
                _finite(pt.get(keys["prefill_mean"])),
                _finite(pt.get(keys["decode_mean"])),
            )

        g_w = _exec_duration_s(
            role,
            _summary_mean_or_scalar(role_summary, "vllm_e2e_mean_ms"),
            _summary_mean_or_scalar(role_summary, "vllm_queue_time_mean_ms"),
            _summary_mean_or_scalar(role_summary, "vllm_prefill_time_mean_ms"),
            _summary_mean_or_scalar(role_summary, "vllm_decode_time_mean_ms"),
        )
        all_w_steps = [w for p in all_pts if (w := _pt_w(p)) is not None]
        if g_w is None and all_w_steps:
            g_w = sum(all_w_steps) / len(all_w_steps)

        raw_g_p99_ms = _summary_mean_or_scalar(role_summary, "vllm_e2e_p99_ms")
        g_p99_s = raw_g_p99_ms / 1000.0 if raw_g_p99_ms is not None and raw_g_p99_ms > 0.0 else None

        g_run_vals: list[float] = []
        l_srv_vals: list[float] = []
        active_steps = 0
        zero_gauge_active_steps = 0
        for pt in all_pts:
            rv = _finite(pt.get(keys["run"]))
            rps_v = _finite(pt.get(keys["rps"]))
            in_v = _finite(pt.get(keys["in_tok"]))
            out_v = _finite(pt.get(keys["out_tok"]))
            if rv is not None:
                g_run_vals.append(rv)
            if (
                (rv is not None and rv > 0.0)
                or (rps_v is not None and rps_v > 0.0)
                or (in_v is not None and in_v > 0.0)
                or (out_v is not None and out_v > 0.0)
            ):
                active_steps += 1
                if rv is None or rv <= 0.0:
                    zero_gauge_active_steps += 1
            w_eff = _pt_w(pt)
            if w_eff is None:
                w_eff = g_w
            if rps_v is not None and w_eff is not None:
                l_srv_vals.append(max(0.0, rps_v * w_eff))

        mean_gauge = (sum(g_run_vals) / len(g_run_vals)) if g_run_vals else 0.0
        mean_l_srv = (sum(l_srv_vals) / len(l_srv_vals)) if l_srv_vals else None
        is_stroboscopic = (
            (g_w is not None and g_w < stroboscopic_thresh_s)
            or (active_steps >= 3 and (zero_gauge_active_steps / active_steps) >= 0.5)
            or (mean_l_srv is not None and mean_l_srv > 0.5 and mean_gauge < 0.5 * mean_l_srv)
        )

        w_by_bucket: list[float | None] = []
        p99_by_bucket: list[float | None] = []
        for idx in range(num_buckets):
            b_pts = bucket_series[idx]
            w_steps = [w for p in b_pts if (w := _pt_w(p)) is not None]
            w_by_bucket.append((sum(w_steps) / len(w_steps)) if w_steps else g_w)
            p99_vals = [v / 1000.0 for p in b_pts if (v := _finite(p.get(keys["e2e_p99"]))) is not None and v > 0.0]
            p99_by_bucket.append((sum(p99_vals) / len(p99_vals)) if p99_vals else g_p99_s)

        burst_peaks = [0.0] * num_buckets
        if role in {"prefill", "worker"} and is_stroboscopic and slot_items:
            offload_ok = (
                True
                if role == "worker"
                else _is_prefill_offload_ok(
                    derived=derived,
                    summary_by_role=summary_by_role,
                    role_series=role_series,
                )
            )
            if offload_ok:
                burst_peaks = _compute_server_scaled_burst_peaks(
                    role=role,
                    slot_items=slot_items,
                    client_buckets=client_buckets,
                    w_by_bucket=w_by_bucket,
                    p99_by_bucket=p99_by_bucket,
                    stroboscopic_thresh_s=stroboscopic_thresh_s,
                    width=width,
                    num_buckets=num_buckets,
                )

        return {
            "keys": keys,
            "bucket_series": bucket_series,
            "is_stroboscopic": is_stroboscopic,
            "w_by_bucket": w_by_bucket,
            "burst_peaks": burst_peaks,
            "pt_w": _pt_w,
        }

    def _build_engine_timeline_cell(
        self,
        *,
        idx: int,
        start_s: float,
        end_s: float,
        role: str,
        ctx: dict[str, Any],
        pts: list[dict[str, Any]],
        width: float,
        is_error_outage: bool,
        error_metrics: dict[str, Any],
    ) -> dict[str, Any]:
        """Build a single engine-role timeline cell with peak and counter-reconciled concurrency."""
        keys = ctx["keys"]
        series_pts = ctx["bucket_series"][idx]
        w_b = ctx["w_by_bucket"][idx]
        pt_w = ctx["pt_w"]

        v_run = [v for p in series_pts if (v := _finite(p.get(keys["run"]))) is not None]
        v_wait = [v for p in series_pts if (v := _finite(p.get(keys["wait"]))) is not None]
        v_kv = [
            v
            for p in series_pts
            if ((v := _finite(p.get(keys["kv_max"]))) is not None or (v := _finite(p.get(keys["kv"]))) is not None)
        ]
        v_hit = [v for p in series_pts if (v := _finite(p.get(keys["hit"]))) is not None]
        v_pre = [v for p in pts if (v := _finite(p.get("vllm_preemptions_per_second"))) is not None]

        rps_vals = [v for p in series_pts if (v := _finite(p.get(keys["rps"]))) is not None]
        in_tok_vals = [v for p in series_pts if (v := _finite(p.get(keys["in_tok"]))) is not None]
        out_tok_vals = [v for p in series_pts if (v := _finite(p.get(keys["out_tok"]))) is not None]

        gauge_peak = max(v_run) if v_run else 0.0
        gauge_avg = (sum(v_run) / len(v_run)) if v_run else 0.0
        wait_peak = max(v_wait) if v_wait else 0.0
        wait_avg = (sum(v_wait) / len(v_wait)) if v_wait else 0.0
        is_active = (
            (gauge_peak > 0.0)
            or any(v > 0.0 for v in rps_vals)
            or any(v > 0.0 for v in in_tok_vals)
            or any(v > 0.0 for v in out_tok_vals)
        )

        l_steps: list[float] = []
        l_q_steps: list[float] = []
        for pt in series_pts:
            rps_v = _finite(pt.get(keys["rps"]))
            if rps_v is None:
                continue
            w_eff = pt_w(pt)
            if w_eff is None:
                w_eff = w_b
            if w_eff is not None:
                l_steps.append(max(0.0, rps_v * w_eff))
            q_ms = _finite(pt.get(keys["queue_mean"]))
            if q_ms is not None:
                l_q_steps.append(max(0.0, rps_v * max(0.0, q_ms) / 1000.0))
        l_srv_avg = (sum(l_steps) / len(l_steps)) if l_steps else None
        l_q_avg = (sum(l_q_steps) / len(l_q_steps)) if l_q_steps else None

        if not is_active:
            peak_run = 0.0
            running_mean: float | None = 0.0
            running_source = "gauge"
        elif not ctx["is_stroboscopic"] and gauge_peak > 0.0:
            peak_run = round(gauge_peak, 2)
            running_mean = round(gauge_avg, 2)
            running_source = "gauge"
        else:
            counter_floor = (
                max(1.0, float(math.ceil(l_srv_avg))) if (l_srv_avg is not None and l_srv_avg > 0.0) else 1.0
            )
            burst_peak = float(ctx["burst_peaks"][idx])
            if burst_peak > max(counter_floor, gauge_peak):
                peak_run = round(burst_peak, 2)
                running_source = "burst_reconciled"
            elif counter_floor >= burst_peak and counter_floor > gauge_peak:
                peak_run = round(counter_floor, 2)
                running_source = "counter_reconciled"
            else:
                peak_run = round(gauge_peak, 2)
                running_source = "gauge"
            running_mean = (
                round(l_srv_avg, 2)
                if l_srv_avg is not None
                else (round(gauge_avg, 2) if running_source == "gauge" else None)
            )

        ceil_lq = float(math.ceil(l_q_avg)) if l_q_avg is not None else 0.0
        if l_q_avg is not None and l_q_avg >= 0.5 and wait_peak < ceil_lq:
            peak_wait = round(ceil_lq, 2)
            waiting_mean = round(l_q_avg, 2)
        else:
            peak_wait = round(wait_peak, 2)
            waiting_mean = round(wait_avg, 2)

        max_kv = round(max(v_kv), 2) if v_kv else None
        avg_hit = round(sum(v_hit) / len(v_hit), 2) if v_hit else None
        has_preempt = any(v > 0 for v in v_pre)

        if is_error_outage:
            state = "error"
        elif has_preempt:
            state = "evicting"
        elif max_kv is not None and max_kv >= 90.0:
            state = "kv_pressure"
        elif peak_wait > 0.0:
            state = "queueing"
        else:
            state = "healthy"

        return {
            "bucket_index": idx,
            "start_seconds": start_s,
            "end_seconds": end_s,
            "role": role,
            "state": state,
            "running": peak_run,
            "waiting": peak_wait,
            "running_mean": running_mean,
            "waiting_mean": waiting_mean,
            "running_source": running_source,
            "kv_cache_pct": max_kv,
            "prefix_hit_pct": avg_hit,
            "preemptions": round(sum(v_pre) * width, 2) if v_pre else 0,
            **error_metrics,
        }

    def _build_ttft_decomposition(
        self,
        *,
        stage_latency_breakdown: dict[str, Any],
        ttft_p50: float | None,
        ttft_p90: float | None,
        ttft_min: float | None = None,
        ttft_avg: float | None = None,
        ttft_p99: float | None = None,
        ttft_max: float | None = None,
        marginal_inputs: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        source = stage_latency_breakdown.get("source") or "unavailable"
        available = source in {"server_telemetry", "pd_pooled_fallback"}
        is_role_separated_pd = bool(stage_latency_breakdown.get("is_role_separated_pd"))
        pd_offload_ratio = _finite(stage_latency_breakdown.get("pd_offload_ratio"))

        def _ttft_slice(name: str) -> dict[str, Any]:
            sl = stage_latency_breakdown.get(name)
            if not isinstance(sl, dict) or not sl.get("available"):
                return {
                    "available": False,
                    "source": sl.get("source") if isinstance(sl, dict) else "unavailable",
                    "additive": False,
                    "client_ttft_ms": None,
                    "server_ttft_ms": None,
                    "epp_processing_ms": None,
                    "epp_scheduling_ms": None,
                    "epp_stage_source": None,
                    "epp_render_ms": None,
                    "epp_framing_ms": None,
                    "epp_ttft_ms": None,
                    "queue_time_ms": None,
                    "prefill_time_ms": None,
                    "prefill_api_overhead_ms": None,
                    "prefill_ipc_parse_ms": None,
                    "prefill_http_asgi_ms": None,
                    "in_cluster_routing_ms": None,
                    "kv_transfer_ms": None,
                    "decode_ttft_step_ms": None,
                    "nixl_post_ms": None,
                    "decode_queue_ms": None,
                    "decode_prefill_ms": None,
                    "gateway_overhead_ms": None,
                    "gateway_attribution_mode": None,
                    "ttft_unattributed_ms": None,
                    "ttft_stage_ms": None,
                    "ttft_skew_ms": None,
                    "server_ttft_overrun_ms": None,
                    "share_of_ttft_pct": dict.fromkeys(_STAGE_TTFT_KEYS),
                    "server_ttft_clamped": False,
                    "caveat": None,
                    "slice_note": None,
                }
            sl_src = sl.get("source") or "unavailable"
            if sl_src not in {"server_telemetry", "pd_pooled_fallback"}:
                allow_client_unattr = (
                    available and sl_src == "client_fallback" and _finite(sl.get("client_ttft_ms")) is not None
                )
                return {
                    "available": bool(allow_client_unattr),
                    "source": sl_src,
                    "additive": bool(sl.get("additive")) if allow_client_unattr else False,
                    "client_ttft_ms": sl.get("client_ttft_ms"),
                    "server_ttft_ms": None,
                    "epp_processing_ms": None,
                    "epp_scheduling_ms": None,
                    "epp_stage_source": None,
                    "epp_render_ms": None,
                    "epp_framing_ms": None,
                    "epp_ttft_ms": None,
                    "queue_time_ms": None,
                    "prefill_time_ms": None,
                    "prefill_api_overhead_ms": None,
                    "prefill_ipc_parse_ms": None,
                    "prefill_http_asgi_ms": None,
                    "in_cluster_routing_ms": None,
                    "kv_transfer_ms": None,
                    "decode_ttft_step_ms": None,
                    "nixl_post_ms": None,
                    "decode_queue_ms": None,
                    "decode_prefill_ms": None,
                    "gateway_overhead_ms": None,
                    "gateway_attribution_mode": None,
                    "ttft_unattributed_ms": sl.get("ttft_unattributed_ms"),
                    "ttft_stage_ms": sl.get("ttft_stage_ms"),
                    "ttft_skew_ms": None,
                    "server_ttft_overrun_ms": None,
                    "share_of_ttft_pct": dict.fromkeys(_STAGE_TTFT_KEYS),
                    "server_ttft_clamped": False,
                    "caveat": None,
                    "slice_note": sl.get("slice_note") if allow_client_unattr else None,
                }
            return {
                "available": True,
                "source": sl_src,
                "additive": bool(sl.get("additive")),
                "client_ttft_ms": sl.get("client_ttft_ms"),
                "server_ttft_ms": sl.get("server_ttft_ms"),
                "epp_processing_ms": sl.get("epp_processing_ms"),
                "epp_scheduling_ms": sl.get("epp_scheduling_ms"),
                "epp_stage_source": sl.get("epp_stage_source"),
                "epp_render_ms": sl.get("epp_render_ms"),
                "epp_framing_ms": sl.get("epp_framing_ms"),
                "epp_ttft_ms": sl.get("epp_ttft_ms"),
                "queue_time_ms": sl.get("queue_time_ms"),
                "prefill_time_ms": sl.get("prefill_time_ms"),
                "prefill_api_overhead_ms": sl.get("prefill_api_overhead_ms"),
                "prefill_ipc_parse_ms": sl.get("prefill_ipc_parse_ms"),
                "prefill_http_asgi_ms": sl.get("prefill_http_asgi_ms"),
                "in_cluster_routing_ms": sl.get("in_cluster_routing_ms"),
                "kv_transfer_ms": sl.get("kv_transfer_ms"),
                "decode_ttft_step_ms": sl.get("decode_ttft_step_ms"),
                "nixl_post_ms": sl.get("nixl_post_ms"),
                "decode_queue_ms": sl.get("decode_queue_ms"),
                "decode_prefill_ms": sl.get("decode_prefill_ms"),
                "gateway_overhead_ms": sl.get("gateway_overhead_ms"),
                "gateway_attribution_mode": sl.get("gateway_attribution_mode"),
                "ttft_unattributed_ms": sl.get("ttft_unattributed_ms"),
                "ttft_stage_ms": sl.get("ttft_stage_ms"),
                "ttft_skew_ms": sl.get("ttft_skew_ms"),
                "server_ttft_overrun_ms": sl.get("server_ttft_overrun_ms"),
                "share_of_ttft_pct": sl.get("share_of_ttft_pct"),
                "server_ttft_clamped": bool(sl.get("server_ttft_clamped")),
                "caveat": sl.get("caveat"),
                "slice_note": sl.get("slice_note"),
            }

        min_obj = _ttft_slice("min")
        p50_obj = _ttft_slice("p50")
        mean_obj = _ttft_slice("mean")
        p90_obj = _ttft_slice("p90")
        p99_obj = _ttft_slice("p99")
        max_obj = _ttft_slice("max")

        client_ttft_min_v = min_obj["client_ttft_ms"] if min_obj["client_ttft_ms"] is not None else ttft_min
        client_ttft_p50_v = p50_obj["client_ttft_ms"] if p50_obj["client_ttft_ms"] is not None else ttft_p50
        client_ttft_mean_v = mean_obj["client_ttft_ms"] if mean_obj["client_ttft_ms"] is not None else ttft_avg
        client_ttft_p90_v = p90_obj["client_ttft_ms"] if p90_obj["client_ttft_ms"] is not None else ttft_p90
        client_ttft_p99_v = p99_obj["client_ttft_ms"] if p99_obj["client_ttft_ms"] is not None else ttft_p99
        client_ttft_max_v = max_obj["client_ttft_ms"] if max_obj["client_ttft_ms"] is not None else ttft_max

        marginal_quantiles: list[dict[str, Any]] = []
        if available:
            m_in = marginal_inputs if isinstance(marginal_inputs, dict) else {}
            rb = stage_latency_breakdown.get("role_breakdown")
            rb_map = rb if isinstance(rb, dict) else {}
            offload_partial = bool(
                is_role_separated_pd and pd_offload_ratio is not None and 0.0 < pd_offload_ratio < 0.999
            )

            def _add_mq_row(
                row_id: str,
                label: str,
                *,
                conditional_offload: bool = False,
                min_ms: float | None = None,
                p50_ms: float | None = None,
                mean_ms: float | None = None,
                p90_ms: float | None = None,
                p99_ms: float | None = None,
                max_ms: float | None = None,
            ) -> None:
                vals = (min_ms, p50_ms, mean_ms, p90_ms, p99_ms, max_ms)
                if all(_finite(v) is None for v in vals):
                    return
                marginal_quantiles.append(
                    {
                        "id": row_id,
                        "label": label,
                        "conditional_offload": conditional_offload,
                        "min_ms": _finite(min_ms),
                        "p50_ms": _finite(p50_ms),
                        "mean_ms": _finite(mean_ms),
                        "p90_ms": _finite(p90_ms),
                        "p99_ms": _finite(p99_ms),
                        "max_ms": _finite(max_ms),
                    }
                )

            _add_mq_row(
                "client_ttft",
                "Client TTFT",
                min_ms=client_ttft_min_v,
                p50_ms=client_ttft_p50_v,
                mean_ms=client_ttft_mean_v,
                p90_ms=client_ttft_p90_v,
                p99_ms=client_ttft_p99_v,
                max_ms=client_ttft_max_v,
            )
            epp_ttft_in = m_in.get("epp_ttft") if isinstance(m_in.get("epp_ttft"), dict) else {}
            _add_mq_row(
                "epp_ttft",
                "EPP Request TTFT",
                p50_ms=_valid_epp_ttft(epp_ttft_in.get("p50")) if epp_ttft_in else p50_obj.get("epp_ttft_ms"),
                mean_ms=_valid_epp_ttft(epp_ttft_in.get("mean")) if epp_ttft_in else mean_obj.get("epp_ttft_ms"),
                p90_ms=_valid_epp_ttft(epp_ttft_in.get("p90")) if epp_ttft_in else p90_obj.get("epp_ttft_ms"),
                p99_ms=_valid_epp_ttft(epp_ttft_in.get("p99")) if epp_ttft_in else p99_obj.get("epp_ttft_ms"),
            )
            epp_proc_in = m_in.get("epp_processing") if isinstance(m_in.get("epp_processing"), dict) else {}
            has_epp_proc_mq = any(_finite(v) is not None for v in epp_proc_in.values()) or (
                mean_obj.get("epp_processing_ms") is not None
            )
            if has_epp_proc_mq:
                _add_mq_row(
                    "epp_processing",
                    "EPP Processing",
                    p50_ms=epp_proc_in.get("p50") if epp_proc_in else p50_obj.get("epp_processing_ms"),
                    mean_ms=epp_proc_in.get("mean") if epp_proc_in else mean_obj.get("epp_processing_ms"),
                    p90_ms=epp_proc_in.get("p90") if epp_proc_in else p90_obj.get("epp_processing_ms"),
                    p99_ms=epp_proc_in.get("p99") if epp_proc_in else p99_obj.get("epp_processing_ms"),
                )
            else:
                epp_in = m_in.get("epp") if isinstance(m_in.get("epp"), dict) else {}
                _add_mq_row(
                    "epp_scheduling",
                    "EPP Scheduling",
                    p50_ms=epp_in.get("p50") if epp_in else p50_obj["epp_scheduling_ms"],
                    mean_ms=epp_in.get("mean") if epp_in else mean_obj["epp_scheduling_ms"],
                    p90_ms=epp_in.get("p90") if epp_in else p90_obj["epp_scheduling_ms"],
                    p99_ms=epp_in.get("p99"),
                )
            nixl_in = m_in.get("nixl") if isinstance(m_in.get("nixl"), dict) else {}
            if is_role_separated_pd:
                p_rb = rb_map.get("prefill") if isinstance(rb_map.get("prefill"), dict) else {}
                d_rb = rb_map.get("decode") if isinstance(rb_map.get("decode"), dict) else {}
                _add_mq_row(
                    "prefill_pod_ttft",
                    "Prefill Pod TTFT",
                    conditional_offload=offload_partial,
                    p50_ms=p_rb.get("ttft_p50_ms"),
                    mean_ms=p_rb.get("ttft_mean_ms"),
                    p90_ms=p_rb.get("ttft_p90_ms"),
                    p99_ms=p_rb.get("ttft_p99_ms"),
                )
                p_http_in = m_in.get("prefill_http") if isinstance(m_in.get("prefill_http"), dict) else {}
                _add_mq_row(
                    "prefill_pod_http",
                    "Prefill Pod HTTP",
                    conditional_offload=offload_partial,
                    p50_ms=p_http_in.get("p50"),
                    mean_ms=p_http_in.get("mean"),
                    p90_ms=p_http_in.get("p90"),
                    p99_ms=p_http_in.get("p99"),
                )
                _add_mq_row(
                    "kv_transfer",
                    "KV Transfer (NIXL)",
                    conditional_offload=offload_partial,
                    p50_ms=nixl_in.get("p50"),
                    mean_ms=nixl_in.get("mean"),
                    p90_ms=nixl_in.get("p90"),
                    p99_ms=nixl_in.get("p99"),
                )
                _add_mq_row(
                    "decode_pod_ttft",
                    "Decode Pod TTFT",
                    p50_ms=d_rb.get("ttft_p50_ms"),
                    mean_ms=d_rb.get("ttft_mean_ms"),
                    p90_ms=d_rb.get("ttft_p90_ms"),
                    p99_ms=d_rb.get("ttft_p99_ms"),
                )
            elif source == "server_telemetry":
                srv_in = m_in.get("server_ttft") if isinstance(m_in.get("server_ttft"), dict) else {}
                _add_mq_row(
                    "server_ttft",
                    "Server TTFT",
                    p50_ms=srv_in.get("p50") if srv_in else p50_obj["server_ttft_ms"],
                    mean_ms=srv_in.get("mean") if srv_in else mean_obj["server_ttft_ms"],
                    p90_ms=srv_in.get("p90") if srv_in else p90_obj["server_ttft_ms"],
                    p99_ms=srv_in.get("p99"),
                )
            elif source == "pd_pooled_fallback":
                _add_mq_row(
                    "kv_transfer",
                    "KV Transfer (NIXL)",
                    p50_ms=nixl_in.get("p50"),
                    mean_ms=nixl_in.get("mean"),
                    p90_ms=nixl_in.get("p90"),
                    p99_ms=nixl_in.get("p99"),
                )

        return {
            "decomposition_version": 3,
            "available": available,
            "source": source,
            "window_alignment": stage_latency_breakdown.get("window_alignment"),
            "gateway_attribution_mode": stage_latency_breakdown.get("gateway_attribution_mode"),
            "is_role_separated_pd": is_role_separated_pd,
            "pd_offload_ratio": pd_offload_ratio,
            "primary_slice": stage_latency_breakdown.get("primary_slice"),
            "caveat": stage_latency_breakdown.get("caveat"),
            "min": min_obj,
            "p50": p50_obj,
            "mean": mean_obj,
            "p90": p90_obj,
            "p99": p99_obj,
            "max": max_obj,
            "marginal_quantiles": marginal_quantiles,
            "client_ttft_min_ms": client_ttft_min_v,
            "client_ttft_p50_ms": client_ttft_p50_v,
            "client_ttft_mean_ms": client_ttft_mean_v,
            "client_ttft_p90_ms": client_ttft_p90_v,
            "client_ttft_p99_ms": client_ttft_p99_v,
            "client_ttft_max_ms": client_ttft_max_v,
            "vllm_queue_p50_ms": p50_obj["queue_time_ms"],
            "vllm_queue_p90_ms": p90_obj["queue_time_ms"],
            "kv_transfer_p50_ms": p50_obj["kv_transfer_ms"],
            "kv_transfer_p90_ms": p90_obj["kv_transfer_ms"],
            "vllm_prefill_p50_ms": p50_obj["prefill_time_ms"],
            "vllm_prefill_p90_ms": p90_obj["prefill_time_ms"],
            "decode_ttft_step_mean_ms": mean_obj["decode_ttft_step_ms"],
            "overhead_p50_ms": p50_obj["gateway_overhead_ms"],
            "overhead_p90_ms": p90_obj["gateway_overhead_ms"],
            "ttft_unattributed_p50_ms": p50_obj["ttft_unattributed_ms"],
            "ttft_unattributed_p90_ms": p90_obj["ttft_unattributed_ms"],
            "epp_scheduler_p50_ms": p50_obj["epp_scheduling_ms"],
            "epp_scheduler_p90_ms": p90_obj["epp_scheduling_ms"],
        }

    def _build_pod_skew(
        self,
        *,
        per_pod: list[dict[str, Any]],
        topology_mode: str,
        skew_ratio: float | None,
    ) -> dict[str, Any]:
        pods = []
        for entry in per_pod:
            pod_name = entry.get("pod")
            role = entry.get("role")
            if is_client_job_pod(pod_name) or is_epp_pod(pod_name, role):
                continue
            pods.append(
                {
                    "pod": pod_name,
                    "role": role,
                    "request_rate_rps": _finite((entry.get("request_rate_rps") or {}).get("mean")),
                    "running_mean": _finite((entry.get("running_requests") or {}).get("mean")),
                    "waiting_mean": _finite((entry.get("waiting_requests") or {}).get("mean")),
                    "kv_cache_peak_pct": _finite((entry.get("kv_cache_usage_percent") or {}).get("max")),
                    "prefix_cache_hit_pct": _finite((entry.get("prefix_cache_hit_percent") or {}).get("mean")),
                }
            )
        return {
            "available": bool(pods),
            "topology_mode": topology_mode,
            "skew_ratio": round(skew_ratio, 3) if skew_ratio is not None else None,
            "pods": pods,
        }

    def _build_nixl_bandwidth(
        self,
        *,
        server_available: bool,
        summary: dict[str, Any],
        srv_series: list[dict[str, Any]],
        engine_pods: list[dict[str, Any]],
        stage_latency_breakdown: dict[str, Any],
        steady: dict[str, Any],
        full_win: dict[str, Any],
        eff_warmup: float,
        origin_epoch: float | None,
        step_seconds: float,
        duration_seconds: float,
        is_disaggregated: bool,
    ) -> dict[str, Any]:
        """Analyze NIXL KV transfer bandwidth, latency coupling, transport path, and reliability."""
        nixl_keys = (
            "nixl_transfer_bytes_per_second",
            "nixl_transfer_rate_rps",
            "nixl_transfer_latency_p50_ms",
            "nixl_transfer_latency_p90_ms",
            "nixl_transfer_latency_p95_ms",
            "nixl_transfer_latency_p99_ms",
            "nixl_transfer_latency_mean_ms",
            "nixl_failed_transfer_rate_rps",
            "nixl_failed_notification_rate_rps",
            "nixl_expired_request_rate_rps",
        )
        has_nixl_series = any(
            isinstance(pt, dict) and any(_finite(pt.get(k)) is not None for k in nixl_keys) for pt in srv_series
        )
        has_nixl_summary = any(
            (
                isinstance(summary.get(k), dict)
                and any(
                    _finite(summary[k].get(stat)) is not None
                    for stat in ("mean", "min", "max", "p50", "p90", "p95", "p99", "latest")
                )
            )
            or (not isinstance(summary.get(k), dict) and _finite(summary.get(k)) is not None)
            for k in nixl_keys
        )
        if not (server_available and (has_nixl_series or has_nixl_summary)):
            return {
                "available": False,
                "bw_unit": "Gb/s",
                "status": "unavailable",
                "severity": "info",
                "summary": {},
                "summary_full": {},
                "series": [],
                "coupling_buckets": [],
                "transport_signal": {
                    "classification": "unavailable",
                    "scope": "unavailable",
                    "nixl_mean_gbps": None,
                    "container_tx_mean_gbps": None,
                    "container_rx_mean_gbps": None,
                    "container_dir_mean_gbps": None,
                    "kernel_net_to_nixl_ratio": None,
                    "basis": "Single-direction container kernel network max(TX, RX) vs NIXL transfer bytes/s",
                },
                "per_pod": {
                    "available": False,
                    "skew_ratio": None,
                    "hotspot_pod": None,
                    "skew_scope": None,
                    "pods": [],
                    "reason": (
                        "NIXL telemetry was not collected for this run."
                        if server_available
                        else "Server Prometheus telemetry unavailable."
                    ),
                },
                "diagnosis": None,
                "recommendations": [],
            }

        def _nonneg_finite(val: Any) -> float | None:
            parsed = _finite(val)
            return max(0.0, parsed) if parsed is not None else None

        parsed_pts: list[dict[str, Any]] = []
        for idx, pt in enumerate(srv_series):
            if not isinstance(pt, dict):
                continue
            if not any(_finite(pt.get(k)) is not None for k in nixl_keys):
                continue
            ts = _parse_iso_ts(pt.get("timestamp"))
            if ts is not None and origin_epoch is not None:
                t_val = max(0.0, ts - origin_epoch)
            elif (raw_t := _finite(pt.get("t"))) is not None:
                t_val = max(0.0, raw_t)
            else:
                t_val = idx * step_seconds

            if eff_warmup <= 0.0:
                is_steady = True
            elif origin_epoch is not None and ts is not None:
                is_steady = (ts - origin_epoch) >= eff_warmup
            elif ts is None and _finite(pt.get("t")) is not None:
                is_steady = t_val >= eff_warmup
            else:
                is_steady = True

            nixl_bps = _nonneg_finite(pt.get("nixl_transfer_bytes_per_second"))
            rps = _nonneg_finite(pt.get("nixl_transfer_rate_rps"))
            lat_mean = _nonneg_finite(pt.get("nixl_transfer_latency_mean_ms"))
            lat_p50 = _nonneg_finite(pt.get("nixl_transfer_latency_p50_ms"))
            lat_p90 = _nonneg_finite(pt.get("nixl_transfer_latency_p90_ms"))
            lat_p95 = _nonneg_finite(pt.get("nixl_transfer_latency_p95_ms"))
            lat_p99 = _nonneg_finite(pt.get("nixl_transfer_latency_p99_ms"))
            tx_bps = _nonneg_finite(pt.get("network_transmit_bytes_per_second"))
            rx_bps = _nonneg_finite(pt.get("network_receive_bytes_per_second"))
            dir_bps = (
                max(v for v in (tx_bps, rx_bps) if v is not None)
                if (tx_bps is not None or rx_bps is not None)
                else None
            )
            failed_transfer_rps = _nonneg_finite(pt.get("nixl_failed_transfer_rate_rps"))
            failed_notif_rps = _nonneg_finite(pt.get("nixl_failed_notification_rate_rps"))
            expired_req_rps = _nonneg_finite(pt.get("nixl_expired_request_rate_rps"))

            eff_lat = lat_mean if lat_mean is not None else lat_p50
            eff_bw_gbps = (
                round((nixl_bps * 8.0 / 1e9) / (rps * (eff_lat / 1000.0)), 4)
                if (
                    nixl_bps is not None
                    and nixl_bps > 0.0
                    and rps is not None
                    and rps >= 0.01
                    and eff_lat is not None
                    and eff_lat >= 0.05
                )
                else None
            )
            avg_payload_mb = (
                round((nixl_bps / rps) / 1e6, 3) if (nixl_bps is not None and rps is not None and rps >= 0.01) else None
            )
            parsed_pts.append(
                {
                    "t": round(t_val, 2),
                    "is_steady": is_steady,
                    "nixl_bps": nixl_bps,
                    "rps": rps,
                    "lat_mean": lat_mean,
                    "lat_p50": lat_p50,
                    "lat_p90": lat_p90,
                    "lat_p95": lat_p95,
                    "lat_p99": lat_p99,
                    "tx_bps": tx_bps,
                    "rx_bps": rx_bps,
                    "dir_bps": dir_bps,
                    "failed_transfer_rps": failed_transfer_rps,
                    "failed_notif_rps": failed_notif_rps,
                    "expired_req_rps": expired_req_rps,
                    "agg_bw_gbps": round(nixl_bps * 8.0 / 1e9, 4) if nixl_bps is not None else None,
                    "effective_bw_gbps": eff_bw_gbps,
                    "avg_payload_mb": avg_payload_mb,
                    "container_net_dir_gbps": round(dir_bps * 8.0 / 1e9, 4) if dir_bps is not None else None,
                }
            )
        parsed_pts.sort(key=lambda item: item["t"])
        steady_pts = [p for p in parsed_pts if p["is_steady"]] or parsed_pts

        series = [
            {
                "t": p["t"],
                "agg_bw_gbps": p["agg_bw_gbps"],
                "effective_bw_gbps": p["effective_bw_gbps"],
                "avg_payload_mb": p["avg_payload_mb"],
                "transfer_rate_rps": round(p["rps"], 2) if p["rps"] is not None else None,
                "latency_mean_ms": round(p["lat_mean"], 3) if p["lat_mean"] is not None else None,
                "latency_p50_ms": round(p["lat_p50"], 3) if p["lat_p50"] is not None else None,
                "latency_p95_ms": round(p["lat_p95"], 3) if p["lat_p95"] is not None else None,
                "latency_p99_ms": round(p["lat_p99"], 3) if p["lat_p99"] is not None else None,
                "container_net_dir_gbps": p["container_net_dir_gbps"],
                "failed_transfer_rate_rps": (
                    round(p["failed_transfer_rps"], 4) if p["failed_transfer_rps"] is not None else None
                ),
                "expired_request_rate_rps": (
                    round(p["expired_req_rps"], 4) if p["expired_req_rps"] is not None else None
                ),
            }
            for p in parsed_pts
        ]

        def _build_coupling(pts: list[dict[str, Any]]) -> list[dict[str, Any]]:
            active = [
                p
                for p in pts
                if p["nixl_bps"] is not None
                and p["nixl_bps"] > 0.0
                and (p["lat_p50"] is not None or p["lat_mean"] is not None or p["lat_p99"] is not None)
            ]
            if not active:
                return []

            def _emit_bucket(b_idx: int, lo: float, hi: float, b_pts: list[dict[str, Any]]) -> dict[str, Any]:
                bw_vals = [p["nixl_bps"] * 8.0 / 1e9 for p in b_pts]
                p50_vals = [p["lat_p50"] for p in b_pts if p["lat_p50"] is not None]
                mean_vals = [p["lat_mean"] for p in b_pts if p["lat_mean"] is not None]
                p99_vals = [p["lat_p99"] for p in b_pts if p["lat_p99"] is not None]
                rps_vals = [p["rps"] for p in b_pts if p["rps"] is not None]

                eff_num = 0.0
                eff_den = 0.0
                for p in b_pts:
                    lat_v = p["lat_mean"] if p["lat_mean"] is not None else p["lat_p50"]
                    if (
                        p["nixl_bps"] > 0.0
                        and p["rps"] is not None
                        and p["rps"] >= 0.01
                        and lat_v is not None
                        and lat_v >= 0.05
                    ):
                        eff_num += p["nixl_bps"]
                        eff_den += p["rps"] * (lat_v / 1000.0)
                eff_bw = round((eff_num / eff_den) * 8.0 / 1e9, 4) if eff_den > 0.0 else None
                lo_r, hi_r = round(lo, 2), round(hi, 2)
                lbl = f"{lo_r:.2f}–{hi_r:.2f} Gb/s" if hi_r < 1.0 else f"{lo_r:.1f}–{hi_r:.1f} Gb/s"
                return {
                    "bucket_index": b_idx,
                    "label": lbl,
                    "bw_min_gbps": lo_r,
                    "bw_max_gbps": hi_r,
                    "bw_mid_gbps": round((lo + hi) / 2.0, 2),
                    "bw_mean_gbps": round(sum(bw_vals) / len(bw_vals), 3),
                    "sample_count": len(b_pts),
                    "latency_p50_ms": round(sum(p50_vals) / len(p50_vals), 3) if p50_vals else None,
                    "latency_mean_ms": round(sum(mean_vals) / len(mean_vals), 3) if mean_vals else None,
                    "latency_p99_ms": round(sum(p99_vals) / len(p99_vals), 3) if p99_vals else None,
                    "effective_bw_gbps": eff_bw,
                    "transfer_rate_rps": round(sum(rps_vals) / len(rps_vals), 2) if rps_vals else None,
                }

            bw_list = [p["nixl_bps"] * 8.0 / 1e9 for p in active]
            min_bw, max_bw = min(bw_list), max(bw_list)
            if len(active) < 4 or max_bw <= min_bw * 1.05:
                return [_emit_bucket(0, min_bw, max_bw, active)]

            num_bins = 6 if len(active) >= 12 else min(4, len(active))
            width = (max_bw - min_bw) / num_bins
            bins: list[list[dict[str, Any]]] = [[] for _ in range(num_bins)]
            for p in active:
                bw_val = p["nixl_bps"] * 8.0 / 1e9
                b_i = min(num_bins - 1, max(0, int((bw_val - min_bw) / width)))
                bins[b_i].append(p)
            out_buckets: list[dict[str, Any]] = []
            for raw_idx, b_pts in enumerate(bins):
                if not b_pts:
                    continue
                lo = min_bw + raw_idx * width
                hi = max_bw if raw_idx == num_bins - 1 else min_bw + (raw_idx + 1) * width
                out_buckets.append(_emit_bucket(len(out_buckets), lo, hi, b_pts))
            return out_buckets

        def _slope_ratio(buckets: list[dict[str, Any]]) -> float | None:
            if len(buckets) < 3:
                return None
            for lat_key in ("latency_p99_ms", "latency_p50_ms", "latency_mean_ms"):
                vals = [b[lat_key] for b in buckets if b.get(lat_key) is not None]
                if len(vals) >= 3 and vals[0] >= 0.1:
                    return round(vals[-1] / vals[0], 2)
            return None

        steady_active_lat = [
            p
            for p in steady_pts
            if p["nixl_bps"] is not None
            and p["nixl_bps"] > 0.0
            and (p["lat_p50"] is not None or p["lat_mean"] is not None or p["lat_p99"] is not None)
        ]
        coupling_buckets = _build_coupling(steady_pts if len(steady_active_lat) >= 3 else parsed_pts)
        full_coupling_buckets = _build_coupling(parsed_pts)

        eff_full_dur = (
            duration_seconds
            if duration_seconds > 0.0
            else (max(step_seconds, parsed_pts[-1]["t"] - parsed_pts[0]["t"] + step_seconds) if parsed_pts else 0.0)
        )
        eff_steady_dur = (
            max(0.0, eff_full_dur - eff_warmup) if (eff_warmup > 0.0 and eff_full_dur > eff_warmup) else eff_full_dur
        )

        slb_primary_key = stage_latency_breakdown.get("primary_slice")
        slb_primary = (
            stage_latency_breakdown.get(slb_primary_key) if slb_primary_key in {"p50", "p90", "mean"} else {}
        ) or {}
        slb_kv_share = _finite((slb_primary.get("share_of_ttft_pct") or {}).get("kv_transfer"))

        def _summarize_window(
            pts: list[dict[str, Any]],
            client_win: dict[str, Any],
            buckets: list[dict[str, Any]],
            win_dur_s: float,
            *,
            use_slb_share: bool,
        ) -> dict[str, Any]:
            bps_vals = [p["nixl_bps"] for p in pts if p["nixl_bps"] is not None]
            if bps_vals:
                gbps_vals = [b * 8.0 / 1e9 for b in bps_vals]
                agg_mean = round(sum(gbps_vals) / len(gbps_vals), 4)
                agg_p50 = round(_percentile(gbps_vals, 50.0) or 0.0, 4)
                agg_p95 = round(_percentile(gbps_vals, 95.0) or 0.0, 4)
                agg_max = round(max(gbps_vals), 4)
            elif not parsed_pts and isinstance(summary.get("nixl_transfer_bytes_per_second"), dict):
                s_bps_mean = _nonneg_finite(_stat_pick(summary, "nixl_transfer_bytes_per_second", ("mean",)))
                s_bps_p50 = _nonneg_finite(_stat_pick(summary, "nixl_transfer_bytes_per_second", ("p50", "mean")))
                s_bps_p95 = _nonneg_finite(
                    _stat_pick(summary, "nixl_transfer_bytes_per_second", ("p95", "max", "mean"))
                )
                s_bps_max = _nonneg_finite(
                    _stat_pick(summary, "nixl_transfer_bytes_per_second", ("max", "p95", "mean"))
                )
                agg_mean = round(s_bps_mean * 8.0 / 1e9, 4) if s_bps_mean is not None else None
                agg_p50 = round(s_bps_p50 * 8.0 / 1e9, 4) if s_bps_p50 is not None else None
                agg_p95 = round(s_bps_p95 * 8.0 / 1e9, 4) if s_bps_p95 is not None else None
                agg_max = round(s_bps_max * 8.0 / 1e9, 4) if s_bps_max is not None else None
            else:
                agg_mean = agg_p50 = agg_p95 = agg_max = None

            rps_vals = [p["rps"] for p in pts if p["rps"] is not None]
            if rps_vals:
                rps_mean = round(sum(rps_vals) / len(rps_vals), 2)
                rps_peak = round(max(rps_vals), 2)
            elif not parsed_pts:
                s_rps_mean = _nonneg_finite(_stat_mean(summary, "nixl_transfer_rate_rps"))
                s_rps_max = _nonneg_finite(_stat_max(summary, "nixl_transfer_rate_rps"))
                rps_mean = round(s_rps_mean, 2) if s_rps_mean is not None else None
                rps_peak = round(s_rps_max, 2) if s_rps_max is not None else rps_mean
            else:
                rps_mean = rps_peak = None

            def _lat_agg(
                pt_key: str,
                sum_key: str,
                stat_keys: tuple[str, ...],
                *,
                use_p99: bool = False,
            ) -> float | None:
                vals = [p[pt_key] for p in pts if p[pt_key] is not None]
                if vals:
                    picked = _percentile(vals, 99.0) if use_p99 else (sum(vals) / len(vals))
                    return round(picked, 3) if picked is not None else None
                if not parsed_pts:
                    s_val = _nonneg_finite(_stat_pick(summary, sum_key, stat_keys))
                    return round(s_val, 3) if s_val is not None else None
                return None

            lat_mean_ms = _lat_agg("lat_mean", "nixl_transfer_latency_mean_ms", ("mean",))
            lat_p50_ms = _lat_agg("lat_p50", "nixl_transfer_latency_p50_ms", ("mean", "p50"))
            lat_p90_ms = _lat_agg("lat_p90", "nixl_transfer_latency_p90_ms", ("mean", "p90"))
            lat_p95_ms = _lat_agg("lat_p95", "nixl_transfer_latency_p95_ms", ("mean", "p95"))
            lat_p99_ms = _lat_agg("lat_p99", "nixl_transfer_latency_p99_ms", ("p99", "max", "mean"), use_p99=True)

            active_mean_pts = [
                p
                for p in pts
                if p["nixl_bps"] is not None
                and p["nixl_bps"] > 0.0
                and p["rps"] is not None
                and p["rps"] >= 0.01
                and p["lat_mean"] is not None
                and p["lat_mean"] >= 0.05
            ]
            active_p50_pts = [
                p
                for p in pts
                if p["nixl_bps"] is not None
                and p["nixl_bps"] > 0.0
                and p["rps"] is not None
                and p["rps"] >= 0.01
                and p["lat_p50"] is not None
                and p["lat_p50"] >= 0.05
            ]
            eff_bw_p50_gbps: float | None = None
            if active_p50_pts:
                den_p50 = sum(p["rps"] * (p["lat_p50"] / 1000.0) for p in active_p50_pts)
                if den_p50 > 0.0:
                    eff_bw_p50_gbps = round((sum(p["nixl_bps"] for p in active_p50_pts) / den_p50) * 8.0 / 1e9, 4)

            if active_mean_pts:
                den_mean = sum(p["rps"] * (p["lat_mean"] / 1000.0) for p in active_mean_pts)
                eff_bw_gbps = (
                    round((sum(p["nixl_bps"] for p in active_mean_pts) / den_mean) * 8.0 / 1e9, 4)
                    if den_mean > 0.0
                    else None
                )
                eff_bw_lat_src: str | None = "mean" if eff_bw_gbps is not None else None
            elif active_p50_pts and eff_bw_p50_gbps is not None:
                eff_bw_gbps = eff_bw_p50_gbps
                eff_bw_lat_src = "p50"
            elif not parsed_pts:
                s_bps = _nonneg_finite(_stat_mean(summary, "nixl_transfer_bytes_per_second"))
                s_rps = _nonneg_finite(_stat_mean(summary, "nixl_transfer_rate_rps"))
                s_lat_mean = _nonneg_finite(_stat_mean(summary, "nixl_transfer_latency_mean_ms"))
                s_lat_p50 = _nonneg_finite(_stat_pick(summary, "nixl_transfer_latency_p50_ms", ("mean", "p50")))
                if s_bps is not None and s_bps > 0.0 and s_rps is not None and s_rps >= 0.01:
                    if s_lat_p50 is not None and s_lat_p50 >= 0.05:
                        eff_bw_p50_gbps = round((s_bps / (s_rps * (s_lat_p50 / 1000.0))) * 8.0 / 1e9, 4)
                    if s_lat_mean is not None and s_lat_mean >= 0.05:
                        eff_bw_gbps = round((s_bps / (s_rps * (s_lat_mean / 1000.0))) * 8.0 / 1e9, 4)
                        eff_bw_lat_src = "mean"
                    elif eff_bw_p50_gbps is not None:
                        eff_bw_gbps = eff_bw_p50_gbps
                        eff_bw_lat_src = "p50"
                    else:
                        eff_bw_gbps = None
                        eff_bw_lat_src = None
                else:
                    eff_bw_gbps = None
                    eff_bw_lat_src = None
            else:
                eff_bw_gbps = None
                eff_bw_lat_src = None

            conc_lat_ms = (
                lat_mean_ms
                if eff_bw_lat_src == "mean"
                else (
                    lat_p50_ms if eff_bw_lat_src == "p50" else (lat_mean_ms if lat_mean_ms is not None else lat_p50_ms)
                )
            )
            concurrent_transfers_mean = (
                round(rps_mean * (conc_lat_ms / 1000.0), 2)
                if (rps_mean is not None and conc_lat_ms is not None)
                else None
            )

            payload_pts = [p for p in pts if p["nixl_bps"] is not None and p["rps"] is not None and p["rps"] >= 0.01]
            if payload_pts:
                sum_rps = sum(p["rps"] for p in payload_pts)
                avg_payload_mb = (
                    round((sum(p["nixl_bps"] for p in payload_pts) / sum_rps) / 1e6, 3) if sum_rps > 0.0 else None
                )
            elif not parsed_pts:
                s_bps = _nonneg_finite(_stat_mean(summary, "nixl_transfer_bytes_per_second"))
                s_rps = _nonneg_finite(_stat_mean(summary, "nixl_transfer_rate_rps"))
                avg_payload_mb = (
                    round((s_bps / s_rps) / 1e6, 3)
                    if (s_bps is not None and s_rps is not None and s_rps >= 0.01)
                    else None
                )
            else:
                avg_payload_mb = None

            kv_share_pct = slb_kv_share if (use_slb_share and slb_kv_share is not None) else None
            if kv_share_pct is None:
                nixl_ref_ms = (
                    lat_p90_ms if lat_p90_ms is not None else (lat_p50_ms if lat_p50_ms is not None else lat_mean_ms)
                )
                ttft_dist = client_win.get("ttft_ms") or {}
                client_ttft_ref = _finite(ttft_dist.get("p90")) or _finite(ttft_dist.get("p50"))
                if nixl_ref_ms is not None and client_ttft_ref is not None and client_ttft_ref > 0.0:
                    kv_share_pct = round(max(0.0, min(100.0, (nixl_ref_ms / client_ttft_ref) * 100.0)), 1)

            tail_amp = (
                round(lat_p99_ms / lat_p50_ms, 2)
                if (lat_p50_ms is not None and lat_p50_ms >= 0.1 and lat_p99_ms is not None)
                else None
            )

            def _integrate_rate(pt_key: str, sum_key: str) -> tuple[float | None, float | None]:
                r_pts = [(p["t"], p[pt_key]) for p in pts if p[pt_key] is not None]
                if r_pts:
                    total = 0.0
                    for i, (ti, ri) in enumerate(r_pts):
                        dt = step_seconds if i == 0 else max(0.0, min(2.0 * step_seconds, ti - r_pts[i - 1][0]))
                        total += ri * dt
                    mean_r = sum(ri for _, ri in r_pts) / len(r_pts)
                    return round(mean_r, 4), round(total, 2)
                s_r = _nonneg_finite(_stat_mean(summary, sum_key))
                if s_r is not None:
                    return round(s_r, 4), round(s_r * max(0.0, win_dur_s), 2)
                return None, None

            fail_rps, fail_tot = _integrate_rate("failed_transfer_rps", "nixl_failed_transfer_rate_rps")
            notif_rps, notif_tot = _integrate_rate("failed_notif_rps", "nixl_failed_notification_rate_rps")
            exp_rps, exp_tot = _integrate_rate("expired_req_rps", "nixl_expired_request_rate_rps")

            succ_rate_pct = (
                round(100.0 * rps_mean / (rps_mean + fail_rps), 2)
                if (rps_mean is not None and fail_rps is not None and (rps_mean + fail_rps) > 0.0)
                else None
            )
            active_count = sum(
                1
                for p in pts
                if p["nixl_bps"] is not None and p["nixl_bps"] > 0.0 and p["rps"] is not None and p["rps"] >= 0.01
            )

            return {
                "agg_bw_mean_gbps": agg_mean,
                "agg_bw_p50_gbps": agg_p50,
                "agg_bw_p95_gbps": agg_p95,
                "agg_bw_max_gbps": agg_max,
                "effective_bw_gbps": eff_bw_gbps,
                "effective_bw_p50_gbps": eff_bw_p50_gbps,
                "effective_bw_latency_source": eff_bw_lat_src,
                "concurrent_transfers_mean": concurrent_transfers_mean,
                "avg_payload_mb": avg_payload_mb,
                "transfer_rate_mean_rps": rps_mean,
                "transfer_rate_peak_rps": rps_peak,
                "latency_mean_ms": lat_mean_ms,
                "latency_p50_ms": lat_p50_ms,
                "latency_p90_ms": lat_p90_ms,
                "latency_p95_ms": lat_p95_ms,
                "latency_p99_ms": lat_p99_ms,
                "kv_transfer_share_ttft_pct": kv_share_pct,
                "tail_amplification": tail_amp,
                "bw_latency_slope_ratio": _slope_ratio(buckets),
                "failed_transfer_rate_mean_rps": fail_rps,
                "failed_transfers_total": fail_tot,
                "failed_notification_rate_mean_rps": notif_rps,
                "failed_notifications_total": notif_tot,
                "expired_request_rate_mean_rps": exp_rps,
                "expired_requests_total": exp_tot,
                "transfer_success_rate_pct": succ_rate_pct,
                "active_sample_count": active_count,
            }

        nixl_summary = _summarize_window(steady_pts, steady, coupling_buckets, eff_steady_dur, use_slb_share=True)
        nixl_summary_full = _summarize_window(
            parsed_pts, full_win, full_coupling_buckets, eff_full_dur, use_slb_share=False
        )

        # Transport signal: prefer engine-pod-scoped kernel network max(TX, RX), fallback to namespace aggregate
        pod_tx_vals = [
            v
            for p in engine_pods
            if (v := _nonneg_finite((p.get("network_transmit_bytes_per_second") or {}).get("mean"))) is not None
        ]
        pod_rx_vals = [
            v
            for p in engine_pods
            if (v := _nonneg_finite((p.get("network_receive_bytes_per_second") or {}).get("mean"))) is not None
        ]

        active_nixl_steady = [p for p in steady_pts if p["nixl_bps"] is not None and p["nixl_bps"] >= 1e6]
        active_nixl_all = active_nixl_steady or [
            p for p in parsed_pts if p["nixl_bps"] is not None and p["nixl_bps"] >= 1e6
        ]

        if pod_tx_vals or pod_rx_vals:
            transport_scope = "engine_pods"
            c_tx_bps = sum(pod_tx_vals) if pod_tx_vals else None
            c_rx_bps = sum(pod_rx_vals) if pod_rx_vals else None
            dir_cands = [v for v in (c_tx_bps, c_rx_bps) if v is not None]
            c_dir_bps = max(dir_cands) if dir_cands else None
            if active_nixl_all:
                nixl_mean_bps: float | None = sum(p["nixl_bps"] for p in active_nixl_all) / len(active_nixl_all)
            elif nixl_summary["agg_bw_mean_gbps"] is not None:
                nixl_mean_bps = nixl_summary["agg_bw_mean_gbps"] * 1e9 / 8.0
            else:
                nixl_mean_bps = None
        else:
            transport_scope = "namespace_aggregate"
            matched_net_pts = [p for p in active_nixl_all if p["dir_bps"] is not None]
            if matched_net_pts:
                nixl_mean_bps = sum(p["nixl_bps"] for p in matched_net_pts) / len(matched_net_pts)
                tx_m = [p["tx_bps"] for p in matched_net_pts if p["tx_bps"] is not None]
                rx_m = [p["rx_bps"] for p in matched_net_pts if p["rx_bps"] is not None]
                c_tx_bps = sum(tx_m) / len(tx_m) if tx_m else None
                c_rx_bps = sum(rx_m) / len(rx_m) if rx_m else None
                c_dir_bps = sum(p["dir_bps"] for p in matched_net_pts) / len(matched_net_pts)
            else:
                c_tx_bps = _nonneg_finite(_stat_mean(summary, "network_transmit_bytes_per_second"))
                c_rx_bps = _nonneg_finite(_stat_mean(summary, "network_receive_bytes_per_second"))
                dir_cands = [v for v in (c_tx_bps, c_rx_bps) if v is not None]
                c_dir_bps = max(dir_cands) if dir_cands else None
                if active_nixl_all:
                    nixl_mean_bps = sum(p["nixl_bps"] for p in active_nixl_all) / len(active_nixl_all)
                elif nixl_summary["agg_bw_mean_gbps"] is not None:
                    nixl_mean_bps = nixl_summary["agg_bw_mean_gbps"] * 1e9 / 8.0
                else:
                    nixl_mean_bps = None

        eff_bw_val = nixl_summary["effective_bw_gbps"]
        avg_payload_val = nixl_summary["avg_payload_mb"]
        lat_mean_val = nixl_summary["latency_mean_ms"]

        if nixl_mean_bps is None or c_dir_bps is None or nixl_mean_bps < 1e6:
            transport_class = "unavailable"
            net_ratio: float | None = None
            if c_dir_bps is None:
                transport_scope = "unavailable"
        else:
            net_ratio = c_dir_bps / nixl_mean_bps
            if nixl_mean_bps >= 50e6 and net_ratio < 0.35:
                transport_class = "kernel_bypass_confirmed"
            elif (
                nixl_mean_bps >= 50e6
                and net_ratio >= 0.80
                and eff_bw_val is not None
                and eff_bw_val < 20.0
                and (
                    avg_payload_val is None
                    or avg_payload_val >= 8.0
                    or (lat_mean_val is not None and lat_mean_val >= 10.0)
                )
            ):
                transport_class = "tcp_fallback_suspected"
            else:
                transport_class = "inconclusive"

        transport_signal = {
            "classification": transport_class,
            "scope": transport_scope,
            "nixl_mean_gbps": round(nixl_mean_bps * 8.0 / 1e9, 4) if nixl_mean_bps is not None else None,
            "container_tx_mean_gbps": round(c_tx_bps * 8.0 / 1e9, 4) if c_tx_bps is not None else None,
            "container_rx_mean_gbps": round(c_rx_bps * 8.0 / 1e9, 4) if c_rx_bps is not None else None,
            "container_dir_mean_gbps": round(c_dir_bps * 8.0 / 1e9, 4) if c_dir_bps is not None else None,
            "kernel_net_to_nixl_ratio": round(net_ratio, 3) if net_ratio is not None else None,
            "basis": (
                "Single-direction engine-pod container kernel network max(TX, RX) vs NIXL transfer bytes/s"
                if transport_scope == "engine_pods"
                else "Single-direction container kernel network max(TX, RX) vs NIXL transfer bytes/s"
            ),
        }

        # Per-pod NIXL bandwidth & skew
        pod_rows: list[dict[str, Any]] = []
        for pod in engine_pods:
            bps_stat = pod.get("nixl_transfer_bytes_per_second")
            if not isinstance(bps_stat, dict):
                continue
            p_mean_bps = _nonneg_finite(bps_stat.get("mean"))
            p_peak_bps = _nonneg_finite(bps_stat.get("max"))
            if p_mean_bps is None and p_peak_bps is None:
                continue
            p_mean_gbps = round((p_mean_bps or 0.0) * 8.0 / 1e9, 4)
            p_peak_gbps = round((p_peak_bps if p_peak_bps is not None else (p_mean_bps or 0.0)) * 8.0 / 1e9, 4)
            p_rps = _nonneg_finite((pod.get("nixl_transfer_rate_rps") or {}).get("mean"))
            p_lat = _nonneg_finite((pod.get("nixl_transfer_latency_mean_ms") or {}).get("mean"))
            p_fail = _nonneg_finite((pod.get("nixl_failed_transfer_rate_rps") or {}).get("mean"))
            p_exp = _nonneg_finite((pod.get("nixl_expired_request_rate_rps") or {}).get("mean"))
            pod_rows.append(
                {
                    "pod": pod.get("pod"),
                    "role": _pod_role(pod) or None,
                    "node": pod.get("node"),
                    "mean_gbps": p_mean_gbps,
                    "peak_gbps": p_peak_gbps,
                    "transfer_rate_rps": round(p_rps, 2) if p_rps is not None else None,
                    "latency_mean_ms": round(p_lat, 3) if p_lat is not None else None,
                    "failed_transfer_rate_rps": round(p_fail, 4) if p_fail is not None else None,
                    "expired_request_rate_rps": round(p_exp, 4) if p_exp is not None else None,
                }
            )

        if not pod_rows:
            per_pod_nixl: dict[str, Any] = {
                "available": False,
                "skew_ratio": None,
                "hotspot_pod": None,
                "skew_scope": None,
                "pods": [],
                "reason": "Per-pod NIXL metrics were not collected for this run.",
            }
            per_pod_max_peak_gbps: float | None = None
        else:
            pod_rows.sort(key=lambda r: (-r["mean_gbps"], -r["peak_gbps"], str(r["pod"] or "")))
            total_pod_mean = sum(r["mean_gbps"] for r in pod_rows)
            for row in pod_rows:
                row["share_pct"] = round(row["mean_gbps"] / total_pod_mean * 100.0, 1) if total_pod_mean > 0.0 else 0.0
            active_pods = [r for r in pod_rows if r["mean_gbps"] > 0.0]
            hotspot_pod = active_pods[0]["pod"] if active_pods else None

            role_groups = {
                role_name: [r for r in active_pods if r["role"] == role_name] for role_name in ("decode", "prefill")
            }
            eligible_roles = [(rn, grp) for rn, grp in role_groups.items() if len(grp) >= 2]
            if eligible_roles:
                chosen_role, chosen_grp = max(
                    eligible_roles,
                    key=lambda item: (sum(r["mean_gbps"] for r in item[1]), 1 if item[0] == "decode" else 0),
                )
                skew_scope: str | None = chosen_role
                means = [r["mean_gbps"] for r in chosen_grp]
                skew_ratio: float | None = round(max(means) / min(means), 2)
            elif len(active_pods) >= 2:
                skew_scope = "all"
                means = [r["mean_gbps"] for r in active_pods]
                skew_ratio = round(max(means) / min(means), 2)
            else:
                skew_scope = None
                skew_ratio = None

            per_pod_max_peak_gbps = max((r["peak_gbps"] for r in pod_rows), default=None)
            per_pod_nixl = {
                "available": True,
                "skew_ratio": skew_ratio,
                "hotspot_pod": hotspot_pod,
                "skew_scope": skew_scope,
                "pods": pod_rows,
                "reason": None,
            }

        # Deterministic 5-status classification
        fail_tot_v = nixl_summary["failed_transfers_total"]
        notif_tot_v = nixl_summary["failed_notifications_total"]
        exp_tot_v = nixl_summary["expired_requests_total"]
        fail_rps_v = nixl_summary["failed_transfer_rate_mean_rps"]
        notif_rps_v = nixl_summary["failed_notification_rate_mean_rps"]
        exp_rps_v = nixl_summary["expired_request_rate_mean_rps"]

        kv_share_v = nixl_summary["kv_transfer_share_ttft_pct"]
        lat_p99_v = nixl_summary["latency_p99_ms"]
        agg_max_v = nixl_summary["agg_bw_max_gbps"]
        rps_mean_v = nixl_summary["transfer_rate_mean_rps"]

        has_backpressure = (
            (fail_tot_v is not None and fail_tot_v > 1e-6)
            or (notif_tot_v is not None and notif_tot_v > 1e-6)
            or (exp_tot_v is not None and exp_tot_v > 1e-6)
            or (fail_rps_v is not None and fail_rps_v > 0.0)
            or (notif_rps_v is not None and notif_rps_v > 0.0)
            or (exp_rps_v is not None and exp_rps_v > 0.0)
        )
        is_saturated, eff_bw_retention_ratio = _is_nixl_bandwidth_saturated(
            summary=nixl_summary,
            coupling_buckets=coupling_buckets,
            per_pod=per_pod_nixl,
            has_series=bool(series),
        )
        is_slow_path = (
            (eff_bw_val is not None and eff_bw_val < 16.0)
            and (
                (lat_mean_val is not None and lat_mean_val >= 10.0)
                or (lat_p99_v is not None and lat_p99_v >= 25.0)
                or (kv_share_v is not None and kv_share_v >= 10.0)
            )
            and transport_class != "kernel_bypass_confirmed"
            and not (per_pod_nixl["available"] and per_pod_max_peak_gbps is not None and per_pod_max_peak_gbps >= 32.0)
            and not (
                not per_pod_nixl["available"]
                and transport_class != "tcp_fallback_suspected"
                and agg_max_v is not None
                and agg_max_v >= 40.0
            )
        )
        is_underutilized = (agg_max_v is None or agg_max_v < 0.4) or (rps_mean_v is not None and rps_mean_v < 0.1)

        if has_backpressure:
            status = "backpressure_or_errors"
            severity = (
                "critical"
                if (
                    (fail_tot_v is not None and fail_tot_v >= 1.0)
                    or (notif_tot_v is not None and notif_tot_v >= 1.0)
                    or (exp_tot_v is not None and exp_tot_v >= 5.0)
                    or (exp_rps_v is not None and exp_rps_v >= 0.1)
                )
                else "warning"
            )
        elif is_saturated:
            status = "bandwidth_saturated"
            severity = (
                "critical"
                if ((kv_share_v is not None and kv_share_v >= 35.0) or (lat_p99_v is not None and lat_p99_v >= 150.0))
                else "warning"
            )
        elif is_slow_path:
            status = "slow_path_suspected"
            severity = "critical" if (kv_share_v is not None and kv_share_v >= 35.0) else "warning"
        elif is_underutilized:
            status = "underutilized"
            severity = "info"
        else:
            status = "healthy"
            severity = "info"

        diagnosis, recommendations = self._build_nixl_narrative(
            status=status,
            summary=nixl_summary,
            transport_signal=transport_signal,
            per_pod=per_pod_nixl,
            is_disaggregated=is_disaggregated,
            eff_bw_retention_ratio=eff_bw_retention_ratio,
        )

        return {
            "available": True,
            "bw_unit": "Gb/s",
            "status": status,
            "severity": severity,
            "summary": nixl_summary,
            "summary_full": nixl_summary_full,
            "series": series,
            "coupling_buckets": coupling_buckets,
            "transport_signal": transport_signal,
            "per_pod": per_pod_nixl,
            "diagnosis": diagnosis,
            "recommendations": recommendations,
        }

    @staticmethod
    def _build_nixl_narrative(
        *,
        status: str,
        summary: dict[str, Any],
        transport_signal: dict[str, Any],
        per_pod: dict[str, Any],
        is_disaggregated: bool,
        eff_bw_retention_ratio: float | None = None,
    ) -> tuple[str, list[str]]:
        """Build vendor-neutral NIXL diagnosis and engineering recommendations."""
        agg_mean = summary.get("agg_bw_mean_gbps")
        agg_max = summary.get("agg_bw_max_gbps")
        eff_bw = summary.get("effective_bw_gbps")
        lat_mean = summary.get("latency_mean_ms")
        lat_p99 = summary.get("latency_p99_ms")
        kv_share = summary.get("kv_transfer_share_ttft_pct")
        tail_amp = summary.get("tail_amplification")
        slope = summary.get("bw_latency_slope_ratio")
        rps_mean = summary.get("transfer_rate_mean_rps")
        fail_tot = summary.get("failed_transfers_total")
        notif_tot = summary.get("failed_notifications_total")
        exp_tot = summary.get("expired_requests_total")
        t_class = transport_signal.get("classification")
        net_ratio = transport_signal.get("kernel_net_to_nixl_ratio")
        skew_ratio = per_pod.get("skew_ratio")
        hotspot_pod = per_pod.get("hotspot_pod")

        recommendations: list[str] = []
        if status == "backpressure_or_errors":
            parts: list[str] = []
            if fail_tot is not None and fail_tot > 1e-6:
                parts.append(f"{fail_tot:.1f} failed transfers")
            if notif_tot is not None and notif_tot > 1e-6:
                parts.append(f"{notif_tot:.1f} failed notifications")
            if exp_tot is not None and exp_tot > 1e-6:
                parts.append(f"{exp_tot:.1f} expired KV requests")
            issue_str = ", ".join(parts) if parts else "NIXL transfer errors or KV expirations"
            diagnosis = f"NIXL interconnect recorded {issue_str} during the profiling window."
            if eff_bw is not None and lat_p99 is not None:
                diagnosis += (
                    f" Effective single-transfer bandwidth averaged {eff_bw:.2f} Gb/s"
                    f" with P99 latency at {lat_p99:.1f} ms."
                )
            recommendations.append(
                "Increase KV buffer TTL / buffer capacity and review Decode/Prefill replica scaling "
                "(P:D ratio) so queued KV blocks do not expire before handoff."
            )
            recommendations.append(
                "Verify NIXL/UCX transport health (UCX_NET_DEVICES, RDMA/RoCE/InfiniBand link stability) "
                "and inspect pod logs for transfer or notification errors."
            )
        elif status == "bandwidth_saturated":
            details: list[str] = []
            if lat_p99 is not None:
                details.append(f"P99 transfer latency reached {lat_p99:.1f} ms")
            if tail_amp is not None:
                details.append(f"{tail_amp:.2f}x P99/P50 tail amplification")
            if slope is not None:
                details.append(f"{slope:.2f}x bandwidth-latency slope")
            if eff_bw_retention_ratio is not None and eff_bw_retention_ratio <= 0.85:
                details.append(f"effective BW dropped {(1.0 - eff_bw_retention_ratio) * 100:.0f}% under load")
            if kv_share is not None:
                details.append(f"{kv_share:.1f}% of TTFT")
            bw_note = (
                f" at {agg_mean:.2f} Gb/s mean ({agg_max:.2f} Gb/s peak)"
                if (agg_mean is not None and agg_max is not None)
                else ""
            )
            diagnosis = f"NIXL KV transfer bandwidth saturated{bw_note}: {', '.join(details)}."
            if t_class == "tcp_fallback_suspected":
                ratio_note = f" (kernel network ratio {net_ratio:.2f}x)" if net_ratio is not None else ""
                diagnosis += (
                    f" Container kernel network traffic tracks NIXL volume{ratio_note},"
                    " suggesting TCP fallback rather than kernel-bypass RDMA."
                )
                recommendations.append(
                    "Verify kernel-bypass RDMA / UCX configuration (UCX_NET_DEVICES, RoCE/InfiniBand verbs, "
                    "direct accelerator-to-NIC RDMA) to eliminate kernel TCP socket overhead."
                )
            recommendations.append(
                "Scale Decode/Prefill replicas or rebalance the P:D ratio and co-locate P/D pairs "
                "on high-speed interconnect fabric or shared memory / IPC domains."
            )
            recommendations.append(
                "Improve prefix cache hit rate on Decode pods to reduce redundant KV payload "
                "volume transferred across the interconnect."
            )
        elif status == "slow_path_suspected":
            bw_str = f"{eff_bw:.2f} Gb/s" if eff_bw is not None else "low"
            lat_parts: list[str] = []
            if lat_mean is not None:
                lat_parts.append(f"mean latency {lat_mean:.1f} ms")
            if kv_share is not None:
                lat_parts.append(f"{kv_share:.1f}% of TTFT")
            lat_suffix = f" ({', '.join(lat_parts)})" if lat_parts else ""
            diagnosis = (
                f"Effective single-transfer NIXL bandwidth stayed at {bw_str}{lat_suffix}, "
                "indicating a slow transport path."
            )
            if t_class == "tcp_fallback_suspected":
                ratio_note = f" (kernel network ratio {net_ratio:.2f}x)" if net_ratio is not None else ""
                diagnosis += (
                    f" Container kernel network traffic matches NIXL throughput{ratio_note}, "
                    "consistent with TCP socket fallback."
                )
            recommendations.append(
                "Confirm NIXL/UCX transport is using kernel-bypass RDMA (UCX_NET_DEVICES, "
                "RoCE/InfiniBand, direct accelerator-to-NIC RDMA) rather than kernel TCP."
            )
            recommendations.append(
                "Check MTU/congestion settings and co-locate Prefill and Decode replicas "
                "on shared memory / IPC or high-speed interconnect fabric."
            )
        elif status == "underutilized":
            peak_str = f"{agg_max:.3f} Gb/s" if agg_max is not None else "N/A"
            rps_str = f"{rps_mean:.2f} xfer/s" if rps_mean is not None else "N/A"
            diagnosis = f"NIXL KV transfer activity was minimal (peak {peak_str}, mean {rps_str})."
            if not is_disaggregated:
                diagnosis += " Aggregated topology does not rely on cross-pod KV transfers."
            recommendations.append(
                "No interconnect tuning required; verify disaggregated P/D routing and NIXL "
                "metrics if higher KV transfer volume was expected."
            )
        else:
            bw_str = f"{agg_mean:.2f} Gb/s mean" if agg_mean is not None else "healthy throughput"
            eff_str = f", {eff_bw:.2f} Gb/s effective" if eff_bw is not None else ""
            is_payload_variance_tail = (lat_p99 is not None and lat_p99 >= 50.0) or (
                lat_p99 is not None and lat_p99 >= 25.0 and tail_amp is not None and tail_amp >= 2.5
            )
            if is_payload_variance_tail:
                peak_str = f", {agg_max:.2f} Gb/s peak" if agg_max is not None else ""
                p99_str = f"P99 {lat_p99:.1f} ms" if lat_p99 is not None else "elevated P99"
                tail_str = f", {tail_amp:.2f}x P99/P50" if tail_amp is not None else ""
                diagnosis = (
                    f"NIXL KV transfer bandwidth operated cleanly ({bw_str}{peak_str}{eff_str}) "
                    f"without interconnect saturation. Elevated tail transfer latency ({p99_str}{tail_str}) "
                    "reflects variable KV payload sizes across prompt lengths rather than link contention."
                )
            else:
                diagnosis = (
                    f"NIXL KV transfer bandwidth operated cleanly ({bw_str}{eff_str}) "
                    "with no error backpressure or tail-latency saturation."
                )
            if t_class == "kernel_bypass_confirmed":
                diagnosis += " Kernel-bypass RDMA transport is confirmed by low container TCP network ratio."
            recommendations.append(
                "Interconnect headroom is healthy; monitor NIXL P99 latency and effective "
                "bandwidth as concurrency or P:D ratio increases."
            )
            if is_payload_variance_tail:
                recommendations.append(
                    "To reduce P99 transfer duration on long-context requests, improve Decode "
                    "prefix cache hit rate so fewer KV blocks require cross-pod transfer."
                )

        if skew_ratio is not None and skew_ratio >= 2.0 and hotspot_pod:
            recommendations.append(
                f"Per-pod NIXL traffic is skewed {skew_ratio:.2f}x toward {hotspot_pod}; "
                "inspect EPP routing balance and P:D replica placement."
            )
        return diagnosis, recommendations


def analyze_forensics(
    task: SimulationTask,
    *,
    client_series: dict[str, Any],
    server_telemetry: dict[str, Any] | None = None,
    sessions_summary: dict[str, Any] | None = None,
    warmup_seconds: float | None = None,
    partial: bool = False,
    legacy: bool = False,
) -> dict[str, Any]:
    """Run deterministic bottleneck analysis and return the ``forensics.json`` payload.

    Model Services that route to several InferencePools are analyzed once per pool on the
    pool's own telemetry; see :func:`_apply_pool_attribution` for the service-level result.
    """
    result = ForensicsAnalyzer().analyze(
        task,
        client_series=client_series,
        server_telemetry=server_telemetry,
        sessions_summary=sessions_summary,
        warmup_seconds=warmup_seconds,
        partial=partial,
        legacy=legacy,
    )
    if result.get("telemetry_scope") == "client_only":
        return result
    views = resolve_pool_views(sanitize_server_telemetry(server_telemetry))
    if len(views) < 2:
        return result
    pool_results: list[tuple[dict[str, Any], dict[str, Any]]] = []
    for view in views:
        meta = dict(view.get("pool") or {})
        try:
            pool_result = ForensicsAnalyzer().analyze(
                task,
                client_series=client_series,
                server_telemetry=view,
                sessions_summary=sessions_summary,
                warmup_seconds=warmup_seconds,
                partial=partial,
                legacy=legacy,
                pool_scope=True,
            )
        except Exception:
            logger.warning("Per-pool forensics failed for task %s pool %s", task.id, meta.get("id"), exc_info=True)
            continue
        pool_results.append((meta, pool_result))
    if len(pool_results) < 2:
        return result
    return _apply_pool_attribution(result, pool_results)


_POOL_SEVERITY_WEIGHT: dict[str, float] = {"critical": 3.0, "warning": 2.0, "info": 1.0, "healthy": 0.0}
_POOL_RESULT_KEYS = (
    "verdict",
    "findings",
    "stage_latency_breakdown",
    "ttft_decomposition",
    "routing_vs_cache",
    "pod_skew",
    "timeline_buckets",
    "nixl_bandwidth",
    "rules_evaluated",
)
_POOL_INFERRED_CAVEAT = (
    "This artifact recorded EPP (router) metrics only as a Model Service aggregate, so this pool's "
    "breakdown covers its engine stages only and omits EPP processing and the in-cluster routing residual."
)


def _pool_ref(meta: dict[str, Any]) -> dict[str, Any]:
    return {k: meta.get(k) for k in ("id", "name", "namespace", "topology_mode", "request_share_pct")}


def _apply_pool_attribution(
    result: dict[str, Any],
    pool_results: list[tuple[dict[str, Any], dict[str, Any]]],
) -> dict[str, Any]:
    """Attach per-pool analyses and a service summary that names the bottleneck pool.

    The bottleneck is ranked by verdict severity weighted by the pool's request share, then by
    its share-weighted mean stage latency. Top-level diagnosis fields (verdict, findings and
    stage/TTFT breakdowns) are replaced by the bottleneck pool's, tagged with ``pool``, because
    the merged analysis would subtract one pool's stages from another pool's EPP latency.
    Client windows, timeline buckets, pod skew and NIXL views stay service-level.
    """
    n_pools = len(pool_results)
    entries: list[dict[str, Any]] = []
    pools_out: list[dict[str, Any]] = []
    for meta, pr in pool_results:
        verdict = pr.get("verdict") if isinstance(pr.get("verdict"), dict) else {}
        slb = pr.get("stage_latency_breakdown") if isinstance(pr.get("stage_latency_breakdown"), dict) else {}
        mean_sl = slb.get("mean") if isinstance(slb.get("mean"), dict) else {}
        share = _finite(meta.get("request_share_pct"))
        weight = share / 100.0 if share is not None else 1.0 / n_pools
        severity = str(verdict.get("severity") or "healthy").lower()
        latency = _finite(mean_sl.get("total_stage_ms")) or _finite(mean_sl.get("ttft_stage_ms"))
        entries.append(
            {
                **_pool_ref(meta),
                "display_name": meta.get("display_name"),
                "execution_id": meta.get("execution_id"),
                "attribution": meta.get("attribution"),
                "request_rate_rps": meta.get("request_rate_rps"),
                "request_share_source": meta.get("request_share_source"),
                "verdict_code": verdict.get("code"),
                "verdict_label": verdict.get("label"),
                "severity": severity,
                "role": verdict.get("role"),
                "dominant_ttft_stage": slb.get("dominant_ttft_stage"),
                "dominant_e2e_stage": slb.get("dominant_e2e_stage"),
                "epp_ttft_mean_ms": _finite(mean_sl.get("epp_ttft_ms")),
                "ttft_stage_mean_ms": _finite(mean_sl.get("ttft_stage_ms")),
                "total_stage_mean_ms": _finite(mean_sl.get("total_stage_ms")),
                "in_cluster_routing_mean_ms": _finite(mean_sl.get("in_cluster_routing_ms")),
                "impact_score": round(_POOL_SEVERITY_WEIGHT.get(severity, 1.0) * weight, 4),
                "weighted_latency_ms": round(latency * weight, 3) if latency is not None else None,
            }
        )
        pool_out: dict[str, Any] = {"pool": dict(meta)}
        for key in _POOL_RESULT_KEYS:
            pool_out[key] = pr.get(key)
        if meta.get("attribution") == "namespace_inferred":
            pool_out["caveat"] = _POOL_INFERRED_CAVEAT
        pools_out.append(pool_out)

    ranking = sorted(
        range(n_pools),
        key=lambda i: (-entries[i]["impact_score"], -(entries[i]["weighted_latency_ms"] or 0.0), i),
    )
    b_idx = ranking[0]
    b_meta, b_result = pool_results[b_idx]
    b_entry = entries[b_idx]
    b_name = b_entry.get("name") or b_entry.get("id") or "pool"
    b_share = b_entry.get("request_share_pct")
    share_txt = f" ({b_share:.0f}% of requests)" if isinstance(b_share, (int, float)) else ""
    reason = (
        f"Pool {b_name}{share_txt} ranks first by verdict severity weighted by request share "
        f"({b_entry.get('verdict_label') or b_entry.get('verdict_code') or 'Healthy'})."
    )

    client_ttft_mean = _finite(
        ((result.get("ttft_decomposition") or {}).get("client_ttft_mean_ms"))
        if isinstance(result.get("ttft_decomposition"), dict)
        else None
    )
    epp_pairs = [
        (e["epp_ttft_mean_ms"], _finite(e.get("request_share_pct")))
        for e in entries
        if e.get("epp_ttft_mean_ms") is not None
    ]
    weighted_epp: float | None = None
    if len(epp_pairs) == n_pools and all(w is not None for _, w in epp_pairs):
        total_w = sum(float(w) for _, w in epp_pairs if w is not None)
        if total_w > 0.0:
            weighted_epp = round(sum(v * float(w) for v, w in epp_pairs if w is not None) / total_w, 3)
    attributions = {e.get("attribution") for e in entries}
    service_summary = {
        "scope": "model_service",
        "pool_count": n_pools,
        "attribution": attributions.pop() if len(attributions) == 1 else "mixed",
        "bottleneck_pool_id": b_entry.get("id"),
        "bottleneck_pool_name": b_name,
        "ranking": [entries[i].get("id") for i in ranking],
        "reason": reason,
        "pools": entries,
        "client_ttft_mean_ms": client_ttft_mean,
        "traffic_weighted_epp_ttft_mean_ms": weighted_epp,
        "client_to_epp_gap_ms": (
            round(client_ttft_mean - weighted_epp, 3)
            if (client_ttft_mean is not None and weighted_epp is not None)
            else None
        ),
    }

    out = dict(result)
    b_ref = _pool_ref(b_meta)
    b_verdict = dict(b_result.get("verdict") or {})
    if b_verdict.get("reason"):
        b_verdict["reason"] = f"Pool {b_name}{share_txt}: {b_verdict['reason']}"
    b_verdict["pool"] = b_ref
    out["verdict"] = b_verdict
    for key in ("stage_latency_breakdown", "ttft_decomposition", "routing_vs_cache"):
        val = b_result.get(key)
        out[key] = {**val, "pool": b_ref} if isinstance(val, dict) else val
    out["rules_evaluated"] = b_result.get("rules_evaluated")

    # Findings identical in every pool come from service-wide client data; keep them once untagged.
    def _finding_key(item: dict[str, Any]) -> tuple[str, str]:
        return (str(item.get("code") or ""), str(item.get("description") or ""))

    per_pool_keys = [
        {_finding_key(f) for f in (pr.get("findings") or ()) if isinstance(f, dict)} for _, pr in pool_results
    ]
    shared_keys = set.intersection(*per_pool_keys) if per_pool_keys else set()
    merged_findings: list[dict[str, Any]] = []
    emitted_shared: set[tuple[str, str]] = set()
    for idx in ranking:
        meta, pr = pool_results[idx]
        for item in pr.get("findings") or ():
            if not isinstance(item, dict):
                continue
            key = _finding_key(item)
            if key in shared_keys:
                if key in emitted_shared:
                    continue
                emitted_shared.add(key)
                merged_findings.append(dict(item))
            else:
                merged_findings.append({**item, "pool": meta.get("id"), "pool_name": meta.get("name")})
    issue_findings = [f for f in merged_findings if f.get("code") != "healthy"]
    out["findings"] = issue_findings or merged_findings[:1]
    out["pools"] = pools_out
    out["service_summary"] = service_summary
    return out
