"""Consume a hardware profile's telemetry config for scoped metric queries.

``device_metrics`` (full PromQL) drives the cluster overview. Consumers that
must inject a namespace/pod selector (profiling) or parse scraped text
(evaluate) instead read ``device_metric_sources``: a bare metric name plus a
unit, scale and any required label matchers. A missing/empty entry means the
hardware does not report that metric, so callers skip it (empty == disabled).
"""

from __future__ import annotations

import math
import re
from collections.abc import Iterable, Mapping
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .models import DeviceMetricSource, HardwareProfile

_RE2_META = re.compile(r"([\\.+\*?()|\[\]{}^$])")
_PROMQL_METRIC_RE = re.compile(r"^[a-zA-Z_:][a-zA-Z0-9_:]*$")
_PROMQL_LABEL_RE = re.compile(r"^[a-zA-Z_][a-zA-Z0-9_]*$")
_ALLOWED_PROMQL_AGGREGATIONS = frozenset({"avg", "sum", "max", "min", "count"})
_POD_METRIC_KEY_RE = re.compile(r"^[a-zA-Z0-9_]+$")
_DISALLOWED_JS_KEYS = frozenset({"__proto__", "constructor", "prototype", "toString", "valueOf", "hasOwnProperty"})
_MAX_POD_METRIC_KEY_LEN = 64
_MAX_POD_METRIC_ENTRIES = 64
_MAX_FALLBACK_METRIC_LEN = 1024


def escape_promql_string(value: str) -> str:
    """Escape a string literal for embedding inside PromQL double quotes."""
    return value.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n").replace("\r", "\\r")


def _escape_promql_re2(value: str) -> str:
    return escape_promql_string(_RE2_META.sub(r"\\\1", value))


def validate_promql_metric(metric: str) -> str:
    """Validate and return a PromQL metric identifier."""
    if not isinstance(metric, str) or not _PROMQL_METRIC_RE.match(metric):
        raise ValueError(f"Invalid PromQL metric identifier: {metric!r}")
    return metric


def validate_promql_label(label: str) -> str:
    """Validate and return a PromQL label identifier."""
    if not isinstance(label, str) or not _PROMQL_LABEL_RE.match(label):
        raise ValueError(f"Invalid PromQL label identifier: {label!r}")
    return label


def validate_promql_aggregation(aggregation: str) -> str:
    """Validate and return an allowed PromQL aggregation operator."""
    if not isinstance(aggregation, str) or aggregation not in _ALLOWED_PROMQL_AGGREGATIONS:
        raise ValueError(f"Unsupported PromQL aggregation: {aggregation!r}")
    return aggregation


def validate_promql_scale(scale: float) -> float:
    """Validate that a PromQL scale multiplier is a finite number."""
    if not isinstance(scale, (int, float)) or isinstance(scale, bool) or not math.isfinite(scale):
        raise ValueError(f"Invalid PromQL scale multiplier: {scale!r}")
    return float(scale)


def device_metric_source(profile: HardwareProfile | None, name: str) -> DeviceMetricSource | None:
    """The profile's configured source for ``name``, or None when disabled."""
    if profile is None or profile.telemetry is None:
        return None
    source = profile.telemetry.device_metric_sources.get(name)
    if source is None or not source.metric:
        return None
    return source


def matches_device_metric_source(labels: Mapping[str, object], source: DeviceMetricSource) -> bool:
    """Return whether sample labels satisfy exact ``match`` and non-empty ``preferred_match``."""
    for key, expected in (source.match or {}).items():
        if labels.get(key) != expected:
            return False
    for key, expected in (source.preferred_match or {}).items():
        actual = labels.get(key)
        if actual is not None and str(actual) != "" and str(actual) != expected:
            return False
    return True


def _selector(*matcher_maps: Mapping[str, str] | None, preferred_match: Mapping[str, str] | None = None) -> str:
    items: dict[str, str] = {}
    for matchers in matcher_maps:
        for key, value in (matchers or {}).items():
            if value:
                items[validate_promql_label(str(key))] = str(value)
    clauses = [f'{key}="{escape_promql_string(value)}"' for key, value in items.items()]
    for key, value in (preferred_match or {}).items():
        if value:
            k_str = validate_promql_label(str(key))
            if k_str not in items:
                escaped_val = _escape_promql_re2(str(value))
                clauses.append(f'{k_str}=~"{escaped_val}|"')
    if not clauses:
        return ""
    return "{" + ",".join(clauses) + "}"


def scoped_device_query(
    source: DeviceMetricSource,
    *,
    aggregation: str,
    match: Mapping[str, str] | None = None,
    by: str | None = None,
) -> str:
    """``<aggregation>(<metric>{<match>}) [by (<by>)] [* <scale>]``."""
    metric = validate_promql_metric(source.metric)
    agg = validate_promql_aggregation(aggregation)
    scale = validate_promql_scale(source.scale)
    by_label = validate_promql_label(by) if by else None
    selector = _selector(source.match, match, preferred_match=source.preferred_match)
    expression = f"{agg}({metric}{selector})"
    if by_label:
        expression += f" by ({by_label})"
    if scale != 1.0:
        expression += f" * {scale:g}"
    return expression


def combined_device_query(
    profiles: Iterable[HardwareProfile],
    name: str,
    *,
    aggregation: str,
    match: Mapping[str, str] | None = None,
    by: str | None = None,
) -> str:
    """OR-combine one metric across every profile that configures it.

    A single cluster runs one vendor, so only one branch returns samples; ``or``
    keeps it a single PromQL expression and ``""`` means no profile declares it.
    """
    expressions = [
        scoped_device_query(source, aggregation=aggregation, match=match, by=by)
        for profile in profiles
        if (source := device_metric_source(profile, name)) is not None
    ]
    if not expressions:
        return ""
    return " or ".join(f"({expression})" for expression in expressions)


# Public result semantics; exporter-specific names and conversions stay in profiles.
DEVICE_RESULT_KEYS = {
    "utilization": "gpu_utilization_percent",
    "framebuffer_used": "gpu_framebuffer_used_bytes",
    "framebuffer_free": "gpu_framebuffer_free_bytes",
    "vram": "gpu_memory_total_bytes",
    "power": "gpu_power_watts",
    "temperature": "gpu_temperature_celsius",
    "memory_utilization": "gpu_memory_utilization_ratio",
    "memory_read_throughput": "gpu_memory_read_throughput_bytes",
    "memory_write_throughput": "gpu_memory_write_throughput_bytes",
    "memory_bandwidth_utilization": "gpu_memory_bandwidth_utilization_percent",
}


def parse_device_metrics(payload: str | None, profile: HardwareProfile | None) -> dict | None:
    """Normalize a direct exporter snapshot using every declared metric source."""
    import json
    from datetime import UTC, datetime

    if not payload or profile is None or profile.telemetry is None:
        return None
    telemetry = profile.telemetry
    devices: dict = {}
    labels_schema = telemetry.label_schema
    pattern = re.compile(r"^([\w:]+)(?:\{(.*)\})?\s+([-+\deE.]+)(?:\s+\S+)?$")
    for line in payload.splitlines():
        sample = pattern.match(line.strip())
        if not sample:
            continue
        labels = {
            key: json.loads('"' + value + '"')
            for key, value in re.findall(r'(\w+)="((?:\\.|[^"\\])*)"', sample[2] or "")
        }
        value = float(sample[3])
        if not math.isfinite(value):
            continue
        identity = next(
            (
                labels.get(labels_schema.get(key, ""))
                for key in ("pci", "uuid", "fallback_device", "device")
                if labels.get(labels_schema.get(key, ""))
            ),
            None,
        )
        if identity is None:
            continue
        node = labels.get(labels_schema.get("node", ""), "")
        for semantic, source in telemetry.device_metric_sources.items():
            if source.metric != sample[1] or not matches_device_metric_source(labels, source):
                continue
            device = devices.setdefault(
                (node, identity),
                {"id": identity, "node": node, "name": labels.get(labels_schema.get("name", "")), "metrics": {}},
            )
            tile = labels.get(labels_schema.get("device", ""), "")
            device["metrics"].setdefault(semantic, {})[tile] = value * source.scale
    results = []
    fields = {
        "framebuffer_used": "memory_used_bytes",
        "vram": "memory_total_bytes",
        "power": "power_watts",
        "temperature": "temperature_celsius",
    }
    for device in devices.values():
        for semantic, tiles in device.pop("metrics").items():
            source = telemetry.device_metric_sources[semantic]
            values = [tiles[""]] if "" in tiles else list(tiles.values())
            value = (
                sum(values)
                if source.tile_aggregation == "sum"
                else max(values)
                if source.tile_aggregation == "max"
                else sum(values) / len(values)
            )
            if semantic in {"utilization", "memory_utilization", "memory_bandwidth_utilization"}:
                ratio = value / 100 if source.output_unit == "percent" else value
                device[semantic + "_ratio"] = min(1.0, max(0.0, ratio))
            else:
                device[fields.get(semantic, semantic)] = value
        results.append(device)
    if not results:
        return None
    utilization = [item["utilization_ratio"] for item in results if "utilization_ratio" in item]
    return {
        "source": telemetry.provider_id,
        "hardware_profile": profile.id,
        "captured_at": datetime.now(UTC).isoformat(),
        "scope": "cluster-device",
        "device_count": len(results),
        "devices": results,
        "average_utilization_ratio": sum(utilization) / len(utilization) if utilization else None,
        "maximum_utilization_ratio": max(utilization) if utilization else None,
    }


def workload_telemetry_profiles(profiles, pods, claims):
    """Select telemetry attribution from actual workload resource access modes."""
    from dataclasses import replace

    from .resolver import deployment_mode

    drivers = {
        result.get("driver")
        for claim in claims
        for result in claim.get("status", {}).get("allocation", {}).get("devices", {}).get("results", [])
    }
    resources = {
        key
        for pod in pods
        for container in pod.get("spec", {}).get("containers", [])
        for group in ("requests", "limits")
        for key in container.get("resources", {}).get(group, {})
    }
    selected = []
    for profile in profiles:
        if not profile.telemetry:
            continue
        requests = set()
        if drivers.intersection(profile.device_classes):
            requests.add("dra")
        if (
            any(
                resource in resources
                for mode in profile.deployment.modes.values()
                for resource in mode.get("resource_names", [])
            )
            or profile.deployment.resource_name in resources
        ):
            requests.add("extended-resource")
        if len(requests) > 1:
            # Do not mix exporter labels with allocated-device attribution.
            selected.append(replace(profile, telemetry=replace(profile.telemetry, allocation_join="none")))
        elif requests:
            mode = deployment_mode(profile, request_model=next(iter(requests)))
            settings = profile.telemetry.modes.get(mode.get("access_mode"), {})
            selected.append(
                replace(
                    profile,
                    telemetry=replace(
                        profile.telemetry,
                        allocation_join=settings.get("allocation_join", profile.telemetry.allocation_join),
                    ),
                )
            )
    return selected


NEUTRAL_DEVICE_METRIC_PLACEHOLDERS: dict[str, str] = {
    "utilization": "<device_utilization_metric>",
    "framebuffer_used": "<device_fb_used_metric>",
    "framebuffer_free": "<device_fb_free_metric>",
    "vram": "<device_vram_metric>",
    "memory_bandwidth_utilization": "<device_memory_bandwidth_utilization_metric>",
    "memory_utilization": "<device_memory_utilization_metric>",
    "memory_io_throughput": "<device_memory_io_metric>",
    "power": "<device_power_metric>",
    "temperature": "<device_temperature_metric>",
    "device_info": "<device_info_metric>",
}

_DEFAULT_DEVICE_AGGREGATIONS: dict[str, str] = {
    "utilization": "avg",
    "framebuffer_used": "sum",
    "framebuffer_free": "sum",
    "vram": "sum",
    "memory_bandwidth_utilization": "avg",
    "memory_utilization": "avg",
    "memory_io_throughput": "sum",
    "power": "sum",
    "temperature": "avg",
    "device_info": "count",
}

_STANDARD_DEVICE_SEMANTICS = (
    "utilization",
    "framebuffer_used",
    "framebuffer_free",
    "memory_bandwidth_utilization",
    "memory_utilization",
    "memory_io_throughput",
    "power",
    "temperature",
)


def _format_scale(scale: float) -> str:
    validated = validate_promql_scale(scale)
    return str(int(validated)) if validated.is_integer() else f"{validated:g}"


def format_device_metric_source(source: DeviceMetricSource, *, aggregated: bool = False) -> str:
    """Format a ``DeviceMetricSource`` as a PromQL expression with optional aggregation."""
    metric = validate_promql_metric(source.metric)
    scale = validate_promql_scale(source.scale)
    selector = _selector(source.match, preferred_match=source.preferred_match)
    base = f"{metric}{selector}"
    if aggregated:
        agg = validate_promql_aggregation(source.aggregation or "avg")
        expr = f"{agg}({base})"
    else:
        expr = base
    if scale != 1.0:
        expr = f"{expr} * {_format_scale(scale)}"
    return expr


def _is_neutral_placeholder_expr(value: str) -> bool:
    return "<device_" in value or (value.startswith("<") and value.endswith(">"))


def _valid_pod_metric_key(raw_key: Any) -> str | None:
    if not isinstance(raw_key, str):
        return None
    key = raw_key.strip()
    if not key or len(key) > _MAX_POD_METRIC_KEY_LEN or key in _DISALLOWED_JS_KEYS or not _POD_METRIC_KEY_RE.match(key):
        return None
    return key


def _valid_fallback_metric(value: Any) -> str | None:
    if not isinstance(value, str) or len(value) > _MAX_FALLBACK_METRIC_LEN:
        return None
    parts = [
        part.strip() for part in value.split(" | ") if part.strip() and not _is_neutral_placeholder_expr(part.strip())
    ]
    if not parts:
        return None
    return " | ".join(dict.fromkeys(parts))


def _profile_vram_expressions(profile: HardwareProfile) -> tuple[str, str] | None:
    """Derive unaggregated and aggregated VRAM PromQL expressions for a profile."""
    if profile.telemetry is None:
        return None
    if (src := device_metric_source(profile, "vram")) is not None:
        return format_device_metric_source(src), format_device_metric_source(src, aggregated=True)
    used = device_metric_source(profile, "framebuffer_used")
    free = device_metric_source(profile, "framebuffer_free")
    if used is not None and free is not None:
        used_metric = validate_promql_metric(used.metric)
        free_metric = validate_promql_metric(free.metric)
        used_scale = validate_promql_scale(used.scale)
        free_scale = validate_promql_scale(free.scale)
        used_sel = f"{used_metric}{_selector(used.match, preferred_match=used.preferred_match)}"
        free_sel = f"{free_metric}{_selector(free.match, preferred_match=free.preferred_match)}"
        if used_scale == free_scale:
            summed = f"{used_sel} + {free_sel}"
            if used_scale != 1.0:
                scale_str = _format_scale(used_scale)
                return f"({summed}) * {scale_str}", f"sum({summed}) * {scale_str}"
            return summed, f"sum({summed})"
        used_term = format_device_metric_source(used)
        free_term = format_device_metric_source(free)
        return f"{used_term} + {free_term}", f"sum({used_term} + {free_term})"
    raw_vram = (profile.telemetry.device_metrics or {}).get("vram")
    if isinstance(raw_vram, str) and raw_vram.strip():
        vram_expr = raw_vram.strip()
        return vram_expr, f"sum({vram_expr})"
    return None


def _profile_device_info_expression(profile: HardwareProfile) -> str | None:
    """Resolve the device-info / capacity-probe PromQL expression for a profile."""
    if profile.telemetry is None:
        return None
    device_metrics = profile.telemetry.device_metrics or {}
    info_expr = device_metrics.get("device_info") or device_metrics.get("gpu_info")
    if isinstance(info_expr, str) and info_expr.strip():
        return info_expr.strip()
    first_source = next(
        (src for src in (profile.telemetry.device_metric_sources or {}).values() if src.metric),
        None,
    )
    if first_source is None:
        return None
    first_metric = validate_promql_metric(first_source.metric)
    return f"{first_metric}{_selector(first_source.match, preferred_match=first_source.preferred_match)}"


def build_prometheus_metrics_descriptor(
    profiles: Iterable[HardwareProfile],
    *,
    fallback: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Build a profile-driven ``prometheus_metrics`` descriptor for telemetry payloads."""
    active_profiles: list[HardwareProfile] = []
    seen_profile_ids: set[str] = set()
    for profile in profiles:
        if profile is None:
            continue
        pid = str(getattr(profile, "id", "") or "").strip()
        if pid and pid in seen_profile_ids:
            continue
        if pid:
            seen_profile_ids.add(pid)
        active_profiles.append(profile)

    device_exprs: dict[str, list[str]] = {key: [] for key in NEUTRAL_DEVICE_METRIC_PLACEHOLDERS}
    agg_exprs: dict[str, list[str]] = {key: [] for key in NEUTRAL_DEVICE_METRIC_PLACEHOLDERS}
    pod_by_key: dict[str, list[str]] = {}

    for profile in active_profiles:
        for semantic in _STANDARD_DEVICE_SEMANTICS:
            if (src := device_metric_source(profile, semantic)) is not None:
                device_exprs[semantic].append(format_device_metric_source(src))
                agg_exprs[semantic].append(format_device_metric_source(src, aggregated=True))
        if (vram_pair := _profile_vram_expressions(profile)) is not None:
            device_exprs["vram"].append(vram_pair[0])
            agg_exprs["vram"].append(vram_pair[1])
        if (info_expr := _profile_device_info_expression(profile)) is not None:
            device_exprs["device_info"].append(info_expr)
            agg_exprs["device_info"].append(f"count({info_expr})")
        if profile.telemetry is not None:
            for k, metric_name in (profile.telemetry.pod_metrics or {}).items():
                k_str = _valid_pod_metric_key(k)
                m_str = str(metric_name).strip() if metric_name is not None else ""
                if k_str and m_str:
                    pod_by_key.setdefault(k_str, []).append(m_str)

    fb_device = (
        fallback.get("device") if isinstance(fallback, Mapping) and isinstance(fallback.get("device"), Mapping) else {}
    )
    fb_agg = (
        fallback.get("device_aggregated")
        if isinstance(fallback, Mapping) and isinstance(fallback.get("device_aggregated"), Mapping)
        else {}
    )

    device: dict[str, str] = {}
    device_aggregated: dict[str, str] = {}
    for key, placeholder in NEUTRAL_DEVICE_METRIC_PLACEHOLDERS.items():
        default_agg = _DEFAULT_DEVICE_AGGREGATIONS[key]
        dedup_dev = list(dict.fromkeys(device_exprs[key]))
        dedup_agg = list(dict.fromkeys(agg_exprs[key]))
        if dedup_dev:
            device[key] = " | ".join(dedup_dev)
            device_aggregated[key] = " | ".join(dedup_agg) if dedup_agg else f"{default_agg}({device[key]})"
            continue
        fb_dev_val = _valid_fallback_metric(fb_device.get(key))
        fb_agg_val = _valid_fallback_metric(fb_agg.get(key))
        device[key] = fb_dev_val if fb_dev_val is not None else placeholder
        if fb_agg_val is not None:
            device_aggregated[key] = fb_agg_val
        elif fb_dev_val is not None:
            device_aggregated[key] = f"{default_agg}({fb_dev_val})"
        else:
            device_aggregated[key] = f"{default_agg}({placeholder})"

    pod: dict[str, str] = {key: " | ".join(dict.fromkeys(vals)) for key, vals in pod_by_key.items()}
    if not active_profiles and isinstance(fallback, Mapping) and isinstance(fallback.get("pod"), Mapping):
        for raw_key, raw_val in fallback["pod"].items():
            k_str = _valid_pod_metric_key(raw_key)
            if k_str is None:
                continue
            if k_str not in pod and len(pod) >= _MAX_POD_METRIC_ENTRIES:
                continue
            v_str = _valid_fallback_metric(raw_val)
            if v_str is not None:
                pod[k_str] = v_str

    profile_ids = [profile.id for profile in active_profiles if profile.id]
    if not active_profiles and isinstance(fallback, Mapping) and isinstance(fallback.get("profiles"), list):
        profile_ids = [pid.strip() for pid in fallback["profiles"] if isinstance(pid, str) and pid.strip()]

    return {
        "profiles": profile_ids,
        "device": device,
        "device_aggregated": device_aggregated,
        "pod": pod,
    }
