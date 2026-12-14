"""Join profile-configured device history to exclusive DRA allocations.

XPUM's namespace/pod labels describe the exporter, not the consumer. Never
attribute every GPU on a model server's node to that model server.
"""

import math
import re
from collections import defaultdict
from collections.abc import Mapping
from datetime import datetime

from llm_d_lens.hardware.telemetry import DEVICE_RESULT_KEYS, _selector, matches_device_metric_source


def xpum_queries(profile=None) -> dict[str, str]:
    """Compatibility name for unaggregated, profile-selected device queries."""
    if not profile or not profile.telemetry:
        return {}
    return {
        DEVICE_RESULT_KEYS.get(key, key): source.metric
        + _selector(source.match, preferred_match=source.preferred_match)
        for key, source in profile.telemetry.device_metric_sources.items()
        if source.metric
    }


def _timestamp(value):
    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00")).timestamp()
    except (AttributeError, ValueError, TypeError):
        return 0


def claim_pod_device_counts(claims, *, namespace, drivers):
    """Return ``{pod_name: device_count}`` from exclusive DRA ResourceClaims.

    Counting devices per Pod needs only the namespace-scoped ResourceClaim; the
    cluster-scoped ResourceSlice is not required. Only claims reserved by exactly
    one Pod (``resource == "pods"``) whose results are exclusive (no
    ``adminAccess``/``shareID``) and belong to a configured driver count. Several
    claims for the same Pod add up. Malformed entries are skipped, never raised.
    """
    if not isinstance(namespace, str) or not namespace:
        return {}
    driver_set = {driver for driver in (drivers or ()) if isinstance(driver, str) and driver}
    if not driver_set:
        return {}
    counts: dict[str, int] = {}
    for claim in claims or ():
        if not isinstance(claim, Mapping):
            continue
        metadata = claim.get("metadata")
        if not isinstance(metadata, Mapping) or metadata.get("namespace") != namespace:
            continue
        status = claim.get("status")
        if not isinstance(status, Mapping):
            continue
        reserved = status.get("reservedFor")
        if not isinstance(reserved, list) or len(reserved) != 1:
            continue
        consumer = reserved[0]
        if not isinstance(consumer, Mapping) or consumer.get("resource") != "pods":
            continue
        pod_name = consumer.get("name")
        if not isinstance(pod_name, str) or not pod_name:
            continue
        allocation = status.get("allocation")
        if not isinstance(allocation, Mapping):
            continue
        devices = allocation.get("devices")
        if not isinstance(devices, Mapping):
            continue
        results = devices.get("results")
        if not isinstance(results, list):
            continue
        for result in results:
            if not isinstance(result, Mapping):
                continue
            if result.get("driver") not in driver_set:
                continue
            if result.get("adminAccess") or result.get("shareID"):
                continue
            counts[pod_name] = counts.get(pod_name, 0) + 1
    return counts


def device_allocations(pods, claims, slices, namespace, profile=None):
    """Return exclusive (node, PCI) -> consumer and allocation start mappings."""
    if not profile or not profile.telemetry:
        return {}
    safe_pods = [p for p in (pods or []) if isinstance(p, dict)]
    safe_claims = [c for c in (claims or []) if isinstance(c, dict)]
    safe_slices = [s for s in (slices or []) if isinstance(s, dict)]
    settings = profile.telemetry.allocation
    if profile.telemetry.allocation_join == "pod-status":
        return plugin_device_allocations(safe_pods, namespace, profile)
    drivers = settings.get("drivers", profile.device_classes)
    devices = {}
    for item in safe_slices:
        spec = item.get("spec") or {}
        if spec.get("driver") not in drivers:
            continue
        node = spec.get("nodeName")
        pool = (spec.get("pool") or {}).get("name")
        for device in spec.get("devices") or []:
            attrs = device.get("attributes") or {}
            pci = next((attrs[key].get("string") for key in settings.get("pci_attributes", []) if attrs.get(key)), None)
            if node and pool and pci:
                devices[(pool, device.get("name"))] = (node, pci.lower())
    by_uid = {
        p.get("metadata", {}).get("uid"): p
        for p in safe_pods
        if p.get("metadata", {}).get("uid") and p.get("metadata", {}).get("namespace") == namespace
    }
    owners = defaultdict(list)
    for claim in safe_claims:
        if claim.get("metadata", {}).get("namespace") != namespace:
            continue
        status = claim.get("status") or {}
        consumers = status.get("reservedFor") or []
        # Shared/admin allocations are not exclusive Pod utilization evidence.
        if len(consumers) != 1 or consumers[0].get("resource") != "pods":
            continue
        pod = by_uid.get(consumers[0].get("uid"))
        if not pod or pod.get("metadata", {}).get("name") != consumers[0].get("name"):
            continue
        pod_node = pod.get("spec", {}).get("nodeName")
        allocation = status.get("allocation") or {}
        since = max(
            _timestamp(allocation.get("allocationTimestamp")),
            _timestamp(pod.get("status", {}).get("startTime")),
            _timestamp(pod.get("metadata", {}).get("creationTimestamp")),
        )
        for result in allocation.get("devices", {}).get("results") or []:
            if result.get("driver") not in drivers or result.get("adminAccess") or result.get("shareID"):
                continue
            identity = devices.get((result.get("pool"), result.get("device")))
            # DRA drivers can encode PCI BDF in device IDs. A driver refresh or
            # non-admin 403 on cluster-scoped ResourceSlices leaves claims intact.
            if identity is None and pod_node and result.get("pool") == pod_node:
                raw_device = str(result.get("device") or "").lower()
                if settings.get("device_id_pattern"):
                    pci_id = re.fullmatch(settings["device_id_pattern"], raw_device)
                    if pci_id:
                        domain, bus, slot, function = pci_id.groups()
                        identity = (pod_node, f"{domain}:{bus}:{slot}.{function}")
                if identity is None and settings.get("resource_id_pattern"):
                    res_match = re.fullmatch(settings["resource_id_pattern"], raw_device)
                    if res_match and res_match.groupdict().get("pci"):
                        identity = (pod_node, res_match.group("pci"))
            if identity and identity[0] == pod_node:
                owners[identity].append({"pod": consumers[0]["name"], "since": since})
    return {
        identity: entries[0] for identity, entries in owners.items() if len({entry["pod"] for entry in entries}) == 1
    }


def aggregate_xpum(samples, allocations, metric, profile=None):
    """Produce normal Prometheus matrices for the deployment and each Pod.

    Require node+PCI identity. Prefer whole-device samples to tiles; deduplicate
    exporter replicas before summing bytes or averaging device utilization.
    """
    if not profile or not profile.telemetry:
        return [], []
    telemetry = profile.telemetry
    source = next(
        (
            source
            for key, source in telemetry.device_metric_sources.items()
            if DEVICE_RESULT_KEYS.get(key, key) == metric
        ),
        None,
    )
    if source is None:
        return [], []
    labels_schema = telemetry.label_schema
    cells = defaultdict(dict)
    for sample in samples:
        labels = sample.get("metric") or {}
        node = next(
            (
                labels.get(key)
                for key in telemetry.allocation.get("node_labels", [labels_schema.get("node", "")])
                if labels.get(key)
            ),
            None,
        )
        identity = (node, str(labels.get(labels_schema.get("pci", "")) or "").lower())
        allocation = allocations.get(identity)
        if not allocation or not matches_device_metric_source(labels, source):
            continue
        tile = labels.get(labels_schema.get("device", "")) or ""
        for timestamp, raw in sample.get("values") or []:
            try:
                timestamp, value = float(timestamp), float(raw)
            except (ValueError, TypeError):
                continue
            if not math.isfinite(value) or value < 0 or timestamp < allocation["since"]:
                continue
            key = (identity, timestamp)
            # Duplicate scrapes are one device sample, never extra devices.
            cells[key][tile] = max(cells[key].get(tile, value), value)
    deployment = defaultdict(list)
    pods = defaultdict(lambda: defaultdict(list))
    for (identity, timestamp), tiles in cells.items():
        value = (
            tiles[""]
            if "" in tiles
            else sum(tiles.values())
            if source.tile_aggregation == "sum"
            else max(tiles.values())
            if source.tile_aggregation == "max"
            else sum(tiles.values()) / len(tiles)
        )
        value *= source.scale
        deployment[timestamp].append(value)
        pods[allocations[identity]["pod"]][timestamp].append(value)

    def matrix(points, labels):
        return {
            "metric": labels,
            "values": [
                [
                    timestamp,
                    sum(values)
                    if source.aggregation == "sum"
                    else max(values)
                    if source.aggregation == "max"
                    else sum(values) / len(values),
                ]
                for timestamp, values in sorted(points.items())
            ],
        }

    return (
        [matrix(deployment, {})] if deployment else [],
        [matrix(points, {"pod": pod}) for pod, points in sorted(pods.items())],
    )


def plugin_device_allocations(pods, namespace, profile):
    """Use kubelet-reported resource identities; never infer ownership from a node."""
    pattern = profile.telemetry.allocation.get("resource_id_pattern")
    if not pattern:
        return {}
    resources = {name for mode in profile.deployment.modes.values() for name in mode.get("resource_names", [])}
    owners = defaultdict(list)
    for pod in pods or []:
        if not isinstance(pod, dict):
            continue
        metadata, spec, status = pod.get("metadata", {}), pod.get("spec", {}), pod.get("status", {})
        if metadata.get("namespace") != namespace or not spec.get("nodeName"):
            continue
        for container in status.get("containerStatuses", []):
            for resource in container.get("allocatedResourcesStatus", []):
                if resource.get("name") not in resources:
                    continue
                for device in resource.get("resources", []):
                    match = re.fullmatch(pattern, str(device.get("resourceID", "")).lower())
                    if not match or not match.groupdict().get("pci"):
                        continue
                    owners[(spec["nodeName"], match.group("pci"))].append(
                        {
                            "pod": metadata["name"],
                            "since": max(
                                _timestamp(status.get("startTime")), _timestamp(metadata.get("creationTimestamp"))
                            ),
                        }
                    )
    return {identity: values[0] for identity, values in owners.items() if len({value["pod"] for value in values}) == 1}
