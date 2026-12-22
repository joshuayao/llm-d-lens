"""Detect whether a Lens-managed component already exists elsewhere in the cluster.

A new cluster must not install a second copy of a component an administrator
already runs in another namespace. Detection searches by the component's
signature *across namespaces*, then decides from the component's own state:

* installed and working normally -> skip the install and remember its namespace
  and version;
* installed but a different version than Lens requires -> error (never upgrade);
* installed but unhealthy -> error;
* confirmed absent -> install (Lens when it has permission, otherwise the
  administrator script);
* cannot be determined (insufficient permission) -> the administrator script
  detects first and installs only when absent.

The three layers from the design are represented here:

1. user permission: read inventories, API discovery and direct object reads;
2. administrator script: :func:`render_admin_detection_lines` renders kubectl
   only detection and records per-component results in the handoff marker;
3. functional checks: GatewayClass ``Accepted``, ready DaemonSets/Deployments,
   CRD ``Established``, NFD node labels and GPU resources.

Hardware signatures and required versions come from the hardware profile or the
provider/version catalog, never from a vendor branch in a consumer.
"""

# ruff: noqa: E501 - long strings are generated bash detection lines

from __future__ import annotations

import json
import logging
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from typing import Any

from llm_d_lens.infrastructure.kubernetes import (
    command_output_mentions_namespace_not_found,
    command_result_is_not_found,
    command_result_is_object_not_found,
)
from llm_d_lens.infrastructure.process import CommandResult
from llm_d_lens.model_service.gateway_providers import (
    AUTHZ_SERVICE_NAME,
    AUTHZ_SERVICE_PORT,
    AUTHZ_TLS_DR_NAME,
    MANAGED_LABEL,
    MANAGED_VALUE,
    authz_destination_rule_matches,
    authz_endpoints_match,
    authz_path_cluster_id,
    authz_policy_matches_cluster,
    authz_policy_paths,
    authz_policy_targets_gateway,
    authz_service_matches,
)
from llm_d_lens.versions import LWS_NAMESPACE

logger = logging.getLogger(__name__)

__all__ = [
    "COMPONENT_STATE_ABSENT",
    "COMPONENT_STATE_INSTALLED",
    "COMPONENT_STATE_OUTDATED",
    "COMPONENT_STATE_RUNNING",
    "COMPONENT_STATE_SKIPPED",
    "COMPONENT_STATE_UNHEALTHY",
    "COMPONENT_STATE_UNKNOWN",
    "COMPONENT_STATE_VERSION_MISMATCH",
    "COMPONENT_STATE_VERSION_UNKNOWN",
    "ComponentDetection",
    "DetectionSpec",
    "VersionedComponentRequirement",
    "component_specs",
    "detect_component",
    "detect_components",
    "detection_payload",
    "detection_summary",
    "crd_metadata_unverified",
    "component_version_proof_current",
    "versioned_component_requirements",
    "versioned_component_keys",
    "authoritative_components",
    "authoritative_locations",
    "merge_authoritative_results",
    "run_component_decision",
    "with_run_component_decision",
    "fresh_components",
    "marker_component_data",
    "merge_created_crds",
    "operation_component_key",
    "operation_installs_crds",
    "read_marker_components",
    "read_marker_created_crds",
    "read_marker_namespaces",
    "read_storage_sources",
    "merge_namespace_ownership",
    "namespace_ownership",
    "persist_admin_namespace_ownership",
    "persist_detected_namespace_ownership",
    "render_admin_detection_lines",
    "lens_namespace_read_resources",
    "namespace_read_resources",
]

COMPONENT_STATE_RUNNING = "running"
COMPONENT_STATE_SKIPPED = "skipped-existing"
COMPONENT_STATE_INSTALLED = "installed"
COMPONENT_STATE_OUTDATED = "outdated"
COMPONENT_STATE_VERSION_MISMATCH = "version-mismatch"
COMPONENT_STATE_VERSION_UNKNOWN = "version-unknown"
COMPONENT_STATE_UNHEALTHY = "unhealthy"
COMPONENT_STATE_ABSENT = "absent"
COMPONENT_STATE_UNKNOWN = "unknown"

#: Component keys whose pinned versions can be proven from detection records or
#: upgraded by the administrator maintenance script.
VERSIONED_COMPONENT_KEYS = ("gateway.crds", "stack.crds", "lws.crds", "lws")
#: States that represent a healthy existing component for version proof.
_HEALTHY_COMPONENT_STATES = frozenset({COMPONENT_STATE_RUNNING, COMPONENT_STATE_SKIPPED, COMPONENT_STATE_INSTALLED})
#: LWS controller version signal diagnostic source names.
LWS_DEPLOYMENT_LABEL_SOURCE = "lws-deployment-label"
LWS_HELM_RELEASE_SOURCE = "lws-helm-release"
LWS_IMAGE_TAG_SOURCE = "lws-image-tag"

#: Worker/master workload names used by Node Feature Discovery installations.
_NFD_WORKER_NAME_CONTAINS = ("node-feature-discovery-worker", "nfd-worker")
_NFD_MASTER_NAME_CONTAINS = ("node-feature-discovery-master", "nfd-master")
#: A workload with more restarts than this, recently, is considered unstable.
_MAX_RESTARTS = 5
#: A node/container-level crash that is unhealthy even before the restart count is high.
_CRASH_WAITING_REASONS = frozenset(
    {
        "CrashLoopBackOff",
        "RunContainerError",
        "CreateContainerError",
        "CreateContainerConfigError",
    }
)
#: Only terminations inside this window count toward the restart-loop decision.
_RECENT_RESTART_WINDOW = timedelta(minutes=15)

_KUBECTL_TIMEOUT = 30
_HELM_TIMEOUT = 30
_VERSION_PREFIX_RE = re.compile(r"^[vV]")
_SAFE_MARKER_KEY_RE = re.compile(r"[^A-Za-z0-9_.-]+")
#: CRD annotations that carry the installed bundle/chart version, in priority order.
_CRD_VERSION_ANNOTATIONS = (
    "gateway.networking.k8s.io/bundle-version",
    "inference.networking.k8s.io/bundle-version",
    "llm-d.ai/bundle-version",
    "operatorframework.io/bundle-version",
    "olm.operatorframework.io/bundle-version",
    "bundle-version",
)
#: Rich CRD verification metadata keys serialized as flat record fields, not JSON blobs.
_CRD_RECORD_METADATA_KEYS = frozenset(
    {"crdVersions", "requiredCrdVersions", "bundles", "versionVerified", "versionSource"}
)
#: Shown when a component can only be detected through cluster-wide reads the
#: edit kubeconfig does not have. The administrator script checks first, so an
#: already-installed component is reused instead of installed twice.
CLUSTER_WIDE_UNKNOWN_DETAIL = (
    "Lens can't verify cluster-wide components with your kubeconfig; the administrator script installs "
    "this component only if it is missing; existing installations are reused."
)

#: Baseline reads the edit identity needs in the lens namespace. Monitoring
#: resources are added only when the plan's monitoring stack lives there.
_LENS_NAMESPACE_READ_RESOURCES: tuple[tuple[str, str], ...] = (
    ("apps", "deployments"),
    ("apps", "statefulsets"),
    ("apps", "daemonsets"),
    ("", "services"),
    ("", "endpoints"),
    ("", "pods"),
    ("", "serviceaccounts"),
    ("gateway.networking.k8s.io", "gateways"),
    ("gateway.networking.k8s.io", "httproutes"),
)

#: Extra reads a monitoring stack in the lens namespace needs.
_MONITORING_LENS_NAMESPACE_READ_RESOURCES: tuple[tuple[str, str], ...] = (
    ("monitoring.coreos.com", "prometheuses"),
    ("monitoring.coreos.com", "servicemonitors"),
)

#: API versions Lens' own manifests use for the required CRDs.
_CRD_SERVED_VERSIONS = {
    "gateways.gateway.networking.k8s.io": "v1",
    "httproutes.gateway.networking.k8s.io": "v1",
    "inferencepools.inference.networking.k8s.io": "v1",
    "inferencemodelrewrites.llm-d.ai": "v1alpha2",
    "leaderworkersets.leaderworkerset.x-k8s.io": "v1",
    "disaggregatedsets.disaggregatedset.x-k8s.io": "v1",
}


@dataclass(frozen=True)
class DetectionSpec:
    """How to find one component and what Lens requires from it."""

    key: str
    title: str
    namespace: str
    kind: str  # deployment | daemonset | gatewayclass | nfd | monitoring
    required_version: str | None = None
    selector: tuple[tuple[str, str], ...] = ()
    names: tuple[str, ...] = ()
    name_contains: tuple[str, ...] = ()
    release_names: tuple[str, ...] = ()
    controller_name: str | None = None
    #: Preferred object name when several objects match the same controller/signature.
    preferred_name: str | None = None
    api_group: str | None = None
    driver: str | None = None
    resource_prefix: str | None = None
    service_name_contains: tuple[str, ...] = ()
    optional: bool = False
    #: The component is owned by Lens and always installed in the lens namespace;
    #: it cannot be reused from elsewhere (the monitoring stack).
    always_install: bool = False
    #: Lens manages this component only in its plan/lens namespace. Other
    #: namespaces are ignored; presence there is neither reused nor an error.
    managed_namespace: bool = False
    #: Alternative workload matchers (a workload matching ANY matcher matches).
    #: Each mapping may contain name_contains, name, namespace, label or
    #: template_label (pod-template labels) conditions.
    matchers: tuple[Mapping[str, str], ...] = ()
    #: Required node labels for a ``nfd-rules`` component.
    node_labels: tuple[tuple[str, str], ...] = ()
    #: Required CRDs and their pinned bundle-version markers for a ``crds`` component.
    crd_versions: tuple[tuple[str, str | None], ...] = ()
    #: Required served API versions keyed by CRD name.
    crd_served_versions: tuple[tuple[str, str], ...] = ()
    #: Bundle key mapped to the CRD names in that upstream bundle, for versioned CRD checks.
    crd_bundles: tuple[tuple[str, tuple[str, ...]], ...] = ()
    #: Whether every CRD's bundle-version annotation must match its pinned version.
    crd_version_required: bool = False
    #: The component may be upgraded in the managed plan namespace; when a
    #: restricted kubeconfig cannot list it cluster-wide, detection retries a
    #: namespace-scoped read there instead of reporting the component absent.
    upgradeable_namespace: bool = False
    #: Additional Lens-owned namespaces where an existing component must be
    #: upgraded in place (for example the legacy fixed ``lws-system`` LWS
    #: namespace). Truly external namespaces stay fail-closed.
    owned_namespaces: tuple[str, ...] = ()
    #: Version proof signal family for workloads (currently ``lws`` for the
    #: LeaderWorkerSet controller); ``None`` keeps the generic workload rules.
    version_signal: str | None = None
    #: Exact object name for a ``gateway`` component (the shared Gateway).
    object_name: str | None = None
    #: Legacy ``cluster/<id>`` authorize-path ids a reused ext_authz policy may
    #: still carry; accepted only when they are not live cluster records.
    legacy_cluster_ids: tuple[str, ...] = ()
    #: Desired ext_authz backend host/port and TLS mode for drift checks.
    authz_host: str | None = None
    authz_port: int | None = None
    authz_tls_insecure: bool = False


@dataclass(frozen=True)
class VersionedComponentRequirement:
    """Current-pin requirement for one versioned component.

    Returned by :func:`versioned_component_requirements` for the router,
    evaluator and remediation layers so they share detection's pinned versions.
    ``required_crd_versions`` is the raw pinned CRD name -> version map (the
    same values recorded in ``requiredCrdVersions``); ``spec`` is the detection
    spec it was derived from.
    """

    key: str
    kind: str
    namespace: str
    required_version: str | None = None
    version_signal: str | None = None
    upgradeable_namespace: bool = False
    owned_namespaces: tuple[str, ...] = ()
    required_crd_versions: Mapping[str, str] = field(default_factory=dict)
    crd_versions: tuple[tuple[str, str | None], ...] = ()
    crd_bundles: tuple[tuple[str, tuple[str, ...]], ...] = ()
    spec: DetectionSpec | None = None


@dataclass
class ComponentDetection:
    """Result of detecting one component."""

    key: str
    title: str
    state: str
    namespace: str | None = None
    version: str | None = None
    required_version: str | None = None
    detail: str | None = None
    #: Provider-controller namespace, when detection can locate it (Envoy Gateway ``eg``).
    controller_namespace: str | None = None
    #: Extra component-specific facts (for monitoring: the existing Prometheus
    #: monitor-selector labels Lens must copy so its own monitors are scraped).
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def is_skipped(self) -> bool:
        return self.state in {COMPONENT_STATE_RUNNING, COMPONENT_STATE_SKIPPED, COMPONENT_STATE_INSTALLED}

    @property
    def is_error(self) -> bool:
        return self.state in {
            COMPONENT_STATE_VERSION_MISMATCH,
            COMPONENT_STATE_VERSION_UNKNOWN,
            COMPONENT_STATE_UNHEALTHY,
        }

    @property
    def needs_install(self) -> bool:
        return self.state == COMPONENT_STATE_ABSENT

    @property
    def needs_upgrade(self) -> bool:
        return self.state == COMPONENT_STATE_OUTDATED

    @property
    def unknown(self) -> bool:
        return self.state == COMPONENT_STATE_UNKNOWN

    def action(self) -> str:
        if self.needs_upgrade:
            return "upgrade"
        if self.is_skipped:
            return "skip"
        if self.is_error:
            return "error"
        if self.needs_install:
            return "install"
        return "admin"

    def to_dict(self) -> dict[str, Any]:
        payload = {
            "key": self.key,
            "title": self.title,
            "state": self.state,
            "namespace": self.namespace,
            "version": self.version,
            "requiredVersion": self.required_version,
            "detail": self.detail,
            "action": self.action(),
        }
        if self.metadata:
            payload["metadata"] = dict(self.metadata)
        return payload


def _normalize_version(value: str | None) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    return _VERSION_PREFIX_RE.sub("", text) or None


def _crd_annotation_keys(name: str | None) -> tuple[str, ...]:
    """CRD version annotation keys in lookup order for one CRD name.

    The CRD group's own ``<group>/bundle-version`` annotation comes first, then
    the shared upstream fallback keys, deduplicated.
    """
    keys: list[str] = []
    text = str(name or "").strip()
    if "." in text:
        group = text.split(".", 1)[1]
        if group:
            keys.append(f"{group}/bundle-version")
    for key in _CRD_VERSION_ANNOTATIONS:
        if key not in keys:
            keys.append(key)
    return tuple(keys)


def _version_parts(value: str | None) -> tuple[int, ...] | None:
    text = _normalize_version(value)
    if not text:
        return None
    parts: list[int] = []
    for item in text.split("."):
        if not item.isdigit():
            return None
        parts.append(int(item))
    return tuple(parts)


def _compare_versions(detected: str | None, required: str | None) -> int | None:
    """Compare dotted numeric versions: -1 older, 0 equal, 1 newer, None unparseable."""
    detected_parts = _version_parts(detected)
    required_parts = _version_parts(required)
    if detected_parts is None or required_parts is None:
        return None
    width = max(len(detected_parts), len(required_parts))
    detected_padded = detected_parts + (0,) * (width - len(detected_parts))
    required_padded = required_parts + (0,) * (width - len(required_parts))
    if detected_padded < required_padded:
        return -1
    if detected_padded > required_padded:
        return 1
    return 0


def _encode_crd_version_map(value: Mapping[str, Any] | None) -> str:
    """Encode a CRD name -> version map as stable ``name=version,...`` record text."""
    if not isinstance(value, Mapping):
        return ""
    pairs = sorted((str(name), str(version)) for name, version in value.items() if str(name) and str(version))
    return ",".join(f"{name}={version}" for name, version in pairs)


def _decode_crd_version_map(value: Any) -> dict[str, str]:
    """Decode stable ``name=version,...`` record text or accept an already-parsed mapping."""
    if isinstance(value, Mapping):
        return {str(name): str(version) for name, version in value.items() if str(name) and str(version)}
    text = str(value or "").strip()
    if not text:
        return {}
    decoded: dict[str, str] = {}
    for pair in text.split(","):
        pair = pair.strip()
        if not pair or "=" not in pair:
            continue
        name, _, version = pair.partition("=")
        name = name.strip()
        version = version.strip()
        if name and version:
            decoded[name] = version
    return decoded


def _spec_required_crd_versions(spec: DetectionSpec) -> dict[str, str]:
    return {name: str(pinned) for name, pinned in spec.crd_versions if pinned is not None}


def _normalized_crd_version_map(values: Mapping[str, Any]) -> dict[str, str]:
    normalized: dict[str, str] = {}
    for name, version in values.items():
        normalized_version = _normalize_version(str(version))
        if normalized_version:
            normalized[str(name)] = normalized_version
    return normalized


def _bundle_definition(spec: DetectionSpec, name: str) -> str | None:
    for bundle, names in spec.crd_bundles:
        if name in names:
            return bundle
    return None


_BUNDLE_STATUS_PRIORITY = ("match", "unverified", "older", "newer", "mismatch", "missing")


def _bundle_status_and_version(
    names: Sequence[str],
    statuses: Mapping[str, str],
    detected: Mapping[str, str],
) -> tuple[str, str | None]:
    if not names:
        return "missing", None
    rank = {status: index for index, status in enumerate(_BUNDLE_STATUS_PRIORITY)}
    status: str | None = None
    for name in names:
        candidate = statuses.get(name, "missing")
        if status is None or rank.get(candidate, len(rank)) > rank.get(status, len(rank)):
            status = candidate
    if status is None or status == "missing":
        return "missing", None
    matched = [name for name in names if statuses.get(name, "missing") == status]
    version = next((detected.get(name) for name in matched if detected.get(name)), None)
    if version is None:
        version = next((detected.get(name) for name in names if detected.get(name)), None)
    return status, version


def _crd_metadata(
    spec: DetectionSpec,
    *,
    crd_versions: Mapping[str, str] | None = None,
    statuses: Mapping[str, str] | None = None,
    default_status: str | None = None,
    version_verified: bool,
    version_source: str,
) -> dict[str, Any]:
    required = _spec_required_crd_versions(spec)
    detected = {str(name): str(version) for name, version in (crd_versions or {}).items() if str(version)}
    crd_statuses = statuses or {}
    bundles: dict[str, dict[str, Any]] = {}
    for bundle, names in spec.crd_bundles:
        required_version = next((required.get(name) for name in names if required.get(name)), None)
        if default_status is not None:
            status = default_status
            version = None
        else:
            status, version = _bundle_status_and_version(names, crd_statuses, detected)
        bundles[bundle] = {
            "version": version,
            "requiredVersion": required_version,
            "status": status,
        }
    return {
        "versionVerified": bool(version_verified),
        "versionSource": version_source,
        "crdVersions": detected,
        "requiredCrdVersions": required,
        "bundles": bundles,
    }


def _is_crd_version_metadata(metadata: Mapping[str, Any] | None) -> bool:
    return isinstance(metadata, Mapping) and any(
        key in metadata for key in ("versionVerified", "crdVersions", "requiredCrdVersions")
    )


def crd_metadata_unverified(metadata: Mapping[str, Any] | None) -> bool:
    """Whether ``metadata`` carries version proof fields that are not verified.

    Diagnostic ``versionSource`` values never turn unverified metadata into
    proof; only an explicit ``versionVerified`` true value does.
    """
    return _is_crd_version_metadata(metadata) and metadata.get("versionVerified") is not True


def _unknown_detail(spec: DetectionSpec, resource_label: str) -> str:
    """Explain an unreadable component without claiming it is absent.

    Components Lens owns in its own namespace are read namespace-scoped; only
    genuinely cluster-wide components need cluster-wide visibility.
    """
    if not spec.managed_namespace:
        return CLUSTER_WIDE_UNKNOWN_DETAIL
    if spec.kind == "namespace":
        return (
            f"Lens can't verify namespace {spec.namespace} with your kubeconfig; "
            "the administrator script creates it only if it is missing."
        )
    where = f" in namespace {spec.namespace}" if spec.namespace else ""
    return (
        f"Lens can't verify {resource_label}{where} with your kubeconfig; the administrator script installs "
        "this component only if it is missing; existing installations are reused."
    )


def _versions_match(detected: str | None, required: str | None) -> bool:
    if required is None:
        return True
    if detected is None:
        return False
    return _normalize_version(detected) == _normalize_version(required)


def _labels(item: Mapping[str, Any]) -> Mapping[str, str]:
    return {str(k): str(v) for k, v in ((item.get("metadata") or {}).get("labels") or {}).items()}


def _pod_template_labels(item: Mapping[str, Any]) -> Mapping[str, str]:
    template = (item.get("spec") or {}).get("template") or {}
    metadata = template.get("metadata") or {}
    return {str(k): str(v) for k, v in (metadata.get("labels") or {}).items()}


def _matches_matcher(item: Mapping[str, Any], matcher: Mapping[str, str]) -> bool:
    metadata = item.get("metadata") or {}
    name = str(metadata.get("name") or "").lower()
    namespace = str(metadata.get("namespace") or "")
    labels = _labels(item)
    template_labels = _pod_template_labels(item)
    for key, raw_value in matcher.items():
        value = str(raw_value)
        if key == "name_contains":
            if value.lower() not in name:
                return False
        elif key == "name":
            if value.lower() != name:
                return False
        elif key == "namespace":
            if value != namespace:
                return False
        elif key == "label":
            label_key, _, label_value = value.partition("=")
            if labels.get(label_key) != label_value:
                return False
        elif key == "template_label":
            label_key, _, label_value = value.partition("=")
            if template_labels.get(label_key) != label_value:
                return False
        elif key == "label_exists":
            if value not in labels and value not in template_labels:
                return False
        else:
            return False
    return bool(matcher)


def _matches_workload(item: Mapping[str, Any], spec: DetectionSpec) -> bool:
    if spec.matchers:
        return any(_matches_matcher(item, matcher) for matcher in spec.matchers)
    metadata = item.get("metadata") or {}
    name = str(metadata.get("name") or "").lower()
    if spec.names and name not in {value.lower() for value in spec.names}:
        return False
    if spec.name_contains and not any(token.lower() in name for token in spec.name_contains):
        return False
    labels = _labels(item)
    return all(labels.get(key) == value for key, value in spec.selector)


def _service_name_matches(name: str, token: str) -> bool:
    """Match a controller Service by exact name, prefix or suffix."""
    return name == token or name.startswith(f"{token}-") or name.endswith(f"-{token}")


def _container_images(item: Mapping[str, Any]) -> list[str]:
    pod_spec = ((item.get("spec") or {}).get("template") or {}).get("spec") or {}
    return [
        str((container or {}).get("image") or "").strip()
        for container in (pod_spec.get("containers") or ())
        if str((container or {}).get("image") or "").strip()
    ]


def _image_tag(image: str) -> str | None:
    reference = image.split("@", 1)[0]
    last = reference.rsplit("/", 1)[-1]
    if ":" not in last:
        return None
    return last.rsplit(":", 1)[1].strip() or None


def _workload_label_version(
    item: Mapping[str, Any], *, keys: Sequence[str] = ("app.kubernetes.io/version", "version")
) -> str | None:
    labels = _labels(item)
    for key in keys:
        value = labels.get(key)
        if value:
            return value
    return None


def _workload_image_version(item: Mapping[str, Any]) -> str | None:
    for image in _container_images(item):
        tag = _image_tag(image)
        if tag:
            return tag
    return None


def _workload_version(item: Mapping[str, Any]) -> str | None:
    return _workload_label_version(item) or _workload_image_version(item)


def _deployment_ready(item: Mapping[str, Any]) -> tuple[bool, str | None]:
    spec = item.get("spec") or {}
    status = item.get("status") or {}
    desired = int(spec.get("replicas", 1) or 1)
    ready = int(status.get("readyReplicas") or 0)
    generation = int((item.get("metadata") or {}).get("generation") or 0)
    observed = int(status.get("observedGeneration") or generation or 0)
    if generation and observed < generation:
        return False, "the Deployment has not observed its latest spec"
    if desired > 0 and ready < desired:
        return False, f"only {ready}/{desired} replicas are ready"
    return True, None


def _selector_matches(labels: Mapping[str, str], selector: Mapping[str, str]) -> bool:
    return bool(selector) and all(labels.get(key) == value for key, value in selector.items())


def _termination_is_recent(container: Mapping[str, Any], now: datetime) -> bool:
    terminated = (container.get("lastState") or {}).get("terminated") or {}
    finished_at = str((terminated or {}).get("finishedAt") or "").strip()
    if not finished_at:
        return False
    try:
        finished = datetime.fromisoformat(finished_at.replace("Z", "+00:00"))
    except ValueError:
        return False
    if finished.tzinfo is None:
        finished = finished.replace(tzinfo=UTC)
    return now - finished <= _RECENT_RESTART_WINDOW


def _restart_reason(item: Mapping[str, Any], pods: Sequence[Mapping[str, Any]] | None, *, kind: str) -> str | None:
    """A workload with a recent crash loop, not one that restarted long ago."""
    if not pods:
        return None
    selector = ((item.get("spec") or {}).get("selector") or {}).get("matchLabels") or {}
    if not isinstance(selector, Mapping) or not selector:
        return None
    namespace = str((item.get("metadata") or {}).get("namespace") or "")
    now = datetime.now(UTC)
    for pod in pods:
        metadata = pod.get("metadata") or {}
        if str(metadata.get("namespace") or "") != namespace:
            continue
        if not _selector_matches(_labels(pod), {str(k): str(v) for k, v in selector.items()}):
            continue
        for container in (pod.get("status") or {}).get("containerStatuses") or ():
            container = container or {}
            name = str(container.get("name") or "")
            waiting = ((container.get("state") or {}).get("waiting") or {}).get("reason")
            if str(waiting or "") in _CRASH_WAITING_REASONS:
                return f"{kind} pod {metadata.get('name')} container {name} is waiting with {waiting}"
            restarts = int(container.get("restartCount") or 0)
            if restarts > _MAX_RESTARTS and not bool(container.get("ready")) and _termination_is_recent(container, now):
                return f"{kind} pod {metadata.get('name')} container {name} restarted {restarts} times recently"
    return None


def _daemonset_ready(item: Mapping[str, Any]) -> tuple[bool, str | None]:
    status = item.get("status") or {}
    desired = int(status.get("desiredNumberScheduled") or 0)
    ready = int(status.get("numberReady") or 0)
    if desired <= 0:
        return False, "the DaemonSet does not target any node"
    if ready < desired:
        return False, f"only {ready}/{desired} nodes are ready"
    return True, None


def _condition_accepted(item: Mapping[str, Any]) -> bool:
    for condition in (item.get("status") or {}).get("conditions") or ():
        if (condition or {}).get("type") == "Accepted" and str((condition or {}).get("status")) == "True":
            return True
    return False


def _crd_version(item: Mapping[str, Any], name: str | None = None) -> str | None:
    annotations = {str(k): str(v) for k, v in ((item.get("metadata") or {}).get("annotations") or {}).items()}
    crd_name = name or str((item.get("metadata") or {}).get("name") or "") or None
    keys = _crd_annotation_keys(crd_name) if crd_name else _CRD_VERSION_ANNOTATIONS
    for key in keys:
        value = annotations.get(key)
        if value:
            return value
    return None


def _crd_established(item: Mapping[str, Any]) -> bool:
    for condition in (item.get("status") or {}).get("conditions") or ():
        if (condition or {}).get("type") == "Established" and str((condition or {}).get("status")) == "True":
            return True
    return False


def _release_chart_base(chart: str) -> str:
    """Strip a Helm chart's version suffix (``name-1.2.3`` -> ``name``)."""
    return re.sub(r"-\d+(?:\.\d+)*(?:[-+][0-9A-Za-z.-]+)?$", "", str(chart or "")).strip()


def _release_name_matches(release: Mapping[str, Any], spec: DetectionSpec) -> bool:
    if not spec.release_names:
        return False
    wanted = {str(name).lower() for name in spec.release_names}
    aliases = {name.removesuffix("-chart") for name in wanted}
    name = str(release.get("name") or "").lower()
    chart_base = _release_chart_base(str(release.get("chart") or "")).lower()
    return name in wanted or chart_base in wanted or name in aliases or chart_base in aliases


def _release_app_version(release: Mapping[str, Any]) -> str | None:
    for key in ("app_version", "appVersion"):
        value = release.get(key)
        if value:
            return str(value)
    return None


def _release_version(release: Mapping[str, Any]) -> str | None:
    app_version = _release_app_version(release)
    if app_version:
        return app_version
    chart = str(release.get("chart") or "")
    match = re.search(r"(\d+(?:\.\d+)+(?:[-+][0-9A-Za-z.-]+)?)$", chart)
    return match.group(1) if match else None


def _helm_release_match(
    releases: Sequence[Mapping[str, Any]],
    spec: DetectionSpec,
    namespace: str | None = None,
    *,
    require_namespace: bool = False,
    app_version_only: bool = False,
) -> tuple[str | None, str | None]:
    """Resolve ``(version, namespace)`` for the release tied to the matched workload.

    Prefer a release in the workload's namespace (and among those, the
    configured release-name priority). Only fall back to a name-only match when
    exactly one release matches; otherwise the workload labels/image decide, so
    another namespace's similarly named release cannot supply the version.
    ``require_namespace`` disables the fallback; ``app_version_only`` ignores the
    chart-name version suffix (the LWS controller signal uses Helm appVersion).
    """
    if not spec.release_names:
        return None, None
    candidates = [release for release in releases if _release_name_matches(release, spec)]
    if not candidates:
        return None, None
    priority = {str(name).lower(): index for index, name in enumerate(spec.release_names)}
    same_namespace = [release for release in candidates if str(release.get("namespace") or "") == (namespace or "")]
    if require_namespace:
        pool = same_namespace
    else:
        pool = (
            same_namespace if spec.managed_namespace else same_namespace or (candidates if len(candidates) == 1 else [])
        )
    if not pool:
        return None, None
    pool.sort(
        key=lambda release: (
            priority.get(str(release.get("name") or "").lower(), len(priority)),
            str(release.get("name") or ""),
        )
    )
    release = pool[0]
    version = _release_app_version(release) if app_version_only else _release_version(release)
    return version, str(release.get("namespace") or "") or None


def _helm_release_version(
    releases: Sequence[Mapping[str, Any]],
    spec: DetectionSpec,
    namespace: str | None = None,
    *,
    require_namespace: bool = False,
    app_version_only: bool = False,
) -> str | None:
    return _helm_release_match(
        releases,
        spec,
        namespace,
        require_namespace=require_namespace,
        app_version_only=app_version_only,
    )[0]


@dataclass
class _Inventory:
    """Cluster-wide reads shared by every component; unreadable types stay unknown."""

    runner: Any
    deployments: list[Mapping[str, Any]] | None = None
    daemonsets: list[Mapping[str, Any]] | None = None
    statefulsets: list[Mapping[str, Any]] | None = None
    services: list[Mapping[str, Any]] | None = None
    endpoints: list[Mapping[str, Any]] | None = None
    pods: list[Mapping[str, Any]] | None = None
    gatewayclasses: list[Mapping[str, Any]] | None = None
    resourceslices: list[Mapping[str, Any]] | None = None
    nodes: list[Mapping[str, Any]] | None = None
    crds: list[Mapping[str, Any]] | None = None
    prometheuses: list[Mapping[str, Any]] | None = None
    servicemonitors: list[Mapping[str, Any]] | None = None
    releases: list[Mapping[str, Any]] | None = None
    validating_webhooks: list[Mapping[str, Any]] | None = None
    mutating_webhooks: list[Mapping[str, Any]] | None = None
    api_groups: set[str] | None = None
    unreadable: set[str] = field(default_factory=set)
    #: Namespace-scoped reads, keyed by ``(kind, namespace)``. Lens-owned
    #: components are detected with these when the edit identity only has the
    #: lens-namespace Role.
    _namespaced: dict[tuple[str, str], list[Mapping[str, Any]] | None] = field(default_factory=dict)
    _namespaced_releases: dict[str, list[Mapping[str, Any]]] = field(default_factory=dict)
    _namespace_exists: dict[str, bool | None] = field(default_factory=dict)
    _api_resources: dict[str, list[Mapping[str, Any]] | None] = field(default_factory=dict)
    _gateway_uids: dict[tuple[str, str], str | None] = field(default_factory=dict)

    async def _load(self, name: str, argv: Sequence[str]) -> list[Mapping[str, Any]] | None:
        if name in self.unreadable:
            return None
        try:
            result = await self.runner.run(list(argv), timeout=_KUBECTL_TIMEOUT)
        except (FileNotFoundError, TimeoutError, OSError):
            self.unreadable.add(name)
            return None
        if not isinstance(result, CommandResult):
            self.unreadable.add(name)
            return None
        if result.returncode != 0:
            if command_result_is_not_found(result, include_missing_resource_type=True):
                return []
            self.unreadable.add(name)
            return None
        try:
            payload = json.loads(result.stdout or "{}")
        except (TypeError, ValueError):
            self.unreadable.add(name)
            return None
        items = payload.get("items") if isinstance(payload, Mapping) else None
        if not isinstance(items, list):
            self.unreadable.add(name)
            return None
        return [item for item in items if isinstance(item, Mapping)]

    async def load_deployments(self):
        if self.deployments is None:
            self.deployments = await self._load(
                "deployments", ["kubectl", "get", "deployments", "--all-namespaces", "-o", "json"]
            )
        return self.deployments

    async def load_daemonsets(self):
        if self.daemonsets is None:
            self.daemonsets = await self._load(
                "daemonsets", ["kubectl", "get", "daemonsets", "--all-namespaces", "-o", "json"]
            )
        return self.daemonsets

    async def load_statefulsets(self):
        if self.statefulsets is None:
            self.statefulsets = await self._load(
                "statefulsets", ["kubectl", "get", "statefulsets", "--all-namespaces", "-o", "json"]
            )
        return self.statefulsets

    async def load_services(self):
        if self.services is None:
            self.services = await self._load(
                "services", ["kubectl", "get", "services", "--all-namespaces", "-o", "json"]
            )
        return self.services

    async def load_validating_webhooks(self):
        if self.validating_webhooks is None:
            self.validating_webhooks = await self._load(
                "validatingwebhooks",
                ["kubectl", "get", "validatingwebhookconfigurations", "-o", "json"],
            )
        return self.validating_webhooks

    async def load_mutating_webhooks(self):
        if self.mutating_webhooks is None:
            self.mutating_webhooks = await self._load(
                "mutatingwebhooks",
                ["kubectl", "get", "mutatingwebhookconfigurations", "-o", "json"],
            )
        return self.mutating_webhooks

    async def load_endpoints(self):
        if self.endpoints is None:
            self.endpoints = await self._load(
                "endpoints", ["kubectl", "get", "endpoints", "--all-namespaces", "-o", "json"]
            )
        return self.endpoints

    async def load_pods(self):
        if self.pods is None:
            self.pods = await self._load("pods", ["kubectl", "get", "pods", "--all-namespaces", "-o", "json"])
        return self.pods

    async def load_gateway_uid(self, namespace: str, name: str) -> str | None:
        """UID of the live shared Gateway named by the plan (no persistence)."""
        key = (namespace, name)
        if key in self._gateway_uids:
            return self._gateway_uids[key]
        try:
            result = await self.runner.run(
                ["kubectl", "get", "gateway", name, "-n", namespace, "-o", "jsonpath={.metadata.uid}"],
                timeout=_KUBECTL_TIMEOUT,
            )
        except (FileNotFoundError, TimeoutError, OSError):
            self._gateway_uids[key] = None
            return None
        if not isinstance(result, CommandResult) or result.returncode != 0:
            self._gateway_uids[key] = None
            return None
        uid = (result.stdout or "").strip()
        self._gateway_uids[key] = uid or None
        return self._gateway_uids[key]

    async def load_gatewayclasses(self):
        if self.gatewayclasses is None:
            self.gatewayclasses = await self._load("gatewayclasses", ["kubectl", "get", "gatewayclasses", "-o", "json"])
        return self.gatewayclasses

    async def load_resourceslices(self):
        if self.resourceslices is None:
            self.resourceslices = await self._load("resourceslices", ["kubectl", "get", "resourceslices", "-o", "json"])
        return self.resourceslices

    async def load_nodes(self):
        if self.nodes is None:
            self.nodes = await self._load("nodes", ["kubectl", "get", "nodes", "-o", "json"])
        return self.nodes

    async def load_crds(self):
        if self.crds is None:
            self.crds = await self._load("crds", ["kubectl", "get", "customresourcedefinitions", "-o", "json"])
        return self.crds

    async def api_version_serves(self, group: str, version: str, plural: str) -> bool | None:
        """Whether API discovery serves ``plural`` in ``group/version``.

        Edit identities usually cannot list cluster-wide CRDs; discovery still
        answers whether the API the CRD installs is served, without granting
        read access to the CRD object itself. ``None`` means unverifiable.
        """
        key = f"{group}/{version}"
        if key not in self._api_resources:
            try:
                result = await self.runner.run(["kubectl", "get", "--raw", f"/apis/{key}"], timeout=_KUBECTL_TIMEOUT)
            except (FileNotFoundError, TimeoutError, OSError):
                self._api_resources[key] = None
                return None
            if not isinstance(result, CommandResult) or result.returncode != 0:
                if isinstance(result, CommandResult) and command_result_is_not_found(result):
                    # 404: the group/version is not served at all.
                    self._api_resources[key] = []
                    return False
                # Forbidden/transport: the served API cannot be verified.
                self._api_resources[key] = None
                return None
            try:
                payload = json.loads(result.stdout or "{}")
            except (TypeError, ValueError):
                self._api_resources[key] = None
                return None
            resources = payload.get("resources") if isinstance(payload, Mapping) else None
            self._api_resources[key] = resources if isinstance(resources, list) else None
        resources = self._api_resources[key]
        if resources is None:
            return None
        return any(
            isinstance(resource, Mapping) and str(resource.get("name") or "") == plural for resource in resources
        )

    async def load_prometheuses(self):
        if self.prometheuses is None:
            self.prometheuses = await self._load(
                "prometheuses", ["kubectl", "get", "prometheuses", "--all-namespaces", "-o", "json"]
            )
        return self.prometheuses

    async def load_api_groups(self) -> set[str] | None:
        if self.api_groups is not None:
            return self.api_groups
        groups: set[str] = {""}
        try:
            result = await self.runner.run(["kubectl", "get", "--raw", "/apis"], timeout=_KUBECTL_TIMEOUT)
        except (FileNotFoundError, TimeoutError, OSError):
            return None
        if not isinstance(result, CommandResult) or result.returncode != 0:
            return None
        try:
            payload = json.loads(result.stdout or "{}")
        except (TypeError, ValueError):
            return None
        for group in payload.get("groups") or ():
            name = (group or {}).get("name")
            if name:
                groups.add(str(name))
        self.api_groups = groups
        return groups

    async def load_releases(self) -> list[Mapping[str, Any]]:
        if self.releases is not None:
            return self.releases
        try:
            result = await self.runner.run(["helm", "list", "--all-namespaces", "-o", "json"], timeout=_HELM_TIMEOUT)
        except (FileNotFoundError, TimeoutError, OSError):
            self.releases = []
            return self.releases
        if not isinstance(result, CommandResult) or result.returncode != 0:
            self.releases = []
            return self.releases
        try:
            payload = json.loads(result.stdout or "[]")
        except (TypeError, ValueError):
            payload = []
        self.releases = [item for item in payload if isinstance(item, Mapping)] if isinstance(payload, list) else []
        return self.releases

    async def _load_namespaced(self, kind: str, resource: str, namespace: str):
        key = (kind, namespace)
        if key in self._namespaced:
            return self._namespaced[key]
        if namespace:
            argv = ["kubectl", "get", resource, "--namespace", namespace, "-o", "json"]
        else:
            argv = ["kubectl", "get", resource, "--all-namespaces", "-o", "json"]
        items = await self._load(f"{kind}:{namespace}", argv)
        self._namespaced[key] = items
        return items

    async def load_deployments_in(self, namespace: str):
        return await self._load_namespaced("deployments", "deployments", namespace)

    async def load_daemonsets_in(self, namespace: str):
        return await self._load_namespaced("daemonsets", "daemonsets", namespace)

    async def load_statefulsets_in(self, namespace: str):
        return await self._load_namespaced("statefulsets", "statefulsets", namespace)

    async def load_services_in(self, namespace: str):
        return await self._load_namespaced("services", "services", namespace)

    async def load_endpoints_in(self, namespace: str):
        return await self._load_namespaced("endpoints", "endpoints", namespace)

    async def load_pods_in(self, namespace: str):
        return await self._load_namespaced("pods", "pods", namespace)

    async def load_prometheuses_in(self, namespace: str):
        return await self._load_namespaced("prometheuses", "prometheuses", namespace)

    async def load_servicemonitors(self):
        if self.servicemonitors is None:
            self.servicemonitors = await self._load(
                "servicemonitors",
                ["kubectl", "get", "servicemonitors.monitoring.coreos.com", "--all-namespaces", "-o", "json"],
            )
        return self.servicemonitors

    async def load_servicemonitors_in(self, namespace: str):
        return await self._load_namespaced("servicemonitors", "servicemonitors.monitoring.coreos.com", namespace)

    async def load_persistentvolumeclaims_in(self, namespace: str):
        return await self._load_namespaced("persistentvolumeclaims", "persistentvolumeclaims", namespace)

    async def load_resources_in(self, namespace: str, resource: str, *, api_group: str | None = None):
        """List a (possibly CRD) resource in one namespace, e.g. Istio EnvoyFilters."""
        target = f"{resource}.{api_group}" if api_group else resource
        return await self._load_namespaced(f"resource:{target}", target, namespace)

    async def load_gateways_in(self, namespace: str):
        return await self._load_namespaced("gateways", "gateways", namespace)

    async def namespace_exists(self, namespace: str) -> bool | None:
        """Whether ``namespace`` exists, using reads the edit identity can make.

        A namespaced Role cannot get the cluster-scoped Namespace object, so fall
        back to a GET of a concrete object every namespace has. A LIST in a
        missing namespace returns an empty 200, so lists never prove existence.
        """
        if namespace in self._namespace_exists:
            return self._namespace_exists[namespace]
        result: bool | None = None
        for argv in (
            ["kubectl", "get", "namespace", namespace, "-o", "name"],
            ["kubectl", "get", "serviceaccount", "default", "--namespace", namespace, "-o", "name"],
        ):
            try:
                command = await self.runner.run(argv, timeout=_KUBECTL_TIMEOUT)
            except (FileNotFoundError, TimeoutError, OSError):
                continue
            if not isinstance(command, CommandResult):
                continue
            if command.returncode == 0 and (command.stdout or "").strip():
                result = True
                break
            if command_result_is_object_not_found(command):
                message = f"{command.stderr or ''} {command.stdout or ''}"
                # A missing default ServiceAccount does not prove the namespace
                # itself is absent; only a Namespace NotFound is conclusive.
                if argv[2] == "namespace" or command_output_mentions_namespace_not_found(message):
                    result = False
                    break
        self._namespace_exists[namespace] = result
        return result

    async def load_releases_in(self, namespace: str) -> list[Mapping[str, Any]]:
        if namespace in self._namespaced_releases:
            return self._namespaced_releases[namespace]
        try:
            result = await self.runner.run(
                ["helm", "list", "--namespace", namespace, "-o", "json"], timeout=_HELM_TIMEOUT
            )
        except (FileNotFoundError, TimeoutError, OSError):
            self._namespaced_releases[namespace] = []
            return self._namespaced_releases[namespace]
        if not isinstance(result, CommandResult) or result.returncode != 0:
            self._namespaced_releases[namespace] = []
            return self._namespaced_releases[namespace]
        try:
            payload = json.loads(result.stdout or "[]")
        except (TypeError, ValueError):
            payload = []
        self._namespaced_releases[namespace] = (
            [item for item in payload if isinstance(item, Mapping)] if isinstance(payload, list) else []
        )
        return self._namespaced_releases[namespace]

    async def has_api_group(self, group: str | None) -> bool:
        if not group:
            return True
        groups = await self.load_api_groups()
        return bool(groups and group in groups)


def _plan_namespace(plan: Any) -> str:
    namespace = str(getattr(plan, "lens_namespace", "") or "")
    if namespace:
        return namespace
    gateway = getattr(plan, "gateway", None)
    return str(getattr(gateway, "namespace", "") or "") or "default"


def _gateway_namespace(plan: Any) -> str:
    gateway = getattr(plan, "gateway", None)
    namespace = str(getattr(gateway, "namespace", "") or "").strip()
    if namespace:
        return namespace
    return str(getattr(plan, "lens_namespace", "") or "").strip()


def lws_owned_namespaces(plan: Any) -> tuple[str, ...]:
    """Namespaces where Lens may own and upgrade the LeaderWorkerSet controller.

    Fresh plans own the plan's lens namespace; legacy Lens installations used
    the fixed ``LWS_NAMESPACE`` (``lws-system``). Both are Lens-owned and are
    upgraded in place; any other namespace stays external and fail-closed.
    """
    candidates = (_plan_namespace(plan), LWS_NAMESPACE)
    return tuple(dict.fromkeys(namespace for namespace in candidates if namespace))


def _gateway_specs(plan: Any) -> list[DetectionSpec]:
    provider = getattr(getattr(plan, "gateway", None), "provider", "") or ""
    if not provider or provider == "gke":
        return []
    from llm_d_lens.model_service.gateway_providers import provider_spec  # noqa: PLC0415
    from llm_d_lens.versions import gateway_provider_version  # noqa: PLC0415

    spec = provider_spec(provider)
    required = {
        "istio": gateway_provider_version("istio"),
        "envoy-ai-gateway": gateway_provider_version("envoy-ai-gateway"),
        "agentgateway": gateway_provider_version("agentgateway"),
    }.get(provider)
    release_names = {
        # The AI Gateway control plane release is the version Lens requires;
        # the Envoy Gateway base release may lag it.
        "envoy-ai-gateway": ("aieg", "aieg-crd", "eg"),
        "agentgateway": ("agentgateway", "agentgateway-crds"),
        "istio": ("istiod",),
    }.get(provider, ())
    name_contains = {
        "istio": ("istiod",),
        "envoy-ai-gateway": ("ai-gateway", "envoy-ai-gateway", "envoy-gateway"),
        "agentgateway": ("agentgateway",),
    }.get(provider, ())
    matchers: tuple[Mapping[str, str], ...] = ()
    if provider == "istio":
        # A stale GatewayClass can outlive the istiod control plane. Match the
        # workload by its name, the app=istiod label (metadata or pod template),
        # or any revision label.
        matchers = (
            {"name_contains": "istiod"},
            {"label": "app=istiod"},
            {"template_label": "app=istiod"},
            {"label_exists": "istio.io/rev"},
        )
    elif provider == "envoy-ai-gateway":
        matchers = (
            {"name_contains": "ai-gateway"},
            {"name_contains": "envoy-ai-gateway"},
            {"name_contains": "envoy-gateway"},
            {"name": "eg"},
            {"name": "eg-controller"},
        )
    elif provider == "agentgateway":
        matchers = ({"name_contains": "agentgateway"},)
    service_name_contains = {
        "istio": ("istiod",),
        "envoy-ai-gateway": ("eg", "envoy-gateway", "ai-gateway"),
        "agentgateway": ("agentgateway",),
    }.get(provider, ())
    return [
        DetectionSpec(
            key=f"gateway:{provider}",
            title=spec.display_name,
            namespace=_plan_namespace(plan),
            kind="gatewayclass",
            required_version=required,
            release_names=release_names,
            controller_name=spec.controller_name,
            preferred_name=spec.gateway_class,
            name_contains=name_contains,
            matchers=matchers,
            service_name_contains=service_name_contains,
            api_group="gateway.networking.k8s.io",
            object_name=str(getattr(getattr(plan, "gateway", None), "name", "") or "") or None,
        )
    ]


def _accelerator_specs(plan: Any) -> list[DetectionSpec]:
    specs: list[DetectionSpec] = []
    namespace = _plan_namespace(plan)
    from llm_d_lens.hardware.registry import get_profile  # noqa: PLC0415
    from llm_d_lens.hardware.resolver import resolve_by_accelerator_key  # noqa: PLC0415

    for accelerator in getattr(plan, "accelerators", []) or []:
        key = getattr(accelerator, "profile", None) or getattr(accelerator, "vendor", "")
        try:
            profile = get_profile(key)
        except Exception:  # noqa: BLE001
            profile = resolve_by_accelerator_key(key)
        driver = getattr(profile, "driver", None)
        mode = driver.mode(getattr(accelerator, "mode", "")) if driver is not None else None
        if mode is None:
            continue
        vendor = getattr(profile, "vendor", "")
        matchers = tuple(dict(matcher) for matcher in (getattr(mode, "daemonset_matchers", ()) or ()))
        manifest_ref = str(getattr(mode, "manifest_ref", "") or "")
        release_base = manifest_ref.rsplit("/", 1)[-1]
        release_names = [release_base] if release_base else []
        if release_base.endswith("-chart"):
            release_names.append(release_base[: -len("-chart")])
        access_mode = getattr(accelerator, "mode", "")
        specs.append(
            DetectionSpec(
                key=f"accelerator:{vendor}:{access_mode}",
                title=f"{vendor} {access_mode} driver",
                namespace=namespace,
                kind="daemonset",
                required_version=getattr(mode, "chart_version", None) or None,
                matchers=matchers,
                release_names=tuple(name for name in release_names if name),
                driver=(
                    profile.device_classes[0]
                    if access_mode == "dra" and getattr(profile, "device_classes", None)
                    else None
                ),
                resource_prefix=(
                    profile.resource_prefixes[0]
                    if access_mode == "plugin" and getattr(profile, "resource_prefixes", None)
                    else None
                ),
            )
        )
    return specs


def _nfd_spec(plan: Any) -> DetectionSpec | None:
    if not (getattr(plan, "accelerators", []) or []):
        return None
    return DetectionSpec(
        key="nfd",
        title="Node Feature Discovery",
        namespace=_plan_namespace(plan),
        kind="nfd",
        name_contains=_NFD_WORKER_NAME_CONTAINS,
        api_group="nfd.k8s-sigs.io",
    )


def _nfd_rules_spec(plan: Any) -> DetectionSpec | None:
    """The profile labels Lens' NodeFeatureRules are responsible for."""
    from llm_d_lens.hardware.registry import get_profile  # noqa: PLC0415
    from llm_d_lens.hardware.resolver import resolve_by_accelerator_key  # noqa: PLC0415

    labels: dict[str, str] = {}
    for accelerator in getattr(plan, "accelerators", []) or []:
        key = getattr(accelerator, "profile", None) or getattr(accelerator, "vendor", "")
        try:
            profile = get_profile(key)
        except Exception:  # noqa: BLE001
            profile = resolve_by_accelerator_key(key)
        driver = getattr(profile, "driver", None)
        refs = tuple(getattr(driver, "nfd_manifest_refs", ()) or ())
        if not any("node-feature-rules" in str(ref) for ref in refs):
            continue
        selector = getattr(profile, "node_label_selector", None)
        if selector is None:
            selector = getattr(getattr(profile, "presence", None), "node_label_selector", None)
        labels.update({str(k): str(v) for k, v in (selector or {}).items()})
    if not labels:
        return None
    return DetectionSpec(
        key="nfd-rules",
        title="GPU NodeFeatureRules",
        namespace=_plan_namespace(plan),
        kind="nfd-rules",
        node_labels=tuple(sorted(labels.items())),
    )


def _monitoring_specs(plan: Any, *, cluster_id: str | None = None) -> list[DetectionSpec]:
    monitoring = getattr(plan, "monitoring", None)
    if monitoring is None:
        return []
    # The monitoring stack is independent of the Lens namespace and may be a
    # platform-team namespace (for example ``monitoring``). Detection looks only
    # at this namespace: a healthy stack there is reused, an absent one is
    # installed by Lens.
    namespace = str(getattr(monitoring, "namespace", "") or "").strip() or _plan_namespace(plan)
    specs: list[DetectionSpec] = []
    if getattr(monitoring, "enabled", True):
        specs.append(
            DetectionSpec(
                key="monitoring",
                title="Cluster monitoring stack",
                namespace=namespace,
                kind="monitoring",
                release_names=("kube-prometheus-stack",),
                service_name_contains=("-prometheus",),
                managed_namespace=True,
            )
        )
        grafana_namespace = str(getattr(monitoring, "grafana_namespace", "") or "").strip() or namespace
        specs.append(
            DetectionSpec(
                key="monitoring.grafana",
                title="Cluster Grafana",
                namespace=grafana_namespace,
                kind="grafana",
                name_contains=("grafana",),
                service_name_contains=("grafana",),
                managed_namespace=True,
            )
        )
    if getattr(monitoring, "install_accelerator_exporters", True):
        from llm_d_lens.hardware.registry import get_profile  # noqa: PLC0415
        from llm_d_lens.monitoring.accelerator.registry import (  # noqa: PLC0415
            get_registered_provider,
            provider_id_for_profile,
        )

        seen: set[str] = set()
        for accelerator in getattr(plan, "accelerators", []) or []:
            key = getattr(accelerator, "profile", None) or getattr(accelerator, "vendor", "")
            try:
                profile = get_profile(key)
            except Exception:  # noqa: BLE001 - resolve a vendor alias to its profile
                from llm_d_lens.hardware.resolver import resolve_by_accelerator_key  # noqa: PLC0415

                profile = resolve_by_accelerator_key(key)
            if profile is None:
                logger.warning("Exporter detection skipped for an unknown hardware profile %r", key)
                continue
            provider_id = provider_id_for_profile(profile)
            if not provider_id or provider_id in seen:
                continue
            provider = get_registered_provider(provider_id)
            if provider is None:
                continue
            capability = provider.capability()
            seen.add(provider_id)
            specs.append(
                DetectionSpec(
                    key=f"exporter:{provider_id}",
                    title=f"{capability.display_name} metrics exporter",
                    namespace=namespace,
                    kind="daemonset",
                    release_names=(capability.release_name,),
                    name_contains=(capability.release_name,),
                    selector=(("app.kubernetes.io/name", capability.release_name),),
                )
            )
            from llm_d_lens.monitoring.service_links import (  # noqa: PLC0415
                prometheus_monitor_namespace_admits,
            )

            monitor_namespace = (
                str(getattr(plan, "lens_namespace", "") or "")
                if prometheus_monitor_namespace_admits(
                    cluster_id,
                    str(getattr(plan, "lens_namespace", "") or ""),
                    kind="serviceMonitor",
                )
                else namespace
            )
            monitor_spec = provider.monitor_spec(
                cluster_id,
                lens_namespace=str(getattr(plan, "lens_namespace", "") or ""),
                shared_namespace=monitor_namespace != str(getattr(plan, "lens_namespace", "") or ""),
            )
            specs.append(
                DetectionSpec(
                    key=f"monitor:{provider_id}",
                    title=f"{capability.display_name} scrape ServiceMonitor",
                    namespace=monitor_namespace,
                    kind="servicemonitor",
                    names=(monitor_spec.monitor_name,),
                    api_group="monitoring.coreos.com",
                    managed_namespace=True,
                )
            )
    return specs


def _crd_pairs(
    bundle_names: Mapping[str, Sequence[str]], versions: Mapping[str, str | None]
) -> tuple[tuple[str, str | None], ...]:
    return tuple((name, versions.get(bundle)) for bundle, names in bundle_names.items() for name in names)


def _crd_served_versions(names: Sequence[str]) -> tuple[tuple[str, str], ...]:
    return tuple((name, _CRD_SERVED_VERSIONS[name]) for name in names if name in _CRD_SERVED_VERSIONS)


def _gateway_crd_specs(plan: Any) -> list[DetectionSpec]:
    provider = getattr(getattr(plan, "gateway", None), "provider", "") or ""
    if not provider or provider == "gke":
        return []
    from llm_d_lens.cluster.gateway_crds import REQUIRED_CRDS  # noqa: PLC0415
    from llm_d_lens.versions import stack  # noqa: PLC0415

    current = stack()
    versions = {
        "gateway_api": current.k8s_gateway_api,
        "gateway_api_inference_extension": current.k8s_gateway_api_inference_extension,
        "llm_d_router": current.llm_d_router,
    }
    return [
        DetectionSpec(
            key="gateway.crds",
            title="Pinned Gateway API CRDs",
            namespace=_plan_namespace(plan),
            kind="crds",
            crd_versions=_crd_pairs(REQUIRED_CRDS, versions),
            crd_served_versions=_crd_served_versions([name for names in REQUIRED_CRDS.values() for name in names]),
            crd_bundles=tuple((bundle, tuple(names)) for bundle, names in REQUIRED_CRDS.items()),
            crd_version_required=True,
        )
    ]


def _stack_crd_specs(plan: Any) -> list[DetectionSpec]:
    stack_config = getattr(plan, "stack", None)
    if not getattr(stack_config, "crds_enabled", False):
        return []
    provider = getattr(getattr(plan, "gateway", None), "provider", "") or ""
    from llm_d_lens.cluster.gateway_crds import REQUIRED_CRDS  # noqa: PLC0415
    from llm_d_lens.versions import stack  # noqa: PLC0415

    current = stack()
    versions = {
        "gateway_api": current.k8s_gateway_api,
        "gateway_api_inference_extension": current.k8s_gateway_api_inference_extension,
        "llm_d_router": current.llm_d_router,
    }
    selected = {
        bundle: names for bundle, names in REQUIRED_CRDS.items() if not (provider == "gke" and bundle == "gateway_api")
    }
    return [
        DetectionSpec(
            key="stack.crds",
            title="Pinned llm-d stack CRDs",
            namespace=_plan_namespace(plan),
            kind="crds",
            crd_versions=_crd_pairs(selected, versions),
            crd_served_versions=_crd_served_versions([name for names in selected.values() for name in names]),
            crd_bundles=tuple((bundle, tuple(names)) for bundle, names in selected.items()),
            crd_version_required=True,
        )
    ]


def _lws_crd_spec(plan: Any) -> DetectionSpec | None:
    stack_config = getattr(plan, "stack", None)
    if not getattr(stack_config, "lws_enabled", False):
        return None
    from llm_d_lens.cluster.operations import LWS_CRDS  # noqa: PLC0415
    from llm_d_lens.versions import lws_version  # noqa: PLC0415

    version = getattr(stack_config, "lws_version", None) or lws_version()
    return DetectionSpec(
        key="lws.crds",
        title="LeaderWorkerSet CRDs",
        namespace=_plan_namespace(plan),
        kind="crds",
        required_version=version,
        crd_versions=tuple((name, version) for name in LWS_CRDS),
        crd_served_versions=_crd_served_versions(LWS_CRDS),
        crd_bundles=(("lws", tuple(LWS_CRDS)),),
        crd_version_required=True,
    )


def _namespace_specs(plan: Any) -> list[DetectionSpec]:
    """Namespaces Lens only creates when absent; reuse is proven by any read in them."""
    namespaces: list[str] = []
    gateway = getattr(plan, "gateway", None)
    gateway_namespace = _gateway_namespace(plan)
    if getattr(gateway, "namespace_mode", "") == "create":
        namespaces.append(gateway_namespace)
    if gateway_namespace != _plan_namespace(plan) and getattr(plan, "lens_namespace_mode", None) == "create":
        namespaces.append(_plan_namespace(plan))
    secret = getattr(plan, "hf_token_secret", None)
    if getattr(secret, "secret_namespace_mode", "") == "create":
        secret_namespace = str(getattr(secret, "secret_namespace", "") or "").strip()
        if secret_namespace:
            namespaces.append(secret_namespace)
    stack = getattr(plan, "stack", None)
    if getattr(stack, "lws_enabled", False):
        namespaces.append(_plan_namespace(plan))
    if getattr(stack, "image_prepull_enabled", False) and getattr(stack, "images_namespace_mode", "") == "create":
        # ``images.namespace`` only runs in create mode; the DaemonSet installs
        # in the plan's lens namespace, so this usually dedupes to
        # ``namespace:<lens namespace>``.
        images_namespace = str(getattr(stack, "images_namespace", "") or "").strip()
        if images_namespace:
            namespaces.append(images_namespace)
    specs: list[DetectionSpec] = []
    seen: set[str] = set()
    for namespace in namespaces:
        if not namespace or namespace in seen:
            continue
        seen.add(namespace)
        specs.append(
            DetectionSpec(
                key=f"namespace:{namespace}",
                title=f"Namespace {namespace}",
                namespace=namespace,
                kind="namespace",
                managed_namespace=True,
            )
        )
    return specs


def _images_prepull_spec(plan: Any) -> DetectionSpec | None:
    """The image pre-pull DaemonSet Lens installs for the selected accelerators."""
    stack = getattr(plan, "stack", None)
    if not getattr(stack, "image_prepull_enabled", False):
        return None
    from .images import IMAGES_NAME  # noqa: PLC0415

    namespace = str(getattr(stack, "images_namespace", "") or "").strip() or _plan_namespace(plan)
    return DetectionSpec(
        key="images.prepull",
        title="Image pre-pull DaemonSet",
        namespace=namespace,
        kind="daemonset",
        names=(IMAGES_NAME,),
        managed_namespace=True,
    )


def _inotify_spec(plan: Any) -> DetectionSpec | None:
    if not getattr(getattr(plan, "runtime", None), "inotify_enabled", False):
        return None
    from .operations import NODE_SYSCTL_NAME  # noqa: PLC0415

    return DetectionSpec(
        key="inotify",
        title="Node inotify limit DaemonSet",
        namespace=_plan_namespace(plan),
        kind="daemonset",
        names=(NODE_SYSCTL_NAME,),
        managed_namespace=True,
    )


def _gateway_instance_spec(plan: Any) -> DetectionSpec | None:
    gateway = getattr(plan, "gateway", None)
    provider = getattr(gateway, "provider", "") or ""
    name = str(getattr(gateway, "name", "") or "").strip()
    if not provider or provider == "gke" or not name:
        return None
    from llm_d_lens.model_service.gateway_providers import provider_spec  # noqa: PLC0415

    try:
        expected_class = provider_spec(provider).gateway_class
        expected_controller = provider_spec(provider).controller_name
    except ValueError:
        expected_class = None
        expected_controller = None
    stored_class = str(getattr(gateway, "gateway_class_name", "") or "").strip() or None
    return DetectionSpec(
        key="gateway.manifests",
        title="Shared inference Gateway",
        namespace=_gateway_namespace(plan),
        kind="gateway",
        object_name=name,
        preferred_name=stored_class or expected_class,
        controller_name=expected_controller,
        managed_namespace=True,
    )


def _gateway_authz_spec(plan: Any, *, cluster_id: str | None = None) -> DetectionSpec | None:
    """Existing Gateway ext_authz resources, detected read-only.

    An authz installed by earlier Lens code is reused when its Service and
    provider policy already exist, so the edit identity needs no write RBAC.
    """
    gateway = getattr(plan, "gateway", None)
    provider = getattr(gateway, "provider", "") or ""
    if not getattr(gateway, "authz_host", None) or provider == "gke":
        return None
    name = str(getattr(gateway, "name", "") or "").strip()
    if not name:
        return None
    if provider == "istio":
        api_group, resources = "networking.istio.io", ("envoyfilters", "destinationrules")
    elif provider == "envoy-ai-gateway":
        api_group, resources = "gateway.envoyproxy.io", ("securitypolicies",)
    elif provider == "agentgateway":
        api_group, resources = "agentgateway.dev", ("agentgatewaypolicies",)
    else:
        return None
    legacy_ids: tuple[str, ...] = ()
    if cluster_id:
        try:
            from .registry import legacy_authz_cluster_ids  # noqa: PLC0415

            legacy_ids = legacy_authz_cluster_ids(cluster_id)
        except Exception:  # noqa: BLE001 - alias reuse must not break detection
            legacy_ids = ()
    from llm_d_lens.model_service.gateway_ops import resolve_authz_endpoint  # noqa: PLC0415
    from llm_d_lens.model_service.gateway_providers import authz_tls_insecure_enabled  # noqa: PLC0415

    authz_host, authz_port = resolve_authz_endpoint(getattr(gateway, "authz_host", None))
    return DetectionSpec(
        key="gateway.authz",
        title="Gateway ext_authz",
        namespace=_gateway_namespace(plan),
        kind="authz",
        api_group=api_group,
        names=resources,
        preferred_name=f"{name}-authz",
        object_name=name,
        service_name_contains=("lens-authz",),
        legacy_cluster_ids=legacy_ids,
        managed_namespace=True,
        authz_host=authz_host,
        authz_port=authz_port,
        authz_tls_insecure=authz_tls_insecure_enabled(),
    )


def component_specs(plan: Any, *, cluster_id: str | None = None) -> tuple[DetectionSpec, ...]:
    """Every component this plan may install, in install order."""
    specs: list[DetectionSpec] = list(_gateway_specs(plan))
    inotify = _inotify_spec(plan)
    if inotify is not None:
        specs.append(inotify)
    gateway_instance = _gateway_instance_spec(plan)
    if gateway_instance is not None:
        specs.append(gateway_instance)
    gateway_authz = _gateway_authz_spec(plan, cluster_id=cluster_id)
    if gateway_authz is not None:
        specs.append(gateway_authz)
    specs.extend(_namespace_specs(plan))
    images_prepull = _images_prepull_spec(plan)
    if images_prepull is not None:
        specs.append(images_prepull)
    specs.extend(_gateway_crd_specs(plan))
    specs.extend(_stack_crd_specs(plan))
    lws_crds = _lws_crd_spec(plan)
    if lws_crds is not None:
        specs.append(lws_crds)
    gateway = getattr(plan, "gateway", None)
    provider = getattr(gateway, "provider", "") or ""
    stack = getattr(plan, "stack", None)
    if provider and provider != "gke":
        from llm_d_lens.versions import inference_payload_processor_version  # noqa: PLC0415

        specs.append(
            DetectionSpec(
                key="ipp",
                title="Inference Payload Processor",
                namespace=_gateway_namespace(plan),
                kind="deployment",
                required_version=(getattr(stack, "ipp_version", None) or inference_payload_processor_version()),
                name_contains=("payload-processor", "lens-ipp"),
                release_names=("lens-ipp",),
                service_name_contains=("payload-processor", "lens-ipp"),
                managed_namespace=True,
            )
        )
    if getattr(stack, "lws_enabled", False):
        from llm_d_lens.versions import lws_version as current_lws_version  # noqa: PLC0415

        specs.append(
            DetectionSpec(
                key="lws",
                title="LeaderWorkerSet",
                namespace=_plan_namespace(plan),
                kind="deployment",
                required_version=(getattr(stack, "lws_version", None) or current_lws_version()),
                selector=(("app.kubernetes.io/name", "lws"),),
                name_contains=("lws-controller", "lws"),
                release_names=("lws",),
                api_group="leaderworkerset.x-k8s.io",
                service_name_contains=("webhook",),
                upgradeable_namespace=True,
                owned_namespaces=tuple(
                    namespace for namespace in lws_owned_namespaces(plan) if namespace != _plan_namespace(plan)
                ),
                version_signal="lws",
            )
        )
    if getattr(stack, "keda_enabled", False):
        specs.append(
            DetectionSpec(
                key="keda",
                title="KEDA operator",
                namespace=_plan_namespace(plan),
                kind="deployment",
                names=("keda-operator",),
                selector=(("app.kubernetes.io/name", "keda-operator"),),
                api_group="keda.sh",
            )
        )
    specs.extend(_accelerator_specs(plan))
    nfd = _nfd_spec(plan)
    if nfd is not None:
        specs.append(nfd)
    nfd_rules = _nfd_rules_spec(plan)
    if nfd_rules is not None:
        specs.append(nfd_rules)
    specs.extend(_monitoring_specs(plan, cluster_id=cluster_id))
    return tuple(specs)


def versioned_component_keys() -> tuple[str, ...]:
    """Component keys whose pinned versions can be proven or upgraded."""
    return VERSIONED_COMPONENT_KEYS


def _versioned_requirement_from_spec(spec: DetectionSpec) -> VersionedComponentRequirement:
    return VersionedComponentRequirement(
        key=spec.key,
        kind=spec.kind,
        namespace=spec.namespace,
        required_version=spec.required_version,
        version_signal=spec.version_signal,
        upgradeable_namespace=spec.upgradeable_namespace,
        owned_namespaces=spec.owned_namespaces,
        required_crd_versions=_spec_required_crd_versions(spec),
        crd_versions=spec.crd_versions,
        crd_bundles=spec.crd_bundles,
        spec=spec,
    )


def versioned_component_requirements(plan: Any) -> dict[str, VersionedComponentRequirement]:
    """Current-pin requirements for every versioned component in ``plan``.

    Includes only the versioned keys present in :func:`component_specs` for the
    plan (for example ``gateway.crds`` is absent for a GKE Gateway and
    ``lws``/``lws.crds`` are absent when LWS is disabled).
    """
    specs = {spec.key: spec for spec in component_specs(plan)}
    requirements: dict[str, VersionedComponentRequirement] = {}
    for key in VERSIONED_COMPONENT_KEYS:
        spec = specs.get(key)
        if spec is None:
            continue
        requirements[key] = _versioned_requirement_from_spec(spec)
    return requirements


def namespace_read_resources(plan: Any, namespace: str) -> tuple[tuple[str, str], ...]:
    """``(api_group, resource)`` reads the edit identity needs in one plan namespace.

    Derived from the detection specs whose namespace matches, so a component
    Lens owns there is detected with namespace-scoped reads instead of an
    unreadable cluster-wide list. Only read verbs are implied; secrets are
    deliberately not included.
    """
    if not namespace:
        return ()
    specs = component_specs(plan)
    if not any(spec.namespace == namespace for spec in specs):
        return ()
    resources: set[tuple[str, str]] = set(_LENS_NAMESPACE_READ_RESOURCES)
    if any(spec.kind == "monitoring" and spec.namespace == namespace for spec in specs):
        resources.update(_MONITORING_LENS_NAMESPACE_READ_RESOURCES)
    if any(spec.kind == "servicemonitor" and spec.namespace == namespace for spec in specs):
        resources.add(("monitoring.coreos.com", "servicemonitors"))
    # The ext_authz policy embeds the Lens cluster id; detecting a stale policy
    # needs a namespace-scoped read of the provider's policy resource.
    for spec in specs:
        if spec.kind == "authz" and spec.namespace == namespace and spec.api_group:
            resources.update((spec.api_group, resource) for resource in spec.names)
    return tuple(sorted(resources))


def lens_namespace_read_resources(plan: Any, namespace: str) -> tuple[tuple[str, str], ...]:
    """Backward-compatible alias for :func:`namespace_read_resources`."""
    return namespace_read_resources(plan, namespace)


def operation_component_key(operation: Any) -> str | None:
    """Map an operation to the detection component it installs (if any)."""
    explicit = getattr(operation, "component_key", None)
    if explicit:
        return str(explicit)
    operation_id = str(getattr(operation, "id", ""))
    if operation_id.startswith("gateway.provider."):
        provider = getattr(operation, "component_provider", None)
        return f"gateway:{provider}" if provider else None
    if operation_id == "gateway.ipp":
        return "ipp"
    if operation_id == "lws.controller":
        return "lws"
    if operation_id == "monitoring.stack":
        return "monitoring"
    if operation_id == "monitoring.grafana":
        return "monitoring.grafana"
    if operation_id.startswith("monitoring.accelerator.") and operation_id.endswith(".monitor"):
        provider_id = operation_id[len("monitoring.accelerator.") : -len(".monitor")]
        return f"monitor:{provider_id}"
    if operation_id.startswith("monitoring.accelerator."):
        return f"exporter:{operation_id[len('monitoring.accelerator.') :]}"
    if operation_id.startswith("accelerator.nvidia.") or operation_id.startswith("accelerator.intel."):
        return str(getattr(operation, "component_key", "") or "") or None
    return None


def _version_or_error(
    spec: DetectionSpec,
    namespace: str,
    version: str | None,
    *,
    healthy: bool,
    reason: str | None = None,
    version_source: str | None = None,
) -> ComponentDetection:
    if spec.always_install:
        # Monitoring is always installed by Lens in the lens namespace; a
        # readable, healthy Prometheus there is simply Lens' own earlier install.
        return ComponentDetection(
            key=spec.key,
            title=spec.title,
            state=COMPONENT_STATE_SKIPPED,
            namespace=namespace,
            required_version=spec.required_version,
        )
    if spec.managed_namespace:
        # Lens owns this component in its own namespace. A healthy copy at the
        # required version is reused; anything else is reinstalled/upgraded
        # there instead of being treated as a foreign component error.
        if healthy and _versions_match(version, spec.required_version):
            return ComponentDetection(
                key=spec.key,
                title=spec.title,
                state=COMPONENT_STATE_SKIPPED,
                namespace=namespace,
                version=version,
                required_version=spec.required_version,
            )
        return ComponentDetection(
            key=spec.key,
            title=spec.title,
            state=COMPONENT_STATE_ABSENT,
            namespace=namespace,
            required_version=spec.required_version,
            detail=(f"Lens manages {spec.title} in namespace {namespace}; it will be installed or upgraded there."),
        )
    if spec.upgradeable_namespace and namespace in (spec.namespace, *spec.owned_namespaces):
        # Lens manages this component in its plan namespace and may upgrade an
        # older copy there. Unproven or unreadable versions remain usable but
        # unverified instead of blocking the user; external namespaces keep the
        # fail-closed foreign component rules below.
        unverified_metadata = _component_version_metadata(False, version_source)
        if spec.required_version is None:
            if healthy:
                return ComponentDetection(
                    key=spec.key,
                    title=spec.title,
                    state=COMPONENT_STATE_SKIPPED,
                    namespace=namespace,
                    version=version,
                    required_version=spec.required_version,
                    metadata=unverified_metadata,
                )
            return ComponentDetection(
                key=spec.key,
                title=spec.title,
                state=COMPONENT_STATE_UNHEALTHY,
                namespace=namespace,
                version=version,
                required_version=spec.required_version,
                detail=f"{spec.title} in namespace {namespace} is not working normally: {reason or 'not ready'}.",
                metadata=unverified_metadata,
            )
        if version is None:
            if healthy:
                return ComponentDetection(
                    key=spec.key,
                    title=spec.title,
                    state=COMPONENT_STATE_SKIPPED,
                    namespace=namespace,
                    required_version=spec.required_version,
                    detail=(
                        f"{spec.title} in namespace {namespace} exists, but its version could not be verified; "
                        "the component is reused unverified."
                    ),
                    metadata=unverified_metadata,
                )
            return ComponentDetection(
                key=spec.key,
                title=spec.title,
                state=COMPONENT_STATE_UNHEALTHY,
                namespace=namespace,
                required_version=spec.required_version,
                detail=f"{spec.title} in namespace {namespace} is not working normally: {reason or 'not ready'}.",
                metadata=unverified_metadata,
            )
        comparison = _compare_versions(version, spec.required_version)
        if comparison is None:
            return ComponentDetection(
                key=spec.key,
                title=spec.title,
                state=COMPONENT_STATE_VERSION_MISMATCH,
                namespace=namespace,
                version=version,
                required_version=spec.required_version,
                detail=(
                    f"{spec.title} is installed in namespace {namespace} at version {version}, "
                    f"which Lens cannot compare with required {spec.required_version}. "
                    "Lens never downgrades an existing component."
                ),
                metadata=unverified_metadata,
            )
        if comparison < 0:
            return ComponentDetection(
                key=spec.key,
                title=spec.title,
                state=COMPONENT_STATE_OUTDATED,
                namespace=namespace,
                version=version,
                required_version=spec.required_version,
                detail=(
                    f"{spec.title} in namespace {namespace} has installed version {version}; "
                    f"Lens requires {spec.required_version} and will upgrade it."
                ),
                metadata=unverified_metadata,
            )
        if comparison > 0:
            return ComponentDetection(
                key=spec.key,
                title=spec.title,
                state=COMPONENT_STATE_VERSION_MISMATCH,
                namespace=namespace,
                version=version,
                required_version=spec.required_version,
                detail=(
                    f"{spec.title} is installed in namespace {namespace} at version {version}, "
                    f"which is newer than Lens requires ({spec.required_version}). "
                    "Lens never downgrades an existing component."
                ),
                metadata=unverified_metadata,
            )
        if not healthy:
            return ComponentDetection(
                key=spec.key,
                title=spec.title,
                state=COMPONENT_STATE_UNHEALTHY,
                namespace=namespace,
                version=version,
                required_version=spec.required_version,
                detail=f"{spec.title} in namespace {namespace} is not working normally: {reason or 'not ready'}.",
                metadata=unverified_metadata,
            )
        return ComponentDetection(
            key=spec.key,
            title=spec.title,
            state=COMPONENT_STATE_SKIPPED,
            namespace=namespace,
            version=version,
            required_version=spec.required_version,
            metadata=_component_version_metadata(True, version_source),
        )
    if version is None and spec.required_version is not None:
        return ComponentDetection(
            key=spec.key,
            title=spec.title,
            state=COMPONENT_STATE_VERSION_UNKNOWN,
            namespace=namespace,
            required_version=spec.required_version,
            detail=(
                f"{spec.title} exists in namespace {namespace}, but its version cannot be read. "
                "Ask an administrator to confirm the version before Lens uses it."
            ),
        )
    if not _versions_match(version, spec.required_version):
        return ComponentDetection(
            key=spec.key,
            title=spec.title,
            state=COMPONENT_STATE_VERSION_MISMATCH,
            namespace=namespace,
            version=version,
            required_version=spec.required_version,
            detail=(
                f"{spec.title} is installed in namespace {namespace} at version {version}, "
                f"but Lens requires {spec.required_version}. Lens never upgrades an existing component."
            ),
        )
    if not healthy:
        return ComponentDetection(
            key=spec.key,
            title=spec.title,
            state=COMPONENT_STATE_UNHEALTHY,
            namespace=namespace,
            version=version,
            required_version=spec.required_version,
            detail=f"{spec.title} in namespace {namespace} is not working normally: {reason or 'not ready'}.",
        )
    metadata = (
        _component_version_metadata(True, version_source)
        if spec.version_signal is not None or spec.upgradeable_namespace
        else {}
    )
    return ComponentDetection(
        key=spec.key,
        title=spec.title,
        state=COMPONENT_STATE_SKIPPED,
        namespace=namespace,
        version=version,
        required_version=spec.required_version,
        metadata=metadata,
    )


async def _service_endpoints_ready(
    inventory: _Inventory,
    namespace: str,
    name_contains: Sequence[str],
    *,
    namespaced: bool = False,
) -> tuple[bool, str | None]:
    if not name_contains:
        return True, None
    services = await inventory.load_services_in(namespace) if namespaced else await inventory.load_services()
    endpoints = await inventory.load_endpoints_in(namespace) if namespaced else await inventory.load_endpoints()
    if services is None or endpoints is None:
        return True, None
    matched = [
        str((item.get("metadata") or {}).get("name") or "")
        for item in services
        if str((item.get("metadata") or {}).get("namespace") or "") == namespace
        and any(token in str((item.get("metadata") or {}).get("name") or "").lower() for token in name_contains)
    ]
    if not matched:
        return True, None
    ready = {
        str((item.get("metadata") or {}).get("name") or "")
        for item in endpoints
        if str((item.get("metadata") or {}).get("namespace") or "") == namespace
        and any((subset or {}).get("addresses") for subset in (item.get("subsets") or ()))
    }
    return (any(name in ready for name in matched), "its Service has no ready endpoints")


async def _detect_workload(inventory: _Inventory, spec: DetectionSpec, *, daemonset: bool) -> ComponentDetection:
    namespaced = bool(spec.managed_namespace)
    if daemonset:
        items = await inventory.load_daemonsets_in(spec.namespace) if namespaced else await inventory.load_daemonsets()
    else:
        items = (
            await inventory.load_deployments_in(spec.namespace) if namespaced else await inventory.load_deployments()
        )
    kind = "DaemonSets" if daemonset else "Deployments"
    fallback_namespaced = False
    if items is None and spec.upgradeable_namespace and not namespaced:
        # The edit identity may only read the plan namespace. Retry there;
        # restricted reads never prove absence of a cluster-wide component.
        fallback_namespaced = True
        items = (
            await inventory.load_daemonsets_in(spec.namespace)
            if daemonset
            else await inventory.load_deployments_in(spec.namespace)
        )
        if not items:
            return ComponentDetection(
                key=spec.key,
                title=spec.title,
                state=COMPONENT_STATE_UNKNOWN,
                namespace=spec.namespace,
                required_version=spec.required_version,
                detail=_unknown_detail(spec, kind),
                metadata={"versionVerified": False},
            )
    if items is None:
        # The edit identity may be unable to list workloads cluster-wide. A
        # served provider API group is evidence the component exists; it is
        # never reported absent just because the workload read is forbidden.
        groups = await inventory.load_api_groups() if spec.api_group else None
        if spec.api_group and groups is not None and spec.api_group in groups:
            return ComponentDetection(
                key=spec.key,
                title=spec.title,
                state=COMPONENT_STATE_SKIPPED,
                namespace=spec.namespace,
                required_version=spec.required_version,
                detail=(
                    f"The {spec.api_group} API group is served; the workload itself is unreadable with this kubeconfig."
                ),
            )
        return ComponentDetection(
            key=spec.key,
            title=spec.title,
            state=COMPONENT_STATE_UNKNOWN,
            namespace=spec.namespace,
            required_version=spec.required_version,
            detail=_unknown_detail(spec, kind),
        )

    def _in_scope(item: Mapping[str, Any]) -> bool:
        if not (spec.managed_namespace or fallback_namespaced):
            return True
        item_namespace = str((item.get("metadata") or {}).get("namespace") or spec.namespace)
        return item_namespace == spec.namespace

    matched = [item for item in items if _in_scope(item) and _matches_workload(item, spec)]
    if not matched:
        if fallback_namespaced:
            return ComponentDetection(
                key=spec.key,
                title=spec.title,
                state=COMPONENT_STATE_UNKNOWN,
                namespace=spec.namespace,
                required_version=spec.required_version,
                detail=_unknown_detail(spec, kind),
                metadata={"versionVerified": False},
            )
        return ComponentDetection(
            key=spec.key,
            title=spec.title,
            state=COMPONENT_STATE_ABSENT,
            namespace=spec.namespace,
            required_version=spec.required_version,
        )
    item = matched[0]
    if spec.upgradeable_namespace:
        # The plan namespace and any legacy Lens-owned namespace are both
        # upgradable in place. A duplicate across owned namespaces is ambiguous
        # and must fail closed before reading any version. Gate on the
        # upgradeable flag (not on the alternate namespace list) so a plan
        # whose lens namespace is already the legacy namespace still prefers
        # its owned copy over an external match.
        owned_scope = {spec.namespace, *spec.owned_namespaces}
        owned_matches = [
            candidate
            for candidate in matched
            if str((candidate.get("metadata") or {}).get("namespace") or spec.namespace) in owned_scope
        ]
        owned_namespaces_found = sorted(
            {str((candidate.get("metadata") or {}).get("namespace") or spec.namespace) for candidate in owned_matches}
        )
        if len(owned_namespaces_found) > 1:
            return ComponentDetection(
                key=spec.key,
                title=spec.title,
                state=COMPONENT_STATE_UNHEALTHY,
                namespace=spec.namespace,
                required_version=spec.required_version,
                detail=(
                    f"{spec.title} controllers exist in multiple Lens-owned namespaces "
                    f"({', '.join(owned_namespaces_found)}); remove the duplicate before upgrading."
                ),
                metadata={"versionVerified": False},
            )
        if owned_matches:
            owned_matches.sort(
                key=lambda candidate: (
                    str((candidate.get("metadata") or {}).get("namespace") or spec.namespace),
                    str((candidate.get("metadata") or {}).get("name") or ""),
                )
            )
            item = owned_matches[0]
    namespace = str((item.get("metadata") or {}).get("namespace") or spec.namespace)
    ready, reason = _daemonset_ready(item) if daemonset else _deployment_ready(item)
    version: str | None = None
    version_source: str | None = None
    if spec.version_signal == "lws":
        label_version = _workload_label_version(item, keys=("app.kubernetes.io/version",))
        if label_version:
            version, version_source = label_version, LWS_DEPLOYMENT_LABEL_SOURCE
        else:
            releases = await inventory.load_releases_in(namespace)
            release_version = _helm_release_version(
                releases,
                spec,
                namespace,
                require_namespace=True,
                app_version_only=True,
            )
            if release_version:
                version, version_source = release_version, LWS_HELM_RELEASE_SOURCE
            else:
                image_version = _workload_image_version(item)
                if image_version:
                    version, version_source = image_version, LWS_IMAGE_TAG_SOURCE
    else:
        releases = await (inventory.load_releases_in(namespace) if namespaced else inventory.load_releases())
        version = _helm_release_version(releases, spec, namespace) or _workload_version(item)
    if version is None and spec.version_signal is None:
        crds = await inventory.load_crds()
        for crd in crds or ():
            crd_name = str((crd.get("metadata") or {}).get("name") or "")
            if spec.api_group and spec.api_group in crd_name:
                version = _crd_version(crd, crd_name or None)
                if version:
                    break
    if ready:
        endpoints_ok, endpoints_reason = await _service_endpoints_ready(
            inventory, namespace, spec.service_name_contains, namespaced=namespaced or fallback_namespaced
        )
        if not endpoints_ok:
            ready, reason = False, endpoints_reason
    if ready and spec.api_group:
        groups = await inventory.load_api_groups()
        if groups is not None and spec.api_group not in groups:
            ready, reason = False, f"the {spec.api_group} API group is not served"
    if ready:
        pods = await (inventory.load_pods_in(namespace) if namespaced or fallback_namespaced else inventory.load_pods())
        restart = _restart_reason(
            item,
            pods,
            kind="DaemonSet" if daemonset else "Deployment",
        )
        if restart:
            ready, reason = False, restart
    return _version_or_error(
        spec,
        namespace,
        version,
        healthy=ready,
        reason=reason,
        version_source=version_source,
    )


async def _detect_servicemonitor(inventory: _Inventory, spec: DetectionSpec) -> ComponentDetection:
    items = (
        await inventory.load_servicemonitors_in(spec.namespace)
        if spec.managed_namespace
        else await inventory.load_servicemonitors()
    )
    if items is None:
        return ComponentDetection(
            key=spec.key,
            title=spec.title,
            state=COMPONENT_STATE_UNKNOWN,
            namespace=spec.namespace,
            detail=_unknown_detail(spec, "ServiceMonitors"),
        )
    wanted = set(spec.names)
    for item in items:
        metadata = item.get("metadata") or {}
        if metadata.get("namespace") not in (None, "", spec.namespace):
            continue
        if wanted and str(metadata.get("name") or "") not in wanted:
            continue
        return ComponentDetection(
            key=spec.key,
            title=spec.title,
            state=COMPONENT_STATE_SKIPPED,
            namespace=spec.namespace,
            detail=f"Existing ServiceMonitor {spec.namespace}/{metadata.get('name')} reuses the scrape config.",
        )
    return ComponentDetection(
        key=spec.key,
        title=spec.title,
        state=COMPONENT_STATE_ABSENT,
        namespace=spec.namespace,
        detail=f"ServiceMonitor {spec.namespace}/{', '.join(sorted(wanted))} is missing; Lens recreates it.",
    )


def _component_env_var(key: str) -> str:
    """The shell variable ``lens_component_decide`` reads for a component override."""
    return "LENS_COMPONENT_" + re.sub(r"[^A-Za-z0-9]+", "_", key).upper()


def _gateway_class_without_control_plane(spec: DetectionSpec, class_name: str, namespace: str) -> ComponentDetection:
    """Single policy switch for ``class present, lists readable, no control plane``.

    A stale GatewayClass must not silently trigger an install: report the
    version-unknown error state so the admin script stops before the provider
    install and the operator can either confirm removal (override the component
    to ``absent``) or point Lens at the managed/remote control plane.
    """
    control_plane = (spec.name_contains or (spec.title.lower(),))[0]
    env_var = _component_env_var(spec.key)
    return ComponentDetection(
        key=spec.key,
        title=spec.title,
        state=COMPONENT_STATE_VERSION_UNKNOWN,
        namespace=namespace,
        required_version=spec.required_version,
        detail=(
            f"GatewayClass {class_name} exists but no {control_plane} control plane was found in this cluster. "
            f"If {spec.title} was removed, rerun with {env_var}=absent to install it; "
            "if a managed or remote control plane serves it, ask the platform owner."
        ),
    )


def _stale_istio_webhook_detail(entries: Sequence[tuple[str, str, str, str]]) -> str:
    summaries = ", ".join(f"{kind} {config} -> {target} ({reason})" for kind, config, target, reason in entries)
    commands: list[str] = []
    seen: set[tuple[str, str]] = set()
    for kind, config, _target, _reason in entries:
        if (kind, config) in seen:
            continue
        seen.add((kind, config))
        commands.append(f"kubectl delete {kind} {config}")
    return (
        "Stale Istio webhook configurations target missing objects and would reject the administrator apply: "
        f"{summaries}. Verify they are stale, then delete them: {'; '.join(commands)}. "
        "Re-run with LENS_ALLOW_STALE_ISTIO_WEBHOOKS=1 to skip this check after verifying."
    )


async def _stale_istio_webhook_entries(
    inventory: _Inventory, spec: DetectionSpec
) -> list[tuple[str, str, str, str]] | None:
    """Return stale Istio webhook targets, or ``None`` when they are unreadable."""
    validating = await inventory.load_validating_webhooks()
    mutating = await inventory.load_mutating_webhooks()
    if validating is None or mutating is None:
        return None
    entries: list[tuple[str, str, str, str]] = []
    for kind, configs in (
        ("validatingwebhookconfiguration", validating),
        ("mutatingwebhookconfiguration", mutating),
    ):
        for config in configs:
            metadata = config.get("metadata") or {}
            config_name = str(metadata.get("name") or "")
            webhooks = config.get("webhooks") or []
            if "istio" not in config_name.lower() and not any(
                "istio" in str(webhook.get("name") or "").lower() for webhook in webhooks
            ):
                continue
            for webhook in webhooks:
                service = (webhook.get("clientConfig") or {}).get("service") or {}
                namespace = str(service.get("namespace") or "")
                name = str(service.get("name") or "")
                if not namespace or not name:
                    continue
                if namespace == spec.namespace and name == "istiod":
                    # The Lens install owns this target; it will exist after install.
                    continue
                namespace_exists = await inventory.namespace_exists(namespace)
                if namespace_exists is None:
                    continue
                if namespace_exists is False:
                    entries.append((kind, config_name, f"{namespace}/{name}", f"namespace {namespace} not found"))
                    continue
                services = await inventory.load_services_in(namespace)
                if services is None:
                    continue
                if not any(str((item.get("metadata") or {}).get("name") or "") == name for item in services):
                    entries.append((kind, config_name, f"{namespace}/{name}", f"service {namespace}/{name} not found"))
    return entries


async def _detect_gatewayclass(inventory: _Inventory, spec: DetectionSpec) -> ComponentDetection:
    if spec.key == "gateway:istio":
        stale = await _stale_istio_webhook_entries(inventory, spec)
        if stale:
            return ComponentDetection(
                key=spec.key,
                title=spec.title,
                state=COMPONENT_STATE_VERSION_UNKNOWN,
                namespace=spec.namespace,
                required_version=spec.required_version,
                detail=_stale_istio_webhook_detail(stale),
            )
    gatewayclasses = await inventory.load_gatewayclasses()
    if gatewayclasses is None:
        if spec.object_name:
            gateways = await inventory.load_gateways_in(spec.namespace)
            for item in gateways or ():
                if str((item.get("metadata") or {}).get("name") or "") != spec.object_name:
                    continue
                if not _gateway_matches_expected(item, spec.preferred_name):
                    continue
                if not (_condition_true(item, "Accepted") and _condition_true(item, "Programmed")):
                    continue
                return ComponentDetection(
                    key=spec.key,
                    title=spec.title,
                    state=COMPONENT_STATE_SKIPPED,
                    namespace=spec.namespace,
                    detail=(
                        f"Existing Accepted and Programmed Gateway {spec.namespace}/{spec.object_name} "
                        "proves the provider is installed; Lens reuses it without reinstalling."
                    ),
                )
        return ComponentDetection(
            key=spec.key,
            title=spec.title,
            state=COMPONENT_STATE_UNKNOWN,
            namespace=spec.namespace,
            required_version=spec.required_version,
            detail=_unknown_detail(spec, "GatewayClasses"),
        )
    matched = [
        item
        for item in gatewayclasses
        if str((item.get("spec") or {}).get("controllerName") or "") == spec.controller_name
    ]
    if not matched:
        return ComponentDetection(
            key=spec.key,
            title=spec.title,
            state=COMPONENT_STATE_ABSENT,
            namespace=spec.namespace,
            required_version=spec.required_version,
        )
    # Envoy Gateway and Envoy AI Gateway can share a controller name; prefer
    # the GatewayClass named for this provider instead of whichever sorts first.
    wanted_names = {str(spec.preferred_name).lower()} if spec.preferred_name else set()
    matched.sort(
        key=lambda item: (
            str((item.get("metadata") or {}).get("name") or "").lower() not in wanted_names,
            str((item.get("metadata") or {}).get("name") or ""),
        )
    )
    item = matched[0]
    class_name = str((item.get("metadata") or {}).get("name") or "")
    deployments = await inventory.load_deployments()
    statefulsets = await inventory.load_statefulsets()
    daemonsets = await inventory.load_daemonsets()
    namespace = spec.namespace
    workload = None
    if deployments is None or statefulsets is None or daemonsets is None:
        # A class alone is not proof: every control-plane list must have
        # succeeded before absence can be trusted.
        return ComponentDetection(
            key=spec.key,
            title=spec.title,
            state=COMPONENT_STATE_UNKNOWN,
            namespace=namespace,
            required_version=spec.required_version,
            detail=_unknown_detail(spec, "control-plane workloads"),
        )
    workloads = [*deployments, *statefulsets, *daemonsets]
    matching_workloads = [candidate for candidate in workloads if _matches_workload(candidate, spec)]
    # Prefer the most specific signature (for example "ai-gateway" over
    # "envoy-gateway" when both providers are installed).
    tokens = [token.lower() for token in spec.name_contains]
    matching_workloads.sort(
        key=lambda candidate: min(
            (
                index
                for index, token in enumerate(tokens)
                if token in str((candidate.get("metadata") or {}).get("name") or "").lower()
            ),
            default=len(tokens),
        )
    )
    if matching_workloads:
        workload = matching_workloads[0]
        namespace = str((workload.get("metadata") or {}).get("namespace") or namespace)
    releases = await inventory.load_releases()
    release_version, release_namespace = _helm_release_match(releases, spec)
    version: str | None = None
    if workload is not None:
        version = _workload_version(workload)
        if version is None:
            same_report_version, same_report_namespace = _helm_release_match(releases, spec, namespace)
            if same_report_version:
                version = same_report_version
                namespace = same_report_namespace or namespace
            else:
                version = release_version
    elif release_namespace or release_version:
        # A Helm release named for the provider counts as a control plane even
        # when its Deployment is not visible.
        namespace = release_namespace or namespace
        version = release_version
    else:
        # A controller Service can outlive its workload. Treat it as presence
        # but leave the version unknown so the result stays fail-closed.
        services = await inventory.load_services()
        service_namespace = None
        service_tokens = [token.lower() for token in spec.service_name_contains]
        if services is not None and service_tokens:
            for service in services:
                metadata = service.get("metadata") or {}
                name = str(metadata.get("name") or "").lower()
                if any(_service_name_matches(name, token) for token in service_tokens):
                    service_namespace = str(metadata.get("namespace") or "") or spec.namespace
                    break
        if service_namespace:
            namespace = service_namespace
            version = None
        else:
            return _gateway_class_without_control_plane(spec, class_name, spec.namespace)
    controller_namespace = None
    if spec.key == "gateway:envoy-ai-gateway":
        for candidate in deployments:
            metadata = candidate.get("metadata") or {}
            name = str(metadata.get("name") or "").lower()
            candidate_namespace = str(metadata.get("namespace") or "")
            # Envoy Gateway ships the controller Deployment as
            # ``envoy-gateway`` in newer charts and ``eg``/``eg-controller``
            # in others; both live in the eg controller namespace.
            if "envoy-gateway" in name or name in {"eg", "eg-controller"}:
                controller_namespace = candidate_namespace or None
                if controller_namespace:
                    break
        if controller_namespace is None and releases is not None:
            for release in releases:
                if str(release.get("name") or "").lower() == "eg":
                    controller_namespace = str(release.get("namespace") or "") or None
                    if controller_namespace:
                        break
    result = _version_or_error(
        spec,
        namespace,
        version,
        healthy=_condition_accepted(item),
        reason="its GatewayClass is not Accepted",
    )
    result.controller_namespace = controller_namespace
    return result


async def _detect_node_labels(inventory: _Inventory, spec: DetectionSpec) -> ComponentDetection:
    nodes = await inventory.load_nodes()
    if nodes is None:
        return ComponentDetection(
            key=spec.key,
            title=spec.title,
            state=COMPONENT_STATE_UNKNOWN,
            namespace=spec.namespace,
            required_version=spec.required_version,
            detail=_unknown_detail(spec, "nodes"),
        )
    required = tuple(spec.node_labels)
    if not required:
        return ComponentDetection(
            key=spec.key,
            title=spec.title,
            state=COMPONENT_STATE_SKIPPED,
            namespace=spec.namespace,
        )
    if any(all(_labels(node).get(key) == value for key, value in required) for node in (nodes or ())):
        return ComponentDetection(
            key=spec.key,
            title=spec.title,
            state=COMPONENT_STATE_SKIPPED,
            namespace=spec.namespace,
            detail="The profile's node labels are present.",
        )
    return ComponentDetection(
        key=spec.key,
        title=spec.title,
        state=COMPONENT_STATE_ABSENT,
        namespace=spec.namespace,
        detail="The profile's NodeFeatureRules are not applied yet.",
    )


async def _detect_nfd(inventory: _Inventory, spec: DetectionSpec) -> ComponentDetection:
    daemonsets = await inventory.load_daemonsets()
    deployments = await inventory.load_deployments()
    if daemonsets is None and deployments is None:
        groups = await inventory.load_api_groups() if spec.api_group else None
        if spec.api_group and groups is not None and spec.api_group in groups:
            return ComponentDetection(
                key=spec.key,
                title=spec.title,
                state=COMPONENT_STATE_SKIPPED,
                namespace=spec.namespace,
                required_version=spec.required_version,
                detail=(
                    f"The {spec.api_group} API group is served; Node Feature Discovery workloads are "
                    "unreadable with this kubeconfig."
                ),
            )
        return ComponentDetection(
            key=spec.key,
            title=spec.title,
            state=COMPONENT_STATE_UNKNOWN,
            namespace=spec.namespace,
            required_version=spec.required_version,
            detail=_unknown_detail(spec, "NFD workloads"),
        )
    workers = [
        item
        for item in (daemonsets or ())
        if any(token in str((item.get("metadata") or {}).get("name") or "").lower() for token in spec.name_contains)
    ]
    if not workers:
        return ComponentDetection(
            key=spec.key,
            title=spec.title,
            state=COMPONENT_STATE_ABSENT,
            namespace=spec.namespace,
            required_version=spec.required_version,
        )
    item = workers[0]
    namespace = str((item.get("metadata") or {}).get("namespace") or spec.namespace)
    ready, reason = _daemonset_ready(item)
    if not ready:
        return ComponentDetection(
            key=spec.key,
            title=spec.title,
            state=COMPONENT_STATE_UNHEALTHY,
            namespace=namespace,
            required_version=spec.required_version,
            detail=f"Node Feature Discovery in namespace {namespace} is not working normally: {reason}.",
        )
    masters = [
        candidate
        for candidate in (deployments or ())
        if str((candidate.get("metadata") or {}).get("namespace") or "") == namespace
        and any(
            token in str((candidate.get("metadata") or {}).get("name") or "").lower()
            for token in _NFD_MASTER_NAME_CONTAINS
        )
    ]
    for master in masters:
        master_ready, master_reason = _deployment_ready(master)
        if not master_ready:
            return ComponentDetection(
                key=spec.key,
                title=spec.title,
                state=COMPONENT_STATE_UNHEALTHY,
                namespace=namespace,
                required_version=spec.required_version,
                detail=(
                    f"Node Feature Discovery master in namespace {namespace} is not working normally: {master_reason}."
                ),
            )
    return ComponentDetection(
        key=spec.key,
        title=spec.title,
        state=COMPONENT_STATE_SKIPPED,
        namespace=namespace,
        required_version=spec.required_version,
    )


def _monitoring_selector_labels(prometheus: Mapping[str, Any]) -> dict[str, Any]:
    """Extract the monitor selectors an existing Prometheus uses.

    A reused platform stack (for example kube-prometheus-stack released as
    ``monitoring``) normally selects only monitors labelled ``release=monitoring``.
    Lens copies any common label so its ServiceMonitors/PodMonitors are scraped.
    """
    spec = prometheus.get("spec") or {}
    selectors = {
        "serviceMonitor": spec.get("serviceMonitorSelector"),
        "podMonitor": spec.get("podMonitorSelector"),
    }
    per_kind: dict[str, dict[str, str]] = {}
    common: dict[str, str] | None = None
    unsupported_expression = False
    for kind, selector in selectors.items():
        match_labels = selector.get("matchLabels") if isinstance(selector, Mapping) else None
        labels = {
            str(key): str(value)
            for key, value in (match_labels.items() if isinstance(match_labels, Mapping) else ())
            if key
        }
        expressions = selector.get("matchExpressions") if isinstance(selector, Mapping) else None
        for expression in expressions or ():
            if not isinstance(expression, Mapping):
                continue
            key = str(expression.get("key") or "")
            operator = str(expression.get("operator") or "")
            values = expression.get("values")
            if key and operator == "In" and isinstance(values, list) and len(values) == 1:
                labels.setdefault(key, str(values[0]))
            else:
                unsupported_expression = True
        per_kind[kind] = labels
        if common is None:
            common = dict(labels)
        else:
            common = {key: value for key, value in common.items() if labels.get(key) == value}
    metadata: dict[str, Any] = {}
    if common:
        metadata["monitorLabels"] = common
    for kind, labels in per_kind.items():
        if labels:
            metadata[f"{kind}Labels"] = labels
    if unsupported_expression:
        metadata["monitorSelectorExpressionsUnsupported"] = True
    for kind in ("serviceMonitorNamespaceSelector", "podMonitorNamespaceSelector"):
        namespace_selector = spec.get(kind)
        if isinstance(namespace_selector, Mapping) and namespace_selector:
            metadata[kind] = dict(namespace_selector)
    return metadata


def _monitoring_reuse_warning(metadata: Mapping[str, Any]) -> str | None:
    """Non-blocking warning when a reused Prometheus may not select Lens monitors."""
    if metadata.get("monitorSelectorExpressionsUnsupported"):
        return (
            "The existing Prometheus uses selector expressions Lens cannot copy exactly; "
            "Lens monitors are labelled with the single-value matches and may need an administrator check."
        )
    for key in ("serviceMonitorNamespaceSelector", "podMonitorNamespaceSelector"):
        selector = metadata.get(key)
        if isinstance(selector, Mapping) and selector:
            return (
                "The existing Prometheus restricts monitor namespaces; Lens monitors outside those "
                "namespaces may not be scraped. Lens labels them for the discovered selectors."
            )
    return None


async def _prometheus_workload_ready(
    inventory: _Inventory, namespace: str, *, namespaced: bool = False
) -> tuple[bool, str | None]:
    """Fallback health check when no Prometheus CR is readable in the namespace."""
    if namespaced:
        loaders = (
            (inventory.load_statefulsets_in, "StatefulSet", _statefulset_ready),
            (inventory.load_deployments_in, "Deployment", _deployment_ready),
        )
    else:
        loaders = (
            (inventory.load_statefulsets, "StatefulSet", _statefulset_ready),
            (inventory.load_deployments, "Deployment", _deployment_ready),
        )
    for loader, label, ready_fn in loaders:
        items = await (loader(namespace) if namespaced else loader())
        if items is None:
            continue
        for item in items:
            metadata = item.get("metadata") or {}
            if str(metadata.get("namespace") or "") != namespace:
                continue
            if "prometheus" not in str(metadata.get("name") or "").lower():
                continue
            ready, reason = ready_fn(item)
            if ready:
                return True, None
            return False, f"{label} {metadata.get('name')} is not ready: {reason or 'not ready'}"
    return False, None


def _statefulset_ready(item: Mapping[str, Any]) -> tuple[bool, str | None]:
    status = item.get("status") or {}
    desired = int((item.get("spec") or {}).get("replicas", 1) or 1)
    ready = int(status.get("readyReplicas") or 0)
    if ready >= desired:
        return True, None
    return False, f"{ready}/{desired} ready replicas"


def _monitoring_namespace_is_protected(namespace: str) -> bool:
    from .plan import PROTECTED_LENS_NAMESPACES  # noqa: PLC0415 - avoids an import cycle

    return namespace in PROTECTED_LENS_NAMESPACES


def _container_sidecar_values(container: Mapping[str, Any]) -> dict[str, str]:
    values: dict[str, str] = {}
    for item in container.get("env") or ():
        if not isinstance(item, Mapping):
            continue
        env_name = str(item.get("name") or "").upper()
        env_value = item.get("value")
        if env_name and isinstance(env_value, str):
            values.setdefault(env_name, env_value)
    for arg in container.get("args") or ():
        text = str(arg)
        if not text.startswith("--"):
            continue
        key, _, value = text[2:].partition("=")
        values.setdefault(key.replace("-", "_").upper(), value)
    return values


def _grafana_dashboard_metadata(deployment: Mapping[str, Any]) -> dict[str, Any]:
    """Discover the *dashboard* sidecar label/namespace from an existing Grafana.

    kube-prometheus-stack runs two k8s-sidecar containers (datasources and
    dashboards). The dashboard sidecar is identified by its container name or,
    when names are ambiguous, by being the only container that sets
    ``LABEL``/``--label``. Datasource-sidecar values are never used.
    """
    pod_spec = ((deployment.get("spec") or {}).get("template") or {}).get("spec") or {}
    candidates: list[tuple[int, dict[str, str]]] = []
    labelled: list[dict[str, str]] = []
    for container in pod_spec.get("containers") or ():
        if not isinstance(container, Mapping):
            continue
        name = str(container.get("name") or "").lower()
        values = _container_sidecar_values(container)
        has_label = bool(values.get("LABEL") or values.get("SIDECAR_DASHBOARDS_LABEL"))
        if "datasource" in name:
            continue
        if "dashboard" in name:
            candidates.append((0, values))
        elif has_label or values.get("FOLDER_ANNOTATION") or values.get("SIDECAR_DASHBOARDS_FOLDER_ANNOTATION"):
            labelled.append(values)
    if candidates:
        values = candidates[0][1]
    elif len(labelled) == 1:
        values = labelled[0]
    else:
        values = {}
    mapping = {
        "dashboardLabel": values.get("LABEL") or values.get("SIDECAR_DASHBOARDS_LABEL"),
        "dashboardLabelValue": values.get("LABEL_VALUE") or values.get("SIDECAR_DASHBOARDS_LABEL_VALUE"),
        "dashboardNamespace": values.get("NAMESPACE") or values.get("SIDECAR_DASHBOARDS_NAMESPACE"),
        "dashboardFolder": values.get("FOLDER") or values.get("SIDECAR_DASHBOARDS_FOLDER"),
        "dashboardFolderAnnotation": values.get("FOLDER_ANNOTATION")
        or values.get("SIDECAR_DASHBOARDS_FOLDER_ANNOTATION"),
    }
    return {key: value for key, value in mapping.items() if value}


async def _detect_grafana(inventory: _Inventory, spec: DetectionSpec) -> ComponentDetection:
    namespaced = bool(spec.managed_namespace)
    deployments = (
        await inventory.load_deployments_in(spec.namespace) if namespaced else await inventory.load_deployments()
    )
    if deployments is None:
        return ComponentDetection(
            key=spec.key,
            title=spec.title,
            state=COMPONENT_STATE_UNKNOWN,
            namespace=spec.namespace,
            required_version=spec.required_version,
            detail=_unknown_detail(spec, "Deployments"),
        )
    matched = [
        item
        for item in deployments
        if str((item.get("metadata") or {}).get("namespace") or "") == spec.namespace
        and any(token in str((item.get("metadata") or {}).get("name") or "").lower() for token in spec.name_contains)
    ]
    if not matched:
        if _monitoring_namespace_is_protected(spec.namespace):
            return ComponentDetection(
                key=spec.key,
                title=spec.title,
                state=COMPONENT_STATE_UNHEALTHY,
                namespace=spec.namespace,
                required_version=spec.required_version,
                detail=(
                    f"Namespace {spec.namespace} is a protected cluster namespace; Lens refuses to install "
                    "Grafana there. Choose another Grafana namespace."
                ),
            )
        return ComponentDetection(
            key=spec.key,
            title=spec.title,
            state=COMPONENT_STATE_ABSENT,
            namespace=spec.namespace,
            required_version=spec.required_version,
        )
    item = matched[0]
    ready, reason = _deployment_ready(item)
    if not ready:
        return ComponentDetection(
            key=spec.key,
            title=spec.title,
            state=COMPONENT_STATE_UNHEALTHY,
            namespace=spec.namespace,
            required_version=spec.required_version,
            detail=f"Grafana in namespace {spec.namespace} is not ready: {reason or 'not ready'}.",
        )
    services = await inventory.load_services_in(spec.namespace) if namespaced else await inventory.load_services()
    if services is not None and not any(
        str((service.get("metadata") or {}).get("namespace") or "") == spec.namespace
        and "grafana" in str((service.get("metadata") or {}).get("name") or "").lower()
        for service in services
    ):
        return ComponentDetection(
            key=spec.key,
            title=spec.title,
            state=COMPONENT_STATE_UNHEALTHY,
            namespace=spec.namespace,
            required_version=spec.required_version,
            detail=f"Grafana in namespace {spec.namespace} has no Service.",
        )
    endpoints_ok, endpoints_reason = await _service_endpoints_ready(
        inventory, spec.namespace, ("grafana",), namespaced=namespaced
    )
    if not endpoints_ok:
        return ComponentDetection(
            key=spec.key,
            title=spec.title,
            state=COMPONENT_STATE_UNHEALTHY,
            namespace=spec.namespace,
            required_version=spec.required_version,
            detail=f"Grafana in namespace {spec.namespace} is not reachable: {endpoints_reason}.",
        )
    metadata = _grafana_dashboard_metadata(item)
    detail = "An existing Grafana is healthy and will be reused; Lens does not install or delete it."
    if not metadata.get("dashboardLabel"):
        detail += (
            " No dashboard sidecar was discovered, so Lens dashboards cannot be auto-provisioned "
            "in this Grafana; links still work."
        )
    return ComponentDetection(
        key=spec.key,
        title=spec.title,
        state=COMPONENT_STATE_SKIPPED,
        namespace=spec.namespace,
        required_version=spec.required_version,
        detail=detail,
        metadata=metadata,
    )


async def _detect_monitoring(inventory: _Inventory, spec: DetectionSpec) -> ComponentDetection:
    namespaced = bool(spec.managed_namespace)
    prometheuses = (
        await inventory.load_prometheuses_in(spec.namespace) if namespaced else await inventory.load_prometheuses()
    )
    if prometheuses is None:
        return ComponentDetection(
            key=spec.key,
            title=spec.title,
            state=COMPONENT_STATE_UNKNOWN,
            namespace=spec.namespace,
            required_version=spec.required_version,
            detail=_unknown_detail(spec, "Prometheus resources"),
        )
    matched = [
        item for item in prometheuses if str((item.get("metadata") or {}).get("namespace") or "") == spec.namespace
    ]
    if not matched:
        workload_ready, workload_reason = await _prometheus_workload_ready(
            inventory, spec.namespace, namespaced=namespaced
        )
        if workload_ready:
            return ComponentDetection(
                key=spec.key,
                title=spec.title,
                state=COMPONENT_STATE_SKIPPED,
                namespace=spec.namespace,
                required_version=spec.required_version,
                detail=(
                    f"A Prometheus workload in namespace {spec.namespace} is ready but its Prometheus "
                    "custom resource is not readable; Lens reuses it."
                ),
            )
        if workload_reason is not None:
            return ComponentDetection(
                key=spec.key,
                title=spec.title,
                state=COMPONENT_STATE_UNHEALTHY,
                namespace=spec.namespace,
                required_version=spec.required_version,
                detail=f"Prometheus in namespace {spec.namespace} is not healthy: {workload_reason}.",
            )
        if _monitoring_namespace_is_protected(spec.namespace):
            return ComponentDetection(
                key=spec.key,
                title=spec.title,
                state=COMPONENT_STATE_UNHEALTHY,
                namespace=spec.namespace,
                required_version=spec.required_version,
                detail=(
                    f"Namespace {spec.namespace} is a protected cluster namespace; Lens refuses to install a "
                    "monitoring stack there. Choose another monitoring namespace."
                ),
            )
        return ComponentDetection(
            key=spec.key,
            title=spec.title,
            state=COMPONENT_STATE_ABSENT,
            namespace=spec.namespace,
            required_version=spec.required_version,
        )
    item = matched[0]
    available = int((item.get("status") or {}).get("availableReplicas") or 0)
    replicas = int((item.get("spec") or {}).get("replicas", 1) or 1)
    if available < replicas:
        return ComponentDetection(
            key=spec.key,
            title=spec.title,
            state=COMPONENT_STATE_UNHEALTHY,
            namespace=spec.namespace,
            required_version=spec.required_version,
            detail=f"Prometheus in namespace {spec.namespace} has only {available}/{replicas} replicas available.",
        )
    services = await inventory.load_services_in(spec.namespace) if namespaced else await inventory.load_services()
    prometheus_service_name: str | None = None
    if services is not None:
        from llm_d_lens.monitoring.service_links import find_prometheus_service  # noqa: PLC0415

        namespace_services = [
            service
            for service in services
            if str((service.get("metadata") or {}).get("namespace") or "") == spec.namespace
        ]
        prometheus_service = find_prometheus_service(namespace_services)
        if prometheus_service is None:
            return ComponentDetection(
                key=spec.key,
                title=spec.title,
                state=COMPONENT_STATE_UNHEALTHY,
                namespace=spec.namespace,
                required_version=spec.required_version,
                detail=f"Prometheus in namespace {spec.namespace} has no query Service.",
            )
        prometheus_service_name = str((prometheus_service.get("metadata") or {}).get("name") or "")
    endpoints_ok, endpoints_reason = await _service_endpoints_ready(
        inventory,
        spec.namespace,
        (prometheus_service_name,) if prometheus_service_name else spec.service_name_contains,
        namespaced=namespaced,
    )
    if not endpoints_ok:
        return ComponentDetection(
            key=spec.key,
            title=spec.title,
            state=COMPONENT_STATE_UNHEALTHY,
            namespace=spec.namespace,
            required_version=spec.required_version,
            detail=f"Prometheus in namespace {spec.namespace} is not reachable: {endpoints_reason}.",
        )
    metadata = _monitoring_selector_labels(item)
    detail = (
        "An existing Prometheus monitoring stack is healthy and will be reused; Lens does not install or delete it."
    )
    warning = _monitoring_reuse_warning(metadata)
    if warning:
        detail = f"{detail} {warning}"
    return ComponentDetection(
        key=spec.key,
        title=spec.title,
        state=COMPONENT_STATE_SKIPPED,
        namespace=spec.namespace,
        required_version=spec.required_version,
        detail=detail,
        metadata=metadata,
    )


async def _detect_gpu(inventory: _Inventory, spec: DetectionSpec) -> ComponentDetection | None:
    if not (spec.driver or spec.resource_prefix):
        return None
    nodes = await inventory.load_nodes()
    slices = await inventory.load_resourceslices()
    if nodes is None and slices is None:
        return ComponentDetection(
            key=spec.key,
            title=spec.title,
            state=COMPONENT_STATE_UNKNOWN,
            namespace=spec.namespace,
            required_version=spec.required_version,
            detail=_unknown_detail(spec, "nodes or DRA resources"),
        )
    if spec.driver and any(str((item.get("spec") or {}).get("driver") or "") == spec.driver for item in (slices or ())):
        if spec.required_version is not None:
            # The driver workload was not readable/matched, so its version
            # cannot be confirmed from ResourceSlices alone.
            return ComponentDetection(
                key=spec.key,
                title=spec.title,
                state=COMPONENT_STATE_UNKNOWN,
                namespace=spec.namespace,
                required_version=spec.required_version,
                detail=(
                    "The DRA driver publishes ResourceSlices, but Lens cannot read its workload "
                    "version; an administrator must detect this component."
                ),
            )
        return ComponentDetection(
            key=spec.key,
            title=spec.title,
            state=COMPONENT_STATE_SKIPPED,
            namespace=spec.namespace,
            required_version=spec.required_version,
            detail="The DRA driver publishes ResourceSlices.",
        )
    if spec.resource_prefix and any(
        any(str(key).startswith(spec.resource_prefix) for key in ((node.get("status") or {}).get("allocatable") or {}))
        for node in (nodes or ())
    ):
        if spec.required_version is not None:
            return ComponentDetection(
                key=spec.key,
                title=spec.title,
                state=COMPONENT_STATE_UNKNOWN,
                namespace=spec.namespace,
                required_version=spec.required_version,
                detail=(
                    "Nodes advertise the accelerator resource, but Lens cannot read the driver "
                    "workload version; an administrator must detect this component."
                ),
            )
        return ComponentDetection(
            key=spec.key,
            title=spec.title,
            state=COMPONENT_STATE_SKIPPED,
            namespace=spec.namespace,
            required_version=spec.required_version,
            detail="Nodes advertise the accelerator resource.",
        )
    return None


async def _detect_crds_legacy(inventory: _Inventory, spec: DetectionSpec) -> ComponentDetection:
    crds = await inventory.load_crds()
    if crds is None:
        # The edit identity usually cannot list cluster-wide CRDs. API
        # discovery still proves the served API exists; the bundle version
        # marker stays unverifiable, which is reported instead of UNKNOWN.
        checked = 0
        for name, served_version in spec.crd_served_versions:
            plural, _, group = name.partition(".")
            if not plural or not group:
                continue
            served = await inventory.api_version_serves(group, served_version, plural)
            if served is True:
                checked += 1
                continue
            if served is False:
                return ComponentDetection(
                    key=spec.key,
                    title=spec.title,
                    state=COMPONENT_STATE_ABSENT,
                    namespace=spec.namespace,
                    required_version=spec.required_version,
                    detail=(
                        f"API discovery does not serve {group}/{served_version} ({plural}); "
                        f"the required CRD {name} is missing."
                    ),
                )
            return ComponentDetection(
                key=spec.key,
                title=spec.title,
                state=COMPONENT_STATE_UNKNOWN,
                namespace=spec.namespace,
                required_version=spec.required_version,
                detail=_unknown_detail(spec, "CustomResourceDefinitions"),
            )
        if checked:
            return ComponentDetection(
                key=spec.key,
                title=spec.title,
                state=COMPONENT_STATE_SKIPPED,
                namespace=spec.namespace,
                required_version=spec.required_version,
                detail=(
                    "API discovery proves the required CRDs are served; the pinned bundle version "
                    "is unverifiable without reading the CRD objects."
                ),
            )
        return ComponentDetection(
            key=spec.key,
            title=spec.title,
            state=COMPONENT_STATE_UNKNOWN,
            namespace=spec.namespace,
            required_version=spec.required_version,
            detail=_unknown_detail(spec, "CustomResourceDefinitions"),
        )
    by_name = {str((item.get("metadata") or {}).get("name") or ""): item for item in (crds or ())}
    for name, _pinned in spec.crd_versions:
        item = by_name.get(name)
        if item is None or not _crd_established(item):
            return ComponentDetection(
                key=spec.key,
                title=spec.title,
                state=COMPONENT_STATE_ABSENT,
                namespace=spec.namespace,
                required_version=spec.required_version,
                detail=f"The required CRD {name} is missing or not Established.",
            )
    for name, served_version in spec.crd_served_versions:
        versions = (by_name[name].get("spec") or {}).get("versions") or ()
        if not any(
            str((version or {}).get("name") or "") == served_version and bool((version or {}).get("served"))
            for version in versions
        ):
            return ComponentDetection(
                key=spec.key,
                title=spec.title,
                state=COMPONENT_STATE_VERSION_MISMATCH,
                namespace=spec.namespace,
                required_version=served_version,
                detail=(f"The CRD {name} does not serve {served_version}, which Lens requires."),
            )
    detected_version: str | None = None
    for name, pinned in spec.crd_versions:
        marker = _crd_version(by_name[name], name)
        if marker and detected_version is None:
            detected_version = marker
        if marker and pinned and not _versions_match(marker, pinned):
            return ComponentDetection(
                key=spec.key,
                title=spec.title,
                state=COMPONENT_STATE_VERSION_MISMATCH,
                namespace=spec.namespace,
                version=marker,
                required_version=pinned,
                detail=(
                    f"The CRD {name} declares bundle version {marker}, but Lens requires {pinned}. "
                    "Lens never downgrades an existing CRD bundle."
                ),
            )
    return ComponentDetection(
        key=spec.key,
        title=spec.title,
        state=COMPONENT_STATE_SKIPPED,
        namespace=spec.namespace,
        version=detected_version,
        required_version=spec.required_version,
    )


async def _detect_crds_versioned(inventory: _Inventory, spec: DetectionSpec) -> ComponentDetection:
    crds = await inventory.load_crds()
    if crds is None:
        checked = 0
        statuses: dict[str, str] = {}
        first_failure: str | None = None
        missing_name: str | None = None
        missing_endpoint: tuple[str, str, str] | None = None
        for name, served_version in spec.crd_served_versions:
            plural, _, group = name.partition(".")
            if not plural or not group:
                continue
            served = await inventory.api_version_serves(group, served_version, plural)
            if served is True:
                checked += 1
                statuses[name] = "unverified"
                continue
            if served is False:
                statuses[name] = "missing"
                if first_failure is None:
                    first_failure = "missing"
                if missing_name is None:
                    missing_name = name
                    missing_endpoint = (group, served_version, plural)
                continue
            statuses[name] = "unverified"
            if first_failure is None:
                first_failure = "unknown"
        if first_failure == "unknown" or (first_failure is None and not checked):
            return ComponentDetection(
                key=spec.key,
                title=spec.title,
                state=COMPONENT_STATE_UNKNOWN,
                namespace=spec.namespace,
                required_version=spec.required_version,
                detail=_unknown_detail(spec, "CustomResourceDefinitions"),
            )
        if first_failure == "missing" and missing_name is not None and missing_endpoint is not None:
            group, served_version, plural = missing_endpoint
            return ComponentDetection(
                key=spec.key,
                title=spec.title,
                state=COMPONENT_STATE_ABSENT,
                namespace=spec.namespace,
                required_version=spec.required_version,
                detail=(
                    f"API discovery does not serve {group}/{served_version} ({plural}); "
                    f"the required CRD {missing_name} is missing."
                ),
                metadata=_crd_metadata(
                    spec,
                    statuses=statuses,
                    version_verified=False,
                    version_source="api-discovery",
                ),
            )
        if checked:
            return ComponentDetection(
                key=spec.key,
                title=spec.title,
                state=COMPONENT_STATE_SKIPPED,
                namespace=spec.namespace,
                required_version=spec.required_version,
                detail=(
                    "API discovery proves the required CRDs are served; the pinned bundle version "
                    "is unverifiable without reading the CRD objects."
                ),
                metadata=_crd_metadata(
                    spec,
                    statuses=statuses,
                    version_verified=False,
                    version_source="api-discovery",
                ),
            )
        return ComponentDetection(
            key=spec.key,
            title=spec.title,
            state=COMPONENT_STATE_UNKNOWN,
            namespace=spec.namespace,
            required_version=spec.required_version,
            detail=_unknown_detail(spec, "CustomResourceDefinitions"),
        )

    by_name = {str((item.get("metadata") or {}).get("name") or ""): item for item in (crds or ())}
    detected: dict[str, str] = {}
    statuses: dict[str, str] = {}
    markers: dict[str, str | None] = {}
    missing_name: str | None = None
    for name, pinned in spec.crd_versions:
        item = by_name.get(name)
        if item is None or not _crd_established(item):
            statuses[name] = "missing"
            markers[name] = None
            if missing_name is None:
                missing_name = name
            continue
        marker = _crd_version(item, name)
        markers[name] = marker
        if marker:
            detected[name] = marker
        if pinned is None:
            statuses[name] = "match"
        elif not marker:
            statuses[name] = "unverified"
        else:
            comparison = _compare_versions(marker, pinned)
            if comparison is None:
                statuses[name] = "mismatch"
            elif comparison > 0:
                statuses[name] = "newer"
            elif comparison < 0:
                statuses[name] = "older"
            else:
                statuses[name] = "match"

    def metadata_for(version_verified: bool) -> dict[str, Any]:
        return _crd_metadata(
            spec,
            crd_versions=detected,
            statuses=statuses,
            version_verified=version_verified,
            version_source="crd-annotation",
        )

    if missing_name is not None:
        return ComponentDetection(
            key=spec.key,
            title=spec.title,
            state=COMPONENT_STATE_ABSENT,
            namespace=spec.namespace,
            required_version=spec.required_version,
            detail=f"The required CRD {missing_name} is missing or not Established.",
            metadata=metadata_for(False),
        )

    for name, served_version in spec.crd_served_versions:
        item = by_name.get(name)
        if item is None:
            continue
        versions = (item.get("spec") or {}).get("versions") or ()
        if not any(
            str((version or {}).get("name") or "") == served_version and bool((version or {}).get("served"))
            for version in versions
        ):
            return ComponentDetection(
                key=spec.key,
                title=spec.title,
                state=COMPONENT_STATE_VERSION_MISMATCH,
                namespace=spec.namespace,
                required_version=spec.required_version,
                detail=f"The CRD {name} does not serve {served_version}, which Lens requires.",
                metadata=metadata_for(False),
            )

    for name, pinned in spec.crd_versions:
        status = statuses.get(name)
        if status not in {"newer", "mismatch"}:
            continue
        marker = markers.get(name) or ""
        if status == "newer":
            detail = (
                f"The CRD {name} declares bundle version {marker}, which is newer than Lens requires ({pinned}); "
                "Lens never downgrades an existing CRD bundle."
            )
        else:
            detail = (
                f"The CRD {name} declares bundle version {marker}, which Lens cannot compare with required "
                f"{pinned}; Lens never downgrades an existing CRD bundle."
            )
        return ComponentDetection(
            key=spec.key,
            title=spec.title,
            state=COMPONENT_STATE_VERSION_MISMATCH,
            namespace=spec.namespace,
            version=marker or None,
            required_version=spec.required_version,
            detail=detail,
            metadata=metadata_for(False),
        )

    for name, pinned in spec.crd_versions:
        if statuses.get(name) != "older":
            continue
        marker = markers.get(name) or ""
        detail = (
            f"CRD {name} has installed bundle version {marker}; Lens requires {pinned} "
            f"and will apply the pinned {pinned} bundle."
        )
        return ComponentDetection(
            key=spec.key,
            title=spec.title,
            state=COMPONENT_STATE_OUTDATED,
            namespace=spec.namespace,
            version=marker or None,
            required_version=spec.required_version,
            detail=detail,
            metadata=metadata_for(False),
        )

    for name, pinned in spec.crd_versions:
        if statuses.get(name) != "unverified":
            continue
        expected_key = _crd_annotation_keys(name)[0]
        detail = (
            f"CRD {name} is present, but its bundle-version annotation ({expected_key}) is missing; "
            f"Lens cannot verify it matches the pinned {pinned} version."
        )
        first_marker = next(
            (detected.get(crd_name) for crd_name, _ in spec.crd_versions if detected.get(crd_name)), None
        )
        return ComponentDetection(
            key=spec.key,
            title=spec.title,
            state=COMPONENT_STATE_SKIPPED,
            namespace=spec.namespace,
            version=first_marker,
            required_version=spec.required_version,
            detail=detail,
            metadata=metadata_for(False),
        )

    return ComponentDetection(
        key=spec.key,
        title=spec.title,
        state=COMPONENT_STATE_SKIPPED,
        namespace=spec.namespace,
        version=next((detected.get(name) for name, _ in spec.crd_versions if detected.get(name)), None),
        required_version=spec.required_version,
        metadata=metadata_for(True),
    )


async def _detect_crds(inventory: _Inventory, spec: DetectionSpec) -> ComponentDetection:
    if spec.crd_version_required:
        return await _detect_crds_versioned(inventory, spec)
    return await _detect_crds_legacy(inventory, spec)


async def _detect_namespace(inventory: _Inventory, spec: DetectionSpec) -> ComponentDetection:
    exists = await inventory.namespace_exists(spec.namespace)
    if exists is None:
        return ComponentDetection(
            key=spec.key,
            title=spec.title,
            state=COMPONENT_STATE_UNKNOWN,
            namespace=spec.namespace,
            detail=_unknown_detail(spec, "the namespace"),
        )
    if exists:
        return ComponentDetection(
            key=spec.key,
            title=spec.title,
            state=COMPONENT_STATE_SKIPPED,
            namespace=spec.namespace,
            detail=f"Namespace {spec.namespace} already exists; Lens reuses it without recreating it.",
        )
    return ComponentDetection(
        key=spec.key,
        title=spec.title,
        state=COMPONENT_STATE_ABSENT,
        namespace=spec.namespace,
    )


def _condition_true(item: Mapping[str, Any], condition_type: str) -> bool:
    for condition in (item.get("status") or {}).get("conditions") or ():
        if (condition or {}).get("type") == condition_type and str((condition or {}).get("status")) == "True":
            return True
    return False


def _gateway_matches_expected(item: Mapping[str, Any], expected_class: str | None) -> bool:
    if not expected_class:
        return True
    return str((item.get("spec") or {}).get("gatewayClassName") or "") == expected_class


async def _detect_gateway(inventory: _Inventory, spec: DetectionSpec) -> ComponentDetection:
    gateways = await inventory.load_gateways_in(spec.namespace)
    if gateways is None:
        return ComponentDetection(
            key=spec.key,
            title=spec.title,
            state=COMPONENT_STATE_UNKNOWN,
            namespace=spec.namespace,
            detail=_unknown_detail(spec, "the shared Gateway"),
        )
    matches = [
        item
        for item in gateways
        if not spec.object_name or str((item.get("metadata") or {}).get("name") or "") == spec.object_name
    ]
    if not matches:
        return ComponentDetection(
            key=spec.key,
            title=spec.title,
            state=COMPONENT_STATE_ABSENT,
            namespace=spec.namespace,
        )
    item = matches[0]
    metadata = item.get("metadata") or {}
    namespace = str(metadata.get("namespace") or spec.namespace)
    name = str(metadata.get("name") or "") or spec.title
    lens_owned = str((metadata.get("labels") or {}).get(MANAGED_LABEL) or "") == MANAGED_VALUE
    live_class = str((item.get("spec") or {}).get("gatewayClassName") or "") or None
    class_matches = _gateway_matches_expected(item, spec.preferred_name)
    controller_conflict = False
    live_controller = ""
    class_note = ""
    if not class_matches and spec.controller_name:
        # A reused namespace may carry an administrator-provided GatewayClass
        # whose name differs from Lens's canonical class but whose controller is
        # the same provider. Accept it instead of reapplying the Gateway.
        gatewayclasses = await inventory.load_gatewayclasses()
        if gatewayclasses is None:
            class_matches = True
            class_note = " (its GatewayClass controller could not be verified)"
        else:
            live_class_item = next(
                (
                    candidate
                    for candidate in gatewayclasses
                    if str((candidate.get("metadata") or {}).get("name") or "") == live_class
                ),
                None,
            )
            live_controller = (
                str((live_class_item.get("spec") or {}).get("controllerName") or "")
                if live_class_item is not None
                else ""
            )
            controller_conflict = bool(live_controller and live_controller != spec.controller_name)
            class_matches = bool(live_controller == spec.controller_name)
    if not lens_owned:
        # An administrator-owned Gateway is never rewritten. Lens only adds its
        # own IPP, authz and route resources around it.
        if controller_conflict:
            return ComponentDetection(
                key=spec.key,
                title=spec.title,
                state=COMPONENT_STATE_VERSION_MISMATCH,
                namespace=namespace,
                metadata={"lensOwned": False},
                detail=(
                    f"Existing Gateway {namespace}/{name} uses GatewayClass {live_class or '<unknown>'} "
                    f"with controller {live_controller or '<unknown>'}, "
                    f"but the plan requires {spec.controller_name}. Lens leaves it untouched; choose the "
                    "matching provider or another Gateway name."
                ),
            )
        mismatch = ""
        if not class_matches:
            mismatch = (
                f" Its GatewayClass {live_class or '<unknown>'} does not use the planned controller; "
                "choose the matching provider or another Gateway name."
            )
        return ComponentDetection(
            key=spec.key,
            title=spec.title,
            state=COMPONENT_STATE_SKIPPED,
            namespace=namespace,
            metadata={"lensOwned": False},
            detail=(
                f"Existing Gateway {namespace}/{name} was not created by Lens; Lens leaves it untouched."
                f"{class_note}{mismatch}"
            ),
        )
    if not class_matches:
        return ComponentDetection(
            key=spec.key,
            title=spec.title,
            state=COMPONENT_STATE_ABSENT,
            namespace=namespace,
            metadata={"lensOwned": True},
            detail=(
                f"Gateway {namespace}/{name} exists but its GatewayClass is not the expected "
                f"{spec.preferred_name}; Lens reapplies the shared Gateway."
            ),
        )
    if not (_condition_true(item, "Accepted") and _condition_true(item, "Programmed")):
        return ComponentDetection(
            key=spec.key,
            title=spec.title,
            state=COMPONENT_STATE_ABSENT,
            namespace=namespace,
            metadata={"lensOwned": True},
            detail=(
                f"Gateway {namespace}/{name} exists but is not Accepted and Programmed; "
                "Lens reapplies the shared Gateway."
            ),
        )
    return ComponentDetection(
        key=spec.key,
        title=spec.title,
        state=COMPONENT_STATE_SKIPPED,
        namespace=namespace,
        metadata={"lensOwned": True},
        detail=f"Existing shared Gateway {namespace}/{name} is Accepted and Programmed; Lens reuses it.",
    )


def _authz_exact_item(
    items: Sequence[Mapping[str, Any]] | None,
    spec: DetectionSpec,
    *,
    name: str = AUTHZ_SERVICE_NAME,
) -> Mapping[str, Any] | None:
    """The exact authz object in the lens namespace, not a name-matching decoy."""
    if items is None:
        return None
    for item in items:
        metadata = item.get("metadata") or {}
        if (
            str(metadata.get("name") or "") == name
            and str(metadata.get("namespace") or spec.namespace) == spec.namespace
        ):
            return item
    return None


async def _authz_service_ready(inventory: _Inventory, spec: DetectionSpec) -> bool | None:
    """Whether the namespace-local ``lens-authz`` Service has ready endpoints."""
    services = await inventory.load_services_in(spec.namespace)
    endpoints = await inventory.load_endpoints_in(spec.namespace)
    if services is None or endpoints is None:
        return None
    if _authz_exact_item(services, spec) is None:
        return False
    endpoints_item = _authz_exact_item(endpoints, spec)
    if endpoints_item is None:
        return False
    return any((subset or {}).get("addresses") for subset in (endpoints_item.get("subsets") or ()))


def _authz_stale_detection(spec: DetectionSpec, reasons: Sequence[str]) -> ComponentDetection:
    return ComponentDetection(
        key=spec.key,
        title=spec.title,
        state=COMPONENT_STATE_ABSENT,
        namespace=spec.namespace,
        detail=f"Existing Gateway ext_authz backend is stale ({', '.join(reasons)}); Lens re-applies it.",
    )


async def _authz_backend_drift_reasons(inventory: _Inventory, spec: DetectionSpec) -> list[str]:
    """Readable backend resources that do not match the desired host/port; unreadable reads are skipped."""
    desired_host = str(spec.authz_host or "").strip()
    desired_port = spec.authz_port
    if not desired_host or desired_port is None:
        return []
    reasons: list[str] = []
    services = await inventory.load_services_in(spec.namespace)
    if services is not None:
        service = _authz_exact_item(services, spec)
        if service is None:
            reasons.append("Service missing")
        elif not authz_service_matches(service, desired_port=desired_port):
            reasons.append("Service targetPort")
    endpoints = await inventory.load_endpoints_in(spec.namespace)
    if endpoints is not None:
        endpoints_item = _authz_exact_item(endpoints, spec)
        if endpoints_item is None:
            reasons.append("Endpoints missing")
        elif not authz_endpoints_match(endpoints_item, desired_host=desired_host, desired_port=desired_port):
            reasons.append("Endpoints host/port")
    if spec.api_group == "networking.istio.io":
        rules = await inventory.load_resources_in(spec.namespace, "destinationrules", api_group=spec.api_group)
        if rules is not None:
            rule = _authz_exact_item(rules, spec, name=AUTHZ_TLS_DR_NAME)
            if not authz_destination_rule_matches(
                rule, namespace=spec.namespace, tls_insecure=bool(spec.authz_tls_insecure)
            ):
                reasons.append("DestinationRule TLS")
    return reasons


_AUTHZ_PROVIDER_BY_API_GROUP = {
    "networking.istio.io": "istio",
    "gateway.envoyproxy.io": "envoy-ai-gateway",
    "agentgateway.dev": "agentgateway",
}

#: kubectl jsonpath extracting the authorize path from each provider policy.
_AUTHZ_POLICY_BASH_JSONPATH = {
    "networking.istio.io": (
        '{range .spec.configPatches[*]}{.patch.value.typed_config.http_service.path_prefix}{"\\n"}{end}'
    ),
    "gateway.envoyproxy.io": "{.spec.extAuth.http.path}",
    "agentgateway.dev": "{.spec.traffic.extAuth.http.path}",
}


def _legacy_authz_alias_candidates(
    spec: DetectionSpec,
    provider: str,
    policies: Sequence[Mapping[str, Any]],
    cluster_id: str,
) -> set[str]:
    """Legacy ``cluster/<id>`` paths a reused ext_authz policy may keep.

    The recorded aliases are trusted (validated when written). A live policy
    path is accepted only when it targets the planned Gateway and its id no
    longer resolves to a cluster record, so another live record's id is never
    swallowed.
    """
    from .registry import cluster_ids_for_legacy_authz_id, get_cluster  # noqa: PLC0415

    def _owned_elsewhere(legacy_id: str) -> bool:
        try:
            return bool(set(cluster_ids_for_legacy_authz_id(legacy_id)) - {cluster_id})
        except Exception:  # noqa: BLE001 - unreadable ownership is not proof
            return True

    accepted = {
        str(item)
        for item in spec.legacy_cluster_ids
        if str(item) and str(item) != cluster_id and not _owned_elsewhere(str(item))
    }
    for policy in policies:
        if not authz_policy_targets_gateway(
            policy,
            provider,
            namespace=spec.namespace,
            gateway_name=str(spec.object_name or ""),
        ):
            continue
        for path in authz_policy_paths(provider, policy):
            legacy_id = authz_path_cluster_id(path)
            if not legacy_id or legacy_id == cluster_id or legacy_id in accepted:
                continue
            if _owned_elsewhere(legacy_id):
                continue
            try:
                if get_cluster(legacy_id) is not None:
                    continue
            except Exception:  # noqa: BLE001 - unreadable DB means "not accepted"
                logger.debug("Could not check whether legacy authz id %s is live", legacy_id, exc_info=True)
                continue
            accepted.add(legacy_id)
    return accepted


def _gateway_uid_owned_elsewhere(cluster_id: str | None, gateway_uid: str | None) -> bool:
    """Whether another finalized record already owns ``gateway_uid``."""
    if not cluster_id or not gateway_uid:
        return False
    try:
        from .registry import cluster_ids_for_gateway_uid  # noqa: PLC0415

        return bool(set(cluster_ids_for_gateway_uid(gateway_uid)) - {cluster_id})
    except Exception:  # noqa: BLE001 - unreadable ownership is not proof
        return True


async def _plan_live_gateway_uid(runner: Any, plan: Any, cluster_id: str | None) -> str | None:
    """Live UID of the plan's shared Gateway, accepted only when unowned."""
    gateway = getattr(plan, "gateway", None)
    name = str(getattr(gateway, "name", "") or "").strip()
    namespace = _gateway_namespace(plan)
    if not name or not namespace or not callable(getattr(runner, "run", None)):
        return None
    try:
        result = await runner.run(
            ["kubectl", "get", "gateway", name, "-n", namespace, "-o", "jsonpath={.metadata.uid}"],
            timeout=_KUBECTL_TIMEOUT,
        )
    except (FileNotFoundError, TimeoutError, OSError):
        return None
    if not isinstance(result, CommandResult) or result.returncode != 0:
        return None
    uid = (result.stdout or "").strip()
    if not uid or _gateway_uid_owned_elsewhere(cluster_id, uid):
        return None
    return uid


async def _detect_authz(
    inventory: _Inventory,
    spec: DetectionSpec,
    *,
    cluster_id: str | None = None,
    gateway_uid: str | None = None,
) -> ComponentDetection:
    """An existing ext_authz Service plus a current provider policy is reusable.

    The provider policy embeds this Lens cluster record's id in its authorize
    path. A reused Lens namespace can still hold an earlier record's policy, so
    the policy is reusable only when it is readable and points at this cluster.
    When the policy is unreadable, the administrator verification record may
    prove it, but only an entry written for this same cluster id; otherwise the
    operation is planned again (and handed to the administrator when the edit
    identity cannot write the policy).
    """
    provider = _AUTHZ_PROVIDER_BY_API_GROUP.get(str(spec.api_group or ""))
    if gateway_uid is None and cluster_id and spec.object_name:
        # A draft (or legacy record) has no recorded UID yet. Use the live
        # Gateway named by the plan so a UID-keyed policy is still reusable.
        live_uid = await inventory.load_gateway_uid(spec.namespace, spec.object_name)
        if live_uid and not _gateway_uid_owned_elsewhere(cluster_id, live_uid):
            gateway_uid = live_uid
    if _gateway_uid_owned_elsewhere(cluster_id, gateway_uid):
        return ComponentDetection(
            key=spec.key,
            title=spec.title,
            state=COMPONENT_STATE_ABSENT,
            namespace=spec.namespace,
            detail=(
                "The live Gateway UID is already owned by another finalized Lens cluster record; "
                "this authz policy cannot be reused."
            ),
        )
    policy_names: set[str] | None = set()
    preferred_policies: list[Mapping[str, Any]] = []
    for resource in spec.names:
        items = await inventory.load_resources_in(spec.namespace, resource, api_group=spec.api_group)
        if items is None:
            policy_names = None
            break
        for item in items:
            if str((item.get("metadata") or {}).get("namespace") or spec.namespace) != spec.namespace:
                continue
            name = str((item.get("metadata") or {}).get("name") or "")
            policy_names.add(name)
            if name == spec.preferred_name:
                preferred_policies.append(item)
    service_ready = await _authz_service_ready(inventory, spec)
    if policy_names is not None:
        if spec.preferred_name not in policy_names:
            return ComponentDetection(
                key=spec.key,
                title=spec.title,
                state=COMPONENT_STATE_ABSENT,
                namespace=spec.namespace,
            )
        if service_ready is False:
            return ComponentDetection(
                key=spec.key,
                title=spec.title,
                state=COMPONENT_STATE_ABSENT,
                namespace=spec.namespace,
                detail=f"Existing authz policy {spec.preferred_name} has no ready Service.",
            )
        if provider is not None and cluster_id:
            legacy_ids = _legacy_authz_alias_candidates(spec, provider, preferred_policies, cluster_id)
            if all(
                authz_policy_matches_cluster(
                    policy,
                    provider,
                    cluster_id,
                    gateway_uid,
                    legacy_cluster_ids=legacy_ids,
                )
                for policy in preferred_policies
            ):
                drift = await _authz_backend_drift_reasons(inventory, spec)
                if drift:
                    return _authz_stale_detection(spec, drift)
                metadata: dict[str, Any] = {}
                if gateway_uid:
                    metadata["gatewayUid"] = gateway_uid
                if legacy_ids:
                    metadata["legacyAuthzClusterIds"] = sorted(legacy_ids)
                return ComponentDetection(
                    key=spec.key,
                    title=spec.title,
                    state=COMPONENT_STATE_SKIPPED,
                    namespace=spec.namespace,
                    detail=f"Existing Gateway ext_authz {spec.namespace}/{spec.preferred_name} is reused.",
                    metadata=metadata,
                )
            return ComponentDetection(
                key=spec.key,
                title=spec.title,
                state=COMPONENT_STATE_ABSENT,
                namespace=spec.namespace,
                detail=(
                    f"Existing authz policy {spec.preferred_name} does not target this Lens cluster record; "
                    "the administrator script re-renders it."
                ),
            )
        drift = await _authz_backend_drift_reasons(inventory, spec)
        if drift:
            return _authz_stale_detection(spec, drift)
        return ComponentDetection(
            key=spec.key,
            title=spec.title,
            state=COMPONENT_STATE_UNKNOWN,
            namespace=spec.namespace,
            detail=_unknown_detail(spec, "the Gateway ext_authz policy"),
        )
    # Readable backend drift still forces re-apply, even if a record exists.
    drift = await _authz_backend_drift_reasons(inventory, spec)
    if drift:
        return _authz_stale_detection(spec, drift)
    if service_ready is None:
        return ComponentDetection(
            key=spec.key,
            title=spec.title,
            state=COMPONENT_STATE_UNKNOWN,
            namespace=spec.namespace,
            detail=_unknown_detail(spec, "the Gateway ext_authz resources"),
        )
    # An administrator record may prove it later; otherwise plan the install.
    return ComponentDetection(
        key=spec.key,
        title=spec.title,
        state=COMPONENT_STATE_UNKNOWN,
        namespace=spec.namespace,
        detail=(
            "The Gateway ext_authz policy is not readable with this kubeconfig and no "
            "administrator verification for this cluster record was found."
        ),
    )


async def detect_component(
    inventory: _Inventory,
    spec: DetectionSpec,
    *,
    cluster_id: str | None = None,
    gateway_uid: str | None = None,
) -> ComponentDetection:
    if spec.kind == "namespace":
        return await _detect_namespace(inventory, spec)
    if spec.kind == "authz":
        return await _detect_authz(inventory, spec, cluster_id=cluster_id, gateway_uid=gateway_uid)
    if spec.kind == "gateway":
        return await _detect_gateway(inventory, spec)
    if spec.kind == "gatewayclass":
        return await _detect_gatewayclass(inventory, spec)
    if spec.kind == "nfd":
        return await _detect_nfd(inventory, spec)
    if spec.kind == "nfd-rules":
        return await _detect_node_labels(inventory, spec)
    if spec.kind == "crds":
        return await _detect_crds(inventory, spec)
    if spec.kind == "servicemonitor":
        return await _detect_servicemonitor(inventory, spec)
    if spec.kind == "monitoring":
        return await _detect_monitoring(inventory, spec)
    if spec.kind == "grafana":
        return await _detect_grafana(inventory, spec)
    if spec.kind == "daemonset":
        if spec.driver or spec.resource_prefix:
            # A present driver DaemonSet is judged on its own readiness/version;
            # node GPU visibility is the fallback when no DaemonSet is found.
            workload = await _detect_workload(inventory, spec, daemonset=True)
            if workload.state != COMPONENT_STATE_ABSENT:
                return workload
            gpu = await _detect_gpu(inventory, spec)
            return gpu if gpu is not None else workload
        return await _detect_workload(inventory, spec, daemonset=True)
    return await _detect_workload(inventory, spec, daemonset=False)


async def detect_components(
    runner: Any,
    plan: Any,
    *,
    cluster_id: str | None = None,
    persist_state: bool = True,
) -> dict[str, ComponentDetection]:
    """Detect every component the plan may install.

    ``persist_state=False`` keeps discovery read-only by skipping DB writes.
    """
    inventory = _Inventory(runner=runner)
    gateway_uid = None
    if cluster_id:
        try:
            from .registry import gateway_uid_for_cluster  # noqa: PLC0415

            gateway_uid = gateway_uid_for_cluster(cluster_id)
        except Exception:  # noqa: BLE001 - detection must not fail on the UID cache
            gateway_uid = None
    results: dict[str, ComponentDetection] = {}
    for spec in component_specs(plan, cluster_id=cluster_id):
        results[spec.key] = await detect_component(
            inventory,
            spec,
            cluster_id=cluster_id,
            gateway_uid=gateway_uid,
        )
    if persist_state:
        persist_detected_legacy_authz_ids(cluster_id, results)
    return results


#: Stable ConfigMap in the lens namespace recording the last administrator
#: verification of cluster-wide components. The namespace-level Role grants
#: only ``get`` on this exact object.
ADMIN_VERIFICATION_CONFIGMAP = "lens-admin-verification"
ADMIN_VERIFICATION_SOURCE = "admin-record"
LEGACY_MARKER_SOURCE = "legacy-marker"
LIVE_SOURCE = "live"
LEGACY_HANDOFF_PREFIX = "lens-admin-handoff-"


_RECORD_OPERATION_STATES = frozenset({"done", "skipped-existing", "running", "installed"})


def read_record_operation_states(
    data: Mapping[str, Any] | None,
    *,
    cluster_id: str | None = None,
    gateway_uid: str | None = None,
) -> dict[str, str]:
    """Per-operation states written into the shared administrator record.

    A reused lens namespace can still hold another cluster record's operation
    states. When ``cluster_id`` is supplied, an entry is accepted only when its
    ``op.<id>.clusterId`` matches; entries written before that field existed are
    accepted only when the record's own top-level ``clusterId`` matches. An
    ``op.<id>.gatewayUid`` matching ``gateway_uid`` is also accepted.
    """
    if not isinstance(data, Mapping):
        return {}
    record_status = str(data.get("status") or "").strip().lower()
    if record_status and record_status != "complete":
        return {}
    record_cluster = str(data.get("clusterId") or "").strip()
    states: dict[str, str] = {}
    for key, value in data.items():
        if not isinstance(key, str) or not key.startswith("op.") or not key.endswith(".state"):
            continue
        operation_id = key[len("op.") : -len(".state")]
        state = str(value or "").strip()
        if not operation_id or state not in _RECORD_OPERATION_STATES:
            continue
        if cluster_id is not None:
            entry_cluster = str(data.get(f"op.{operation_id}.clusterId") or "").strip()
            entry_gateway = str(data.get(f"op.{operation_id}.gatewayUid") or "").strip()
            if gateway_uid and entry_gateway:
                if entry_gateway != gateway_uid:
                    continue
            elif entry_cluster:
                if entry_cluster != cluster_id:
                    continue
            elif record_cluster != cluster_id:
                continue
        states[operation_id] = state
    return states


async def read_admin_verification_record(runner: Any, plan: Any) -> Mapping[str, Any] | None:
    """Read the lens-namespace administrator verification record, when present."""
    namespace = str(getattr(plan, "lens_namespace", "") or "").strip()
    if not namespace or not callable(getattr(runner, "run", None)):
        return None
    try:
        result = await runner.run(
            ["kubectl", "get", "configmap", ADMIN_VERIFICATION_CONFIGMAP, "-n", namespace, "-o", "json"],
            timeout=_KUBECTL_TIMEOUT,
        )
    except (FileNotFoundError, TimeoutError, OSError):
        return None
    if not isinstance(result, CommandResult) or result.returncode != 0:
        return None
    try:
        payload = json.loads(result.stdout or "{}")
    except (TypeError, ValueError):
        return None
    data = payload.get("data") if isinstance(payload, Mapping) else None
    return data if isinstance(data, Mapping) else None


#: Component keys an administrator record or legacy handoff marker may prove.
#: Aligned with ``router._RECORD_SATISFIABLE_OPERATION_IDS``: cluster-wide and
#: namespace-stable installs qualify; per-cluster/plan-identity objects
#: (gateway.manifests, ipp, inotify, exporters, monitors, storage, HF secret,
#: model cache) never do. ``gateway.authz`` is provable only for the cluster id
#: recorded with that component entry (its authorize path embeds the id).
RECORD_PROVABLE_COMPONENT_KEYS = frozenset(
    {
        "gateway.crds",
        "gateway.authz",
        "stack.crds",
        "lws.crds",
        "lws",
        "nfd",
        "nfd-rules",
        "monitoring",
        "monitoring.grafana",
    }
)
RECORD_PROVABLE_COMPONENT_PREFIXES = ("gateway:", "accelerator:", "exporter:", "namespace:")

#: Record entries that are only valid for the cluster id they were written for.
RECORD_CLUSTER_SCOPED_COMPONENT_KEYS = frozenset({"gateway.authz"})


def record_component_cluster_scoped(key: str) -> bool:
    """Whether a component entry must match the current cluster id."""
    return key in RECORD_CLUSTER_SCOPED_COMPONENT_KEYS


def record_component_allowed(key: str) -> bool:
    return key in RECORD_PROVABLE_COMPONENT_KEYS or key.startswith(RECORD_PROVABLE_COMPONENT_PREFIXES)


def _marker_completed_at(data: Mapping[str, Any]) -> datetime | None:
    raw = str(data.get("completedAt") or data.get("verifiedAt") or "").strip()
    if not raw:
        return None
    try:
        moment = datetime.fromisoformat(raw.replace("Z", "+00:00"))
    except (TypeError, ValueError):
        return None
    return moment if moment.tzinfo is not None else moment.replace(tzinfo=UTC)


def marker_references_namespace(data: Mapping[str, Any], lens_namespace: str) -> bool:
    """Whether a handoff marker describes ``lens_namespace``.

    Older Lens markers carry the reused namespace in ``namespace.*`` entries or
    in a component's ``namespace`` field; a marker for a different namespace is
    never reused.
    """
    if not lens_namespace:
        return False
    if lens_namespace in read_marker_namespaces(data):
        return True
    for entry in read_marker_components(data).values():
        if str(entry.get("namespace") or "").strip() == lens_namespace:
            return True
    return False


async def read_legacy_handoff_marker(
    runner: Any,
    *,
    lens_namespace: str,
    namespaces: Sequence[str],
) -> Mapping[str, Any] | None:
    """The newest completed legacy ``lens-admin-handoff-*`` marker for this namespace.

    Legacy markers predate ``lens-admin-verification``. They are only a fallback
    evidence source and are never written back into the verification record.
    """
    if not lens_namespace or not callable(getattr(runner, "run", None)):
        return None
    candidates: list[tuple[datetime, Mapping[str, Any]]] = []
    seen: set[str] = set()
    for namespace in namespaces:
        namespace = str(namespace or "").strip()
        if not namespace or namespace in seen:
            continue
        seen.add(namespace)
        try:
            result = await runner.run(
                ["kubectl", "get", "configmaps", "-n", namespace, "-o", "json"],
                timeout=_KUBECTL_TIMEOUT,
            )
        except (FileNotFoundError, TimeoutError, OSError):
            continue
        if not isinstance(result, CommandResult) or result.returncode != 0:
            continue
        try:
            payload = json.loads(result.stdout or "{}")
        except (TypeError, ValueError):
            continue
        items = payload.get("items") if isinstance(payload, Mapping) else None
        if not isinstance(items, list):
            continue
        for item in items:
            if not isinstance(item, Mapping):
                continue
            name = str((item.get("metadata") or {}).get("name") or "")
            if not name.startswith(LEGACY_HANDOFF_PREFIX):
                continue
            data = item.get("data")
            if not isinstance(data, Mapping):
                continue
            if str(data.get("status") or "").strip().lower() != "complete":
                continue
            if not marker_references_namespace(data, lens_namespace):
                continue
            completed_at = _marker_completed_at(data)
            if completed_at is None:
                continue
            candidates.append((completed_at, data))
    if not candidates:
        return None
    candidates.sort(key=lambda entry: entry[0], reverse=True)
    return candidates[0][1]


async def read_admin_evidence(
    runner: Any,
    plan: Any,
    *,
    handoff_namespaces: Sequence[str] = (),
) -> tuple[Mapping[str, Any] | None, str]:
    """The strongest administrator evidence: live record, then legacy marker."""
    record = await read_admin_verification_record(runner, plan)
    if record is not None:
        return record, ADMIN_VERIFICATION_SOURCE
    lens_namespace = str(getattr(plan, "lens_namespace", "") or "").strip()
    legacy = await read_legacy_handoff_marker(
        runner,
        lens_namespace=lens_namespace,
        namespaces=handoff_namespaces,
    )
    if legacy is not None:
        return legacy, LEGACY_MARKER_SOURCE
    return None, LIVE_SOURCE


def persist_admin_namespace_ownership(cluster_id: str | None, data: Mapping[str, Any] | None) -> None:
    """Record ``namespace.<name>.createdByLens`` evidence from administrator data.

    The administrator script writes it into ``lens-admin-verification`` and the
    legacy handoff marker; a reused namespace keeps the proof recorded when Lens
    first created it. It is stored only in this cluster's component detections
    (never written back into the record), and creation proof is sticky.
    """
    if not cluster_id or not isinstance(data, Mapping):
        return
    namespaces = read_marker_namespaces(data)
    if not namespaces:
        return
    try:
        from llm_d_lens.db.dao.cluster import ClusterDao  # noqa: PLC0415

        ClusterDao().mutate_component_detections(
            cluster_id,
            lambda stored: merge_namespace_ownership(stored, namespaces),
        )
    except Exception:  # noqa: BLE001 - ownership caching must not fail detection
        logger.warning("Could not record namespace ownership for %s", cluster_id, exc_info=True)


def persist_detected_namespace_ownership(
    cluster_id: str | None,
    results: Mapping[str, ComponentDetection],
) -> None:
    """Record live ``namespace:<ns>`` reuse observations as not Lens-created.

    A skipped namespace was already present when Lens read it. Persisting
    ``createdByLens: false`` keeps a later plan mode or default from being
    mistaken for proof of creation; :func:`merge_namespace_ownership` keeps an
    earlier ``true`` proof sticky.
    """
    if not cluster_id:
        return
    entries: dict[str, dict[str, Any]] = {}
    for key, result in results.items():
        match = re.fullmatch(r"namespace:(.+)", str(key))
        if match is None or result.state != COMPONENT_STATE_SKIPPED:
            continue
        namespace = str(result.namespace or match.group(1)).strip()
        if not namespace:
            continue
        entries[namespace] = {
            "createdByLens": False,
            "source": "detection",
            "updatedAt": datetime.now(UTC).isoformat(),
        }
    if not entries:
        return
    try:
        from llm_d_lens.db.dao.cluster import ClusterDao  # noqa: PLC0415

        ClusterDao().mutate_component_detections(
            cluster_id,
            lambda stored: merge_namespace_ownership(stored, entries),
        )
    except Exception:  # noqa: BLE001 - ownership caching must not fail detection
        logger.warning("Could not record namespace ownership for %s", cluster_id, exc_info=True)


def persist_detected_legacy_authz_ids(
    cluster_id: str | None,
    results: Mapping[str, ComponentDetection],
) -> None:
    """Persist legacy ``cluster/<id>`` aliases discovered for ``gateway.authz``."""
    if not cluster_id:
        return
    result = results.get("gateway.authz")
    if result is None or not result.metadata:
        return
    raw = result.metadata.get("legacyAuthzClusterIds")
    if isinstance(raw, str):
        values = [item.strip() for item in raw.split(",") if item.strip()]
    elif isinstance(raw, (list, tuple, set)):
        values = [str(item).strip() for item in raw if str(item).strip()]
    else:
        return
    from . import registry  # noqa: PLC0415

    for legacy_id in values:
        try:
            registry.record_legacy_authz_cluster_id(cluster_id, legacy_id)
        except Exception as error:  # noqa: BLE001 - reuse is an optimisation
            logger.debug("Could not record legacy authz id %s for %s: %s", legacy_id, cluster_id, error)


def _entry_crd_info(
    entry: Mapping[str, Any],
) -> tuple[dict[str, str], dict[str, str], bool, str]:
    metadata = entry.get("metadata") if isinstance(entry.get("metadata"), Mapping) else {}
    raw_versions = metadata.get("crdVersions")
    if raw_versions is None:
        raw_versions = entry.get("crdVersions")
    raw_required = metadata.get("requiredCrdVersions")
    if raw_required is None:
        raw_required = entry.get("requiredCrdVersions")
    raw_verified = metadata.get("versionVerified")
    if raw_verified is None:
        raw_verified = entry.get("versionVerified")
    verified = raw_verified if isinstance(raw_verified, bool) else str(raw_verified or "").strip().lower() == "true"
    version_source = str(metadata.get("versionSource") or entry.get("versionSource") or "").strip()
    return (
        _decode_crd_version_map(raw_versions),
        _decode_crd_version_map(raw_required),
        verified,
        version_source,
    )


def _crd_entry_proof_valid(
    spec: DetectionSpec,
    entry: Mapping[str, Any],
) -> tuple[bool, dict[str, str], dict[str, str], str]:
    detected, required, verified, version_source = _entry_crd_info(entry)
    pinned = _normalized_crd_version_map(_spec_required_crd_versions(spec))
    proof = (
        verified and _normalized_crd_version_map(required) == pinned and _normalized_crd_version_map(detected) == pinned
    )
    return proof, detected, required, version_source


def _component_version_metadata(version_verified: bool, version_source: str | None = None) -> dict[str, Any]:
    metadata: dict[str, Any] = {"versionVerified": bool(version_verified)}
    if version_source:
        metadata["versionSource"] = version_source
    return metadata


def _is_versioned_component_spec(spec: DetectionSpec) -> bool:
    return (
        (spec.kind == "crds" and spec.crd_version_required)
        or spec.version_signal is not None
        or spec.upgradeable_namespace
    )


def _proof_entry_key(entry: Any) -> str | None:
    if isinstance(entry, ComponentDetection):
        return entry.key or None
    if isinstance(entry, Mapping):
        value = str(entry.get("key") or "").strip()
        return value or None
    value = str(getattr(entry, "key", "") or "").strip()
    return value or None


def _requirement_from_mapping(data: Mapping[str, Any]) -> VersionedComponentRequirement | None:
    key = str(data.get("key") or "").strip()
    if not key:
        return None
    raw_crd_versions = data.get("crd_versions", data.get("crdVersions", ()))
    crd_versions: list[tuple[str, str | None]] = []
    if isinstance(raw_crd_versions, Mapping):
        for name, version in raw_crd_versions.items():
            crd_versions.append((str(name), str(version) if version is not None else None))
    elif isinstance(raw_crd_versions, Sequence) and not isinstance(raw_crd_versions, (str, bytes)):
        for pair in raw_crd_versions:
            if isinstance(pair, Sequence) and not isinstance(pair, (str, bytes)) and len(pair) >= 2:
                crd_versions.append((str(pair[0]), str(pair[1]) if pair[1] is not None else None))
    raw_required = data.get("required_crd_versions", data.get("requiredCrdVersions"))
    if isinstance(raw_required, Mapping):
        required = {str(name): str(version) for name, version in raw_required.items() if str(name) and str(version)}
    elif raw_required not in (None, ""):
        required = _decode_crd_version_map(raw_required)
    else:
        required = {name: str(version) for name, version in crd_versions if version is not None}
    raw_bundles = data.get("crd_bundles", data.get("crdBundles", ()))
    crd_bundles: list[tuple[str, tuple[str, ...]]] = []
    if isinstance(raw_bundles, Mapping):
        crd_bundles = [(str(bundle), tuple(str(name) for name in names)) for bundle, names in raw_bundles.items()]
    elif isinstance(raw_bundles, Sequence) and not isinstance(raw_bundles, (str, bytes)):
        for item in raw_bundles:
            if isinstance(item, Sequence) and not isinstance(item, (str, bytes)) and len(item) >= 2:
                names = item[1]
                crd_bundles.append((str(item[0]), tuple(str(name) for name in names)))
    raw_owned = data.get("owned_namespaces", data.get("ownedNamespaces", ()))
    owned_namespaces: list[str] = []
    if isinstance(raw_owned, str):
        if raw_owned:
            owned_namespaces.append(raw_owned)
    elif isinstance(raw_owned, Sequence) and not isinstance(raw_owned, (str, bytes)):
        owned_namespaces = [str(namespace) for namespace in raw_owned if str(namespace)]
    return VersionedComponentRequirement(
        key=key,
        kind=str(data.get("kind") or ("crds" if required else "deployment")),
        namespace=str(data.get("namespace") or ""),
        required_version=str(data.get("required_version", data.get("requiredVersion")) or "") or None,
        version_signal=str(data.get("version_signal", data.get("versionSignal")) or "") or None,
        upgradeable_namespace=bool(data.get("upgradeable_namespace", data.get("upgradeableNamespace", False))),
        owned_namespaces=tuple(owned_namespaces),
        required_crd_versions=required,
        crd_versions=tuple(crd_versions),
        crd_bundles=tuple(crd_bundles),
        spec=data.get("spec") if isinstance(data.get("spec"), DetectionSpec) else None,
    )


def _resolve_versioned_requirement(
    plan_or_requirement: Any,
    entry: Any,
    key: str | None,
) -> VersionedComponentRequirement | None:
    if isinstance(plan_or_requirement, VersionedComponentRequirement):
        return plan_or_requirement
    if isinstance(plan_or_requirement, DetectionSpec):
        if _is_versioned_component_spec(plan_or_requirement):
            return _versioned_requirement_from_spec(plan_or_requirement)
        return None
    if isinstance(plan_or_requirement, Mapping):
        if "key" in plan_or_requirement and any(
            field in plan_or_requirement
            for field in (
                "required_crd_versions",
                "requiredCrdVersions",
                "crd_versions",
                "crdVersions",
                "required_version",
                "requiredVersion",
                "version_signal",
                "versionSignal",
                "owned_namespaces",
                "ownedNamespaces",
                "kind",
            )
        ):
            return _requirement_from_mapping(plan_or_requirement)
        entry_key = key or _proof_entry_key(entry)
        if entry_key and entry_key in plan_or_requirement:
            candidate = plan_or_requirement[entry_key]
            if isinstance(candidate, VersionedComponentRequirement):
                return candidate
            if isinstance(candidate, DetectionSpec):
                return _versioned_requirement_from_spec(candidate)
            if isinstance(candidate, Mapping):
                return _requirement_from_mapping(candidate)
        return None
    entry_key = key or _proof_entry_key(entry)
    if not entry_key:
        return None
    try:
        return versioned_component_requirements(plan_or_requirement).get(entry_key)
    except Exception:  # noqa: BLE001 - malformed plan cannot prove a version
        return None


def _proof_entry_mapping(entry: Any) -> Mapping[str, Any]:
    if isinstance(entry, Mapping):
        return entry
    if isinstance(entry, ComponentDetection):
        metadata = entry.metadata if isinstance(entry.metadata, Mapping) else {}
        return {
            "state": entry.state,
            "version": entry.version,
            "requiredVersion": entry.required_version,
            "metadata": metadata,
        }
    metadata = getattr(entry, "metadata", None)
    return {
        "state": str(getattr(entry, "state", "") or ""),
        "version": getattr(entry, "version", None),
        "requiredVersion": getattr(entry, "required_version", None) or getattr(entry, "requiredVersion", None),
        "metadata": dict(metadata) if isinstance(metadata, Mapping) else {},
    }


def component_version_proof_current(
    plan_or_requirement: Any,
    entry_or_state_info: Any,
    *,
    key: str | None = None,
) -> bool:
    """Whether an entry proves the component is healthy at the current pin.

    ``plan_or_requirement`` may be a plan, a
    :class:`VersionedComponentRequirement` (from
    :func:`versioned_component_requirements`), a :class:`DetectionSpec`, or a
    mapping keyed by component key. ``entry_or_state_info`` is a
    :class:`ComponentDetection`, an authoritative/admin record entry, or a
    detection state mapping with ``state``, ``version``, ``requiredVersion``
    and ``metadata``.

    Only healthy states (``skipped-existing``, ``running``, ``installed``)
    count. CRD metadata must set ``versionVerified`` true and carry normalized
    ``requiredCrdVersions`` and ``crdVersions`` equal to the current pin map.
    The LWS controller must set ``versionVerified`` true with normalized
    ``version`` and ``requiredVersion`` equal to the current pin. ``versionSource``
    is diagnostic and never satisfies the proof by itself.
    """
    requirement = _resolve_versioned_requirement(plan_or_requirement, entry_or_state_info, key)
    if requirement is None:
        return False
    entry = _proof_entry_mapping(entry_or_state_info)
    state = str(entry.get("state") or "").strip()
    if state not in _HEALTHY_COMPONENT_STATES:
        return False
    detected_map, required_map, verified, _version_source = _entry_crd_info(entry)
    if requirement.kind == "crds" or requirement.required_crd_versions:
        pinned = _normalized_crd_version_map(requirement.required_crd_versions)
        if not pinned:
            return False
        return (
            verified is True
            and _normalized_crd_version_map(required_map) == pinned
            and _normalized_crd_version_map(detected_map) == pinned
        )
    if not requirement.required_version or verified is not True:
        return False
    raw_version = entry.get("version")
    raw_required = entry.get("requiredVersion")
    if raw_required is None:
        raw_required = entry.get("required_version")
    expected = _normalize_version(requirement.required_version)
    if not expected or raw_version is None or raw_required is None:
        return False
    return _normalize_version(str(raw_version)) == expected and _normalize_version(str(raw_required)) == expected


def _crd_current_versions(spec: DetectionSpec, detected: Mapping[str, str]) -> dict[str, str]:
    pinned = _spec_required_crd_versions(spec)
    result: dict[str, str] = {}
    for name, _ in spec.crd_versions:
        value = detected.get(name) or pinned.get(name)
        if value:
            result[name] = value
    return result


def _verified_crd_metadata(
    spec: DetectionSpec,
    detected: Mapping[str, str],
    *,
    version_source: str,
    source: str,
    verified_at: str = "",
) -> dict[str, Any]:
    pinned = _spec_required_crd_versions(spec)
    statuses = {name: "match" for name, _ in spec.crd_versions}
    metadata = _crd_metadata(
        spec,
        crd_versions=_crd_current_versions(spec, detected) or pinned,
        statuses=statuses,
        version_verified=True,
        version_source=version_source,
    )
    metadata["source"] = source
    if verified_at:
        metadata["verifiedAt"] = verified_at
    return metadata


def _unverified_crd_metadata(
    spec: DetectionSpec,
    detected: Mapping[str, str],
    *,
    version_source: str,
    source: str,
    verified_at: str = "",
) -> dict[str, Any]:
    statuses = {name: "unverified" for name, _ in spec.crd_versions}
    metadata = _crd_metadata(
        spec,
        crd_versions=detected,
        statuses=statuses,
        version_verified=False,
        version_source=version_source,
    )
    metadata["source"] = source
    if verified_at:
        metadata["verifiedAt"] = verified_at
    return metadata


def _merge_versioned_crd_record_entry(
    spec: DetectionSpec,
    entry: Mapping[str, Any],
    current: ComponentDetection | None,
    *,
    source: str,
    verified_at: str,
    when: str,
) -> ComponentDetection | None:
    proof_valid, detected, _required, version_source = _crd_entry_proof_valid(spec, entry)
    proof_valid = proof_valid and component_version_proof_current(spec, entry)
    live_unknown = current is None or current.state == COMPONENT_STATE_UNKNOWN
    live_unverified_skip = (
        current is not None
        and current.state == COMPONENT_STATE_SKIPPED
        and current.metadata.get("versionVerified") is not True
    )
    entry_namespace = str(entry.get("namespace") or "").strip()
    raw_version = str(entry.get("version") or "").strip() or None
    controller_namespace = str(entry.get("controllerNamespace") or "").strip() or None
    if proof_valid:
        if not (live_unknown or live_unverified_skip):
            return None
        metadata = _verified_crd_metadata(
            spec,
            detected,
            version_source=source,
            source=source,
            verified_at=verified_at,
        )
        version = next(
            (str(metadata["crdVersions"][name]) for name, _ in spec.crd_versions if name in metadata["crdVersions"]),
            raw_version,
        )
        detail = (
            f"Reused from the {'earlier admin handoff' if source == LEGACY_MARKER_SOURCE else 'administrator verification'}"
            f"{when}; your kubeconfig can't re-check it."
        )
        return ComponentDetection(
            key=spec.key,
            title=spec.title,
            state=COMPONENT_STATE_SKIPPED,
            namespace=entry_namespace or spec.namespace,
            version=version,
            required_version=spec.required_version,
            detail=detail,
            controller_namespace=controller_namespace,
            metadata=metadata,
        )
    if not live_unknown:
        return None
    metadata = _unverified_crd_metadata(
        spec,
        detected,
        version_source=version_source or source,
        source=source,
        verified_at=verified_at,
    )
    detail = (
        f"Administrator record for {spec.title} does not verify the currently pinned CRD bundle versions; "
        f"live version re-verification is needed{when}."
    )
    return ComponentDetection(
        key=spec.key,
        title=spec.title,
        state=COMPONENT_STATE_SKIPPED,
        namespace=entry_namespace or spec.namespace,
        version=raw_version,
        required_version=spec.required_version,
        detail=detail,
        controller_namespace=controller_namespace,
        metadata=metadata,
    )


def _merge_versioned_component_record_entry(
    spec: DetectionSpec,
    entry: Mapping[str, Any],
    current: ComponentDetection | None,
    *,
    source: str,
    verified_at: str,
    when: str,
) -> ComponentDetection | None:
    """Proof gate for a version-signalled provider (the LWS controller)."""
    proof_valid = component_version_proof_current(spec, entry)
    live_unknown = current is None or current.state == COMPONENT_STATE_UNKNOWN
    live_unverified_skip = (
        current is not None
        and current.state == COMPONENT_STATE_SKIPPED
        and current.metadata.get("versionVerified") is not True
    )
    entry_namespace = str(entry.get("namespace") or "").strip()
    raw_version = str(entry.get("version") or "").strip() or None
    controller_namespace = str(entry.get("controllerNamespace") or "").strip() or None
    entry_metadata = entry.get("metadata") if isinstance(entry.get("metadata"), Mapping) else {}
    version_source = str(entry_metadata.get("versionSource") or entry.get("versionSource") or "").strip()
    if proof_valid:
        if not (live_unknown or live_unverified_skip):
            return None
        metadata = dict(entry_metadata)
        metadata["versionVerified"] = True
        metadata["source"] = source
        if verified_at:
            metadata["verifiedAt"] = verified_at
        if version_source and not metadata.get("versionSource"):
            metadata["versionSource"] = version_source
        detail = (
            f"Reused from the {'earlier admin handoff' if source == LEGACY_MARKER_SOURCE else 'administrator verification'}"
            f"{when}; your kubeconfig can't re-check it."
        )
        return ComponentDetection(
            key=spec.key,
            title=spec.title,
            state=COMPONENT_STATE_SKIPPED,
            namespace=entry_namespace or spec.namespace,
            version=raw_version,
            required_version=spec.required_version,
            detail=detail,
            controller_namespace=controller_namespace,
            metadata=metadata,
        )
    if not live_unknown:
        return None
    metadata = dict(entry_metadata)
    metadata["versionVerified"] = False
    metadata["source"] = source
    if verified_at:
        metadata["verifiedAt"] = verified_at
    if version_source:
        metadata["versionSource"] = version_source
    detail = (
        f"Administrator record for {spec.title} does not verify the currently pinned version; "
        f"live version re-verification is needed{when}."
    )
    return ComponentDetection(
        key=spec.key,
        title=spec.title,
        state=COMPONENT_STATE_SKIPPED,
        namespace=entry_namespace or spec.namespace,
        version=raw_version,
        required_version=spec.required_version,
        detail=detail,
        controller_namespace=controller_namespace,
        metadata=metadata,
    )


def merge_admin_record_results(
    results: Mapping[str, ComponentDetection],
    data: Mapping[str, Any] | None,
    specs: Sequence[DetectionSpec],
    *,
    source: str = ADMIN_VERIFICATION_SOURCE,
    cluster_id: str | None = None,
    gateway_uid: str | None = None,
) -> dict[str, ComponentDetection]:
    """Reuse admin-verified component states for components live detection could not read.

    An entry is used only when it matches the current plan's requirements
    (component key, required/detected version). Namespace equality is enforced
    only for components Lens owns in its plan/lens namespace
    (``managed_namespace``); for cluster-wide or externally installed
    components the record's actual namespace is authoritative. Versions use the
    same normalized comparison as live detection. Versioned CRD entries are
    accepted as verified proof only when ``versionVerified`` is true and both
    the detected and required CRD version maps match the current pinned bundle
    versions; versionless or old-pin CRD records are downgraded to an
    unverified skip that requires live re-verification. A NodeFeatureRule
    record without a version is still accepted on state alone (the spec proves
    presence by its pinned markers); other components without a version
    require the record's own ``requiredVersion`` to match the plan. Entries
    that embed the Lens cluster id (``gateway.authz``) are accepted only for
    the same cluster id or a matching live Gateway UID; cluster-wide entries
    stay valid across cluster records.
    """
    merged = dict(results)
    if not isinstance(data, Mapping):
        return merged
    # A failed/partial record preserves diagnostic component states but is not
    # success evidence. Legacy markers predate the status field and stay valid.
    record_status = str(data.get("status") or "").strip().lower()
    if record_status and record_status != "complete":
        return merged
    components = read_marker_components(data)
    if not components:
        return merged
    by_key = {spec.key: spec for spec in specs}
    verified_at = str(data.get("completedAt") or data.get("verifiedAt") or "").strip()
    when = f" on {verified_at}" if verified_at else ""
    healthy = {COMPONENT_STATE_RUNNING, COMPONENT_STATE_SKIPPED, COMPONENT_STATE_INSTALLED}
    for key, entry in components.items():
        spec = by_key.get(key)
        if spec is None or not record_component_allowed(key):
            continue
        entry_cluster = ""
        same_gateway = False
        if record_component_cluster_scoped(key):
            entry_cluster = str(entry.get("clusterId") or "").strip()
            entry_gateway = str(entry.get("gatewayUid") or "").strip()
            same_gateway = bool(gateway_uid and entry_gateway and entry_gateway == gateway_uid)
            if key == "gateway.authz" and entry_cluster and entry_cluster != cluster_id:
                # A live other record still owns this authz entry; a shared
                # Gateway UID must not let the new record claim it.
                from .registry import get_cluster  # noqa: PLC0415

                if get_cluster(entry_cluster) is not None:
                    continue
            if not same_gateway and (not cluster_id or entry_cluster != cluster_id):
                continue
        current = merged.get(key)
        if spec.kind == "crds" and spec.crd_version_required:
            if str(entry.get("state") or "") not in healthy:
                continue
            replacement = _merge_versioned_crd_record_entry(
                spec,
                entry,
                current,
                source=source,
                verified_at=verified_at,
                when=when,
            )
            if replacement is not None:
                merged[key] = replacement
            continue
        if spec.kind != "crds" and _is_versioned_component_spec(spec):
            if str(entry.get("state") or "") not in healthy:
                continue
            replacement = _merge_versioned_component_record_entry(
                spec,
                entry,
                current,
                source=source,
                verified_at=verified_at,
                when=when,
            )
            if replacement is not None:
                merged[key] = replacement
            continue
        if current is not None and current.state != COMPONENT_STATE_UNKNOWN:
            continue
        if str(entry.get("state") or "") not in healthy:
            continue
        entry_required = str(entry.get("requiredVersion") or "").strip()
        if spec.required_version and entry_required and not _versions_match(entry_required, spec.required_version):
            continue
        raw_version = str(entry.get("version") or "").strip() or None
        if spec.required_version:
            if raw_version:
                if not _versions_match(raw_version, spec.required_version):
                    continue
            elif entry_required:
                if not _versions_match(entry_required, spec.required_version):
                    continue
            elif spec.kind not in {"crds", "nfd-rules"}:
                # Presence-only specs can prove a versioned CRD/rule set is at
                # the planned version; other components need a readable version
                # or a matching record requiredVersion.
                continue
        entry_namespace = str(entry.get("namespace") or "").strip()
        if spec.managed_namespace and spec.namespace and entry_namespace and entry_namespace != spec.namespace:
            continue
        metadata = dict(entry.get("metadata") or {}) if isinstance(entry.get("metadata"), Mapping) else {}
        metadata["source"] = source
        if verified_at:
            metadata["verifiedAt"] = verified_at
        if key == "gateway.authz" and same_gateway and entry_cluster and entry_cluster != cluster_id:
            # An older record's policy may still carry the old cluster id; it
            # targets the same live Gateway, so accept it as a legacy alias
            # only when that id no longer resolves to a live record and no
            # other record already owns it.
            from .registry import cluster_ids_for_legacy_authz_id, get_cluster  # noqa: PLC0415

            try:
                still_live = get_cluster(entry_cluster) is not None
                owned_elsewhere = bool(set(cluster_ids_for_legacy_authz_id(entry_cluster)) - {cluster_id or ""})
            except Exception:  # noqa: BLE001 - unreadable means "not proven"
                still_live = True
                owned_elsewhere = True
            if owned_elsewhere:
                continue
            if not still_live:
                metadata["legacyAuthzClusterIds"] = [entry_cluster]
        merged[key] = ComponentDetection(
            key=key,
            title=spec.title,
            state=COMPONENT_STATE_SKIPPED,
            namespace=entry_namespace or spec.namespace,
            version=raw_version,
            required_version=spec.required_version,
            detail=(
                f"Reused from the {'earlier admin handoff' if source == LEGACY_MARKER_SOURCE else 'administrator verification'}"
                f"{when}; your kubeconfig can't re-check it."
            ),
            controller_namespace=str(entry.get("controllerNamespace") or "").strip() or None,
            metadata=metadata,
        )
    return merged


def _crd_recordable_result(result: ComponentDetection) -> bool:
    healthy = {COMPONENT_STATE_RUNNING, COMPONENT_STATE_SKIPPED, COMPONENT_STATE_INSTALLED}
    if not _is_crd_version_metadata(result.metadata):
        return str(result.state) in healthy
    return str(result.state) in healthy and result.metadata.get("versionVerified") is True


def _append_crd_record_fields(data: dict[str, str], safe: str, metadata: Mapping[str, Any]) -> None:
    """Write CRD verification metadata as flat ConfigMap fields.

    ``crdVersions`` and ``requiredCrdVersions`` use stable ``name=version,...``
    text sorted by CRD name, matching ``_encode_crd_version_map``.
    """
    version_verified = metadata.get("versionVerified") is True
    data[f"component.{safe}.versionVerified"] = "true" if version_verified else "false"
    version_source = str(metadata.get("versionSource") or "").strip()
    if version_source:
        data[f"component.{safe}.versionSource"] = version_source
    crd_versions = _encode_crd_version_map(
        metadata.get("crdVersions") if isinstance(metadata.get("crdVersions"), Mapping) else None
    )
    if crd_versions:
        data[f"component.{safe}.crdVersions"] = crd_versions
    required_versions = _encode_crd_version_map(
        metadata.get("requiredCrdVersions") if isinstance(metadata.get("requiredCrdVersions"), Mapping) else None
    )
    if required_versions:
        data[f"component.{safe}.requiredCrdVersions"] = required_versions


def admin_verification_data(
    results: Mapping[str, ComponentDetection],
    *,
    plan_hash: str,
    cluster_id: str | None,
) -> dict[str, str]:
    """Serialize live component results in the marker ConfigMap data format."""
    data: dict[str, str] = {
        "planHash": str(plan_hash or ""),
        "clusterId": str(cluster_id or ""),
        "completedAt": datetime.now(UTC).isoformat(),
        "status": "complete",
    }
    for key, result in results.items():
        if not _crd_recordable_result(result):
            continue
        safe = _marker_key(key)
        data[f"component.{safe}.key"] = key
        data[f"component.{safe}.state"] = str(result.state)
        if result.namespace:
            data[f"component.{safe}.namespace"] = str(result.namespace)
        if result.version:
            data[f"component.{safe}.version"] = str(result.version)
        if result.required_version:
            data[f"component.{safe}.requiredVersion"] = str(result.required_version)
        if result.detail:
            data[f"component.{safe}.detail"] = str(result.detail)
        if result.controller_namespace:
            data[f"component.{safe}.controllerNamespace"] = str(result.controller_namespace)
        if record_component_cluster_scoped(key):
            data[f"component.{safe}.clusterId"] = str(cluster_id or "")
        metadata = result.metadata or {}
        if _is_crd_version_metadata(metadata):
            _append_crd_record_fields(data, safe, metadata)
        for meta_key, meta_value in metadata.items():
            if meta_key in _CRD_RECORD_METADATA_KEYS:
                continue
            if isinstance(meta_value, Mapping):
                rendered = ",".join(f"{k}={v}" for k, v in sorted(meta_value.items()))
            elif isinstance(meta_value, (list, tuple)):
                rendered = ",".join(str(item) for item in meta_value)
            else:
                rendered = str(meta_value)
            data[f"component.{safe}.{meta_key}"] = rendered
    return data


def _component_safe_key(record_key: str) -> str | None:
    """Extract the sanitized component key from a ``component.<safe>.<field>`` record key."""
    if not record_key.startswith("component."):
        return None
    remainder = record_key[len("component.") :]
    safe, _, field = remainder.rpartition(".")
    if not safe or not field:
        return None
    return safe


def _should_prune_admin_record_entry(result: ComponentDetection) -> bool:
    """Whether a live result definitively invalidates a stored component entry.

    Unknown or unverifiable reads (including a versioned CRD unverified skip)
    must not erase an existing verified entry; the record may still prove the
    component when the restricted kubeconfig cannot re-check it. Only
    definitive non-matching/unhealthy results prune the stored entry.
    """
    if result.state in {COMPONENT_STATE_UNKNOWN, COMPONENT_STATE_VERSION_UNKNOWN}:
        return False
    if result.state == COMPONENT_STATE_SKIPPED and crd_metadata_unverified(result.metadata):
        return False
    return not _crd_recordable_result(result)


def _pruned_admin_verification_data(
    existing: Mapping[str, Any],
    results: Mapping[str, ComponentDetection],
) -> dict[str, str]:
    """Preserve shared-record data while removing stale current-plan entries.

    Only component safe keys belonging to components present in ``results``
    are candidates for pruning; entries for components outside this plan stay
    untouched because the verification ConfigMap is shared across cluster
    records.
    """
    safe_to_result = {_marker_key(key): result for key, result in results.items()}
    pruned: dict[str, str] = {}
    for raw_key, raw_value in existing.items():
        key = str(raw_key)
        if key.startswith("component."):
            safe = _component_safe_key(key)
            result = safe_to_result.get(safe) if safe is not None else None
            if result is not None and _should_prune_admin_record_entry(result):
                continue
        pruned[key] = str(raw_value)
    return pruned


async def _write_admin_verification_record(
    runner: Any,
    namespace: str,
    data: Mapping[str, str],
    *,
    cluster_id: str | None,
    removed_keys: Sequence[str] = (),
) -> bool:
    """Write the record and explicitly delete keys that disappeared.

    ``kubectl apply`` keeps live keys that exist neither in the new manifest
    nor in ``last-applied-configuration``. The administrator script adds
    component entries with ``kubectl patch --type merge``, so such keys can be
    present live without ever being applied. Removing them from the manifest is
    therefore not enough; a merge patch with explicit ``null`` values deletes
    them.
    """
    manifest = {
        "apiVersion": "v1",
        "kind": "ConfigMap",
        "metadata": {
            "name": ADMIN_VERIFICATION_CONFIGMAP,
            "namespace": namespace,
            "labels": {"app.kubernetes.io/managed-by": "lens"},
        },
        "data": dict(data),
    }
    try:
        result = await runner.run(
            ["kubectl", "apply", "-f", "-"],
            input=json.dumps(manifest),
            timeout=_KUBECTL_TIMEOUT,
        )
    except (FileNotFoundError, TimeoutError, OSError):
        return False
    if not isinstance(result, CommandResult) or result.returncode != 0:
        logger.debug(
            "Could not write the administrator verification record for cluster %s: %s",
            cluster_id,
            getattr(result, "stderr", "") or getattr(result, "stdout", ""),
        )
        return False
    if not removed_keys:
        return True
    patch = {"data": {str(key): None for key in sorted(removed_keys)}}
    try:
        result = await runner.run(
            [
                "kubectl",
                "patch",
                "configmap",
                ADMIN_VERIFICATION_CONFIGMAP,
                "-n",
                namespace,
                "--type",
                "merge",
                "-p",
                json.dumps(patch),
            ],
            timeout=_KUBECTL_TIMEOUT,
        )
    except (FileNotFoundError, TimeoutError, OSError):
        return False
    if not isinstance(result, CommandResult) or result.returncode != 0:
        logger.debug(
            "Could not prune the administrator verification record for cluster %s: %s",
            cluster_id,
            getattr(result, "stderr", "") or getattr(result, "stdout", ""),
        )
        return False
    return True


async def persist_admin_verification_record(
    runner: Any,
    plan: Any,
    *,
    plan_hash: str,
    cluster_id: str | None,
    results: Mapping[str, ComponentDetection],
) -> bool:
    """Best-effort write of the lens-namespace verification record.

    Only successful live verifications are recorded. Definitive non-matching
    or unhealthy current-plan component entries (for example an outdated or
    version-mismatched CRD bundle) are removed so a later restricted read
    cannot reuse an old verified record, while unverifiable reads and entries
    for components outside this plan are preserved. A restricted identity
    whose namespace Role grants only ``get`` fails this write; that is expected
    and never blocks detection. Returns whether the ConfigMap was written.
    """
    namespace = str(getattr(plan, "lens_namespace", "") or "").strip()
    if not namespace or not callable(getattr(runner, "run", None)):
        return False
    new_data = admin_verification_data(results, plan_hash=plan_hash, cluster_id=cluster_id)
    existing = await read_admin_verification_record(runner, plan)
    removed_keys: list[str] = []
    if isinstance(existing, Mapping):
        existing_data = {str(key): str(value) for key, value in existing.items()}
        merged_data = _pruned_admin_verification_data(existing_data, results)
        merged_data.update(new_data)
        removed_keys = sorted(key for key in existing_data if key not in merged_data)
    else:
        merged_data = new_data
    return await _write_admin_verification_record(
        runner,
        namespace,
        merged_data,
        cluster_id=cluster_id,
        removed_keys=removed_keys,
    )


async def _prune_admin_verification_record(
    runner: Any,
    plan: Any,
    *,
    cluster_id: str | None,
    results: Mapping[str, ComponentDetection],
) -> bool:
    """Prune definitive stale entries without writing an incomplete completion record."""
    namespace = str(getattr(plan, "lens_namespace", "") or "").strip()
    if not namespace or not callable(getattr(runner, "run", None)):
        return False
    existing = await read_admin_verification_record(runner, plan)
    if not isinstance(existing, Mapping):
        return False
    existing_data = {str(key): str(value) for key, value in existing.items()}
    pruned_data = _pruned_admin_verification_data(existing_data, results)
    if pruned_data == existing_data:
        return False
    removed_keys = sorted(key for key in existing_data if key not in pruned_data)
    return await _write_admin_verification_record(
        runner,
        namespace,
        pruned_data,
        cluster_id=cluster_id,
        removed_keys=removed_keys,
    )


async def detect_components_with_admin_record_and_record(
    runner: Any,
    plan: Any,
    *,
    plan_hash: str = "",
    cluster_id: str | None = None,
    persist_record: bool = False,
    persist_state: bool = True,
    handoff_namespaces: Sequence[str] = (),
) -> tuple[dict[str, ComponentDetection], Mapping[str, Any] | None]:
    """Live detection, merged administrator evidence, and the evidence used.

    Precedence is live detection, then ``lens-admin-verification``, then the
    newest matching completed legacy handoff marker. ``persist_state=False``
    skips DB state writes (legacy aliases and namespace ownership); callers
    that must stay read-only also keep ``persist_record=False``.
    """
    results = await detect_components(runner, plan, cluster_id=cluster_id, persist_state=persist_state)
    if persist_state:
        persist_detected_namespace_ownership(cluster_id, results)
    if persist_record:
        if all(result.state != COMPONENT_STATE_UNKNOWN for result in results.values()):
            await persist_admin_verification_record(
                runner,
                plan,
                plan_hash=plan_hash,
                cluster_id=cluster_id,
                results=results,
            )
        else:
            await _prune_admin_verification_record(
                runner,
                plan,
                cluster_id=cluster_id,
                results=results,
            )
    evidence, source = await read_admin_evidence(runner, plan, handoff_namespaces=handoff_namespaces)
    # Only the administrator verification record (or Lens's own DB) may prove
    # namespace creation. A legacy handoff marker is writable by the edit
    # identity, so it must never claim createdByLens.
    if persist_state and source == ADMIN_VERIFICATION_SOURCE:
        persist_admin_namespace_ownership(cluster_id, evidence)
    gateway_uid = None
    if cluster_id:
        try:
            from .registry import gateway_uid_for_cluster  # noqa: PLC0415

            gateway_uid = gateway_uid_for_cluster(cluster_id)
        except Exception:  # noqa: BLE001 - record merge must not fail on the UID cache
            gateway_uid = None
    if gateway_uid is None:
        gateway_uid = await _plan_live_gateway_uid(runner, plan, cluster_id)
    merged = merge_admin_record_results(
        results,
        evidence,
        component_specs(plan),
        source=source,
        cluster_id=cluster_id,
        gateway_uid=gateway_uid,
    )
    if persist_state:
        persist_detected_legacy_authz_ids(cluster_id, merged)
    return merged, evidence


async def detect_components_with_admin_record(
    runner: Any,
    plan: Any,
    *,
    plan_hash: str = "",
    cluster_id: str | None = None,
    persist_record: bool = False,
    persist_state: bool = True,
    handoff_namespaces: Sequence[str] = (),
) -> dict[str, ComponentDetection]:
    """Live detection, then administrator evidence, then unknown."""
    merged, _record = await detect_components_with_admin_record_and_record(
        runner,
        plan,
        plan_hash=plan_hash,
        cluster_id=cluster_id,
        persist_record=persist_record,
        persist_state=persist_state,
        handoff_namespaces=handoff_namespaces,
    )
    return merged


def detection_summary(results: Mapping[str, ComponentDetection]) -> dict[str, Any]:
    components = [result.to_dict() for result in results.values()]
    return {
        "components": components,
        "skipped": [item["key"] for item in components if item["action"] == "skip"],
        "install": [item["key"] for item in components if item["action"] in {"install", "upgrade"}],
        "errors": [item["key"] for item in components if item["action"] == "error"],
        "adminRequired": [item["key"] for item in components if item["action"] == "admin"],
    }


def _marker_key(key: str) -> str:
    return _SAFE_MARKER_KEY_RE.sub("-", key)[:200]


def _authoritative_entry(result: ComponentDetection, *, source: str) -> dict[str, Any] | None:
    if crd_metadata_unverified(result.metadata):
        return None
    entry = {
        "namespace": result.namespace,
        "version": result.version,
        "requiredVersion": result.required_version,
        "state": result.state,
        "source": source,
        "controllerNamespace": result.controller_namespace,
        "updatedAt": datetime.now(UTC).isoformat(),
    }
    if result.metadata:
        entry["metadata"] = dict(result.metadata)
    return entry


def _cleared_crd_authoritative_entry(entry: Mapping[str, Any]) -> dict[str, Any]:
    """Strip stale verified CRD proof from an authoritative location.

    The location and installed ownership state are retained, but all CRD
    verification metadata is removed so a later restricted read treats the
    entry as unverified instead of revalidating a stale match.
    """
    cleaned = {key: value for key, value in entry.items() if key != "metadata"}
    metadata = dict(entry.get("metadata")) if isinstance(entry.get("metadata"), Mapping) else {}
    for key in _CRD_RECORD_METADATA_KEYS:
        metadata.pop(key, None)
    metadata.pop("source", None)
    metadata.pop("verifiedAt", None)
    if metadata:
        cleaned["metadata"] = metadata
    return cleaned


def detection_payload(
    results: Mapping[str, ComponentDetection],
    plan_hash: str,
    *,
    existing: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Cache envelope plus authoritative locations for skipped/installed components.

    Error results are deliberately not cached: they must be re-detected before
    an operation is blocked so a user who fixed the cluster is not stuck for a
    TTL. Authoritative locations do not expire and are kept separately. When
    detection cannot determine a component, a previously recorded location
    (for example from an administrator marker) is preserved. A definitive CRD
    non-match clears any previously verified CRD proof from authoritative state
    so a later restricted read cannot revalidate a stale match.
    """
    cache_components = {key: result.to_dict() for key, result in results.items() if not result.is_error}
    error_keys = [key for key, result in results.items() if result.is_error]
    authoritative = authoritative_locations(existing)
    definitive_crd_non_matches = {
        COMPONENT_STATE_ABSENT,
        COMPONENT_STATE_OUTDATED,
        COMPONENT_STATE_VERSION_MISMATCH,
    }
    for key, result in results.items():
        if result.state in definitive_crd_non_matches and _is_crd_version_metadata(result.metadata):
            previous = authoritative.get(key)
            if previous is not None:
                authoritative[key] = _cleared_crd_authoritative_entry(previous)
            continue
        if not (result.is_skipped or result.state == COMPONENT_STATE_RUNNING):
            continue
        previous = authoritative.get(key)
        if previous is not None and previous.get("state") == COMPONENT_STATE_INSTALLED:
            # Live detection cannot distinguish a Lens-installed component from
            # one that predated Lens: it reports every healthy component as
            # skipped-existing. Never downgrade the durable install record, or
            # cluster deletion would later treat Lens-owned resources as
            # pre-existing and keep them.
            continue
        entry = _authoritative_entry(result, source="lens")
        if entry is None:
            continue
        if previous is not None:
            previous_metadata = previous.get("metadata") if isinstance(previous.get("metadata"), Mapping) else {}
            if (
                _is_crd_version_metadata(previous_metadata)
                and previous_metadata.get("versionVerified") is True
                and not _is_crd_version_metadata(entry.get("metadata"))
            ):
                continue
        if entry.get("controllerNamespace") is None and previous is not None:
            entry["controllerNamespace"] = previous.get("controllerNamespace")
        authoritative[key] = entry
    # Start from the existing store so keys this function does not own (for
    # example ``crdsCreated``) survive every re-detection and finalization.
    payload: dict[str, Any] = dict(existing) if isinstance(existing, Mapping) else {}
    payload["cache"] = {
        "planHash": plan_hash,
        "computedAt": datetime.now(UTC).isoformat(),
        "components": cache_components,
        # Errors are not cached as results; their presence forces the next
        # evaluation to re-detect instead of trusting a stale failure.
        "errorKeys": error_keys,
    }
    payload["authoritative"] = authoritative
    return payload


def authoritative_components(
    results: Mapping[str, ComponentDetection],
) -> dict[str, dict[str, Any]]:
    components: dict[str, dict[str, Any]] = {}
    for key, result in results.items():
        entry = _authoritative_entry(result, source="lens")
        if entry is not None:
            components[key] = entry
    return components


def authoritative_locations(stored: Mapping[str, Any] | None) -> dict[str, dict[str, Any]]:
    """Long-lived healthy component locations (Lens detection or administrator marker)."""
    if not isinstance(stored, Mapping):
        return {}
    authoritative = stored.get("authoritative")
    if not isinstance(authoritative, Mapping):
        return {}
    healthy = {COMPONENT_STATE_RUNNING, COMPONENT_STATE_SKIPPED, COMPONENT_STATE_INSTALLED}
    return {
        str(key): dict(value)
        for key, value in authoritative.items()
        if isinstance(value, Mapping) and str(value.get("state") or "") in healthy
    }


def _stored_crd_detail(source: str) -> str:
    return (
        "Using the previously recorded Lens component state."
        if source == "lens"
        else "Using the administrator handoff marker result."
    )


def _merge_stored_crd_result(
    spec: DetectionSpec,
    entry: Mapping[str, Any],
    current: ComponentDetection | None,
    *,
    source: str,
) -> ComponentDetection | None:
    proof_valid, detected, _required, version_source = _crd_entry_proof_valid(spec, entry)
    proof_valid = proof_valid and component_version_proof_current(spec, entry)
    live_unknown = current is None or current.state == COMPONENT_STATE_UNKNOWN
    live_unverified_skip = (
        current is not None
        and current.state == COMPONENT_STATE_SKIPPED
        and current.metadata.get("versionVerified") is not True
    )
    entry_metadata = entry.get("metadata") if isinstance(entry.get("metadata"), Mapping) else {}
    provenance_source = str(entry_metadata.get("source") or source or "").strip()
    provenance_timestamp = str(entry_metadata.get("verifiedAt") or "").strip()
    entry_namespace = str(entry.get("namespace") or "") or None
    raw_version = str(entry.get("version") or "") or None
    controller_namespace = str(entry.get("controllerNamespace") or "") or None
    if proof_valid:
        if not (live_unknown or live_unverified_skip):
            return None
        detail = _stored_crd_detail(provenance_source or source)
        metadata = _verified_crd_metadata(
            spec,
            detected,
            version_source=version_source or provenance_source or source or ADMIN_VERIFICATION_SOURCE,
            source=provenance_source or source or ADMIN_VERIFICATION_SOURCE,
            verified_at=provenance_timestamp,
        )
        version = next(
            (str(metadata["crdVersions"][name]) for name, _ in spec.crd_versions if name in metadata["crdVersions"]),
            raw_version,
        )
        return ComponentDetection(
            key=spec.key,
            title=spec.title,
            state=COMPONENT_STATE_SKIPPED,
            namespace=entry_namespace or spec.namespace,
            version=version,
            required_version=spec.required_version,
            detail=detail,
            controller_namespace=controller_namespace,
            metadata=metadata,
        )
    if not live_unknown:
        return None
    metadata = _unverified_crd_metadata(
        spec,
        detected,
        version_source=version_source or provenance_source or source or ADMIN_VERIFICATION_SOURCE,
        source=provenance_source or source or ADMIN_VERIFICATION_SOURCE,
        verified_at=provenance_timestamp,
    )
    return ComponentDetection(
        key=spec.key,
        title=spec.title,
        state=COMPONENT_STATE_SKIPPED,
        namespace=entry_namespace or spec.namespace,
        version=raw_version,
        required_version=spec.required_version,
        detail="Administrator record for this component does not verify the currently pinned CRD bundle versions; live version re-verification is needed.",
        controller_namespace=controller_namespace,
        metadata=metadata,
    )


def _merge_stored_versioned_result(
    spec: DetectionSpec,
    entry: Mapping[str, Any],
    current: ComponentDetection | None,
    *,
    source: str,
) -> ComponentDetection | None:
    """Proof gate for a stored authoritative version-signalled component."""
    proof_valid = component_version_proof_current(spec, entry)
    live_unknown = current is None or current.state == COMPONENT_STATE_UNKNOWN
    current_metadata = current.metadata if current is not None and isinstance(current.metadata, Mapping) else {}
    live_unverified_skip = (
        current is not None
        and current.state == COMPONENT_STATE_SKIPPED
        and current_metadata.get("versionVerified") is not True
    )
    entry_metadata = entry.get("metadata") if isinstance(entry.get("metadata"), Mapping) else {}
    provenance_source = str(entry_metadata.get("source") or source or "").strip()
    provenance_timestamp = str(entry_metadata.get("verifiedAt") or "").strip()
    entry_namespace = str(entry.get("namespace") or "") or None
    raw_version = str(entry.get("version") or "") or None
    controller_namespace = str(entry.get("controllerNamespace") or "") or None
    version_source = str(entry_metadata.get("versionSource") or entry.get("versionSource") or "").strip()
    if proof_valid:
        if not (live_unknown or live_unverified_skip):
            return None
        metadata = dict(entry_metadata)
        metadata["versionVerified"] = True
        metadata["source"] = provenance_source or source or ADMIN_VERIFICATION_SOURCE
        if provenance_timestamp:
            metadata["verifiedAt"] = provenance_timestamp
        if version_source and not metadata.get("versionSource"):
            metadata["versionSource"] = version_source
        return ComponentDetection(
            key=spec.key,
            title=spec.title,
            state=COMPONENT_STATE_SKIPPED,
            namespace=entry_namespace or spec.namespace,
            version=raw_version,
            required_version=spec.required_version,
            detail=_stored_crd_detail(provenance_source or source),
            controller_namespace=controller_namespace,
            metadata=metadata,
        )
    if not live_unknown:
        return None
    metadata = dict(entry_metadata)
    metadata["versionVerified"] = False
    metadata["source"] = provenance_source or source or ADMIN_VERIFICATION_SOURCE
    if provenance_timestamp:
        metadata["verifiedAt"] = provenance_timestamp
    if version_source:
        metadata["versionSource"] = version_source
    return ComponentDetection(
        key=spec.key,
        title=spec.title,
        state=COMPONENT_STATE_SKIPPED,
        namespace=entry_namespace or spec.namespace,
        version=raw_version,
        required_version=spec.required_version,
        detail=(
            "Administrator record for this component does not verify the currently pinned version; "
            "live version re-verification is needed."
        ),
        controller_namespace=controller_namespace,
        metadata=metadata,
    )


def merge_authoritative_results(
    results: Mapping[str, ComponentDetection],
    stored: Mapping[str, Any] | None,
    specs: Sequence[DetectionSpec],
) -> dict[str, ComponentDetection]:
    """Replace undeterminable live results with persisted administrator locations."""
    locations = authoritative_locations(stored)
    if not locations:
        return dict(results)
    by_key = {spec.key: spec for spec in specs}
    titles = {spec.key: spec.title for spec in specs}
    merged = dict(results)
    for key, entry in locations.items():
        current = merged.get(key)
        spec = by_key.get(key)
        if spec is not None and spec.kind == "crds" and spec.crd_version_required:
            replacement = _merge_stored_crd_result(
                spec,
                entry,
                current,
                source=str(entry.get("source") or ""),
            )
            if replacement is not None:
                merged[key] = replacement
            continue
        if spec is not None and spec.kind != "crds" and _is_versioned_component_spec(spec):
            replacement = _merge_stored_versioned_result(
                spec,
                entry,
                current,
                source=str(entry.get("source") or ""),
            )
            if replacement is not None:
                merged[key] = replacement
            continue
        if current is not None and current.state != COMPONENT_STATE_UNKNOWN:
            continue
        title = current.title if current is not None else titles.get(key)
        if title is None:
            continue
        source = str(entry.get("source") or "")
        merged[key] = ComponentDetection(
            key=key,
            title=title,
            state=str(entry.get("state") or COMPONENT_STATE_SKIPPED),
            namespace=str(entry.get("namespace") or "") or None,
            version=str(entry.get("version") or "") or None,
            required_version=str(entry.get("requiredVersion") or "") or None,
            detail=_stored_crd_detail(source),
            controller_namespace=str(entry.get("controllerNamespace") or "") or None,
            metadata=dict(entry.get("metadata") or {}) if isinstance(entry.get("metadata"), Mapping) else {},
        )
    return merged


def run_component_decision(stored: Mapping[str, Any] | None, token: str, key: str) -> dict[str, Any] | None:
    """The install decision captured for one component earlier in this execution run."""
    if not isinstance(stored, Mapping):
        return None
    decisions = stored.get("runDecisions")
    if not isinstance(decisions, Mapping) or str(decisions.get("token") or "") != token:
        return None
    components = decisions.get("components")
    if not isinstance(components, Mapping):
        return None
    entry = components.get(key)
    return dict(entry) if isinstance(entry, Mapping) else None


def with_run_component_decision(
    stored: Mapping[str, Any] | None, token: str, key: str, entry: Mapping[str, Any]
) -> dict[str, Any]:
    """Return a copy of the detection store with this run's decision for ``key``."""
    updated = dict(stored) if isinstance(stored, Mapping) else {}
    decisions = updated.get("runDecisions")
    if not isinstance(decisions, Mapping) or str(decisions.get("token") or "") != token:
        components: dict[str, Any] = {}
    else:
        components = dict(decisions.get("components") or {})
    components[key] = dict(entry)
    updated["runDecisions"] = {"token": token, "components": components}
    return updated


def fresh_components(
    stored: Mapping[str, Any] | None,
    plan_hash: str,
    *,
    ttl_seconds: int = 300,
    specs: Sequence[DetectionSpec] | None = None,
) -> dict[str, dict[str, Any]] | None:
    """Return fresh cache entries merged over authoritative locations for this plan.

    Returns ``None`` when no fresh cache exists, so the caller re-detects;
    authoritative locations alone are not treated as a complete detection.
    """
    cache = stored.get("cache") if isinstance(stored, Mapping) else None
    if not isinstance(cache, Mapping) or cache.get("planHash") != plan_hash:
        return None
    computed_at = cache.get("computedAt")
    components = cache.get("components")
    if not isinstance(components, Mapping):
        return None
    if cache.get("errorKeys"):
        # A previous run found an error component; re-detect rather than
        # blocking the user from a cached failure they may have fixed.
        return None
    try:
        moment = datetime.fromisoformat(str(computed_at).replace("Z", "+00:00"))
    except (TypeError, ValueError):
        return None
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=UTC)
    if (datetime.now(UTC) - moment).total_seconds() > ttl_seconds:
        return None
    fresh = {str(key): dict(value) for key, value in components.items() if isinstance(value, Mapping)}
    by_key = {spec.key: spec for spec in specs or ()}
    for key, entry in authoritative_locations(stored).items():
        current = fresh.get(key)
        spec = by_key.get(key)
        if spec is not None and _is_versioned_component_spec(spec):
            current_detection = None
            if current is not None:
                raw_metadata = current.get("metadata")
                current_detection = ComponentDetection(
                    key=key,
                    title=spec.title,
                    state=str(current.get("state") or ""),
                    namespace=str(current.get("namespace") or "") or None,
                    metadata=dict(raw_metadata) if isinstance(raw_metadata, Mapping) else {},
                )
            if spec.kind == "crds":
                replacement = _merge_stored_crd_result(
                    spec,
                    entry,
                    current_detection,
                    source=str(entry.get("source") or ""),
                )
            else:
                replacement = _merge_stored_versioned_result(
                    spec,
                    entry,
                    current_detection,
                    source=str(entry.get("source") or ""),
                )
            if replacement is not None:
                fresh[key] = replacement.to_dict()
            continue
        if current is None or current.get("state") in {"absent", "unknown"}:
            fresh[key] = dict(entry)
    return fresh


def marker_component_data(results: Mapping[str, ComponentDetection]) -> dict[str, str]:
    """Per-component marker ConfigMap entries an administrator script writes back."""
    data: dict[str, str] = {}
    for key, result in results.items():
        if _is_crd_version_metadata(result.metadata) and not _crd_recordable_result(result):
            continue
        safe = _marker_key(key)
        data[f"component.{safe}.key"] = key
        data[f"component.{safe}.state"] = result.state
        if result.namespace:
            data[f"component.{safe}.namespace"] = result.namespace
        if result.version:
            data[f"component.{safe}.version"] = result.version
        if result.required_version:
            data[f"component.{safe}.requiredVersion"] = result.required_version
        if result.detail:
            data[f"component.{safe}.detail"] = result.detail[:1024]
        if result.controller_namespace:
            data[f"component.{safe}.controllerNamespace"] = result.controller_namespace
        metadata = result.metadata if isinstance(result.metadata, Mapping) else {}
        if _is_crd_version_metadata(metadata):
            _append_crd_record_fields(data, safe, metadata)
        if "lensOwned" in metadata:
            raw_lens_owned = metadata.get("lensOwned")
            lens_owned = raw_lens_owned is True or str(raw_lens_owned).strip().lower() == "true"
            data[f"component.{safe}.lensOwned"] = "true" if lens_owned else "false"
        monitor_labels = metadata.get("monitorLabels")
        if isinstance(monitor_labels, Mapping) and monitor_labels:
            data[f"component.{safe}.monitorLabels"] = ",".join(
                f"{label_key}={label_value}" for label_key, label_value in sorted(monitor_labels.items())
            )
        for field_name in (
            "dashboardLabel",
            "dashboardLabelValue",
            "dashboardNamespace",
            "dashboardFolder",
            "dashboardFolderAnnotation",
        ):
            value = metadata.get(field_name)
            if value:
                data[f"component.{safe}.{field_name}"] = str(value)
    return data


def read_marker_components(data: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    """Parse per-component results out of an admin handoff marker ConfigMap.

    Marker data keys are sanitized (dots/slashes/colons are not safe in a
    ConfigMap key), so each entry carries the original component key in a
    ``component.<safe>.key`` field and is re-keyed here.
    """
    raw_components: dict[str, dict[str, Any]] = {}
    for raw_key, raw_value in (data or {}).items():
        key = str(raw_key)
        if not key.startswith("component."):
            continue
        remainder = key[len("component.") :]
        component_key, _, field_name = remainder.rpartition(".")
        if not component_key or not field_name:
            continue
        raw_components.setdefault(component_key, {})[field_name] = str(raw_value)
    components: dict[str, dict[str, Any]] = {}
    for safe, entry in raw_components.items():
        original = str(entry.get("key") or safe)
        parsed = dict(entry)
        raw_labels = str(parsed.pop("monitorLabels", "") or "").strip()
        if raw_labels:
            labels: dict[str, str] = {}
            for pair in raw_labels.split(","):
                label_key, _, label_value = pair.partition("=")
                if label_key:
                    labels[label_key] = label_value
            if labels:
                parsed["metadata"] = {**(parsed.get("metadata") or {}), "monitorLabels": labels}
        dashboard_metadata = {
            field_name: parsed.pop(field_name)
            for field_name in (
                "dashboardLabel",
                "dashboardLabelValue",
                "dashboardNamespace",
                "dashboardFolder",
                "dashboardFolderAnnotation",
            )
            if parsed.get(field_name)
        }
        if dashboard_metadata:
            parsed["metadata"] = {**(parsed.get("metadata") or {}), **dashboard_metadata}
        crd_metadata: dict[str, Any] = {}
        raw_crd_versions = str(parsed.get("crdVersions") or "").strip()
        if raw_crd_versions:
            crd_metadata["crdVersions"] = _decode_crd_version_map(raw_crd_versions)
        raw_required_versions = str(parsed.get("requiredCrdVersions") or "").strip()
        if raw_required_versions:
            crd_metadata["requiredCrdVersions"] = _decode_crd_version_map(raw_required_versions)
        raw_verified = str(parsed.get("versionVerified") or "").strip().lower()
        if raw_verified:
            crd_metadata["versionVerified"] = raw_verified == "true"
        raw_source = str(parsed.get("versionSource") or "").strip()
        if raw_source:
            crd_metadata["versionSource"] = raw_source
        if crd_metadata:
            parsed["metadata"] = {**(parsed.get("metadata") or {}), **crd_metadata}
        raw_lens_owned = parsed.pop("lensOwned", None)
        if raw_lens_owned is not None:
            parsed["metadata"] = {
                **(parsed.get("metadata") or {}),
                "lensOwned": str(raw_lens_owned).strip().lower() == "true",
            }
        components[original] = parsed
    return components


def operation_installs_crds(operation: Any) -> bool:
    """Whether a catalog operation may create cluster-scoped CRDs when it succeeds.

    Only operations whose install source Lens controls are snapshotted, so an
    invalid or arbitrary operation never triggers a Kubernetes read before its
    own validation. Helm/manifests-from-chart catalog entries carry a component
    key; the pinned apply operations are identified by id and CRD waits.
    """
    apply = getattr(operation, "apply", None)
    if apply is None:
        return False
    operation_id = str(getattr(operation, "id", "") or "")
    component_key = str(getattr(operation, "component_key", "") or "")
    if operation_id in {"gateway.crds", "stack.crds", "lws.crds"}:
        return True
    if any(getattr(wait, "kind", None) == "crd-established" for wait in (getattr(apply, "wait", ()) or ())):
        return bool(component_key)
    if getattr(apply, "kind", None) in {"helm", "manifests_from_chart"}:
        return bool(component_key)
    manifests = getattr(apply, "manifests", ()) or ()
    return any(
        isinstance(document, Mapping) and document.get("kind") == "CustomResourceDefinition" for document in manifests
    )


def read_marker_namespaces(data: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    """Parse namespace creation proof out of an admin handoff marker.

    Marker keys are ``namespace.<safe>.name`` and
    ``namespace.<safe>.createdByLens``; ConfigMap keys are sanitized, so the
    original namespace name is carried in the ``name`` field.
    """
    raw: dict[str, dict[str, str]] = {}
    for raw_key, raw_value in (data or {}).items():
        key = str(raw_key)
        if not key.startswith("namespace."):
            continue
        safe, _, field_name = key[len("namespace.") :].rpartition(".")
        if not safe or not field_name:
            continue
        raw.setdefault(safe, {})[field_name] = str(raw_value)
    entries: dict[str, dict[str, Any]] = {}
    for entry in raw.values():
        namespace = str(entry.get("name") or "").strip()
        if not namespace:
            continue
        entries[namespace] = {
            "createdByLens": str(entry.get("createdByLens") or "").strip().lower() == "true",
            "source": "admin",
        }
    return entries


def read_storage_sources(data: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    """Parse per-PVC storage sources out of an admin verification record.

    The administrator script records ``storage.<safe>.pvcName``,
    ``storage.<safe>.ownerId``, and ``storage.<safe>.sourceKind`` (+
    ``hostPath`` or ``nfsServer``/``nfsPath``) after reading each
    Lens-labelled home PVC's PersistentVolume.
    """
    raw: dict[str, dict[str, str]] = {}
    for raw_key, raw_value in (data or {}).items():
        key = str(raw_key)
        if not key.startswith("storage."):
            continue
        safe, _, field_name = key[len("storage.") :].rpartition(".")
        if not safe or not field_name:
            continue
        raw.setdefault(safe, {})[field_name] = str(raw_value)
    sources: dict[str, dict[str, Any]] = {}
    for entry in raw.values():
        pvc_name = str(entry.get("pvcName") or "").strip()
        owner_id = str(entry.get("ownerId") or "").strip()
        kind = str(entry.get("sourceKind") or "").strip()
        if not pvc_name or not owner_id or kind not in {"local-disk", "nfs"}:
            continue
        source: dict[str, Any] = {"kind": kind, "ownerId": owner_id}
        if kind == "local-disk":
            host_path = str(entry.get("hostPath") or "").strip()
            if not host_path:
                continue
            source["hostPath"] = host_path
        else:
            server = str(entry.get("nfsServer") or "").strip()
            path = str(entry.get("nfsPath") or "").strip()
            if not server or not path:
                continue
            source["nfsServer"] = server
            source["nfsPath"] = path
        sources[pvc_name] = source
    return sources


def merge_namespace_ownership(
    stored: Mapping[str, Any] | None, entries: Mapping[str, Mapping[str, Any]]
) -> dict[str, Any]:
    updated = dict(stored) if isinstance(stored, Mapping) else {}
    namespaces = updated.get("namespaces")
    namespaces = dict(namespaces) if isinstance(namespaces, Mapping) else {}
    for namespace, entry in entries.items():
        key = str(namespace)
        previous = namespaces.get(key)
        previous = dict(previous) if isinstance(previous, Mapping) else {}
        merged = {**previous, **dict(entry)}
        # Creation is sticky: a later "already existed" observation (for
        # example a retry or another create_if_absent op in the unified lens
        # namespace) must never erase proof that Lens created it.
        merged["createdByLens"] = bool(previous.get("createdByLens")) or bool(entry.get("createdByLens"))
        namespaces[key] = merged
    updated["namespaces"] = namespaces
    return updated


def namespace_ownership(stored: Mapping[str, Any] | None, namespace: str) -> dict[str, Any] | None:
    """Return the recorded ``createdByLens`` evidence for ``namespace``, if any."""
    if not isinstance(stored, Mapping):
        return None
    namespaces = stored.get("namespaces")
    if not isinstance(namespaces, Mapping):
        return None
    entry = namespaces.get(namespace)
    return dict(entry) if isinstance(entry, Mapping) else None


def merge_handoff_plan_hash(stored: Mapping[str, Any] | None, plan_hash_value: str | None) -> dict[str, Any]:
    """Remember every plan hash whose handoff marker this cluster has read."""
    updated = dict(stored) if isinstance(stored, Mapping) else {}
    value = str(plan_hash_value or "").strip()
    if not re.fullmatch(r"[0-9a-f]{64}", value):
        return updated
    existing = updated.get("handoffPlanHashes")
    values = {str(item) for item in existing} if isinstance(existing, (list, tuple, set)) else set()
    values.add(value)
    updated["handoffPlanHashes"] = sorted(values)
    return updated


def merge_created_crds(stored: Mapping[str, Any] | None, created: Mapping[str, Sequence[str]]) -> dict[str, Any]:
    """Union CRDs Lens created into the store's top-level ``crdsCreated`` map.

    Deliberately does not touch ``authoritative``: creating the CRDs of a
    non-final operation (for example ``lws.crds``) must not make the component
    look installed and skip its final operation (``lws.controller``).
    """
    updated = dict(stored) if isinstance(stored, Mapping) else {}
    existing = updated.get("crdsCreated")
    mapping = dict(existing) if isinstance(existing, Mapping) else {}
    for key, names in created.items():
        if not key:
            continue
        current = mapping.get(key)
        current_names = {str(name) for name in current} if isinstance(current, Sequence) else set()
        mapping[str(key)] = sorted(current_names | {str(name) for name in names if name})
    updated["crdsCreated"] = mapping
    return updated


def read_marker_created_crds(data: Mapping[str, Any]) -> dict[str, list[str]]:
    """Parse ``crd.created.<safe>`` marker entries into component -> CRD names.

    Values are ``<component key>|<original CRD name>`` because the ConfigMap key
    itself is sanitized and cannot carry the component key or dotted CRD name.
    """
    created: dict[str, list[str]] = {}
    for raw_key, raw_value in (data or {}).items():
        if not str(raw_key).startswith("crd.created."):
            continue
        component, separator, name = str(raw_value).partition("|")
        if not separator or not component or not name:
            continue
        created.setdefault(component, [])
        if name not in created[component]:
            created[component].append(name)
    return created


def _bash_quote(value: str) -> str:
    return "'" + value.replace("'", "'\\''") + "'"


def _bash_function_name(key: str) -> str:
    return "lens_detect_" + re.sub(r"[^A-Za-z0-9]+", "_", key)


def _matcher_label_columns(matchers: Sequence[Mapping[str, str]]) -> list[tuple[str, str]]:
    columns: list[tuple[str, str]] = []
    seen: set[tuple[str, str]] = set()
    for matcher in matchers:
        for kind in ("label", "template_label"):
            raw = matcher.get(kind)
            if not raw:
                continue
            key, _, _value = str(raw).partition("=")
            if key and (kind, key) not in seen:
                seen.add((kind, key))
                columns.append((kind, key))
    return columns


def _bash_matcher_expression(matcher: Mapping[str, str], label_vars: Mapping[tuple[str, str], str]) -> str:
    parts: list[str] = []
    for key, raw_value in matcher.items():
        value = str(raw_value)
        if key == "name_contains":
            parts.append(f'[[ "$item_name_lower" == *{_bash_quote(value.lower())}* ]]')
        elif key == "name":
            parts.append(f'[[ "$item_name_lower" == {_bash_quote(value.lower())} ]]')
        elif key == "namespace":
            parts.append(f'[[ "$item_ns" == {_bash_quote(value)} ]]')
        elif key in {"label", "template_label"}:
            label_key, _, label_value = value.partition("=")
            variable = label_vars.get((key, label_key))
            if variable is None:
                parts.append("[[ 1 == 0 ]]")
            else:
                parts.append(f'[[ "${variable}" == {_bash_quote(label_value)} ]]')
        else:
            parts.append("[[ 1 == 0 ]]")
    return " && ".join(parts) if parts else "[[ 1 == 0 ]]"


def _matches_any_name_line(name_line: str, candidates: Sequence[str]) -> bool:
    lowered = name_line.lower()
    return any(token.lower() in lowered for token in candidates if token)


def _render_versioned_crd_detection(spec: DetectionSpec) -> list[str]:
    """Bash CRD detection mirroring version-aware per-bundle evaluation."""
    lines = [
        "  local missing=0 mismatch=0 older=0 unverified=0 unreadable=0 forbidden=0 unanswered=0",
        "  local marker='' version='' required='' crd_required='' crd_err='' crd_raw='' crd_raw_rc=0",
        "  local crd_forbidden='' crd_name='' crd_rel='' crd_first_version='' crd_version_source='crd-annotation'",
        "  local crd_mismatch_detail='' crd_older_detail='' crd_missing_detail='' crd_unverified_detail=''",
        "  local crd_mismatch_version='' crd_older_version='' crd_verified='false' crd_versions_map=''",
        f"  local crd_required_map={_bash_quote(_encode_crd_version_map(_spec_required_crd_versions(spec)))}",
        "  local crd_version_pairs=()",
    ]
    status_vars: list[str] = []
    marker_vars: list[str] = []
    for index, (name, pinned) in enumerate(spec.crd_versions):
        quoted_name = _bash_quote(name)
        quoted_pinned = _bash_quote(pinned or "")
        status_var = f"crd_status_{index}"
        marker_var = f"crd_marker_{index}"
        status_vars.append(status_var)
        marker_vars.append(marker_var)
        expected_key = _crd_annotation_keys(name)[0]
        lines.extend(
            [
                f"  crd_name={quoted_name}",
                f"  crd_required={quoted_pinned}",
                f"  {status_var}=''",
                f"  {marker_var}=''",
                f'  crd_err="$(kubectl get crd {quoted_name} -o name 2>&1 >/dev/null || true)"',
                '  if [[ -n "$crd_err" ]]; then',
                '    if grep -qi forbidden <<<"$crd_err"; then',
                '      crd_forbidden="$crd_forbidden $crd_name"; forbidden=1; unreadable=1',
                f"      {status_var}='unverified'",
                "    else",
                f"      missing=1; {status_var}='missing'",
                '      if [[ -z "$crd_missing_detail" ]]; then crd_missing_detail="The required CRD $crd_name is missing or not Established."; fi',
                "    fi",
                "  fi",
                '  if [[ " $crd_forbidden " != *" $crd_name "* ]]; then',
                (
                    f'    if [[ "$(kubectl get crd {quoted_name} -o jsonpath=\'{{.status.conditions[?(@.type=="Established")].status}}\' 2>/dev/null || true)" != "True" ]]; then'
                ),
                f"      missing=1; {status_var}='missing'",
                '      if [[ -z "$crd_missing_detail" ]]; then crd_missing_detail="The required CRD $crd_name is missing or not Established."; fi',
                "    else",
                "      marker=''",
            ]
        )
        for annotation in _crd_annotation_keys(name):
            escaped = annotation.replace(".", "\\.")
            lines.append(
                f'      if [[ -z "$marker" ]]; then marker="$(kubectl get crd {quoted_name} -o jsonpath=\'{{.metadata.annotations.{escaped}}}\' 2>/dev/null || true)"; fi'
            )
        lines.extend(
            [
                f'      {marker_var}="$marker"',
                '      if [[ -n "$marker" ]]; then',
                '        crd_version_pairs+=("${crd_name}=${marker}")',
                '        if [[ -z "$crd_first_version" ]]; then crd_first_version="$marker"; fi',
                "      fi",
                '      if [[ -n "$crd_required" ]]; then',
                '        if [[ -z "$marker" ]]; then',
                f"          unverified=1; {status_var}='unverified'",
                f'          if [[ -z "$crd_unverified_detail" ]]; then crd_unverified_detail="CRD $crd_name is present, but its bundle-version annotation ({expected_key}) is missing; version could not be verified; Lens will apply the pinned $crd_required bundle."; fi',
                "        else",
                '          crd_rel="$(lens_crd_version_relation "$marker" "$crd_required")"',
                f'          {status_var}="$crd_rel"',
                '          if [[ "$crd_rel" == "newer" ]]; then',
                "            mismatch=1",
                '            if [[ -z "$crd_mismatch_version" ]]; then crd_mismatch_version="$marker"; fi',
                '            if [[ -z "$crd_mismatch_detail" ]]; then crd_mismatch_detail="The CRD $crd_name declares bundle version $marker, which is newer than Lens requires ($crd_required); Lens never downgrades an existing CRD bundle."; fi',
                '          elif [[ "$crd_rel" == "mismatch" ]]; then',
                "            mismatch=1",
                '            if [[ -z "$crd_mismatch_version" ]]; then crd_mismatch_version="$marker"; fi',
                '            if [[ -z "$crd_mismatch_detail" ]]; then crd_mismatch_detail="The CRD $crd_name declares bundle version $marker, which Lens cannot compare with required $crd_required; Lens never downgrades an existing CRD bundle."; fi',
                '          elif [[ "$crd_rel" == "older" ]]; then',
                "            older=1",
                '            if [[ -z "$crd_older_version" ]]; then crd_older_version="$marker"; fi',
                '            if [[ -z "$crd_older_detail" ]]; then crd_older_detail="CRD $crd_name has installed bundle version $marker; Lens requires $crd_required and will apply the pinned $crd_required bundle."; fi',
                "          fi",
                "        fi",
                "      else",
                f"        {status_var}='match'",
                "      fi",
                "    fi",
                "  fi",
            ]
        )
    for name, served_version in spec.crd_served_versions:
        quoted_name = _bash_quote(name)
        plural, _, group = name.partition(".")
        # Locate the status variable for this CRD name, when present.
        status_var = next(
            (f"crd_status_{index}" for index, (crd_name, _) in enumerate(spec.crd_versions) if crd_name == name),
            "",
        )
        if not plural or not group:
            continue
        lines.extend(
            [
                f"  crd_name={quoted_name}",
                '  if [[ " $crd_forbidden " == *" $crd_name "* ]]; then',
                "    crd_raw_rc=0",
                f'    crd_raw="$(kubectl get --raw "/apis/{group}/{served_version}" 2>&1)" || crd_raw_rc=$?',
                '    if [[ "$crd_raw_rc" == "0" ]]; then',
                (
                    f'      if ! grep -Eq \'"name"[[:space:]]*:[[:space:]]*"{plural}"\' <<<"$crd_raw"; then missing=1; '
                    + (f"{status_var}='missing'; " if status_var else "")
                    + f'if [[ -z "$crd_missing_detail" ]]; then crd_missing_detail="API discovery does not serve {group}/{served_version} ({plural})"; fi; fi'
                ),
                "    elif grep -qiE 'forbidden|unauthorized|unable to connect|connection refused|timeout|no such host' <<<\"$crd_raw\"; then",
                (
                    "      unanswered=1; "
                    f'if [[ -z "$crd_missing_detail" ]]; then crd_missing_detail="API discovery for {group}/{served_version} is unverifiable with this kubeconfig"; fi'
                ),
                "    else",
                (
                    "      missing=1; "
                    + (f"{status_var}='missing'; " if status_var else "")
                    + f'if [[ -z "$crd_missing_detail" ]]; then crd_missing_detail="API discovery does not serve {group}/{served_version} ({plural})"; fi'
                ),
                "    fi",
                "  else",
                (
                    f'    if [[ "$(kubectl get crd {quoted_name} -o jsonpath=\'{{.spec.versions[?(@.name=="{served_version}")].served}}\' 2>/dev/null || true)" != "true" ]]; then mismatch=1; '
                    f'if [[ -z "$crd_mismatch_detail" ]]; then crd_mismatch_detail="The CRD {name} does not serve {served_version}, which Lens requires."; fi; fi'
                ),
                "  fi",
            ]
        )
    for bundle_index, (_bundle, names) in enumerate(spec.crd_bundles):
        status_var = f"crd_bundle_status_{bundle_index}"
        version_var = f"crd_bundle_version_{bundle_index}"
        lines.append(f"  {status_var}='match'")
        lines.append(f"  {version_var}=''")
        name_indexes = [index for index, (crd_name, _) in enumerate(spec.crd_versions) if crd_name in names]
        for candidate in ("match", "unverified", "older", "newer", "mismatch"):
            for index in name_indexes:
                status = status_vars[index]
                marker = marker_vars[index]
                lines.append(
                    f'  if [[ "${{{status}:-match}}" == "{candidate}" ]]; then {status_var}="{candidate}"; {version_var}="${{{marker}:-}}"; fi'
                )
        for index in name_indexes:
            status = status_vars[index]
            lines.append(
                f'  if [[ "${{{status}:-missing}}" == "missing" ]]; then {status_var}="missing"; {version_var}=""; fi'
            )
    lines.extend(
        [
            '  crd_versions_map="$(printf \'%s\\n\' ${crd_version_pairs[@]+"${crd_version_pairs[@]}"} | LC_ALL=C sort | awk \'NF { printf "%s%s", (n++ ? "," : ""), $0 }\')"',
            '  if [[ "$missing" == "1" ]]; then',
            '    LENS_DETECT_STATE="absent"',
            '    LENS_DETECT_DETAIL="${crd_missing_detail:-The required CRD bundle is missing or not Established.}"',
            '  elif [[ "$mismatch" == "1" ]]; then',
            '    LENS_DETECT_STATE="version-mismatch"',
            '    version="$crd_mismatch_version"',
            '    LENS_DETECT_DETAIL="${crd_mismatch_detail:-CRD bundle version mismatch; Lens never downgrades an existing CRD bundle.}"',
            '  elif [[ "$older" == "1" ]]; then',
            '    LENS_DETECT_STATE="outdated"',
            '    version="$crd_older_version"',
            '    LENS_DETECT_DETAIL="${crd_older_detail:-Installed CRD bundle is older; Lens will apply the pinned bundle.}"',
            '  elif [[ "$unanswered" == "1" ]]; then',
            '    LENS_DETECT_STATE="version-unknown"',
            '    LENS_DETECT_DETAIL="${crd_missing_detail:-API discovery for the required CRDs is unverifiable with this kubeconfig}"',
            '  elif [[ "$unreadable" == "1" ]]; then',
            '    LENS_DETECT_STATE="version-unknown"',
            '    LENS_DETECT_DETAIL="The required CRD objects are unreadable with this kubeconfig; Lens cannot verify or safely apply the pinned CRD bundle."',
            '  elif [[ "$unverified" == "1" ]]; then',
            '    LENS_DETECT_STATE="outdated"',
            '    version="$crd_first_version"',
            '    LENS_DETECT_DETAIL="${crd_unverified_detail:-The required CRDs are present, but their bundle versions could not be verified; Lens will apply the pinned CRDs.}"',
            "  else",
            '    LENS_DETECT_STATE="skipped-existing"',
            '    version="$crd_first_version"',
            "  fi",
            '  if [[ "$LENS_DETECT_STATE" == "skipped-existing" && "$unverified" != "1" && "$unanswered" != "1" && "$unreadable" != "1" ]]; then crd_verified="true"; fi',
            '  if [[ "$forbidden" == "1" && -z "$crd_versions_map" && "$LENS_DETECT_STATE" != "version-mismatch" && "$LENS_DETECT_STATE" != "outdated" && "$LENS_DETECT_STATE" != "version-unknown" ]]; then crd_version_source="api-discovery"; fi',
            "  LENS_DETECT_META=''",
            '  if [[ -n "$crd_versions_map" ]]; then LENS_DETECT_META="${LENS_DETECT_META}crdVersions=${crd_versions_map};"; fi',
            '  if [[ -n "$crd_required_map" ]]; then LENS_DETECT_META="${LENS_DETECT_META}requiredCrdVersions=${crd_required_map};"; fi',
            '  LENS_DETECT_META="${LENS_DETECT_META}versionVerified=${crd_verified};versionSource=${crd_version_source};"',
            '  lens_detect_record "$key" "$LENS_DETECT_STATE" "$ns" "$version" "$required"; return 0',
        ]
    )
    return lines


def _render_lws_controller_detection(spec: DetectionSpec) -> list[str]:
    """Bash LWS controller detection with the same proof rules as Python.

    Cluster-wide reads are tried first; when forbidden, a namespace-scoped read
    of the plan namespace is retried and an empty/unavailable result stays an
    unverified skip (never absent). Both the plan namespace and the legacy
    Lens-owned ``LWS_NAMESPACE`` are upgraded in place; a duplicate across
    those owned namespaces fails closed as unhealthy, and a match outside them
    keeps the external fail-closed rules. Version signal precedence matches
    :func:`_workload_signal_version`: Deployment label -> Helm appVersion in
    the detected namespace -> container image tag.
    """
    selector = ",".join(f"{key}={value}" for key, value in spec.selector)
    selector_flag = f" -l {_bash_quote(selector)}" if selector else ""
    candidates = [*spec.names, *spec.name_contains]
    tokens = " ".join(_bash_quote(token.lower()) for token in candidates) or "''"
    release_names = " ".join(str(name).lower() for name in spec.release_names) or "lws"
    legacy_ns = _bash_quote(LWS_NAMESPACE)
    service_tokens = " ".join(_bash_quote(token.lower()) for token in spec.service_name_contains) or "''"
    api_group = _bash_quote(spec.api_group or "")
    api_group_literal = _bash_quote(f'"{spec.api_group}"') if spec.api_group else "''"
    return [
        f"  local plan_ns=\"$ns\" legacy_ns={legacy_ns} workloads='' workloads_rc=0 namespaced='' namespaced_rc=0",
        "  local item_ns='' item_name='' item_name_lower='' version_source='' label_version='' release_info='' release_version='' image_version='' relation='' detected_version=''",
        "  local first_ns='' first_name='' owned_ns='' owned_name='' duplicate_owned=0 dup_ns_a='' dup_ns_b=''",
        f"  local scoped='' service_tokens={service_tokens} api_group={api_group} api_group_literal={api_group_literal}",
        "  local services='' services_rc=0 endpoints='' endpoints_rc=0 matched_services='' service_ns='' service_name='' service_lower='' token='' ep_ns='' ep_name='' ep_marker='' ep_ready=0 api_raw='' api_rc=0",
        (
            f'  workloads="$(kubectl get deployments --all-namespaces{selector_flag} '
            '-o jsonpath=\'{range .items[*]}{.metadata.namespace}{"\\u001f"}{.metadata.name}{"\\n"}{end}\' '
            '2>/dev/null)" || workloads_rc=$?'
        ),
        '  if [[ "$workloads_rc" == "0" ]]; then',
        "    while IFS=$'\\x1f' read -r item_ns item_name; do",
        '      [[ -n "$item_ns" && -n "$item_name" ]] || continue',
        "      item_name_lower=\"$(printf '%s' \"$item_name\" | tr '[:upper:]' '[:lower:]')\"",
        "      for token in " + tokens + "; do",
        '        if [[ "$item_name_lower" == *"$token"* ]]; then',
        '          if [[ -z "$first_ns" ]]; then first_ns="$item_ns"; first_name="$item_name"; fi',
        '          if [[ "$item_ns" == "$plan_ns" || "$item_ns" == "$legacy_ns" ]]; then',
        '            if [[ -z "$owned_ns" ]]; then',
        '              owned_ns="$item_ns"; owned_name="$item_name"',
        '            elif [[ "$item_ns" != "$owned_ns" ]]; then',
        "              duplicate_owned=1",
        '              if [[ "$owned_ns" < "$item_ns" ]]; then dup_ns_a="$owned_ns"; dup_ns_b="$item_ns"; else dup_ns_a="$item_ns"; dup_ns_b="$owned_ns"; fi',
        "            fi",
        "          fi",
        "          break",
        "        fi",
        "      done",
        '    done <<< "$workloads"',
        '    if [[ "$duplicate_owned" == "1" ]]; then',
        '      LENS_DETECT_STATE="unhealthy"',
        '      LENS_DETECT_DETAIL="LeaderWorkerSet controllers exist in multiple Lens-owned namespaces ($dup_ns_a, $dup_ns_b); remove the duplicate before upgrading."',
        '      LENS_DETECT_META="versionVerified=false;"',
        '      lens_detect_record "$key" "$LENS_DETECT_STATE" "$plan_ns" "" "$required"; return 0',
        "    fi",
        '    if [[ -n "$owned_ns" ]]; then ns="$owned_ns"; name="$owned_name"',
        '    elif [[ -n "$first_ns" ]]; then ns="$first_ns"; name="$first_name"; fi',
        '    if [[ -z "$name" ]]; then',
        '      LENS_DETECT_STATE="absent"',
        '      LENS_DETECT_META=""',
        '      lens_detect_record "$key" "$LENS_DETECT_STATE" "$ns" "" "$required"; return 0',
        "    fi",
        "  else",
        (
            f'    namespaced="$(kubectl get deployments -n "$plan_ns"{selector_flag} '
            '-o jsonpath=\'{range .items[*]}{.metadata.namespace}{"\\u001f"}{.metadata.name}{"\\n"}{end}\' '
            '2>/dev/null)" || namespaced_rc=$?'
        ),
        '    if [[ "$namespaced_rc" == "0" ]]; then',
        "      while IFS=$'\\x1f' read -r item_ns item_name; do",
        '        [[ -n "$item_name" ]] || continue',
        '        [[ -n "$item_ns" ]] || item_ns="$plan_ns"',
        "        item_name_lower=\"$(printf '%s' \"$item_name\" | tr '[:upper:]' '[:lower:]')\"",
        "        for token in " + tokens + "; do",
        '          if [[ "$item_name_lower" == *"$token"* ]]; then ns="$item_ns"; name="$item_name"; break 2; fi',
        "        done",
        '      done <<< "$namespaced"',
        "    fi",
        '    if [[ -z "$name" ]]; then',
        '      LENS_DETECT_STATE="skipped-existing"',
        '      LENS_DETECT_DETAIL="Lens cannot list cluster-wide LeaderWorkerSet deployments with this kubeconfig; version could not be verified"',
        '      LENS_DETECT_META="versionVerified=false;"',
        '      lens_detect_record "$key" "$LENS_DETECT_STATE" "$plan_ns" "" "$required"; return 0',
        "    fi",
        "    scoped=1",
        '    ns="$plan_ns"',
        "  fi",
        '  label_version="$(lens_workload_label_version deployment "$ns" "$name")"',
        '  version_source=""',
        '  if [[ -n "$label_version" ]]; then',
        f'    version="$label_version"; version_source={_bash_quote(LWS_DEPLOYMENT_LABEL_SOURCE)}',
        "  else",
        f'    release_info="$(lens_helm_release_info {_bash_quote(release_names)} "$ns")"',
        '    if [[ -n "$release_info" && "${release_info%%|*}" == "$ns" ]]; then',
        '      release_version="${release_info#*|}"',
        f'      if [[ -n "$release_version" ]]; then version="$release_version"; version_source={_bash_quote(LWS_HELM_RELEASE_SOURCE)}; fi',
        "    fi",
        "  fi",
        '  if [[ -z "$version" ]]; then',
        '    version="$(lens_workload_image_version deployment "$ns" "$name")"',
        f'    if [[ -n "$version" ]]; then version_source={_bash_quote(LWS_IMAGE_TAG_SOURCE)}; fi',
        "  fi",
        '  LENS_DETECT_NS="$ns"',
        '  LENS_DETECT_STATE="skipped-existing"',
        '  if ! lens_deploy_ready "$ns" "$name"; then LENS_DETECT_STATE="unhealthy"; LENS_DETECT_DETAIL="$LENS_READY_REASON"; fi',
        '  if [[ "$LENS_DETECT_STATE" == "skipped-existing" ]]; then',
        "    services_rc=0",
        '    if [[ -n "$scoped" ]]; then',
        '      services="$(kubectl get services -n "$ns" -o jsonpath=\'{range .items[*]}{.metadata.namespace}{"\\u001f"}{.metadata.name}{"\\n"}{end}\' 2>/dev/null)" || services_rc=$?',
        "    else",
        '      services="$(kubectl get services --all-namespaces -o jsonpath=\'{range .items[*]}{.metadata.namespace}{"\\u001f"}{.metadata.name}{"\\n"}{end}\' 2>/dev/null)" || services_rc=$?',
        "    fi",
        "    endpoints_rc=0",
        '    if [[ -n "$scoped" ]]; then',
        '      endpoints="$(kubectl get endpoints -n "$ns" -o jsonpath=\'{range .items[*]}{.metadata.namespace}{"\\u001f"}{.metadata.name}{"\\u001f"}{range .subsets[*]}{range .addresses[*]}1{end}{end}{"\\n"}{end}\' 2>/dev/null)" || endpoints_rc=$?',
        "    else",
        '      endpoints="$(kubectl get endpoints --all-namespaces -o jsonpath=\'{range .items[*]}{.metadata.namespace}{"\\u001f"}{.metadata.name}{"\\u001f"}{range .subsets[*]}{range .addresses[*]}1{end}{end}{"\\n"}{end}\' 2>/dev/null)" || endpoints_rc=$?',
        "    fi",
        '    if [[ "$services_rc" == "0" && "$endpoints_rc" == "0" ]]; then',
        "      matched_services=''",
        '      if [[ -n "$services" ]]; then',
        "        while IFS=$'\\x1f' read -r service_ns service_name; do",
        '          [[ -n "$service_ns" && -n "$service_name" ]] || continue',
        '          [[ "$service_ns" == "$ns" ]] || continue',
        "          service_lower=\"$(printf '%s' \"$service_name\" | tr '[:upper:]' '[:lower:]')\"",
        "          for token in $service_tokens; do",
        '            if [[ "$service_lower" == *"$token"* ]]; then',
        "              matched_services=\"${matched_services}${service_name}\"$'\\n'",
        "              break",
        "            fi",
        "          done",
        '        done <<< "$services"',
        "      fi",
        '      if [[ -n "$matched_services" ]]; then',
        "        ep_ready=0",
        '        if [[ -n "$endpoints" ]]; then',
        "          while IFS=$'\\x1f' read -r ep_ns ep_name ep_marker; do",
        '            [[ "$ep_ns" == "$ns" && -n "$ep_marker" ]] || continue',
        '            if grep -Fxq -- "$ep_name" <<< "$matched_services"; then',
        "              ep_ready=1; break",
        "            fi",
        '          done <<< "$endpoints"',
        "        fi",
        '        if [[ "$ep_ready" != "1" ]]; then',
        '          LENS_DETECT_STATE="unhealthy"',
        '          LENS_DETECT_DETAIL="LeaderWorkerSet in namespace $ns is not working normally: its Service has no ready endpoints."',
        "        fi",
        "      fi",
        "    fi",
        '    if [[ "$LENS_DETECT_STATE" == "skipped-existing" ]]; then',
        "      api_rc=0",
        '      api_raw="$(kubectl get --raw /apis 2>/dev/null)" || api_rc=$?',
        '      if [[ "$api_rc" == "0" && "$api_raw" == *"{"* ]]; then',
        '        if ! grep -Fq "$api_group_literal" <<< "$api_raw"; then',
        '          LENS_DETECT_STATE="unhealthy"',
        '          LENS_DETECT_DETAIL="LeaderWorkerSet in namespace $ns is not working normally: the $api_group API group is not served."',
        "        fi",
        "      fi",
        "    fi",
        "  fi",
        (
            '  pod_statuses="$(kubectl get pods -n "$ns" -o jsonpath=\'{range .items[*]}POD{"\\u001f"}{.metadata.name}{"\\n"}{range .status.containerStatuses[*]}CTR{"\\u001f"}{.name}{"\\u001f"}{.ready}{"\\u001f"}{.restartCount}{"\\u001f"}{.state.waiting.reason}{"\\u001f"}{.lastState.terminated.finishedAt}{"\\n"}{end}{end}\' 2>/dev/null || true)"'
        ),
        '  now_epoch="$(date -u +%s 2>/dev/null || true)"',
        "  current_pod=''",
        "  while IFS=$'\\x1f' read -r record_type field_one field_two field_three field_four field_five; do",
        '    if [[ "$record_type" == "POD" ]]; then current_pod="$field_one"; continue; fi',
        '    [[ "$record_type" == "CTR" ]] || continue',
        '    pod_name="$current_pod"; container_name="$field_one"; container_ready="$field_two"',
        '    restarts="$field_three"; waiting_reason="$field_four"; finished_at="$field_five"',
        '    [[ "$pod_name" == "$name"-* ]] || continue',
        '    case "$waiting_reason" in',
        "      CrashLoopBackOff|RunContainerError|CreateContainerError|CreateContainerConfigError)",
        '        LENS_DETECT_STATE="unhealthy"',
        '        LENS_DETECT_DETAIL="pod $pod_name container $container_name is waiting with $waiting_reason"',
        "        break 2 ;;",
        "    esac",
        '    if [[ "$container_ready" != "true" && "$restarts" =~ ^[0-9]+$ ]] && (( restarts > 5 )); then',
        '      finished_epoch=""',
        '      if [[ -n "$finished_at" && -n "$now_epoch" ]]; then',
        '        finished_epoch="$(date -u -d "$finished_at" +%s 2>/dev/null || date -u -j -f "%Y-%m-%dT%H:%M:%SZ" "$finished_at" +%s 2>/dev/null || true)"',
        "      fi",
        '      if [[ -n "$finished_epoch" ]] && (( now_epoch - finished_epoch <= 900 )); then',
        '        LENS_DETECT_STATE="unhealthy"',
        '        LENS_DETECT_DETAIL="pod $pod_name container $container_name restarted $restarts times recently"',
        "        break 2",
        "      fi",
        "    fi",
        '  done <<< "$pod_statuses"',
        '  detected_version="$version"',
        '  version="${version#[vV]}"; required="${required#[vV]}"',
        '  if [[ "$ns" == "$plan_ns" || "$ns" == "$legacy_ns" ]]; then',
        '    if [[ -z "$version" ]]; then',
        '      LENS_DETECT_META="versionVerified=false;"',
        '      if [[ "$LENS_DETECT_STATE" == "skipped-existing" ]]; then',
        '        LENS_DETECT_DETAIL="LeaderWorkerSet in $ns has no readable version signal; version could not be verified"',
        "      fi",
        "    else",
        '      relation="$(lens_crd_version_relation "$version" "$required")"',
        '      case "$relation" in',
        "        match)",
        '          if [[ "$LENS_DETECT_STATE" == "skipped-existing" ]]; then',
        '            LENS_DETECT_META="versionVerified=true;"',
        '            if [[ -n "$version_source" ]]; then LENS_DETECT_META="${LENS_DETECT_META}versionSource=${version_source};"; fi',
        "          else",
        '            LENS_DETECT_META="versionVerified=false;"',
        '            if [[ -n "$version_source" ]]; then LENS_DETECT_META="${LENS_DETECT_META}versionSource=${version_source};"; fi',
        "          fi ;;",
        "        older)",
        '          LENS_DETECT_STATE="outdated"',
        '          LENS_DETECT_DETAIL="LeaderWorkerSet $name in $ns has installed version $detected_version; Lens requires $required and will upgrade it"',
        '          LENS_DETECT_META="versionVerified=false;"',
        '          if [[ -n "$version_source" ]]; then LENS_DETECT_META="${LENS_DETECT_META}versionSource=${version_source};"; fi ;;',
        "        *)",
        '          LENS_DETECT_STATE="version-mismatch"',
        '          LENS_DETECT_DETAIL="found $version in $ns, Lens requires $required"',
        '          LENS_DETECT_META="versionVerified=false;"',
        '          if [[ -n "$version_source" ]]; then LENS_DETECT_META="${LENS_DETECT_META}versionSource=${version_source};"; fi ;;',
        "      esac",
        "    fi",
        "  else",
        "    # External LeaderWorkerSet keeps fail-closed version rules, but a",
        "    # healthy matching copy proves its version for the maintenance script.",
        '    relation="$(lens_crd_version_relation "$version" "$required")"',
        '    if [[ "$LENS_DETECT_STATE" == "skipped-existing" ]]; then',
        '      if [[ -z "$version" && -n "$required" ]]; then',
        '        LENS_DETECT_STATE="version-unknown"',
        '        LENS_DETECT_DETAIL="component in $ns has no readable version; ask an administrator to confirm it"',
        '      elif [[ -n "$required" && "$relation" != "match" ]]; then',
        '        LENS_DETECT_STATE="version-mismatch"',
        '        LENS_DETECT_DETAIL="found $version in $ns, Lens requires $required"',
        "      else",
        '        LENS_DETECT_META="versionVerified=true;"',
        '        if [[ -n "$version_source" ]]; then LENS_DETECT_META="${LENS_DETECT_META}versionSource=${version_source};"; fi',
        "      fi",
        "    fi",
        "  fi",
        '  lens_detect_record "$key" "$LENS_DETECT_STATE" "$ns" "${detected_version:-$version}" "$required"',
        "  return 0",
    ]


def _authz_drift_bash_lines(spec: DetectionSpec) -> list[str]:
    """Generated bash checks (if-body indented, safe under ``set -e`` and Bash 3.2) for stale authz backend."""
    service_ports_path = '{range .spec.ports[*]}{.port}{"|"}{.targetPort}{"\\n"}{end}'
    endpoints_path = (
        '{range .subsets[*]}{"A"}{range .addresses[*]}{" "}{.ip}{" "}{.hostname}{end}{"\\n"}'
        '{"P"}{range .ports[*]}{" "}{.port}{end}{"\\n"}{end}'
    )
    not_found_pattern = (
        "notfound|could not find the requested resource|doesn.t have a resource type|no matches for kind"
    )
    lines = [
        '    drift=0; drift_reason=""',
        "    drift_ok=0",
        '    if drift_service_raw="$(kubectl get service "$authz_service_name" -n "$ns" '
        f"-o jsonpath='{service_ports_path}' 2>&1)\"; then",
        "      drift_service_rc=0",
        "    else",
        "      drift_service_rc=$?",
        "    fi",
        '    if [[ "$drift_service_rc" == "0" ]]; then',
        '      while IFS="|" read -r drift_row_port drift_row_target; do',
        '        [[ -n "$drift_row_port" ]] || continue',
        '        drift_row_effective="$drift_row_target"',
        '        if [[ -z "$drift_row_effective" ]]; then drift_row_effective="$drift_row_port"; fi',
        f'        if [[ "$drift_row_port" == "{AUTHZ_SERVICE_PORT}" && "$drift_row_effective" == "$authz_desired_port" ]]; then drift_ok=1; fi',
        '      done <<< "$drift_service_raw"',
        '      if [[ "$drift_ok" != "1" ]]; then drift=1; drift_reason="Service targetPort"; fi',
        f"    elif grep -qiE '{not_found_pattern}' <<< \"$drift_service_raw\"; then",
        '      drift=1; drift_reason="${drift_reason:+$drift_reason, }Service missing"',
        "    fi",
        "    drift_ok=0; drift_subset_host=0; drift_subset_port=0",
        '    if drift_endpoints_raw="$(kubectl get endpoints "$authz_service_name" -n "$ns" '
        f"-o jsonpath='{endpoints_path}' 2>&1)\"; then",
        "      drift_endpoints_rc=0",
        "    else",
        "      drift_endpoints_rc=$?",
        "    fi",
        '    if [[ "$drift_endpoints_rc" == "0" ]]; then',
        "      while IFS= read -r drift_row; do",
        '        case "$drift_row" in',
        "          A*) drift_subset_host=0; drift_subset_port=0",
        '            if [[ " ${drift_row#A} " == *" ${authz_desired_host} "* ]]; then drift_subset_host=1; fi ;;',
        "          P*) drift_subset_port=0",
        '            if [[ " ${drift_row#P} " == *" ${authz_desired_port} "* ]]; then drift_subset_port=1; fi',
        '            if [[ "$drift_subset_host" == "1" && "$drift_subset_port" == "1" ]]; then drift_ok=1; fi ;;',
        "        esac",
        '      done <<< "$drift_endpoints_raw"',
        '      if [[ "$drift_ok" != "1" ]]; then drift=1; drift_reason="${drift_reason:+$drift_reason, }Endpoints host/port"; fi',
        f"    elif grep -qiE '{not_found_pattern}' <<< \"$drift_endpoints_raw\"; then",
        '      drift=1; drift_reason="${drift_reason:+$drift_reason, }Endpoints missing"',
        "    fi",
    ]
    if spec.api_group == "networking.istio.io":
        dr_path = (
            '{"DR"}{.spec.host}{"|"}{.spec.trafficPolicy.tls.mode}{"|"}{.spec.trafficPolicy.tls.insecureSkipVerify}'
        )
        lines.extend(
            [
                '    drift_dr_expected="$authz_service_name.$ns.svc.cluster.local"',
                "    drift_dr_present=0; drift_dr_unreadable=0",
                "    drift_dr_host=''; drift_dr_mode=''; drift_dr_skip=''; drift_dr_line=''",
                '    if drift_dr_raw="$(kubectl get destinationrule "$authz_dr_name" -n "$ns" '
                f"-o jsonpath='{dr_path}' 2>&1)\"; then",
                "      drift_dr_rc=0",
                "    else",
                "      drift_dr_rc=$?",
                "    fi",
                '    if [[ "$drift_dr_rc" == "0" ]]; then',
                "      drift_dr_line=\"$(printf '%s\\n' \"$drift_dr_raw\" | grep -m1 '^DR' || true)\"",
                '      if [[ -n "$drift_dr_line" ]]; then',
                "        drift_dr_present=1",
                '        IFS="|" read -r drift_dr_host drift_dr_mode drift_dr_skip <<< "${drift_dr_line#DR}"',
                "      fi",
                f"    elif grep -qiE '{not_found_pattern}' <<< \"$drift_dr_raw\"; then",
                "      drift_dr_present=0",
                "    else",
                "      drift_dr_unreadable=1",
                "    fi",
                '    if [[ "$drift_dr_unreadable" != "1" ]]; then',
                "      drift_ok=0",
                '      if [[ "$authz_tls_insecure" == "1" ]]; then',
                '        if [[ "$drift_dr_present" == "1" && "$drift_dr_host" == "$drift_dr_expected" && "$drift_dr_mode" == "SIMPLE" && "$drift_dr_skip" == "true" ]]; then drift_ok=1; fi',
                "      else",
                '        if [[ "$drift_dr_present" != "1" ]]; then',
                "          drift_ok=1",
                "        else",
                "          drift_dr_mode_upper=\"$(printf '%s' \"$drift_dr_mode\" | tr '[:lower:]' '[:upper:]')\"",
                '          if [[ "$drift_dr_host" == "$drift_dr_expected" && ( -z "$drift_dr_mode" || "$drift_dr_mode_upper" == "DISABLE" ) ]]; then drift_ok=1; fi',
                "        fi",
                "      fi",
                '      if [[ "$drift_ok" != "1" ]]; then drift=1; drift_reason="${drift_reason:+$drift_reason, }DestinationRule TLS"; fi',
                "    fi",
            ]
        )
    return lines


def _render_detection_function(spec: DetectionSpec, *, cluster_id: str | None = None) -> list[str]:
    function = _bash_function_name(spec.key)
    required = _bash_quote(spec.required_version or "")
    namespace = _bash_quote(spec.namespace)
    ns = namespace
    lines = [
        f"{function}() {{",
        "  lens_detect_reset",
        f"  local required={required} ns={ns} key={_bash_quote(spec.key)} name='' version='' ready_reason=''",
    ]
    if spec.kind == "gatewayclass":
        controller = _bash_quote(spec.controller_name or "")
        candidates = [*spec.names, *spec.name_contains]
        lines.extend(
            [
                f"  local controller={controller} row=''",
                '  row="$(kubectl get gatewayclasses -o jsonpath=\'{range .items[*]}{.spec.controllerName}{"|"}{.metadata.name}{"\\n"}{end}\' 2>/dev/null | grep -F "$controller|" | head -n 1 || true)"',
                *(
                    [
                        f"  local preferred={_bash_quote(spec.preferred_name)} preferred_controller=''",
                        '  preferred_controller="$(kubectl get gatewayclass "$preferred" -o jsonpath=\'{.spec.controllerName}\' 2>/dev/null || true)"',
                        '  if [[ "$preferred_controller" == "$controller" ]]; then row="$controller|$preferred"; fi',
                    ]
                    if spec.preferred_name
                    else []
                ),
                '  if [[ -z "$row" ]]; then LENS_DETECT_STATE="absent"; lens_detect_record "$key" "$LENS_DETECT_STATE" "$ns" "" "$required"; return 0; fi',
                '  name="${row#*|}"',
                '  LENS_DETECT_STATE="skipped-existing"',
                '  if [[ "$(kubectl get gatewayclass "$name" -o jsonpath=\'{.status.conditions[?(@.type=="Accepted")].status}\' 2>/dev/null || true)" != "True" ]]; then',
                '    LENS_DETECT_STATE="unhealthy"; LENS_DETECT_DETAIL="GatewayClass $name is not Accepted"',
                "  fi",
            ]
        )
        if candidates:
            contains_tokens = list(
                dict.fromkeys(
                    [
                        *(token.lower() for token in candidates),
                        *(
                            str(matcher["name_contains"]).lower()
                            for matcher in spec.matchers
                            if "name_contains" in matcher
                        ),
                    ]
                )
            )
            exact_names = list(
                dict.fromkeys(str(matcher["name"]).lower() for matcher in spec.matchers if "name" in matcher)
            )
            tokens = " ".join(_bash_quote(token) for token in contains_tokens) or "''"
            exact = " ".join(_bash_quote(token) for token in exact_names) or "''"
            release_args = (
                _bash_quote(" ".join(name.lower() for name in spec.release_names)) if spec.release_names else "''"
            )
            service_tokens = (
                _bash_quote(" ".join(token.lower() for token in spec.service_name_contains))
                if spec.service_name_contains
                else "''"
            )
            control_plane = (spec.name_contains or (spec.title.lower(),))[0]
            if spec.key == "gateway:istio":
                lines.extend(
                    [
                        "  local workloads='' workloads_rc=0 found_kind='' found_ref='' found_lower='' kind='' ref='' app_label='' rev_label='' tmpl_app='' tmpl_rev='' candidate='' candidate_lower='' matched=0 release_info='' service_ns=''",
                        '  workloads="$(kubectl get deployments,statefulsets,daemonsets --all-namespaces -o jsonpath=\'{range .items[*]}{.kind}{"|"}{.metadata.namespace}/{.metadata.name}{"|"}{.metadata.labels.app}{"|"}{.metadata.labels.istio\\.io/rev}{"|"}{.spec.template.metadata.labels.app}{"|"}{.spec.template.metadata.labels.istio\\.io/rev}{"\\n"}{end}\' 2>/dev/null)" || workloads_rc=$?',
                        '  if [[ "$workloads_rc" == "0" ]]; then',
                        '    while IFS="|" read -r kind ref app_label rev_label tmpl_app tmpl_rev; do',
                        '      [[ -n "$kind" && -n "$ref" ]] || continue',
                        '      candidate="${ref##*/}"',
                        "      candidate_lower=\"$(printf '%s' \"$candidate\" | tr '[:upper:]' '[:lower:]')\"",
                        "      matched=0",
                        "      for token in " + tokens + "; do",
                        '        case "$candidate_lower" in *"$token"*) matched=1; break ;; esac',
                        "      done",
                        '      [[ "$app_label" == "istiod" || "$tmpl_app" == "istiod" ]] && matched=1',
                        '      [[ -n "$rev_label" || -n "$tmpl_rev" ]] && matched=1',
                        '      if (( matched )); then found_kind="$kind"; found_ref="$ref"; break; fi',
                        '    done <<< "$workloads"',
                        "  fi",
                        '  if [[ -z "$found_ref" && -n "$workloads" ]]; then',
                        '    while IFS="|" read -r kind ref app_label rev_label tmpl_app tmpl_rev; do',
                        '      [[ -n "$kind" && -n "$ref" ]] || continue',
                        '      candidate="${ref##*/}"',
                        "      candidate_lower=\"$(printf '%s' \"$candidate\" | tr '[:upper:]' '[:lower:]')\"",
                        "      for token in " + exact + "; do",
                        '        if [[ "$candidate_lower" == "$token" ]]; then found_kind="$kind"; found_ref="$ref"; break 2; fi',
                        "      done",
                        '    done <<< "$workloads"',
                        "  fi",
                    ]
                )
            else:
                lines.extend(
                    [
                        "  local workloads='' workloads_rc=0 found_kind='' found_ref='' found_lower='' kind='' ref='' candidate='' candidate_lower='' matched=0 release_info='' service_ns=''",
                        '  workloads="$(kubectl get deployments,statefulsets,daemonsets --all-namespaces -o jsonpath=\'{range .items[*]}{.kind}{"|"}{.metadata.namespace}/{.metadata.name}{"\\n"}{end}\' 2>/dev/null)" || workloads_rc=$?',
                        '  if [[ "$workloads_rc" == "0" ]]; then',
                        '    while IFS="|" read -r kind ref; do',
                        '      [[ -n "$kind" && -n "$ref" ]] || continue',
                        '      candidate="${ref##*/}"',
                        "      candidate_lower=\"$(printf '%s' \"$candidate\" | tr '[:upper:]' '[:lower:]')\"",
                        "      matched=0",
                        "      for token in " + tokens + "; do",
                        '        case "$candidate_lower" in *"$token"*) matched=1; break ;; esac',
                        "      done",
                        '      if (( matched )); then found_kind="$kind"; found_ref="$ref"; break; fi',
                        '    done <<< "$workloads"',
                        "  fi",
                        '  if [[ -z "$found_ref" && -n "$workloads" ]]; then',
                        '    while IFS="|" read -r kind ref; do',
                        '      [[ -n "$kind" && -n "$ref" ]] || continue',
                        '      candidate="${ref##*/}"',
                        "      candidate_lower=\"$(printf '%s' \"$candidate\" | tr '[:upper:]' '[:lower:]')\"",
                        "      for token in " + exact + "; do",
                        '        if [[ "$candidate_lower" == "$token" ]]; then found_kind="$kind"; found_ref="$ref"; break 2; fi',
                        "      done",
                        '    done <<< "$workloads"',
                        "  fi",
                    ]
                )
            lines.extend(
                [
                    '  if [[ -n "$found_ref" ]]; then',
                    "    found_lower=\"$(printf '%s' \"$found_kind\" | tr '[:upper:]' '[:lower:]')\"",
                    '    ns="${found_ref%%/*}"; name="${found_ref##*/}"; version="$(lens_workload_version "$found_lower" "$ns" "$name")"',
                    '    if [[ -z "$version" ]]; then',
                    '      release_info="$(lens_helm_release_info ' + release_args + ' "$ns")"',
                    '      if [[ -n "$release_info" ]]; then version="${release_info#*|}"; fi',
                    "    fi",
                    '  elif [[ "$workloads_rc" != "0" ]]; then',
                    '    LENS_DETECT_STATE="version-unknown"',
                    '    LENS_DETECT_DETAIL="cannot read cluster-wide control-plane workloads to find the '
                    + control_plane
                    + ' control plane; ask an administrator to confirm it"',
                    "  else",
                    '    release_info="$(lens_helm_release_info ' + release_args + " '')\"",
                    '    if [[ -n "$release_info" ]]; then',
                    '      ns="${release_info%%|*}"; version="${release_info#*|}"',
                    "    else",
                    '      service_ns="$(lens_control_plane_service_namespace ' + service_tokens + ')"',
                    '      if [[ -n "$service_ns" ]]; then',
                    '        ns="$service_ns"; version=""',
                    "      else",
                    "        # ---- POLICY SWITCH: class present, lists readable, no control plane ----",
                    "        # Fail closed: stop before the provider install. The operator can",
                    "        # set the component override to absent after confirming removal.",
                    '        LENS_DETECT_STATE="version-unknown"',
                    '        LENS_DETECT_DETAIL="GatewayClass $name exists but no '
                    + control_plane
                    + " control plane was found in this cluster. If "
                    + spec.title
                    + " was removed, rerun with "
                    + _component_env_var(spec.key)
                    + '=absent to install it; if a managed or remote control plane serves it, ask the platform owner."',
                    "      fi",
                    "    fi",
                    "  fi",
                ]
            )
        else:
            lines.append('  version=""')
        if spec.key == "gateway:envoy-ai-gateway":
            lines.extend(
                [
                    '  if [[ -n "$workloads" ]]; then',
                    '    while IFS="|" read -r kind ref; do',
                    '      [[ -n "$ref" ]] || continue',
                    '      candidate="${ref##*/}"',
                    '      case "$candidate" in',
                    '        *envoy-gateway*|eg|eg-controller) LENS_DETECT_CONTROLLER_NS="${ref%%/*}"; break ;;',
                    "      esac",
                    '    done <<< "$workloads"',
                    "  fi",
                ]
            )
    elif spec.kind == "monitoring":
        from .plan import PROTECTED_LENS_NAMESPACES  # noqa: PLC0415 - avoids an import cycle

        protected = " ".join(_bash_quote(name) for name in sorted(PROTECTED_LENS_NAMESPACES))
        lines.extend(
            [
                '  name="$(kubectl get prometheus -n "$ns" -o jsonpath=\'{.items[0].metadata.name}\' 2>/dev/null || true)"',
                '  if [[ -z "$name" ]]; then',
                '    workload="$(kubectl get statefulsets,deployments -n "$ns" -o jsonpath=\'{range .items[*]}{.metadata.name}{"\\n"}{end}\' 2>/dev/null | grep -Fim1 prometheus || true)"',
                '    if [[ -n "$workload" ]]; then',
                '      LENS_DETECT_STATE="skipped-existing"',
                '      if kubectl get statefulset "$workload" -n "$ns" >/dev/null 2>&1; then',
                '        STS_READY="$(kubectl get statefulset "$workload" -n "$ns" -o jsonpath=\'{.status.readyReplicas}\' 2>/dev/null || true)"',
                '        STS_DESIRED="$(kubectl get statefulset "$workload" -n "$ns" -o jsonpath=\'{.spec.replicas}\' 2>/dev/null || true)"',
                '        STS_DESIRED="${STS_DESIRED:-1}"',
                '        if [[ -z "$STS_READY" || "$STS_READY" -lt "$STS_DESIRED" ]]; then LENS_DETECT_STATE="unhealthy"; LENS_DETECT_DETAIL="Prometheus StatefulSet $workload is not ready"; fi',
                '      elif ! lens_deploy_ready "$ns" "$workload"; then LENS_DETECT_STATE="unhealthy"; LENS_DETECT_DETAIL="$LENS_READY_REASON"; fi',
                '      lens_detect_record "$key" "$LENS_DETECT_STATE" "$ns" "" "$required"; return 0',
                "    fi",
                f"    for protected in {protected}; do",
                '      if [[ "$ns" == "$protected" ]]; then',
                '        LENS_DETECT_STATE="unhealthy"',
                '        LENS_DETECT_DETAIL="Namespace $ns is a protected cluster namespace; Lens refuses to install a monitoring stack there"',
                '        lens_detect_record "$key" "$LENS_DETECT_STATE" "$ns" "" "$required"; return 0',
                "      fi",
                "    done",
                '    LENS_DETECT_STATE="absent"; lens_detect_record "$key" "$LENS_DETECT_STATE" "$ns" "" "$required"; return 0',
                "  fi",
                "  local available replicas",
                '  available="$(kubectl get prometheus "$name" -n "$ns" -o jsonpath=\'{.status.availableReplicas}\' 2>/dev/null || true)"',
                '  replicas="$(kubectl get prometheus "$name" -n "$ns" -o jsonpath=\'{.spec.replicas}\' 2>/dev/null || true)"',
                '  replicas="${replicas:-1}"',
                '  LENS_DETECT_STATE="skipped-existing"',
                '  if [[ -z "$available" || "$available" -lt "$replicas" ]]; then',
                '    LENS_DETECT_STATE="unhealthy"; LENS_DETECT_DETAIL="Prometheus $name is not ready"',
                "  fi",
                '  PROM_SVC=""',
                "  for selector in operated-prometheus=true app.kubernetes.io/name=prometheus; do",
                '    PROM_SVC="$(kubectl get services -n "$ns" -l "$selector" '
                '-o jsonpath=\'{range .items[*]}{.spec.clusterIP}{"|"}{.metadata.name}{"\\n"}{end}\' 2>/dev/null '
                '| awk -F\'|\' \'$1 != "None" && $2 != "" { print $2; exit }\' || true)"',
                '    [[ -n "$PROM_SVC" ]] && break',
                "  done",
                '  if [[ -z "$PROM_SVC" ]]; then',
                '    PROM_SVC="$(kubectl get services -n "$ns" '
                '-o jsonpath=\'{range .items[*]}{.spec.clusterIP}{"|"}{.metadata.name}{"\\n"}{end}\' 2>/dev/null '
                '| awk -F\'|\' \'$1 != "None" && $2 != "" && tolower($2) ~ /prometheus/ { print $2; exit }\' || true)"',
                "  fi",
                '  if [[ -z "$PROM_SVC" ]]; then',
                '    LENS_DETECT_STATE="unhealthy"; LENS_DETECT_DETAIL="Prometheus in $ns has no query Service"',
                "  fi",
                '  if [[ -n "$PROM_SVC" && "$LENS_DETECT_STATE" == "skipped-existing" ]]; then',
                '    PROM_EP="$(kubectl get endpoints "$PROM_SVC" -n "$ns" '
                "-o jsonpath='{.subsets[*].addresses[*].ip}' 2>/dev/null || true)\"",
                '    [[ -z "$PROM_EP" ]] && { LENS_DETECT_STATE="unhealthy"; LENS_DETECT_DETAIL="Prometheus query Service $PROM_SVC has no ready endpoints"; }',
                "  fi",
                '  LENS_DETECT_LABELS="$(kubectl get prometheus "$name" -n "$ns" -o go-template=\'{{range $k,$v := .spec.serviceMonitorSelector.matchLabels}}{{$k}}={{$v}},{{end}}\' 2>/dev/null || true)"',
                '  LENS_DETECT_LABELS="${LENS_DETECT_LABELS%,}"',
            ]
        )
    elif spec.kind == "grafana":
        from .plan import PROTECTED_LENS_NAMESPACES  # noqa: PLC0415 - avoids an import cycle

        protected = " ".join(_bash_quote(name) for name in sorted(PROTECTED_LENS_NAMESPACES))
        lines.extend(
            [
                '  name="$(kubectl get deployments -n "$ns" -o jsonpath=\'{range .items[*]}{.metadata.name}{"\\n"}{end}\' 2>/dev/null | grep -Fim1 grafana || true)"',
                '  if [[ -z "$name" ]]; then',
                f"    for protected in {protected}; do",
                '      if [[ "$ns" == "$protected" ]]; then',
                '        LENS_DETECT_STATE="unhealthy"',
                '        LENS_DETECT_DETAIL="Namespace $ns is a protected cluster namespace; Lens refuses to install Grafana there"',
                '        lens_detect_record "$key" "$LENS_DETECT_STATE" "$ns" "" "$required"; return 0',
                "      fi",
                "    done",
                '    LENS_DETECT_STATE="absent"; lens_detect_record "$key" "$LENS_DETECT_STATE" "$ns" "" "$required"; return 0',
                "  fi",
                '  LENS_DETECT_STATE="skipped-existing"',
                '  if ! lens_deploy_ready "$ns" "$name"; then LENS_DETECT_STATE="unhealthy"; LENS_DETECT_DETAIL="$LENS_READY_REASON"; fi',
                "  local cname chosen='' label_hits=0 meta_key meta_value cname_lower='' chosen_lower=''",
                '  LENS_DETECT_META=""',
                "  lens_detect_meta_set() {",
                '    local mkey="$1" mvalue="$2" keep="" pair',
                '    lens_detect_sanitize mvalue "$mvalue" 1',
                '    if [[ -n "$LENS_DETECT_META" ]]; then',
                '      IFS=";" read -ra _meta_pairs <<< "$LENS_DETECT_META"',
                '      for pair in ${_meta_pairs[@]+"${_meta_pairs[@]}"}; do',
                '        [[ -n "$pair" && "${pair%%=*}" != "$mkey" ]] && keep="${keep}${pair};"',
                "      done",
                "    fi",
                '    LENS_DETECT_META="${keep}${mkey}=${mvalue};"',
                "  }",
                "  while IFS= read -r cname; do",
                '    [[ -n "$cname" ]] || continue',
                '    case "$cname" in *datasource*) continue ;; esac',
                "    cname_lower=\"$(printf '%s' \"$cname\" | tr '[:upper:]' '[:lower:]')\"",
                '    if [[ "$cname_lower" == *dashboard* ]]; then chosen="$cname"; break; fi',
                '    if [[ "$(kubectl get deployment "$name" -n "$ns" -o '
                'jsonpath="{.spec.template.spec.containers[?(@.name==\\"$cname\\")].env[*].name}" '
                '2>/dev/null || true)" == *LABEL* ]]; then',
                "      label_hits=$((label_hits + 1))",
                '      [[ -z "$chosen" ]] && chosen="$cname"',
                "    fi",
                '  done < <(kubectl get deployment "$name" -n "$ns" '
                "-o jsonpath='{range .spec.template.spec.containers[*]}{.name}{\"\\n\"}{end}' 2>/dev/null || true)",
                "  chosen_lower=\"$(printf '%s' \"$chosen\" | tr '[:upper:]' '[:lower:]')\"",
                '  if (( label_hits > 1 )) && [[ "$chosen_lower" != *dashboard* ]]; then chosen=""; fi',
                '  if [[ -n "$chosen" ]]; then',
                '    while IFS="=" read -r meta_key meta_value; do',
                '      case "$meta_key" in',
                '        LABEL|--label) lens_detect_meta_set dashboardLabel "$meta_value" ;;',
                '        LABEL_VALUE|--label-value) lens_detect_meta_set dashboardLabelValue "$meta_value" ;;',
                '        NAMESPACE|--namespace) lens_detect_meta_set dashboardNamespace "$meta_value" ;;',
                '        FOLDER|--folder) lens_detect_meta_set dashboardFolder "$meta_value" ;;',
                '        FOLDER_ANNOTATION|--folder-annotation) lens_detect_meta_set dashboardFolderAnnotation "$meta_value" ;;',
                "      esac",
                '    done < <(kubectl get deployment "$name" -n "$ns" -o '
                'jsonpath="{range .spec.template.spec.containers[?(@.name==\\"$chosen\\")].env[*]}{.name}={.value}{\\"\\n\\"}{end}'
                '{range .spec.template.spec.containers[?(@.name==\\"$chosen\\")].args[*]}{@}{\\"\\n\\"}{end}" '
                "2>/dev/null || true)",
                "  fi",
            ]
        )
    elif spec.kind == "nfd":
        worker_tokens = " ".join(_bash_quote(token.lower()) for token in _NFD_WORKER_NAME_CONTAINS)
        master_tokens = " ".join(_bash_quote(token.lower()) for token in _NFD_MASTER_NAME_CONTAINS)
        lines.extend(
            [
                "  local worker='' master=''",
                "  for token in " + worker_tokens + "; do",
                '    worker="$(kubectl get daemonsets --all-namespaces -o jsonpath=\'{range .items[*]}{.metadata.namespace}/{.metadata.name}{"\\n"}{end}\' 2>/dev/null | grep -Fim1 "$token" || true)"',
                '    [[ -n "$worker" ]] && break',
                "  done",
                '  if [[ -z "$worker" ]]; then LENS_DETECT_STATE="absent"; lens_detect_record "$key" "$LENS_DETECT_STATE" "$ns" "" "$required"; return 0; fi',
                '  ns="${worker%%/*}"; name="${worker##*/}"',
                '  LENS_DETECT_STATE="skipped-existing"',
                '  if ! lens_ds_ready "$ns" "$name"; then LENS_DETECT_STATE="unhealthy"; LENS_DETECT_DETAIL="$LENS_READY_REASON"; fi',
                "  for token in " + master_tokens + "; do",
                '    master="$(kubectl get deployments -n "$ns" -o jsonpath=\'{range .items[*]}{.metadata.name}{"\\n"}{end}\' 2>/dev/null | grep -Fim1 "$token" || true)"',
                '    [[ -n "$master" ]] && break',
                "  done",
                '  if [[ -n "$master" ]] && ! lens_deploy_ready "$ns" "$master"; then LENS_DETECT_STATE="unhealthy"; LENS_DETECT_DETAIL="$LENS_READY_REASON"; fi',
            ]
        )
    elif spec.kind == "nfd-rules":
        selector = ",".join(f"{key}={value}" for key, value in spec.node_labels)
        quoted_selector = _bash_quote(selector)
        lines.extend(
            [
                f"  local selector={quoted_selector} matching=''",
                '  matching="$(kubectl get nodes -l "$selector" -o name 2>/dev/null || true)"',
                '  if [[ -n "$matching" ]]; then',
                '    LENS_DETECT_STATE="skipped-existing"',
                "  else",
                '    LENS_DETECT_STATE="absent"',
                '    LENS_DETECT_DETAIL="The profile NodeFeatureRules are not applied yet"',
                "  fi",
                '  lens_detect_record "$key" "$LENS_DETECT_STATE" "$ns" "" "$required"; return 0',
            ]
        )
    elif spec.kind == "crds":
        if spec.crd_version_required:
            lines.extend(_render_versioned_crd_detection(spec))
        else:
            lines.append(
                "  local missing=0 mismatch=0 marker='' version='' crd_required='' crd_err='' crd_raw='' crd_raw_rc=0"
            )
            lines.append("  local crd_forbidden='' crd_name=''")
            for name, pinned in spec.crd_versions:
                quoted_name = _bash_quote(name)
                quoted_pinned = _bash_quote(pinned or "")
                lines.append(f"  crd_name={quoted_name}")
                lines.append(f"  crd_required={quoted_pinned}")
                lines.append(f'  crd_err="$(kubectl get crd {quoted_name} -o name 2>&1 >/dev/null || true)"')
                lines.append('  if [[ -n "$crd_err" ]]; then')
                lines.append(
                    '    if grep -qi forbidden <<<"$crd_err"; then crd_forbidden="$crd_forbidden $crd_name"; else missing=1; fi'
                )
                lines.append("  fi")
                lines.append('  if [[ " $crd_forbidden " != *" $crd_name "* ]]; then')
                lines.append(
                    f'    if [[ "$(kubectl get crd {quoted_name} -o jsonpath=\'{{.status.conditions[?(@.type=="Established")].status}}\' 2>/dev/null || true)" != "True" ]]; then missing=1; fi'
                )
                lines.append("    marker=''")
                for annotation in _crd_annotation_keys(name):
                    escaped = annotation.replace(".", "\\.")
                    lines.append(
                        f'    if [[ -z "$marker" ]]; then marker="$(kubectl get crd {quoted_name} -o jsonpath=\'{{.metadata.annotations.{escaped}}}\' 2>/dev/null || true)"; fi'
                    )
                lines.append(
                    '    if [[ -z "$version" && -n "$marker" ]]; then version="$marker"; required="$crd_required"; fi'
                )
                lines.append(
                    f'    if [[ -n "$marker" && -n "$crd_required" && "${{marker#[vV]}}" != "${{crd_required#[vV]}}" ]]; then mismatch=1; version="$marker"; required="$crd_required"; LENS_DETECT_DETAIL="CRD {name} declares $marker, Lens requires $crd_required"; fi'
                )
                lines.append("  else")
                lines.append(
                    '    LENS_DETECT_DETAIL="CRD access is forbidden; API discovery proves the API is served, the pinned version is unverifiable"'
                )
                lines.append("  fi")
            for name, served_version in spec.crd_served_versions:
                quoted_name = _bash_quote(name)
                lines.append(f"  crd_name={quoted_name}")
                plural, _, group = name.partition(".")
                if plural and group:
                    lines.append('  if [[ " $crd_forbidden " == *" $crd_name "* ]]; then')
                    lines.append("    crd_raw_rc=0")
                    lines.append(
                        f'    crd_raw="$(kubectl get --raw "/apis/{group}/{served_version}" 2>&1)" || crd_raw_rc=$?'
                    )
                    lines.append('    if [[ "$crd_raw_rc" == "0" ]]; then')
                    lines.append(
                        f'      if ! grep -Eq \'"name"[[:space:]]*:[[:space:]]*"{plural}"\' <<<"$crd_raw"; then missing=1; '
                        f'LENS_DETECT_DETAIL="API discovery does not serve {group}/{served_version} ({plural})"; fi'
                    )
                    lines.append(
                        "    elif grep -qiE 'forbidden|unauthorized|unable to connect|connection refused|timeout|no such host' <<<\"$crd_raw\"; then"
                    )
                    lines.append(
                        f'      LENS_DETECT_DETAIL="API discovery for {group}/{served_version} is unverifiable with this kubeconfig"'
                    )
                    lines.append("    else")
                    lines.append(
                        f'      missing=1; LENS_DETECT_DETAIL="API discovery does not serve {group}/{served_version} ({plural})"'
                    )
                    lines.append("    fi")
                    lines.append("  else")
                    lines.append(
                        f'    if [[ "$(kubectl get crd {quoted_name} -o jsonpath=\'{{.spec.versions[?(@.name=="{served_version}")].served}}\' 2>/dev/null || true)" != "true" ]]; then mismatch=1; LENS_DETECT_DETAIL="CRD {name} does not serve {served_version}, which Lens requires"; fi'
                    )
                    lines.append("  fi")
                else:
                    lines.append(
                        f'  if [[ " $crd_forbidden " != *" $crd_name "* && "$(kubectl get crd {quoted_name} -o jsonpath=\'{{.spec.versions[?(@.name=="{served_version}")].served}}\' 2>/dev/null || true)" != "true" ]]; then mismatch=1; LENS_DETECT_DETAIL="CRD {name} does not serve {served_version}, which Lens requires"; fi'
                    )
            lines.extend(
                [
                    '  if [[ "$missing" == "1" ]]; then LENS_DETECT_STATE="absent"; lens_detect_record "$key" "$LENS_DETECT_STATE" "$ns" "$version" "$required"; return 0; fi',
                    '  if [[ "$mismatch" == "1" ]]; then LENS_DETECT_STATE="version-mismatch"; lens_detect_record "$key" "$LENS_DETECT_STATE" "$ns" "$version" "$required"; return 0; fi',
                    '  LENS_DETECT_STATE="skipped-existing"',
                    '  lens_detect_record "$key" "$LENS_DETECT_STATE" "$ns" "$version" "$required"; return 0',
                ]
            )
    elif spec.kind == "namespace":
        lines.extend(
            [
                '  if kubectl get namespace "$ns" >/dev/null 2>&1; then',
                '    LENS_DETECT_STATE="skipped-existing"',
                '    LENS_DETECT_DETAIL="Namespace $ns already exists; Lens reuses it"',
                "  else",
                '    LENS_DETECT_STATE="absent"',
                "  fi",
                '  lens_detect_record "$key" "$LENS_DETECT_STATE" "$ns" "" "$required"; return 0',
            ]
        )
    elif spec.kind == "gateway":
        object_name = _bash_quote(spec.object_name or "")
        expected_class = _bash_quote(spec.preferred_name or "")
        managed_value = _bash_quote(MANAGED_VALUE)
        jsonpath_label = MANAGED_LABEL.replace(".", "\\.")
        lines.extend(
            [
                f"  local gateway_name={object_name} expected_class={expected_class}",
                '  if [[ -z "$gateway_name" ]]; then',
                '    LENS_DETECT_STATE="absent"',
                '    lens_detect_record "$key" "$LENS_DETECT_STATE" "$ns" "" "$required"; return 0',
                "  fi",
                '  if [[ -z "$(kubectl get gateway "$gateway_name" -n "$ns" -o name 2>/dev/null)" ]]; then',
                '    LENS_DETECT_STATE="absent"',
                '    lens_detect_record "$key" "$LENS_DETECT_STATE" "$ns" "" "$required"; return 0',
                "  fi",
                "  local class_name accepted programmed part_of lens_owned='false'",
                '  class_name="$(kubectl get gateway "$gateway_name" -n "$ns" '
                "-o jsonpath='{.spec.gatewayClassName}' 2>/dev/null || true)\"",
                '  accepted="$(kubectl get gateway "$gateway_name" -n "$ns" '
                '-o jsonpath=\'{.status.conditions[?(@.type=="Accepted")].status}\' 2>/dev/null || true)"',
                '  programmed="$(kubectl get gateway "$gateway_name" -n "$ns" '
                '-o jsonpath=\'{.status.conditions[?(@.type=="Programmed")].status}\' 2>/dev/null || true)"',
                '  part_of="$(kubectl get gateway "$gateway_name" -n "$ns" '
                f"-o jsonpath='{{.metadata.labels.{jsonpath_label}}}' 2>/dev/null || true)\"",
                f"  if [[ \"$part_of\" == {managed_value} ]]; then lens_owned='true'; fi",
                '  LENS_DETECT_META="lensOwned=${lens_owned};"',
                '  if [[ ( -z "$expected_class" || "$class_name" == "$expected_class" ) '
                '&& "$accepted" == "True" && "$programmed" == "True" ]]; then',
                '    LENS_DETECT_STATE="skipped-existing"',
                '    LENS_DETECT_DETAIL="Existing Gateway $ns/$gateway_name is Accepted and Programmed"',
                "  else",
                '    LENS_DETECT_STATE="absent"',
                '    LENS_DETECT_DETAIL="Gateway $ns/$gateway_name is not Accepted/Programmed '
                'for the expected class; Lens reapplies it"',
                "  fi",
                '  lens_detect_record "$key" "$LENS_DETECT_STATE" "$ns" "" "$required"; return 0',
            ]
        )
    elif spec.kind == "servicemonitor":
        monitor_name = _bash_quote(spec.names[0] if spec.names else "")
        lines.extend(
            [
                f"  local monitor_name={monitor_name}",
                '  if [[ -n "$(kubectl get servicemonitors.monitoring.coreos.com "$monitor_name" '
                '-n "$ns" -o name 2>/dev/null)" ]]; then',
                '    LENS_DETECT_STATE="skipped-existing"',
                '    LENS_DETECT_DETAIL="Existing ServiceMonitor $ns/$monitor_name reuses the scrape config"',
                "  else",
                '    LENS_DETECT_STATE="absent"',
                "  fi",
                '  lens_detect_record "$key" "$LENS_DETECT_STATE" "$ns" "" "$required"; return 0',
            ]
        )
    elif spec.kind == "authz":
        policy = _bash_quote(spec.preferred_name or "")
        first_resource = spec.names[0] if spec.names else ""
        target = _bash_quote(
            f"{first_resource}.{spec.api_group}" if spec.api_group and first_resource else first_resource
        )
        jsonpath = _AUTHZ_POLICY_BASH_JSONPATH.get(str(spec.api_group or ""))
        legacy_ids = _bash_quote(" ".join(str(item) for item in spec.legacy_cluster_ids if item))
        desired_host = str(spec.authz_host or "").strip()
        desired_port = spec.authz_port
        drift_enabled = bool(desired_host) and desired_port is not None
        drift_checks = _authz_drift_bash_lines(spec) if drift_enabled else []
        lines.extend(
            [
                f"  local policy={policy} target={target} legacy_ids={legacy_ids} legacy_id='' matched_legacy=0"
                f" authz_service_name={_bash_quote(AUTHZ_SERVICE_NAME)} authz_dr_name={_bash_quote(AUTHZ_TLS_DR_NAME)}"
                f" authz_desired_host={_bash_quote(desired_host)}"
                f" authz_desired_port={_bash_quote('' if desired_port is None else str(desired_port))}"
                f" authz_tls_insecure={_bash_quote('1' if spec.authz_tls_insecure else '0')}",
                '  found="$(kubectl get "$target" -n "$ns" -o jsonpath=\'{range .items[*]}{.metadata.name}{"\\n"}{end}\' '
                '2>/dev/null | grep -Fx "$policy" || true)"',
                '  service="$(kubectl get services -n "$ns" -o jsonpath=\'{range .items[*]}{.metadata.name}{"\\n"}{end}\' '
                '2>/dev/null | grep -Fim1 lens-authz || true)"',
            ]
        )
        if drift_enabled:
            drift_locals = (
                "  local drift=0 drift_reason='' drift_service_raw='' drift_service_rc=0"
                " drift_endpoints_raw='' drift_endpoints_rc=0 drift_ok=0 drift_row='' drift_row_port=''"
                " drift_row_target='' drift_row_effective='' drift_subset_host=0 drift_subset_port=0"
            )
            if spec.api_group == "networking.istio.io":
                drift_locals += (
                    " drift_dr_raw='' drift_dr_rc=0 drift_dr_unreadable=0 drift_dr_present=0 drift_dr_host=''"
                    " drift_dr_mode='' drift_dr_skip='' drift_dr_expected='' drift_dr_mode_upper=''"
                    " drift_dr_line=''"
                )
            lines.append(drift_locals)
        if cluster_id and jsonpath:
            # Same predicate as live detection: the policy's authorize path must
            # carry this Lens cluster record's id, not an earlier record's id.
            if drift_enabled:
                skip_lines = [
                    *drift_checks,
                    '    if [[ "$drift" == "1" ]]; then',
                    '      LENS_DETECT_STATE="absent"',
                    '      LENS_DETECT_DETAIL="Existing Gateway ext_authz backend is stale ($drift_reason); Lens re-applies it"',
                    "    else",
                    '      LENS_DETECT_STATE="skipped-existing"',
                    '      LENS_DETECT_DETAIL="Existing Gateway ext_authz $ns/$policy is reused"',
                    '      if [[ -n "$legacy_ids" ]]; then LENS_DETECT_META="legacyAuthzClusterIds=${legacy_ids// /,};"; fi',
                    "    fi",
                ]
            else:
                skip_lines = [
                    '    LENS_DETECT_STATE="skipped-existing"',
                    '    LENS_DETECT_DETAIL="Existing Gateway ext_authz $ns/$policy is reused"',
                    '    if [[ -n "$legacy_ids" ]]; then LENS_DETECT_META="legacyAuthzClusterIds=${legacy_ids// /,};"; fi',
                ]
            lines.extend(
                [
                    '  local policy_paths="" current=0 path=""',
                    f"  local gateway_name={_bash_quote(spec.object_name or '')}",
                    '  GATEWAY_UID="$(kubectl get gateway "$gateway_name" -n "$ns" '
                    "-o jsonpath='{.metadata.uid}' 2>/dev/null || true)\"",
                    '  if [[ -n "$found" && -n "$service" ]]; then',
                    f'    policy_paths="$(kubectl get "$target" "$policy" -n "$ns" -o jsonpath=\'{jsonpath}\' '
                    '2>/dev/null || true)"',
                    '    policy_paths="${policy_paths//\\"/}"',
                    '    policy_paths="${policy_paths//\\\'/}"',
                    "  fi",
                    '  if [[ -n "$policy_paths" ]]; then',
                    "    current=1",
                    "    while IFS= read -r path; do",
                    '      [[ -z "$path" ]] && continue',
                    '      if [[ "$path" == */cluster/"$CLUSTER_ID" ]]; then continue; fi',
                    '      if [[ -n "$GATEWAY_UID" && "$path" == */gateway/"$GATEWAY_UID" ]]; then continue; fi',
                    "      matched_legacy=0",
                    "      for legacy_id in $legacy_ids; do",
                    '        [[ -n "$legacy_id" && "$path" == */cluster/"$legacy_id" ]] && matched_legacy=1 && break',
                    "      done",
                    '      if [[ "$matched_legacy" == "1" ]]; then continue; fi',
                    "      current=0",
                    '    done <<< "$policy_paths"',
                    "  fi",
                    '  if [[ -n "$found" && -n "$service" && "$current" == 1 ]]; then',
                    *skip_lines,
                    "  else",
                    '    LENS_DETECT_STATE="absent"',
                    '    if [[ -n "$found" && -n "$service" ]]; then',
                    '      LENS_DETECT_DETAIL="Gateway ext_authz $ns/$policy does not target this Lens cluster record; it will be re-rendered"',
                    "    fi",
                    "  fi",
                ]
            )
        else:
            if drift_enabled:
                lines.extend(
                    [
                        '  if [[ -n "$found" && -n "$service" ]]; then',
                        *drift_checks,
                        '    if [[ "$drift" == "1" ]]; then',
                        '      LENS_DETECT_STATE="absent"',
                        '      LENS_DETECT_DETAIL="Existing Gateway ext_authz backend is stale ($drift_reason); Lens re-applies it"',
                        "    else",
                        '      LENS_DETECT_STATE="skipped-existing"',
                        '      LENS_DETECT_DETAIL="Existing Gateway ext_authz $ns/$policy is reused"',
                        "    fi",
                        "  else",
                        '    LENS_DETECT_STATE="absent"',
                        "  fi",
                    ]
                )
            else:
                lines.extend(
                    [
                        '  if [[ -n "$found" && -n "$service" ]]; then',
                        '    LENS_DETECT_STATE="skipped-existing"',
                        '    LENS_DETECT_DETAIL="Existing Gateway ext_authz $ns/$policy is reused"',
                        "  else",
                        '    LENS_DETECT_STATE="absent"',
                        "  fi",
                    ]
                )
        lines.append(
            '  if [[ -n "${GATEWAY_UID:-}" ]]; then LENS_DETECT_META="${LENS_DETECT_META}gatewayUid=$GATEWAY_UID;"; fi'
        )
        lines.append('  lens_detect_record "$key" "$LENS_DETECT_STATE" "$ns" "" "$required"; return 0')
    elif spec.version_signal == "lws":
        lines.extend(_render_lws_controller_detection(spec))
    else:
        kind = "daemonset" if spec.kind == "daemonset" else "deployment"
        selector = ",".join(f"{key}={value}" for key, value in spec.selector)
        candidates = [*spec.names, *spec.name_contains]
        namespace_flag = ' -n "$ns"' if spec.managed_namespace else " --all-namespaces"
        selector_flag = f" -l {_bash_quote(selector)}" if selector else ""
        label_columns = _matcher_label_columns(spec.matchers)
        label_vars = {column: f"item_{column[0]}_{index}" for index, column in enumerate(label_columns)}
        columns = [".metadata.namespace", ".metadata.name"]
        for label_kind, label_key in label_columns:
            escaped_key = label_key.replace(".", "\\.")
            prefix = ".metadata.labels" if label_kind == "label" else ".spec.template.metadata.labels"
            columns.append(f"{prefix}.{escaped_key}")
        column_paths = '{"\\u001f"}'.join(f"{{{column}}}" for column in columns)
        read_variables = " ".join(["item_ns", "item_name", *label_vars.values()])
        query = (
            f"kubectl get {kind}s{namespace_flag}{selector_flag} "
            f"-o jsonpath='{{range .items[*]}}{column_paths}{{\"\\n\"}}{{end}}'"
        )
        lines.append(f"  while IFS=$'\\x1f' read -r {read_variables}; do")
        lines.append('    [[ -n "$item_ns" && -n "$item_name" ]] || continue')
        lines.append("    item_name_lower=\"$(printf '%s' \"$item_name\" | tr '[:upper:]' '[:lower:]')\"")
        if spec.matchers:
            lines.append("    matched=0")
            for matcher in spec.matchers:
                lines.append(f"    if {_bash_matcher_expression(matcher, label_vars)}; then matched=1; fi")
            lines.append('    if (( matched )); then ns="$item_ns"; name="$item_name"; break; fi')
        elif candidates:
            lines.append("    for token in " + " ".join(_bash_quote(token.lower()) for token in candidates) + "; do")
            lines.append(
                '      if [[ "$item_name_lower" == *"$token"* ]]; then ns="$item_ns"; name="$item_name"; break 2; fi'
            )
            lines.append("    done")
        else:
            lines.append('    ns="$item_ns"; name="$item_name"; break')
        lines.append(f"  done < <({query} 2>/dev/null || true)")
        lines.append('  if [[ -z "$name" ]]; then')
        fallback_lines: list[str] = []
        if spec.driver or spec.resource_prefix:
            fallback_lines.extend(
                [
                    "    slice_ok=0; node_ok=0; slice_driver=''; allocatable=''",
                    '    slice_driver="$(kubectl get resourceslices -o jsonpath=\'{range .items[*]}{.spec.driver}{"\\n"}{end}\' 2>/dev/null)" && slice_ok=1',
                    '    allocatable="$(kubectl get nodes -o jsonpath=\'{range .items[*]}{.status.allocatable}{"\\n"}{end}\' 2>/dev/null)" && node_ok=1',
                    "    if (( !slice_ok && !node_ok )); then",
                    '      LENS_DETECT_STATE="unknown"',
                    '      LENS_DETECT_DETAIL="Lens cannot read nodes or DRA resources; an administrator must detect this component"',
                    '      lens_detect_record "$key" "$LENS_DETECT_STATE" "$ns" "" "$required"; return 0',
                    "    fi",
                ]
            )
        if spec.driver:
            fallback_lines.extend(
                [
                    f"    if printf '%s\\n' \"$slice_driver\" | grep -Fxq {_bash_quote(spec.driver)}; then",
                    '      if [[ -n "$required" ]]; then',
                    '        LENS_DETECT_STATE="unknown"',
                    '        LENS_DETECT_DETAIL="The DRA driver publishes ResourceSlices, but Lens cannot read its workload version; an administrator must detect this component"',
                    "      else",
                    '        LENS_DETECT_STATE="skipped-existing"',
                    '        LENS_DETECT_DETAIL="The DRA driver publishes ResourceSlices"',
                    "      fi",
                    '      lens_detect_record "$key" "$LENS_DETECT_STATE" "$ns" "" "$required"; return 0',
                    "    fi",
                ]
            )
        if spec.resource_prefix:
            fallback_lines.extend(
                [
                    f"    if printf '%s\\n' \"$allocatable\" | grep -q {_bash_quote(spec.resource_prefix)}; then",
                    '      if [[ -n "$required" ]]; then',
                    '        LENS_DETECT_STATE="unknown"',
                    '        LENS_DETECT_DETAIL="Nodes advertise the accelerator resource, but Lens cannot read the driver workload version; an administrator must detect this component"',
                    "      else",
                    '        LENS_DETECT_STATE="skipped-existing"',
                    '        LENS_DETECT_DETAIL="Nodes advertise the accelerator resource"',
                    "      fi",
                    '      lens_detect_record "$key" "$LENS_DETECT_STATE" "$ns" "" "$required"; return 0',
                    "    fi",
                ]
            )
        fallback_lines.extend(
            [
                '    LENS_DETECT_STATE="absent"',
                '    lens_detect_record "$key" "$LENS_DETECT_STATE" "$ns" "" "$required"; return 0',
                "  fi",
            ]
        )
        lines.extend(fallback_lines)
        lines.extend(
            [
                f'  version="$(lens_workload_version {kind} "$ns" "$name")"',
                '  LENS_DETECT_STATE="skipped-existing"',
                f'  if ! lens_{"ds" if kind == "daemonset" else "deploy"}_ready "$ns" "$name"; then LENS_DETECT_STATE="unhealthy"; LENS_DETECT_DETAIL="$LENS_READY_REASON"; fi',
                '  pod_statuses="$(kubectl get pods -n "$ns" -o jsonpath=\'{range .items[*]}POD{"\\u001f"}{.metadata.name}{"\\n"}{range .status.containerStatuses[*]}CTR{"\\u001f"}{.name}{"\\u001f"}{.ready}{"\\u001f"}{.restartCount}{"\\u001f"}{.state.waiting.reason}{"\\u001f"}{.lastState.terminated.finishedAt}{"\\n"}{end}{end}\' 2>/dev/null || true)"',
                '  now_epoch="$(date -u +%s 2>/dev/null || true)"',
                "  current_pod=''",
                "  while IFS=$'\\x1f' read -r record_type field_one field_two field_three field_four field_five; do",
                '    if [[ "$record_type" == "POD" ]]; then current_pod="$field_one"; continue; fi',
                '    [[ "$record_type" == "CTR" ]] || continue',
                '    pod_name="$current_pod"; container_name="$field_one"; container_ready="$field_two"',
                '    restarts="$field_three"; waiting_reason="$field_four"; finished_at="$field_five"',
                '    [[ "$pod_name" == "$name"-* ]] || continue',
                '    case "$waiting_reason" in',
                "      CrashLoopBackOff|RunContainerError|CreateContainerError|CreateContainerConfigError)",
                '        LENS_DETECT_STATE="unhealthy"',
                '        LENS_DETECT_DETAIL="pod $pod_name container $container_name is waiting with $waiting_reason"',
                "        break 2 ;;",
                "    esac",
                '    if [[ "$container_ready" != "true" && "$restarts" =~ ^[0-9]+$ ]] && (( restarts > 5 )); then',
                '      finished_epoch=""',
                '      if [[ -n "$finished_at" && -n "$now_epoch" ]]; then',
                '        finished_epoch="$(date -u -d "$finished_at" +%s 2>/dev/null || date -u -j -f "%Y-%m-%dT%H:%M:%SZ" "$finished_at" +%s 2>/dev/null || true)"',
                "      fi",
                '      if [[ -n "$finished_epoch" ]] && (( now_epoch - finished_epoch <= 900 )); then',
                '        LENS_DETECT_STATE="unhealthy"',
                '        LENS_DETECT_DETAIL="pod $pod_name container $container_name restarted $restarts times recently"',
                "        break 2",
                "      fi",
                "    fi",
                '  done <<< "$pod_statuses"',
            ]
        )
    # Common version validation for every component except monitoring, which
    # Lens always installs in its own lens namespace, and the LWS controller,
    # whose version signal rules are applied above.
    if spec.kind != "monitoring" and spec.version_signal != "lws":
        lines.extend(
            [
                '  detected_version="$version"',
                '  version="${version#v}"; required="${required#v}"',
                '  if [[ "$LENS_DETECT_STATE" == "skipped-existing" ]]; then',
                '    if [[ -z "$version" && -n "$required" ]]; then',
                '      LENS_DETECT_STATE="version-unknown"',
                '      LENS_DETECT_DETAIL="component in $ns has no readable version; ask an administrator to confirm it"',
                '    elif [[ -n "$required" && "$version" != "$required" ]]; then',
                '      LENS_DETECT_STATE="version-mismatch"',
                '      LENS_DETECT_DETAIL="found $version in $ns, Lens requires $required"',
                "    fi",
                "  fi",
            ]
        )
    if spec.managed_namespace:
        lines.extend(
            [
                '  if [[ "$LENS_DETECT_STATE" == "unhealthy" || "$LENS_DETECT_STATE" == "version-mismatch" || "$LENS_DETECT_STATE" == "version-unknown" ]]; then',
                '    LENS_DETECT_STATE="absent"',
                '    LENS_DETECT_DETAIL="Lens manages this component in $ns; it will be installed or upgraded there"',
                "  fi",
            ]
        )
    lines.extend(
        [
            '  lens_detect_record "$key" "$LENS_DETECT_STATE" "$ns" "${detected_version:-$version}" "$required"',
            "  return 0",
            "}",
            "",
        ]
    )
    return lines


def render_admin_detection_lines(
    specs: Sequence[DetectionSpec],
    *,
    cluster_id: str | None = None,
) -> list[str]:
    """Render kubectl-only detection for the administrator script.

    The script records ``component.<safe-key>.*`` marker entries. A healthy
    existing component is skipped by the operation loop; a version mismatch or
    unhealthy component stops the script so an administrator can decide. The
    Lens reads the marker back and stores the results. ``cluster_id`` lets
    identity-bearing detectors apply the same predicate as live detection.
    """
    lines = [
        "# --- component detection (administrator layer) ---",
        "LENS_DETECT_STATE=''",
        "LENS_DETECT_NS=''",
        "LENS_DETECT_VERSION=''",
        "LENS_DETECT_DETAIL=''",
        "LENS_DETECT_CONTROLLER_NS=''",
        "LENS_DETECT_LABELS=''",
        "LENS_DETECT_META=''",
        "MARKER_COMPONENT_LINES=()",
        "",
        "lens_detect_reset() {",
        "  LENS_DETECT_STATE=''",
        "  LENS_DETECT_NS=''",
        "  LENS_DETECT_VERSION=''",
        "  LENS_DETECT_DETAIL=''",
        "  LENS_DETECT_CONTROLLER_NS=''",
        "  LENS_DETECT_LABELS=''",
        "  LENS_DETECT_META=''",
        "}",
        "",
        "lens_detect_sanitize() {",
        '  local _out_var="$1" _val="${2-}" _strip_semi="${3:-0}"',
        "  local _cr=$'\\r' _nl=$'\\n'",
        '  _val="${_val//|/ }"',
        '  _val="${_val//$_cr/ }"',
        '  _val="${_val//$_nl/ }"',
        '  if [[ "$_strip_semi" == "1" ]]; then',
        '    _val="${_val//;/ }"',
        "  fi",
        '  printf -v "$_out_var" "%s" "$_val"',
        "}",
        "",
        "lens_detect_record() {",
        '  local key="$1" state="$2" ns="$3" version="$4" required="$5" controller="${6:-${LENS_DETECT_CONTROLLER_NS:-}}" line out=()',
        "  local s_key s_state s_ns s_version s_required s_detail s_controller s_labels s_meta",
        '  lens_detect_sanitize s_key "$key"',
        '  lens_detect_sanitize s_state "$state"',
        '  lens_detect_sanitize s_ns "$ns"',
        '  lens_detect_sanitize s_version "$version"',
        '  lens_detect_sanitize s_required "$required"',
        '  lens_detect_sanitize s_detail "${LENS_DETECT_DETAIL:-}"',
        '  lens_detect_sanitize s_controller "$controller"',
        '  lens_detect_sanitize s_labels "${LENS_DETECT_LABELS:-}"',
        '  lens_detect_sanitize s_meta "${LENS_DETECT_META:-}"',
        '  LENS_DETECT_NS="$s_ns"',
        '  for line in ${MARKER_COMPONENT_LINES[@]+"${MARKER_COMPONENT_LINES[@]}"}; do',
        '    [[ "${line%%|*}" == "$s_key" ]] || out+=("$line")',
        "  done",
        '  out+=("$s_key|$s_state|$s_ns|$s_version|$s_required|$s_detail|$s_controller|$s_labels|$s_meta")',
        '  MARKER_COMPONENT_LINES=(${out[@]+"${out[@]}"})',
        "}",
        "",
        "# Update the marker entry after a successful install with its target location/version.",
        "lens_component_installed() {",
        '  local key="$1" required="$2" ns="${3:-${LENS_DETECT_NS:-}}" metadata="${4:-}" line out=()',
        "  local s_key s_required s_ns s_meta=''",
        '  lens_detect_sanitize s_key "$key"',
        '  lens_detect_sanitize s_required "$required"',
        '  lens_detect_sanitize s_ns "$ns"',
        '  lens_detect_sanitize s_meta "$metadata"',
        '  for line in ${MARKER_COMPONENT_LINES[@]+"${MARKER_COMPONENT_LINES[@]}"}; do',
        '    [[ "${line%%|*}" == "$s_key" ]] || out+=("$line")',
        "  done",
        '  out+=("$s_key|installed|$s_ns|$s_required|$s_required||||$s_meta")',
        '  MARKER_COMPONENT_LINES=(${out[@]+"${out[@]}"})',
        "  local var=\"LENS_COMPONENT_$(printf '%s' \"$s_key\" | sed -E 's/[^A-Za-z0-9]+/_/g' | tr '[:lower:]' '[:upper:]')\"",
        '  printf -v "$var" "%s" "installed"',
        "}",
        "",
        "# Detect a component once per script run and remember the decision for all its operations.",
        "lens_component_decide() {",
        '  local key="$1" var="$2"',
        '  if [[ -n "${!var+x}" ]]; then return 0; fi',
        '  if ! lens_detect_component "$key"; then',
        '    printf -v "$var" "%s" "unknown"',
        "    return 0",
        "  fi",
        '  printf -v "$var" "%s" "$LENS_DETECT_STATE"',
        '  printf -v "${var}_DETAIL" "%s" "$LENS_DETECT_DETAIL"',
        '  printf -v "${var}_NS" "%s" "$LENS_DETECT_NS"',
        "}",
        "",
        "lens_state_is_skip() { [[ \"$1\" == 'running' || \"$1\" == 'skipped-existing' ]]; }",
        "lens_state_is_error() { [[ \"$1\" == 'version-mismatch' || \"$1\" == 'version-unknown' || \"$1\" == 'unhealthy' ]]; }",
        "",
        "lens_crd_version_relation() {",
        '  local detected="${1#[vV]}" required="${2#[vV]}"',
        '  if [[ "$detected" == "$required" ]]; then printf "match"; return 0; fi',
        '  if [[ -z "$detected" || -z "$required" ]]; then printf "mismatch"; return 0; fi',
        '  case "$detected" in \'\'|*[!0-9.]*|.*|*.|*..*) printf "mismatch"; return 0 ;; esac',
        '  case "$required" in \'\'|*[!0-9.]*|.*|*.|*..*) printf "mismatch"; return 0 ;; esac',
        '  local IFS="." i=0 max=0 a=0 b=0',
        "  local -a dparts=() rparts=()",
        '  IFS="." read -r -a dparts <<< "$detected"',
        '  IFS="." read -r -a rparts <<< "$required"',
        '  max="${#dparts[@]}"',
        '  if (( ${#rparts[@]} > max )); then max="${#rparts[@]}"; fi',
        "  while (( i < max )); do",
        "    a=0; b=0",
        "    if (( i < ${#dparts[@]} )); then a=$((10#${dparts[$i]})); fi",
        "    if (( i < ${#rparts[@]} )); then b=$((10#${rparts[$i]})); fi",
        '    if (( a < b )); then printf "older"; return 0; fi',
        '    if (( a > b )); then printf "newer"; return 0; fi',
        "    i=$((i + 1))",
        "  done",
        '  printf "match"',
        "}",
        "",
        "lens_workload_label_version() {",
        '  local kind="$1" ns="$2" name="$3"',
        '  kubectl get "$kind" "$name" -n "$ns" -o jsonpath=\'{.metadata.labels.app\\.kubernetes\\.io/version}\' 2>/dev/null || true',
        "}",
        "",
        "lens_workload_image_version() {",
        '  local kind="$1" ns="$2" name="$3" image ref last version=""',
        '  image="$(kubectl get "$kind" "$name" -n "$ns" -o jsonpath=\'{.spec.template.spec.containers[0].image}\' 2>/dev/null || true)"',
        '  ref="${image%%@*}"',
        '  last="${ref##*/}"',
        '  if [[ "$last" == *:* ]]; then version="${last##*:}"; fi',
        "  printf '%s' \"$version\"",
        "}",
        "",
        "lens_workload_version() {",
        '  local kind="$1" ns="$2" name="$3" version=""',
        '  version="$(lens_workload_label_version "$kind" "$ns" "$name")"',
        '  if [[ -z "$version" ]]; then version="$(lens_workload_image_version "$kind" "$ns" "$name")"; fi',
        "  printf '%s' \"$version\"",
        "}",
        "",
        "# Release name|namespace|appVersion for the first matching Helm release.",
        "lens_helm_release_info() {",
        '  local wanted="$1" wanted_ns="$2" releases="" object="" name="" ns="" chart="" version="" name_lower="" chart_lower="" token fallback=""',
        "  command -v helm >/dev/null 2>&1 || return 0",
        '  releases="$(helm list --all-namespaces -o json 2>/dev/null || true)"',
        '  [[ -n "$releases" ]] || return 0',
        "  while IFS= read -r object; do",
        '    [[ -n "$object" ]] || continue',
        '    name="$(printf \'%s\' "$object" | sed -n \'s/.*"name":[[:space:]]*"\\([^"]*\\)".*/\\1/p\')"',
        '    ns="$(printf \'%s\' "$object" | sed -n \'s/.*"namespace":[[:space:]]*"\\([^"]*\\)".*/\\1/p\')"',
        '    chart="$(printf \'%s\' "$object" | sed -n \'s/.*"chart":[[:space:]]*"\\([^"]*\\)".*/\\1/p\')"',
        '    version="$(printf \'%s\' "$object" | sed -n \'s/.*"app_version":[[:space:]]*"\\([^"]*\\)".*/\\1/p\')"',
        '    if [[ -z "$version" ]]; then version="$(printf \'%s\' "$object" | sed -n \'s/.*"appVersion":[[:space:]]*"\\([^"]*\\)".*/\\1/p\')"; fi',
        '    [[ -n "$name" && -n "$ns" ]] || continue',
        "    name_lower=\"$(printf '%s' \"$name\" | tr '[:upper:]' '[:lower:]')\"",
        "    chart_lower=\"$(printf '%s' \"$chart\" | tr '[:upper:]' '[:lower:]')\"",
        "    for token in $wanted; do",
        "      token=\"$(printf '%s' \"$token\" | tr '[:upper:]' '[:lower:]')\"",
        '      if [[ "$name_lower" == "$token" || "$name_lower" == "${token}-chart" || "$chart_lower" == "$token" || "$chart_lower" == "$token"-* ]]; then',
        '        if [[ -z "$wanted_ns" || "$ns" == "$wanted_ns" ]]; then printf \'%s|%s\' "$ns" "$version"; return 0; fi',
        '        if [[ -z "$fallback" ]]; then fallback="$ns|$version"; fi',
        "      fi",
        "    done",
        "  done < <(printf '%s' \"$releases\" | tr -d '\\n' | awk '{gsub(/},[[:space:]]*{/, \"}\\n{\"); print}'; printf '\\n')",
        "  printf '%s' \"$fallback\"",
        "}",
        "",
        "# Namespace of a controller Service matching one of the provider tokens.",
        "lens_control_plane_service_namespace() {",
        '  local wanted="$1" services="" ref candidate candidate_lower token',
        '  [[ -n "$wanted" ]] || { printf ""; return 0; }',
        '  services="$(kubectl get services --all-namespaces -o jsonpath=\'{range .items[*]}{.metadata.namespace}/{.metadata.name}{"\\n"}{end}\' 2>/dev/null || true)"',
        "  while IFS= read -r ref; do",
        '    [[ -n "$ref" ]] || continue',
        '    candidate="${ref##*/}"',
        "    candidate_lower=\"$(printf '%s' \"$candidate\" | tr '[:upper:]' '[:lower:]')\"",
        "    for token in $wanted; do",
        '      if [[ "$candidate_lower" == "$token" || "$candidate_lower" == "${token}-"* || "$candidate_lower" == *"-${token}" ]]; then',
        "        printf '%s' \"${ref%%/*}\"; return 0",
        "      fi",
        "    done",
        '  done <<< "$services"',
        '  printf ""',
        "}",
        "",
        "lens_deploy_ready() {",
        '  local ns="$1" name="$2" ready desired',
        '  ready="$(kubectl get deployment "$name" -n "$ns" -o jsonpath=\'{.status.readyReplicas}\' 2>/dev/null || true)"',
        '  desired="$(kubectl get deployment "$name" -n "$ns" -o jsonpath=\'{.spec.replicas}\' 2>/dev/null || true)"',
        '  desired="${desired:-1}"',
        '  [[ "$ready" =~ ^[0-9]+$ && "$desired" =~ ^[0-9]+$ ]] || ready=0 desired=1',
        '  if [[ -n "$ready" && "$ready" -ge "$desired" ]]; then return 0; fi',
        '  LENS_READY_REASON="deployment $name has ${ready:-0}/${desired} ready replicas"',
        "  return 1",
        "}",
        "",
        "lens_ds_ready() {",
        '  local ns="$1" name="$2" ready desired',
        '  ready="$(kubectl get daemonset "$name" -n "$ns" -o jsonpath=\'{.status.numberReady}\' 2>/dev/null || true)"',
        '  desired="$(kubectl get daemonset "$name" -n "$ns" -o jsonpath=\'{.status.desiredNumberScheduled}\' 2>/dev/null || true)"',
        '  [[ "$ready" =~ ^[0-9]+$ && "$desired" =~ ^[0-9]+$ ]] || ready=0 desired=0',
        '  if [[ -n "$ready" && -n "$desired" && "$ready" -ge "$desired" && "$desired" -gt 0 ]]; then return 0; fi',
        '  LENS_READY_REASON="daemonset $name has ${ready:-0}/${desired:-0} ready nodes"',
        "  return 1",
        "}",
        "",
    ]
    for spec in specs:
        lines.extend(_render_detection_function(spec, cluster_id=cluster_id))
    lines.extend(
        [
            "lens_detect_component() {",
            '  case "$1" in',
            *[f'    "{spec.key}") {_bash_function_name(spec.key)} ;;' for spec in specs],
            "    *) return 1 ;;",
            "  esac",
            "}",
            "",
            "lens_component_skip() {",
            '  lens_detect_component "$1" || return 1',
            '  lens_state_is_skip "$LENS_DETECT_STATE"',
            "}",
            "",
            "lens_component_fail() {",
            '  lens_detect_component "$1" || return 1',
            '  lens_state_is_error "$LENS_DETECT_STATE"',
            "}",
            "",
            "# --- end component detection ---",
            "",
        ]
    )
    return lines
