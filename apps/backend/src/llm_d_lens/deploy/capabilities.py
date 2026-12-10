"""Stable deployment provider capabilities shared by Configuration and Evaluate."""

from __future__ import annotations

import asyncio
import base64
import hashlib
import json
import logging
import os
import re
import shlex
import threading
import time
from collections import Counter
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from typing import Any

import yaml
from pydantic import AliasChoices, BaseModel, ConfigDict, Field

from llm_d_lens.infrastructure import yaml_dumps, yaml_dumps_all
from llm_d_lens.infrastructure.kubernetes import scoped_runner
from llm_d_lens.infrastructure.process import CommandResult

logger = logging.getLogger(__name__)

#: Verification waits this long for a just-created satellite PVC to bind.
SATELLITE_BIND_WAIT_SECONDS = 20.0
#: Delay between satellite PVC binding checks while verifying a bootstrap.
SATELLITE_BIND_POLL_SECONDS = 1.0


def shared_prefix_routing_workload(*, full: bool = False) -> dict:
    """Fresh routing-comparison workload; provider goals and baselines stay local."""
    return {
        "num_groups": 150 if full else 4,
        "num_prompts_per_group": 5,
        "system_prompt_len": 6000 if full else 512,
        "question_len": 1200 if full else 128,
        "output_len": 1000 if full else 64,
        "enable_multi_turn_chat": False,
        "interval": 0,
        "stages": [{"rate": rate, "duration": 60 if full else 20} for rate in ((3, 10) if full else (0.4, 0.8))],
    }


# This flag declares whether a provider exposes a second endpoint on the same warmed pods
# for a routing-bypassing Kubernetes Service comparison. Evaluate consumes this registry;
# adding a provider capability must not require provider-name checks in the router or UI.
_PROVIDER_CAPABILITIES = {
    "optimized-baseline": {
        "label": "Optimized baseline",
        "variants": [],
        "supports_pd": False,
        "supports_kubernetes_service_baseline": True,
        "evaluation": {
            "required_baselines": ["kubernetes-service", "load-only", "affinity-only"],
            "experiment_variable": "routing policy",
            "default_goal": "quick-check",
            "goals": [
                {
                    "id": "quick-check",
                    "label": "Lightweight routing check",
                    "recommended": True,
                    "description": "Small shared-prefix workload for initial validation, not a capacity measurement.",
                    "scenarios": [
                        {
                            "id": "quick-prefix",
                            "name": "Lightweight shared-prefix check",
                            "benchmark": {"shared_prefix": shared_prefix_routing_workload()},
                        }
                    ],
                },
                {
                    "id": "full-evaluation",
                    "label": "Full routing evaluation",
                    "recommended": False,
                    "description": (
                        "Kubernetes RR, load-only, affinity-only, and full routing arms under a shared-prefix "
                        "saturation sweep."
                    ),
                    "scenarios": [
                        {
                            "id": "shared-prefix",
                            "name": "Shared-prefix routing performance",
                            "description": (
                                "Increase request rate for repeated long prompts and measure throughput, TTFT, and "
                                "prefix locality against the selected references."
                            ),
                            "benchmark": {"shared_prefix": shared_prefix_routing_workload(full=True)},
                        },
                    ],
                },
                {
                    "id": "guide-reproduction",
                    "label": "Guide reproduction",
                    "description": (
                        "Run the shared-prefix workload across RR, load-only, affinity-only, and full optimized "
                        "routing."
                    ),
                    "scenario_ids": ["shared-prefix"],
                },
            ],
            "comparison_arms": ["kubernetes-service", "load-only", "affinity-only", "optimized-baseline"],
            "evidence": ["Prefix locality", "Per-endpoint token load", "Queue growth", "TTFT and SLO capacity"],
            "validation": [
                "Expected EPP plugins",
                "Endpoint discovery",
                "Prefill calibration",
                "Router and model metrics",
            ],
            "recommended_workload": {"kind": "shared-prefix", "shared_prefix": shared_prefix_routing_workload()},
            "full_workload": {"kind": "shared-prefix", "shared_prefix": shared_prefix_routing_workload(full=True)},
        },
    },
    "pd-disaggregation": {
        "label": "Prefill/decode disaggregation",
        "variants": [],
        "supports_pd": True,
        "supports_kubernetes_service_baseline": False,
        "evaluation": {
            "required_baselines": ["direct-vllm"],
            "experiment_variable": "serving topology",
            "default_goal": "full-evaluation",
            "goals": [
                {
                    "id": "full-evaluation",
                    "label": "Full P/D evaluation",
                    "recommended": True,
                    "description": (
                        "Resource-parity aggregate control plus long-input, negative-control, and geometry workloads."
                    ),
                    "scenarios": [
                        {
                            "id": "long-input",
                            "name": "P/D long-prompt performance",
                            "description": (
                                "Run long-input requests at increasing concurrency to measure the TTFT and throughput "
                                "benefit of separating prefill and decode."
                            ),
                            "benchmark": {
                                "matrix": [{"isl": 5000, "osl": 250}],
                                "concurrency_stages": [
                                    {"concurrency": 1, "num_requests": 16},
                                    {"concurrency": 8, "num_requests": 32},
                                ],
                            },
                        },
                    ],
                },
                {
                    "id": "guide-reproduction",
                    "label": "Guide reproduction",
                    "description": "Run the reference long-input workload and aggregate control.",
                    "scenario_ids": ["long-input"],
                },
                {
                    "id": "capacity",
                    "label": "Capacity / SLO",
                    "description": "Focus on the long-input load sweep and stable serving boundary.",
                    "scenario_ids": ["long-input"],
                },
            ],
            "comparison_arms": ["aggregated", "selected-pd-topologies"],
            "evidence": ["P/D routing decisions", "KV handoff", "Prefill and Decode pressure", "TTFT/ITL trade-off"],
            "validation": [
                "Prefill role discovery",
                "Decode role discovery",
                "KV transfer path",
                "Phase-separated metrics",
            ],
            "recommended_workload": {
                "kind": "matrix",
                "matrix": [
                    {"isl": 1024, "osl": 128},
                    {"isl": 8192, "osl": 128},
                    {"isl": 16384, "osl": 128},
                ],
                "concurrency_stages": [
                    {"concurrency": 1, "num_requests": 16},
                    {"concurrency": 8, "num_requests": 32},
                ],
            },
        },
    },
    "tiered-prefix-cache": {
        "label": "Tiered prefix cache",
        "variants": [],
        "variant_description": (
            "Each selected deployment overlay becomes an independent configuration and is "
            "evaluated with the same workload."
        ),
        "supports_pd": False,
        "supports_kubernetes_service_baseline": False,
        "evaluation": {
            "required_baselines": ["direct-vllm"],
            "experiment_variable": "cache-tier",
            "default_goal": "full-evaluation",
            "goals": [
                {
                    "id": "full-evaluation",
                    "label": "Full tiered-cache evaluation",
                    "recommended": True,
                    "description": "Compare HBM-only and tiered candidates under cache pressure.",
                }
            ],
            "comparison_arms": ["hbm-only", "selected-cache-tier"],
            "evidence": ["Working-set pressure", "Cache hit/offload", "Queue growth", "TTFT and capacity"],
            "validation": ["HBM cache", "Offload activity", "Metrics availability", "Baseline parity"],
            "recommended_workload": {
                "kind": "shared-prefix",
                "shared_prefix": {
                    "num_groups": 15,
                    "num_prompts_per_group": 5,
                    "system_prompt_len": 4000,
                    "question_len": 256,
                    "output_len": 256,
                    "enable_multi_turn_chat": False,
                    "interval": 60,
                    "stages": [
                        {"rate": 1.0, "duration": 60},
                        {"rate": 1.5, "duration": 60},
                    ],
                },
            },
        },
    },
    "precise-prefix-cache-routing": {
        "label": "Precise prefix-cache routing",
        "variants": [],
        "supports_pd": False,
        "supports_kubernetes_service_baseline": True,
        "evaluation": {
            "required_baselines": ["kubernetes-service", "optimized-baseline"],
            "experiment_variable": "routing-policy",
            "default_goal": "quick-check",
            "goals": [
                {
                    "id": "quick-check",
                    "label": "Lightweight routing check",
                    "recommended": True,
                    "description": "Small shared-prefix workload for initial validation, not a capacity measurement.",
                    "scenarios": [
                        {
                            "id": "quick-prefix",
                            "name": "Lightweight shared-prefix check",
                            "benchmark": {"shared_prefix": shared_prefix_routing_workload()},
                        }
                    ],
                },
                {
                    "id": "full-evaluation",
                    "label": "Full precise-routing evaluation",
                    "recommended": False,
                    "description": ("RR, approximate, and precise routing under reuse, load, and a low-reuse control."),
                    "scenarios": [
                        {
                            "id": "shared-prefix",
                            "name": "Precise prefix-routing performance",
                            "description": (
                                "Increase request rate for repeated long prompts and compare precise KV-aware routing "
                                "with Kubernetes round-robin."
                            ),
                            "benchmark": {"shared_prefix": shared_prefix_routing_workload(full=True)},
                        },
                    ],
                },
                {
                    "id": "guide-reproduction",
                    "label": "Guide reproduction",
                    "description": "Compare Kubernetes RR with precise routing on the guide workload.",
                    "scenario_ids": ["shared-prefix"],
                },
                {
                    "id": "precise-value",
                    "label": "Precise value isolation",
                    "description": "Compare approximate and precise prefix knowledge with the same serving shape.",
                    "scenario_ids": ["shared-prefix"],
                },
            ],
            "comparison_arms": ["kubernetes-service", "optimized-baseline", "precise-prefix-cache-routing"],
            "evidence": [
                "KV-event/index health",
                "Cached prompt fraction",
                "Recomputed prompt tokens",
                "Warm-route locality",
            ],
            "validation": [
                "Model/tokenizer identity",
                "Block-size alignment",
                "KV publishers/subscribers",
                "Index lookup activity",
            ],
            "recommended_workload": {"kind": "shared-prefix", "shared_prefix": shared_prefix_routing_workload()},
            "full_workload": {"kind": "shared-prefix", "shared_prefix": shared_prefix_routing_workload(full=True)},
        },
    },
}


def _supported_accelerators() -> list[str]:
    """Upstream guide variants the deploy providers can render.

    Derived from the registered hardware profiles (``upstream_variant``: xpu,
    gpu, ...) so a new vendor does not need this list edited.
    """
    try:
        from llm_d_lens.hardware.registry import all_profiles

        variants = {profile.upstream_variant for profile in all_profiles() if profile.upstream_variant}
    except Exception:  # pragma: no cover - capabilities must not fail on discovery errors
        variants = set()
    return sorted(variants)


def _hardware_variants(metadata: dict) -> dict:
    """Guide entry points are discovered from the selected source checkout."""
    from copy import deepcopy

    result = deepcopy(metadata)
    result["variants"] = []
    result.pop("variant_labels", None)
    result.get("evaluation", {}).pop("unavailable_variants", None)
    result.get("evaluation", {}).pop("default_variant", None)
    return result


def deployment_capabilities() -> list[dict]:
    return [
        {
            "id": provider,
            "supported": True,
            "accelerators": _supported_accelerators(),
            **_hardware_variants(metadata),
        }
        for provider, metadata in _PROVIDER_CAPABILITIES.items()
    ]


def provider_capability(provider: str) -> dict | None:
    capability = _PROVIDER_CAPABILITIES.get(provider)
    return (
        None
        if capability is None
        else {
            "id": provider,
            "supported": True,
            "accelerators": _supported_accelerators(),
            **_hardware_variants(capability),
        }
    )


def provider_supports(provider: str, capability: str) -> bool:
    """Return a boolean capability without exposing the mutable registry entry."""
    return bool(_PROVIDER_CAPABILITIES.get(provider, {}).get(capability, False))


# ---------------------------------------------------------------------------
# Per-namespace SSAR preflight, subject detection & Orchestration Administrator Bootstrap Script
# ---------------------------------------------------------------------------

BOOTSTRAP_MARKER_NAME = "lens-deployment-bootstrap"
#: Version of the namespace-level bootstrap contract. Bump it when the marker's
#: structural guarantees change; older markers then ask for a re-run instead of
#: being silently trusted.
BOOTSTRAP_CONTRACT_VERSION = "2"


def pool_bootstrap_digest(namespace: str) -> str:
    """Stable, pool-level digest: namespace + contract version, never the cluster or deployment."""
    payload = {"contract": BOOTSTRAP_CONTRACT_VERSION, "namespace": namespace}
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()


DEPLOY_ROLE_NAME = "lens-deployment-operator"

#: Objects cluster-wide controllers inject into every namespace. Their presence
#: never makes a namespace "in use".
BASELINE_OBJECTS_ENV = "LENS_DEPLOY_NAMESPACE_BASELINE_OBJECTS"
BASELINE_CONFIGMAP_NAMES = frozenset(
    {
        "kube-root-ca.crt",  # kube-controller-manager RootCAConfigMap
        "openshift-service-ca.crt",  # OpenShift service CA operator
        "istio-ca-root-cert",  # Istio mesh CA distribution
        "istio-ca-crl",
        BOOTSTRAP_MARKER_NAME,  # Lens' own bootstrap marker
    }
)
BASELINE_SERVICE_ACCOUNT_NAMES = frozenset({"default", "builder", "deployer"})
_BASELINE_SECRET_NAME_RE = re.compile(r"^(?:default|builder|deployer)-(?:token|dockercfg)-")


def baseline_object_entries() -> frozenset[tuple[str, str]]:
    """Administrator-provided ``kind/name`` baseline entries from the environment."""
    entries: set[tuple[str, str]] = set()
    raw = os.environ.get(BASELINE_OBJECTS_ENV, "")
    for part in raw.split(","):
        kind, separator, name = part.strip().partition("/")
        kind = kind.strip().lower()
        name = name.strip()
        if separator and kind and name:
            entries.add((kind, name))
    return frozenset(entries)


def is_cluster_baseline_object(item: Mapping[str, Any]) -> bool:
    """Whether ``item`` is auto-created by Kubernetes, OpenShift, Istio, or Lens.

    ``LENS_DEPLOY_NAMESPACE_BASELINE_OBJECTS`` extends this with comma-separated
    ``kind/name`` entries for other mesh/policy controllers.
    """
    kind = str(item.get("kind") or "")
    metadata = item.get("metadata") or {}
    name = str(metadata.get("name") or "")
    if (kind.lower(), name) in baseline_object_entries():
        return True
    if kind == "ConfigMap":
        return name in BASELINE_CONFIGMAP_NAMES
    if kind == "ServiceAccount":
        return name in BASELINE_SERVICE_ACCOUNT_NAMES
    if kind == "Secret":
        item_type = str(item.get("type") or "")
        annotations = metadata.get("annotations") or {}
        service_account = str(annotations.get("kubernetes.io/service-account.name") or "")
        if item_type == "kubernetes.io/service-account-token":
            return service_account in BASELINE_SERVICE_ACCOUNT_NAMES or bool(_BASELINE_SECRET_NAME_RE.match(name))
        if "dockercfg" in item_type:
            return service_account in BASELINE_SERVICE_ACCOUNT_NAMES or bool(_BASELINE_SECRET_NAME_RE.match(name))
    return False


PROTECTED_NAMESPACES = frozenset(
    {
        "default",
        "kube-system",
        "kube-public",
        "kube-node-lease",
        "istio-system",
        "envoy-gateway-system",
        "envoy-ai-gateway-system",
        "agentgateway-system",
        "lens-edit",
        "llm-d-monitoring",
        "llm-d-bench-storage",
    }
)

_SSAR_CHUNK_SIZE = 50
_SSAR_TIMEOUT_SECONDS = 30.0
_DNS1123_LABEL_RE = re.compile(r"^[a-z0-9]([-a-z0-9]{0,61}[a-z0-9])?$")
_SUBJECT_NAME_RE = re.compile(r"^[A-Za-z0-9._:@/+=-]{1,253}$")
_K8S_LABEL_SEGMENT_RE = re.compile(r"^[A-Za-z0-9]([A-Za-z0-9._-]{0,61}[A-Za-z0-9])?$")
_K8S_LABEL_PREFIX_RE = re.compile(r"^[a-z0-9]([-a-z0-9.]*[a-z0-9])?$")
_DIGEST_RE = re.compile(r"^[0-9a-f]{64}$")
_SA_PREFIX = "system:serviceaccount:"
_REDACT_BEARER_RE = re.compile(r"(?i)bearer\s+\S+")
_REDACT_KEY_VALUE_RE = re.compile(r"(?i)(token|password|secret|authorization|client-key-data)\s*[:=]\s*\S+")
_REDACT_KUBECONFIG_FLAG_RE = re.compile(r"--kubeconfig(?:=|\s+)\S+")
_REDACT_KUBECONFIG_PATH_RE = re.compile(r"(?:/[^\s'\":]+)+\.kubeconfig\b")


def redact_kubectl_error(text: str) -> str:
    """Strip kubeconfig paths, flags, tokens, and bearer credentials from kubectl diagnostics."""
    try:
        from llm_d_lens.deploy import slice_capacity as _slice_capacity
    except Exception:
        _slice_capacity = None
    delegate = getattr(_slice_capacity, "redact_kubectl_error", None) if _slice_capacity is not None else None
    cleaned = str(delegate(text)) if callable(delegate) else (text or "")
    cleaned = _REDACT_BEARER_RE.sub("Bearer <redacted>", cleaned)
    cleaned = _REDACT_KEY_VALUE_RE.sub(r"\1=<redacted>", cleaned)
    cleaned = _REDACT_KUBECONFIG_FLAG_RE.sub("--kubeconfig=<redacted>", cleaned)
    return _REDACT_KUBECONFIG_PATH_RE.sub("<kubeconfig>", cleaned)


_DEFAULT_EPP_SERVICE_ACCOUNTS: dict[str, tuple[str, ...]] = {
    "optimized-baseline": ("optimized-baseline-epp",),
    "pd-disaggregation": ("pd-disaggregation-epp",),
    "precise-prefix-cache-routing": ("precise-prefix-cache-routing-epp",),
    "tiered-prefix-cache": ("tiered-prefix-cache-epp",),
}

_VERIFIED_BINDING_TTL_SECONDS = 3600.0
_VERIFIED_BINDINGS_LOCK = threading.Lock()
_VERIFIED_NAMESPACES: dict[tuple[str, str, str, str], tuple[str, float]] = {}


class DeploymentCapabilityValidationError(ValueError):
    """Raised when deployment permission preflight inputs fail validation."""

    def __init__(self, message: str, *, code: str = "invalid_deployment_request", status_code: int = 422) -> None:
        super().__init__(message)
        self.code = code
        self.status_code = status_code


class DeploymentClusterAuthError(ValueError):
    """Raised when the cluster kubeconfig fails authentication (401)."""

    code = "kubeconfig_unauthorized"
    status_code = 401


class DeploymentCapabilityUnavailableError(RuntimeError):
    """Raised when SSAR or cluster discovery cannot answer."""

    code = "deployment_preflight_unavailable"
    status_code = 503


class DeploymentAdminSetupRequiredError(Exception):
    """Raised when deployment requires Orchestration administrator namespace bootstrap."""

    code = "deployment_admin_setup_required"
    status_code = 403

    def __init__(self, report: dict[str, Any], message: str | None = None) -> None:
        self.report = dict(report)
        namespace = self.report.get("namespace")
        namespaces = self.report.get("namespaces")
        if isinstance(namespaces, list) and len(namespaces) > 1:
            default_message = (
                f"Deployment namespaces ({len(namespaces)}: {', '.join(str(ns) for ns in namespaces)}) "
                "require Orchestration administrator bootstrap."
            )
        elif namespace:
            default_message = f"Deployment namespace {namespace} requires Orchestration administrator bootstrap."
        else:
            default_message = "Deployment requires Orchestration administrator bootstrap."
        super().__init__(message or default_message)

    def to_response_payload(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            **self.report,
            "code": self.code,
            "detail": str(self),
        }
        targets = self.report.get("targets")
        if isinstance(targets, list) and targets:
            if "namespaces" not in payload:
                payload["namespaces"] = [
                    str(item["namespace"]) for item in targets if isinstance(item, Mapping) and item.get("namespace")
                ]
            if "target_namespaces" not in payload:
                payload["target_namespaces"] = {
                    str(item["key"]): str(item["namespace"])
                    for item in targets
                    if isinstance(item, Mapping) and item.get("key") and item.get("namespace")
                }
        return payload


class DeploymentPermissionTarget(BaseModel):
    """Per-target permission check / bootstrap / verification specification."""

    model_config = ConfigDict(populate_by_name=True, extra="ignore")

    key: str
    namespace: str | None = None
    deployment_name: str | None = Field(
        default=None, validation_alias=AliasChoices("deployment_name", "deploymentName")
    )
    provider_ref: str | None = Field(default=None, validation_alias=AliasChoices("provider_ref", "providerRef"))
    prepared_plan_id: str | None = Field(
        default=None, validation_alias=AliasChoices("prepared_plan_id", "preparedPlanId")
    )
    prepared_request_id: str | None = Field(
        default=None, validation_alias=AliasChoices("prepared_request_id", "preparedRequestId")
    )
    uses_storage: bool = Field(default=False, validation_alias=AliasChoices("uses_storage", "usesStorage"))
    storage_volume_id: str | None = Field(
        default=None, validation_alias=AliasChoices("storage_volume_id", "storageVolumeId")
    )
    uses_lws: bool = Field(default=False, validation_alias=AliasChoices("uses_lws", "usesLws"))
    uses_router: bool = Field(default=True, validation_alias=AliasChoices("uses_router", "usesRouter"))
    epp_service_accounts: list[str] = Field(
        default_factory=list,
        validation_alias=AliasChoices("epp_service_accounts", "eppServiceAccounts"),
    )
    manifest: str | None = None
    namespace_labels: dict[str, Any] | None = Field(
        default=None,
        validation_alias=AliasChoices("namespace_labels", "namespaceLabels"),
    )
    expected_digest: str | None = Field(
        default=None,
        validation_alias=AliasChoices("expected_digest", "expectedDigest", "bootstrap_digest", "bootstrapDigest"),
    )


class DeploymentPermissionCheckRequest(BaseModel):
    """Input payload for deployment permission preflight and bootstrap script rendering."""

    model_config = ConfigDict(populate_by_name=True, extra="ignore")

    cluster_id: str = Field(min_length=1, validation_alias=AliasChoices("cluster_id", "clusterId"))
    namespace: str | None = None
    deployment_name: str | None = Field(
        default=None, validation_alias=AliasChoices("deployment_name", "deploymentName")
    )
    provider_ref: str | None = Field(default=None, validation_alias=AliasChoices("provider_ref", "providerRef"))
    agentic_deployment_run_id: str | None = Field(
        default=None,
        validation_alias=AliasChoices("agentic_deployment_run_id", "agenticDeploymentRunId", "agentic_run_id"),
    )
    prepared_plan_id: str | None = Field(
        default=None, validation_alias=AliasChoices("prepared_plan_id", "preparedPlanId")
    )
    prepared_request_id: str | None = Field(
        default=None, validation_alias=AliasChoices("prepared_request_id", "preparedRequestId")
    )
    uses_storage: bool = Field(default=False, validation_alias=AliasChoices("uses_storage", "usesStorage"))
    storage_volume_id: str | None = Field(
        default=None, validation_alias=AliasChoices("storage_volume_id", "storageVolumeId")
    )
    uses_lws: bool = Field(default=False, validation_alias=AliasChoices("uses_lws", "usesLws"))
    uses_router: bool = Field(default=True, validation_alias=AliasChoices("uses_router", "usesRouter"))
    epp_service_accounts: list[str] = Field(
        default_factory=list,
        validation_alias=AliasChoices("epp_service_accounts", "eppServiceAccounts"),
    )
    subject_override: dict[str, Any] | None = Field(
        default=None,
        validation_alias=AliasChoices("subject_override", "subjectOverride"),
    )
    manifest: str | None = None
    namespace_labels: dict[str, Any] | None = Field(
        default=None,
        validation_alias=AliasChoices("namespace_labels", "namespaceLabels"),
    )
    targets: list[DeploymentPermissionTarget] | None = Field(default=None, max_length=256)


class DeploymentBootstrapVerifyRequest(DeploymentPermissionCheckRequest):
    """Input payload for verifying an Orchestration administrator namespace bootstrap."""

    expected_digest: str | None = Field(
        default=None,
        validation_alias=AliasChoices("expected_digest", "expectedDigest", "bootstrap_digest", "bootstrapDigest"),
    )


def _single_line_text(value: Any, field: str, *, code: str = "invalid_deployment_request") -> str:
    if not isinstance(value, str) or not value.strip() or any(ch in value for ch in ("\r", "\n", "\x00")):
        raise DeploymentCapabilityValidationError(f"{field} must be a non-empty single-line string", code=code)
    return value.strip()


def _namespace_prefix() -> str:
    from llm_d_lens.deploy.namespace_pool import POOL_PREFIX

    return POOL_PREFIX


def _protected_namespaces(cluster_id: str | None = None) -> frozenset[str]:
    from llm_d_lens.cluster import registry as cluster_registry
    from llm_d_lens.cluster.remediation import PROTECTED_NAMESPACES as _CLUSTER_PROTECTED_NAMESPACES

    protected = set(PROTECTED_NAMESPACES) | set(_CLUSTER_PROTECTED_NAMESPACES)
    if cluster_id:
        clean_id = cluster_id.strip()
        if clean_id:
            protected.add(f"llm-d-bench-storage-{clean_id}")
        cluster = cluster_registry.get_cluster(cluster_id)
        if cluster is not None:
            for attr in ("hf_token_secret_namespace", "gateway_namespace"):
                value = getattr(cluster, attr, None)
                if isinstance(value, str) and value.strip():
                    protected.add(value.strip())
        try:
            kubeconfig_ns = cluster_registry.cluster_kubeconfig_namespace(cluster_id)
        except Exception:
            kubeconfig_ns = None
        if isinstance(kubeconfig_ns, str) and kubeconfig_ns.strip():
            protected.add(kubeconfig_ns.strip())
        try:
            from llm_d_lens.storage.store import default_store

            for volume in default_store().list():
                if getattr(volume, "cluster_id", None) != cluster_id:
                    continue
                for spec_attr in ("local_disk", "nfs", "dynamic_pvc"):
                    spec = getattr(volume, spec_attr, None)
                    spec_ns = getattr(spec, "namespace", None) if spec is not None else None
                    if isinstance(spec_ns, str) and spec_ns.strip():
                        protected.add(spec_ns.strip())
        except Exception:
            logger.debug("Skipping storage volume namespace lookup during protected namespace check", exc_info=True)
    return frozenset(protected)


def _execution_leases_namespace(execution, namespace: str, cluster_id: str | None) -> bool:
    """Whether ``execution`` still holds ``namespace`` on ``cluster_id``.

    Pool namespaces (``lens-deploy-NN``) are reused across clusters, so a
    concurrent deployment only blocks this namespace on its own cluster. An
    execution whose cluster is not recorded keeps blocking (fail closed).
    """
    from llm_d_lens.deploy.contracts import DeploymentStatus
    from llm_d_lens.deploy.executions import execution_cluster_id

    if execution.namespace != namespace:
        return False
    if execution.status in {DeploymentStatus.CLEANED, DeploymentStatus.CLEANED_UP}:
        return False
    owner_cluster = execution_cluster_id(execution)
    return not (cluster_id and owner_cluster is not None and owner_cluster != cluster_id)


def _active_execution_namespaces(cluster_id: str | None = None) -> set[str]:
    from llm_d_lens.deploy.executions import _get_store

    store = _get_store()
    return {
        execution.namespace
        for execution in store.list_executions()
        if execution.namespace and _execution_leases_namespace(execution, execution.namespace, cluster_id)
    }


def _ensure_namespace_not_owned(namespace: str, *, cluster_id: str | None = None) -> None:
    from llm_d_lens.deploy.executions import _get_store

    store = _get_store()
    active_owner = next(
        (
            execution
            for execution in store.list_executions()
            if _execution_leases_namespace(execution, namespace, cluster_id)
        ),
        None,
    )
    if active_owner is not None:
        raise DeploymentCapabilityValidationError(
            f"namespace {namespace!r} is already used by an active deployment ({active_owner.execution_id})",
            code="namespace_in_use",
            status_code=409,
        )


def _resolve_target_namespace_for_entry(
    cluster_id: str,
    target: DeploymentPermissionTarget,
    *,
    existing_namespaces: Sequence[str] | set[str] | frozenset[str] = (),
    prefix: str | None = None,
) -> str:
    """Resolve and strictly validate a single target entry's deployment namespace."""
    active_prefix = prefix or _namespace_prefix()
    if target.namespace is not None and any(ch in target.namespace for ch in ("\r", "\n", "\x00")):
        raise DeploymentCapabilityValidationError(
            "namespace must be a non-empty single-line string",
            code="invalid_namespace",
        )
    if target.namespace is not None and target.namespace.strip():
        validated_ns = validate_deployment_namespace(target.namespace, cluster_id=cluster_id, prefix=active_prefix)
        _ensure_namespace_not_owned(validated_ns, cluster_id=cluster_id)
        if validated_ns in existing_namespaces:
            raise DeploymentCapabilityValidationError(
                f"duplicate target namespace {validated_ns!r}",
                code="duplicate_namespace",
                status_code=422,
            )
        return validated_ns

    raise DeploymentCapabilityValidationError(
        f"target {target.key!r} has no deployment namespace; claim a namespace from the deployment pool first",
        code="namespace_required",
    )


def validate_dns1123_label(value: Any, field: str, *, code: str = "invalid_namespace") -> str:
    text = _single_line_text(value, field, code=code)
    if len(text) > 63 or not _DNS1123_LABEL_RE.fullmatch(text):
        raise DeploymentCapabilityValidationError(
            f"{field} must be a valid DNS-1123 label (lowercase alphanumeric and '-', max 63 chars)",
            code=code,
        )
    return text


def validate_deployment_namespace(
    namespace: Any,
    *,
    cluster_id: str | None = None,
    prefix: str | None = None,
) -> str:
    """Validate that a target deployment namespace is DNS-1123 safe, prefixed, and non-protected."""
    text = validate_dns1123_label(namespace, "namespace", code="invalid_namespace")
    if text in _protected_namespaces(cluster_id):
        raise DeploymentCapabilityValidationError(
            f"namespace {text!r} is protected and cannot be used for a deployment",
            code="protected_namespace",
        )
    from llm_d_lens.deploy.namespace_pool import is_pool_namespace

    active_prefix = prefix or _namespace_prefix()
    if not text.startswith(active_prefix) or not is_pool_namespace(text):
        raise DeploymentCapabilityValidationError(
            f"namespace {text!r} must be a deployment pool namespace ({active_prefix}NN)",
            code="invalid_namespace",
        )
    return text


def validate_namespace_labels(labels: Mapping[str, Any] | None) -> dict[str, str]:
    """Validate Kubernetes Namespace metadata labels strictly."""
    if labels is None:
        return {}
    if not isinstance(labels, Mapping):
        raise DeploymentCapabilityValidationError("namespace_labels must be a mapping", code="invalid_labels")
    validated: dict[str, str] = {}
    for raw_key, raw_value in labels.items():
        if not isinstance(raw_key, str) or not isinstance(raw_value, str):
            raise DeploymentCapabilityValidationError(
                "namespace_labels keys and values must be strings", code="invalid_labels"
            )
        if any(ch in raw_key or ch in raw_value for ch in ("\r", "\n", "\x00")):
            raise DeploymentCapabilityValidationError(
                "namespace_labels must not contain control characters", code="invalid_labels"
            )
        key = raw_key.strip()
        value = raw_value.strip()
        if "/" in key:
            prefix_part, name_part = key.split("/", 1)
            if (
                not prefix_part
                or len(prefix_part) > 253
                or not _K8S_LABEL_PREFIX_RE.fullmatch(prefix_part)
                or not name_part
                or len(name_part) > 63
                or not _K8S_LABEL_SEGMENT_RE.fullmatch(name_part)
            ):
                raise DeploymentCapabilityValidationError(
                    f"invalid Kubernetes label key {key!r}", code="invalid_labels"
                )
        elif not key or len(key) > 63 or not _K8S_LABEL_SEGMENT_RE.fullmatch(key):
            raise DeploymentCapabilityValidationError(f"invalid Kubernetes label key {key!r}", code="invalid_labels")
        if len(value) > 63 or (value and not _K8S_LABEL_SEGMENT_RE.fullmatch(value)):
            raise DeploymentCapabilityValidationError(
                f"invalid Kubernetes label value for {key!r}", code="invalid_labels"
            )
        validated[key] = value
    return validated


def _marker_namespace_labels(marker: Mapping[str, Any]) -> dict[str, str]:
    return validate_namespace_labels(json.loads(marker.get("managedNamespaceLabels") or "{}"))


def _namespace_label_patch(previous: Mapping[str, str], desired: Mapping[str, str]) -> dict:
    labels = {**dict.fromkeys(previous.keys() - desired.keys()), **desired}
    return {"metadata": {"labels": labels}} if labels else {}


async def reconcile_pool_labels(runner: Any, namespace: str, labels: Mapping[str, str]) -> None:
    """Keep unrelated namespace labels and record the keys Lens owns for the next tenant."""
    desired = validate_namespace_labels(labels)
    prepared_request = desired.pop("lens.io/prepared-request", None)
    read = await runner.run(
        [
            "kubectl",
            "get",
            "configmap",
            BOOTSTRAP_MARKER_NAME,
            "--namespace",
            namespace,
            "--ignore-not-found=true",
            "-o",
            "json",
        ],
        timeout=30,
    )
    if read.returncode:
        raise DeploymentCapabilityUnavailableError("Could not read the pool namespace label marker")
    marker = json.loads(read.stdout) if read.stdout.strip() else None
    previous = _marker_namespace_labels((marker or {}).get("data") or {})
    if not previous and not desired and not prepared_request:
        return
    if previous == desired and not prepared_request:
        return
    key = _ssar_key("patch", "", "namespaces", name=namespace)
    if not (await _run_ssar_checks([key], runner=runner)).get(key):
        if previous == desired:
            return  # The administrator script recorded this exact set after applying it.
        raise DeploymentCapabilityUnavailableError(
            f"Ask an Orchestration administrator to apply the reviewed namespace labels on {namespace} "
            "and verify the deployment permissions."
        )
    patch = _namespace_label_patch(previous, desired)
    if prepared_request:
        patch.setdefault("metadata", {}).setdefault("labels", {})["lens.io/prepared-request"] = prepared_request
    applied = await runner.run(
        ["kubectl", "patch", "namespace", namespace, "--type=merge", "-p", json.dumps(patch)], timeout=30
    )
    if applied.returncode:
        raise DeploymentCapabilityUnavailableError(f"Could not apply reviewed labels to namespace {namespace}")
    if previous != desired:
        data = {"managedNamespaceLabels": json.dumps(desired, sort_keys=True)}
        if marker is None:
            saved = await runner.run(
                [
                    "kubectl",
                    "create",
                    "configmap",
                    BOOTSTRAP_MARKER_NAME,
                    "--namespace",
                    namespace,
                    f"--from-literal=managedNamespaceLabels={data['managedNamespaceLabels']}",
                ],
                timeout=30,
            )
        else:
            saved = await runner.run(
                [
                    "kubectl",
                    "patch",
                    "configmap",
                    BOOTSTRAP_MARKER_NAME,
                    "--namespace",
                    namespace,
                    "--type=merge",
                    "-p",
                    json.dumps({"data": data}),
                ],
                timeout=30,
            )
        if saved.returncode:
            raise DeploymentCapabilityUnavailableError(f"Could not record reviewed namespace labels on {namespace}")


def validate_subject_override(override: Mapping[str, Any] | None) -> dict[str, str] | None:
    """Validate an explicit RBAC subject override (ServiceAccount, User, or Group)."""
    if override is None:
        return None
    if not isinstance(override, Mapping):
        raise DeploymentCapabilityValidationError("subjectOverride must be an object", code="invalid_subject")
    kind = _single_line_text(override.get("kind"), "subjectOverride.kind", code="invalid_subject")
    if kind not in {"ServiceAccount", "User", "Group"}:
        raise DeploymentCapabilityValidationError(
            "subjectOverride.kind must be ServiceAccount, User, or Group",
            code="invalid_subject",
        )
    raw_name = override.get("name")
    name = _single_line_text(raw_name, "subjectOverride.name", code="invalid_subject")
    if any(ch.isspace() or ch in {"'", '"', "`", "$", "\\"} for ch in name):
        raise DeploymentCapabilityValidationError(
            "subjectOverride.name contains unsupported characters", code="invalid_subject"
        )
    raw_ns = override.get("namespace")
    if kind == "ServiceAccount":
        sa_name = validate_dns1123_label(name, "subjectOverride.name", code="invalid_subject")
        sa_ns = validate_dns1123_label(raw_ns, "subjectOverride.namespace", code="invalid_subject")
        return {
            "kind": "ServiceAccount",
            "name": sa_name,
            "namespace": sa_ns,
            "subject": f"{_SA_PREFIX}{sa_ns}:{sa_name}",
        }
    if raw_ns is not None and str(raw_ns).strip():
        raise DeploymentCapabilityValidationError(
            f"subjectOverride.namespace is only valid for ServiceAccount, not {kind}",
            code="invalid_subject",
        )
    if not _SUBJECT_NAME_RE.fullmatch(name):
        raise DeploymentCapabilityValidationError(
            "subjectOverride.name is not a valid Kubernetes subject", code="invalid_subject"
        )
    return {"kind": kind, "name": name, "namespace": "", "subject": name}


def resolve_target_namespace(request: DeploymentPermissionCheckRequest, *, prefix: str | None = None) -> str:
    """Resolve and strictly validate the target deployment namespace."""
    active_prefix = prefix or _namespace_prefix()
    if request.namespace is not None and request.namespace.strip():
        return validate_deployment_namespace(request.namespace, cluster_id=request.cluster_id, prefix=active_prefix)
    raise DeploymentCapabilityValidationError(
        "a deployment namespace is required; claim a namespace from the deployment pool first",
        code="namespace_required",
    )


def _pod_specs_from_doc(doc: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    specs: list[Mapping[str, Any]] = []
    kind = doc.get("kind")
    spec = doc.get("spec")
    if not isinstance(spec, Mapping):
        return specs
    if kind == "Pod":
        specs.append(spec)
    elif kind in {"Deployment", "StatefulSet", "DaemonSet", "ReplicaSet", "Job"}:
        template = spec.get("template")
        if isinstance(template, Mapping) and isinstance(template.get("spec"), Mapping):
            specs.append(template["spec"])
    elif kind == "LeaderWorkerSet":
        lwt = spec.get("leaderWorkerTemplate")
        if isinstance(lwt, Mapping):
            for key in ("leaderTemplate", "workerTemplate"):
                tpl = lwt.get(key)
                if isinstance(tpl, Mapping) and isinstance(tpl.get("spec"), Mapping):
                    specs.append(tpl["spec"])
    elif kind == "DisaggregatedSet":
        for role in spec.get("roles") or ():
            if not isinstance(role, Mapping):
                continue
            role_spec = role.get("spec")
            if not isinstance(role_spec, Mapping):
                continue
            lwt = role_spec.get("leaderWorkerTemplate")
            if isinstance(lwt, Mapping):
                for key in ("leaderTemplate", "workerTemplate"):
                    tpl = lwt.get(key)
                    if isinstance(tpl, Mapping) and isinstance(tpl.get("spec"), Mapping):
                        specs.append(tpl["spec"])
    return specs


#: Cluster-scoped kinds that a rendered manifest can ask the deploy identity to create.
#: Namespaces and PersistentVolumes are intentionally absent: they already have
#: dedicated admin operations (``deploy.namespace`` / ``deploy.satellite_storage``).
_CLUSTER_SCOPED_MANIFEST_KINDS: dict[str, tuple[str, str]] = {
    "ClusterRole": ("rbac.authorization.k8s.io", "clusterroles"),
    "ClusterRoleBinding": ("rbac.authorization.k8s.io", "clusterrolebindings"),
    "ValidatingWebhookConfiguration": ("admissionregistration.k8s.io", "validatingwebhookconfigurations"),
    "MutatingWebhookConfiguration": ("admissionregistration.k8s.io", "mutatingwebhookconfigurations"),
    "CustomResourceDefinition": ("apiextensions.k8s.io", "customresourcedefinitions"),
    "GatewayClass": ("gateway.networking.k8s.io", "gatewayclasses"),
}

#: Admin operation for cluster-scoped objects in the rendered manifests.
_CLUSTER_RBAC_OPERATION_ID = "deploy.cluster-rbac"


def _flatten_manifest_documents(documents: Sequence[Any]) -> list[Any]:
    flat: list[Any] = []
    for document in documents:
        if isinstance(document, Mapping) and document.get("kind") == "List":
            flat.extend(_flatten_manifest_documents(document.get("items") or ()))
        else:
            flat.append(document)
    return flat


def _cluster_scoped_manifest_objects(manifest: str | None) -> list[dict[str, Any]]:
    """Return deterministic cluster-scoped resources a rendered manifest asks to create."""
    if manifest is None or not manifest.strip():
        return []
    try:
        documents = _flatten_manifest_documents([doc for doc in yaml.safe_load_all(manifest) if doc is not None])
    except yaml.YAMLError as error:
        raise DeploymentCapabilityValidationError(
            f"manifest is not valid YAML: {error}", code="invalid_manifest"
        ) from error
    objects: list[dict[str, Any]] = []
    seen: set[tuple[str, str, str]] = set()
    for document in documents:
        if not isinstance(document, Mapping):
            raise DeploymentCapabilityValidationError(
                "manifest documents must be YAML mappings", code="invalid_manifest"
            )
        kind = str(document.get("kind") or "")
        resource = _CLUSTER_SCOPED_MANIFEST_KINDS.get(kind)
        if resource is None:
            continue
        metadata = document.get("metadata")
        name = metadata.get("name") if isinstance(metadata, Mapping) else None
        if not isinstance(name, str) or not name.strip():
            raise DeploymentCapabilityValidationError(
                f"cluster-scoped manifest resource {kind} requires an explicit metadata.name",
                code="invalid_manifest",
            )
        api_version = str(document.get("apiVersion") or "")
        key = (api_version, kind, name)
        if key in seen:
            continue
        seen.add(key)
        objects.append(
            {
                "apiVersion": api_version,
                "kind": kind,
                "name": name,
                "apiGroup": resource[0],
                "resource": resource[1],
                "manifest": yaml_dumps(document, sort_keys=False),
            }
        )
    return sorted(objects, key=lambda item: (item["kind"], item["name"]))


def _cluster_scoped_objects_digest(objects: Sequence[Mapping[str, Any]]) -> str:
    """Short digest of the cluster-scoped objects a bootstrap marker vouches for."""
    if not objects:
        return ""
    payload = [
        {
            "apiVersion": item.get("apiVersion"),
            "kind": item.get("kind"),
            "name": item.get("name"),
        }
        for item in objects
    ]
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()[:16]


_METRICS_AUTH_ROLE_RULES = {
    ("authentication.k8s.io", "tokenreviews"),
    ("authorization.k8s.io", "subjectaccessreviews"),
}
_METRICS_READER_CLUSTER_ROLE = "llm-d-prism-metrics-reader"
_STABLE_EPP_METRICS_AUTH_ROLE = "llm-d-prism-epp-metrics-auth"
_STABLE_EPP_METRICS_AUTH_BINDING_PREFIX = "llm-d-prism-epp-metrics-auth-"


def _metrics_auth_role_rules(document: Mapping[str, Any]) -> set[tuple[str, str]] | None:
    """Return the grants of an EPP metrics-auth ClusterRole, or None for any other role."""
    if document.get("kind") != "ClusterRole":
        return None
    rules = document.get("rules")
    if not isinstance(rules, list) or not rules:
        return None
    covered: set[tuple[str, str]] = set()
    for rule in rules:
        if not isinstance(rule, Mapping):
            return None
        verbs = rule.get("verbs")
        if verbs == ["create"]:
            api_groups = rule.get("apiGroups")
            resources = rule.get("resources")
            if not isinstance(api_groups, list) or not isinstance(resources, list) or rule.get("resourceNames"):
                return None
            pairs = {(str(group), str(resource)) for group in api_groups for resource in resources}
            if not pairs or not pairs <= _METRICS_AUTH_ROLE_RULES:
                return None
            covered |= pairs
            continue
        if (
            verbs == ["get"]
            and rule.get("nonResourceURLs") == ["/metrics"]
            and not rule.get("apiGroups")
            and not rule.get("resources")
            and not rule.get("resourceNames")
        ):
            covered.add(("/metrics", ""))
            continue
        return None
    return covered


def _metrics_auth_pair(
    objects: Sequence[Mapping[str, Any]], namespace: str
) -> tuple[set[tuple[str, str]], Mapping, Mapping] | None:
    """Return ``(rules, role, binding)`` when the cluster-scoped set is the EPP metrics-auth pair."""
    if len(objects) != 2:
        return None
    roles = [item for item in objects if item.get("kind") == "ClusterRole"]
    bindings = [item for item in objects if item.get("kind") == "ClusterRoleBinding"]
    if len(roles) != 1 or len(bindings) != 1:
        return None
    try:
        role_doc = yaml.safe_load(str(roles[0].get("manifest") or ""))
        binding_doc = yaml.safe_load(str(bindings[0].get("manifest") or ""))
    except yaml.YAMLError:
        return None
    if not isinstance(role_doc, Mapping) or not isinstance(binding_doc, Mapping):
        return None
    rules = _metrics_auth_role_rules(role_doc)
    if not rules:
        return None
    role_name = (role_doc.get("metadata") or {}).get("name")
    role_ref = binding_doc.get("roleRef") or {}
    if role_ref.get("kind") != "ClusterRole" or role_ref.get("name") != role_name:
        return None
    subjects = binding_doc.get("subjects")
    if not isinstance(subjects, list) or not subjects:
        return None
    for subject in subjects:
        if (
            not isinstance(subject, Mapping)
            or subject.get("kind") != "ServiceAccount"
            or not isinstance(subject.get("name"), str)
            or not subject["name"].strip()
            or not isinstance(subject.get("namespace"), str)
            or not subject["namespace"].strip()
        ):
            return None
    return rules, role_doc, binding_doc


def _metrics_auth_covered(
    rules: set[tuple[str, str]],
    *,
    namespace: str,
    epp_service_accounts: Sequence[str],
    epp_coverage: Mapping[str, set[str]] | None,
    marker: Mapping[str, Any],
    metrics_reader_available: bool | None,
) -> bool:
    """Whether existing namespace-wide RBAC already grants the metrics-auth rules."""
    if rules & _METRICS_AUTH_ROLE_RULES:
        if epp_coverage is not None:
            if not epp_bound_in_namespace(epp_coverage, namespace, epp_service_accounts):
                return False
        elif not bootstrap_marker_authorizes(
            marker,
            namespace=namespace,
            epp_service_accounts=epp_service_accounts,
            require_epp=True,
        ):
            return False
    return not (("/metrics", "") in rules and metrics_reader_available is False)


def _canonical_metrics_auth_objects(role_doc: Mapping, binding_doc: Mapping, namespace: str) -> list[dict[str, Any]]:
    """Re-render the metrics-auth pair with names stable per namespace (not deployment)."""
    canonical_role = dict(role_doc)
    canonical_role["metadata"] = {**(role_doc.get("metadata") or {}), "name": _STABLE_EPP_METRICS_AUTH_ROLE}
    binding_name = f"{_STABLE_EPP_METRICS_AUTH_BINDING_PREFIX}{namespace}"
    canonical_binding = dict(binding_doc)
    canonical_binding["metadata"] = {**(binding_doc.get("metadata") or {}), "name": binding_name}
    canonical_binding["roleRef"] = {**(binding_doc.get("roleRef") or {}), "name": _STABLE_EPP_METRICS_AUTH_ROLE}
    subjects: list[dict[str, Any]] = []
    for subject in binding_doc.get("subjects") or ():
        if not isinstance(subject, Mapping):
            continue
        copied = dict(subject)
        if copied.get("kind") == "ServiceAccount":
            copied["namespace"] = namespace
        subjects.append(copied)
    group = f"system:serviceaccounts:{namespace}"
    if not any(item.get("kind") == "Group" and item.get("name") == group for item in subjects):
        subjects.append({"kind": "Group", "apiGroup": "rbac.authorization.k8s.io", "name": group})
    canonical_binding["subjects"] = subjects
    return [
        {
            "apiVersion": canonical_role.get("apiVersion"),
            "kind": "ClusterRole",
            "name": _STABLE_EPP_METRICS_AUTH_ROLE,
            "apiGroup": "rbac.authorization.k8s.io",
            "resource": "clusterroles",
            "manifest": yaml_dumps(canonical_role, sort_keys=False),
        },
        {
            "apiVersion": canonical_binding.get("apiVersion"),
            "kind": "ClusterRoleBinding",
            "name": binding_name,
            "apiGroup": "rbac.authorization.k8s.io",
            "resource": "clusterrolebindings",
            "manifest": yaml_dumps(canonical_binding, sort_keys=False),
        },
    ]


def _resolve_cluster_scoped_objects(
    objects: Sequence[Mapping[str, Any]],
    *,
    namespace: str,
    epp_service_accounts: Sequence[str],
    epp_coverage: Mapping[str, set[str]] | None,
    marker: Mapping[str, Any],
    metrics_reader_available: bool | None,
) -> list[dict[str, Any]]:
    """Drop metrics-auth RBAC already covered by the stable auth-delegator binding, else canonicalize it."""
    pair = _metrics_auth_pair(objects, namespace)
    if pair is None:
        return list(objects)
    rules, role_doc, binding_doc = pair
    if _metrics_auth_covered(
        rules,
        namespace=namespace,
        epp_service_accounts=epp_service_accounts,
        epp_coverage=epp_coverage,
        marker=marker,
        metrics_reader_available=metrics_reader_available,
    ):
        return []
    return _canonical_metrics_auth_objects(role_doc, binding_doc, namespace)


async def _metrics_reader_available(runner: Any, cache: list[bool | None] | None = None) -> bool | None:
    """Whether the shared metrics-reader ClusterRole already grants ``/metrics``."""
    if cache:
        return cache[0]
    try:
        result = await runner.run(
            ["kubectl", "get", "clusterrole", _METRICS_READER_CLUSTER_ROLE, "-o", "json"], timeout=15
        )
    except (FileNotFoundError, TimeoutError, OSError):
        available: bool | None = None
    else:
        available = None
        if isinstance(result, CommandResult) and result.returncode == 0:
            try:
                document = json.loads(result.stdout or "{}")
            except (ValueError, AttributeError):
                document = {}
            rules = document.get("rules") if isinstance(document, Mapping) else None
            if isinstance(rules, list):
                available = any(
                    isinstance(rule, Mapping)
                    and rule.get("verbs") == ["get"]
                    and rule.get("nonResourceURLs") == ["/metrics"]
                    for rule in rules
                )
        elif isinstance(result, CommandResult) and "not found" in (result.stderr or "").lower():
            # A readable cluster proves the shared role is genuinely absent.
            available = False
    if cache is not None:
        cache.append(available)
    return available


def _render_manifest_for_target(manifest: str | None, namespace: str) -> str | None:
    """Bind the source-plan namespace placeholder so preflight matches what the deploy applies."""
    if manifest is None:
        return None
    return manifest.replace("__PRISM_NAMESPACE__", namespace)


def _parse_manifest_hints(manifest: str | None) -> dict[str, Any]:
    """Extract EPP ServiceAccounts, cluster-scoped resources and CRD/storage usage."""
    if manifest is None or not manifest.strip():
        return {
            "epp_service_accounts": [],
            "uses_lws": False,
            "uses_router": False,
            "uses_storage": False,
            "cluster_scoped_objects": [],
        }
    try:
        documents = [doc for doc in yaml.safe_load_all(manifest) if doc is not None]
    except yaml.YAMLError as error:
        raise DeploymentCapabilityValidationError(
            f"manifest is not valid YAML: {error}", code="invalid_manifest"
        ) from error
    epp_sas: list[str] = []
    uses_lws = False
    uses_router = False
    uses_storage = False
    for doc in documents:
        if not isinstance(doc, Mapping):
            raise DeploymentCapabilityValidationError(
                "manifest documents must be YAML mappings", code="invalid_manifest"
            )
        kind = str(doc.get("kind") or "")
        if kind in {"LeaderWorkerSet", "DisaggregatedSet"}:
            uses_lws = True
        if kind in {"InferencePool", "InferenceObjective", "InferenceModelRewrite", "HTTPRoute", "ReferenceGrant"}:
            uses_router = True
        if kind == "PersistentVolumeClaim":
            uses_storage = True
        for pod in _pod_specs_from_doc(doc):
            containers = pod.get("containers") or ()
            if isinstance(containers, list) and any(
                isinstance(container, Mapping) and container.get("name") == "epp" for container in containers
            ):
                uses_router = True
                sa_name = pod.get("serviceAccountName") or pod.get("serviceAccount")
                if isinstance(sa_name, str) and sa_name.strip():
                    epp_sas.append(sa_name.strip())
            for volume in pod.get("volumes") or ():
                if isinstance(volume, Mapping) and isinstance(volume.get("persistentVolumeClaim"), Mapping):
                    uses_storage = True
    return {
        "epp_service_accounts": list(dict.fromkeys(epp_sas)),
        "uses_lws": uses_lws,
        "uses_router": uses_router,
        "uses_storage": uses_storage,
        "cluster_scoped_objects": _cluster_scoped_manifest_objects(manifest),
    }


def _resolve_epp_service_accounts(
    request: DeploymentPermissionCheckRequest | DeploymentPermissionTarget,
    manifest_hints: Mapping[str, Any],
    *,
    uses_router: bool,
) -> list[str]:
    if not uses_router:
        return []
    candidates: list[str] = []
    for item in request.epp_service_accounts:
        candidates.append(validate_dns1123_label(item, "epp_service_accounts[]", code="invalid_subject"))
    for item in manifest_hints.get("epp_service_accounts") or ():
        candidates.append(validate_dns1123_label(item, "manifest EPP serviceAccountName", code="invalid_manifest"))
    if not candidates and request.provider_ref:
        candidates.extend(_DEFAULT_EPP_SERVICE_ACCOUNTS.get(request.provider_ref, ()))
    if not candidates:
        candidates.append("gaie-inference-scheduling-epp")
    return list(dict.fromkeys(candidates))


def _identity_from_username(username: str, *, source: str) -> dict[str, Any]:
    cleaned = username.strip()
    if cleaned.startswith(_SA_PREFIX):
        rest = cleaned[len(_SA_PREFIX) :]
        if ":" in rest:
            sa_ns, sa_name = rest.split(":", 1)
            if _DNS1123_LABEL_RE.fullmatch(sa_ns) and _DNS1123_LABEL_RE.fullmatch(sa_name):
                return {
                    "kind": "ServiceAccount",
                    "name": sa_name,
                    "namespace": sa_ns,
                    "subject": cleaned,
                    "source": source,
                    "overrideRequired": False,
                }
    if cleaned and _SUBJECT_NAME_RE.fullmatch(cleaned):
        return {
            "kind": "User",
            "name": cleaned,
            "namespace": None,
            "subject": cleaned,
            "source": source,
            "overrideRequired": False,
        }
    return {
        "kind": "unknown",
        "name": None,
        "namespace": None,
        "subject": None,
        "source": "none",
        "overrideRequired": True,
    }


def _identity_from_jwt_token(token: str) -> dict[str, Any] | None:
    parts = token.strip().split(".")
    if len(parts) != 3 or not parts[1]:
        return None
    padded = parts[1] + "=" * (-len(parts[1]) % 4)
    try:
        payload = json.loads(base64.urlsafe_b64decode(padded).decode("utf-8"))
    except (ValueError, UnicodeDecodeError):
        return None
    if not isinstance(payload, Mapping):
        return None
    sub = payload.get("sub")
    if isinstance(sub, str) and sub.strip():
        parsed = _identity_from_username(sub, source="kubeconfig")
        if not parsed["overrideRequired"]:
            return parsed
    k8s_claims = payload.get("kubernetes.io/serviceaccount")
    if isinstance(k8s_claims, Mapping):
        sa_ns = k8s_claims.get("namespace")
        sa_name = k8s_claims.get("name")
        if (
            isinstance(sa_ns, str)
            and isinstance(sa_name, str)
            and _DNS1123_LABEL_RE.fullmatch(sa_ns)
            and _DNS1123_LABEL_RE.fullmatch(sa_name)
        ):
            return {
                "kind": "ServiceAccount",
                "name": sa_name,
                "namespace": sa_ns,
                "subject": f"{_SA_PREFIX}{sa_ns}:{sa_name}",
                "source": "kubeconfig",
                "overrideRequired": False,
            }
    ns_claim = payload.get("kubernetes.io/serviceaccount/namespace")
    name_claim = payload.get("kubernetes.io/serviceaccount/service-account.name")
    if (
        isinstance(ns_claim, str)
        and isinstance(name_claim, str)
        and _DNS1123_LABEL_RE.fullmatch(ns_claim)
        and _DNS1123_LABEL_RE.fullmatch(name_claim)
    ):
        return {
            "kind": "ServiceAccount",
            "name": name_claim,
            "namespace": ns_claim,
            "subject": f"{_SA_PREFIX}{ns_claim}:{name_claim}",
            "source": "kubeconfig",
            "overrideRequired": False,
        }
    return None


def _identity_from_kubeconfig(cluster_id: str) -> dict[str, Any] | None:
    from llm_d_lens.cluster import registry as cluster_registry

    raw = cluster_registry.read_kubeconfig(cluster_id)
    if not raw:
        return None
    try:
        parsed = yaml.safe_load(raw)
    except yaml.YAMLError:
        return None
    if not isinstance(parsed, Mapping):
        return None
    current_context = parsed.get("current-context")
    user_ref: str | None = None
    for entry in parsed.get("contexts") or ():
        if isinstance(entry, Mapping) and (not current_context or entry.get("name") == current_context):
            ctx = entry.get("context")
            if isinstance(ctx, Mapping) and isinstance(ctx.get("user"), str):
                user_ref = ctx["user"]
                break
    for entry in parsed.get("users") or ():
        if not isinstance(entry, Mapping):
            continue
        if user_ref and entry.get("name") != user_ref:
            continue
        user_obj = entry.get("user")
        if isinstance(user_obj, Mapping):
            token = user_obj.get("token")
            if isinstance(token, str) and token.strip():
                jwt_identity = _identity_from_jwt_token(token)
                if jwt_identity is not None:
                    return jwt_identity
            username = user_obj.get("username")
            if isinstance(username, str) and username.strip():
                ident = _identity_from_username(username, source="kubeconfig")
                if not ident["overrideRequired"]:
                    return ident
        name = entry.get("name")
        if isinstance(name, str) and name.startswith(_SA_PREFIX):
            ident = _identity_from_username(name, source="kubeconfig")
            if not ident["overrideRequired"]:
                return ident
    return None


async def detect_kubeconfig_identity(
    cluster_id: str,
    subject_override: Mapping[str, Any] | None = None,
    *,
    runner: Any = None,
) -> dict[str, Any]:
    """Auto-detect the Kubernetes subject via SelfSubjectReview -> whoami -> kubeconfig."""
    override = validate_subject_override(subject_override)
    if override is not None:
        return {
            "kind": override["kind"],
            "name": override["name"],
            "namespace": override["namespace"] or None,
            "subject": override["subject"],
            "source": "override",
            "overrideRequired": False,
        }

    active_runner = runner if runner is not None else scoped_runner(cluster_id)
    from llm_d_lens.cluster.service import _is_unauthorized_output

    ssr_body = json.dumps({"apiVersion": "authentication.k8s.io/v1", "kind": "SelfSubjectReview"})
    try:
        ssr = await active_runner.run(["kubectl", "create", "-o", "json", "-f", "-"], input=ssr_body, timeout=15)
    except (FileNotFoundError, TimeoutError, OSError):
        ssr = None
    if isinstance(ssr, CommandResult):
        if _is_unauthorized_output(ssr):
            raise DeploymentClusterAuthError("Kubernetes cluster rejected kubeconfig credentials (401 Unauthorized).")
        if ssr.returncode == 0 and ssr.stdout:
            try:
                payload = json.loads(ssr.stdout)
                username = ((payload.get("status") or {}).get("userInfo") or {}).get("username")
                if isinstance(username, str) and username.strip() and username.strip() != "system:anonymous":
                    ident = _identity_from_username(username, source="self_subject_review")
                    if not ident["overrideRequired"]:
                        return ident
            except (ValueError, AttributeError):
                pass

    try:
        whoami = await active_runner.run(["kubectl", "auth", "whoami", "-o", "json"], timeout=15)
    except (FileNotFoundError, TimeoutError, OSError):
        whoami = None
    if isinstance(whoami, CommandResult):
        if _is_unauthorized_output(whoami):
            raise DeploymentClusterAuthError("Kubernetes cluster rejected kubeconfig credentials (401 Unauthorized).")
        if whoami.returncode == 0 and whoami.stdout:
            try:
                payload = json.loads(whoami.stdout)
                username = ((payload.get("status") or {}).get("userInfo") or {}).get("username")
                if isinstance(username, str) and username.strip() and username.strip() != "system:anonymous":
                    ident = _identity_from_username(username, source="whoami")
                    if not ident["overrideRequired"]:
                        return ident
            except (ValueError, AttributeError):
                pass

    from_kubeconfig = _identity_from_kubeconfig(cluster_id)
    if from_kubeconfig is not None:
        return from_kubeconfig

    return {
        "kind": "unknown",
        "name": None,
        "namespace": None,
        "subject": None,
        "source": "none",
        "overrideRequired": True,
    }


def _ssar_key(
    verb: str, api_group: str, resource: str, namespace: str | None = None, name: str | None = None
) -> tuple[str, ...]:
    return (verb, api_group, resource, namespace or "", name or "")


def _ssar_item(key: tuple[str, ...]) -> dict[str, Any]:
    verb, api_group, resource, namespace, name = key
    attrs: dict[str, Any] = {"verb": verb, "group": api_group, "resource": resource}
    if namespace:
        attrs["namespace"] = namespace
    if name:
        attrs["name"] = name
    return {
        "apiVersion": "authorization.k8s.io/v1",
        "kind": "SelfSubjectAccessReview",
        "spec": {"resourceAttributes": attrs},
    }


def _ssar_key_from_doc(doc: Any) -> tuple[str, ...]:
    if not isinstance(doc, Mapping):
        raise DeploymentCapabilityUnavailableError("SelfSubjectAccessReview response item is not an object")
    attrs = (doc.get("spec") or {}).get("resourceAttributes")
    if not isinstance(attrs, Mapping):
        raise DeploymentCapabilityUnavailableError("SelfSubjectAccessReview response missing resourceAttributes")
    verb = attrs.get("verb")
    resource = attrs.get("resource")
    if not isinstance(verb, str) or not isinstance(resource, str):
        raise DeploymentCapabilityUnavailableError("SelfSubjectAccessReview resourceAttributes incomplete")
    return (
        verb,
        str(attrs.get("group") or ""),
        resource,
        str(attrs.get("namespace") or ""),
        str(attrs.get("name") or ""),
    )


def _parse_ssar_docs(stdout: str) -> list[dict[str, Any]]:
    text = (stdout or "").strip()
    if not text:
        raise DeploymentCapabilityUnavailableError("SelfSubjectAccessReview returned empty output")
    decoder = json.JSONDecoder()
    docs: list[dict[str, Any]] = []
    pos = 0
    while pos < len(text):
        try:
            value, pos = decoder.raw_decode(text, pos)
        except ValueError as error:
            raise DeploymentCapabilityUnavailableError("SelfSubjectAccessReview returned invalid JSON") from error
        if isinstance(value, Mapping) and str(value.get("kind", "")).endswith("List"):
            items = value.get("items")
            if not isinstance(items, list):
                raise DeploymentCapabilityUnavailableError("SelfSubjectAccessReview List missing items")
            docs.extend(dict(item) for item in items if isinstance(item, Mapping))
        elif isinstance(value, Mapping):
            docs.append(dict(value))
        else:
            raise DeploymentCapabilityUnavailableError("SelfSubjectAccessReview returned unexpected JSON")
        while pos < len(text) and text[pos].isspace():
            pos += 1
    return docs


async def _run_ssar_checks(
    keys: Sequence[tuple[str, ...]],
    *,
    runner: Any,
) -> dict[tuple[str, ...], bool]:
    if not keys:
        return {}
    from llm_d_lens.cluster.service import _is_unauthorized_output

    answers: dict[tuple[str, ...], bool] = {}
    unique_keys = list(dict.fromkeys(keys))
    for start in range(0, len(unique_keys), _SSAR_CHUNK_SIZE):
        chunk = unique_keys[start : start + _SSAR_CHUNK_SIZE]
        body = json.dumps({"apiVersion": "v1", "kind": "List", "items": [_ssar_item(k) for k in chunk]})
        try:
            result = await runner.run(
                ["kubectl", "create", "-o", "json", "-f", "-"],
                input=body,
                timeout=_SSAR_TIMEOUT_SECONDS,
            )
        except (FileNotFoundError, TimeoutError, OSError) as error:
            raise DeploymentCapabilityUnavailableError(
                f"SSAR check failed: {redact_kubectl_error(str(error))}"
            ) from error
        if not isinstance(result, CommandResult):
            raise DeploymentCapabilityUnavailableError("SSAR runner returned invalid result")
        if _is_unauthorized_output(result):
            raise DeploymentClusterAuthError("Kubernetes cluster rejected kubeconfig credentials (401 Unauthorized).")
        if result.returncode != 0:
            detail = redact_kubectl_error((result.stderr or result.stdout or "kubectl failed").strip())
            raise DeploymentCapabilityUnavailableError(f"SSAR check failed: {detail[:300]}")
        docs = _parse_ssar_docs(result.stdout or "")
        if len(docs) != len(chunk):
            raise DeploymentCapabilityUnavailableError(
                f"SSAR check returned {len(docs)} answers for {len(chunk)} reviews"
            )
        expected = set(chunk)
        seen: set[tuple[str, ...]] = set()
        for doc in docs:
            key = _ssar_key_from_doc(doc)
            if key in seen or key not in expected:
                raise DeploymentCapabilityUnavailableError("SSAR check returned duplicate or unexpected answer")
            allowed = (doc.get("status") or {}).get("allowed")
            if not isinstance(allowed, bool):
                raise DeploymentCapabilityUnavailableError("SSAR response missing boolean allowed status")
            seen.add(key)
            answers[key] = allowed
        if seen != expected:
            raise DeploymentCapabilityUnavailableError("SSAR response omitted one or more requested checks")
    return answers


async def read_bootstrap_marker(
    cluster_id: str,
    namespace: str,
    *,
    runner: Any = None,
) -> dict[str, Any]:
    """Read ConfigMap/lens-deployment-bootstrap in ``namespace`` cleanly."""
    from llm_d_lens.cluster.service import _is_forbidden_output, _is_unauthorized_output

    try:
        active_runner = runner if runner is not None else scoped_runner(cluster_id)
        result = await active_runner.run(
            [
                "kubectl",
                "get",
                "configmap",
                BOOTSTRAP_MARKER_NAME,
                "--namespace",
                namespace,
                "--ignore-not-found=true",
                "-o",
                "json",
            ],
            timeout=15,
        )
    except (FileNotFoundError, TimeoutError, OSError, ValueError):
        return {
            "namespace": namespace,
            "name": BOOTSTRAP_MARKER_NAME,
            "present": False,
            "status": "missing",
            "verified": False,
        }
    if not isinstance(result, CommandResult):
        return {
            "namespace": namespace,
            "name": BOOTSTRAP_MARKER_NAME,
            "present": False,
            "status": "missing",
            "verified": False,
        }
    if _is_unauthorized_output(result):
        raise DeploymentClusterAuthError("Kubernetes cluster rejected kubeconfig credentials (401 Unauthorized).")
    if result.returncode != 0:
        status = "unconfirmed" if _is_forbidden_output(result) else "missing"
        return {
            "namespace": namespace,
            "name": BOOTSTRAP_MARKER_NAME,
            "present": False,
            "status": status,
            "verified": False,
        }
    text = (result.stdout or "").strip()
    if not text:
        return {
            "namespace": namespace,
            "name": BOOTSTRAP_MARKER_NAME,
            "present": False,
            "status": "missing",
            "verified": False,
        }
    try:
        payload = json.loads(text)
    except ValueError:
        return {
            "namespace": namespace,
            "name": BOOTSTRAP_MARKER_NAME,
            "present": False,
            "status": "missing",
            "verified": False,
        }
    if not isinstance(payload, Mapping):
        return {
            "namespace": namespace,
            "name": BOOTSTRAP_MARKER_NAME,
            "present": False,
            "status": "missing",
            "verified": False,
        }
    data = payload.get("data")
    if not isinstance(data, Mapping):
        data = {}
    marker_cluster = data.get("clusterId")
    marker_namespace = data.get("namespace")
    marker_status = data.get("status") if isinstance(data.get("status"), str) else ""
    bootstrap_digest = data.get("bootstrapDigest") if isinstance(data.get("bootstrapDigest"), str) else None
    bootstrap_contract = data.get("bootstrapContract") if isinstance(data.get("bootstrapContract"), str) else None
    pool_digest = data.get("poolBootstrapDigest") if isinstance(data.get("poolBootstrapDigest"), str) else None
    epp_auth_delegator = data.get("eppAuthDelegator") if isinstance(data.get("eppAuthDelegator"), str) else None
    epp_subject_scope = data.get("eppSubjectScope") if isinstance(data.get("eppSubjectScope"), str) else None
    prepared_request = data.get("preparedRequest") if isinstance(data.get("preparedRequest"), str) else None
    subject_kind = data.get("subjectKind") if isinstance(data.get("subjectKind"), str) else None
    subject_name = data.get("subjectName") if isinstance(data.get("subjectName"), str) else None
    completed_at = data.get("completedAt") if isinstance(data.get("completedAt"), str) else None
    epp_sas = (
        [item for item in data["eppServiceAccounts"].split(",") if item]
        if isinstance(data.get("eppServiceAccounts"), str)
        else []
    )
    cluster_rbac = data.get("clusterRbac") if isinstance(data.get("clusterRbac"), str) else None
    from llm_d_lens.deploy.namespace_pool import is_pool_namespace

    # Pool namespaces are cluster-global and shared by every Lens registration of the same cluster.
    cluster_mismatch = (
        marker_cluster is not None
        and not is_pool_namespace(namespace)
        and (
            not isinstance(marker_cluster, str)
            or (bool(cluster_id) and bool(marker_cluster) and marker_cluster != cluster_id)
        )
    )
    namespace_mismatch = marker_namespace is not None and (
        not isinstance(marker_namespace, str) or (bool(marker_namespace) and marker_namespace != namespace)
    )
    if cluster_mismatch or namespace_mismatch:
        stale_reason = (
            f"The bootstrap marker belongs to namespace {marker_namespace}, not {namespace}."
            if namespace_mismatch
            else f"The bootstrap marker belongs to cluster {marker_cluster}, not {cluster_id}."
        )
        return {
            "namespace": namespace,
            "name": BOOTSTRAP_MARKER_NAME,
            "present": False,
            "status": "stale",
            "verified": False,
            "bootstrapDigest": bootstrap_digest,
            "staleReason": stale_reason,
        }
    present = marker_status == "completed"
    return {
        "namespace": namespace,
        "name": BOOTSTRAP_MARKER_NAME,
        "present": present,
        "status": "completed" if present else (marker_status or "missing"),
        "verified": present,
        "clusterId": marker_cluster if isinstance(marker_cluster, str) else None,
        "bootstrapDigest": bootstrap_digest,
        "bootstrapContract": bootstrap_contract,
        "poolBootstrapDigest": pool_digest,
        "eppAuthDelegator": epp_auth_delegator,
        "clusterRbac": cluster_rbac,
        "managedNamespaceLabels": data.get("managedNamespaceLabels") or "{}",
        "eppSubjectScope": epp_subject_scope,
        "eppServiceAccounts": epp_sas,
        "preparedRequest": prepared_request,
        "subjectKind": subject_kind,
        "subjectName": subject_name,
        "completedAt": completed_at,
    }


async def is_bootstrap_marker_present(cluster_id: str, namespace: str, *, runner: Any = None) -> bool:
    """Return True when ConfigMap/lens-deployment-bootstrap is completed in ``namespace``."""
    marker = await read_bootstrap_marker(cluster_id, namespace, runner=runner)
    return bool(marker.get("present"))


async def _namespace_exists(cluster_id: str, namespace: str, *, runner: Any) -> bool:
    from llm_d_lens.cluster.service import _is_forbidden_output, _is_unauthorized_output

    try:
        res = await runner.run(
            ["kubectl", "get", "namespace", namespace, "--ignore-not-found=true", "-o", "json"],
            timeout=15,
        )
    except (FileNotFoundError, TimeoutError, OSError):
        return False
    if isinstance(res, CommandResult):
        if _is_unauthorized_output(res):
            raise DeploymentClusterAuthError("Kubernetes cluster rejected kubeconfig credentials (401 Unauthorized).")
        if res.returncode == 0:
            return bool((res.stdout or "").strip())
        if _is_forbidden_output(res):
            # Non-Admin may lack cluster-wide get namespace while having namespace-scoped RBAC.
            try:
                sa_res = await runner.run(
                    ["kubectl", "get", "serviceaccounts", "--namespace", namespace, "-o", "name"],
                    timeout=15,
                )
            except (FileNotFoundError, TimeoutError, OSError):
                return False
            if isinstance(sa_res, CommandResult):
                if _is_unauthorized_output(sa_res):
                    raise DeploymentClusterAuthError(
                        "Kubernetes cluster rejected kubeconfig credentials (401 Unauthorized)."
                    )
                if sa_res.returncode == 0:
                    return True
    return False


def _satellite_pvc_binding_pending(status: Mapping[str, Any]) -> bool:
    """Whether a readable, ordinary PVC is still binding (so waiting can help)."""
    if not status.get("pvcExists") or status.get("pvcBound"):
        return False
    if status.get("pvcPhase") not in (None, "Pending"):
        return False
    return not (
        status.get("pvcForbidden")
        or status.get("foreign")
        or status.get("pvNeedsReset")
        or status.get("pvNeedsClaimClear")
        or status.get("pvcNeedsRecreate")
    )


async def _resolve_satellite_storage(
    cluster_id: str,
    storage_volume_id: str | None,
    namespace: str,
    *,
    runner: Any,
    wait_for_bind_seconds: float = 0.0,
    bind_deadline: float | None = None,
) -> dict[str, Any] | None:
    if not storage_volume_id or not storage_volume_id.strip():
        return None
    from llm_d_lens.storage.contracts import StorageVolumeKind
    from llm_d_lens.storage.service import (
        StorageUnauthorizedError,
        _accepted_satellite_owner_ids,
        _pvc_name,
        _satellite_pv_manifest,
        _satellite_pv_name,
        _satellite_pvc_manifest,
        get_ready_volume,
        pvc_namespace,
        satellite_storage_status,
        volume_source_unknown,
    )

    try:
        volume = await get_ready_volume(storage_volume_id.strip(), cluster_id=cluster_id)
    except Exception:
        return None
    if volume.kind not in {StorageVolumeKind.LOCAL_DISK, StorageVolumeKind.NFS}:
        return None
    try:
        status = await satellite_storage_status(
            volume,
            namespace=namespace,
            cluster_id=cluster_id,
            runner=runner,
        )
        if wait_for_bind_seconds > 0 or bind_deadline is not None:
            deadline = bind_deadline if bind_deadline is not None else time.monotonic() + wait_for_bind_seconds
            while _satellite_pvc_binding_pending(status):
                if time.monotonic() >= deadline:
                    break
                await asyncio.sleep(SATELLITE_BIND_POLL_SECONDS)
                status = await satellite_storage_status(
                    volume,
                    namespace=namespace,
                    cluster_id=cluster_id,
                    runner=runner,
                )
    except StorageUnauthorizedError as error:
        raise DeploymentClusterAuthError(
            "Kubernetes cluster rejected kubeconfig credentials (401 Unauthorized)."
        ) from error
    except (FileNotFoundError, TimeoutError, OSError):
        status = {
            "pvName": _satellite_pv_name(volume, namespace=namespace),
            "pvcName": _pvc_name(volume),
            "pvPhase": None,
            "pvcPhase": None,
            "pvcBound": False,
            "pvcExists": False,
            "pvcNeedsRecreate": False,
            "pvNeedsReset": False,
            "pvExists": False,
            "pvNeedsClaimClear": False,
            "pvSpecMatches": True,
            "foreign": False,
            "reason": "Could not inspect the satellite PersistentVolume/PersistentVolumeClaim.",
        }
    reason = status["reason"]
    if status.get("pvcBound"):
        # The PVC already points at the expected satellite volume, so any
        # cluster-scoped PV read failure (common for an edit identity) says
        # nothing about deployment readiness.
        reason = None
    elif _satellite_pvc_binding_pending(status):
        reason = f"Satellite PVC {status['pvcName']} in {namespace} is still binding."
    source_unknown = bool(status.get("sourceUnknown")) or volume_source_unknown(volume)
    return {
        "volumeId": volume.id,
        "acceptedOwnerIds": sorted(_accepted_satellite_owner_ids(volume)),
        "homePvcName": _pvc_name(volume),
        "homePvcNamespace": pvc_namespace(volume),
        "pvcName": status["pvcName"],
        "pvName": status["pvName"],
        "pvcBound": status["pvcBound"],
        "pvcExists": bool(status.get("pvcExists")),
        "pvPhase": status["pvPhase"],
        "pvcPhase": status["pvcPhase"],
        "pvNeedsReset": status["pvNeedsReset"],
        "pvExists": status.get("pvExists", True),
        "pvNeedsClaimClear": status.get("pvNeedsClaimClear", False),
        "pvcNeedsRecreate": status.get("pvcNeedsRecreate", False),
        "pvSpecMatches": status["pvSpecMatches"],
        "foreign": bool(status.get("foreign")),
        "pvcForbidden": bool(status.get("pvcForbidden")),
        "sourceUnknown": source_unknown,
        "reason": reason,
        # No satellite can be rendered without a source; the Storage step asks
        # the user for it before a deployment proceeds.
        "pvManifest": None if source_unknown else _satellite_pv_manifest(volume, namespace=namespace),
        "pvcManifest": None if source_unknown else _satellite_pvc_manifest(volume, namespace=namespace),
    }


async def epp_auth_delegator_coverage(runner: Any) -> dict[str, set[str]] | None:
    """Map namespace -> ServiceAccounts holding ``system:auth-delegator`` ("*" = all of them).

    Any ClusterRoleBinding counts, including one an administrator created by
    hand. Returns None when ClusterRoleBindings cannot be listed.
    """
    from llm_d_lens.cluster.service import _is_unauthorized_output
    from llm_d_lens.monitoring.deployment.service import AUTH_DELEGATOR_ROLE

    try:
        result = await runner.run(["kubectl", "get", "clusterrolebindings", "-o", "json"], timeout=30)
    except (FileNotFoundError, TimeoutError, OSError):
        return None
    if not isinstance(result, CommandResult):
        return None
    if _is_unauthorized_output(result):
        raise DeploymentClusterAuthError("Kubernetes cluster rejected kubeconfig credentials (401 Unauthorized).")
    if result.returncode != 0:
        return None
    try:
        items = json.loads(result.stdout or "{}").get("items") or []
    except (ValueError, AttributeError):
        return None
    coverage: dict[str, set[str]] = {}
    for item in items:
        if not isinstance(item, Mapping):
            continue
        role_ref = item.get("roleRef") or {}
        if role_ref.get("kind") != "ClusterRole" or role_ref.get("name") != AUTH_DELEGATOR_ROLE:
            continue
        for subject in item.get("subjects") or ():
            if not isinstance(subject, Mapping):
                continue
            kind, name = subject.get("kind"), str(subject.get("name") or "")
            if kind == "Group" and name == "system:serviceaccounts":
                coverage[""] = {"*"}
            elif kind == "Group" and name.startswith("system:serviceaccounts:"):
                coverage.setdefault(name.removeprefix("system:serviceaccounts:"), set()).add("*")
            elif kind == "ServiceAccount" and subject.get("namespace"):
                coverage.setdefault(str(subject["namespace"]), set()).add(name)
    return coverage


def epp_bound_in_namespace(
    coverage: Mapping[str, set[str]] | None, namespace: str, service_accounts: Sequence[str]
) -> bool:
    if not coverage:
        return False
    granted = coverage.get(namespace, set()) | coverage.get("", set())
    return "*" in granted or bool(service_accounts) and set(service_accounts) <= granted


def _marker_epp_service_accounts(marker: Mapping[str, Any]) -> list[str]:
    raw = marker.get("eppServiceAccounts")
    if isinstance(raw, str):
        return [item.strip() for item in raw.split(",") if item.strip()]
    if isinstance(raw, (list, tuple, set)):
        return [str(item).strip() for item in raw if str(item).strip()]
    return []


def bootstrap_marker_authorizes(
    marker: Mapping[str, Any] | None,
    *,
    namespace: str,
    cluster_id: str | None = None,
    subject: str | None = None,
    epp_service_accounts: Sequence[str] = (),
    epp_coverage: Mapping[str, set[str]] | None = None,
    require_epp: bool = False,
) -> bool:
    """Whether a bootstrap completion marker authorizes this target.

    This is the single marker-validity rule shared by the permission preflight,
    the deployment pool availability check and the deploy-time 403 fallback.
    Pool namespaces are cluster-global, so the local Lens registration id is not
    part of their identity; a marker written for the same physical cluster by an
    older registration stays valid. Other namespaces still reject a foreign
    ``clusterId``.

    EPP coverage is decided from live ClusterRoleBindings when ``epp_coverage``
    is available; a readable binding that lacks the namespace Group means the
    permission preflight asks for the administrator grant. When coverage is
    unreadable (an edit identity normally cannot list them), the marker is the
    only evidence: it may prove coverage either with an explicit
    ``eppServiceAccounts`` list or with the namespace-wide
    ``namespace_serviceaccounts`` scope. Monitoring now always keeps the
    namespace Group in that binding, so the scope claim stays true.
    """
    if not isinstance(marker, Mapping):
        return False
    status = marker.get("status")
    if isinstance(status, str) and status:
        if status != "completed":
            return False
    elif marker.get("present") is not True:
        return False
    marker_namespace = marker.get("namespace")
    if marker_namespace not in (None, "") and str(marker_namespace) != namespace:
        return False
    clean_cluster = (cluster_id or "").strip()
    marker_cluster = marker.get("clusterId")
    if (
        clean_cluster
        and isinstance(marker_cluster, str)
        and marker_cluster.strip()
        and marker_cluster.strip() != clean_cluster
    ):
        from llm_d_lens.deploy.namespace_pool import is_pool_namespace

        if not is_pool_namespace(namespace):
            return False
    contract = marker.get("bootstrapContract")
    if isinstance(contract, str) and contract and contract != BOOTSTRAP_CONTRACT_VERSION:
        return False
    marker_pool_digest = marker.get("poolBootstrapDigest")
    if (
        isinstance(marker_pool_digest, str)
        and marker_pool_digest
        and marker_pool_digest != pool_bootstrap_digest(namespace)
    ):
        return False
    expected_subject = (subject or "").strip()
    if expected_subject and not require_epp:
        # The marker's subject proves the requester's own RBAC. EPP auth
        # delegator coverage is a namespace fact and must not depend on which
        # identity ran the administrator script.
        marker_subject = marker.get("subjectName")
        if isinstance(marker_subject, str) and marker_subject.strip():
            actual = marker_subject.strip()
            if actual != expected_subject and actual != expected_subject.rsplit(":", 1)[-1]:
                return False
    requested = [str(item).strip() for item in epp_service_accounts if str(item).strip()]
    if not requested and not require_epp:
        return True
    if epp_coverage is not None:
        if requested:
            return epp_bound_in_namespace(epp_coverage, namespace, requested)
        granted = epp_coverage.get(namespace, set()) | epp_coverage.get("", set())
        return "*" in granted or bool(granted)
    if marker.get("eppAuthDelegator") != "applied":
        return False
    if not requested:
        return True
    if marker.get("eppSubjectScope") == "namespace_serviceaccounts":
        return True
    return set(requested).issubset(set(_marker_epp_service_accounts(marker)))


async def _epp_coverage_once(cache: list[Any], runner: Any) -> dict[str, set[str]] | None:
    if not cache:
        cache.append(await epp_auth_delegator_coverage(runner))
    return cache[0]


def _ssar_operation_specs(
    *,
    namespace: str,
    uses_storage: bool,
    uses_router: bool,
    uses_lws: bool,
    namespace_exists: bool,
    marker: Mapping[str, Any],
    epp_service_accounts: Sequence[str],
    satellite_storage: Mapping[str, Any] | None,
    epp_bound: bool = False,
    epp_coverage: Mapping[str, set[str]] | None = None,
    namespace_labels: Mapping[str, str] | None = None,
    deployment_name: str | None = None,
    cluster_scoped_objects: Sequence[Mapping[str, Any]] = (),
) -> list[dict[str, Any]]:
    ns_verbs = ("get", "list", "create", "update", "patch", "delete")
    ns_resources: list[tuple[str, str, tuple[str, ...]]] = [
        ("apps", "deployments", ns_verbs),
        ("", "services", ns_verbs),
        ("", "configmaps", ns_verbs),
        ("", "secrets", ns_verbs),
        ("", "serviceaccounts", ns_verbs),
        ("", "pods", ("get", "list", "delete")),
        ("monitoring.coreos.com", "servicemonitors", ns_verbs),
        ("monitoring.coreos.com", "podmonitors", ns_verbs),
        ("rbac.authorization.k8s.io", "roles", ns_verbs),
        ("rbac.authorization.k8s.io", "rolebindings", ns_verbs),
        # The namespace pool claim Lease (lens-namespace-claim).
        ("coordination.k8s.io", "leases", ("get", "create", "update", "patch", "delete")),
    ]
    if uses_storage:
        ns_resources.append(("", "persistentvolumeclaims", ns_verbs))
    if uses_router:
        ns_resources.extend(
            [
                ("inference.networking.k8s.io", "inferencepools", ns_verbs),
                ("gateway.networking.k8s.io", "referencegrants", ns_verbs),
                ("gateway.networking.k8s.io", "httproutes", ns_verbs),
                ("llm-d.ai", "inferencemodelrewrites", ns_verbs),
            ]
        )
    if uses_lws:
        ns_resources.extend(
            [
                ("leaderworkerset.x-k8s.io", "leaderworkersets", ns_verbs),
                ("disaggregatedset.x-k8s.io", "disaggregatedsets", ns_verbs),
            ]
        )

    operations: list[dict[str, Any]] = [
        {
            "id": "deploy.namespace",
            "step": 1,
            "title": f"Create namespace {namespace}",
            "required": not namespace_exists and not bool(marker.get("present")),
            "keys": [_ssar_key("create", "", "namespaces")],
        },
        {
            "id": "deploy.rbac",
            "step": 2,
            "title": f"Grant deployment RBAC in namespace {namespace}",
            "required": True,
            "keys": [
                _ssar_key(verb, group, resource, namespace) for group, resource, verbs in ns_resources for verb in verbs
            ],
        },
    ]
    if uses_router:
        if epp_coverage is not None:
            # Live ClusterRoleBindings are authoritative; a marker can lag behind
            # a binding that deployment monitoring narrowed in place.
            all_epp_covered = epp_bound_in_namespace(epp_coverage, namespace, epp_service_accounts)
        else:
            all_epp_covered = epp_bound or bootstrap_marker_authorizes(
                marker,
                namespace=namespace,
                epp_service_accounts=epp_service_accounts,
                require_epp=True,
            )
        operations.append(
            {
                "id": "deploy.epp_auth_delegator",
                "step": 3,
                "title": f"Grant EPP system:auth-delegator binding for {namespace}",
                "required": not all_epp_covered,
                "keys": [_ssar_key("create", "rbac.authorization.k8s.io", "clusterrolebindings")],
            }
        )
    if cluster_scoped_objects:
        cluster_keys = list(
            dict.fromkeys(
                _ssar_key("create", str(item.get("apiGroup") or ""), str(item.get("resource") or ""))
                for item in cluster_scoped_objects
            )
        )
        cluster_scoped_digest = _cluster_scoped_objects_digest(cluster_scoped_objects)
        cluster_scoped_applied = bool(cluster_scoped_digest) and marker.get("clusterRbac") == cluster_scoped_digest
        rbac_only = all(
            str(item.get("kind")) in {"ClusterRole", "ClusterRoleBinding"} for item in cluster_scoped_objects
        )
        label = deployment_name or namespace
        operations.append(
            {
                "id": _CLUSTER_RBAC_OPERATION_ID,
                "step": 4,
                "title": f"Grant cluster-scoped {'RBAC' if rbac_only else 'resources'} for {label}",
                "required": not cluster_scoped_applied,
                "keys": cluster_keys,
                "objects": [
                    {
                        "apiVersion": item.get("apiVersion"),
                        "kind": item.get("kind"),
                        "name": item.get("name"),
                        "apiGroup": item.get("apiGroup"),
                        "resource": item.get("resource"),
                    }
                    for item in cluster_scoped_objects
                ],
            }
        )
    previous_labels = _marker_namespace_labels(marker)
    if namespace_exists and namespace_labels is not None and dict(namespace_labels) != previous_labels:
        operations.append(
            {
                "id": "deploy.namespace_labels",
                "step": 1,
                "title": f"Update reviewed labels on namespace {namespace}",
                "required": True,
                "keys": [_ssar_key("patch", "", "namespaces", name=namespace)],
            }
        )
    if satellite_storage is not None:
        if satellite_storage.get("sourceUnknown") and not satellite_storage.get("pvcBound"):
            # No admin script can render a satellite PV without a source; the
            # deployment preflight surfaces the reason and the Storage step
            # asks the owner to supply it.
            return operations
        pv_name = str(satellite_storage.get("pvName") or "") or None
        pvc_name = str(satellite_storage.get("pvcName") or "") or None
        satellite_keys: list[tuple[str, ...]] = []
        if not satellite_storage.get("pvcBound"):
            # The recovery block may delete a claim whose volumeName no longer
            # matches the satellite PV or whose phase is Lost.
            satellite_keys.append(_ssar_key("delete", "", "persistentvolumeclaims", namespace, name=pvc_name))
            pv_exists = bool(satellite_storage.get("pvExists", True))
            spec_matches = bool(satellite_storage.get("pvSpecMatches", True))
            if not pv_exists:
                satellite_keys.append(_ssar_key("create", "", "persistentvolumes"))
            elif not spec_matches:
                satellite_keys.append(_ssar_key("delete", "", "persistentvolumes", name=pv_name))
                satellite_keys.append(_ssar_key("create", "", "persistentvolumes"))
            else:
                # The bootstrap still applies the PV manifest (annotations) to
                # an existing matching PV before creating the unbound PVC, so it
                # needs patch permission even when no claimRef reset is needed.
                satellite_keys.append(_ssar_key("patch", "", "persistentvolumes", name=pv_name))
        operations.append(
            {
                "id": "deploy.satellite_storage",
                "step": 4,
                "title": (
                    f"Reset and bind Model Cache storage PV/PVC in {namespace}"
                    if satellite_storage.get("pvNeedsReset")
                    else f"Bind Model Cache storage PV/PVC in {namespace}"
                ),
                "required": not bool(satellite_storage.get("pvcBound")),
                "keys": satellite_keys,
            }
        )
    return operations


def _rule_dict(key: tuple[str, ...]) -> dict[str, Any]:
    verb, api_group, resource, namespace, name = key
    entry: dict[str, Any] = {
        "verb": verb,
        "apiGroup": api_group,
        "resource": resource,
        "scope": "namespace" if namespace else "cluster",
    }
    if namespace:
        entry["namespace"] = namespace
    if name:
        entry["name"] = name
    return entry


def _evaluate_ssar_operations(
    op_specs: Sequence[Mapping[str, Any]],
    answers: Mapping[tuple[str, ...], bool],
    *,
    op_id_prefix: str = "",
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    admin_operations: list[dict[str, Any]] = []
    user_operations: list[dict[str, Any]] = []
    missing: list[dict[str, Any]] = []
    for spec in op_specs:
        op_id = f"{op_id_prefix}{spec['id']}" if op_id_prefix else spec["id"]
        denied_rules = [_rule_dict(key) for key in spec["keys"] if answers.get(key) is False]
        extra = {"objects": list(spec["objects"])} if spec.get("objects") else {}
        if spec["required"] and denied_rules:
            admin_operations.append(
                {
                    "id": op_id,
                    "step": spec["step"],
                    "title": spec["title"],
                    "executor": "admin",
                    "missing": denied_rules,
                    **extra,
                }
            )
            for rule in denied_rules:
                missing.append({"operationId": op_id, **rule})
        else:
            user_operations.append(
                {
                    "id": op_id,
                    "step": spec["step"],
                    "title": spec["title"],
                    "executor": "user",
                    **extra,
                }
            )
    return admin_operations, user_operations, missing


def _resolve_multi_target_entries(
    cluster_id: str,
    targets: Sequence[DeploymentPermissionTarget],
    *,
    prefix: str | None = None,
) -> list[tuple[str, DeploymentPermissionTarget, str]]:
    """Validate target keys/namespaces and resolve each entry's deployment namespace."""
    active_prefix = prefix or _namespace_prefix()
    seen_keys: set[str] = set()
    clean_keys: list[str] = []
    for target in targets:
        clean_key = _single_line_text(target.key, "targets[].key", code="invalid_target")
        if clean_key in seen_keys:
            raise DeploymentCapabilityValidationError(
                f"duplicate target key {clean_key!r}",
                code="duplicate_target_key",
                status_code=422,
            )
        seen_keys.add(clean_key)
        clean_keys.append(clean_key)

    explicit_namespaces: set[str] = set()
    resolved_explicit: dict[int, str] = {}
    for idx, target in enumerate(targets):
        if target.namespace is not None and any(ch in target.namespace for ch in ("\r", "\n", "\x00")):
            raise DeploymentCapabilityValidationError(
                "namespace must be a non-empty single-line string",
                code="invalid_namespace",
            )
        if target.namespace is not None and target.namespace.strip():
            ns = _resolve_target_namespace_for_entry(
                cluster_id,
                target,
                existing_namespaces=explicit_namespaces,
                prefix=active_prefix,
            )
            explicit_namespaces.add(ns)
            resolved_explicit[idx] = ns

    assigned_namespaces: set[str] = set(explicit_namespaces)
    resolved: list[tuple[str, DeploymentPermissionTarget, str]] = []
    for idx, (clean_key, target) in enumerate(zip(clean_keys, targets, strict=True)):
        if idx in resolved_explicit:
            ns = resolved_explicit[idx]
        else:
            ns = _resolve_target_namespace_for_entry(
                cluster_id,
                target,
                existing_namespaces=assigned_namespaces,
                prefix=active_prefix,
            )
            assigned_namespaces.add(ns)
        resolved.append((clean_key, target, ns))
    return resolved


async def _check_multi_target_deployment_permissions(
    request: DeploymentPermissionCheckRequest,
    *,
    runner: Any = None,
    wait_for_satellite_bind: bool = False,
) -> dict[str, Any]:
    """Evaluate batched per-namespace SSAR permissions across multiple targets."""
    from llm_d_lens.cluster import registry as cluster_registry
    from llm_d_lens.cluster.egress import EgressBlockedError, validate_stored_cluster_egress

    cluster_id = _single_line_text(request.cluster_id, "cluster_id")
    if runner is None:
        try:
            validate_stored_cluster_egress(cluster_id)
        except EgressBlockedError as error:
            raise DeploymentCapabilityValidationError(str(error), code="kubeconfig_egress_blocked") from error

    targets = request.targets or []
    resolved_targets = _resolve_multi_target_entries(cluster_id, targets)

    prepared_specs: list[dict[str, Any]] = []
    for clean_key, target, namespace in resolved_targets:
        labels = validate_namespace_labels(target.namespace_labels)
        manifest_hints = _parse_manifest_hints(_render_manifest_for_target(target.manifest, namespace))
        uses_storage = bool(target.uses_storage or target.storage_volume_id or manifest_hints["uses_storage"])
        uses_lws = bool(target.uses_lws or manifest_hints["uses_lws"])
        uses_router = bool(target.uses_router or manifest_hints["uses_router"])
        epp_service_accounts = _resolve_epp_service_accounts(target, manifest_hints, uses_router=uses_router)
        prepared_specs.append(
            {
                "key": clean_key,
                "target": target,
                "namespace": namespace,
                "labels": labels,
                "uses_storage": uses_storage,
                "uses_lws": uses_lws,
                "uses_router": uses_router,
                "epp_service_accounts": epp_service_accounts,
                "cluster_scoped_objects": manifest_hints.get("cluster_scoped_objects") or [],
            }
        )

    active_runner = runner if runner is not None else scoped_runner(cluster_id)
    epp_coverage_cache: list[dict[str, set[str]] | None] = []
    identity = await detect_kubeconfig_identity(
        cluster_id,
        subject_override=request.subject_override,
        runner=active_runner,
    )

    all_keys: list[tuple[str, ...]] = []
    metrics_reader_cache: list[bool | None] = []
    bind_deadline = time.monotonic() + SATELLITE_BIND_WAIT_SECONDS if wait_for_satellite_bind else None
    for entry in prepared_specs:
        namespace = entry["namespace"]
        target = entry["target"]
        ns_exists = await _namespace_exists(cluster_id, namespace, runner=active_runner)
        marker = (
            await read_bootstrap_marker(cluster_id, namespace, runner=active_runner)
            if ns_exists
            else {
                "namespace": namespace,
                "name": BOOTSTRAP_MARKER_NAME,
                "present": False,
                "status": "missing",
                "verified": False,
            }
        )
        satellite_storage = await _resolve_satellite_storage(
            cluster_id,
            target.storage_volume_id,
            namespace,
            runner=active_runner,
            bind_deadline=bind_deadline,
        )
        epp_coverage = await _epp_coverage_once(epp_coverage_cache, active_runner) if entry["uses_router"] else None
        metrics_reader_available = (
            await _metrics_reader_available(active_runner, metrics_reader_cache) if entry["uses_router"] else None
        )
        entry["cluster_scoped_objects"] = _resolve_cluster_scoped_objects(
            entry["cluster_scoped_objects"],
            namespace=namespace,
            epp_service_accounts=entry["epp_service_accounts"],
            epp_coverage=epp_coverage,
            marker=marker,
            metrics_reader_available=metrics_reader_available,
        )
        op_specs = _ssar_operation_specs(
            namespace=namespace,
            namespace_labels=entry["labels"],
            uses_storage=entry["uses_storage"],
            uses_router=entry["uses_router"],
            uses_lws=entry["uses_lws"],
            namespace_exists=ns_exists,
            marker=marker,
            epp_service_accounts=entry["epp_service_accounts"],
            satellite_storage=satellite_storage,
            epp_coverage=epp_coverage,
            deployment_name=target.deployment_name,
            cluster_scoped_objects=entry["cluster_scoped_objects"],
        )
        entry["ns_exists"] = ns_exists
        entry["marker"] = marker
        entry["satellite_storage"] = satellite_storage
        entry["op_specs"] = op_specs
        for spec in op_specs:
            all_keys.extend(spec["keys"])

    cluster = cluster_registry.get_cluster(request.cluster_id)
    hf_secret_key: tuple[str, ...] | None = None
    if cluster is not None and cluster.hf_token_secret_namespace and cluster.hf_token_secret_name:
        hf_secret_key = _ssar_key("get", "", "secrets", cluster.hf_token_secret_namespace, cluster.hf_token_secret_name)
    if hf_secret_key is not None:
        all_keys.append(hf_secret_key)

    answers = await _run_ssar_checks(all_keys, runner=active_runner)

    multi = len(prepared_specs) > 1
    aggregated_admin_ops: list[dict[str, Any]] = []
    aggregated_user_ops: list[dict[str, Any]] = []
    aggregated_missing: list[dict[str, Any]] = []
    target_reports: list[dict[str, Any]] = []

    for entry in prepared_specs:
        target = entry["target"]
        namespace = entry["namespace"]
        t_admin_ops, t_user_ops, t_missing = _evaluate_ssar_operations(entry["op_specs"], answers)
        t_sufficient = len(t_admin_ops) == 0
        target_reports.append(
            {
                "key": entry["key"],
                "namespace": namespace,
                "providerRef": target.provider_ref,
                "deploymentName": target.deployment_name,
                "preparedPlanId": target.prepared_plan_id,
                "preparedRequestId": target.prepared_request_id,
                "storageVolumeId": target.storage_volume_id,
                "usesStorage": entry["uses_storage"],
                "usesLws": entry["uses_lws"],
                "usesRouter": entry["uses_router"],
                "eppServiceAccounts": entry["epp_service_accounts"],
                "namespaceLabels": entry["labels"],
                "satelliteStorage": entry["satellite_storage"],
                "sufficient": t_sufficient,
                "status": "sufficient" if t_sufficient else "admin_required",
                "namespaceExists": entry["ns_exists"],
                "adminOperations": t_admin_ops,
                "userOperations": t_user_ops,
                "missing": t_missing,
                "clusterScopedObjects": entry["cluster_scoped_objects"],
                "marker": entry["marker"],
            }
        )
        agg_admin, agg_user, agg_missing = _evaluate_ssar_operations(
            entry["op_specs"],
            answers,
            op_id_prefix=f"{namespace}:" if multi else "",
        )
        aggregated_admin_ops.extend(agg_admin)
        aggregated_user_ops.extend(agg_user)
        aggregated_missing.extend(agg_missing)

    warnings: list[str] = []
    if hf_secret_key is not None and answers.get(hf_secret_key) is False:
        warnings.append(
            f"The kubeconfig cannot read source HF_TOKEN Secret "
            f"{cluster.hf_token_secret_namespace}/{cluster.hf_token_secret_name}; "
            "public models work, while gated models require Secret read access or a per-deployment token."
        )
    if identity.get("overrideRequired") and aggregated_admin_ops:
        warnings.append(
            "Kubernetes identity could not be auto-detected from this kubeconfig; "
            "specify a ServiceAccount or User/Group subject before generating the Orchestration administrator script."
        )
    warnings = list(dict.fromkeys(warnings))

    sufficient = all(item["sufficient"] for item in target_reports)
    if len(target_reports) == 1:
        marker_summary = target_reports[0]["marker"]
    else:
        all_present = all(bool(item["marker"].get("present")) for item in target_reports)
        any_stale = any(item["marker"].get("status") == "stale" for item in target_reports)
        marker_summary = {
            "name": BOOTSTRAP_MARKER_NAME,
            "present": all_present,
            "status": "stale" if any_stale else ("completed" if all_present else "missing"),
            "verified": all(bool(item["marker"].get("verified")) for item in target_reports),
        }

    return {
        "status": "sufficient" if sufficient else "admin_required",
        "sufficient": sufficient,
        "canCreateNamespaces": bool(answers.get(_ssar_key("create", "", "namespaces"))),
        "clusterId": request.cluster_id,
        "namespace": target_reports[0]["namespace"],
        "namespaces": [item["namespace"] for item in target_reports],
        "target_namespaces": {item["key"]: item["namespace"] for item in target_reports},
        "namespaceExists": all(item["namespaceExists"] for item in target_reports),
        "namespaceLabels": target_reports[0]["namespaceLabels"],
        "identity": identity,
        "adminOperations": aggregated_admin_ops,
        "userOperations": aggregated_user_ops,
        "missing": aggregated_missing,
        "warnings": warnings,
        "marker": marker_summary,
        "eppServiceAccounts": target_reports[0]["eppServiceAccounts"],
        "usesStorage": any(item["usesStorage"] for item in target_reports),
        "usesLws": any(item["usesLws"] for item in target_reports),
        "usesRouter": any(item["usesRouter"] for item in target_reports),
        "satelliteStorage": target_reports[0]["satelliteStorage"],
        "targets": target_reports,
        "checkedAt": datetime.now(UTC).isoformat(),
    }


async def check_deployment_permissions(
    request: DeploymentPermissionCheckRequest,
    *,
    runner: Any = None,
    wait_for_satellite_bind: bool = False,
) -> dict[str, Any]:
    """Evaluate per-namespace SSAR permissions for one or more deployment targets."""
    if request.targets:
        return await _check_multi_target_deployment_permissions(
            request, runner=runner, wait_for_satellite_bind=wait_for_satellite_bind
        )

    from llm_d_lens.cluster import registry as cluster_registry
    from llm_d_lens.cluster.egress import EgressBlockedError, validate_stored_cluster_egress

    cluster_id = _single_line_text(request.cluster_id, "cluster_id")
    if runner is None:
        try:
            validate_stored_cluster_egress(cluster_id)
        except EgressBlockedError as error:
            raise DeploymentCapabilityValidationError(str(error), code="kubeconfig_egress_blocked") from error

    namespace = resolve_target_namespace(request)
    _ensure_namespace_not_owned(namespace, cluster_id=cluster_id)
    labels = validate_namespace_labels(request.namespace_labels)
    manifest_hints = _parse_manifest_hints(_render_manifest_for_target(request.manifest, namespace))
    uses_storage = bool(request.uses_storage or request.storage_volume_id or manifest_hints["uses_storage"])
    uses_lws = bool(request.uses_lws or manifest_hints["uses_lws"])
    uses_router = bool(request.uses_router or manifest_hints["uses_router"])
    epp_service_accounts = _resolve_epp_service_accounts(request, manifest_hints, uses_router=uses_router)

    active_runner = runner if runner is not None else scoped_runner(cluster_id)
    identity = await detect_kubeconfig_identity(
        cluster_id,
        subject_override=request.subject_override,
        runner=active_runner,
    )
    ns_exists = await _namespace_exists(cluster_id, namespace, runner=active_runner)
    marker = (
        await read_bootstrap_marker(cluster_id, namespace, runner=active_runner)
        if ns_exists
        else {
            "namespace": namespace,
            "name": BOOTSTRAP_MARKER_NAME,
            "present": False,
            "status": "missing",
            "verified": False,
        }
    )
    satellite_storage = await _resolve_satellite_storage(
        cluster_id,
        request.storage_volume_id,
        namespace,
        runner=active_runner,
        wait_for_bind_seconds=SATELLITE_BIND_WAIT_SECONDS if wait_for_satellite_bind else 0.0,
    )
    epp_coverage = await epp_auth_delegator_coverage(active_runner) if uses_router else None
    metrics_reader_available = await _metrics_reader_available(active_runner) if uses_router else None
    cluster_scoped_objects = _resolve_cluster_scoped_objects(
        manifest_hints.get("cluster_scoped_objects") or [],
        namespace=namespace,
        epp_service_accounts=epp_service_accounts,
        epp_coverage=epp_coverage,
        marker=marker,
        metrics_reader_available=metrics_reader_available,
    )
    op_specs = _ssar_operation_specs(
        namespace=namespace,
        namespace_labels=labels,
        uses_storage=uses_storage,
        uses_router=uses_router,
        uses_lws=uses_lws,
        namespace_exists=ns_exists,
        marker=marker,
        epp_service_accounts=epp_service_accounts,
        satellite_storage=satellite_storage,
        epp_coverage=epp_coverage,
        deployment_name=request.deployment_name,
        cluster_scoped_objects=cluster_scoped_objects,
    )

    cluster = cluster_registry.get_cluster(request.cluster_id)
    hf_secret_key: tuple[str, ...] | None = None
    if cluster is not None and cluster.hf_token_secret_namespace and cluster.hf_token_secret_name:
        hf_secret_key = _ssar_key("get", "", "secrets", cluster.hf_token_secret_namespace, cluster.hf_token_secret_name)

    all_keys = [key for spec in op_specs for key in spec["keys"]]
    if hf_secret_key is not None:
        all_keys.append(hf_secret_key)

    answers = await _run_ssar_checks(all_keys, runner=active_runner)
    admin_operations, user_operations, missing = _evaluate_ssar_operations(op_specs, answers)

    warnings: list[str] = []
    if hf_secret_key is not None and answers.get(hf_secret_key) is False:
        warnings.append(
            f"The kubeconfig cannot read source HF_TOKEN Secret "
            f"{cluster.hf_token_secret_namespace}/{cluster.hf_token_secret_name}; "
            "public models work, while gated models require Secret read access or a per-deployment token."
        )
    if identity.get("overrideRequired") and admin_operations:
        warnings.append(
            "Kubernetes identity could not be auto-detected from this kubeconfig; "
            "specify a ServiceAccount or User/Group subject before generating the Orchestration administrator script."
        )

    sufficient = len(admin_operations) == 0
    return {
        "status": "sufficient" if sufficient else "admin_required",
        "sufficient": sufficient,
        "canCreateNamespaces": bool(answers.get(_ssar_key("create", "", "namespaces"))),
        "clusterId": request.cluster_id,
        "namespace": namespace,
        "namespaceExists": ns_exists,
        "namespaceLabels": labels,
        "identity": identity,
        "adminOperations": admin_operations,
        "userOperations": user_operations,
        "missing": missing,
        "warnings": warnings,
        "marker": marker,
        "clusterScopedObjects": cluster_scoped_objects,
        "eppServiceAccounts": epp_service_accounts,
        "usesStorage": uses_storage,
        "usesLws": uses_lws,
        "usesRouter": uses_router,
        "satelliteStorage": satellite_storage,
        "checkedAt": datetime.now(UTC).isoformat(),
    }


def _sanitize_cluster_label(cluster_id: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]", "-", cluster_id).strip(".-_")[:63].strip(".-_")
    if cleaned and _K8S_LABEL_SEGMENT_RE.fullmatch(cleaned):
        return cleaned
    return hashlib.sha256(cluster_id.encode("utf-8")).hexdigest()[:16]


def _unique_heredoc_delimiter(base: str, content: str) -> str:
    candidate = base
    suffix = 0
    lines = set(content.splitlines())
    while candidate in lines:
        suffix += 1
        candidate = f"{base}_{suffix}"
    return candidate


def _assert_no_secret_leak(script: str) -> None:
    forbidden_patterns = (
        r"(?im)^\s*kind:\s*Secret\b",
        r"\bHF_TOKEN\b",
        r"(?i)\bbearer\s+[A-Za-z0-9._-]{10,}",
        r"(?i)client-key-data\s*:",
    )
    for pattern in forbidden_patterns:
        if re.search(pattern, script):
            raise DeploymentCapabilityValidationError(
                "Rendered Orchestration administrator bootstrap script failed secret-leak safety check",
                code="script_validation_failed",
            )


def _deployment_role_manifest(namespace: str) -> dict[str, Any]:
    from llm_d_lens.deploy.namespace_pool import is_pool_namespace

    return {
        "apiVersion": "rbac.authorization.k8s.io/v1",
        "kind": "Role",
        "metadata": {
            "name": DEPLOY_ROLE_NAME,
            "namespace": namespace,
            "labels": {"app.kubernetes.io/managed-by": "lens"},
        },
        "rules": [
            *(
                [{"apiGroups": ["*"], "resources": ["*"], "verbs": ["get", "list", "watch"]}]
                if is_pool_namespace(namespace)
                else []
            ),
            {
                "apiGroups": [""],
                "resources": [
                    "configmaps",
                    "endpoints",
                    "events",
                    "persistentvolumeclaims",
                    "pods",
                    "pods/exec",
                    "pods/log",
                    "pods/portforward",
                    "secrets",
                    "serviceaccounts",
                    "services",
                ],
                "verbs": ["get", "list", "watch", "create", "update", "patch", "delete"],
            },
            {
                "apiGroups": ["apps", "batch", "policy", "networking.k8s.io", "discovery.k8s.io"],
                "resources": ["*"],
                "verbs": ["get", "list", "watch", "create", "update", "patch", "delete"],
            },
            {
                "apiGroups": ["rbac.authorization.k8s.io"],
                "resources": ["roles", "rolebindings"],
                "verbs": ["get", "list", "watch", "create", "update", "patch", "delete"],
            },
            {
                "apiGroups": [
                    "inference.networking.k8s.io",
                    "inference.networking.x-k8s.io",
                    "gateway.networking.k8s.io",
                    "llm-d.ai",
                    "leaderworkerset.x-k8s.io",
                    "disaggregatedset.x-k8s.io",
                    "resource.k8s.io",
                    "monitoring.coreos.com",
                    "keda.sh",
                    "autoscaling",
                    "coordination.k8s.io",
                ],
                "resources": ["*"],
                "verbs": ["get", "list", "watch", "create", "update", "patch", "delete"],
            },
        ],
    }


def _deployment_role_binding_manifest(namespace: str, identity: Mapping[str, Any]) -> dict[str, Any]:
    kind = str(identity["kind"])
    subject: dict[str, Any] = {"kind": kind, "name": str(identity["name"])}
    if kind == "ServiceAccount":
        subject["namespace"] = str(identity["namespace"])
    else:
        subject["apiGroup"] = "rbac.authorization.k8s.io"
    return {
        "apiVersion": "rbac.authorization.k8s.io/v1",
        "kind": "RoleBinding",
        "metadata": {
            "name": DEPLOY_ROLE_NAME,
            "namespace": namespace,
            "labels": {"app.kubernetes.io/managed-by": "lens"},
        },
        "roleRef": {
            "apiGroup": "rbac.authorization.k8s.io",
            "kind": "Role",
            "name": DEPLOY_ROLE_NAME,
        },
        "subjects": [subject],
    }


def _epp_auth_delegator_crb_manifest(namespace: str, service_accounts: Sequence[str]) -> dict[str, Any]:
    from llm_d_lens.monitoring.deployment.service import AUTH_DELEGATOR_ROLE, _epp_auth_delegator_binding_name

    subjects: list[dict[str, Any]] = [
        {"kind": "ServiceAccount", "name": sa_name, "namespace": namespace} for sa_name in service_accounts
    ]
    subjects.append(
        {
            "kind": "Group",
            "apiGroup": "rbac.authorization.k8s.io",
            "name": f"system:serviceaccounts:{namespace}",
        }
    )
    return {
        "apiVersion": "rbac.authorization.k8s.io/v1",
        "kind": "ClusterRoleBinding",
        "metadata": {
            "name": _epp_auth_delegator_binding_name(namespace),
            "labels": {
                "app.kubernetes.io/managed-by": "llm-d-prism",
                "llm-d-prism.io/monitoring": "deployment",
                "llm-d-prism.io/namespace": namespace,
            },
        },
        "roleRef": {
            "apiGroup": "rbac.authorization.k8s.io",
            "kind": "ClusterRole",
            "name": AUTH_DELEGATOR_ROLE,
        },
        "subjects": subjects,
    }


def _validate_bootstrap_identity(identity: Mapping[str, Any]) -> dict[str, str]:
    if identity.get("overrideRequired") or identity.get("kind") not in {"ServiceAccount", "User", "Group"}:
        raise DeploymentCapabilityValidationError(
            "Kubernetes identity is unknown; provide subjectOverride to render the bootstrap script.",
            code="subject_required",
        )
    validated_identity = validate_subject_override(
        {
            "kind": identity.get("kind"),
            "name": identity.get("name"),
            "namespace": identity.get("namespace"),
        }
    )
    assert validated_identity is not None
    return validated_identity


def _build_target_bootstrap_spec(
    *,
    clean_cluster_id: str,
    validated_identity: Mapping[str, str],
    namespace: str,
    namespace_labels: Mapping[str, str] | None = None,
    epp_service_accounts: Sequence[str] = (),
    uses_router: bool = True,
    uses_lws: bool = False,
    uses_storage: bool = False,
    satellite_storage: Mapping[str, Any] | None = None,
    prepared_request_id: str | None = None,
    create_namespace: bool = True,
    grant_rbac: bool = True,
    grant_epp: bool = True,
    grant_cluster_rbac: bool = False,
    cluster_scoped_objects: Sequence[Mapping[str, Any]] = (),
    previous_cluster_rbac: str | None = None,
    previous_labels: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    validated_ns = validate_deployment_namespace(namespace, cluster_id=clean_cluster_id)
    validated_labels = validate_namespace_labels(namespace_labels)
    policy_labels = validated_labels.copy()
    validated_sas = [
        validate_dns1123_label(sa, "epp_service_accounts[]", code="invalid_subject") for sa in epp_service_accounts
    ]
    clean_prepared_req = (
        _single_line_text(prepared_request_id, "prepared_request_id", code="invalid_labels")
        if prepared_request_id
        else ""
    )
    if clean_prepared_req:
        if len(clean_prepared_req) > 63 or not _K8S_LABEL_SEGMENT_RE.fullmatch(clean_prepared_req):
            raise DeploymentCapabilityValidationError(
                "prepared_request_id must be a valid Kubernetes label value (max 63 chars)",
                code="invalid_labels",
            )
        validated_labels.setdefault("lens.io/prepared-request", clean_prepared_req)

    canonical_payload = {
        "clusterId": clean_cluster_id,
        "namespace": validated_ns,
        "namespaceLabels": validated_labels,
        "subject": validated_identity["subject"],
        "eppServiceAccounts": validated_sas,
        "usesRouter": uses_router,
        "usesLws": uses_lws,
        "usesStorage": uses_storage,
        "satelliteVolumeId": (satellite_storage or {}).get("volumeId"),
        "preparedRequest": clean_prepared_req,
    }
    cluster_scoped_digest = _cluster_scoped_objects_digest(cluster_scoped_objects)
    if cluster_scoped_objects:
        canonical_payload["clusterRbac"] = cluster_scoped_digest
    bootstrap_digest = hashlib.sha256(
        json.dumps(canonical_payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    cluster_rbac_state = (
        cluster_scoped_digest
        if cluster_scoped_digest and (grant_cluster_rbac or previous_cluster_rbac == cluster_scoped_digest)
        else "not_required"
    )

    ns_manifest = {
        "apiVersion": "v1",
        "kind": "Namespace",
        "metadata": {
            "name": validated_ns,
            "labels": {
                "app.kubernetes.io/managed-by": "lens",
                **validated_labels,
            },
        },
    }
    ns_yaml = yaml_dumps(ns_manifest, sort_keys=False)
    rbac_yaml = yaml_dumps_all(
        [
            _deployment_role_manifest(validated_ns),
            _deployment_role_binding_manifest(validated_ns, validated_identity),
        ],
        sort_keys=False,
    )
    epp_yaml = (
        yaml_dumps(_epp_auth_delegator_crb_manifest(validated_ns, validated_sas), sort_keys=False)
        if uses_router and grant_epp
        else None
    )
    storage_yaml = (
        yaml_dumps_all([satellite_storage["pvManifest"], satellite_storage["pvcManifest"]], sort_keys=False)
        if satellite_storage is not None
        and satellite_storage.get("pvManifest")
        and satellite_storage.get("pvcManifest")
        else None
    )
    cluster_rbac_yaml = (
        yaml_dumps_all([item["manifest"] for item in cluster_scoped_objects], sort_keys=False)
        if grant_cluster_rbac and cluster_scoped_objects
        else None
    )
    return {
        "namespace": validated_ns,
        "bootstrapDigest": bootstrap_digest,
        "bootstrapContract": BOOTSTRAP_CONTRACT_VERSION,
        "poolBootstrapDigest": pool_bootstrap_digest(validated_ns),
        "validatedSas": validated_sas,
        "policyLabels": policy_labels,
        "previousLabels": validate_namespace_labels(previous_labels),
        "preparedRequestId": clean_prepared_req,
        "usesRouter": uses_router,
        "satelliteStorage": satellite_storage,
        "nsYaml": ns_yaml if create_namespace else None,
        "rbacYaml": rbac_yaml if grant_rbac else None,
        "eppYaml": epp_yaml,
        "clusterRbacYaml": cluster_rbac_yaml,
        "clusterRbac": cluster_rbac_state,
        "storageYaml": storage_yaml,
        "storageReconcile": _satellite_storage_bash(satellite_storage) if satellite_storage is not None else [],
    }


def _satellite_storage_bash(satellite_storage: Mapping[str, Any]) -> list[str]:
    """Bash that resets a Released satellite PV / recreates a mismatched Lens-owned one.

    ``kubectl apply`` alone is a no-op on a Released PV, so a reused pool
    namespace would keep a Pending PVC forever. The block is deliberately
    conservative: it only modifies a PV carrying this volume's Lens label.
    """
    pv = satellite_storage.get("pvManifest") or {}
    pvc = satellite_storage.get("pvcManifest") or {}
    pv_name = str((pv.get("metadata") or {}).get("name") or "")
    pvc_name = str((pvc.get("metadata") or {}).get("name") or "")
    volume_id = str(
        satellite_storage.get("volumeId")
        or ((pv.get("metadata") or {}).get("labels") or {}).get("prism.ai/storage-volume-id")
        or ""
    )
    accepted_owner_ids = sorted(
        {str(item) for item in (satellite_storage.get("acceptedOwnerIds") or ()) if str(item).strip()}
        | ({volume_id} if volume_id else set())
    )
    if not pv_name or not pvc_name:
        return []
    spec = pv.get("spec") or {}
    from llm_d_lens.storage.service import _canonical_quantity, storage_source_guard_bash  # noqa: PLC0415

    capacity = _canonical_quantity(str((spec.get("capacity") or {}).get("storage") or ""))
    if "nfs" in spec:
        expected_source = {
            "prism.ai/storage-source-kind": "nfs",
            "prism.ai/storage-source-nfs-server": str((spec.get("nfs") or {}).get("server") or ""),
            "prism.ai/storage-source-nfs-path": str((spec.get("nfs") or {}).get("path") or ""),
        }
    else:
        expected_source = {
            "prism.ai/storage-source-kind": "local-disk",
            "prism.ai/storage-source-host-path": str((spec.get("hostPath") or {}).get("path") or ""),
        }
    home_pvc_name = str(satellite_storage.get("homePvcName") or pvc_name)
    home_pvc_namespace = str(satellite_storage.get("homePvcNamespace") or "")
    guard = storage_source_guard_bash(
        expected_source,
        home_pvc_name=home_pvc_name,
        home_pvc_namespace=home_pvc_namespace,
        annotate=True,
    )
    lines = [
        *guard,
        f"PV_NAME={shlex.quote(pv_name)}",
        f"PVC_NAME={shlex.quote(pvc_name)}",
        f"STORAGE_VOLUME_ID={shlex.quote(volume_id)}",
        f"ACCEPTED_STORAGE_VOLUME_IDS={shlex.quote(' '.join(accepted_owner_ids))}",
        'PVC_EXISTS="$(kubectl get pvc "$PVC_NAME" --namespace "$TARGET_NAMESPACE" --ignore-not-found=true -o name)"',
        'if [ -n "$PVC_EXISTS" ]; then',
        '  PVC_OWNER="$(kubectl get pvc "$PVC_NAME" --namespace "$TARGET_NAMESPACE" '
        "-o jsonpath='{.metadata.labels.prism\\.ai/storage-volume-id}')\"",
        "  PVC_ACCEPTED=false",
        '  for accepted in $ACCEPTED_STORAGE_VOLUME_IDS; do [ "$PVC_OWNER" = "$accepted" ] && PVC_ACCEPTED=true; done',
        '  if [ "$PVC_ACCEPTED" != true ]; then',
        (
            '    echo "Refusing to delete PersistentVolumeClaim $PVC_NAME: it is not owned by Lens storage volume '
            '$STORAGE_VOLUME_ID." >&2'
        ),
        "    exit 1",
        "  fi",
        "fi",
        'PV_EXISTS="$(kubectl get pv "$PV_NAME" --ignore-not-found=true -o name)"',
        'if [ -n "$PV_EXISTS" ]; then',
        '  OWNER="$(kubectl get pv "$PV_NAME" -o jsonpath=\'{.metadata.labels.prism\\.ai/storage-volume-id}\')"',
        "  OWNER_ACCEPTED=false",
        '  for accepted in $ACCEPTED_STORAGE_VOLUME_IDS; do [ "$OWNER" = "$accepted" ] && OWNER_ACCEPTED=true; done',
        '  if [ "$OWNER_ACCEPTED" != true ]; then',
        (
            '    echo "Refusing to modify PersistentVolume $PV_NAME: it is not owned by Lens storage volume '
            '$STORAGE_VOLUME_ID." >&2'
        ),
        "    exit 1",
        "  fi",
        '  PV_CAPACITY="$(kubectl get pv "$PV_NAME" -o jsonpath=\'{.spec.capacity.storage}\')"',
        '  PV_ACCESS="$(kubectl get pv "$PV_NAME" -o jsonpath=\'{.spec.accessModes[0]}\')"',
        '  PV_CLASS="$(kubectl get pv "$PV_NAME" -o jsonpath=\'{.spec.storageClassName}\')"',
        '  PV_RECLAIM="$(kubectl get pv "$PV_NAME" -o jsonpath=\'{.spec.persistentVolumeReclaimPolicy}\')"',
    ]
    if "nfs" in spec:
        lines.extend(
            [
                '  PV_SERVER="$(kubectl get pv "$PV_NAME" -o jsonpath=\'{.spec.nfs.server}\')"',
                '  PV_PATH="$(kubectl get pv "$PV_NAME" -o jsonpath=\'{.spec.nfs.path}\')"',
                (
                    '  SOURCE_MATCH=0; [ "$PV_SERVER" = '
                    + shlex.quote(str(spec["nfs"].get("server") or ""))
                    + ' ] && [ "$PV_PATH" = '
                    + shlex.quote(str(spec["nfs"].get("path") or ""))
                    + " ] && SOURCE_MATCH=1"
                ),
            ]
        )
    else:
        lines.extend(
            [
                '  PV_PATH="$(kubectl get pv "$PV_NAME" -o jsonpath=\'{.spec.hostPath.path}\')"',
                (
                    '  SOURCE_MATCH=0; [ "$PV_PATH" = '
                    + shlex.quote(str((spec.get("hostPath") or {}).get("path") or ""))
                    + " ] && SOURCE_MATCH=1"
                ),
            ]
        )
    lines.extend(
        [
            (
                '  if [ "$PV_CAPACITY" != '
                + shlex.quote(capacity)
                + ' ] || [ "$PV_ACCESS" != "ReadWriteMany" ] || [ "$PV_CLASS" != "" ] '
                '|| [ "$PV_RECLAIM" != "Retain" ] || [ "$SOURCE_MATCH" != "1" ]; then'
            ),
            "    # Spec changed: delete only this Lens-owned satellite and let the apply below recreate it.",
            '    kubectl delete pvc "$PVC_NAME" --namespace "$TARGET_NAMESPACE" --ignore-not-found=true',
            '    kubectl delete pv "$PV_NAME" --ignore-not-found=true',
            "  else",
            '    PV_PHASE="$(kubectl get pv "$PV_NAME" -o jsonpath=\'{.status.phase}\')"',
            (
                '    PVC_UID="$(kubectl get pvc "$PVC_NAME" --namespace "$TARGET_NAMESPACE" '
                "--ignore-not-found=true -o jsonpath='{.metadata.uid}')\""
            ),
            '    CLAIM_UID="$(kubectl get pv "$PV_NAME" -o jsonpath=\'{.spec.claimRef.uid}\')"',
            '    if [ "$PV_PHASE" = "Released" ] || { [ -n "$CLAIM_UID" ] && [ "$CLAIM_UID" != "$PVC_UID" ]; }; then',
            "      # Clear the stale claimRef UID; the apply below re-adds the desired name/namespace.",
            '      kubectl patch pv "$PV_NAME" --type=merge -p \'{"spec":{"claimRef":null}}\'',
            "    fi",
            "  fi",
            "fi",
            (
                'PVC_VOLUME="$(kubectl get pvc "$PVC_NAME" --namespace "$TARGET_NAMESPACE" '
                "--ignore-not-found=true -o jsonpath='{.spec.volumeName}')\""
            ),
            (
                'PVC_PHASE="$(kubectl get pvc "$PVC_NAME" --namespace "$TARGET_NAMESPACE" '
                "--ignore-not-found=true -o jsonpath='{.status.phase}')\""
            ),
            'if { [ -n "$PVC_VOLUME" ] && [ "$PVC_VOLUME" != "$PV_NAME" ]; } || [ "$PVC_PHASE" = "Lost" ]; then',
            '  kubectl delete pvc "$PVC_NAME" --namespace "$TARGET_NAMESPACE" --ignore-not-found=true',
            "fi",
            "",
        ]
    )
    return lines


def _append_target_bootstrap_commands(
    lines: list[str],
    spec: Mapping[str, Any],
    *,
    delim_suffix: str = "",
) -> None:
    validated_ns = spec["namespace"]
    bootstrap_digest = spec["bootstrapDigest"]
    validated_sas = spec["validatedSas"]
    clean_prepared_req = spec["preparedRequestId"]
    uses_router = bool(spec["usesRouter"])
    satellite_storage = spec["satelliteStorage"]

    lines.extend(
        [
            f"TARGET_NAMESPACE={shlex.quote(validated_ns)}",
            f"BOOTSTRAP_DIGEST={shlex.quote(bootstrap_digest)}",
            f"BOOTSTRAP_DIGEST16={shlex.quote(bootstrap_digest[:16])}",
            f"BOOTSTRAP_CONTRACT={shlex.quote(str(spec.get('bootstrapContract') or BOOTSTRAP_CONTRACT_VERSION))}",
            "POOL_BOOTSTRAP_DIGEST="
            f"{shlex.quote(str(spec.get('poolBootstrapDigest') or pool_bootstrap_digest(validated_ns)))}",
            f"EPP_AUTH_DELEGATOR={shlex.quote('applied' if uses_router else 'not_required')}",
            f"EPP_SUBJECT_SCOPE={shlex.quote('namespace_serviceaccounts' if uses_router else 'none')}",
            f"EPP_SERVICE_ACCOUNTS={shlex.quote(','.join(validated_sas))}",
            f"CLUSTER_RBAC={shlex.quote(str(spec.get('clusterRbac') or 'not_required'))}",
            f"SATELLITE_STORAGE={shlex.quote('applied' if satellite_storage else 'not_required')}",
            f"PREPARED_REQUEST={shlex.quote(clean_prepared_req)}",
            "",
        ]
    )

    if spec["nsYaml"] is not None:
        ns_delim = _unique_heredoc_delimiter(f"LENS_NS{delim_suffix}_EOF", spec["nsYaml"])
        lines.extend(
            [
                "# Step 1: Ensure dedicated deployment Namespace exists",
                f"kubectl apply -f - <<'{ns_delim}'",
                spec["nsYaml"].rstrip("\n"),
                ns_delim,
                "",
            ]
        )

    if spec["rbacYaml"] is not None:
        rbac_delim = _unique_heredoc_delimiter(f"LENS_RBAC{delim_suffix}_EOF", spec["rbacYaml"])
        lines.extend(
            [
                "# Step 2: Grant namespace-scoped deployment RBAC to the Lens kubeconfig identity",
                f"kubectl apply -f - <<'{rbac_delim}'",
                spec["rbacYaml"].rstrip("\n"),
                rbac_delim,
                "",
            ]
        )

    labels = spec["policyLabels"]
    patch = _namespace_label_patch(spec["previousLabels"], labels)
    if patch:
        lines.append(f'kubectl patch namespace "$TARGET_NAMESPACE" --type=merge -p {shlex.quote(json.dumps(patch))}')
    if spec["eppYaml"] is not None:
        epp_delim = _unique_heredoc_delimiter(f"LENS_EPP{delim_suffix}_EOF", spec["eppYaml"])
        lines.extend(
            [
                "# Step 3: Authorize EPP ServiceAccount(s) for authenticated /metrics TokenReview/SAR",
                f"kubectl apply -f - <<'{epp_delim}'",
                spec["eppYaml"].rstrip("\n"),
                epp_delim,
                "",
            ]
        )

    if spec.get("clusterRbacYaml") is not None:
        cluster_delim = _unique_heredoc_delimiter(f"LENS_CLUSTER_RBAC{delim_suffix}_EOF", spec["clusterRbacYaml"])
        lines.extend(
            [
                "# Step 3b: Apply the cluster-scoped objects rendered by this deployment",
                f"kubectl apply -f - <<'{cluster_delim}'",
                spec["clusterRbacYaml"].rstrip("\n"),
                cluster_delim,
                "",
            ]
        )

    if spec["storageYaml"] is not None:
        storage_delim = _unique_heredoc_delimiter(f"LENS_STORAGE{delim_suffix}_EOF", spec["storageYaml"])
        lines.extend(
            [
                "# Step 4: Reset/reuse the satellite PV and bind the Model Cache PVC in the deployment namespace",
                *spec.get("storageReconcile", []),
                f"kubectl apply -f - <<'{storage_delim}'",
                spec["storageYaml"].rstrip("\n"),
                storage_delim,
                "",
            ]
        )

    lines.extend(
        [
            "# Step 5: Record non-secret completion marker ConfigMap in the deployment namespace",
            'COMPLETED_AT="$(date -u +%Y-%m-%dT%H:%M:%SZ)"',
            'kubectl create configmap "$MARKER_NAME" \\',
            '  --namespace "$TARGET_NAMESPACE" \\',
            '  --from-literal="clusterId=$CLUSTER_ID" \\',
            '  --from-literal="namespace=$TARGET_NAMESPACE" \\',
            '  --from-literal="bootstrapDigest=$BOOTSTRAP_DIGEST" \\',
            '  --from-literal="bootstrapContract=$BOOTSTRAP_CONTRACT" \\',
            '  --from-literal="poolBootstrapDigest=$POOL_BOOTSTRAP_DIGEST" \\',
            '  --from-literal="subjectKind=$SUBJECT_KIND" \\',
            '  --from-literal="subjectName=$SUBJECT_NAME" \\',
            f"  --from-literal={shlex.quote('managedNamespaceLabels=' + json.dumps(labels, sort_keys=True))} \\",
            '  --from-literal="eppAuthDelegator=$EPP_AUTH_DELEGATOR" \\',
            '  --from-literal="eppSubjectScope=$EPP_SUBJECT_SCOPE" \\',
            '  --from-literal="eppServiceAccounts=$EPP_SERVICE_ACCOUNTS" \\',
            '  --from-literal="clusterRbac=$CLUSTER_RBAC" \\',
            '  --from-literal="satelliteStorage=$SATELLITE_STORAGE" \\',
            '  --from-literal="preparedRequest=$PREPARED_REQUEST" \\',
            '  --from-literal="status=completed" \\',
            '  --from-literal="completedAt=$COMPLETED_AT" \\',
            "  --dry-run=client -o yaml | \\",
            "kubectl label --local -f - \\",
            '  "app.kubernetes.io/managed-by=lens" \\',
            '  "lens.llm-d.ai/cluster=$CLUSTER_LABEL" \\',
            '  "lens.llm-d.ai/bootstrap-digest=$BOOTSTRAP_DIGEST16" \\',
            "  --overwrite -o yaml | \\",
            'kubectl apply --namespace "$TARGET_NAMESPACE" -f - >/dev/null',
            "",
            "printf 'Lens deployment namespace %s bootstrapped (digest %s)\\n' "
            '"$TARGET_NAMESPACE" "$BOOTSTRAP_DIGEST"',
            "",
        ]
    )


def _script_grants(admin_operations: Sequence[str], *, namespace_exists: bool) -> dict[str, bool]:
    """Only script what SSAR found missing: existing namespaces and access granted by hand are kept."""
    ids = {str(item).rsplit(":", 1)[-1] for item in admin_operations}
    if not ids:
        return {"create_namespace": not namespace_exists}
    return {
        "create_namespace": not namespace_exists,
        "grant_rbac": "deploy.rbac" in ids,
        "grant_epp": "deploy.epp_auth_delegator" in ids,
        "grant_cluster_rbac": _CLUSTER_RBAC_OPERATION_ID in ids,
    }


def render_deployment_bootstrap_script(
    *,
    cluster_id: str,
    namespace: str,
    identity: Mapping[str, Any],
    namespace_labels: Mapping[str, str] | None = None,
    epp_service_accounts: Sequence[str] = (),
    uses_router: bool = True,
    uses_lws: bool = False,
    uses_storage: bool = False,
    satellite_storage: Mapping[str, Any] | None = None,
    prepared_request_id: str | None = None,
    admin_operations: Sequence[str] = (),
    warnings: Sequence[str] = (),
    namespace_exists: bool = False,
    previous_labels: Mapping[str, str] | None = None,
    cluster_scoped_objects: Sequence[Mapping[str, Any]] = (),
    previous_cluster_rbac: str | None = None,
) -> dict[str, Any]:
    """Render a self-contained, idempotent bash Orchestration administrator bootstrap script for ``namespace``."""
    clean_cluster_id = _single_line_text(cluster_id, "cluster_id")
    validated_identity = _validate_bootstrap_identity(identity)
    spec = _build_target_bootstrap_spec(
        clean_cluster_id=clean_cluster_id,
        validated_identity=validated_identity,
        namespace=namespace,
        previous_labels=previous_labels,
        namespace_labels=namespace_labels,
        epp_service_accounts=epp_service_accounts,
        uses_router=uses_router,
        uses_lws=uses_lws,
        uses_storage=uses_storage,
        satellite_storage=satellite_storage,
        prepared_request_id=prepared_request_id,
        cluster_scoped_objects=cluster_scoped_objects,
        previous_cluster_rbac=previous_cluster_rbac,
        **_script_grants(admin_operations, namespace_exists=namespace_exists),
    )
    validated_ns = spec["namespace"]
    bootstrap_digest = spec["bootstrapDigest"]
    validated_sas = spec["validatedSas"]

    lines: list[str] = [
        "#!/usr/bin/env bash",
        "# Lens Orchestration administrator deployment namespace bootstrap script.",
        f"# cluster: {clean_cluster_id}",
        f"# namespace: {validated_ns}",
        f"# bootstrapDigest: {bootstrap_digest}",
        "#",
        "# Run once with an Orchestration administrator kubeconfig. Idempotent and secret-free.",
        "",
        "set -euo pipefail",
        "set -f",
        "umask 077",
        "",
        f"CLUSTER_ID={shlex.quote(clean_cluster_id)}",
        f"CLUSTER_LABEL={shlex.quote(_sanitize_cluster_label(clean_cluster_id))}",
        f"MARKER_NAME={shlex.quote(BOOTSTRAP_MARKER_NAME)}",
        f"SUBJECT_KIND={shlex.quote(validated_identity['kind'])}",
        f"SUBJECT_NAME={shlex.quote(validated_identity['subject'])}",
    ]
    _append_target_bootstrap_commands(lines, spec)

    script = "\n".join(lines)
    _assert_no_secret_leak(script)
    filename = f"lens-deploy-bootstrap-{validated_ns}.sh"
    return {
        "filename": filename,
        "scriptFilename": filename,
        "script": script,
        "instructions": (
            f"Ask an Orchestration administrator to run this idempotent script once for namespace {validated_ns}, "
            "then click Re-check & Deploy in Lens."
        ),
        "bootstrapDigest": bootstrap_digest,
        "digest": bootstrap_digest,
        "namespace": validated_ns,
        "clusterId": cluster_id,
        "identity": dict(identity),
        "adminOperations": list(admin_operations),
        "marker": {
            "namespace": validated_ns,
            "name": BOOTSTRAP_MARKER_NAME,
            "bootstrapDigest": bootstrap_digest,
        },
        "eppServiceAccounts": validated_sas,
        "warnings": list(warnings),
    }


def _resolve_prepared_plan_request_id(
    plan_id: str,
    *,
    cluster_id: str,
    namespace: str,
    owner_user_id: str | None = None,
) -> str | None:
    from llm_d_lens.db.dao.deployment_plan import DeploymentPlanDao

    plan = DeploymentPlanDao().get(plan_id)
    if plan is None or plan.cluster_id != cluster_id or plan.owner_user_id != owner_user_id:
        return None
    for entry in (plan.payload or {}).get("artifacts") or ():
        if not isinstance(entry, Mapping):
            continue
        if (entry.get("context") or {}).get("namespace") != namespace:
            continue
        prepared_ns = (entry.get("artifact") or {}).get("deployment_contract", {}).get("preparedNamespace")
        label_req = ((prepared_ns or {}).get("metadata") or {}).get("labels", {}).get("lens.io/prepared-request")
        if isinstance(label_req, str) and label_req.strip():
            return label_req.strip()
    return None


def _render_multi_target_bootstrap_script(
    request: DeploymentPermissionCheckRequest,
    report: Mapping[str, Any],
    *,
    owner_user_id: str | None = None,
) -> dict[str, Any]:
    """Render one combined idempotent bash script across multiple permission targets."""
    clean_cluster_id = _single_line_text(report["clusterId"], "cluster_id")
    identity = report["identity"]
    validated_identity = _validate_bootstrap_identity(identity)

    target_reports = list(report.get("targets") or ())
    request_targets = list(request.targets or ())
    targets_by_key = {t.key.strip(): t for t in request_targets}

    pending_keys = {
        item["key"]
        for item in target_reports
        if not item.get("sufficient") or (item.get("marker") or {}).get("status") == "stale"
    }
    render_keys = pending_keys if pending_keys else {item["key"] for item in target_reports}

    rendered_specs: list[dict[str, Any]] = []
    target_entries: list[dict[str, Any]] = []

    for t_report in target_reports:
        key = t_report["key"]
        req_target = targets_by_key.get(key)
        ns = t_report["namespace"]
        if key not in render_keys:
            target_entries.append(
                {
                    "key": key,
                    "namespace": ns,
                    "bootstrapDigest": None,
                    "alreadySufficient": True,
                    "preparedPlanId": t_report.get("preparedPlanId"),
                    "preparedRequestId": None,
                    "eppServiceAccounts": list(t_report.get("eppServiceAccounts") or ()),
                    "marker": t_report.get("marker"),
                }
            )
            continue

        prepared_req = req_target.prepared_request_id if req_target is not None else None
        prepared_plan_id = req_target.prepared_plan_id if req_target is not None else t_report.get("preparedPlanId")
        if not prepared_req and prepared_plan_id:
            prepared_req = (
                _resolve_prepared_plan_request_id(
                    prepared_plan_id,
                    cluster_id=clean_cluster_id,
                    namespace=ns,
                    owner_user_id=owner_user_id,
                )
                or prepared_plan_id
            )

        spec = _build_target_bootstrap_spec(
            clean_cluster_id=clean_cluster_id,
            validated_identity=validated_identity,
            namespace=ns,
            previous_labels=_marker_namespace_labels(t_report.get("marker") or {}),
            namespace_labels=t_report.get("namespaceLabels"),
            epp_service_accounts=t_report.get("eppServiceAccounts") or (),
            uses_router=bool(t_report.get("usesRouter")),
            uses_lws=bool(t_report.get("usesLws")),
            uses_storage=bool(t_report.get("usesStorage")),
            satellite_storage=t_report.get("satelliteStorage"),
            prepared_request_id=prepared_req,
            cluster_scoped_objects=t_report.get("clusterScopedObjects") or (),
            previous_cluster_rbac=(t_report.get("marker") or {}).get("clusterRbac"),
            **_script_grants(
                [str(item.get("id")) for item in t_report.get("adminOperations") or ()],
                namespace_exists=bool(t_report.get("namespaceExists")),
            ),
        )
        rendered_specs.append(spec)
        target_entries.append(
            {
                "key": key,
                "namespace": ns,
                "bootstrapDigest": spec["bootstrapDigest"],
                "alreadySufficient": False,
                "preparedPlanId": prepared_plan_id,
                "preparedRequestId": spec["preparedRequestId"] or None,
                "eppServiceAccounts": list(spec["validatedSas"]),
                "marker": {
                    "namespace": ns,
                    "name": BOOTSTRAP_MARKER_NAME,
                    "bootstrapDigest": spec["bootstrapDigest"],
                },
            }
        )

    rendered_count = len(rendered_specs)
    if rendered_count == 1:
        combined_digest = rendered_specs[0]["bootstrapDigest"]
        filename = f"lens-deploy-bootstrap-{rendered_specs[0]['namespace']}.sh"
        ns_header = f"# namespace: {rendered_specs[0]['namespace']}"
        instructions = (
            f"Ask an Orchestration administrator to run this idempotent script once for namespace "
            f"{rendered_specs[0]['namespace']}, then re-check in Lens."
        )
    else:
        combined_digest = hashlib.sha256(
            json.dumps(
                {
                    "clusterId": clean_cluster_id,
                    "targets": [(spec["namespace"], spec["bootstrapDigest"]) for spec in rendered_specs],
                },
                sort_keys=True,
                separators=(",", ":"),
            ).encode("utf-8")
        ).hexdigest()
        filename = f"lens-deploy-bootstrap-batch-{combined_digest[:8]}.sh"
        ns_list = ", ".join(spec["namespace"] for spec in rendered_specs)
        ns_header = f"# namespaces: {ns_list}"
        instructions = (
            f"Ask an Orchestration administrator to run this idempotent script once for {rendered_count} namespaces "
            f"({ns_list}), then re-check in Lens."
        )

    multi_target = rendered_count > 1
    lines: list[str] = [
        "#!/usr/bin/env bash",
        "# Lens Orchestration administrator deployment namespace bootstrap script.",
        f"# cluster: {clean_cluster_id}",
        ns_header,
        f"# bootstrapDigest: {combined_digest}",
        "#",
        (
            "# Run once with an Orchestration administrator kubeconfig. Every target is attempted; failures"
            if multi_target
            else "# Run once with an Orchestration administrator kubeconfig."
        ),
        (
            "# are reported together and the script exits non-zero at the end. Idempotent and secret-free."
            if multi_target
            else "# Idempotent and secret-free."
        ),
        "",
        "set -uo pipefail" if multi_target else "set -euo pipefail",
        "set -f",
        "umask 077",
        "",
    ]
    if multi_target:
        lines.extend(["FAILED_TARGETS=()", ""])
    lines.extend(
        [
            f"CLUSTER_ID={shlex.quote(clean_cluster_id)}",
            f"CLUSTER_LABEL={shlex.quote(_sanitize_cluster_label(clean_cluster_id))}",
            f"MARKER_NAME={shlex.quote(BOOTSTRAP_MARKER_NAME)}",
            f"SUBJECT_KIND={shlex.quote(validated_identity['kind'])}",
            f"SUBJECT_NAME={shlex.quote(validated_identity['subject'])}",
        ]
    )
    if rendered_count == 1:
        _append_target_bootstrap_commands(lines, rendered_specs[0])
    elif multi_target:
        lines.append("")
        for idx, spec in enumerate(rendered_specs, start=1):
            target_lines: list[str] = []
            _append_target_bootstrap_commands(target_lines, spec, delim_suffix=f"_{idx}")
            lines.extend(
                [
                    f"# === Target {idx}/{rendered_count}: {spec['namespace']} ===",
                    "(",
                    "set -e",
                    *target_lines,
                    ")",
                    "if [ $? -ne 0 ]; then",
                    f'  printf "Bootstrap failed for target %s\\n" {shlex.quote(spec["namespace"])} >&2',
                    f"  FAILED_TARGETS+=({shlex.quote(spec['namespace'])})",
                    "fi",
                    "",
                ]
            )
        lines.extend(
            [
                'if [ "${#FAILED_TARGETS[@]}" -ne 0 ]; then',
                '  printf "Lens deployment bootstrap failed for: %s\\n" "${FAILED_TARGETS[*]}" >&2',
                "  exit 1",
                "fi",
                f"printf 'Lens deployment namespace bootstrap completed for {rendered_count} namespaces\\n'",
                "",
            ]
        )

    script = "\n".join(lines)
    _assert_no_secret_leak(script)
    primary_ns = rendered_specs[0]["namespace"] if rendered_specs else report["namespace"]
    return {
        "filename": filename,
        "scriptFilename": filename,
        "script": script,
        "instructions": instructions,
        "bootstrapDigest": combined_digest,
        "digest": combined_digest,
        "namespace": primary_ns,
        "namespaces": [item["namespace"] for item in target_entries],
        "target_namespaces": {item["key"]: item["namespace"] for item in target_entries},
        "clusterId": report["clusterId"],
        "identity": dict(identity),
        "adminOperations": [item["id"] for item in report["adminOperations"]],
        "marker": (
            target_entries[0]["marker"]
            if len(target_entries) == 1
            else {
                "namespace": primary_ns,
                "name": BOOTSTRAP_MARKER_NAME,
                "bootstrapDigest": combined_digest,
            }
        ),
        "eppServiceAccounts": list(report.get("eppServiceAccounts") or ()),
        "warnings": list(report["warnings"]),
        "targets": target_entries,
    }


async def generate_deployment_bootstrap_script(
    request: DeploymentPermissionCheckRequest,
    *,
    owner_user_id: str | None = None,
    runner: Any = None,
) -> dict[str, Any]:
    """Run SSAR preflight and render the Orchestration administrator bootstrap script for target namespace(s)."""
    report = await check_deployment_permissions(request, runner=runner)
    if request.targets:
        return _render_multi_target_bootstrap_script(request, report, owner_user_id=owner_user_id)
    prepared_req = request.prepared_request_id
    if not prepared_req and request.prepared_plan_id:
        prepared_req = (
            _resolve_prepared_plan_request_id(
                request.prepared_plan_id,
                cluster_id=report["clusterId"],
                namespace=report["namespace"],
                owner_user_id=owner_user_id,
            )
            or request.prepared_plan_id
        )
    return render_deployment_bootstrap_script(
        cluster_id=report["clusterId"],
        namespace=report["namespace"],
        previous_labels=_marker_namespace_labels(report.get("marker") or {}),
        identity=report["identity"],
        namespace_labels=report.get("namespaceLabels"),
        epp_service_accounts=report.get("eppServiceAccounts") or (),
        uses_router=bool(report.get("usesRouter")),
        uses_lws=bool(report.get("usesLws")),
        uses_storage=bool(report.get("usesStorage")),
        satellite_storage=report.get("satelliteStorage"),
        prepared_request_id=prepared_req,
        admin_operations=[item["id"] for item in report["adminOperations"]],
        warnings=report["warnings"],
        namespace_exists=bool(report.get("namespaceExists")),
        cluster_scoped_objects=report.get("clusterScopedObjects") or (),
        previous_cluster_rbac=(report.get("marker") or {}).get("clusterRbac"),
    )


def _prune_verified_bindings_locked(now: float) -> None:
    expired = [key for key, (_ns, expires_at) in _VERIFIED_NAMESPACES.items() if expires_at <= now]
    for key in expired:
        _VERIFIED_NAMESPACES.pop(key, None)


def record_verified_namespace(
    cluster_id: str,
    namespace: str,
    *,
    owner_user_id: str | None = None,
    agentic_deployment_run_id: str | None = None,
    deployment_name: str | None = None,
    prepared_plan_id: str | None = None,
    ttl_seconds: float = _VERIFIED_BINDING_TTL_SECONDS,
) -> None:
    """Record a verified target namespace for consumption on run start."""
    validated_ns = validate_deployment_namespace(namespace, cluster_id=cluster_id)
    owner_scope = owner_user_id or ""
    expires_at = time.monotonic() + max(ttl_seconds, 1.0)
    with _VERIFIED_BINDINGS_LOCK:
        _prune_verified_bindings_locked(time.monotonic())
        if agentic_deployment_run_id:
            _VERIFIED_NAMESPACES[(owner_scope, cluster_id, "agentic_run", agentic_deployment_run_id)] = (
                validated_ns,
                expires_at,
            )
        if prepared_plan_id:
            _VERIFIED_NAMESPACES[(owner_scope, cluster_id, "prepared_plan", prepared_plan_id)] = (
                validated_ns,
                expires_at,
            )
        if deployment_name:
            _VERIFIED_NAMESPACES[(owner_scope, cluster_id, "deployment_name", deployment_name)] = (
                validated_ns,
                expires_at,
            )


def _verified_namespace_keys(
    cluster_id: str,
    *,
    owner_user_id: str | None = None,
    agentic_deployment_run_id: str | None = None,
    deployment_name: str | None = None,
    prepared_plan_id: str | None = None,
) -> list[tuple[str, str, str, str]]:
    if not cluster_id:
        return []
    owner_scope = owner_user_id or ""
    keys: list[tuple[str, str, str, str]] = []
    if prepared_plan_id:
        keys.append((owner_scope, cluster_id, "prepared_plan", prepared_plan_id))
    if agentic_deployment_run_id:
        keys.append((owner_scope, cluster_id, "agentic_run", agentic_deployment_run_id))
    if deployment_name:
        keys.append((owner_scope, cluster_id, "deployment_name", deployment_name))
    return keys


def peek_verified_namespace(
    cluster_id: str,
    *,
    owner_user_id: str | None = None,
    agentic_deployment_run_id: str | None = None,
    deployment_name: str | None = None,
    prepared_plan_id: str | None = None,
) -> str | None:
    """Return the verified target namespace without popping it."""
    keys = _verified_namespace_keys(
        cluster_id,
        owner_user_id=owner_user_id,
        agentic_deployment_run_id=agentic_deployment_run_id,
        deployment_name=deployment_name,
        prepared_plan_id=prepared_plan_id,
    )
    if not keys:
        return None
    now = time.monotonic()
    with _VERIFIED_BINDINGS_LOCK:
        _prune_verified_bindings_locked(now)
        for key in keys:
            entry = _VERIFIED_NAMESPACES.get(key)
            if entry is not None:
                return entry[0]
    return None


def consume_verified_namespace(
    cluster_id: str,
    *,
    owner_user_id: str | None = None,
    agentic_deployment_run_id: str | None = None,
    deployment_name: str | None = None,
    prepared_plan_id: str | None = None,
) -> str | None:
    """Pop and return the verified target namespace for a single-case run start."""
    keys = _verified_namespace_keys(
        cluster_id,
        owner_user_id=owner_user_id,
        agentic_deployment_run_id=agentic_deployment_run_id,
        deployment_name=deployment_name,
        prepared_plan_id=prepared_plan_id,
    )
    if not keys:
        return None
    now = time.monotonic()
    with _VERIFIED_BINDINGS_LOCK:
        _prune_verified_bindings_locked(now)
        matched_ns: str | None = None
        for key in keys:
            entry = _VERIFIED_NAMESPACES.pop(key, None)
            if entry is not None and matched_ns is None:
                matched_ns = entry[0]
        if matched_ns is not None:
            for key in keys:
                entry = _VERIFIED_NAMESPACES.get(key)
                if entry is not None and entry[0] == matched_ns:
                    _VERIFIED_NAMESPACES.pop(key, None)
        return matched_ns


def clear_verified_namespaces() -> None:
    """Clear in-memory verified namespace bindings (for unit tests)."""
    with _VERIFIED_BINDINGS_LOCK:
        _VERIFIED_NAMESPACES.clear()


def _validate_expected_digest(raw_digest: str | None) -> str | None:
    if raw_digest is None or not raw_digest.strip():
        return None
    cleaned = _single_line_text(raw_digest, "expectedDigest", code="invalid_digest")
    if not _DIGEST_RE.fullmatch(cleaned):
        raise DeploymentCapabilityValidationError(
            "expectedDigest must be a valid 64-char SHA-256 hex digest", code="invalid_digest"
        )
    return cleaned


def _evaluate_bootstrap_target_verification(
    t_report: Mapping[str, Any],
    *,
    expected_digest: str | None,
) -> tuple[bool, str, dict[str, Any], list[str]]:
    namespace = str(t_report["namespace"])
    marker = dict(t_report["marker"])
    extra_warnings: list[str] = []

    stale_marker = marker.get("status") == "stale"
    stale_reason = marker.get("staleReason") if isinstance(marker.get("staleReason"), str) else None
    if marker.get("present"):
        contract = marker.get("bootstrapContract")
        pool_digest = marker.get("poolBootstrapDigest")
        if isinstance(contract, str) and contract and contract != BOOTSTRAP_CONTRACT_VERSION:
            stale_marker = True
            stale_reason = (
                f"The bootstrap marker for {namespace} was written by contract {contract}, "
                f"but this Lens requires contract {BOOTSTRAP_CONTRACT_VERSION}."
            )
        elif isinstance(pool_digest, str) and pool_digest and pool_digest != pool_bootstrap_digest(namespace):
            stale_marker = True
            stale_reason = f"The bootstrap marker for {namespace} does not match the current pool contract."
        elif not pool_digest and not contract:
            # Legacy marker written before the pool-level contract. Its full
            # digest is per-cluster/deployment and must not decide staleness;
            # judge the structural facts instead.
            uses_router = bool(t_report.get("usesRouter"))
            epp_applied = marker.get("eppAuthDelegator") == "applied"
            epp_scope = marker.get("eppSubjectScope")
            requested_sas = {str(item) for item in t_report.get("eppServiceAccounts") or () if str(item)}
            recorded_sas = {str(item) for item in marker.get("eppServiceAccounts") or () if str(item)}
            if uses_router and not epp_applied:
                stale_marker = True
                stale_reason = (
                    f"The bootstrap marker for {namespace} does not record the EPP system:auth-delegator grant."
                )
            elif (
                uses_router
                and epp_applied
                and epp_scope != "namespace_serviceaccounts"
                and requested_sas
                and not requested_sas <= recorded_sas
            ):
                stale_marker = True
                stale_reason = (
                    f"The bootstrap marker for {namespace} does not cover the EPP ServiceAccount(s) "
                    f"{', '.join(sorted(requested_sas))}."
                )
    if stale_marker:
        marker["status"] = "stale"
        marker["verified"] = False
        if stale_reason:
            marker["staleReason"] = stale_reason

    marker_ok = True
    if expected_digest is not None:
        marker_ok = bool(marker.get("present")) and not stale_marker
    elif marker.get("status") == "unconfirmed":
        marker_ok = bool(t_report["sufficient"])

    satellite = t_report.get("satelliteStorage") or {}
    satellite_ready = not satellite.get("volumeId") or bool(satellite.get("pvcBound"))
    if satellite.get("volumeId") and not satellite_ready:
        reason = str(satellite.get("reason") or "").strip()
        if _satellite_pvc_binding_pending(satellite):
            detail = reason or f"Satellite PVC {satellite.get('pvcName')} in {namespace} is still binding."
            extra_warnings.append(f"{detail} Re-check in a few seconds.")
        else:
            if not reason:
                reason = f"Satellite PVC {satellite.get('pvcName')} in {namespace} is not Bound."
            extra_warnings.append(
                f"{reason} Re-run the Orchestration administrator bootstrap script to reset and bind it."
            )
    verified = bool(t_report["sufficient"]) and marker_ok and not stale_marker and satellite_ready
    if verified:
        status = "verified"
    elif stale_marker:
        status = "stale"
    else:
        status = "pending"
    return verified, status, marker, extra_warnings


async def _verify_multi_target_deployment_bootstrap(
    request: DeploymentBootstrapVerifyRequest,
    *,
    owner_user_id: str | None = None,
    runner: Any = None,
) -> dict[str, Any]:
    """Re-check live SSAR and completion markers across multiple bootstrap targets."""
    _single_line_text(request.cluster_id, "cluster_id")
    targets = list(request.targets or ())
    top_expected = _validate_expected_digest(request.expected_digest)
    expected_by_idx: list[str | None] = []
    for target in targets:
        t_expected = _validate_expected_digest(target.expected_digest)
        if t_expected is None and len(targets) == 1:
            t_expected = top_expected
        expected_by_idx.append(t_expected)

    report = await check_deployment_permissions(request, runner=runner, wait_for_satellite_bind=True)
    target_reports = list(report.get("targets") or ())
    targets_by_key = {t.key.strip(): t for t in targets}
    dep_name_counts = Counter(
        t.deployment_name.strip() for t in targets if isinstance(t.deployment_name, str) and t.deployment_name.strip()
    )

    warnings = list(report["warnings"])
    target_results: list[dict[str, Any]] = []
    for idx, t_report in enumerate(target_reports):
        key = t_report["key"]
        req_target = targets_by_key[key]
        ns = t_report["namespace"]
        t_verified, t_status, t_marker, t_warnings = _evaluate_bootstrap_target_verification(
            t_report,
            expected_digest=expected_by_idx[idx],
        )
        warnings.extend(t_warnings)
        if t_verified:
            raw_dep_name = (
                req_target.deployment_name.strip()
                if isinstance(req_target.deployment_name, str) and req_target.deployment_name.strip()
                else None
            )
            unique_dep_name = (
                raw_dep_name if (raw_dep_name is not None and dep_name_counts[raw_dep_name] == 1) else None
            )
            record_verified_namespace(
                report["clusterId"],
                ns,
                owner_user_id=owner_user_id,
                agentic_deployment_run_id=request.agentic_deployment_run_id if len(targets) == 1 else None,
                deployment_name=unique_dep_name,
                prepared_plan_id=req_target.prepared_plan_id,
            )
        target_results.append(
            {
                "key": key,
                "namespace": ns,
                "verified": t_verified,
                "sufficient": bool(t_report["sufficient"]),
                "status": t_status,
                "bootstrapDigest": t_marker.get("bootstrapDigest"),
                "marker": t_marker,
                "remainingOperations": list(t_report["adminOperations"]),
                "missing": list(t_report["missing"]),
                "satelliteStorage": t_report.get("satelliteStorage"),
                "preparedPlanId": t_report.get("preparedPlanId"),
                "deploymentName": t_report.get("deploymentName"),
                "providerRef": t_report.get("providerRef"),
            }
        )

    warnings = list(dict.fromkeys(warnings))
    verified = all(item["verified"] for item in target_results)
    if verified:
        status = "verified"
        message = (
            f"Deployment namespace {target_results[0]['namespace']} is verified and ready."
            if len(target_results) == 1
            else f"All {len(target_results)} deployment namespaces are verified and ready."
        )
    elif any(item["status"] == "stale" for item in target_results):
        status = "stale"
        stale = [item for item in target_results if item["status"] == "stale"]
        stale_namespaces = ", ".join(item["namespace"] for item in stale)
        reasons = " ".join(
            str(
                (item.get("marker") or {}).get("staleReason")
                or f"Bootstrap marker for namespace {item['namespace']} is stale."
            )
            for item in stale
        )
        message = f"{reasons} Re-run the pool bootstrap script for {stale_namespaces} to refresh the marker."
    elif any(item["verified"] for item in target_results):
        status = "partial"
        verified_count = sum(1 for item in target_results if item["verified"])
        pending_namespaces = ", ".join(item["namespace"] for item in target_results if not item["verified"])
        message = (
            f"{verified_count} of {len(target_results)} namespaces verified; "
            f"remaining namespaces require Orchestration administrator bootstrap: {pending_namespaces}."
        )
    else:
        status = "pending"
        message = (
            f"Namespace {target_results[0]['namespace']} still requires Orchestration administrator bootstrap "
            "before deployment."
            if len(target_results) == 1
            else (
                f"{len(target_results)} namespaces still require Orchestration administrator "
                "bootstrap before deployment."
            )
        )

    if len(target_results) == 1:
        top_marker = target_results[0]["marker"]
    else:
        all_present = all(bool(item["marker"].get("present")) for item in target_results)
        any_stale = any(item["status"] == "stale" for item in target_results)
        top_marker = {
            "name": BOOTSTRAP_MARKER_NAME,
            "present": all_present,
            "status": "stale" if any_stale else ("completed" if all_present else status),
            "verified": verified,
        }

    return {
        "verified": verified,
        "sufficient": bool(report["sufficient"]),
        "status": status,
        "clusterId": report["clusterId"],
        "namespace": report["namespace"],
        "namespaces": [item["namespace"] for item in target_results],
        "target_namespaces": {item["key"]: item["namespace"] for item in target_results},
        "identity": report["identity"],
        "marker": top_marker,
        "remainingOperations": list(report["adminOperations"]),
        "missing": report["missing"],
        "warnings": warnings,
        "message": message,
        "targets": target_results,
    }


async def verify_deployment_bootstrap(
    request: DeploymentBootstrapVerifyRequest,
    *,
    owner_user_id: str | None = None,
    runner: Any = None,
) -> dict[str, Any]:
    """Re-check live SSAR and completion marker after Orchestration administrator bootstrap."""
    if request.targets:
        return await _verify_multi_target_deployment_bootstrap(
            request,
            owner_user_id=owner_user_id,
            runner=runner,
        )

    _single_line_text(request.cluster_id, "cluster_id")
    cleaned_expected = _validate_expected_digest(request.expected_digest)

    report = await check_deployment_permissions(request, runner=runner, wait_for_satellite_bind=True)
    remaining = list(report["adminOperations"])
    verified, status, marker, extra_warnings = _evaluate_bootstrap_target_verification(
        report,
        expected_digest=cleaned_expected,
    )
    warnings = [*report["warnings"], *extra_warnings]

    if verified:
        record_verified_namespace(
            report["clusterId"],
            report["namespace"],
            owner_user_id=owner_user_id,
            agentic_deployment_run_id=request.agentic_deployment_run_id,
            deployment_name=request.deployment_name,
            prepared_plan_id=request.prepared_plan_id,
        )
        message = f"Deployment namespace {report['namespace']} is verified and ready."
    elif status == "stale":
        base = marker.get("staleReason") or f"Bootstrap marker for namespace {report['namespace']} is stale."
        message = f"{base} Re-run the pool bootstrap script for {report['namespace']} to refresh the marker."
    else:
        message = (
            f"Namespace {report['namespace']} still requires Orchestration administrator bootstrap before deployment."
        )

    return {
        "verified": verified,
        "sufficient": bool(report["sufficient"]),
        "status": status,
        "clusterId": report["clusterId"],
        "namespace": report["namespace"],
        "identity": report["identity"],
        "marker": marker,
        "remainingOperations": remaining,
        "missing": report["missing"],
        "warnings": warnings,
        "satelliteStorage": report.get("satelliteStorage"),
        "message": message,
    }
