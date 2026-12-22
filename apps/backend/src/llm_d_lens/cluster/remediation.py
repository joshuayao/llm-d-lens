"""Render the Orchestration administrator operation script for a stored provisioning plan.

The script is the only Orchestration administrator artifact. It contains the plan's admin
operations and their readiness waits, writes the completion marker, and never
contains a Lens identity, kubeconfig, user secret, or Lens-local operation.
See ``docs/design/cluster-permission-preflight-design.md`` section 4.5.

This module is a pure generator plus a fail-closed chart-source resolver.
"""

from __future__ import annotations

import base64
import hashlib
import json
import os
import re
import shlex
import shutil
import subprocess
import tarfile
import tempfile
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from llm_d_lens.hardware.service import NFD_FEATURE_RULES_CRD
from llm_d_lens.infrastructure import yaml_dumps, yaml_dumps_all
from llm_d_lens.infrastructure.kubernetes import (
    extract_helm_upgrade_target,
    render_helm_pending_recovery_function,
    render_istio_webhook_preflight_function,
    render_node_schedulability_preflight_function,
)
from llm_d_lens.model_service.gateway_providers import (
    AGENTGATEWAY_API,
    AGENTGATEWAY_API_GROUP,
    ENVOY_GATEWAY_API,
    ENVOY_GATEWAY_API_GROUP,
    GATEWAY_PROVIDER_LABEL,
    MANAGED_LABEL,
    MANAGED_VALUE,
    _envoy_service,
    validate_istioctl_version,
)
from llm_d_lens.versions import gateway_provider_version

from .models import LENS_HELM_RELEASE_SELECTOR
from .operations import ChartCRDSource, NfdCoexistence, Operation, OperationApply, OperationWait
from .plan import ProvisioningPlan, plan_hash, plan_hash16

__all__ = [
    "PROTECTED_NAMESPACES",
    "AdminCleanupScript",
    "AdminOperationScript",
    "AdminScriptSourceUnavailableError",
    "AdminScriptValidationError",
    "CleanupOperation",
    "ResolvedChartCRDs",
    "cleanup_cluster_label_value",
    "cleanup_digest",
    "cleanup_marker_name",
    "cleanup_marker_reader_role_name",
    "gateway_operator_role_name",
    "lens_namespace_operator_role_name",
    "marker_reader_role_name",
    "monitoring_operator_role_name",
    "monitoring_operator_role_name_for_lens_namespace",
    "operator_role_name_for_namespace",
    "render_admin_cleanup_script",
    "render_admin_operations_script",
    "resolve_chart_crds",
    "validate_crd_yaml",
    "validate_field_manager",
]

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
    }
)

_NON_DELETABLE_CLEANUP_NAMESPACES = PROTECTED_NAMESPACES | frozenset(
    {"lens-gateway", "lens-monitoring", "llm-d-bench-storage", "lens-storage"}
)

_CLEANUP_KIND_SPECS: dict[str, tuple[str, str | None]] = {
    "namespace": ("namespace", None),
    "namespace-contents": ("__namespace_contents__", None),
    "namespace-claim": ("__namespace_claim__", None),
    "crd": ("crd", None),
    "helm_release": ("helm_release", None),
    "clusterrole": ("clusterrole", None),
    "clusterrolebinding": ("clusterrolebinding", None),
    "role": ("role", None),
    "rolebinding": ("rolebinding", None),
    "secret": ("secret", None),
    "secret-if-unowned": ("secret", None),
    "configmap": ("configmap", None),
    "configmap-selector": ("__configmap_selector__", None),
    "service": ("service", None),
    "servicemonitor.monitoring.coreos.com": ("servicemonitor.monitoring.coreos.com", None),
    "endpoints": ("endpoints", None),
    "daemonset.apps": ("daemonset.apps", None),
    "gateway.gateway.networking.k8s.io": (
        "gateway.gateway.networking.k8s.io",
        "gateways.gateway.networking.k8s.io",
    ),
    "gateway-if-owned": (
        "gateway.gateway.networking.k8s.io",
        "gateways.gateway.networking.k8s.io",
    ),
    "envoyproxy.gateway.envoyproxy.io": (
        "envoyproxy.gateway.envoyproxy.io",
        "envoyproxies.gateway.envoyproxy.io",
    ),
    "clienttrafficpolicy.gateway.envoyproxy.io": (
        "clienttrafficpolicy.gateway.envoyproxy.io",
        "clienttrafficpolicies.gateway.envoyproxy.io",
    ),
    "securitypolicy.gateway.envoyproxy.io": (
        "securitypolicy.gateway.envoyproxy.io",
        "securitypolicies.gateway.envoyproxy.io",
    ),
    "agentgatewaypolicy.agentgateway.dev": (
        "agentgatewaypolicy.agentgateway.dev",
        "agentgatewaypolicies.agentgateway.dev",
    ),
    "agentgatewayparameters.agentgateway.dev": (
        "agentgatewayparameters.agentgateway.dev",
        "agentgatewayparameters.agentgateway.dev",
    ),
    "envoyfilter.networking.istio.io": (
        "envoyfilter.networking.istio.io",
        "envoyfilters.networking.istio.io",
    ),
    "destinationrule.networking.istio.io": (
        "destinationrule.networking.istio.io",
        "destinationrules.networking.istio.io",
    ),
}

_CLUSTER_SCOPED_CLEANUP_KINDS = frozenset({"namespace", "clusterrole", "clusterrolebinding", "crd"})

_OPERATION_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
_DNS1123_LABEL = re.compile(r"^[a-z0-9]([-a-z0-9]*[a-z0-9])?$")
_RESOURCE_TARGET = re.compile(r"^[a-z][a-z0-9.-]*/[A-Za-z0-9][A-Za-z0-9._-]*$")
_FORBIDDEN_MANIFEST_KINDS = frozenset(
    {
        "ClusterRole",
        "ClusterRoleBinding",
        "Secret",
        "ServiceAccount",
        "ServiceAccountToken",
    }
)
_DEFAULT_CHART_CACHE = Path.home() / ".cache" / "lens" / "admin-script-charts"


class AdminScriptValidationError(ValueError):
    """An admin operation cannot be rendered safely."""


class AdminScriptSourceUnavailableError(RuntimeError):
    """A pinned chart source could not be resolved; no script is emitted."""

    code = "admin_script_source_unavailable"

    def __init__(self, message: str) -> None:
        super().__init__(f"{self.code}: {message}")


@dataclass(frozen=True)
class ResolvedChartCRDs:
    """Materialized CRD YAML and the digest of the chart archive it came from."""

    yaml: str
    digest: str


@dataclass(frozen=True)
class AdminOperationScript:
    """The generated admin script and the metadata returned to the caller."""

    filename: str
    script: str
    instructions: str
    plan_hash: str
    admin_operations: tuple[str, ...]
    marker: dict[str, str]
    warnings: tuple[str, ...]
    source_digests: Mapping[str, str]


ChartResolver = Callable[[ChartCRDSource], ResolvedChartCRDs]


def _text(value: str, field: str) -> str:
    if not isinstance(value, str) or not value or "\x00" in value or "\n" in value or "\r" in value:
        raise AdminScriptValidationError(f"{field} must be a non-empty single-line string")
    return value


def _quote(value: str, field: str = "value") -> str:
    return shlex.quote(_text(value, field))


def _validate_cluster_id(cluster_id: str) -> str:
    value = _text(cluster_id, "cluster id")
    if len(value) > 128 or not _OPERATION_ID.fullmatch(value):
        raise AdminScriptValidationError("cluster id must be a simple identifier")
    return value


def _validate_operation_id(operation_id: str) -> str:
    value = _text(operation_id, "operation id")
    if len(value) > 128 or not _OPERATION_ID.fullmatch(value):
        raise AdminScriptValidationError(f"operation id {value!r} is invalid")
    return value


def validate_field_manager(value: str) -> str:
    """Validate a Kubernetes server-side apply field-manager identifier."""
    return _validate_operation_id(value)


def _validate_namespace(value: str, field: str) -> str:
    text = _text(value, field)
    if len(text) > 63 or not _DNS1123_LABEL.fullmatch(text):
        raise AdminScriptValidationError(f"{field} must be a DNS-1123 label")
    return text


def _validate_resource_name(value: str, field: str) -> str:
    text = _text(value, field)
    if len(text) > 253:
        raise AdminScriptValidationError(f"{field} must be a valid DNS-1123 subdomain")
    for label in text.split("."):
        if not label or len(label) > 63 or not _DNS1123_LABEL.fullmatch(label):
            raise AdminScriptValidationError(f"{field} must be a valid DNS-1123 subdomain")
    return text


def _validate_target(value: str, field: str) -> str:
    text = _text(value, field)
    if not _RESOURCE_TARGET.fullmatch(text):
        raise AdminScriptValidationError(f"{field} must look like kind/name")
    return text


def _validate_selector(value: str, field: str) -> str:
    text = _text(value, field)
    if "'" in text or "`" in text or "$" in text:
        raise AdminScriptValidationError(f"{field} contains unsupported shell characters")
    return text


def _validate_manifest(manifest: Mapping[str, Any], operation_id: str) -> None:
    kind = str(manifest.get("kind") or "")
    if kind == "List":
        items = manifest.get("items")
        if not isinstance(items, list):
            raise AdminScriptValidationError(f"admin operation {operation_id!r} has a List without items")
        for item in items:
            if not isinstance(item, Mapping):
                raise AdminScriptValidationError(f"admin operation {operation_id!r} has a non-object List item")
            _validate_manifest(item, operation_id)
        return
    if kind in _FORBIDDEN_MANIFEST_KINDS:
        raise AdminScriptValidationError(f"admin operation {operation_id!r} must not embed a handoff {kind} object")
    metadata = manifest.get("metadata")
    if metadata is not None:
        if not isinstance(metadata, Mapping):
            raise AdminScriptValidationError(f"admin operation {operation_id!r} has invalid metadata")
        for key in ("name", "namespace"):
            if key in metadata and metadata[key] is not None:
                _text(str(metadata[key]), f"manifest metadata.{key}")


def _validate_crd(manifest: Mapping[str, Any], operation_id: str) -> None:
    if manifest.get("kind") == "List":
        raise AdminScriptValidationError(f"admin operation {operation_id!r} must not use a List for chart CRDs")
    if manifest.get("apiVersion") != "apiextensions.k8s.io/v1" or manifest.get("kind") != "CustomResourceDefinition":
        raise AdminScriptValidationError(
            f"admin operation {operation_id!r} chart subdir contains a non-CRD {manifest.get('kind')!r}"
        )
    _validate_manifest(manifest, operation_id)


def _yaml_documents(manifests: Iterable[Mapping[str, Any]], operation_id: str) -> str:
    documents = list(manifests)
    if not documents:
        raise AdminScriptValidationError(f"admin operation {operation_id!r} has no manifests")
    for document in documents:
        if not isinstance(document, Mapping):
            raise AdminScriptValidationError(f"admin operation {operation_id!r} has a non-object manifest")
        _validate_manifest(document, operation_id)
    rendered = yaml_dumps_all(documents, sort_keys=False, default_flow_style=False)
    if not rendered.strip():
        raise AdminScriptValidationError(f"admin operation {operation_id!r} rendered empty YAML")
    return rendered


def _validate_yaml_text(yaml_text: str, operation_id: str, *, crds_only: bool = False) -> None:
    if not isinstance(yaml_text, str):
        raise AdminScriptValidationError(f"admin operation {operation_id!r} has invalid YAML")
    try:
        documents = [document for document in yaml.safe_load_all(yaml_text) if document is not None]
    except yaml.YAMLError as error:
        raise AdminScriptValidationError(f"admin operation {operation_id!r} has invalid YAML: {error}") from error
    if not documents:
        raise AdminScriptValidationError(f"admin operation {operation_id!r} has empty YAML")
    for document in documents:
        if not isinstance(document, Mapping):
            raise AdminScriptValidationError(f"admin operation {operation_id!r} has a non-object YAML document")
        if crds_only:
            _validate_crd(document, operation_id)
        else:
            _validate_manifest(document, operation_id)


def validate_crd_yaml(yaml_text: str, operation_id: str) -> None:
    """Validate that ``yaml_text`` contains only safe v1 CustomResourceDefinition documents."""
    _validate_yaml_text(yaml_text, operation_id, crds_only=True)


def _heredoc_name(prefix: str, operation_id: str) -> str:
    digest = hashlib.sha256(operation_id.encode("utf-8")).hexdigest()[:12].upper()
    return f"{prefix}_{digest}"


def _apply_flags(apply: OperationApply, *, field_manager: str | None = None, namespace: str | None = None) -> str:
    args = ["kubectl", "apply"]
    options = apply.apply_options
    if options is not None and options.server_side:
        args.append("--server-side")
    if options is not None and options.force_conflicts:
        args.append("--force-conflicts")
    if field_manager:
        args.append(f"--field-manager={validate_field_manager(field_manager)}")
    if options is not None and options.timeout_seconds > 0:
        args.append(f"--timeout={int(options.timeout_seconds)}s")
    if namespace:
        args.extend(["--namespace", _validate_namespace(namespace, "apply namespace")])
    return shlex.join(args)


def _base64_file(
    lines: list[str],
    *,
    variable: str,
    filename: str,
    content: str,
    operation_id: str,
) -> None:
    delimiter = _heredoc_name("LENS_BASE64", operation_id)
    encoded = base64.b64encode(content.encode("utf-8")).decode("ascii")
    lines.append(f'{variable}="$TMP_DIR/{filename}"')
    lines.append(f"base64 -d >\"${{{variable}}}\" <<'{delimiter}'")
    for chunk in (encoded[index : index + 76] for index in range(0, len(encoded), 76)):
        lines.append(chunk)
    lines.append(delimiter)
    lines.append(f'chmod 600 "${{{variable}}}"')


def _render_yaml_apply(
    lines: list[str],
    *,
    operation_id: str,
    yaml_text: str,
    apply: OperationApply,
    field_manager: str | None = None,
) -> None:
    if apply.apply_options is not None and apply.apply_options.delete_before_apply:
        raise AdminScriptValidationError(
            f"admin operation {operation_id!r} uses delete_before_apply; admin scripts never delete existing objects"
        )
    safe_id = hashlib.sha256(operation_id.encode("utf-8")).hexdigest()[:12]
    variable = f"LENS_YAML_{safe_id.upper()}"
    _base64_file(
        lines,
        variable=variable,
        filename=f"manifests-{safe_id}.yaml",
        content=yaml_text,
        operation_id=operation_id,
    )
    apply_flags = _apply_flags(apply, field_manager=field_manager, namespace=apply.namespace)
    if apply.create_if_absent:
        namespace = apply.namespace
        if not namespace:
            for document in yaml.safe_load_all(yaml_text):
                if isinstance(document, Mapping) and document.get("kind") == "Namespace":
                    metadata = document.get("metadata") or {}
                    namespace = str(metadata.get("name") or "") or None
                    break
        if not namespace:
            raise AdminScriptValidationError(
                f"admin operation {operation_id!r} uses create_if_absent without a namespace"
            )
        q_ns = _quote(namespace, "namespace")
        lines.append(f"if ! kubectl get namespace {q_ns} >/dev/null 2>&1; then")
        lines.append(f'  {apply_flags} -f "${{{variable}}}"')
        lines.append(f"  printf '%s|created\\n' {q_ns} >> \"$TMP_DIR/namespaces-created\"")
        lines.append("else")
        lines.append(f"  printf '%s|existing\\n' {q_ns} >> \"$TMP_DIR/namespaces-created\"")
        lines.append("fi")
        return
    lines.append(f'{apply_flags} -f "${{{variable}}}"')


def _render_uid_yaml_apply(
    lines: list[str],
    *,
    operation_id: str,
    yaml_text: str,
    apply: OperationApply,
    field_manager: str | None = None,
) -> None:
    """Apply YAML after substituting ``__LENS_GATEWAY_UID__`` at runtime."""
    if apply.apply_options is not None and apply.apply_options.delete_before_apply:
        raise AdminScriptValidationError(
            f"admin operation {operation_id!r} uses delete_before_apply; admin scripts never delete existing objects"
        )
    safe_id = hashlib.sha256(operation_id.encode("utf-8")).hexdigest()[:12]
    variable = f"LENS_YAML_{safe_id.upper()}"
    _base64_file(
        lines,
        variable=variable,
        filename=f"manifests-{safe_id}.yaml",
        content=yaml_text,
        operation_id=operation_id,
    )
    apply_flags = _apply_flags(apply, field_manager=field_manager, namespace=apply.namespace)
    lines.append(f'sed "s/__LENS_GATEWAY_UID__/$GATEWAY_UID/g" "${{{variable}}}" | {apply_flags} -f -')


def _target_parts(target: str, field: str) -> tuple[str, str]:
    text = _validate_target(target, field)
    kind, name = text.split("/", 1)
    return kind, name


def _namespace_arg(namespace: str | None) -> str:
    if not namespace:
        return ""
    return f" --namespace {_quote(_validate_namespace(namespace, 'wait namespace'), 'namespace')}"


def _timeout_arg(timeout_seconds: int) -> str:
    if timeout_seconds <= 0:
        raise AdminScriptValidationError("wait timeout must be positive")
    return f" --timeout={int(timeout_seconds)}s"


_NODEPORT_CAPABLE_PROVIDERS = frozenset({"istio", "envoy-ai-gateway", "agentgateway"})
_KNOWN_GATEWAY_PROVIDERS = _NODEPORT_CAPABLE_PROVIDERS | frozenset({"gke"})


def _classify_gateway_controller(controller_name: str) -> str:
    lowered = controller_name.strip().lower()
    if "istio" in lowered:
        return "istio"
    if "envoyproxy" in lowered or "envoy-ai-gateway" in lowered:
        return "envoy-ai-gateway"
    if "agentgateway" in lowered:
        return "agentgateway"
    if "gke" in lowered:
        return "gke"
    return "unknown"


def _classify_gateway_class(class_name: str) -> str:
    lowered = class_name.strip().lower()
    if lowered in _KNOWN_GATEWAY_PROVIDERS:
        return lowered
    if lowered.startswith("gke"):
        return "gke"
    return "unknown"


def detect_gateway_provider_from_payload(gateway_obj: Mapping[str, Any] | None) -> str | None:
    """Detect the gateway provider from a ``Gateway`` manifest or live JSON object."""
    if not isinstance(gateway_obj, Mapping):
        return None
    metadata = gateway_obj.get("metadata")
    labels = metadata.get("labels") if isinstance(metadata, Mapping) else None
    if isinstance(labels, Mapping):
        provider_label = str(labels.get(GATEWAY_PROVIDER_LABEL) or "").strip().lower()
        if provider_label:
            return provider_label if provider_label in _KNOWN_GATEWAY_PROVIDERS else "unknown"
    spec = gateway_obj.get("spec")
    if isinstance(spec, Mapping):
        class_name = str(spec.get("gatewayClassName") or "").strip()
        if class_name:
            return _classify_gateway_class(class_name)
    return None


def detect_gateway_provider_from_manifests(manifests: Iterable[Any]) -> str | None:
    """Detect the gateway provider from ``operation.apply.manifests``, or ``None`` if inconclusive."""
    docs = [doc for doc in manifests if isinstance(doc, Mapping)]
    for document in docs:
        if document.get("kind") != "GatewayClass":
            continue
        spec = document.get("spec")
        controller = str((spec.get("controllerName") if isinstance(spec, Mapping) else "") or "").strip()
        if controller:
            return _classify_gateway_controller(controller)
    for document in docs:
        if document.get("kind") != "Gateway":
            continue
        detected = detect_gateway_provider_from_payload(document)
        if detected is not None:
            return detected
    return None


def _valid_node_port(value: Any) -> int | None:
    if type(value) is int and 30000 <= value <= 32767:
        return value
    return None


def _extract_node_port_from_ports(ports: Any) -> int | None:
    if not isinstance(ports, list):
        return None
    for entry in ports:
        if isinstance(entry, Mapping):
            port = _valid_node_port(entry.get("nodePort"))
            if port is not None:
                return port
    return None


def _referenced_parameters_name(docs: list[Mapping[str, Any]], expected_kind: str) -> str | None:
    for document in docs:
        if document.get("kind") != "Gateway":
            continue
        spec = document.get("spec")
        infra = spec.get("infrastructure") if isinstance(spec, Mapping) else None
        ref = infra.get("parametersRef") if isinstance(infra, Mapping) else None
        if isinstance(ref, Mapping) and ref.get("kind") == expected_kind:
            name = str(ref.get("name") or "").strip()
            if name:
                return name
    return None


def _manifest_metadata_name(document: Mapping[str, Any]) -> Any:
    metadata = document.get("metadata")
    return metadata.get("name") if isinstance(metadata, Mapping) else None


def gateway_manifest_service_config(
    manifests: Iterable[Any],
    provider: str | None,
) -> tuple[str | None, int | None]:
    """Return ``(service_type, node_port)`` configured in ``manifests`` for ``provider``."""
    docs = [doc for doc in manifests if isinstance(doc, Mapping)]
    if provider == "istio":
        ref_name = _referenced_parameters_name(docs, "ConfigMap")
        for document in docs:
            if document.get("kind") != "ConfigMap":
                continue
            if ref_name is not None and _manifest_metadata_name(document) != ref_name:
                continue
            data = document.get("data")
            if not isinstance(data, Mapping):
                continue
            service = data.get("service")
            if not isinstance(service, str):
                continue
            service_type: str | None = None
            node_port: int | None = None
            try:
                parsed = yaml.safe_load(service)
            except yaml.YAMLError:
                parsed = None
            if isinstance(parsed, Mapping):
                spec = parsed.get("spec")
                if isinstance(spec, Mapping):
                    raw_type = str(spec.get("type") or "").strip()
                    if raw_type:
                        service_type = raw_type
                    node_port = _extract_node_port_from_ports(spec.get("ports"))
            if service_type is None:
                type_match = re.search(r"type:\s*([A-Za-z]+)", service)
                if type_match is not None:
                    service_type = type_match.group(1)
            if node_port is None:
                port_match = re.search(r"nodePort:\s*(\d+)", service)
                if port_match is not None:
                    node_port = _valid_node_port(int(port_match.group(1)))
            if service_type is not None or node_port is not None:
                return service_type, node_port
        return None, None
    if provider == "envoy-ai-gateway":
        ref_name = _referenced_parameters_name(docs, "EnvoyProxy")
        for document in docs:
            if document.get("kind") != "EnvoyProxy":
                continue
            if ref_name is not None and _manifest_metadata_name(document) != ref_name:
                continue
            spec = document.get("spec")
            provider_cfg = spec.get("provider") if isinstance(spec, Mapping) else None
            kube_cfg = provider_cfg.get("kubernetes") if isinstance(provider_cfg, Mapping) else None
            envoy_svc = kube_cfg.get("envoyService") if isinstance(kube_cfg, Mapping) else None
            if not isinstance(envoy_svc, Mapping):
                continue
            raw_type = str(envoy_svc.get("type") or "").strip() or None
            patch = envoy_svc.get("patch")
            patch_value = patch.get("value") if isinstance(patch, Mapping) else None
            patch_spec = patch_value.get("spec") if isinstance(patch_value, Mapping) else None
            patch_ports = patch_spec.get("ports") if isinstance(patch_spec, Mapping) else None
            node_port = _extract_node_port_from_ports(patch_ports)
            if raw_type is not None or node_port is not None:
                return raw_type, node_port
        return None, None
    if provider == "agentgateway":
        ref_name = _referenced_parameters_name(docs, "AgentgatewayParameters")
        for document in docs:
            if document.get("kind") != "AgentgatewayParameters":
                continue
            if ref_name is not None and _manifest_metadata_name(document) != ref_name:
                continue
            spec = document.get("spec")
            service_cfg = spec.get("service") if isinstance(spec, Mapping) else None
            service_spec = service_cfg.get("spec") if isinstance(service_cfg, Mapping) else None
            if not isinstance(service_spec, Mapping):
                continue
            raw_type = str(service_spec.get("type") or "").strip() or None
            node_port = _extract_node_port_from_ports(service_spec.get("ports"))
            if raw_type is not None or node_port is not None:
                return raw_type, node_port
        return None, None
    return None, None


def gateway_backing_service_query(provider: str, gateway_name: str, namespace: str) -> tuple[str, str] | None:
    """Return ``(service_namespace, label_selector)`` for the Gateway's data-plane Service."""
    if provider in {"istio", "agentgateway"}:
        return namespace, f"gateway.networking.k8s.io/gateway-name={gateway_name}"
    if provider == "envoy-ai-gateway":
        return (
            namespace,
            f"gateway.envoyproxy.io/owning-gateway-name={gateway_name},"
            f"gateway.envoyproxy.io/owning-gateway-namespace={namespace}",
        )
    return None


def gateway_nodeport_fallback_spec(
    provider: str,
    gateway_name: str,
    namespace: str,
    node_port: int | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Build ``(resource_manifest, gateway_patch_dict)`` to switch a Gateway to NodePort."""
    safe_gateway_name = _validate_resource_name(gateway_name, "gateway name")
    safe_namespace = _validate_namespace(namespace, "gateway namespace")
    valid_port = _valid_node_port(node_port)
    if node_port is not None and valid_port is None:
        raise AdminScriptValidationError(
            f"gateway nodePort must be an integer between 30000 and 32767, got {node_port!r}"
        )
    if provider == "istio":
        resource_name = _validate_resource_name(f"{safe_gateway_name}-config", "gateway fallback resource name")
        service_lines = ["spec:", "  type: NodePort"]
        if valid_port is not None:
            service_lines.extend(["  ports:", "  - name: http", "    port: 80", f"    nodePort: {valid_port}"])
        resource_doc: dict[str, Any] = {
            "apiVersion": "v1",
            "kind": "ConfigMap",
            "metadata": {"name": resource_name, "namespace": safe_namespace},
            "data": {"service": "\n".join(service_lines) + "\n"},
        }
        ref = {"group": "", "kind": "ConfigMap", "name": resource_name}
    elif provider == "envoy-ai-gateway":
        resource_name = _validate_resource_name(f"{safe_gateway_name}-proxy", "gateway fallback resource name")
        resource_doc = {
            "apiVersion": ENVOY_GATEWAY_API,
            "kind": "EnvoyProxy",
            "metadata": {"name": resource_name, "namespace": safe_namespace},
            "spec": {
                "provider": {
                    "type": "Kubernetes",
                    "kubernetes": {"envoyService": _envoy_service("NodePort", valid_port)},
                }
            },
        }
        ref = {"group": ENVOY_GATEWAY_API_GROUP, "kind": "EnvoyProxy", "name": resource_name}
    elif provider == "agentgateway":
        resource_name = _validate_resource_name(f"{safe_gateway_name}-params", "gateway fallback resource name")
        service_spec: dict[str, Any] = {"type": "NodePort"}
        if valid_port is not None:
            service_spec["ports"] = [{"name": "http", "port": 80, "nodePort": valid_port}]
        resource_doc = {
            "apiVersion": AGENTGATEWAY_API,
            "kind": "AgentgatewayParameters",
            "metadata": {"name": resource_name, "namespace": safe_namespace},
            "spec": {"service": {"spec": service_spec}},
        }
        ref = {"group": AGENTGATEWAY_API_GROUP, "kind": "AgentgatewayParameters", "name": resource_name}
    else:
        raise AdminScriptValidationError(f"gateway provider {provider!r} does not support NodePort fallback")
    patch_dict = {"spec": {"infrastructure": {"parametersRef": ref}}}
    return resource_doc, patch_dict


def _render_gateway_port_marker_lines(
    provider: str,
    name: str,
    namespace: str,
    pinned_node_port: int | None,
) -> list[str]:
    """Record the real data-plane NodePort (and a node address) in the marker.

    The Envoy data-plane Service can live in the controller namespace, which a
    non-admin edit identity cannot read, so the administrator script discovers it
    cluster-wide by label and writes the port into the completion marker. When
    the Service is unreadable the EnvoyProxy-pinned NodePort Lens applied is the
    fallback.
    """
    safe_name = _validate_resource_name(name, "gateway name")
    safe_namespace = _validate_namespace(namespace, "gateway namespace")
    if provider == "envoy-ai-gateway":
        selector = (
            f"gateway.envoyproxy.io/owning-gateway-name={safe_name},"
            f"gateway.envoyproxy.io/owning-gateway-namespace={safe_namespace}"
        )
        namespace_flag = "-A"
    else:
        selector = f"gateway.networking.k8s.io/gateway-name={safe_name}"
        namespace_flag = f"--namespace {_quote(safe_namespace, 'gateway namespace')}"
    q_selector = _quote(_validate_selector(selector, "gateway service selector"), "gateway service selector")
    svc_pair_jsonpath = _quote(
        '{.items[0].metadata.namespace}{"/"}{.items[0].metadata.name}',
        "gateway service jsonpath",
    )
    node_port_jsonpath = _quote(
        '{range .spec.ports[*]}{.port}:{.nodePort}{"\\n"}{end}',
        "gateway service port jsonpath",
    )
    node_jsonpath = _quote(
        '{range .items[*]}{.metadata.name}{"|"}'
        '{.status.conditions[?(@.type=="Ready")].status}{"|"}'
        '{.status.addresses[?(@.type=="InternalIP")].address}{"|"}'
        '{.status.addresses[?(@.type=="ExternalIP")].address}{"|"}'
        '{.spec.unschedulable}{"\\n"}{end}',
        "node jsonpath",
    )
    endpoint_nodes_jsonpath = _quote(
        '{range .subsets[*].addresses[*]}{.nodeName}{"\\n"}{end}',
        "endpoint node jsonpath",
    )
    worker_selector = _quote("!node-role.kubernetes.io/control-plane", "worker node selector")
    ready_node_jsonpath = _quote(
        '{range .items[*]}{.status.addresses[?(@.type=="InternalIP")].address}{"\\n"}{end}',
        "node jsonpath",
    )
    lines = [
        'GATEWAY_PORT=""',
        'GATEWAY_NODE_ADDRESS=""',
        'gw_svc_ns=""',
        'gw_svc_name=""',
        'gw_endpoint_nodes=""',
        'gw_worker_int=""',
        (
            f'gw_svc_pair="$(kubectl get svc {namespace_flag} -l {q_selector} '
            f'-o jsonpath={svc_pair_jsonpath} 2>/dev/null || true)"'
        ),
        'if [[ -n "$gw_svc_pair" ]]; then',
        '  gw_svc_ns="${gw_svc_pair%%/*}"',
        '  gw_svc_name="${gw_svc_pair#*/}"',
        "fi",
        'if [[ -n "$gw_svc_name" ]]; then',
        (
            '  gw_marker_node_port="$(kubectl get svc "$gw_svc_name" -n "$gw_svc_ns" '
            f"-o jsonpath={node_port_jsonpath} 2>/dev/null "
            '| awk -F: \'$1=="80" && $2 ~ /^[0-9]+$/ {print $2; exit}\' || true)"'
        ),
        '  if [[ -n "$gw_marker_node_port" ]]; then GATEWAY_PORT="$gw_marker_node_port"; fi',
        '  gw_etp="$(kubectl get svc "$gw_svc_name" -n "$gw_svc_ns" '
        "-o jsonpath='{.spec.externalTrafficPolicy}' 2>/dev/null || true)\"",
        '  if [[ "$gw_etp" == "Local" ]]; then',
        '    gw_endpoint_nodes="$(kubectl get endpoints "$gw_svc_name" -n "$gw_svc_ns" '
        f'-o jsonpath={endpoint_nodes_jsonpath} 2>/dev/null || true)"',
        "  fi",
        "fi",
    ]
    if pinned_node_port is not None:
        valid_pinned = _valid_node_port(pinned_node_port)
        if valid_pinned is not None:
            lines.append(f'if [[ -z "$GATEWAY_PORT" ]]; then GATEWAY_PORT={valid_pinned}; fi')
    lines.extend(
        [
            'if [[ -n "$gw_endpoint_nodes" ]]; then',
            "  while IFS='|' read -r n_name n_ready n_int n_ext n_unsched; do",
            '    n_int="${n_int%% *}"',
            '    n_ext="${n_ext%% *}"',
            '    [[ "$n_ready" == "True" ]] || continue',
            '    if [[ "$n_unsched" == "true" || "$n_unsched" == "True" ]]; then continue; fi',
            '    if grep -qxF -- "$n_name" <<< "$gw_endpoint_nodes"; then',
            '      GATEWAY_NODE_ADDRESS="${n_int:-$n_ext}"',
            "      break",
            "    fi",
            f"  done < <(kubectl get nodes -o jsonpath={node_jsonpath} 2>/dev/null || true)",
            "fi",
            'if [[ -z "$GATEWAY_NODE_ADDRESS" ]]; then',
            "  while IFS='|' read -r n_name n_ready n_int n_ext n_unsched; do",
            '    n_int="${n_int%% *}"',
            '    n_ext="${n_ext%% *}"',
            '    [[ "$n_ready" == "True" ]] || continue',
            '    if [[ "$n_unsched" == "true" || "$n_unsched" == "True" ]]; then continue; fi',
            '    if [[ -z "$gw_worker_int" ]]; then gw_worker_int="${n_int:-$n_ext}"; fi',
            f"  done < <(kubectl get nodes -l {worker_selector} -o jsonpath={node_jsonpath} 2>/dev/null || true)",
            "fi",
            'if [[ -z "$GATEWAY_NODE_ADDRESS" && -n "$gw_worker_int" ]]; then',
            '  GATEWAY_NODE_ADDRESS="$gw_worker_int"',
            "fi",
            'if [[ -z "$GATEWAY_NODE_ADDRESS" ]]; then',
            (
                f'  gw_marker_node_address="$(kubectl get nodes -o jsonpath={ready_node_jsonpath} '
                "2>/dev/null | awk 'NF {print; exit}' || true)\""
            ),
            '  if [[ -n "$gw_marker_node_address" ]]; then GATEWAY_NODE_ADDRESS="$gw_marker_node_address"; fi',
            "fi",
        ]
    )
    return lines


def _render_gateway_programmed_wait(wait: OperationWait, operation: Operation) -> list[str]:
    """Wait for Gateway.Programmed, retrying NodePort-capable providers on missing LoadBalancer."""
    base = _render_wait(wait)
    provider = detect_gateway_provider_from_manifests(operation.apply.manifests)
    if provider not in _NODEPORT_CAPABLE_PROVIDERS:
        return base
    explicit_service_type, node_port = gateway_manifest_service_config(operation.apply.manifests, provider)
    target = _validate_target(wait.target, "wait target")
    kind, name = _target_parts(target, "wait target")
    if kind != "gateway":
        return base
    _validate_resource_name(name, "gateway name")
    namespace = _validate_namespace(wait.namespace or "", "namespace")
    marker_lines = _render_gateway_port_marker_lines(provider, name, namespace, node_port)
    if explicit_service_type and explicit_service_type.lower() in {"nodeport", "clusterip"}:
        return [*base, *marker_lines]
    timeout_seconds = int(wait.timeout_seconds)
    if timeout_seconds <= 0:
        raise AdminScriptValidationError("wait timeout must be positive")
    svc_query = gateway_backing_service_query(provider, name, namespace)
    if svc_query is None:
        return [*base, *marker_lines]
    svc_namespace, svc_selector = svc_query
    _validate_namespace(svc_namespace, "gateway service namespace")
    _validate_selector(svc_selector, "gateway service selector")
    resource_doc, patch_dict = gateway_nodeport_fallback_spec(provider, name, namespace, node_port)
    _validate_resource_name(str(resource_doc["metadata"]["name"]), "gateway fallback resource name")
    resource_yaml = yaml_dumps(resource_doc, sort_keys=False, default_flow_style=False, width=4096)
    resource_yaml_lines = resource_yaml.rstrip("\n").splitlines()
    patch_json = json.dumps(patch_dict, separators=(",", ":"))
    q_target = _quote(target, "wait target")
    ns_arg = _namespace_arg(namespace)
    q_svc_ns = _quote(svc_namespace, "gateway service namespace")
    q_svc_selector = _quote(svc_selector, "gateway service selector")
    q_reason_jp = _quote('jsonpath={.status.conditions[?(@.type=="Programmed")].reason}', "jsonpath")
    q_message_jp = _quote('jsonpath={.status.conditions[?(@.type=="Programmed")].message}', "jsonpath")
    q_accepted_jp = _quote('jsonpath={.status.conditions[?(@.type=="Accepted")].status}', "jsonpath")
    q_svc_type_jp = _quote("jsonpath={.items[0].spec.type}", "jsonpath")
    q_svc_ingress_jp = _quote("jsonpath={.items[0].status.loadBalancer.ingress}", "jsonpath")
    svc_query_prefix = f"kubectl get svc -l {q_svc_selector} --namespace {q_svc_ns}"
    return [
        f"gw_deadline=$((SECONDS + {timeout_seconds}))",
        "gw_programmed=0",
        "gw_nodeport_retried=0",
        "gw_lb_pending=0",
        "while (( SECONDS < gw_deadline )); do",
        "  gw_remaining=$((gw_deadline - SECONDS))",
        "  (( gw_remaining > 0 )) || break",
        "  gw_slice=$(( gw_remaining < 15 ? gw_remaining : 15 ))",
        f"  if kubectl wait --for=condition=Programmed {q_target}{ns_arg} "
        '--timeout="${gw_slice}s" >/dev/null 2>&1; then',
        "    gw_programmed=1",
        "    break",
        "  fi",
        "  if (( ! gw_nodeport_retried )); then",
        f'    gw_reason="$(kubectl get {q_target}{ns_arg} -o {q_reason_jp} 2>/dev/null || true)"',
        f'    gw_accepted="$(kubectl get {q_target}{ns_arg} -o {q_accepted_jp} 2>/dev/null || true)"',
        "    gw_fallback_trigger=0",
        '    if [[ "$gw_reason" == "AddressNotAssigned" ]]; then',
        "      gw_fallback_trigger=1",
        '    elif [[ "$gw_accepted" == "True" ]]; then',
        f'      gw_svc_type="$({svc_query_prefix} -o {q_svc_type_jp} 2>/dev/null || true)"',
        f'      gw_svc_ingress="$({svc_query_prefix} -o {q_svc_ingress_jp} 2>/dev/null || true)"',
        '      if [[ "$gw_svc_type" == "LoadBalancer" && '
        '( -z "$gw_svc_ingress" || "$gw_svc_ingress" == "[]" ) ]]; then',
        "        gw_lb_pending=$((gw_lb_pending + 1))",
        "        if (( gw_lb_pending >= 2 )); then",
        "          gw_fallback_trigger=1",
        "        fi",
        "      else",
        "        gw_lb_pending=0",
        "      fi",
        "    else",
        "      gw_lb_pending=0",
        "    fi",
        "    if (( gw_fallback_trigger )); then",
        "      printf 'Gateway has no address (%s); retrying with NodePort...\\n' "
        '"${gw_reason:-LoadBalancerPending}" >&2',
        f"      kubectl apply{ns_arg} -f - <<'LENS_GATEWAY_NODEPORT'",
        *resource_yaml_lines,
        "LENS_GATEWAY_NODEPORT",
        f"      kubectl patch {q_target}{ns_arg} --type=merge -p {_quote(patch_json, 'gateway patch')}",
        "      gw_nodeport_retried=1",
        f"      gw_deadline=$((SECONDS + {timeout_seconds}))",
        "      continue",
        "    fi",
        "  fi",
        "  sleep 1",
        "done",
        "if (( ! gw_programmed )); then",
        f'  gw_reason="$(kubectl get {q_target}{ns_arg} -o {q_reason_jp} 2>/dev/null || true)"',
        f'  gw_message="$(kubectl get {q_target}{ns_arg} -o {q_message_jp} 2>/dev/null || true)"',
        f'  die "Timed out waiting for {target} to be Programmed '
        '(reason: ${gw_reason:-unknown}${gw_message:+: $gw_message})"',
        "fi",
        *marker_lines,
    ]


def _validate_driver_name_token(value: str, field: str) -> str:
    text = _text(value, field)
    if not _OPERATION_ID.fullmatch(text):
        raise AdminScriptValidationError(f"{field} contains invalid DaemonSet name characters")
    return text.lower()


def _driver_ready_clauses(target: str) -> list[str]:
    groups = [item.strip() for item in _text(target, "driver-status target").split(";") if item.strip()]
    if not groups:
        raise AdminScriptValidationError("driver-status wait has no matchers")
    clauses: list[str] = []
    for group in groups:
        pairs = [pair.strip() for pair in group.split(",") if pair.strip()]
        if not pairs:
            continue
        namespace_flag = "--all-namespaces"
        labels: list[str] = []
        awk_predicates = ["NF==3", "$2+0>0", "$3+0>=$2+0"]
        for pair in pairs:
            _validate_selector(pair, "driver-status selector")
            if "=" not in pair:
                raise AdminScriptValidationError(f"driver-status matcher {pair!r} must look like key=value")
            key, value = pair.split("=", 1)
            if not key or not value:
                raise AdminScriptValidationError(f"driver-status matcher {pair!r} must have non-empty key and value")
            if key == "namespace":
                ns = _validate_namespace(value, "driver-status namespace")
                namespace_flag = f"--namespace {_quote(ns, 'driver-status namespace')}"
            elif key == "label":
                if "=" not in value:
                    raise AdminScriptValidationError(f"driver-status label matcher {value!r} must look like k=v")
                labels.append(_validate_selector(value, "driver-status label"))
            elif key == "name":
                exact = _validate_driver_name_token(value, "driver-status name")
                awk_predicates.append(f'tolower($1)=="{exact}"')
            elif key == "name_contains":
                substr = _validate_driver_name_token(value, "driver-status name_contains")
                awk_predicates.append(f'index(tolower($1), "{substr}")>0')
            else:
                labels.append(_validate_selector(pair, "driver-status selector"))
        label_flag = f" -l {_quote(','.join(labels), 'driver-status selector')}" if labels else ""
        awk_expr = " && ".join(awk_predicates)
        jsonpath = _quote(
            '{range .items[*]}{.metadata.name}{"\\t"}'
            '{.status.desiredNumberScheduled}{"\\t"}{.status.numberReady}{"\\n"}{end}',
            "jsonpath",
        )
        clauses.append(
            f"(kubectl get daemonsets {namespace_flag}{label_flag} "
            f"-o jsonpath={jsonpath} "
            f"2>/dev/null || true) | awk -F '\\t' '{awk_expr} {{found=1}} END{{exit !found}}'"
        )
    if not clauses:
        raise AdminScriptValidationError("driver-status wait has no matchers")
    return clauses


def _render_wait(wait: OperationWait, *, namespace_expr: str | None = None) -> list[str]:
    kind = wait.kind
    if namespace_expr is not None and kind != "helm":
        raise AdminScriptValidationError(f"dynamic wait namespace is only supported for helm waits, not {kind!r}")
    timeout = _timeout_arg(wait.timeout_seconds)
    namespace = f" --namespace {namespace_expr}" if namespace_expr is not None else _namespace_arg(wait.namespace)
    if kind in {"rollout", "crd-established", "pvc-bound", "job-complete", "gateway-programmed", "kubectl-wait"}:
        if kind == "rollout":
            target = _validate_target(wait.target, "rollout target")
            return [f"kubectl rollout status {_quote(target, 'rollout target')}{namespace}{timeout}"]
        if kind == "pvc-bound":
            target = _validate_target(wait.target, "pvc target")
            return [
                "kubectl wait --for='jsonpath={.status.phase}=Bound' "
                f"{_quote(target, 'pvc target')}{namespace}{timeout}"
            ]
        if kind == "job-complete" and wait.target.startswith("jobs-by-label/"):
            selector = _validate_selector(wait.target.removeprefix("jobs-by-label/"), "job selector")
            return [
                "kubectl wait --for=condition=Complete "
                f"--selector={_quote(selector, 'job selector')} jobs{namespace}{timeout}"
            ]
        if kind == "kubectl-wait":
            target = _validate_target(wait.target, "wait target")
            return [f"kubectl wait --for=condition=Ready {_quote(target, 'wait target')}{namespace}{timeout}"]
        condition = "Programmed" if kind == "gateway-programmed" else "Established"
        if kind == "job-complete":
            condition = "Complete"
        target = _validate_target(wait.target, "wait target")
        return [f"kubectl wait --for=condition={condition} {_quote(target, 'wait target')}{namespace}{timeout}"]
    if kind == "node-label":
        selector = _validate_selector(wait.target, "node label selector")
        return [
            f"deadline=$((SECONDS+{int(wait.timeout_seconds)}))",
            f'until [[ -n "$(kubectl get nodes -l {_quote(selector, "node label selector")} '
            '-o name 2>/dev/null)" ]]; do',
            '  (( SECONDS < deadline )) || die "Timed out waiting for the node label"',
            "  sleep 5",
            "done",
        ]
    if kind == "driver-status":
        clauses = _driver_ready_clauses(wait.target)
        condition = " || ".join(clauses)
        return [
            f"deadline=$((SECONDS+{int(wait.timeout_seconds)}))",
            "ready=0",
            "while (( SECONDS < deadline )); do",
            f"  if {condition}; then",
            "    ready=1",
            "    break",
            "  fi",
            "  sleep 5",
            "done",
            '(( ready )) || die "Timed out waiting for the driver DaemonSet status"',
        ]
    if kind == "helm":
        release = _text(wait.target, "helm release")
        return [f"helm status {_quote(release, 'helm release')}{namespace} >/dev/null"]
    raise AdminScriptValidationError(f"unsupported admin wait kind {kind!r}")


_NFD_SCAN_JSONPATH = (
    r'{range .items[*]}{.metadata.namespace}{"\t"}{.metadata.name}{"\t"}{.spec.replicas}{"\t"}'
    r'{.metadata.labels.app\.kubernetes\.io/name}{"\t"}{.metadata.labels.role}{"\t"}{.metadata.labels.app}{"\t"}'
    r'{.metadata.labels.app\.kubernetes\.io/component}{"\t"}{.metadata.labels.app\.kubernetes\.io/instance}{"\t"}'
    r'{.metadata.labels.release}{"\t"}{.metadata.annotations.meta\.helm\.sh/release-name}{"\t"}'
    r'{.metadata.annotations.meta\.helm\.sh/release-namespace}{"\n"}{end}'
)
_NFD_DETECT_AWK = (
    "BEGIN { ext=0; bun=0 } "
    "{ ns=$1; name=tolower($2); rep=$3; "
    "app_name=tolower($4); role=tolower($5); app=tolower($6); comp=tolower($7); "
    "inst=$8; rel=$9; helm_rel=$10; helm_ns=$11; "
    'if (rep=="0") next; '
    'is_master=((app_name=="node-feature-discovery" && role=="master") || '
    'app=="nfd-master" || '
    '(comp=="master" && (index(name,"nfd")>0 || index(name,"node-feature-discovery")>0 || '
    'app_name=="node-feature-discovery")) || '
    "name ~ /^(.*-)?(nfd|node-feature-discovery)-master$/); "
    "if (!is_master) next; "
    "owned=0; "
    "if (ns==rel_ns) { "
    'if (helm_rel!="") { owned=(helm_rel==rel_name && (helm_ns=="" || helm_ns==rel_ns)) } '
    'else if (inst!="") { owned=(inst==rel_name) } '
    'else if (rel!="") { owned=(rel==rel_name) } '
    'else if (rel_name!="" && index(name, tolower(rel_name) "-") == 1) { owned=1 } '
    "} "
    "if (owned) bun=1; else ext=1 } "
    'END { printf "%d %d\\n", ext, bun }'
)


def _validate_helm_values_mapping(values: Mapping[str, Any], operation_id: str) -> str:
    if not isinstance(values, Mapping) or not values:
        raise AdminScriptValidationError(f"admin operation {operation_id!r} has empty Helm values override")
    rendered = yaml_dumps(dict(values), sort_keys=False, default_flow_style=False)
    _text_stripped(rendered, f"{operation_id} Helm values override")
    parsed = yaml.safe_load(rendered)
    if not isinstance(parsed, Mapping):
        raise AdminScriptValidationError(f"admin operation {operation_id!r} Helm values override must be a mapping")
    return rendered


def _render_nfd_detection(
    lines: list[str],
    *,
    operation_id: str,
    coexistence: NfdCoexistence,
) -> tuple[str, str]:
    release_name = _validate_resource_name(coexistence.release_name, "nfd coexistence release_name")
    release_namespace = _validate_namespace(coexistence.release_namespace, "nfd coexistence release_namespace")
    safe_id = hashlib.sha256(operation_id.encode("utf-8")).hexdigest()[:12]
    upper_id = safe_id.upper()
    scan_var = f"LENS_NFD_SCAN_{upper_id}"
    state_var = f"LENS_NFD_STATE_{upper_id}"
    ext_var = f"LENS_EXT_NFD_{upper_id}"
    bun_var = f"LENS_BUN_NFD_{upper_id}"
    jsonpath = _quote(_NFD_SCAN_JSONPATH, "nfd jsonpath")
    lines.append(f'{scan_var}="$TMP_DIR/nfd-scan-{safe_id}.tsv"')
    lines.append(f'kubectl get deployments --all-namespaces -o jsonpath={jsonpath} > "${{{scan_var}}}"')
    lines.append(f'kubectl get daemonsets --all-namespaces -o jsonpath={jsonpath} >> "${{{scan_var}}}"')
    lines.append(
        f"{state_var}=\"$(awk -F '\\t' -v rel_name={_quote(release_name, 'release name')} "
        f"-v rel_ns={_quote(release_namespace, 'release namespace')} "
        f'{_quote(_NFD_DETECT_AWK, "nfd awk")} "${{{scan_var}}}")"'
    )
    lines.append(f'read -r {ext_var} {bun_var} <<< "${{{state_var}}}"')
    return ext_var, bun_var


def _render_helm_command_with_nfd_coexistence(
    apply: OperationApply,
    operation_id: str,
    *,
    ext_var: str,
    coexistence: NfdCoexistence,
    namespace_expr: str | None = None,
) -> list[str]:
    if apply.stdin is None:
        raise AdminScriptValidationError(f"admin helm operation {operation_id!r} must use values stdin")
    base_lines = _render_command(apply, operation_id, namespace_expr=namespace_expr)
    if len(base_lines) < 2:
        raise AdminScriptValidationError(f"admin helm operation {operation_id!r} must use values stdin")
    setup_lines = base_lines[:-1]
    base_helm_cmd = base_lines[-1]

    safe_id = hashlib.sha256(operation_id.encode("utf-8")).hexdigest()[:12]
    upper_id = safe_id.upper()
    rules_var = f"LENS_NFD_RULES_{upper_id}"
    disable_var = f"LENS_NFD_DISABLE_{upper_id}"
    crd_var = f"LENS_NFD_CRD_{upper_id}"

    lines = list(setup_lines)
    if coexistence.feature_rules:
        rules_yaml = _yaml_documents(coexistence.feature_rules, operation_id)
        _base64_file(
            lines,
            variable=rules_var,
            filename=f"nfd-rules-{safe_id}.yaml",
            content=rules_yaml,
            operation_id=f"{operation_id}:nfd-rules",
        )
    if coexistence.disable_values:
        disable_yaml = _validate_helm_values_mapping(coexistence.disable_values, operation_id)
        _base64_file(
            lines,
            variable=disable_var,
            filename=f"nfd-disable-{safe_id}.yaml",
            content=disable_yaml,
            operation_id=f"{operation_id}:nfd-disable",
        )
    if coexistence.feature_rules:
        lines.append(f"if (( {ext_var} )); then")
        lines.append(
            f'  {crd_var}="$(kubectl get customresourcedefinitions.apiextensions.k8s.io '
            f'{NFD_FEATURE_RULES_CRD} --ignore-not-found -o name)"'
        )
        lines.append(f'  if [[ -n "${{{crd_var}}}" ]]; then')
        lines.append(f'    kubectl apply -f "${{{rules_var}}}"')
        lines.append("  else")
        lines.append(
            f"    printf 'Warning: CRD {NFD_FEATURE_RULES_CRD} not found; skipping NodeFeatureRule apply.\\n' >&2"
        )
        lines.append("  fi")
        lines.append("fi")
    if coexistence.disable_values:
        lines.append(f"if (( {ext_var} )); then")
        lines.append(f'  {base_helm_cmd} --values "${{{disable_var}}}"')
        lines.append("else")
        lines.append(f"  {base_helm_cmd}")
        lines.append("fi")
    else:
        lines.append(base_helm_cmd)
    return lines


def _resolve_command_tool(apply: OperationApply, operation_id: str, argv: list[str]) -> str | None:
    if apply.kind != "command":
        if apply.tool is not None or apply.tool_version is not None:
            raise AdminScriptValidationError(
                f"admin operation {operation_id!r} does not support tool resolution for apply kind {apply.kind!r}"
            )
        return None
    tool = apply.tool
    tool_version = apply.tool_version
    if tool is None:
        if tool_version is not None:
            raise AdminScriptValidationError(f"admin operation {operation_id!r} specifies tool_version without tool")
        if argv[0] == "istioctl":
            raw_version = gateway_provider_version("istio")
            if not isinstance(raw_version, str):
                raise AdminScriptValidationError(
                    f"admin operation {operation_id!r} has invalid istioctl version {raw_version!r}"
                )
            try:
                return validate_istioctl_version(raw_version)
            except ValueError as error:
                raise AdminScriptValidationError(
                    f"admin operation {operation_id!r} has invalid istioctl version {raw_version!r}: {error}"
                ) from error
        return None
    if tool != "istioctl":
        raise AdminScriptValidationError(f"admin operation {operation_id!r} requires unsupported tool {tool!r}")
    if argv[0] != "istioctl":
        raise AdminScriptValidationError(
            f"admin operation {operation_id!r} tool {tool!r} does not match command {argv[0]!r}"
        )
    if not isinstance(tool_version, str):
        raise AdminScriptValidationError(
            f"admin operation {operation_id!r} has invalid {tool} version {tool_version!r}"
        )
    try:
        return validate_istioctl_version(tool_version)
    except ValueError as error:
        raise AdminScriptValidationError(
            f"admin operation {operation_id!r} has invalid {tool} version {tool_version!r}: {error}"
        ) from error


def _istio_readiness_lines() -> list[str]:
    """Wait for the installed istiod Service endpoints and its validator config."""
    return r"""lens_wait_istiod_ready() {
  local ns="$1" svc="$2" timeout="${LENS_ISTIOD_READY_TIMEOUT_SECONDS:-120}"
  local deadline=$((SECONDS + timeout)) endpoints="" validator="istio-validator-$1"
  local endpoint_path='{range .subsets[*]}{.addresses[*].ip}{" "}{end}'
  while (( SECONDS < deadline )); do
    endpoints="$(kubectl get endpoints "$svc" -n "$ns" -o "jsonpath=$endpoint_path" 2>/dev/null || true)"
    if [[ -n "${endpoints// /}" ]] && kubectl get validatingwebhookconfiguration "$validator" >/dev/null 2>&1; then
      return 0
    fi
    sleep 2
  done
  die "Istio did not become ready in namespace $ns within ${timeout}s: \
Service $svc has no endpoints or $validator does not exist"
}""".splitlines()


def _istioctl_helper_lines() -> list[str]:
    return [
        'LENS_ISTIOCTL_BIN=""',
        'LENS_ISTIOCTL_STAGED=""',
        "trap 'exit 130' INT",
        "trap 'exit 143' TERM",
        "",
        "_lens_istioctl_cache_safe() {",
        '  local cache_parent="$1" cache_root="$2" version="$3" p=""',
        '  if [[ -n "$cache_parent" && -L "$cache_parent" ]]; then',
        "    return 1",
        "  fi",
        "  for p in \\",
        '    "$cache_root" \\',
        '    "${cache_root}/tools" \\',
        '    "${cache_root}/tools/istioctl" \\',
        '    "${cache_root}/tools/istioctl/${version}" \\',
        '    "${cache_root}/tools/istioctl/${version}/istioctl"; do',
        '    if [[ -L "$p" ]]; then',
        "      return 1",
        "    fi",
        "  done",
        "  return 0",
        "}",
        "",
        "ensure_istioctl() {",
        '  local version="$1"',
        '  LENS_ISTIOCTL_BIN=""',
        '  local path_istioctl=""',
        '  if path_istioctl="$(command -v istioctl 2>/dev/null)"; then',
        '    local version_out=""',
        '    version_out="$("$path_istioctl" version --remote=false 2>/dev/null || true)"',
        '    if [[ -n "$version_out" ]] && awk -v ver="$version" \'',
        '      BEGIN { found = 0; re = "[0-9A-Za-z._-]" }',
        "      {",
        "        line = $0",
        "        n = length(ver)",
        "        while ((idx = index(line, ver)) > 0) {",
        '          before = (idx == 1) ? "" : substr(line, idx - 1, 1)',
        "          after = substr(line, idx + n, 1)",
        '          if ((before == "" || before !~ re) && (after == "" || after !~ re)) {',
        "            found = 1",
        "          }",
        "          line = substr(line, idx + 1)",
        "        }",
        "      }",
        "      END { exit (found ? 0 : 1) }",
        '    \' <<< "$version_out"; then',
        '      LENS_ISTIOCTL_BIN="$path_istioctl"',
        "      return 0",
        "    fi",
        "  fi",
        '  local cache_base="" cache_parent="" cache_root="" cache_dir="" cache_bin="" cache_unsafe=0',
        '  if [[ -n "${LENS_CACHE_DIR:-}" ]]; then',
        '    cache_base="$LENS_CACHE_DIR"',
        '    while [[ "$cache_base" == */ && "$cache_base" != "/" ]]; do cache_base="${cache_base%/}"; done',
        '    cache_root="$cache_base"',
        '  elif [[ -n "${XDG_CACHE_HOME:-}" ]]; then',
        '    cache_base="$XDG_CACHE_HOME"',
        '    while [[ "$cache_base" == */ && "$cache_base" != "/" ]]; do cache_base="${cache_base%/}"; done',
        '    cache_parent="$cache_base"',
        '    cache_root="${cache_base}/lens"',
        '  elif [[ -n "${HOME:-}" ]]; then',
        '    cache_base="$HOME"',
        '    while [[ "$cache_base" == */ && "$cache_base" != "/" ]]; do cache_base="${cache_base%/}"; done',
        '    cache_parent="${cache_base}/.cache"',
        '    cache_root="${cache_parent}/lens"',
        "  fi",
        '  if [[ -n "$cache_root" ]]; then',
        '    if [[ "$cache_base" != /* || "$cache_base" == "/" ]]; then',
        "      cache_unsafe=1",
        "    else",
        '      case "$cache_base" in',
        "        */..|*/../*) cache_unsafe=1 ;;",
        "      esac",
        "    fi",
        '    cache_dir="${cache_root}/tools/istioctl/${version}"',
        '    cache_bin="${cache_dir}/istioctl"',
        '    if (( ! cache_unsafe )) && _lens_istioctl_cache_safe "$cache_parent" "$cache_root" "$version"; then',
        '      if [[ -f "$cache_bin" && ! -L "$cache_bin" && -s "$cache_bin" && -x "$cache_bin" ]]; then',
        '        LENS_ISTIOCTL_BIN="$cache_bin"',
        "        return 0",
        "      fi",
        "    else",
        "      cache_unsafe=1",
        "    fi",
        "  fi",
        '  local os_name="" arch_name=""',
        '  case "$(uname -s)" in',
        '    Linux) os_name="linux" ;;',
        '    Darwin) os_name="osx" ;;',
        "  esac",
        '  case "$(uname -m)" in',
        '    x86_64|amd64) arch_name="amd64" ;;',
        '    aarch64|arm64) arch_name="arm64" ;;',
        '    armv7*) arch_name="armv7" ;;',
        "  esac",
        '  local url="https://github.com/istio/istio/releases/download/'
        '${version}/istioctl-${version}-${os_name:-unknown}-${arch_name:-unknown}.tar.gz"',
        '  local archive="${TMP_DIR}/istioctl-${version}.tar.gz"',
        '  local extract_dir="${TMP_DIR}/istioctl-extract-${version}"',
        '  local extracted="${extract_dir}/istioctl"',
        "  local extract_ok=0",
        '  if [[ -n "$os_name" && -n "$arch_name" ]]; then',
        "    local downloaded=0",
        "    if command -v curl >/dev/null 2>&1; then",
        '      if curl -fsSL --retry 3 --proto \'=https\' --tlsv1.2 -o "$archive" "$url"; then',
        "        downloaded=1",
        "      fi",
        "    elif command -v wget >/dev/null 2>&1; then",
        '      local wget_help=""',
        '      wget_help="$(wget --help 2>&1 || true)"',
        '      if [[ "$wget_help" == *"--https-only"* ]]; then',
        '        if wget -q --https-only -O "$archive" "$url"; then',
        "          downloaded=1",
        "        fi",
        '      elif wget -q -O "$archive" "$url"; then',
        "        downloaded=1",
        "      fi",
        "    fi",
        '    if (( downloaded )) && [[ -s "$archive" ]]; then',
        '      local archive_list="" member="" unsafe_entry=0 line=""',
        '      if archive_list="$(tar -tzf "$archive" 2>/dev/null)"; then',
        "        while IFS= read -r line; do",
        '          [[ -z "$line" ]] && continue',
        '          case "$line" in',
        "            /*|..|../*|*/..|*/../*|*\\\\*)",
        "              unsafe_entry=1",
        "              break",
        "              ;;",
        "          esac",
        '          if [[ "$line" == "istioctl" || "$line" == "./istioctl" ]]; then',
        '            if [[ -n "$member" ]]; then',
        "              unsafe_entry=1",
        "              break",
        "            fi",
        '            member="$line"',
        "          fi",
        '        done <<< "$archive_list"',
        '        if (( ! unsafe_entry )) && [[ -n "$member" ]]; then',
        '          rm -rf -- "$extract_dir"',
        '          if mkdir -p -- "$extract_dir" 2>/dev/null \\',
        '            && tar -xOzf "$archive" -- "$member" > "$extracted" 2>/dev/null \\',
        '            && [[ -f "$extracted" && ! -L "$extracted" && -s "$extracted" ]] \\',
        '            && chmod 700 -- "$extracted" 2>/dev/null; then',
        "            extract_ok=1",
        "          else",
        '            rm -f -- "$extracted" 2>/dev/null || true',
        "          fi",
        "        fi",
        "      fi",
        "    fi",
        "  fi",
        "  if (( extract_ok )); then",
        '    if [[ -n "$cache_root" ]]; then',
        "      if (( ! cache_unsafe )) \\",
        '        && _lens_istioctl_cache_safe "$cache_parent" "$cache_root" "$version" \\',
        '        && mkdir -p -- "$cache_dir" 2>/dev/null \\',
        '        && _lens_istioctl_cache_safe "$cache_parent" "$cache_root" "$version" \\',
        '        && [[ -d "$cache_dir" && -w "$cache_dir" && ! -L "$cache_bin" && ! -d "$cache_bin" ]]; then',
        '        local staged=""',
        '        if staged="$(mktemp "${cache_dir}/.istioctl.XXXXXX" 2>/dev/null)"; then',
        '          LENS_ISTIOCTL_STAGED="$staged"',
        '          if cp -- "$extracted" "$staged" 2>/dev/null \\',
        '            && chmod 700 -- "$staged" 2>/dev/null \\',
        '            && [[ ! -L "$cache_bin" && ! -d "$cache_bin" ]] \\',
        '            && mv -f -- "$staged" "$cache_bin" 2>/dev/null; then',
        '            LENS_ISTIOCTL_STAGED=""',
        '            LENS_ISTIOCTL_BIN="$cache_bin"',
        "            return 0",
        "          fi",
        '          rm -f -- "$staged" 2>/dev/null || true',
        '          LENS_ISTIOCTL_STAGED=""',
        "        fi",
        "      fi",
        "      printf 'Warning: could not cache istioctl %s at %s; using temporary binary.\\n'"
        ' "$version" "$cache_dir" >&2',
        "    fi",
        '    if mkdir -p -- "${TMP_DIR}/bin" 2>/dev/null \\',
        '      && mv -f -- "$extracted" "${TMP_DIR}/bin/istioctl" 2>/dev/null \\',
        '      && chmod 700 -- "${TMP_DIR}/bin/istioctl" 2>/dev/null; then',
        '      LENS_ISTIOCTL_BIN="${TMP_DIR}/bin/istioctl"',
        "      return 0",
        "    fi",
        "  fi",
        '  if [[ -n "$path_istioctl" ]]; then',
        "    printf 'Warning: could not download istioctl %s; using existing istioctl at %s.\\n'"
        ' "$version" "$path_istioctl" >&2',
        '    LENS_ISTIOCTL_BIN="$path_istioctl"',
        "    return 0",
        "  fi",
        '  die "istioctl ${version} is not installed and could not be downloaded from ${url};'
        ' install istioctl ${version} on PATH and re-run."',
        "}",
    ]


_HELM_NAMESPACE_PLACEHOLDER = "__LENS_HELM_NAMESPACE_TARGET__"
_HELM_STDIN_PLACEHOLDER = "__LENS_STDIN_FILE__"


def _helm_namespace_argv(argv: list[str], placeholder: str) -> list[str]:
    """Return a copy of helm ``argv`` with its namespace value replaced by ``placeholder``.

    When the command has no namespace flag at all, append one so a dynamic
    target namespace cannot diverge from the release guard that checked it.
    """
    rewritten = list(argv)
    found = False
    for index, argument in enumerate(rewritten):
        if argument in {"--namespace", "-n"} and index + 1 < len(rewritten):
            rewritten[index + 1] = placeholder
            found = True
        elif argument.startswith("--namespace="):
            rewritten[index] = "--namespace=" + placeholder
            found = True
        elif argument.startswith("-n="):
            rewritten[index] = "-n=" + placeholder
            found = True
    if not found:
        rewritten.extend(["--namespace", placeholder])
    return rewritten


def _helm_argv_has_explicit_namespace(argv: tuple[str, ...] | list[str]) -> bool:
    return any(argument in {"--namespace", "-n"} or argument.startswith(("--namespace=", "-n=")) for argument in argv)


def _render_command(
    apply: OperationApply,
    operation_id: str,
    *,
    namespace_expr: str | None = None,
) -> list[str]:
    if not apply.argv:
        raise AdminScriptValidationError(f"admin command operation {operation_id!r} has no argv")
    argv = [_text(argument, "command argument") for argument in apply.argv]
    if namespace_expr is not None and argv[0] != "helm":
        raise AdminScriptValidationError(
            f"admin operation {operation_id!r} cannot override the namespace of a non-helm command"
        )
    istioctl_version = _resolve_command_tool(apply, operation_id, argv)
    helm_target: tuple[str, str] | None = None
    if argv[0] == "helm":
        if any(argument.startswith("--set") for argument in argv[1:]):
            raise AdminScriptValidationError(f"admin helm operation {operation_id!r} must use --values, never --set")
        if argv[1:3] != ["upgrade", "--install"]:
            raise AdminScriptValidationError(f"admin helm operation {operation_id!r} must use 'helm upgrade --install'")
        helm_target = extract_helm_upgrade_target(argv)
        if helm_target is None:
            raise AdminScriptValidationError(
                f"admin helm operation {operation_id!r} must specify a valid Helm release and namespace"
            )
        _validate_resource_name(helm_target[0], "helm release")
        _validate_namespace(helm_target[1], "helm namespace")
    lines: list[str] = []
    if istioctl_version is not None:
        lines.append(f"ensure_istioctl {shlex.quote(istioctl_version)}")
        command_str = '"$LENS_ISTIOCTL_BIN"' if len(argv) == 1 else f'"$LENS_ISTIOCTL_BIN" {shlex.join(argv[1:])}'
    elif namespace_expr is not None:
        command_str = shlex.join(_helm_namespace_argv(argv, _HELM_NAMESPACE_PLACEHOLDER))
        command_str = command_str.replace(shlex.quote(_HELM_NAMESPACE_PLACEHOLDER), namespace_expr)
    else:
        command_str = shlex.join(argv)
    if apply.stdin is None:
        if helm_target is not None:
            release, namespace = helm_target
            namespace_arg = namespace_expr if namespace_expr is not None else _quote(namespace, "helm namespace")
            lines.append(f"recover_pending_helm_release {_quote(release, 'helm release')} {namespace_arg}")
        lines.append(command_str)
        return lines
    stdin = _text_stripped(apply.stdin, f"{operation_id} stdin")
    if argv == ["bash", "-s"]:
        delimiter = _heredoc_name("LENS_SCRIPT", operation_id)
        if "\r" not in stdin and delimiter not in stdin.splitlines():
            lines.append(f"bash -s <<'{delimiter}'")
            lines.extend(stdin.splitlines())
            lines.append(delimiter)
            return lines
    safe_id = hashlib.sha256(operation_id.encode("utf-8")).hexdigest()[:12]
    variable = f"LENS_STDIN_{safe_id.upper()}"
    _base64_file(
        lines,
        variable=variable,
        filename=f"stdin-{safe_id}",
        content=stdin,
        operation_id=operation_id,
    )
    if argv[0] == "helm":
        if not any(argv[index] in {"--values", "-f"} and argv[index + 1] == "-" for index in range(len(argv) - 1)):
            raise AdminScriptValidationError(
                f"admin helm operation {operation_id!r} must read stdin through --values -"
            )
        if helm_target is not None:
            release, namespace = helm_target
            namespace_arg = namespace_expr if namespace_expr is not None else _quote(namespace, "helm namespace")
            lines.append(f"recover_pending_helm_release {_quote(release, 'helm release')} {namespace_arg}")
        stdin_indexes = {
            index for index in range(1, len(argv)) if argv[index] == "-" and argv[index - 1] in {"--values", "-f"}
        }
        rewritten = (
            _helm_namespace_argv(argv, _HELM_NAMESPACE_PLACEHOLDER) if namespace_expr is not None else list(argv)
        )
        for index in stdin_indexes:
            rewritten[index] = _HELM_STDIN_PLACEHOLDER
        command = shlex.join(rewritten).replace(shlex.quote(_HELM_STDIN_PLACEHOLDER), f'"${{{variable}}}"')
        if namespace_expr is not None:
            command = command.replace(shlex.quote(_HELM_NAMESPACE_PLACEHOLDER), namespace_expr)
        lines.append(command)
    else:
        lines.append(f'{command_str} < "${{{variable}}}"')
    return lines


def _text_stripped(value: str, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise AdminScriptValidationError(f"{field} must be non-empty")
    if "\x00" in value:
        raise AdminScriptValidationError(f"{field} contains a NUL byte")
    return value


def _operation_applies_istio_cr(operation: Operation) -> bool:
    """Whether the operation applies a networking.istio.io / security.istio.io object."""
    for document in operation.apply.manifests:
        if not isinstance(document, Mapping):
            continue
        api_version = str(document.get("apiVersion") or "")
        if api_version.startswith(("networking.istio.io/", "security.istio.io/")):
            return True
    return False


def _order_admin_operations(
    operations: Iterable[Operation],
    admin_operation_ids: tuple[str, ...],
    completed_operation_ids: Iterable[str] = (),
) -> list[Operation]:
    ids = set(admin_operation_ids)
    completed = {_validate_operation_id(value) for value in completed_operation_ids}
    ordered = [operation for operation in operations if operation.id in ids]
    found = {operation.id for operation in ordered}
    if found != ids:
        missing = sorted(ids - found)
        raise AdminScriptValidationError(f"unknown admin operations: {', '.join(missing)}")
    seen: set[str] = set()
    for operation in ordered:
        _validate_operation_id(operation.id)
        for dependency in operation.depends_on:
            if dependency not in ids:
                if dependency not in completed:
                    raise AdminScriptValidationError(
                        f"admin operation {operation.id!r} depends on non-admin operation {dependency!r}"
                    )
            elif dependency not in seen:
                raise AdminScriptValidationError(
                    f"admin operation {operation.id!r} is ordered before dependency {dependency!r}"
                )
        seen.add(operation.id)
    return ordered


def _bash_component_var(key: str) -> str:
    """A unique shell variable that caches one component's install decision."""
    return "LENS_COMPONENT_" + re.sub(r"[^A-Za-z0-9]+", "_", key).upper()


def _marker_lines(
    marker_namespace: str,
    marker_name: str,
    plan_hash16_value: str,
    *,
    lens_namespace: str,
    cluster_id: str,
) -> list[str]:
    from .component_detection import ADMIN_VERIFICATION_CONFIGMAP  # noqa: PLC0415

    return [
        f"MARKER_NAMESPACE={_quote(marker_namespace, 'marker namespace')}",
        f"MARKER_NAME={_quote(marker_name, 'marker name')}",
        f"LENS_RECORD_NAMESPACE={_quote(lens_namespace, 'lens record namespace')}",
        f"LENS_RECORD_NAME={_quote(ADMIN_VERIFICATION_CONFIGMAP, 'lens record name')}",
        f"LENS_INSTALL_NAMESPACE={_quote(lens_namespace, 'install namespace')}",
        "LENS_ISTIOD_SERVICE='istiod'",
        f"CLUSTER_ID={_quote(cluster_id, 'cluster id')}",
        f"PLAN_HASH16={_quote(plan_hash16_value, 'plan hash16')}",
        'DONE_OPS=""',
        'STARTED_AT="$(date -u +%Y-%m-%dT%H:%M:%SZ)"',
        'OP_STATE_FILE="$TMP_DIR/op-states"',
        ': > "$OP_STATE_FILE"',
        'RECORD_DATA_FILE="$TMP_DIR/record-data"',
        ': > "$RECORD_DATA_FILE"',
        'CURRENT_OP=""',
        "MARKER_COMPONENT_LINES=()",
        'CRD_CREATED_FILE="$TMP_DIR/crds-created"',
        ': > "$CRD_CREATED_FILE"',
        'NAMESPACE_CREATED_FILE="$TMP_DIR/namespaces-created"',
        ': > "$NAMESPACE_CREATED_FILE"',
        'MONITORING_PROMETHEUS_NODE_PORT=""',
        'MONITORING_GRAFANA_NODE_PORT=""',
        'MONITORING_HOST=""',
        'MONITORING_PROMETHEUS_SERVICE=""',
        'MONITORING_PROMETHEUS_SERVICE_NAMESPACE=""',
        'MONITORING_PROMETHEUS_SERVICE_PORT=""',
        'MONITORING_GRAFANA_SERVICE=""',
        'MONITORING_GRAFANA_SERVICE_NAMESPACE=""',
        'MONITORING_GRAFANA_SERVICE_PORT=""',
        'GATEWAY_PORT=""',
        'GATEWAY_NODE_ADDRESS=""',
        "MARKER_WRITTEN=0",
        "MARKER_WRITING=0",
        "",
        """lens_json_escape() {
  local s="$1"
  s="${s//\\\\/\\\\\\\\}"
  s="${s//\\"/\\\\\\"}"
  printf '%s' "$s"
}""",
        "",
        "record_op_state() {",
        '  local op_id="$1" state="$2" detail="${3:-}" at',
        '  [[ -n "$op_id" ]] || return 0',
        '  at="$(date -u +%Y-%m-%dT%H:%M:%SZ)"',
        "  detail=\"${detail//$'\\r'/ }\"",
        "  detail=\"${detail//$'\\n'/ }\"",
        '  printf \'%s|%s|%s|%s\\n\' "$op_id" "$state" "$at" "$detail" >> "$OP_STATE_FILE"',
        '  kubectl patch configmap "$MARKER_NAME" -n "$MARKER_NAMESPACE" --type merge '
        '-p "{\\"data\\":{\\"op.$op_id.state\\":\\"$state\\",\\"op.$op_id.at\\":\\"$at\\",'
        '\\"op.$op_id.detail\\":\\"$(lens_json_escape "$detail")\\"}}" >/dev/null 2>&1 || true',
        "}",
        "",
        "append_done() {",
        '  local op_id="$1" component_var="${2:-}" state="done"',
        '  if [[ -n "$component_var" ]]; then',
        '    case "${!component_var:-}" in running|skipped-existing) state="skipped-existing" ;; esac',
        "  fi",
        '  record_op_state "$op_id" "$state" ""',
        '  CURRENT_OP=""',
        '  if [[ -n "$DONE_OPS" ]]; then DONE_OPS="$DONE_OPS,$op_id"; else DONE_OPS="$op_id"; fi',
        "}",
        "",
        "# Escape one YAML double-quoted scalar: drop newlines and escape slashes/quotes.",
        "lens_marker_escape() {",
        "  printf '%s' \"$1\" | tr -d '\\r\\n' | sed -e 's/\\\\/\\\\\\\\/g' -e 's/\"/\\\\\"/g'",
        "}",
        "lens_marker_line() {",
        '  printf \'  %s: "%s"\\n\' "$1" "$(lens_marker_escape "$2")" >> "$TMP_DIR/marker.yaml"',
        '  printf \'  %s: "%s"\\n\' "$1" "$(lens_marker_escape "$2")" >> "${RECORD_DATA_FILE:-/dev/null}"',
        "}",
        "",
        "# One createdByLens row per namespace, with 'created' winning over 'existing'.",
        "lens_namespace_created_lines() {",
        "  awk -F'|' '",
        "    NF >= 2 {",
        "      if (!($1 in seen)) { order[++count] = $1; seen[$1] = 1 }",
        '      if ($2 == "created") created[$1] = 1',
        "    }",
        "    END {",
        "      for (i = 1; i <= count; i++) {",
        "        n = order[i]",
        '        print n "|" (created[n] ? "created" : "existing")',
        "      }",
        "    }",
        '  \' "$NAMESPACE_CREATED_FILE"',
        "}",
        "",
        "# Record each Lens-labelled home PVC source from its readable PersistentVolume",
        "# and put the same values on the PVC so a later inspect does not need the PV.",
        "lens_storage_sources() {",
        '  local ns="${LENS_RECORD_NAMESPACE:-}"',
        '  [[ -n "$ns" ]] || return 0',
        "  local pvc_ref pvc pv kind host server path safe owner",
        "  while IFS= read -r pvc_ref; do",
        '    [[ -n "$pvc_ref" ]] || continue',
        '    pvc="${pvc_ref#persistentvolumeclaim/}"',
        '    [[ -n "$pvc" ]] || continue',
        '    owner="$(kubectl get pvc "$pvc" -n "$ns" '
        "-o jsonpath='{.metadata.labels.prism\\.ai/storage-volume-id}' 2>/dev/null || true)\"",
        '    [[ -n "$owner" ]] || continue',
        '    pv="$(kubectl get pvc "$pvc" -n "$ns" -o jsonpath=\'{.spec.volumeName}\' 2>/dev/null || true)"',
        '    [[ -n "$pv" ]] || continue',
        '    kind="" host="" server="" path=""',
        '    host="$(kubectl get pv "$pv" -o jsonpath=\'{.spec.hostPath.path}\' 2>/dev/null || true)"',
        '    server="$(kubectl get pv "$pv" -o jsonpath=\'{.spec.nfs.server}\' 2>/dev/null || true)"',
        '    path="$(kubectl get pv "$pv" -o jsonpath=\'{.spec.nfs.path}\' 2>/dev/null || true)"',
        '    if [[ -n "$host" ]]; then',
        '      kind="local-disk"',
        '      kubectl annotate pvc "$pvc" -n "$ns" --overwrite '
        '"prism.ai/storage-source-kind=local-disk" '
        '"prism.ai/storage-source-host-path=$host" >/dev/null 2>&1 || true',
        '    elif [[ -n "$server" && -n "$path" ]]; then',
        '      kind="nfs"',
        '      kubectl annotate pvc "$pvc" -n "$ns" --overwrite '
        '"prism.ai/storage-source-kind=nfs" '
        '"prism.ai/storage-source-nfs-server=$server" '
        '"prism.ai/storage-source-nfs-path=$path" >/dev/null 2>&1 || true',
        "    else",
        "      continue",
        "    fi",
        "    safe=\"$(printf '%s' \"$pvc\" | sed -E 's/[^A-Za-z0-9_.-]+/-/g')\"",
        '    lens_marker_line "storage.$safe.pvcName" "$pvc"',
        '    lens_marker_line "storage.$safe.ownerId" "$owner"',
        '    lens_marker_line "storage.$safe.sourceKind" "$kind"',
        '    [[ -n "$host" ]] && lens_marker_line "storage.$safe.hostPath" "$host"',
        '    [[ -n "$server" ]] && lens_marker_line "storage.$safe.nfsServer" "$server"',
        '    [[ -n "$path" ]] && lens_marker_line "storage.$safe.nfsPath" "$path"',
        '  done < <(kubectl get pvc -n "$ns" -l prism.ai/storage-volume-id -o name 2>/dev/null || true)',
        "  return 0",
        "}",
        "",
        "cleanup() {",
        '  if [[ -n "${LENS_ISTIOCTL_STAGED:-}" ]]; then',
        '    rm -f -- "$LENS_ISTIOCTL_STAGED" 2>/dev/null || true',
        "  fi",
        '  rm -rf -- "$TMP_DIR"',
        "}",
        "",
        "write_marker() {",
        '  local status="$1"',
        "  local completed_at op_id op_state op_at op_detail",
        "  local crd_name crd_component safe_crd",
        "  local ns_name ns_state safe_ns ns_created",
        '  : > "$RECORD_DATA_FILE"',
        '  completed_at="$(date -u +%Y-%m-%dT%H:%M:%SZ)"',
        '  if [[ "$status" == "in-progress" ]]; then completed_at=""; fi',
        "  (( MARKER_WRITTEN || MARKER_WRITING )) && return 0",
        "  command -v kubectl >/dev/null 2>&1 || return 1",
        "  MARKER_WRITING=1",
        '  cat > "$TMP_DIR/marker.yaml" <<MARKER_YAML',
        "apiVersion: v1",
        "kind: ConfigMap",
        "metadata:",
        '  name: "$MARKER_NAME"',
        '  namespace: "$MARKER_NAMESPACE"',
        "  labels:",
        "    app.kubernetes.io/managed-by: lens",
        '    lens.llm-d.ai/plan-hash: "$PLAN_HASH16"',
        "data:",
        '  planHash: "$PLAN_HASH"',
        '  clusterId: "$CLUSTER_ID"',
        '  startedAt: "$STARTED_AT"',
        '  operations: "$DONE_OPS"',
        '  status: "$status"',
        '  completedAt: "$completed_at"',
        "MARKER_YAML",
        "  lens_storage_sources",
        '  if [[ -n "$MONITORING_PROMETHEUS_NODE_PORT" ]]; then',
        '    lens_marker_line "prometheusNodePort" "$MONITORING_PROMETHEUS_NODE_PORT"',
        "  fi",
        '  if [[ -n "$MONITORING_GRAFANA_NODE_PORT" ]]; then',
        '    lens_marker_line "grafanaNodePort" "$MONITORING_GRAFANA_NODE_PORT"',
        "  fi",
        '  if [[ -n "$MONITORING_HOST" ]]; then',
        '    lens_marker_line "monitoringHost" "$MONITORING_HOST"',
        "  fi",
        '  if [[ -n "$MONITORING_PROMETHEUS_SERVICE" ]]; then',
        '    lens_marker_line "prometheusService" "$MONITORING_PROMETHEUS_SERVICE"',
        '    lens_marker_line "prometheusServiceNamespace" "$MONITORING_PROMETHEUS_SERVICE_NAMESPACE"',
        '    lens_marker_line "prometheusServicePort" "$MONITORING_PROMETHEUS_SERVICE_PORT"',
        "  fi",
        '  if [[ -n "$MONITORING_GRAFANA_SERVICE" ]]; then',
        '    lens_marker_line "grafanaService" "$MONITORING_GRAFANA_SERVICE"',
        '    lens_marker_line "grafanaServiceNamespace" "$MONITORING_GRAFANA_SERVICE_NAMESPACE"',
        '    lens_marker_line "grafanaServicePort" "$MONITORING_GRAFANA_SERVICE_PORT"',
        "  fi",
        '  if [[ -n "$GATEWAY_PORT" ]]; then',
        '    lens_marker_line "gatewayPort" "$GATEWAY_PORT"',
        "  fi",
        '  if [[ -n "$GATEWAY_NODE_ADDRESS" ]]; then',
        '    lens_marker_line "gatewayNodeAddress" "$GATEWAY_NODE_ADDRESS"',
        "  fi",
        # Per-component detection results (skipped-existing/installed, namespace,
        # version) so Lens can cache where existing components live.
        "  if [[ ${#MARKER_COMPONENT_LINES[@]} -gt 0 ]]; then",
        "    local entry ckey cstate cns cversion crequired cdetail ccontroller clabels cmeta meta_pair meta_key safe",
        '    for entry in ${MARKER_COMPONENT_LINES[@]+"${MARKER_COMPONENT_LINES[@]}"}; do',
        '      IFS="|" read -r ckey cstate cns cversion crequired cdetail ccontroller clabels cmeta <<< "$entry"',
        "      safe=\"$(printf '%s' \"$ckey\" | sed -E 's/[^A-Za-z0-9_.-]+/-/g')\"",
        '      lens_marker_line "component.$safe.key" "$ckey"',
        '      lens_marker_line "component.$safe.state" "$cstate"',
        '      lens_marker_line "component.$safe.clusterId" "$CLUSTER_ID"',
        '      [[ -n "$cns" ]] && lens_marker_line "component.$safe.namespace" "$cns"',
        '      [[ -n "$cversion" ]] && lens_marker_line "component.$safe.version" "$cversion"',
        '      [[ -n "$crequired" ]] && lens_marker_line "component.$safe.requiredVersion" "$crequired"',
        '      [[ -n "$cdetail" ]] && lens_marker_line "component.$safe.detail" "$cdetail"',
        '      [[ -n "$ccontroller" ]] && lens_marker_line "component.$safe.controllerNamespace" "$ccontroller"',
        '      [[ -n "$clabels" ]] && lens_marker_line "component.$safe.monitorLabels" "$clabels"',
        '      if [[ -n "$cmeta" ]]; then',
        '        local seen_meta=";"',
        '        IFS=";" read -ra meta_pairs <<< "$cmeta"',
        '        for meta_pair in ${meta_pairs[@]+"${meta_pairs[@]}"}; do',
        '          [[ -n "$meta_pair" && "$meta_pair" == *=* ]] || continue',
        '          meta_key="${meta_pair%%=*}"',
        '          [[ -n "$meta_key" ]] || continue',
        '          [[ "$seen_meta" == *";$meta_key;"* ]] && continue',
        '          seen_meta="${seen_meta}${meta_key};"',
        '          lens_marker_line "component.$safe.$meta_key" "${meta_pair#*=}"',
        "        done",
        "      fi",
        "    done",
        "  fi",
        '  if [[ -s "$CRD_CREATED_FILE" ]]; then',
        '    while IFS="|" read -r crd_name crd_component; do',
        '      [[ -n "$crd_name" ]] || continue',
        "      safe_crd=\"$(printf '%s' \"$crd_name\" | sed -E 's/[^A-Za-z0-9_.-]+/-/g')\"",
        '      lens_marker_line "crd.created.$safe_crd" "$crd_component|$crd_name"',
        '    done < "$CRD_CREATED_FILE"',
        "  fi",
        '  if [[ -s "$NAMESPACE_CREATED_FILE" ]]; then',
        '    while IFS="|" read -r ns_name ns_state; do',
        '      [[ -n "$ns_name" ]] || continue',
        "      safe_ns=\"$(printf '%s' \"$ns_name\" | sed -E 's/[^A-Za-z0-9_.-]+/-/g')\"",
        "      ns_created=false",
        '      [[ "$ns_state" == "created" ]] && ns_created=true',
        '      lens_marker_line "namespace.$safe_ns.name" "$ns_name"',
        '      lens_marker_line "namespace.$safe_ns.createdByLens" "$ns_created"',
        "    done < <(lens_namespace_created_lines)",
        "  fi",
        '  if [[ -s "$OP_STATE_FILE" ]]; then',
        '    while IFS="|" read -r op_id op_state op_at op_detail; do',
        '      [[ -n "$op_id" ]] || continue',
        '      lens_marker_line "op.$op_id.state" "$op_state"',
        '      lens_marker_line "op.$op_id.at" "$op_at"',
        '      lens_marker_line "op.$op_id.clusterId" "$CLUSTER_ID"',
        '      [[ -n "$op_detail" ]] && lens_marker_line "op.$op_id.detail" "$op_detail"',
        '    done < "$OP_STATE_FILE"',
        "  fi",
        '  if kubectl apply -f - >/dev/null < "$TMP_DIR/marker.yaml"; then',
        "    MARKER_WRITTEN=1",
        "    MARKER_WRITING=0",
        '    if [[ "$status" == "complete" && -n "$LENS_RECORD_NAMESPACE" ]]; then',
        """      {
        printf 'metadata:\\n'
        printf '  labels:\\n'
        printf '    app.kubernetes.io/managed-by: lens\\n'
        printf '    lens.llm-d.ai/plan-hash: "%s"\\n' "$PLAN_HASH16"
        printf 'data:\\n'
        printf '  planHash: "%s"\\n' "$PLAN_HASH"
        printf '  clusterId: "%s"\\n' "$CLUSTER_ID"
        printf '  startedAt: "%s"\\n' "$STARTED_AT"
        printf '  operations: "%s"\\n' "$DONE_OPS"
        printf '  status: "%s"\\n' "$status"
        printf '  completedAt: "%s"\\n' "$completed_at"
        if [[ -n "${GATEWAY_UID:-}" ]]; then printf '  op.gateway.authz.gatewayUid: "%s"\\n' "$GATEWAY_UID"; fi
        cat "$RECORD_DATA_FILE"
      } > "$TMP_DIR/record-patch.yaml"
      if kubectl get configmap "$LENS_RECORD_NAME" -n "$LENS_RECORD_NAMESPACE" >/dev/null 2>&1; then
        kubectl patch configmap "$LENS_RECORD_NAME" -n "$LENS_RECORD_NAMESPACE" --type merge \
          -p "$(cat "$TMP_DIR/record-patch.yaml")" >/dev/null 2>&1 || true
      else
        while IFS= read -r line; do
          case "$line" in
            '  name: '*) printf '  name: "%s"\\n' "$LENS_RECORD_NAME" ;;
            '  namespace: '*) printf '  namespace: "%s"\\n' "$LENS_RECORD_NAMESPACE" ;;
            *) printf '%s\\n' "$line" ;;
          esac
        done < "$TMP_DIR/marker.yaml" > "$TMP_DIR/record.yaml"
        kubectl apply -f "$TMP_DIR/record.yaml" >/dev/null 2>&1 || true
      fi""",
        "    fi",
        "    return 0",
        "  fi",
        "  MARKER_WRITING=0",
        "  return 1",
        "}",
        "",
        "die() { printf 'error: %s\\n' \"$*\" >&2; "
        'record_op_state "${CURRENT_OP:-}" failed "$*"; '
        "write_marker failed || true; exit 1; }",
        "on_exit() {",
        "  local status=$?",
        "  if (( status != 0 )); then write_marker failed || true; fi",
        "  cleanup",
        "}",
        "create_marker() {",
        '  kubectl get namespace "$MARKER_NAMESPACE" >/dev/null 2>&1 '
        '|| kubectl create namespace "$MARKER_NAMESPACE" >/dev/null 2>&1 || true',
        "  write_marker in-progress || true",
        "  MARKER_WRITTEN=0",
        "}",
        """trap 'if [[ -n "${CURRENT_OP:-}" ]]; then
  record_op_state "$CURRENT_OP" failed "command failed: $BASH_COMMAND"
  CURRENT_OP=""
fi
write_marker failed || true' ERR""",
        "trap on_exit EXIT",
    ]


def _prepare_storage_rbac_block(
    storage_rbac_namespace: str,
    storage_rbac_subject: Mapping[str, Any] | None,
    *,
    ensure_namespace: bool,
    warning_list: list[str],
    role_name: str | None = None,
) -> list[str]:
    from .evaluator import (  # noqa: PLC0415
        STORAGE_OPERATOR_ROLE_NAME,
        storage_operator_role_binding_manifest,
        storage_operator_role_manifest,
    )

    rbac_ns = _validate_namespace(storage_rbac_namespace, "storage RBAC namespace")
    role_name = role_name or STORAGE_OPERATOR_ROLE_NAME
    try:
        role_manifest = storage_operator_role_manifest(rbac_ns, name=role_name)
        binding_manifest = storage_operator_role_binding_manifest(rbac_ns, storage_rbac_subject, name=role_name)
    except ValueError as error:
        raise AdminScriptValidationError(str(error)) from error

    role_manifests: list[Mapping[str, Any]] = [role_manifest]
    q_role = _quote(role_name, "storage operator role")

    rbac_lines: list[str] = [
        f"# storage RBAC: {role_name} in {rbac_ns}",
    ]
    q_ns = _quote(rbac_ns, "storage RBAC namespace")
    if ensure_namespace:
        rbac_lines.append(f'kubectl get "namespace/{q_ns}" >/dev/null 2>&1 || kubectl create namespace {q_ns}')
    _render_yaml_apply(
        rbac_lines,
        operation_id="storage.rbac",
        yaml_text=_yaml_documents(role_manifests, "storage.rbac"),
        apply=OperationApply(kind="manifests", manifests=tuple(role_manifests), namespace=rbac_ns),
    )
    if binding_manifest is not None:
        # Never clobber a hand-made binding that may carry extra subjects.
        rbac_lines.append(f"if ! kubectl get rolebinding {q_role} --namespace {q_ns} >/dev/null 2>&1; then")
        _render_yaml_apply(
            rbac_lines,
            operation_id="storage.rbac.binding",
            yaml_text=_yaml_documents([binding_manifest], "storage.rbac.binding"),
            apply=OperationApply(kind="manifests", manifests=(binding_manifest,), namespace=rbac_ns),
        )
        rbac_lines.append("fi")
    else:
        rbac_lines.extend(
            [
                "# Subject could not be auto-detected from the kubeconfig; bind the Role manually:",
                f"# kubectl -n {q_ns} create rolebinding {q_role} --role={q_role} "
                "--serviceaccount=<sa-namespace>:<sa-name>",
                "# (or --user=<username> / --group=<groupname> for User/Group subjects)",
            ]
        )
        warning_list.append(
            f"Could not auto-detect the Kubernetes subject for namespace '{rbac_ns}'. "
            f"The script creates Role '{role_name}' without a RoleBinding; "
            "ask the Orchestration administrator to bind it to your kubeconfig's ServiceAccount or User "
            "before clicking Re-check."
        )
    rbac_lines.append("")
    return rbac_lines


def _prepare_lens_operator_rbac_block(
    namespace: str,
    subject: Mapping[str, Any] | None,
    checks: Sequence[Any],
    *,
    warning_list: list[str],
    marker_name: str | None = None,
    role_name: str = "lens-namespace-operator",
    ensure_namespace: bool = True,
) -> list[str]:
    from .evaluator import (  # noqa: PLC0415
        namespace_operator_role_binding_manifest,
        namespace_operator_role_manifest,
    )

    rbac_ns = _validate_namespace(namespace, "lens RBAC namespace")
    rbac_role = _validate_resource_name(role_name, "lens RBAC role name")
    try:
        role_manifest = namespace_operator_role_manifest(rbac_ns, checks, role_name=rbac_role)
        binding_manifest = namespace_operator_role_binding_manifest(rbac_ns, subject, role_name=rbac_role)
    except ValueError as error:
        raise AdminScriptValidationError(str(error)) from error
    if marker_name:
        # Always keep a name-scoped ConfigMap get on the marker even when an
        # unnamed check for the same verb already forces a broader rule. The
        # verify identity only ever needs this one object.
        quoted_marker = _validate_resource_name(marker_name, "marker name")
        marker_rule = {
            "apiGroups": [""],
            "resources": ["configmaps"],
            "verbs": ["get"],
            "resourceNames": [quoted_marker],
        }
        if marker_rule not in role_manifest["rules"]:
            role_manifest["rules"].append(marker_rule)
    manifests: list[Mapping[str, Any]] = [role_manifest]
    if binding_manifest is not None:
        manifests.append(binding_manifest)
    rbac_lines: list[str] = [f"# lens namespace RBAC: {rbac_role} in {rbac_ns}"]
    if ensure_namespace:
        # A reused monitoring namespace is owned by the platform: never create
        # (or accidentally replace) it from the Lens grant block.
        rbac_lines.append(
            f'kubectl get "namespace/{_quote(rbac_ns, "lens RBAC namespace")}" >/dev/null 2>&1 '
            f"|| kubectl create namespace {_quote(rbac_ns, 'lens RBAC namespace')}"
        )
    _render_yaml_apply(
        rbac_lines,
        operation_id="lens.rbac",
        yaml_text=_yaml_documents(manifests, "lens.rbac"),
        apply=OperationApply(kind="manifests", manifests=tuple(manifests), namespace=rbac_ns),
    )
    if binding_manifest is None:
        q_ns = _quote(rbac_ns, "lens RBAC namespace")
        q_role = _quote(rbac_role, "lens operator role")
        rbac_lines.extend(
            [
                "# Subject could not be auto-detected from the kubeconfig; bind the Role manually:",
                f"# kubectl -n {q_ns} create rolebinding {q_role} --role={q_role} "
                "--serviceaccount=<sa-namespace>:<sa-name>",
                "# (or --user=<username> / --group=<groupname> for User/Group subjects)",
            ]
        )
        warning_list.append(
            f"Could not auto-detect the Kubernetes subject for namespace '{rbac_ns}'. "
            f"The script creates Role '{rbac_role}' without a RoleBinding; "
            "ask the Orchestration administrator to bind it to your kubeconfig's ServiceAccount or User "
            "before clicking Re-check."
        )
    rbac_lines.append("")
    return rbac_lines


def _declared_crd_names_for_operation(operation: Any, *, resolved_yaml: str | None = None) -> set[str]:
    from .gateway_crds import REQUIRED_CRDS  # noqa: PLC0415
    from .operations import LWS_CRDS  # noqa: PLC0415

    operation_id = str(getattr(operation, "id", "") or "")
    if operation_id in {"gateway.crds", "stack.crds"}:
        return {name for names in REQUIRED_CRDS.values() for name in names}
    if operation_id == "lws.crds":
        return set(LWS_CRDS)
    documents: list[Any] = []
    if resolved_yaml is not None:
        try:
            documents = list(yaml.safe_load_all(resolved_yaml))
        except yaml.YAMLError:
            return set()
    apply = getattr(operation, "apply", None)
    if apply is not None and getattr(apply, "kind", None) == "manifests":
        documents = list(getattr(apply, "manifests", ()) or ())
    return {
        str((document.get("metadata") or {}).get("name") or "")
        for document in documents
        if isinstance(document, Mapping) and document.get("kind") == "CustomResourceDefinition"
    } - {""}


def render_admin_operations_script(
    *,
    cluster_id: str,
    plan: ProvisioningPlan,
    operations: Iterable[Operation],
    admin_operation_ids: Iterable[str],
    advisory_operation_ids: Iterable[str] = (),
    completed_operation_ids: Iterable[str] = (),
    resolver: ChartResolver | None = None,
    warnings: Iterable[str] = (),
    storage_rbac_namespace: str | None = None,
    storage_rbac_subject: Mapping[str, Any] | None = None,
    lens_rbac_namespace: str | None = None,
    lens_rbac_subject: Mapping[str, Any] | None = None,
    lens_rbac_checks: Sequence[Any] = (),
    lens_rbac_marker_name: str | None = None,
    lens_rbac_role_name: str | None = None,
    gateway_rbac_namespace: str | None = None,
    gateway_rbac_subject: Mapping[str, Any] | None = None,
    gateway_rbac_checks: Sequence[Any] = (),
    gateway_rbac_role_name: str | None = None,
    monitoring_rbac_grants: Sequence[Mapping[str, Any]] = (),
    marker_rbac_namespace: str | None = None,
    marker_rbac_subject: Mapping[str, Any] | None = None,
    marker_rbac_checks: Sequence[Any] = (),
    marker_rbac_marker_name: str | None = None,
    marker_rbac_role_name: str | None = None,
    synthetic_done_operation_ids: Iterable[str] = (),
    pool_script: str | None = None,
) -> AdminOperationScript:
    """Render the idempotent Orchestration administrator script from the plan's admin operations."""

    cluster = _validate_cluster_id(cluster_id)
    admin_ids = tuple(dict.fromkeys(_validate_operation_id(value) for value in admin_operation_ids))
    advisory_ids = tuple(dict.fromkeys(_validate_operation_id(value) for value in advisory_operation_ids))
    # A standalone Grafana install runs after monitoring.stack. Discover both
    # Services only after Grafana exists; otherwise its marker entries are empty.
    separate_grafana_admin = "monitoring.grafana" in admin_ids
    synthetic_done_ids = tuple(dict.fromkeys(_validate_operation_id(value) for value in synthetic_done_operation_ids))
    overlap = (set(admin_ids) | set(synthetic_done_ids)) & set(advisory_ids)
    if overlap:
        raise AdminScriptValidationError(
            f"advisory operations must be disjoint from administrator operations: {', '.join(sorted(overlap))}"
        )
    if not admin_ids and not advisory_ids and not pool_script and not synthetic_done_ids:
        raise AdminScriptValidationError("at least one admin operation is required")
    marker_namespace = _validate_namespace(plan.handoff.namespace, "handoff namespace")
    digest = plan_hash(plan)
    marker_name = f"lens-admin-handoff-{plan_hash16(plan)}"
    ordered = _order_admin_operations(
        operations,
        (*admin_ids, *advisory_ids),
        completed_operation_ids=completed_operation_ids,
    )
    chart_resolver = resolver or resolve_chart_crds
    warning_list = list(warnings)

    rbac_placement: str | None = None
    rbac_lines: list[str] = []
    if storage_rbac_namespace is not None:
        rbac_ns = _validate_namespace(storage_rbac_namespace, "storage RBAC namespace")
        ordered_by_id = {op.id: op for op in ordered}
        storage_ns_op = ordered_by_id.get("storage.namespace")
        storage_ns_target: str | None = None
        if storage_ns_op is not None:
            for doc in storage_ns_op.apply.manifests:
                if isinstance(doc, Mapping) and doc.get("kind") == "Namespace":
                    storage_ns_target = str((doc.get("metadata") or {}).get("name") or "") or None
                    break
        if storage_ns_op is not None:
            rbac_placement = "after_storage_namespace"
            ensure_ns = storage_ns_target != rbac_ns
        elif "storage.pvc" in ordered_by_id:
            rbac_placement = "before_storage_pvc"
            ensure_ns = True
        else:
            rbac_placement = "before_marker"
            ensure_ns = True
        from .evaluator import storage_operator_role_name  # noqa: PLC0415

        rbac_lines = _prepare_storage_rbac_block(
            rbac_ns,
            storage_rbac_subject,
            ensure_namespace=ensure_ns,
            warning_list=warning_list,
            role_name=storage_operator_role_name(cluster),
        )

    lens_rbac_lines: list[str] = []
    if lens_rbac_namespace is not None and lens_rbac_checks:
        lens_rbac_lines = _prepare_lens_operator_rbac_block(
            lens_rbac_namespace,
            lens_rbac_subject,
            lens_rbac_checks,
            warning_list=warning_list,
            marker_name=lens_rbac_marker_name,
            role_name=lens_rbac_role_name or lens_namespace_operator_role_name(cluster),
        )

    gateway_rbac_lines: list[str] = []
    if gateway_rbac_namespace is not None and gateway_rbac_checks:
        gateway_rbac_lines = _prepare_lens_operator_rbac_block(
            gateway_rbac_namespace,
            gateway_rbac_subject,
            gateway_rbac_checks,
            warning_list=warning_list,
            role_name=gateway_rbac_role_name or gateway_operator_role_name(cluster),
            ensure_namespace=(
                plan.gateway.namespace_mode == "create" and gateway_rbac_namespace != plan.lens_namespace
            ),
        )

    monitoring_rbac_lines: list[str] = []
    for grant in monitoring_rbac_grants:
        grant_namespace = str(grant.get("namespace") or "")
        grant_checks = tuple(grant.get("checks") or ())
        if not grant_namespace or not grant_checks:
            continue
        monitoring_rbac_lines.extend(
            _prepare_lens_operator_rbac_block(
                grant_namespace,
                grant.get("subject"),
                grant_checks,
                warning_list=warning_list,
                role_name=str(
                    grant.get("role_name") or monitoring_operator_role_name(cluster, lens_namespace=plan.lens_namespace)
                ),
                ensure_namespace=False,
            )
        )

    marker_rbac_lines: list[str] = []
    if marker_rbac_namespace is not None and marker_rbac_checks:
        marker_rbac_lines = _prepare_lens_operator_rbac_block(
            marker_rbac_namespace,
            marker_rbac_subject,
            marker_rbac_checks,
            warning_list=warning_list,
            marker_name=marker_rbac_marker_name,
            role_name=marker_rbac_role_name or marker_reader_role_name(cluster),
        )

    script_operation_ids = (*admin_ids, *synthetic_done_ids, *advisory_ids)
    lines: list[str] = [
        "#!/usr/bin/env bash",
        "# Lens Orchestration administrator operation script.",
        f"# cluster: {cluster}",
        f"# planHash: {digest}",
        f"# operations: {','.join(script_operation_ids)}",
        f"# adminOperations: {','.join((*admin_ids, *synthetic_done_ids))}",
        f"# advisoryOperations: {','.join(advisory_ids)}",
        "#",
        "# Run this with an Orchestration administrator kubeconfig. The script contains no",
        "# Lens identity, kubeconfig, user secret, or Lens-local operation.",
        "",
        "set -euo pipefail",
        "umask 077",
        'TMP_DIR="$(mktemp -d "${TMPDIR:-/tmp}/lens-admin.XXXXXX")"',
        'chmod 700 "$TMP_DIR"',
        "",
        f"PLAN_HASH={_quote(digest, 'plan hash')}",
        *_marker_lines(
            marker_namespace,
            marker_name,
            plan_hash16(plan),
            lens_namespace=plan.lens_namespace,
            cluster_id=cluster,
        ),
        "",
    ]
    from .component_detection import (  # noqa: PLC0415
        _encode_crd_version_map,
        component_specs,
        operation_component_key,
        operation_installs_crds,
        render_admin_detection_lines,
        versioned_component_keys,
    )

    detection_specs = component_specs(plan, cluster_id=cluster_id)
    detection_keys = {spec.key for spec in detection_specs}
    versioned_detection_keys = {spec.key for spec in detection_specs if spec.key in set(versioned_component_keys())}
    detection_required = {spec.key: spec.required_version or "" for spec in detection_specs}
    detection_install_metadata: dict[str, str] = {}
    for spec in detection_specs:
        if spec.kind == "crds":
            pinned = {name: str(version) for name, version in spec.crd_versions if version is not None}
            if not pinned:
                continue
            encoded = _encode_crd_version_map(pinned)
            detection_install_metadata[spec.key] = (
                f"crdVersions={encoded};requiredCrdVersions={encoded};versionVerified=true;versionSource=lens-apply;"
            )
        elif spec.key in versioned_detection_keys and spec.required_version:
            detection_install_metadata[spec.key] = "versionVerified=true;versionSource=lens-apply;"
    lines.extend(render_admin_detection_lines(detection_specs, cluster_id=cluster_id))
    uses_helm = False
    uses_istioctl = any(
        operation.apply.kind == "command" and operation.apply.argv and Path(operation.apply.argv[0]).name == "istioctl"
        for operation in ordered
    )
    applies_istio_cr = any(_operation_applies_istio_cr(operation) for operation in ordered)
    needs_istio_webhook_preflight = uses_istioctl or applies_istio_cr
    if needs_istio_webhook_preflight:
        lines.extend(render_istio_webhook_preflight_function())
        lines.append("")
    if uses_istioctl:
        lines.extend(_istio_readiness_lines())
        lines.append("")
    body_lines: list[str] = []
    source_digests: dict[str, str] = {}
    component_operation_ids: dict[str, list[str]] = {}
    for operation in ordered:
        key = operation_component_key(operation)
        if key and key in detection_keys:
            component_operation_ids.setdefault(key, []).append(operation.id)
    component_decided: set[str] = set()
    body_lines.append("create_marker")
    if needs_istio_webhook_preflight:
        body_lines.extend(["lens_check_stale_istio_webhooks", ""])
    pool_block: list[str] = []
    if pool_script:
        # Pool namespaces must exist before operations that target them, so the
        # embedded pool script runs first.
        pool_delimiter = f"LENS_POOL_SCRIPT_{hashlib.sha256(pool_script.encode()).hexdigest()[:12].upper()}"
        pool_block = [
            "# --- deployment namespace pool initialization ---",
            f"cat > \"$TMP_DIR/lens-pool.sh\" <<'{pool_delimiter}'",
            pool_script.rstrip("\n"),
            pool_delimiter,
            'chmod 700 "$TMP_DIR/lens-pool.sh"',
            'bash "$TMP_DIR/lens-pool.sh"',
            "",
        ]
        body_lines.extend(pool_block)
    for operation in ordered:
        apply = operation.apply
        if operation.executor == "lens" or apply.kind == "lens":
            raise AdminScriptValidationError(f"lens operation {operation.id!r} cannot enter the admin script")
        if operation.user_owned_secrets:
            raise AdminScriptValidationError(
                f"user-owned secret operation {operation.id!r} cannot enter the admin script"
            )
        if apply.kind != "command" and (apply.tool is not None or apply.tool_version is not None):
            raise AdminScriptValidationError(
                f"admin operation {operation.id!r} does not support tool resolution for apply kind {apply.kind!r}"
            )
        if apply.apply_options is not None and apply.apply_options.delete_before_apply:
            raise AdminScriptValidationError(
                f"admin operation {operation.id!r} uses delete_before_apply; "
                "admin scripts never delete existing objects"
            )
        if (
            apply.kind == "helm"
            or (apply.kind == "command" and apply.argv and apply.argv[0] == "helm")
            or any(wait.kind == "helm" for wait in apply.wait)
            or operation.id == "gateway.ipp"
        ):
            uses_helm = True
        if apply.kind == "command" and (apply.tool == "istioctl" or (apply.argv and apply.argv[0] == "istioctl")):
            uses_istioctl = True
        if rbac_placement == "before_storage_pvc" and operation.id == "storage.pvc":
            body_lines.extend(rbac_lines)
        body_lines.append(f"# operation: {operation.id} - {operation.title}")
        body_lines.append(f"CURRENT_OP={_quote(operation.id, 'operation id')}")
        if operation.depends_on:
            body_lines.append(f"# depends on: {','.join(operation.depends_on)}")
        op_lines: list[str] = []
        ext_var: str | None = None
        bun_var: str | None = None
        resolved_yaml_for_crds: str | None = None
        detection_key = operation_component_key(operation)
        target_namespace_lines: list[str] = []
        target_namespace_expr: str | None = None
        if apply.owned_namespaces:
            if not detection_key or detection_key not in detection_keys:
                raise AdminScriptValidationError(
                    f"admin operation {operation.id!r} has owned target namespaces without a detected component key"
                )
            if not apply.namespace:
                raise AdminScriptValidationError(
                    f"admin operation {operation.id!r} has owned target namespaces without an apply namespace"
                )
            helm_target = extract_helm_upgrade_target(list(apply.argv)) if apply.argv else None
            if helm_target is None:
                raise AdminScriptValidationError(
                    f"admin operation {operation.id!r} has owned target namespaces but is not a helm upgrade operation"
                )
            static_namespace = _validate_namespace(apply.namespace, "apply namespace")
            if _helm_argv_has_explicit_namespace(apply.argv) and helm_target[1] != static_namespace:
                raise AdminScriptValidationError(
                    f"admin operation {operation.id!r} has owned target namespaces but its helm namespace "
                    f"{helm_target[1]!r} does not match apply namespace {static_namespace!r}"
                )
            allowed_namespaces = tuple(
                dict.fromkeys(
                    (
                        static_namespace,
                        *(_validate_namespace(namespace, "owned namespace") for namespace in apply.owned_namespaces),
                    )
                )
            )
            safe_id = hashlib.sha256(f"{operation.id}:namespace".encode()).hexdigest()[:12]
            target_ns_var = f"LENS_TARGET_NS_{safe_id.upper()}"
            component_var = _bash_component_var(detection_key)
            target_namespace_expr = f'"${{{target_ns_var}}}"'
            target_namespace_lines.extend(
                [
                    f'{target_ns_var}="${{{component_var}_NS:-{static_namespace}}}"',
                    f'case "${{{target_ns_var}}}" in',
                    *[f"  {namespace}) ;;" for namespace in allowed_namespaces],
                    f'  *) die "Refusing to target namespace ${{{target_ns_var}}} for operation {operation.id}: '
                    'not a Lens-owned namespace" ;;',
                    "esac",
                    f'if [[ "${{{component_var}}}" != "absent" ]]; then',
                    (
                        f"  if ! helm status {_quote(helm_target[0], 'helm release')} "
                        f'--namespace "${{{target_ns_var}}}" >/dev/null 2>&1; then'
                    ),
                    (
                        f'    die "Existing LWS controller was found in namespace ${{{target_ns_var}}} '
                        f'without a Helm release named {helm_target[0]}; Lens refuses to create a duplicate"'
                    ),
                    "  fi",
                    "fi",
                ]
            )
        coexistence = apply.nfd_coexistence
        if coexistence is not None:
            if apply.kind != "helm":
                raise AdminScriptValidationError(
                    f"admin operation {operation.id!r} cannot use nfd_coexistence with apply kind {apply.kind!r}"
                )
            ext_var, bun_var = _render_nfd_detection(
                body_lines,
                operation_id=operation.id,
                coexistence=coexistence,
            )
        if apply.kind == "manifests":
            manifests = list(apply.manifests)
            gatewayclass = next(
                (
                    document
                    for document in manifests
                    if isinstance(document, Mapping) and document.get("kind") == "GatewayClass"
                ),
                None,
            )
            if operation.id == "gateway.manifests" and gatewayclass is not None:
                class_name = str((gatewayclass.get("metadata") or {}).get("name") or "")
                expected_controller = str((gatewayclass.get("spec") or {}).get("controllerName") or "")
                if not class_name or not expected_controller:
                    raise AdminScriptValidationError(
                        f"admin operation {operation.id!r} has an invalid GatewayClass manifest"
                    )
                all_apply: list[str] = []
                _render_yaml_apply(
                    all_apply,
                    operation_id=operation.id,
                    yaml_text=_yaml_documents(manifests, operation.id),
                    apply=apply,
                )
                rest_apply: list[str] = []
                rest = [document for document in manifests if document is not gatewayclass]
                if rest:
                    _render_yaml_apply(
                        rest_apply,
                        operation_id=f"{operation.id}.reuse",
                        yaml_text=_yaml_documents(rest, operation.id),
                        apply=apply,
                    )
                op_lines.extend(
                    [
                        f'if GW_CLASS_OUT="$(kubectl get gatewayclass {_quote(class_name, "GatewayClass name")} '
                        "-o jsonpath='{.spec.controllerName}' 2>&1)\"; then",
                        '  GW_CLASS_CONTROLLER="$GW_CLASS_OUT"',
                        '  if [[ "$GW_CLASS_CONTROLLER" != '
                        + _quote(expected_controller, "GatewayClass controller")
                        + " ]]; then",
                        f'    die "GatewayClass {class_name} already exists with a different '
                        'controller ($GW_CLASS_CONTROLLER)"',
                        "  fi",
                        f"  printf 'GatewayClass {class_name} already exists; reusing it.\\n' >&2",
                        *rest_apply,
                        "else",
                        '  case "$GW_CLASS_OUT" in',
                        "    *NotFound*|*'not found'*)",
                        *all_apply,
                        "      ;;",
                        f'    *) die "Could not read GatewayClass {class_name}: $GW_CLASS_OUT" ;;',
                        "  esac",
                        "fi",
                    ]
                )
                manifests = []
            if manifests:
                yaml_text = _yaml_documents(manifests, operation.id)
                if operation.id == "gateway.authz" and "__LENS_GATEWAY_UID__" in yaml_text:
                    gateway_name = next(
                        (
                            str((document.get("metadata") or {}).get("name") or "")[: -len("-authz")]
                            for document in manifests
                            if document.get("kind") in {"EnvoyFilter", "SecurityPolicy", "AgentgatewayPolicy"}
                            and str((document.get("metadata") or {}).get("name") or "").endswith("-authz")
                        ),
                        "",
                    )
                    authz_namespace = apply.namespace or operation.namespace
                    if not gateway_name or not authz_namespace:
                        raise AdminScriptValidationError(
                            f"admin operation {operation.id!r} cannot resolve its shared Gateway"
                        )
                    op_lines.extend(
                        [
                            f'GATEWAY_UID="$(kubectl get gateway {_quote(gateway_name, "gateway name")} '
                            f"-n {_quote(authz_namespace, 'gateway namespace')} "
                            "-o jsonpath='{.metadata.uid}' 2>/dev/null || true)\"",
                            'if [[ -z "$GATEWAY_UID" ]]; then',
                            '  die "shared Gateway has no UID; run gateway repair first"',
                            "fi",
                        ]
                    )
                    _render_uid_yaml_apply(
                        op_lines,
                        operation_id=operation.id,
                        yaml_text=yaml_text,
                        apply=apply,
                    )
                else:
                    _render_yaml_apply(
                        op_lines,
                        operation_id=operation.id,
                        yaml_text=yaml_text,
                        apply=apply,
                    )
        elif apply.kind == "manifests_from_chart":
            source = apply.manifests_source
            if source is None:
                raise AdminScriptValidationError(f"admin operation {operation.id!r} has no chart source")
            resolved = chart_resolver(source)
            source_digests[operation.id] = resolved.digest
            resolved_yaml_for_crds = resolved.yaml
            try:
                validate_crd_yaml(resolved.yaml, operation.id)
            except AdminScriptValidationError as error:
                raise AdminScriptSourceUnavailableError(str(error)) from error
            body_lines.append(f"# source: {source.oci_ref}@{source.version} {resolved.digest}")
            _render_yaml_apply(
                op_lines,
                operation_id=operation.id,
                yaml_text=resolved.yaml,
                apply=apply,
                field_manager=source.field_manager,
            )
        elif apply.kind == "helm" and coexistence is not None and ext_var is not None:
            op_lines.extend(target_namespace_lines)
            op_lines.extend(
                _render_helm_command_with_nfd_coexistence(
                    apply,
                    operation.id,
                    ext_var=ext_var,
                    coexistence=coexistence,
                    namespace_expr=target_namespace_expr,
                )
            )
        elif apply.kind in {"helm", "command"}:
            op_lines.extend(target_namespace_lines)
            op_lines.extend(_render_command(apply, operation.id, namespace_expr=target_namespace_expr))
            if (
                apply.kind == "command"
                and apply.argv
                and Path(apply.argv[0]).name == "istioctl"
                and "install" in apply.argv
            ):
                op_lines.append(
                    "lens_wait_istiod_ready "
                    f"{_quote(plan.lens_namespace, 'install namespace')} "
                    f"{_quote('istiod', 'istiod service')}"
                )
        else:
            raise AdminScriptValidationError(
                f"admin operation {operation.id!r} has unsupported apply kind {apply.kind!r}"
            )
        wait_lines: list[str] = []
        for wait in apply.wait:
            if wait.kind == "gateway-programmed" and operation.id == "gateway.manifests":
                wait_lines.extend(_render_gateway_programmed_wait(wait, operation))
            else:
                wait_lines.extend(_render_wait(wait, namespace_expr=target_namespace_expr))
        apply_lines = list(op_lines)
        if operation_installs_crds(operation):
            crd_key = _quote(
                str(getattr(operation, "component_key", "") or f"crd.{operation.id}"),
                "CRD component key",
            )
            declared = sorted(_declared_crd_names_for_operation(operation, resolved_yaml=resolved_yaml_for_crds))
            declared_value = _quote(" ".join(declared), "declared CRD names") if declared else "''"
            op_lines = [
                "CRD_SNAPSHOT_OK=0",
                'CRD_BEFORE=""',
                f"DECLARED_CRDS={declared_value}",
                'if CRD_BEFORE="$(kubectl get crd -o name 2>/dev/null)"; then CRD_SNAPSHOT_OK=1; fi',
                *apply_lines,
                'if (( CRD_SNAPSHOT_OK )) && CRD_AFTER="$(kubectl get crd -o name 2>/dev/null)"; then',
                "  while IFS= read -r crd_ref; do",
                '    [[ -n "$crd_ref" ]] || continue',
                '    crd_name="${crd_ref#customresourcedefinition.apiextensions.k8s.io/}"',
                '    if ! grep -Fqx -- "$crd_ref" <<< "$CRD_BEFORE"; then',
                '      if [[ -z "$DECLARED_CRDS" || " $DECLARED_CRDS " == *" $crd_name "* ]]; then',
                f'        printf \'%s|%s\\n\' "$crd_name" {crd_key} >> "$CRD_CREATED_FILE"',
                "      fi",
                "    fi",
                '  done <<< "$CRD_AFTER"',
                "fi",
                *wait_lines,
            ]
        else:
            op_lines = [*apply_lines, *wait_lines]
        block_start = len(body_lines)
        if apply.skip_if_driver_ready:
            skip_clauses = " || ".join(_driver_ready_clauses(apply.skip_if_driver_ready))
            if coexistence is not None and coexistence.disable_values and ext_var is not None and bun_var is not None:
                skip_condition = f"(( !({ext_var} && {bun_var}) )) && {{ {skip_clauses}; }}"
            else:
                skip_condition = skip_clauses
            quoted_id = _quote(operation.id, "operation id")
            body_lines.append(f"if {skip_condition}; then")
            body_lines.append(f"  printf 'Driver already ready for %s; skipping install.\\n' {quoted_id} >&2")
            body_lines.append("else")
            body_lines.extend(op_lines)
            body_lines.append("fi")
        else:
            body_lines.extend(op_lines)
        detection_key = operation_component_key(operation)
        if detection_key and detection_key in detection_keys:
            quoted_key = _quote(detection_key, "component key")
            required_version_value = detection_required.get(detection_key, "")
            quoted_required = (
                _quote(required_version_value, "component required version") if required_version_value else "''"
            )
            install_metadata_value = detection_install_metadata.get(detection_key, "")
            metadata_arg = (
                f" {_quote(install_metadata_value, 'component install metadata')}" if install_metadata_value else ""
            )
            var = _bash_component_var(detection_key)
            state_expr = "${" + var + "}"
            detail_expr = "${" + var + "_DETAIL:-}"
            ns_expr = "${" + var + "_NS:-}"
            meta_expr = "${" + var + "_META:-}"
            is_last = operation.id == component_operation_ids[detection_key][-1]
            skip_branch = ['if lens_state_is_skip "' + state_expr + '"; then']
            if detection_key in versioned_detection_keys:
                skip_branch.extend(
                    [
                        f'  if [[ "{meta_expr}" != *"versionVerified=true"* ]]; then',
                        f'    die "Component {detection_key} exists but its version could not be verified"',
                        "  fi",
                    ]
                )
            skip_branch.append(
                f"  printf 'Component %s already exists and is healthy; skipping install.\\n' {quoted_key} >&2"
            )
            wrapper = [
                *skip_branch,
                'elif lens_state_is_error "' + state_expr + '"; then',
                f'  die "Component {detection_key} exists but cannot be used: {detail_expr}"',
                "else",
            ]
            if detection_key not in component_decided:
                wrapper.insert(0, f"lens_component_decide {quoted_key} {var}")
                if detection_key in versioned_detection_keys:
                    wrapper.insert(
                        1,
                        f'printf -v "{var}_META" "%s" "${{LENS_DETECT_META:-}}"',
                    )
                component_decided.add(detection_key)
            body_lines[block_start:block_start] = wrapper
            if is_last:
                body_lines.append(f'lens_component_installed {quoted_key} {quoted_required} "{ns_expr}"{metadata_arg}')
            body_lines.append("fi")
            if (
                is_last
                and detection_key == "monitoring.grafana"
                and plan.monitoring.grafana_namespace in {None, "", plan.monitoring.namespace}
            ):
                # The managed stack provides this Grafana; even when detection saw
                # it as skipped-existing after monitoring.stack ran, record it as
                # Lens-installed so deletion owns it. Only do this when the stack
                # itself was installed (not a reused Prometheus).
                monitoring_state = "${" + _bash_component_var("monitoring") + ":-}"
                body_lines.append(f'if [[ "{monitoring_state}" == "installed" ]]; then')
                body_lines.append(f'  lens_component_installed {quoted_key} {quoted_required} "{ns_expr}"')
                body_lines.append("fi")
        append_component_var = _bash_component_var(detection_key) if detection_key else ""
        quoted_component_var = _quote(append_component_var, "component variable") if append_component_var else "''"
        body_lines.append(f"append_done {_quote(operation.id, 'operation id')} {quoted_component_var}")
        if (operation.id == "monitoring.stack" and not separate_grafana_admin) or operation.id == "monitoring.grafana":
            from llm_d_lens.monitoring.cluster_stack.service import (  # noqa: PLC0415
                render_nodeport_discovery_snippet,
            )

            body_lines.extend(
                render_nodeport_discovery_snippet(
                    monitoring_namespace=plan.monitoring.namespace,
                    grafana_namespace=plan.monitoring.grafana_namespace or plan.monitoring.namespace,
                    emit_marker_vars=True,
                )
            )
        body_lines.append("")
        if rbac_placement == "after_storage_namespace" and operation.id == "storage.namespace":
            body_lines.extend(rbac_lines)

    # When the Gateway already exists, the Gateway install operation is filtered
    # out of the script, but the marker still needs the live NodePort and node
    # address so completion can derive the public URL. Discover them read-only.
    if (
        "gateway.manifests" not in admin_ids
        and plan.gateway.provider in _NODEPORT_CAPABLE_PROVIDERS
        and plan.gateway.name
        and plan.gateway.namespace
    ):
        body_lines.append("# Gateway already exists; record its NodePort for the completion marker.")
        body_lines.extend(
            _render_gateway_port_marker_lines(
                plan.gateway.provider,
                plan.gateway.name,
                plan.gateway.namespace,
                plan.gateway.port,
            )
        )
        body_lines.append("")

    if rbac_placement == "before_marker":
        body_lines.extend(rbac_lines)
    if lens_rbac_lines:
        body_lines.extend(lens_rbac_lines)
    if gateway_rbac_lines:
        body_lines.extend(gateway_rbac_lines)
    if monitoring_rbac_lines:
        body_lines.extend(monitoring_rbac_lines)
    if marker_rbac_lines:
        body_lines.extend(marker_rbac_lines)
    for synthetic_id in synthetic_done_ids:
        body_lines.append(f"CURRENT_OP={_quote(synthetic_id, 'operation id')}")
        body_lines.append(f"append_done {_quote(synthetic_id, 'operation id')} ''")
    if synthetic_done_ids:
        body_lines.append("")

    needs_schedulability_gate = (
        uses_helm
        or uses_istioctl
        or any(
            wait.kind in {"rollout", "helm", "gateway-programmed", "driver-status"}
            for operation in ordered
            for wait in operation.apply.wait
        )
    )

    lines.append('command -v kubectl >/dev/null 2>&1 || die "kubectl is required on PATH to run this script."')
    if uses_helm:
        lines.append('command -v helm >/dev/null 2>&1 || die "helm is required on PATH to run this script."')
    lines.append("")
    if needs_schedulability_gate:
        lines.extend(render_node_schedulability_preflight_function())
        lines.append("")
    if uses_helm:
        lines.extend(render_helm_pending_recovery_function())
        lines.append("")
    if uses_istioctl:
        lines.extend(_istioctl_helper_lines())
        lines.append("")
    if needs_schedulability_gate:
        lines.append("check_cluster_schedulability")
        lines.append("")
    lines.extend(body_lines)

    lines.extend(
        [
            "write_marker complete",
            "printf 'Lens Orchestration administrator operations completed for plan %s\\n' \"$PLAN_HASH\"",
            "trap - ERR",
            "",
        ]
    )
    instructions = (
        "Send this script to your Orchestration administrator. They run it once with an Orchestration administrator "
        "kubeconfig; it is idempotent. After it completes, click Re-check in Lens. The script contains "
        "no Lens identity, kubeconfig, or user secret."
    )
    return AdminOperationScript(
        filename=f"lens-admin-operations-{cluster[:8]}.sh",
        script="\n".join(lines),
        instructions=instructions,
        plan_hash=digest,
        admin_operations=script_operation_ids,
        marker={"namespace": marker_namespace, "name": marker_name},
        warnings=tuple(warning_list),
        source_digests=source_digests,
    )


def _cache_root() -> Path:
    configured = os.environ.get("LENS_ADMIN_SCRIPT_CACHE")
    return Path(configured) if configured else _DEFAULT_CHART_CACHE


def _archive_digest(path: Path) -> str:
    try:
        digest = hashlib.sha256()
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
    except OSError as error:
        raise AdminScriptSourceUnavailableError(f"could not read chart archive: {error}") from error
    return f"sha256:{digest.hexdigest()}"


def _normalized_digest(value: str) -> str:
    text = _text(value, "chart digest")
    return text if text.startswith("sha256:") else f"sha256:{text}"


def _helm_pull(source: ChartCRDSource, destination: Path) -> Path:
    argv = [
        "helm",
        "pull",
        source.oci_ref,
        "--version",
        source.version,
        "--destination",
        str(destination),
    ]
    try:
        result = subprocess.run(argv, capture_output=True, text=True, timeout=180, check=False)
    except (FileNotFoundError, subprocess.TimeoutExpired, OSError) as error:
        raise AdminScriptSourceUnavailableError(f"helm pull failed for {source.oci_ref}: {error}") from error
    if result.returncode != 0:
        detail = (result.stderr or result.stdout or "").strip()[:500]
        raise AdminScriptSourceUnavailableError(f"helm pull failed for {source.oci_ref}: {detail}")
    archives = sorted(destination.glob("*.tgz"))
    if len(archives) != 1:
        raise AdminScriptSourceUnavailableError(
            f"helm pull for {source.oci_ref} produced {len(archives)} chart archives"
        )
    return archives[0]


def _safe_extract(archive: Path, destination: Path) -> None:
    try:
        with tarfile.open(archive) as handle:
            for member in handle.getmembers():
                path = Path(member.name)
                if path.is_absolute() or ".." in path.parts or member.issym() or member.islnk():
                    raise AdminScriptSourceUnavailableError(f"chart archive has an unsafe path: {member.name}")
            handle.extractall(destination, filter="data")
    except (tarfile.TarError, OSError) as error:
        raise AdminScriptSourceUnavailableError(f"could not extract chart archive: {error}") from error


def _read_crds(root: Path, source: ChartCRDSource) -> str:
    try:
        candidates = sorted(path for path in root.rglob(source.subdir) if path.is_dir())
        if not candidates:
            raise AdminScriptSourceUnavailableError(f"chart has no {source.subdir!r} subdir")
        directory = candidates[0]
        documents: list[str] = []
        for path in sorted(directory.iterdir()):
            if path.is_file() and path.suffix in {".yaml", ".yml"}:
                documents.append(f"# source: {path.relative_to(root)}\n{path.read_text(encoding='utf-8')}")
    except AdminScriptSourceUnavailableError:
        raise
    except (OSError, UnicodeError) as error:
        raise AdminScriptSourceUnavailableError(f"could not read chart CRDs: {error}") from error
    if not documents:
        raise AdminScriptSourceUnavailableError(f"chart {source.subdir!r} subdir contains no YAML")
    return "\n---\n".join(document.rstrip("\n") for document in documents) + "\n"


def _validate_chart_source(source: ChartCRDSource) -> None:
    try:
        oci_ref = _text(source.oci_ref, "chart oci_ref")
        version = _text(source.version, "chart version")
        subdir = _text(source.subdir, "chart subdir")
    except AdminScriptValidationError as error:
        raise AdminScriptSourceUnavailableError(str(error)) from error
    if oci_ref.startswith("-") or version.startswith("-"):
        raise AdminScriptSourceUnavailableError("chart oci_ref and version must not start with '-'")
    subdir_path = Path(subdir)
    if subdir_path.is_absolute() or ".." in subdir_path.parts:
        raise AdminScriptSourceUnavailableError(f"chart subdir {subdir!r} must be a safe relative path")


def _resolve_chart_crds(source: ChartCRDSource, *, cache_root: Path | None = None) -> ResolvedChartCRDs:
    _validate_chart_source(source)
    root = cache_root or _cache_root()
    key = hashlib.sha256(f"{source.oci_ref}@{source.version}:{source.subdir}".encode()).hexdigest()[:32]
    target = root / key
    archive = target / "chart.tgz"
    extracted = target / "chart"
    try:
        pinned = _normalized_digest(source.digest) if source.digest else None
    except AdminScriptValidationError as error:
        raise AdminScriptSourceUnavailableError(f"invalid pinned chart digest: {error}") from error

    if archive.is_file() and extracted.is_dir():
        actual = _archive_digest(archive)
        if pinned is None or actual == pinned:
            try:
                return ResolvedChartCRDs(yaml=_read_crds(extracted, source), digest=actual)
            except AdminScriptSourceUnavailableError:
                pass

    try:
        root.mkdir(parents=True, exist_ok=True)
    except OSError as error:
        raise AdminScriptSourceUnavailableError(f"could not create the chart cache: {error}") from error
    with tempfile.TemporaryDirectory(prefix=f".{key}.", dir=root) as temporary:
        working = Path(temporary)
        downloaded = _helm_pull(source, working)
        actual = _archive_digest(downloaded)
        if pinned is not None and actual != pinned:
            raise AdminScriptSourceUnavailableError(
                f"chart digest mismatch for {source.oci_ref}: expected {pinned}, got {actual}"
            )
        working_extracted = working / "chart"
        _safe_extract(downloaded, working_extracted)
        yaml_text = _read_crds(working_extracted, source)
        if target.exists():
            for child in target.iterdir():
                if child.is_file():
                    child.unlink()
        target.mkdir(parents=True, exist_ok=True)
        os.replace(downloaded, archive)
        if extracted.exists():
            shutil.rmtree(extracted)
        os.replace(working_extracted, extracted)
    return ResolvedChartCRDs(yaml=yaml_text, digest=actual)


def resolve_chart_crds(source: ChartCRDSource, *, cache_root: Path | None = None) -> ResolvedChartCRDs:
    """Download, verify, cache and materialize a chart's CRD subdirectory.

    Every filesystem, decode, digest and parse failure is fail-closed as
    ``AdminScriptSourceUnavailableError`` so the API can return 503.
    """
    try:
        return _resolve_chart_crds(source, cache_root=cache_root)
    except AdminScriptSourceUnavailableError:
        raise
    except (OSError, UnicodeError, yaml.YAMLError) as error:
        raise AdminScriptSourceUnavailableError(f"could not resolve chart source: {error}") from error


@dataclass(frozen=True)
class CleanupOperation:
    """One Kubernetes resource or namespace to delete during cluster cleanup."""

    id: str
    title: str
    kind: str
    name: str
    namespace: str | None = None
    required: bool = True
    selector: str | None = None
    #: Deployment state proves this cluster's Lens installation owns the Helm
    #: release; otherwise cleanup only uninstalls releases carrying the Lens
    #: ownership labels.
    lens_owned: bool = False

    def to_dict(self) -> dict[str, Any]:
        payload = {
            "id": self.id,
            "title": self.title,
            "kind": self.kind,
            "name": self.name,
            "namespace": self.namespace,
            "required": self.required,
        }
        if self.selector:
            payload["selector"] = self.selector
        if self.lens_owned:
            payload["lensOwned"] = True
        return payload


@dataclass(frozen=True)
class AdminCleanupScript:
    """The generated Orchestration administrator cleanup script and its verification metadata."""

    filename: str
    script: str
    instructions: str
    cleanup_digest: str
    operations: tuple[CleanupOperation, ...]
    marker: dict[str, str | None]
    can_verify_marker: bool
    warnings: tuple[str, ...]


_K8S_LABEL_VALUE = re.compile(r"^[A-Za-z0-9]([A-Za-z0-9._-]*[A-Za-z0-9])?$")


def cleanup_cluster_label_value(cluster_id: str) -> str:
    """Return a Kubernetes-valid label value (<= 63 chars, alphanumeric ends) for ``cluster_id``."""
    cluster = _validate_cluster_id(cluster_id)
    if len(cluster) <= 63 and _K8S_LABEL_VALUE.fullmatch(cluster):
        return cluster
    return hashlib.sha256(cluster.encode("utf-8")).hexdigest()[:16]


def cleanup_marker_name(cluster_id: str) -> str:
    """Return the DNS-1123 ConfigMap name used to verify Orchestration administrator cleanup."""
    cluster = _validate_cluster_id(cluster_id)
    candidate = f"lens-admin-cleanup-{cluster}"
    if len(candidate) <= 63 and _DNS1123_LABEL.fullmatch(candidate):
        return candidate
    digest = hashlib.sha256(cluster.encode("utf-8")).hexdigest()[:16]
    return f"lens-admin-cleanup-{digest}"


def _cluster_role_suffix(cluster_id: str) -> str:
    """A short DNS-1123 suffix that keeps marker-reader Roles per cluster."""
    cluster = _validate_cluster_id(cluster_id).lower()
    cleaned = re.sub(r"[^a-z0-9-]+", "-", cluster).strip("-")
    suffix = cleaned[:8].strip("-")
    if suffix:
        return suffix
    return hashlib.sha256(cluster.encode("utf-8")).hexdigest()[:8]


def marker_reader_role_name(cluster_id: str) -> str:
    """Per-cluster Role that grants the edit identity get on one marker."""
    return f"lens-marker-reader-{_cluster_role_suffix(cluster_id)}"


def cleanup_marker_reader_role_name(cluster_id: str) -> str:
    """Per-cluster Role that grants the edit identity get on the cleanup marker."""
    return f"lens-cleanup-marker-reader-{_cluster_role_suffix(cluster_id)}"


def monitoring_operator_role_name_for_lens_namespace(lens_namespace: str) -> str:
    """Role that lets the Lens identity read a reused monitoring stack.

    Tied to the lens namespace, not the cluster: a namespace reuses the same
    monitoring read grant for every Lens cluster that points at it. Always
    hash the full namespace; default ``lens-system-*`` namespaces share the
    same first eight characters and would otherwise collide.
    """
    digest = hashlib.sha256(str(lens_namespace or "").encode("utf-8")).hexdigest()[:8]
    return f"lens-monitoring-operator-{digest}"


def monitoring_operator_role_name(cluster_id: str, *, lens_namespace: str | None = None) -> str:
    """Role that lets the edit identity read a reused monitoring stack.

    ``lens_namespace`` is authoritative when supplied; the cluster suffix is
    kept only for legacy callers that do not have the namespace at hand.
    """
    if lens_namespace:
        return monitoring_operator_role_name_for_lens_namespace(lens_namespace)
    return f"lens-monitoring-operator-{_cluster_role_suffix(cluster_id)}"


def lens_namespace_operator_role_name(cluster_id: str) -> str:
    """Namespace-level Role for the Lens namespace's namespaced operations."""
    del cluster_id
    return "lens-namespace-operator"


def gateway_operator_role_name(cluster_id: str) -> str:
    """Per-cluster Role for the Gateway namespace's namespaced operations."""
    return f"lens-gateway-operator-{_cluster_role_suffix(cluster_id)}"


def operator_role_name_for_namespace(
    cluster_id: str,
    namespace: str,
    *,
    lens_namespace: str,
) -> str:
    """Return the operator Role name that owns one plan namespace."""
    if namespace == lens_namespace:
        return lens_namespace_operator_role_name(cluster_id)
    return gateway_operator_role_name(cluster_id)


def _validate_cleanup_operation(
    operation: CleanupOperation,
    *,
    blocked_namespaces: set[str] | frozenset[str],
) -> CleanupOperation:
    op_id = _validate_operation_id(operation.id)
    title = _text(operation.title, f"operation {op_id!r} title")
    if operation.kind not in _CLEANUP_KIND_SPECS:
        raise AdminScriptValidationError(f"unsupported cleanup kind {operation.kind!r}")
    if operation.kind == "namespace":
        from llm_d_lens.deploy.namespace_pool import is_pool_namespace  # noqa: PLC0415

        name = _validate_namespace(operation.name, f"operation {op_id!r} namespace name")
        if operation.namespace is not None:
            raise AdminScriptValidationError(f"namespace operation {op_id!r} must not declare a namespace")
        if is_pool_namespace(name):
            raise AdminScriptValidationError(f"refusing to delete deployment pool namespace {name!r}")
        if name in blocked_namespaces:
            raise AdminScriptValidationError(f"refusing to delete protected namespace {name!r}")
        namespace = None
    elif operation.kind in {"namespace-contents", "namespace-claim"}:
        from llm_d_lens.deploy.namespace_pool import is_pool_namespace  # noqa: PLC0415

        name = _validate_namespace(operation.name, f"operation {op_id!r} namespace name")
        if operation.namespace is not None:
            raise AdminScriptValidationError(f"{operation.kind} operation {op_id!r} must not declare a namespace")
        if not is_pool_namespace(name):
            raise AdminScriptValidationError(
                f"{operation.kind} operation {op_id!r} only supports deployment pool namespaces"
            )
        if name in blocked_namespaces:
            raise AdminScriptValidationError(f"refusing to clean protected namespace {name!r}")
        namespace = None
    elif operation.kind in _CLUSTER_SCOPED_CLEANUP_KINDS:
        name = _validate_resource_name(operation.name, f"operation {op_id!r} resource name")
        if operation.namespace is not None:
            raise AdminScriptValidationError(f"{operation.kind} operation {op_id!r} must not declare a namespace")
        namespace = None
    else:
        name = _validate_resource_name(operation.name, f"operation {op_id!r} resource name")
        if not operation.namespace:
            raise AdminScriptValidationError(f"cleanup operation {op_id!r} requires a namespace")
        namespace = _validate_namespace(operation.namespace, f"operation {op_id!r} namespace")
    selector = None
    if operation.kind == "configmap-selector":
        selector = _validate_selector(operation.selector or "", f"operation {op_id!r} label selector")
    return CleanupOperation(
        id=op_id,
        title=title,
        kind=operation.kind,
        name=name,
        namespace=namespace,
        required=bool(operation.required),
        selector=selector,
        lens_owned=bool(operation.lens_owned),
    )


def _cleanup_sort_key(operation: CleanupOperation) -> tuple[str, str, str, str]:
    return (operation.id, operation.kind, operation.namespace or "", operation.name)


def cleanup_digest(cluster_id: str, operations: Iterable[CleanupOperation]) -> str:
    """Compute a deterministic SHA-256 digest over sorted canonical ``required=True`` ops."""
    cluster = _validate_cluster_id(cluster_id)
    deduped: dict[tuple[str, str, str, str], CleanupOperation] = {}
    for operation in operations:
        validated = _validate_cleanup_operation(operation, blocked_namespaces=())
        if not validated.required:
            continue
        deduped.setdefault(_cleanup_sort_key(validated), validated)
    canonical_ops = [
        {
            "id": op.id,
            "kind": op.kind,
            "name": op.name,
            "namespace": op.namespace,
        }
        for op in sorted(deduped.values(), key=_cleanup_sort_key)
    ]
    payload = json.dumps({"clusterId": cluster, "operations": canonical_ops}, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _cleanup_marker_lines(
    *,
    cluster_id: str,
    marker_namespace: str,
    marker_name: str,
    digest: str,
) -> list[str]:
    cluster_label = cleanup_cluster_label_value(cluster_id)
    return [
        f"CLUSTER_ID={_quote(cluster_id, 'cluster id')}",
        f"CLUSTER_LABEL={_quote(cluster_label, 'cluster label')}",
        f"MARKER_NAMESPACE={_quote(marker_namespace, 'marker namespace')}",
        f"MARKER_NAME={_quote(marker_name, 'marker name')}",
        f"CLEANUP_DIGEST={_quote(digest, 'cleanup digest')}",
        'DONE_OPS=""',
        'TMP_DIR="$(mktemp -d "${TMPDIR:-/tmp}/lens-cleanup.XXXXXX")"',
        'chmod 700 "$TMP_DIR"',
        'STARTED_AT="$(date -u +%Y-%m-%dT%H:%M:%SZ)"',
        'OP_STATE_FILE="$TMP_DIR/op-states"',
        ': > "$OP_STATE_FILE"',
        'CURRENT_OP=""',
        "",
        """lens_json_escape() {
  local s="$1"
  s="${s//\\\\/\\\\\\\\}"
  s="${s//\\"/\\\\\\"}"
  printf '%s' "$s"
}""",
        "",
        "record_op_state() {",
        '  local op_id="$1" state="$2" detail="${3:-}" at',
        '  [[ -n "$op_id" ]] || return 0',
        '  at="$(date -u +%Y-%m-%dT%H:%M:%SZ)"',
        "  detail=\"${detail//$'\\r'/ }\"",
        "  detail=\"${detail//$'\\n'/ }\"",
        '  printf \'%s|%s|%s|%s\\n\' "$op_id" "$state" "$at" "$detail" >> "$OP_STATE_FILE"',
        '  kubectl patch configmap "$MARKER_NAME" -n "$MARKER_NAMESPACE" --type merge '
        '-p "{\\"data\\":{\\"op.$op_id.state\\":\\"$state\\",\\"op.$op_id.at\\":\\"$at\\",'
        '\\"op.$op_id.detail\\":\\"$(lens_json_escape "$detail")\\"}}" >/dev/null 2>&1 || true',
        "}",
        "",
        "append_done() {",
        '  local op_id="$1" component_var="${2:-}" state="done"',
        '  if [[ -n "$component_var" ]]; then',
        '    case "${!component_var:-}" in running|skipped-existing) state="skipped-existing" ;; esac',
        "  fi",
        '  record_op_state "$op_id" "$state" ""',
        '  CURRENT_OP=""',
        '  if [[ -n "$DONE_OPS" ]]; then DONE_OPS="$DONE_OPS,$op_id"; else DONE_OPS="$op_id"; fi',
        "}",
        "",
        "create_marker() {",
        '  kubectl get namespace "$MARKER_NAMESPACE" >/dev/null 2>&1 '
        '|| kubectl create namespace "$MARKER_NAMESPACE" >/dev/null 2>&1 || true',
        "  write_marker in-progress || true",
        "}",
        "",
        'cleanup() { rm -rf -- "$TMP_DIR"; }',
        "",
        "on_exit() {",
        "  local status=$?",
        "  if (( status != 0 )); then write_marker failed || true; fi",
        "  cleanup",
        "}",
        """trap 'if [[ -n "${CURRENT_OP:-}" ]]; then
  record_op_state "$CURRENT_OP" failed "command failed: $BASH_COMMAND"
  CURRENT_OP=""
fi
write_marker failed || true' ERR""",
        "trap on_exit EXIT",
        "",
        "# Escape one YAML double-quoted scalar: drop newlines and escape slashes/quotes.",
        "lens_marker_escape() {",
        "  printf '%s' \"$1\" | tr -d '\\r\\n' | sed -e 's/\\\\/\\\\\\\\/g' -e 's/\"/\\\\\"/g'",
        "}",
        "lens_marker_line() {",
        '  printf \'  %s: "%s"\\n\' "$1" "$(lens_marker_escape "$2")" >> "$TMP_DIR/marker.yaml"',
        "}",
        "",
        "write_marker() {",
        '  local status="$1"',
        "  local completed_at op_id op_state op_at op_detail",
        '  completed_at="$(date -u +%Y-%m-%dT%H:%M:%SZ)"',
        '  if [[ "$status" == "in-progress" ]]; then completed_at=""; fi',
        '  cat > "$TMP_DIR/marker.yaml" <<MARKER_YAML',
        "apiVersion: v1",
        "kind: ConfigMap",
        "metadata:",
        '  name: "$MARKER_NAME"',
        '  namespace: "$MARKER_NAMESPACE"',
        "  labels:",
        "    app.kubernetes.io/managed-by: lens",
        '    lens.llm-d.ai/cleanup-cluster: "$CLUSTER_LABEL"',
        "data:",
        '  clusterId: "$CLUSTER_ID"',
        '  cleanupDigest: "$CLEANUP_DIGEST"',
        '  startedAt: "$STARTED_AT"',
        '  operations: "$DONE_OPS"',
        '  status: "$status"',
        '  completedAt: "$completed_at"',
        "MARKER_YAML",
        '  if [[ -s "$OP_STATE_FILE" ]]; then',
        '    while IFS="|" read -r op_id op_state op_at op_detail; do',
        '      [[ -n "$op_id" ]] || continue',
        '      lens_marker_line "op.$op_id.state" "$op_state"',
        '      lens_marker_line "op.$op_id.at" "$op_at"',
        '      lens_marker_line "op.$op_id.clusterId" "$CLUSTER_ID"',
        '      [[ -n "$op_detail" ]] && lens_marker_line "op.$op_id.detail" "$op_detail"',
        '    done < "$OP_STATE_FILE"',
        "  fi",
        '  kubectl apply -f - >/dev/null < "$TMP_DIR/marker.yaml"',
        "}",
    ]


def render_admin_cleanup_script(
    *,
    cluster_id: str,
    operations: Iterable[CleanupOperation],
    marker_namespace: str | None = None,
    protected_namespaces: Iterable[str] = (),
    warnings: Iterable[str] = (),
    cleanup_digest_override: str | None = None,
    grant_marker_read: bool = False,
    marker_rbac_subject: Mapping[str, Any] | None = None,
    marker_rbac_role_name: str | None = None,
) -> AdminCleanupScript:
    """Render an idempotent Orchestration administrator cleanup script and ConfigMap marker handoff."""
    cluster = _validate_cluster_id(cluster_id)
    marker_ns = _validate_namespace(marker_namespace, "marker namespace") if marker_namespace else None
    blocked_namespaces: set[str] = set(_NON_DELETABLE_CLEANUP_NAMESPACES)
    if marker_ns:
        blocked_namespaces.add(marker_ns)
    for item in protected_namespaces:
        if item:
            blocked_namespaces.add(_validate_namespace(item, "protected namespace"))

    deduped: dict[tuple[str, str, str, str], CleanupOperation] = {}
    for operation in operations:
        validated = _validate_cleanup_operation(operation, blocked_namespaces=blocked_namespaces)
        deduped.setdefault(_cleanup_sort_key(validated), validated)
    if not deduped:
        raise AdminScriptValidationError("at least one cleanup operation is required")

    helm_ops = [op for op in deduped.values() if op.kind == "helm_release"]
    # Per-cluster Roles/RoleBindings grant the identity the permissions used by
    # all other cleanup operations, so they are removed last.
    trailing_rbac_ops = [op for op in deduped.values() if op.kind in {"role", "rolebinding"}]
    resource_ops = [
        op
        for op in deduped.values()
        if op.kind not in {"helm_release", "namespace", "secret-if-unowned", "role", "rolebinding"}
    ]
    namespace_ops = [op for op in deduped.values() if op.kind == "namespace"]
    # Controller-generated per-Gateway Secrets are recreated while the Gateway
    # exists, so delete them after the namespace/Gateway cleanup.
    trailing_secret_ops = [op for op in deduped.values() if op.kind == "secret-if-unowned"]
    ordered_ops = (*helm_ops, *resource_ops, *namespace_ops, *trailing_rbac_ops, *trailing_secret_ops)

    if cleanup_digest_override is not None:
        digest = _validate_operation_id(cleanup_digest_override)
    else:
        digest = cleanup_digest(cluster, ordered_ops)

    marker_name = cleanup_marker_name(cluster)
    warning_list = list(dict.fromkeys(_text(item, "warning") for item in warnings if item))
    if marker_ns is None:
        warning_list.append(
            "No non-deletable marker namespace is available; after running this script, "
            "use Confirm & Delete Record in Lens."
        )

    lines: list[str] = [
        "#!/usr/bin/env bash",
        "# Lens Orchestration administrator cluster cleanup script.",
        f"# cluster: {cluster}",
        f"# cleanupDigest: {digest}",
        f"# operations: {','.join(op.id for op in ordered_ops)}",
        "#",
        "# Run this once with an Orchestration administrator kubeconfig. It is idempotent and",
        "# contains no Lens identity, kubeconfig, or user secret.",
        "",
        "set -euo pipefail",
        "umask 077",
        "",
    ]
    if marker_ns is not None:
        lines.extend(
            _cleanup_marker_lines(
                cluster_id=cluster,
                marker_namespace=marker_ns,
                marker_name=marker_name,
                digest=digest,
            )
        )
        lines.append("")
    else:
        lines.append(f"CLUSTER_ID={_quote(cluster, 'cluster id')}")
        lines.append(f"CLEANUP_DIGEST={_quote(digest, 'cleanup digest')}")
        lines.append("")

    if marker_ns is not None and grant_marker_read:
        # Deletion verification reads the same marker with the edit identity.
        # Grant exactly that ConfigMap, never a broader ConfigMap read.
        from llm_d_lens.cluster.capabilities import CheckRule  # noqa: PLC0415

        marker_check = CheckRule(
            verb="get",
            api_group="",
            resource="configmaps",
            scope="namespace",
            namespace=marker_ns,
            name=marker_name,
        )
        lines.extend(
            _prepare_lens_operator_rbac_block(
                marker_ns,
                marker_rbac_subject,
                (marker_check,),
                warning_list=warning_list,
                marker_name=marker_name,
                role_name=marker_rbac_role_name or cleanup_marker_reader_role_name(cluster),
            )
        )

    if any(op.kind == "helm_release" for op in ordered_ops):
        lines.extend(
            [
                "if ! command -v helm >/dev/null 2>&1; then",
                "  printf 'helm is required to uninstall the Lens Helm releases in this script.\\n' >&2",
                "  exit 1",
                "fi",
                "",
            ]
        )

    if marker_ns is not None:
        lines.append("create_marker")
    for op in ordered_ops:
        lines.append(f"# operation: {op.id} - {op.title}")
        lines.append(f"CURRENT_OP={_quote(op.id, 'operation id')}")
        if op.kind == "namespace-contents":
            from llm_d_lens.deploy.namespace_pool import (  # noqa: PLC0415
                LEASE_NAME,
                bash_namespace_cleanup_lines,
                claim_holder_prefix,
            )

            q_ns = _quote(op.name, "namespace")
            q_prefix = _quote(claim_holder_prefix(cluster), "claim holder prefix")
            lines.extend(
                [
                    f'if ! CLAIM_HOLDER="$(kubectl get lease {LEASE_NAME} --namespace {q_ns} '
                    "--ignore-not-found=true -o jsonpath='{.spec.holderIdentity}')\"; then",
                    f"  printf 'Cannot read the claim Lease in namespace %s; aborting.\\n' {q_ns} >&2",
                    "  exit 1",
                    "fi",
                    f'if [[ -n "$CLAIM_HOLDER" && "$CLAIM_HOLDER" != {q_prefix}* ]]; then',
                    f"  printf 'Skipping namespace %s: claimed by another Lens installation.\\n' {q_ns} >&2",
                    "else",
                ]
            )
            lines.extend(f"  {line}" if line else "" for line in bash_namespace_cleanup_lines(op.name))
            lines.append("fi")
        elif op.kind == "namespace-claim":
            from llm_d_lens.deploy.namespace_pool import LEASE_NAME, claim_holder_prefix  # noqa: PLC0415

            q_ns = _quote(op.name, "namespace")
            q_prefix = _quote(claim_holder_prefix(cluster), "claim holder prefix")
            patch_guard = (
                "    if kubectl patch lease "
                + LEASE_NAME
                + " --namespace "
                + q_ns
                + " --type merge -p "
                + '"{\\"metadata\\":{\\"resourceVersion\\":\\"$CLAIM_RV\\"},\\"spec\\":{\\"renewTime\\":'
                + '\\"$(date -u +%Y-%m-%dT%H:%M:%S.000000Z)\\",\\"leaseDurationSeconds\\":1800}}"'
                + " >/dev/null 2>&1; then"
            )
            lines.extend(
                [
                    f'if ! CLAIM_INFO="$(kubectl get lease {LEASE_NAME} --namespace {q_ns} '
                    "--ignore-not-found=true "
                    '-o jsonpath=\'{.spec.holderIdentity}{"\\t"}{.metadata.resourceVersion}\')"; then',
                    f"  printf 'Cannot read the claim Lease in namespace %s; aborting.\\n' {q_ns} >&2",
                    "  exit 1",
                    "fi",
                    "IFS=$'\\t' read -r CLAIM_HOLDER CLAIM_RV <<< \"$CLAIM_INFO\"",
                    f'if [[ -z "$CLAIM_HOLDER" || "$CLAIM_HOLDER" == {q_prefix}* ]]; then',
                    '  if [[ -z "$CLAIM_HOLDER" ]]; then',
                    f"    kubectl delete lease {LEASE_NAME} --namespace {q_ns} --ignore-not-found=true",
                    '  elif [[ -n "$CLAIM_RV" ]]; then',
                    patch_guard,
                    f"      kubectl delete lease {LEASE_NAME} --namespace {q_ns} --ignore-not-found=true",
                    "    else",
                    f"      printf 'Skipping namespace %s: the claim Lease changed; rerun the script.\\n' {q_ns} >&2",
                    "    fi",
                    "  else",
                    f"      printf 'Skipping namespace %s: cannot read the claim Lease resourceVersion.\\n' {q_ns} >&2",
                    "  fi",
                    "fi",
                ]
            )
        elif op.kind == "secret-if-unowned":
            q_name = _quote(op.name, "secret name")
            q_ns = _quote(op.namespace or "", "secret namespace")
            lines.extend(
                [
                    f'if ! FILTER_SECRET_INFO="$(kubectl get secret {q_name} --namespace {q_ns} '
                    "--ignore-not-found=true "
                    '-o jsonpath=\'{.metadata.name}{"\\t"}{.metadata.ownerReferences}\')"; then',
                    f"  printf 'Cannot read secret %s/%s; aborting.\\n' {q_ns} {q_name} >&2",
                    "  exit 1",
                    "fi",
                    "IFS=$'\\t' read -r FILTER_SECRET_NAME FILTER_SECRET_OWNER <<< \"$FILTER_SECRET_INFO\"",
                    'if [ -n "$FILTER_SECRET_NAME" ] && [ -z "$FILTER_SECRET_OWNER" ]; then',
                    f"  kubectl delete secret {q_name} --namespace {q_ns} --ignore-not-found=true",
                    'elif [ -n "$FILTER_SECRET_NAME" ]; then',
                    f"  printf 'Skipping secret %s/%s: it has ownerReferences.\\n' {q_ns} {q_name} >&2",
                    "fi",
                ]
            )
        elif op.kind == "gateway-if-owned":
            q_name = _quote(op.name, "gateway name")
            q_ns = _quote(op.namespace or "", "gateway namespace")
            jsonpath_label = MANAGED_LABEL.replace(".", "\\.")
            q_managed = _quote(MANAGED_VALUE, "managed label value")
            lines.extend(
                [
                    f'if ! GATEWAY_PART_OF="$(kubectl get gateway {q_name} --namespace {q_ns} '
                    "--ignore-not-found=true "
                    f"-o jsonpath='{{.metadata.labels.{jsonpath_label}}}')\"; then",
                    f"  printf 'Cannot read gateway %s/%s; aborting.\\n' {q_ns} {q_name} >&2",
                    "  exit 1",
                    "fi",
                    f'if [ "$GATEWAY_PART_OF" = {q_managed} ]; then',
                    f"  kubectl delete gateway {q_name} --namespace {q_ns} --ignore-not-found=true",
                    "else",
                    f"  printf 'Skipping gateway %s/%s: not labelled as Lens-managed.\\n' {q_ns} {q_name} >&2",
                    "fi",
                ]
            )
        elif op.kind == "configmap-selector":
            q_selector = _quote(op.selector or "", "label selector")
            q_ns = _quote(op.namespace or "", "namespace")
            lines.append(f"kubectl delete configmaps --namespace {q_ns} -l {q_selector} --ignore-not-found=true")
        elif op.kind == "helm_release":
            q_name = _quote(op.name, "helm release")
            q_ns = _quote(op.namespace or "", "helm namespace")
            q_selector = _quote(
                f"owner=helm,name={op.name},{LENS_HELM_RELEASE_SELECTOR}",
                "helm release selector",
            )
            lines.append(
                f"if command -v helm >/dev/null 2>&1 && helm status {q_name} --namespace {q_ns} >/dev/null 2>&1; then"
            )
            if op.lens_owned:
                lines.append(f"  helm uninstall {q_name} --namespace {q_ns}")
            else:
                lines.append(
                    f'  if [[ -n "$(kubectl get secret --namespace {q_ns} '
                    f'-l {q_selector} -o name 2>/dev/null)" ]]; then'
                )
                lines.append(f"    helm uninstall {q_name} --namespace {q_ns}")
                lines.append("  else")
                lines.append(
                    f"    printf 'Skipping Helm release %s/%s: not labelled as Lens-managed.\\n' {q_ns} {q_name} >&2"
                )
                lines.append("  fi")
            lines.append("fi")
        else:
            kubectl_resource, crd_name = _CLEANUP_KIND_SPECS[op.kind]
            args = ["kubectl", "delete", kubectl_resource, op.name]
            if op.namespace:
                args.extend(["--namespace", op.namespace])
            args.append("--ignore-not-found=true")
            command = " ".join(_quote(part, "kubectl argument") for part in args)
            if crd_name is not None:
                lines.append(f"if kubectl get crd {_quote(crd_name, 'crd name')} >/dev/null 2>&1; then")
                lines.append(f"  {command}")
                lines.append("fi")
            else:
                lines.append(command)
        if marker_ns is not None:
            lines.append(f"append_done {_quote(op.id, 'operation id')}")
        lines.append("")

    if marker_ns is not None:
        lines.extend(
            [
                "write_marker completed",
                "printf 'Lens Orchestration administrator cleanup completed for cluster %s (digest %s)\\n' "
                '"$CLUSTER_ID" "$CLEANUP_DIGEST"',
                "",
            ]
        )
    else:
        lines.extend(
            [
                "printf 'Lens Orchestration administrator cleanup completed for cluster %s (digest %s)\\n' "
                '"$CLUSTER_ID" "$CLEANUP_DIGEST"',
                "",
            ]
        )

    instructions = (
        "Ask an Orchestration administrator to run this idempotent cleanup script once with an Orchestration "
        "administrator kubeconfig, then click Re-check & Delete in Lens."
        if marker_ns is not None
        else "Ask an Orchestration administrator to run this idempotent cleanup script once with an Orchestration "
        "administrator kubeconfig, then confirm record deletion in Lens."
    )
    safe_cluster = re.sub(r"[^A-Za-z0-9._-]", "-", cluster)[:32].strip(".-") or "cluster"
    return AdminCleanupScript(
        filename=f"lens-admin-cleanup-{safe_cluster}.sh",
        script="\n".join(lines),
        instructions=instructions,
        cleanup_digest=digest,
        operations=ordered_ops,
        marker={"namespace": marker_ns, "name": marker_name},
        can_verify_marker=marker_ns is not None,
        warnings=tuple(warning_list),
    )
