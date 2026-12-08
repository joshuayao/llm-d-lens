"""Gateway Mode (llm-d) resource rendering for the model-service data plane.

Replaces the Agent Router renderer (Envoy AI Gateway ``AIServiceBackend`` /
``AIGatewayRoute``). Under the target design the cluster installs ONE shared
Gateway (provider-selectable), each deployment owns its ``InferencePool`` + EPP,
and each model service publishes an ``HTTPRoute`` -> ``InferencePool`` plus an
IPP model-mapping ``ConfigMap``.

Design reference: docs/design/model-service-design.md#lens-model-service-design-per-cluster-native-llm-d
sections 5, 10.
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import re
import tarfile
import tempfile
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any, Literal

from llm_d_lens.infrastructure import yaml_dumps, yaml_dumps_all
from llm_d_lens.infrastructure.hostos import current_host
from llm_d_lens.infrastructure.kubernetes import DAEMONSET_NOSCHEDULE_TOLERATIONS, merge_tolerations
from llm_d_lens.infrastructure.network import hostinfo
from llm_d_lens.model_service.contracts import MAX_BACKEND_WEIGHT
from llm_d_lens.versions import gateway_provider_version

GATEWAY_API = "gateway.networking.k8s.io/v1"
#: Bare API group: ``targetRefs[].group`` / ``parentRefs[].group`` must be the
#: group only (never version-qualified), unlike ``apiVersion``.
GATEWAY_API_GROUP = "gateway.networking.k8s.io"
ENVOY_GATEWAY_API = "gateway.envoyproxy.io/v1alpha1"
#: Bare API group for ``EnvoyProxy`` parametersRef ``group``.
ENVOY_GATEWAY_API_GROUP = "gateway.envoyproxy.io"
AGENTGATEWAY_API = "agentgateway.dev/v1alpha1"
#: Bare API group for ``AgentgatewayParameters`` parametersRef ``group``.
AGENTGATEWAY_API_GROUP = "agentgateway.dev"
#: Bare API group for ``backendRefs[].group`` / ``ReferenceGrant.to[].group``.
INFERENCE_POOL_API_GROUP = "inference.networking.k8s.io"
BASE_MODEL_HEADER = "X-Gateway-Base-Model-Name"
MANAGED_LABEL = "app.kubernetes.io/part-of"
MANAGED_VALUE = "lens-inference-gateway"
MODEL_SERVICE_LABEL = "lens.llm-d.ai/model-service-id"
CLUSTER_LABEL = "lens.llm-d.ai/cluster-id"
REWRITE_MANAGED_LABEL = "lens.llm-d.ai/rewrite-managed"
INFERENCE_MODEL_REWRITE_CRD = "inferencemodelrewrites.llm-d.ai"
INFERENCE_MODEL_REWRITE_API = "llm-d.ai/v1alpha2"
#: Records which Gateway provider (istio / gke / agentgateway / envoy-ai-gateway) a
#: resource belongs to, so the chosen implementation is visible on the cluster.
GATEWAY_PROVIDER_LABEL = "lens.ai/gateway-provider"
IPP_MANAGED_LABEL = "inference.llm-d.ai/ipp-managed"
#: Marks the provider ext_authz policy/Service documents in a handoff manifest set.
AUTHZ_DOC_ANNOTATION = "lens.llm-d.ai/authz"
#: Content hash of a rendered route/model document. Lens writes it so live
#: verification can prove the object matches the current desired manifest.
CONTENT_HASH_ANNOTATION = "lens.llm-d.ai/content-hash"


def document_content_hash(document: Mapping[str, Any]) -> str:
    """Stable hash of a manifest excluding its own content-hash annotation."""
    clone = dict(document)
    metadata = dict(clone.get("metadata") or {})
    annotations = dict(metadata.get("annotations") or {})
    annotations.pop(CONTENT_HASH_ANNOTATION, None)
    if annotations:
        metadata["annotations"] = annotations
    else:
        metadata.pop("annotations", None)
    clone["metadata"] = metadata
    canonical = json.dumps(clone, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def stamp_document_content_hash(document: Mapping[str, Any]) -> dict[str, Any]:
    """Return a copy of ``document`` carrying its content-hash annotation."""
    stamped = dict(document)
    metadata = dict(stamped.get("metadata") or {})
    annotations = dict(metadata.get("annotations") or {})
    annotations[CONTENT_HASH_ANNOTATION] = document_content_hash(document)
    metadata["annotations"] = annotations
    stamped["metadata"] = metadata
    return stamped


GatewayProvider = Literal["istio", "gke", "agentgateway", "envoy-ai-gateway"]

#: Identity headers Lens' ``/authorize`` returns and the Gateway must inject upstream.
#: ``x-llm-d-inference-fairness-id`` is what the EPP turns into the ``fairness_id``
#: metric label the usage sync attributes back to a user/API key.
AUTHZ_HEADERS = ("x-llm-d-inference-fairness-id", "x-lens-user-id")
#: Header the authz server sets on 401/404 so istio can surface the reason downstream.
AUTHZ_ERROR_HEADER = "x-lens-error"
AUTHZ_SERVICE_NAME = "lens-authz"
#: Fixed in-cluster port of the ``lens-authz`` Service. The provider's ext_authz
#: config is baked at install time, so this port is stable; its Endpoints point at
#: Lens' live serving port, which can move without reinstalling the Gateway.
AUTHZ_SERVICE_PORT = 8081
AUTHZ_PATH = "/api/v1/internal/model-gateway/authorize"
#: Opt-in TLS origination for the Istio authz hop when Lens serves authz over
#: HTTPS with a certificate Istio cannot verify (for example a local self-signed
#: certificate). This deliberately disables certificate verification.
AUTHZ_TLS_INSECURE_ENV = "LENS_MODEL_GATEWAY_AUTHZ_TLS_INSECURE"
AUTHZ_TLS_DR_NAME = f"{AUTHZ_SERVICE_NAME}-tls"


def authz_tls_insecure_enabled() -> bool:
    """Whether to originate unverified TLS to the Istio authz backend.

    An explicit env value wins; otherwise follow whether Lens itself serves HTTPS,
    since plain-HTTP ext_authz to an HTTPS backend fails every request with 503.
    """
    value = os.environ.get(AUTHZ_TLS_INSECURE_ENV, "").strip().lower()
    if value:
        return value in {"1", "true", "yes", "on"}
    return hostinfo.current_serving_tls()


def authz_path(cluster_id: str | None) -> str:
    """Legacy authz path carrying the Lens cluster record id."""
    return f"{AUTHZ_PATH}/cluster/{cluster_id}" if cluster_id else AUTHZ_PATH


def authz_gateway_path(gateway_uid: str | None) -> str:
    """Authz path carrying the live Gateway object UID."""
    return f"{AUTHZ_PATH}/gateway/{gateway_uid}" if gateway_uid else AUTHZ_PATH


def _clean_authz_path(path: str | None) -> str | None:
    if not isinstance(path, str):
        return None
    cleaned = path.strip()
    # Agentgateway ``path`` is a CEL expression; Lens pins it as a string literal.
    if len(cleaned) >= 2 and cleaned[0] == cleaned[-1] and cleaned[0] in {'"', "'"}:
        cleaned = cleaned[1:-1]
    return cleaned


def authz_path_gateway_uid(path: str | None) -> str | None:
    """Live Gateway UID embedded in one ext_authz authorize path, if any."""
    cleaned = _clean_authz_path(path)
    if cleaned is None:
        return None
    prefix = f"{AUTHZ_PATH}/gateway/"
    if not cleaned.startswith(prefix):
        return None
    identifier = cleaned[len(prefix) :].strip("/")
    return identifier.split("/", 1)[0] or None


def authz_path_cluster_id(path: str | None) -> str | None:
    """Cluster id embedded in one legacy ext_authz authorize path, if any."""
    cleaned = _clean_authz_path(path)
    if cleaned is None:
        return None
    prefix = f"{AUTHZ_PATH}/cluster/"
    if not cleaned.startswith(prefix):
        return None
    identifier = cleaned[len(prefix) :].strip("/")
    return identifier.split("/", 1)[0] or None


def authz_policy_matches_cluster(
    policy: Mapping[str, Any],
    provider: str,
    cluster_id: str,
    gateway_uid: str | None = None,
    legacy_cluster_ids: Iterable[str] = (),
) -> bool:
    """Whether every readable authorize path targets this cluster or live Gateway."""
    paths = authz_policy_paths(provider, policy)
    if not paths:
        return False
    accepted_cluster_ids = {cluster_id, *[str(item) for item in legacy_cluster_ids if str(item)]}
    for path in paths:
        if gateway_uid and authz_path_gateway_uid(path) == gateway_uid:
            continue
        if authz_path_cluster_id(path) in accepted_cluster_ids:
            continue
        return False
    return True


def authz_policy_targets_gateway(
    policy: Mapping[str, Any],
    provider: str,
    *,
    namespace: str,
    gateway_name: str,
) -> bool:
    """Whether a provider ext_authz policy is attached to the given shared Gateway."""
    spec = policy.get("spec") if isinstance(policy.get("spec"), Mapping) else {}
    if provider == "istio":
        selector = spec.get("workloadSelector") if isinstance(spec.get("workloadSelector"), Mapping) else {}
        labels = selector.get("labels") if isinstance(selector.get("labels"), Mapping) else {}
        return labels.get("gateway.networking.k8s.io/gateway-name") == gateway_name
    refs = spec.get("targetRefs")
    if not isinstance(refs, list):
        single = spec.get("targetRef")
        refs = [single] if isinstance(single, Mapping) else []
    for ref in refs:
        if not isinstance(ref, Mapping):
            continue
        if str(ref.get("kind") or "") != "Gateway":
            continue
        if str(ref.get("name") or "") != gateway_name:
            continue
        if str(ref.get("namespace") or namespace) != namespace:
            continue
        return True
    return False


def authz_policy_paths(provider: str, document: Mapping[str, Any]) -> tuple[str, ...]:
    """Every authorize path carried by one provider ext_authz policy document."""
    spec = document.get("spec") if isinstance(document.get("spec"), Mapping) else {}
    paths: list[str] = []
    if provider == "istio":
        for patch in spec.get("configPatches") or ():
            if not isinstance(patch, Mapping):
                continue
            value = (patch.get("patch") or {}).get("value") if isinstance(patch.get("patch"), Mapping) else None
            if not isinstance(value, Mapping):
                continue
            typed = value.get("typed_config") if isinstance(value.get("typed_config"), Mapping) else {}
            http_service = typed.get("http_service") if isinstance(typed.get("http_service"), Mapping) else {}
            path = http_service.get("path_prefix")
            if isinstance(path, str):
                paths.append(path)
    elif provider == "envoy-ai-gateway":
        ext_auth = spec.get("extAuth") if isinstance(spec.get("extAuth"), Mapping) else {}
        http = ext_auth.get("http") if isinstance(ext_auth.get("http"), Mapping) else {}
        path = http.get("path")
        if isinstance(path, str):
            paths.append(path)
    elif provider == "agentgateway":
        traffic = spec.get("traffic") if isinstance(spec.get("traffic"), Mapping) else {}
        ext_auth = traffic.get("extAuth") if isinstance(traffic.get("extAuth"), Mapping) else {}
        http = ext_auth.get("http") if isinstance(ext_auth.get("http"), Mapping) else {}
        path = http.get("path")
        if isinstance(path, str):
            paths.append(path)
    return tuple(paths)


@dataclass(frozen=True)
class ProviderSpec:
    """How to install one supported Gateway provider and reference its GatewayClass."""

    key: GatewayProvider
    display_name: str
    gateway_class: str
    controller_name: str
    install_commands: tuple[tuple[str, ...], ...]
    envoy_client_traffic_policy: bool = False
    epp_secure_serving: bool = False


#: Install commands/classes mirror the official llm-d gateway recipes
#: (``llm-d/guides/recipes/gateway/*``) and the Envoy AI Gateway guide.
#: Envoy AI Gateway base + InferencePool addon values shipped with Lens.
ENVOY_AI_GATEWAY_VALUES = Path(__file__).resolve().parent / "gateway_values" / "envoy-ai-gateway.values.yaml"
PROVIDER_SPECS: dict[str, ProviderSpec] = {
    "envoy-ai-gateway": ProviderSpec(
        key="envoy-ai-gateway",
        epp_secure_serving=True,
        display_name="Envoy AI Gateway",
        gateway_class="envoy-ai-gateway",
        controller_name="gateway.envoyproxy.io/gatewayclass-controller",
        install_commands=(
            (
                "helm",
                "upgrade",
                "--install",
                "eg",
                "oci://docker.io/envoyproxy/gateway-helm",
                "--version",
                gateway_provider_version("envoy-gateway") or "",
                "-n",
                "envoy-gateway-system",
                "--create-namespace",
                "-f",
                str(ENVOY_AI_GATEWAY_VALUES),
            ),
            (
                "helm",
                "upgrade",
                "--install",
                "aieg-crd",
                "oci://docker.io/envoyproxy/ai-gateway-crds-helm",
                "--version",
                gateway_provider_version("envoy-ai-gateway") or "",
                "-n",
                "envoy-ai-gateway-system",
                "--create-namespace",
            ),
            (
                "helm",
                "upgrade",
                "--install",
                "aieg",
                "oci://docker.io/envoyproxy/ai-gateway-helm",
                "--version",
                gateway_provider_version("envoy-ai-gateway") or "",
                "-n",
                "envoy-ai-gateway-system",
                "--create-namespace",
            ),
        ),
        envoy_client_traffic_policy=True,
    ),
    "istio": ProviderSpec(
        key="istio",
        display_name="Istio",
        gateway_class="istio",
        controller_name="istio.io/gateway-controller",
        install_commands=(
            (
                "istioctl",
                "install",
                "-y",
                "--set",
                "values.pilot.env.ENABLE_GATEWAY_API_INFERENCE_EXTENSION=true",
                "--set",
                "values.pilot.tolerations[0].key=node-role.kubernetes.io/control-plane",
                "--set",
                "values.pilot.tolerations[0].operator=Exists",
                "--set",
                "values.pilot.tolerations[1].key=node-role.kubernetes.io/master",
                "--set",
                "values.pilot.tolerations[1].operator=Exists",
            ),
        ),
    ),
    "agentgateway": ProviderSpec(
        key="agentgateway",
        display_name="Agentgateway",
        gateway_class="agentgateway",
        controller_name="agentgateway.dev/agentgateway",
        install_commands=(
            (
                "helm",
                "upgrade",
                "--install",
                "agentgateway-crds",
                "oci://cr.agentgateway.dev/charts/agentgateway-crds",
                "--namespace",
                "agentgateway-system",
                "--create-namespace",
                "--version",
                gateway_provider_version("agentgateway") or "",
            ),
            (
                "helm",
                "upgrade",
                "--install",
                "agentgateway",
                "oci://cr.agentgateway.dev/charts/agentgateway",
                "--namespace",
                "agentgateway-system",
                "--create-namespace",
                "--version",
                gateway_provider_version("agentgateway") or "",
                "--set",
                "inferenceExtension.enabled=true",
            ),
        ),
    ),
    "gke": ProviderSpec(
        key="gke",
        epp_secure_serving=True,
        display_name="GKE Gateway",
        gateway_class="gke-l7-regional-external-managed",
        controller_name="networking.gke.io/gateway",
        install_commands=(),
    ),
}

DEFAULT_PROVIDER: GatewayProvider = "istio"


def provider_spec(provider: str) -> ProviderSpec:
    """Resolve a provider key to its spec; raises ``ValueError`` when unsupported."""
    try:
        return PROVIDER_SPECS[provider]
    except KeyError as error:
        raise ValueError(f"unsupported gateway provider: {provider}") from error


def available_providers() -> list[str]:
    return sorted(PROVIDER_SPECS)


def epp_secure_serving(*, cluster_id: str | None = None, provider: str | None = None) -> bool:
    """One transport policy for the shared Gateway and a deployment's proxy.

    Selecting a provider does not require its Gateway to be installed. An
    unpublished standalone deployment must remain independently reachable.
    """
    if provider is None and cluster_id:
        from llm_d_lens.cluster.registry import get_cluster

        cluster = get_cluster(cluster_id)
        provider = cluster.gateway_provider if cluster else None
    return provider_spec(provider or DEFAULT_PROVIDER).epp_secure_serving


def default_pool_name(service: str | None) -> str | None:
    """Recover the deployment's InferencePool name from its EPP Service name.

    The llm-d router chart names the InferencePool after the release and the EPP
    Service ``<release>-epp``; strip the suffix so a route can be rendered.
    """
    if not service:
        return None
    return service[:-4] if service.endswith("-epp") else service


def qualified_pool_name(pool_name: str | None, namespace: str | None) -> str | None:
    """Return ``<namespace>/<pool>`` so a default pool name is unique.

    Two deployments in different namespaces can own pools with the same bare name;
    the qualified form is what a member stores (and the topology shows), while the
    HTTPRoute is rendered from the split ``(namespace, pool)`` pair.
    """
    if not pool_name:
        return None
    if "/" in pool_name or not namespace:
        return pool_name
    return f"{namespace}/{pool_name}"


def split_pool_name(value: str | None) -> tuple[str | None, str | None]:
    """Split a stored pool value into ``(namespace, pool_name)``."""
    if not value:
        return None, None
    namespace, sep, name = value.partition("/")
    if sep and name:
        return namespace or None, name
    return None, value


def resource_name(model_name: str, *, fallback: str = "model") -> str:
    """Return a DNS-1123 resource name for a model id (e.g. ``Qwen/Qwen3-0.6B``).

    Model ids contain ``/`` and dots, neither valid in ``metadata.name``; route,
    ConfigMap and ReferenceGrant names must therefore be slugged while the model
    id itself stays in the header match / ``baseModel`` value.
    """
    slug = re.sub(r"[^a-z0-9]+", "-", model_name.lower()).strip("-")
    return slug[:253] or fallback


@dataclass(frozen=True)
class PoolBinding:
    """One ``InferencePool`` backend of a model service's HTTPRoute."""

    pool_name: str
    port: int
    namespace: str | None = None
    weight: int = 1

    def __post_init__(self) -> None:
        if type(self.weight) is not int or not 0 <= self.weight <= MAX_BACKEND_WEIGHT:
            raise ValueError(f"backend weight must be an integer between 0 and {MAX_BACKEND_WEIGHT}")


def _envoy_service(service_type: str, service_port: int | None) -> dict:
    """EnvoyProxy ``envoyService`` block, pinning the exposed NodePort when set."""
    service: dict = {"type": service_type}
    if service_port:
        # Strategic-merge patch onto the generated Service; Service ports merge by
        # ``port``, so this only sets the nodePort on the Gateway's http port.
        service["patch"] = {
            "type": "StrategicMerge",
            "value": {"spec": {"ports": [{"port": 80, "nodePort": service_port}]}},
        }
    return service


def render_inference_gateway(
    *,
    namespace: str,
    gateway_name: str,
    provider: str,
    gateway_class: str | None = None,
    buffer_limit: str = "50Mi",
    service_type: str | None = None,
    service_port: int | None = None,
    tolerations: Sequence[Mapping[str, Any]] | None = None,
    authz_host: str | None = None,
    authz_port: int | None = None,
    authz_cluster_id: str | None = None,
    authz_gateway_uid: str | None = None,
    authz_tls_insecure: bool = False,
) -> str:
    """Render the cluster-level shared Gateway (GatewayClass + Gateway).

    The whole cluster shares one Gateway; deployments and model routes reference it.
    ``service_type`` (e.g. ``NodePort`` on a cluster with no LoadBalancer) sets the
    generated data-plane Service type through the provider's own mechanism: an
    ``EnvoyProxy`` for Envoy Gateway, an ``AgentgatewayParameters`` for Agentgateway,
    or a ``ConfigMap`` ``infrastructure.parametersRef`` for Istio (matching llm-d's
    gateway recipes).
    """
    spec = provider_spec(provider)
    safe_tolerations = merge_tolerations(tolerations or (), strip_kubelet_conditions=True)
    labels = {MANAGED_LABEL: MANAGED_VALUE, GATEWAY_PROVIDER_LABEL: spec.key}
    gateway_labels = dict(labels)
    if spec.key == "istio":
        # llm-d's Istio recipe requires this label for the EPP inference ext_proc.
        gateway_labels["istio.io/enable-inference-extproc"] = "true"
    gateway_class_name = gateway_class or spec.gateway_class
    gateway_spec: dict = {
        "gatewayClassName": gateway_class_name,
        "listeners": [{"name": "http", "protocol": "HTTP", "port": 80}],
    }
    documents: list[dict] = [
        {"apiVersion": "v1", "kind": "Namespace", "metadata": {"name": namespace, "labels": labels}},
        {
            "apiVersion": GATEWAY_API,
            "kind": "GatewayClass",
            "metadata": {"name": gateway_class_name, "labels": labels},
            "spec": {"controllerName": spec.controller_name},
        },
    ]
    if (service_type or safe_tolerations) and spec.envoy_client_traffic_policy:
        proxy_name = f"{gateway_name}-proxy"
        gateway_spec["infrastructure"] = {
            "parametersRef": {
                "group": ENVOY_GATEWAY_API_GROUP,
                "kind": "EnvoyProxy",
                "name": proxy_name,
            }
        }
        kubernetes_cfg: dict[str, Any] = {}
        if service_type:
            kubernetes_cfg["envoyService"] = _envoy_service(service_type, service_port)
        if safe_tolerations:
            kubernetes_cfg["envoyDeployment"] = {"pod": {"tolerations": safe_tolerations}}
        documents.append(
            {
                "apiVersion": ENVOY_GATEWAY_API,
                "kind": "EnvoyProxy",
                "metadata": {"name": proxy_name, "namespace": namespace, "labels": labels},
                "spec": {
                    "provider": {
                        "type": "Kubernetes",
                        "kubernetes": kubernetes_cfg,
                    }
                },
            }
        )
    elif (service_type or safe_tolerations) and spec.key == "istio":
        config_name = f"{gateway_name}-config"
        gateway_spec["infrastructure"] = {"parametersRef": {"group": "", "kind": "ConfigMap", "name": config_name}}
        cm_data: dict[str, str] = {}
        if service_type:
            service_spec = ["spec:", f"  type: {service_type}"]
            if service_port:
                service_spec += ["  ports:", "  - name: http", "    port: 80", f"    nodePort: {service_port}"]
            cm_data["service"] = "\n".join(service_spec) + "\n"
        if safe_tolerations:
            deployment_doc = {"spec": {"template": {"spec": {"tolerations": safe_tolerations}}}}
            cm_data["deployment"] = yaml_dumps(deployment_doc, sort_keys=False)
        documents.append(
            {
                "apiVersion": "v1",
                "kind": "ConfigMap",
                "metadata": {"name": config_name, "namespace": namespace, "labels": labels},
                "data": cm_data,
            }
        )
    elif (service_type or safe_tolerations) and spec.key == "agentgateway":
        params_name = f"{gateway_name}-params"
        gateway_spec["infrastructure"] = {
            "parametersRef": {
                "group": AGENTGATEWAY_API_GROUP,
                "kind": "AgentgatewayParameters",
                "name": params_name,
            }
        }
        params_spec: dict[str, Any] = {}
        if service_type:
            service_spec_doc: dict[str, Any] = {"type": service_type}
            if service_port:
                service_spec_doc["ports"] = [{"name": "http", "port": 80, "nodePort": service_port}]
            params_spec["service"] = {"spec": service_spec_doc}
        if safe_tolerations:
            params_spec["deployment"] = {"spec": {"template": {"spec": {"tolerations": safe_tolerations}}}}
        documents.append(
            {
                "apiVersion": AGENTGATEWAY_API,
                "kind": "AgentgatewayParameters",
                "metadata": {"name": params_name, "namespace": namespace, "labels": labels},
                "spec": params_spec,
            }
        )
    documents.append(
        {
            "apiVersion": GATEWAY_API,
            "kind": "Gateway",
            "metadata": {"name": gateway_name, "namespace": namespace, "labels": gateway_labels},
            "spec": gateway_spec,
        }
    )
    if spec.envoy_client_traffic_policy:
        documents.append(
            {
                "apiVersion": ENVOY_GATEWAY_API,
                "kind": "ClientTrafficPolicy",
                "metadata": {"name": f"{gateway_name}-buffer", "namespace": namespace, "labels": labels},
                "spec": {
                    "targetRefs": [{"group": GATEWAY_API_GROUP, "kind": "Gateway", "name": gateway_name}],
                    "connection": {"bufferLimit": buffer_limit},
                },
            }
        )
    if authz_host:
        if authz_port is None:
            raise ValueError("authz_port is required when authz_host is set")
        documents.extend(
            render_gateway_ext_auth(
                provider=spec.key,
                namespace=namespace,
                gateway_name=gateway_name,
                authz_host=authz_host,
                authz_port=authz_port,
                authz_cluster_id=authz_cluster_id,
                authz_gateway_uid=authz_gateway_uid,
                authz_tls_insecure=authz_tls_insecure,
            )
        )
    return yaml_dumps_all(documents, sort_keys=False)


def render_gateway_ext_auth(
    *,
    provider: str,
    namespace: str,
    gateway_name: str,
    authz_host: str,
    authz_port: int,
    authz_cluster_id: str | None = None,
    authz_gateway_uid: str | None = None,
    authz_tls_insecure: bool = False,
) -> list[dict]:
    """Render ext_authz resources that inject Lens' identity headers upstream.

    The Gateway calls Lens' ``/internal/model-gateway/authorize`` for every request
    and copies the returned identity headers (notably
    ``x-llm-d-inference-fairness-id``) onto the upstream request, which the EPP then
    records as its ``fairness_id`` metric label. All three HTTP-capable providers
    use a namespace-local ``lens-authz`` Service/Endpoints that points at the Lens
    backend (``authz_host``), so the Gateway does not need to reach the Lens host
    directly. ``authz_port`` is the *destination* port on the Lens host (Lens' own
    live serving port); the Service itself listens on the stable
    :data:`AUTHZ_SERVICE_PORT` that the provider config targets. GKE's managed
    Gateway has no Gateway-API ext_authz hook (it needs Cloud Service Mesh/IAP),
    so it renders nothing.
    """
    if provider == "gke":
        return []
    labels = {MANAGED_LABEL: MANAGED_VALUE, GATEWAY_PROVIDER_LABEL: provider}
    target = [{"group": GATEWAY_API_GROUP, "kind": "Gateway", "name": gateway_name}]
    authz_route = authz_gateway_path(authz_gateway_uid) if authz_gateway_uid else authz_path(authz_cluster_id)
    documents: list[dict] = [
        {
            "apiVersion": "v1",
            "kind": "Service",
            "metadata": {"name": AUTHZ_SERVICE_NAME, "namespace": namespace, "labels": labels},
            "spec": {
                # Stable provider-facing port; the Endpoints below route it to the
                # Lens host's live serving port.
                "ports": [{"name": "http", "port": AUTHZ_SERVICE_PORT, "targetPort": authz_port, "protocol": "TCP"}]
            },
        },
        {
            "apiVersion": "v1",
            "kind": "Endpoints",
            "metadata": {"name": AUTHZ_SERVICE_NAME, "namespace": namespace, "labels": labels},
            "subsets": [
                {
                    "addresses": [{"ip": authz_host}],
                    "ports": [{"name": "http", "port": authz_port, "protocol": "TCP"}],
                }
            ],
        },
    ]
    policy_name = f"{gateway_name}-authz"
    if provider == "envoy-ai-gateway":
        documents.append(
            {
                "apiVersion": ENVOY_GATEWAY_API,
                "kind": "SecurityPolicy",
                "metadata": {"name": policy_name, "namespace": namespace, "labels": labels},
                "spec": {
                    "targetRefs": target,
                    "extAuth": {
                        "http": {
                            "path": authz_route,
                            "backendRefs": [{"name": AUTHZ_SERVICE_NAME, "port": AUTHZ_SERVICE_PORT}],
                            "headersToBackend": list(AUTHZ_HEADERS),
                        }
                    },
                },
            }
        )
    elif provider == "agentgateway":
        documents.append(
            {
                "apiVersion": "agentgateway.dev/v1alpha1",
                "kind": "AgentgatewayPolicy",
                "metadata": {"name": policy_name, "namespace": namespace, "labels": labels},
                "spec": {
                    "targetRefs": target,
                    "traffic": {
                        "extAuth": {
                            "backendRef": {
                                "name": AUTHZ_SERVICE_NAME,
                                "namespace": namespace,
                                "port": AUTHZ_SERVICE_PORT,
                            },
                            # ``path`` is a CEL expression; a string literal pins the authz path.
                            "http": {"path": f'"{authz_route}"', "allowedResponseHeaders": list(AUTHZ_HEADERS)},
                        }
                    },
                },
            }
        )
    elif provider == "istio":
        service = f"{AUTHZ_SERVICE_NAME}.{namespace}.svc.cluster.local"
        documents.append(
            {
                "apiVersion": "networking.istio.io/v1alpha3",
                "kind": "EnvoyFilter",
                "metadata": {"name": policy_name, "namespace": namespace, "labels": labels},
                "spec": {
                    "workloadSelector": {"labels": {"gateway.networking.k8s.io/gateway-name": gateway_name}},
                    # Insert auth first, then let the default-priority IPP
                    # prepend itself: IPP -> auth -> EPP -> router. Matching an
                    # EPP subfilter would omit auth when no pool is routed.
                    "priority": -100,
                    "configPatches": [
                        {
                            "applyTo": "HTTP_FILTER",
                            "match": {
                                "context": "GATEWAY",
                                "listener": {
                                    "filterChain": {
                                        "filter": {
                                            "name": "envoy.filters.network.http_connection_manager",
                                        }
                                    }
                                },
                            },
                            "patch": {
                                "operation": "INSERT_FIRST",
                                "value": {
                                    "name": "envoy.filters.http.ext_authz",
                                    "typed_config": {
                                        "@type": (
                                            "type.googleapis.com/envoy.extensions.filters.http.ext_authz.v3.ExtAuthz"
                                        ),
                                        "failure_mode_allow": False,
                                        "status_on_error": {"code": "ServiceUnavailable"},
                                        "allowed_headers": {
                                            "patterns": [
                                                {"exact": header}
                                                for header in (
                                                    "authorization",
                                                    "x-lens-model",
                                                    "x-lens-probe",
                                                    BASE_MODEL_HEADER.lower(),
                                                )
                                            ]
                                        },
                                        "http_service": {
                                            "server_uri": {
                                                "uri": f"http://{service}:{AUTHZ_SERVICE_PORT}",
                                                "cluster": f"outbound|{AUTHZ_SERVICE_PORT}||{service}",
                                                "timeout": "5s",
                                            },
                                            "path_prefix": authz_route,
                                            "authorization_response": {
                                                "allowed_upstream_headers": {
                                                    "patterns": [{"exact": header} for header in AUTHZ_HEADERS]
                                                },
                                                "allowed_client_headers": {"patterns": [{"exact": AUTHZ_ERROR_HEADER}]},
                                            },
                                        },
                                    },
                                },
                            },
                        }
                    ],
                },
            }
        )
        traffic_policy: dict[str, Any] = {
            "connectionPool": {
                "tcp": {
                    "maxConnections": 1024,
                    "connectTimeout": "2s",
                    "tcpKeepalive": {"time": "60s", "interval": "15s", "probes": 4},
                },
                "http": {
                    "idleTimeout": "90s",
                    "http1MaxPendingRequests": 1024,
                    "http2MaxRequests": 1024,
                    "maxRequestsPerConnection": 0,
                },
            },
        }
        if authz_tls_insecure:
            traffic_policy["tls"] = {"mode": "SIMPLE", "insecureSkipVerify": True}
        documents.append(
            {
                "apiVersion": "networking.istio.io/v1",
                "kind": "DestinationRule",
                "metadata": {"name": AUTHZ_TLS_DR_NAME, "namespace": namespace, "labels": labels},
                "spec": {
                    "host": service,
                    "trafficPolicy": traffic_policy,
                },
            }
        )
    for document in documents:
        metadata = document.setdefault("metadata", {})
        annotations = metadata.setdefault("annotations", {})
        annotations[AUTHZ_DOC_ANNOTATION] = "true"
    return documents


def istio_authz_overlay(namespace: str, authz_port: int = AUTHZ_SERVICE_PORT, cluster_id: str | None = None) -> str:
    """Legacy IstioOperator overlay; isolated Gateways use a local EnvoyFilter instead.

    ``authz_port`` is the stable in-cluster ``lens-authz`` Service port (not the
    Lens host's port, which the Service's Endpoints route to). Passed to
    ``istioctl install -f`` (``--set`` cannot express the nested lists
    reliably). Istio's HTTP provider field is ``envoyExtAuthzHttp``;
    ``Authorization`` is not sent to the authz server by default, and the model is
    read from the ``X-Gateway-Base-Model-Name`` header (Istio's request-body option
    generates an invalid Envoy ``with_request_body``).
    """
    spec = {
        "apiVersion": "install.istio.io/v1alpha1",
        "kind": "IstioOperator",
        "spec": {
            "values": {"pilot": {"env": {"ENABLE_GATEWAY_API_INFERENCE_EXTENSION": "true"}}},
            "meshConfig": {
                "extensionProviders": [
                    {
                        "name": AUTHZ_SERVICE_NAME,
                        "envoyExtAuthzHttp": {
                            "service": f"{AUTHZ_SERVICE_NAME}.{namespace}.svc.cluster.local",
                            "port": authz_port,
                            "pathPrefix": authz_path(cluster_id),
                            "includeRequestHeadersInCheck": [
                                "authorization",
                                "x-lens-model",
                                "x-lens-probe",
                                "x-gateway-base-model-name",
                            ],
                            "headersToUpstreamOnAllow": list(AUTHZ_HEADERS),
                            # ext_authz only forwards the status, not the body; expose
                            # the reason (e.g. "model not found") as a downstream header.
                            "headersToDownstreamOnDeny": [AUTHZ_ERROR_HEADER],
                        },
                    }
                ]
            },
        },
    }
    return yaml_dumps(spec, sort_keys=False)


def render_model_route(
    *,
    namespace: str,
    model_name: str,
    base_model: str,
    pool: PoolBinding | None = None,
    pools: Sequence[PoolBinding] = (),
    gateway_name: str,
    gateway_namespace: str | None = None,
    adapters: Sequence[str] = (),
) -> str:
    """Render a model service's HTTPRoute + IPP model-mapping ConfigMap.

    Each backend retains its own EPP. Weights follow Gateway API BackendRef:
    integers in [0, 1000000], with traffic proportional to weight / total weight.
    ``pool`` retains the single-backend calling convention; use ``pools`` for multiple backends.
    """
    if pool is not None and pools:
        raise ValueError("specify pool or pools, not both")
    bindings = list(pools) if pool is None else [pool]
    if not 1 <= len(bindings) <= 16 or not any(binding.weight > 0 for binding in bindings):
        raise ValueError("a route requires 1 to 16 pools and at least one positive weight")
    if len({(binding.namespace or namespace, binding.pool_name) for binding in bindings}) != len(bindings):
        raise ValueError("a route cannot contain duplicate InferencePool backends")
    safe_name = resource_name(model_name)
    parent_ref: dict = {"group": GATEWAY_API_GROUP, "kind": "Gateway", "name": gateway_name}
    if gateway_namespace:
        parent_ref["namespace"] = gateway_namespace
    # No ``port``: an InferencePool backend resolves to the pool's own
    # ``spec.targetPorts`` (llm-d's llm-d-router-gateway chart does the same);
    # the member's EPP Service port (80) must not be used here.
    pool_refs = []
    for binding in bindings:
        pool_ref = {
            "group": INFERENCE_POOL_API_GROUP,
            "kind": "InferencePool",
            "name": binding.pool_name,
        }
        if pools or binding.weight != 1:
            pool_ref["weight"] = binding.weight
        if binding.namespace and binding.namespace != namespace:
            pool_ref["namespace"] = binding.namespace
        pool_refs.append(pool_ref)
    http_route = {
        "apiVersion": GATEWAY_API,
        "kind": "HTTPRoute",
        "metadata": {"name": safe_name, "namespace": namespace, "labels": {MANAGED_LABEL: MANAGED_VALUE}},
        "spec": {
            "parentRefs": [parent_ref],
            "rules": [
                {
                    "matches": [{"headers": [{"type": "Exact", "name": BASE_MODEL_HEADER, "value": base_model}]}],
                    "backendRefs": pool_refs,
                }
            ],
        },
    }
    # A cross-namespace pool reference needs a ReferenceGrant in the pool namespace.
    grants = [
        {
            "apiVersion": "gateway.networking.k8s.io/v1beta1",
            "kind": "ReferenceGrant",
            "metadata": {"name": f"{safe_name}-pool-grant", "namespace": pool_ns},
            "spec": {
                "from": [{"group": GATEWAY_API_GROUP, "kind": "HTTPRoute", "namespace": namespace}],
                "to": [{"group": INFERENCE_POOL_API_GROUP, "kind": "InferencePool"}],
            },
        }
        for pool_ns in sorted(
            {binding.namespace for binding in bindings if binding.namespace and binding.namespace != namespace}
        )
    ]
    model_map = {
        "apiVersion": "v1",
        "kind": "ConfigMap",
        "metadata": {
            "name": f"{safe_name}-model-map",
            "namespace": namespace,
            "labels": {IPP_MANAGED_LABEL: "true", MANAGED_LABEL: MANAGED_VALUE},
        },
        "data": {
            "baseModel": base_model,
            "adapters": "".join(f"- {adapter}\n" for adapter in adapters),
        },
    }
    return yaml_dumps_all(
        [stamp_document_content_hash(doc) for doc in (http_route, *grants, model_map)],
        sort_keys=False,
    )


def model_rewrite_name(model_name: str, pool_name: str) -> str:
    """Deterministic InferenceModelRewrite name for one model/pool pair."""
    return resource_name(f"{model_name}-{pool_name}")


def render_model_rewrites(
    *,
    namespace: str,
    model_service_id: str,
    model_name: str,
    public_model: str,
    served_model: str | None,
    pools: Sequence[PoolBinding],
    cluster_id: str,
) -> str:
    """Map a public model name to the engine-served name per InferencePool.

    The EPP rewrites the request-body ``model`` field before forwarding, so
    users can address a public alias even when the model server only knows the
    deployment's model name.
    """
    if not served_model or served_model == public_model:
        return ""
    documents = []
    for binding in pools:
        pool_namespace = binding.namespace or namespace
        documents.append(
            {
                "apiVersion": INFERENCE_MODEL_REWRITE_API,
                "kind": "InferenceModelRewrite",
                "metadata": {
                    "name": model_rewrite_name(model_name, binding.pool_name),
                    "namespace": pool_namespace,
                    "labels": {
                        REWRITE_MANAGED_LABEL: "true",
                        MODEL_SERVICE_LABEL: model_service_id,
                        CLUSTER_LABEL: cluster_id,
                    },
                },
                "spec": {
                    "poolRef": {
                        "group": INFERENCE_POOL_API_GROUP,
                        "kind": "InferencePool",
                        "name": binding.pool_name,
                    },
                    "rules": [
                        {
                            "matches": [{"model": {"type": "Exact", "value": public_model}}],
                            "targets": [{"modelRewrite": served_model}],
                        }
                    ],
                },
            }
        )
    return (
        yaml_dumps_all([stamp_document_content_hash(document) for document in documents], sort_keys=False)
        if documents
        else ""
    )


#: DaemonSet that raises the per-uid inotify instance limit on every node.
NODE_SYSCTL_NAME = "lens-node-sysctl"
#: Image must provide ``sh``/``nsenter``/``sysctl``; override with
#: ``LENS_NODE_SYSCTL_IMAGE`` when the cluster cannot pull the default.
NODE_SYSCTL_IMAGE = "busybox:1.36"


def render_node_inotify_daemonset(limit: int, namespace: str, image: str | None = None) -> str:
    """Render a privileged DaemonSet that sets ``fs.inotify.max_user_instances``.

    The limit is per real uid, so a node running many root containers exhausts
    kind's default (128) and controllers fail with "too many open files". The
    DaemonSet enters the host namespaces and applies the sysctl on every node.
    """
    sysctl_image = (image or NODE_SYSCTL_IMAGE).strip()
    command = f"nsenter -t 1 -m -u -i -n -p -- sysctl -w fs.inotify.max_user_instances={int(limit)} && sleep infinity"
    manifest = {
        "apiVersion": "apps/v1",
        "kind": "DaemonSet",
        "metadata": {
            "name": NODE_SYSCTL_NAME,
            "namespace": namespace,
            "labels": {MANAGED_LABEL: NODE_SYSCTL_NAME},
        },
        "spec": {
            "selector": {"matchLabels": {"app": NODE_SYSCTL_NAME}},
            "template": {
                "metadata": {"labels": {"app": NODE_SYSCTL_NAME}},
                "spec": {
                    "hostPID": True,
                    "tolerations": [dict(t) for t in DAEMONSET_NOSCHEDULE_TOLERATIONS],
                    "containers": [
                        {
                            "name": "sysctl",
                            "image": sysctl_image,
                            "securityContext": {"privileged": True},
                            "command": ["sh", "-c", command],
                        }
                    ],
                },
            },
        },
    }
    return yaml_dumps(manifest, sort_keys=False)


_ISTIO_VERSION_RE = re.compile(r"\A[0-9]+\.[0-9]+\.[0-9]+(?:-[0-9A-Za-z]+(?:\.[0-9A-Za-z]+)*)?\Z")
_ISTIO_VERSION_MAX_LENGTH = 64
_ISTIOCTL_MAX_BYTES = 512 * 1024 * 1024
_ISTIOCTL_CHUNK_BYTES = 64 * 1024


def validate_istioctl_version(version: str) -> str:
    """Validate an Istio release version for safe URL construction and cache paths."""
    if (
        not isinstance(version, str)
        or len(version) > _ISTIO_VERSION_MAX_LENGTH
        or not _ISTIO_VERSION_RE.fullmatch(version)
    ):
        raise ValueError(f"invalid istioctl version: {version!r}")
    return version


def _select_istioctl_member(tar: tarfile.TarFile, expected_name: str) -> tarfile.TarInfo:
    """Validate every archive member and return the single top-level ``istioctl`` file."""
    selected_member: tarfile.TarInfo | None = None
    for member in tar.getmembers():
        raw_name = member.name
        posix_path = PurePosixPath(raw_name)
        if (
            "\x00" in raw_name
            or "\\" in raw_name
            or posix_path.is_absolute()
            or ".." in posix_path.parts
            or member.issym()
            or member.islnk()
        ):
            raise RuntimeError(f"istioctl archive contains unsafe member: {raw_name!r}")
        normalized_parts = tuple(part for part in posix_path.parts if part not in ("", "."))
        if normalized_parts != (expected_name,):
            continue
        if not member.isreg():
            raise RuntimeError(f"istioctl archive entry {raw_name!r} is not a regular file")
        if selected_member is not None:
            raise RuntimeError(f"istioctl archive contains duplicate {expected_name} entries")
        if member.size <= 0 or member.size > _ISTIOCTL_MAX_BYTES:
            raise RuntimeError(f"istioctl archive entry {raw_name!r} has invalid size: {member.size}")
        selected_member = member
    if selected_member is None:
        raise RuntimeError(f"istioctl archive did not contain {expected_name}")
    return selected_member


def ensure_istioctl(version: str) -> Path:
    """Return a local ``istioctl`` for ``version``, downloading it once.

    ``istioctl install`` uses the binary's own version, so honoring the pinned
    stack version means running a matching binary. Istio release versions carry
    no leading ``v`` (e.g. ``1.29.2``); the download is cached under the Lens
    cache and reused.
    """
    import httpx  # noqa: PLC0415

    from llm_d_lens.infrastructure.storage.paths import storage_path  # noqa: PLC0415

    version = validate_istioctl_version(version)
    tool_platform = current_host().tool_platform("go")
    root = Path(storage_path("cache", "tools", "istioctl", version))
    expected_name = f"istioctl{tool_platform.exe_suffix}"
    binary = root / expected_name
    if root.is_symlink():
        raise RuntimeError(f"istioctl cache directory must not be a symlink: {root}")
    if binary.is_symlink():
        raise RuntimeError(f"cached istioctl binary must not be a symlink: {binary}")
    if binary.is_file() and os.access(binary, os.X_OK):
        return binary

    url = (
        f"https://github.com/istio/istio/releases/download/{version}/istioctl-{version}-{tool_platform.joined()}.tar.gz"
    )
    with httpx.Client(follow_redirects=True, timeout=180) as client:
        response = client.get(url)
        response.raise_for_status()
        archive_bytes = response.content

    with tarfile.open(fileobj=io.BytesIO(archive_bytes), mode="r:*") as tar:
        selected_member = _select_istioctl_member(tar, expected_name)
        extracted = tar.extractfile(selected_member)
        if extracted is None:
            raise RuntimeError(f"istioctl archive entry {selected_member.name!r} could not be read")

        if root.is_symlink():
            raise RuntimeError(f"istioctl cache directory must not be a symlink: {root}")
        root.mkdir(parents=True, exist_ok=True)
        tmp_path: Path | None = None
        try:
            total_bytes = 0
            with (
                extracted,
                tempfile.NamedTemporaryFile(
                    dir=root,
                    prefix=f".{expected_name}.",
                    suffix=".tmp",
                    delete=False,
                ) as handle,
            ):
                tmp_path = Path(handle.name)
                while True:
                    chunk = extracted.read(_ISTIOCTL_CHUNK_BYTES)
                    if not chunk:
                        break
                    total_bytes += len(chunk)
                    if total_bytes > _ISTIOCTL_MAX_BYTES:
                        raise RuntimeError(f"istioctl archive entry {selected_member.name!r} exceeds size limit")
                    handle.write(chunk)
            if total_bytes <= 0 or total_bytes != selected_member.size:
                raise RuntimeError(f"istioctl archive entry {selected_member.name!r} was truncated")
            if binary.is_symlink():
                raise RuntimeError(f"cached istioctl binary must not be a symlink: {binary}")
            current_host().make_executable(tmp_path, private=False)
            os.replace(tmp_path, binary)
            tmp_path = None
        finally:
            if tmp_path is not None:
                tmp_path.unlink(missing_ok=True)
    return binary
