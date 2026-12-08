"""Tests for the llm-d Gateway Mode resource renderers."""

from __future__ import annotations

import pytest
import yaml

from llm_d_lens.model_service.gateway_providers import (
    BASE_MODEL_HEADER,
    CONTENT_HASH_ANNOTATION,
    DEFAULT_PROVIDER,
    PROVIDER_SPECS,
    PoolBinding,
    authz_gateway_path,
    authz_path_cluster_id,
    authz_path_gateway_uid,
    authz_policy_matches_cluster,
    authz_policy_targets_gateway,
    available_providers,
    default_pool_name,
    document_content_hash,
    provider_spec,
    render_inference_gateway,
    render_model_rewrites,
    render_model_route,
    resource_name,
    stamp_document_content_hash,
)


def _docs(text: str) -> list[dict]:
    return [doc for doc in yaml.safe_load_all(text) if doc]


def test_available_providers_covers_the_supported_gateways():
    assert available_providers() == ["agentgateway", "envoy-ai-gateway", "gke", "istio"]
    assert set(PROVIDER_SPECS) == set(available_providers())
    assert DEFAULT_PROVIDER == "istio"


def test_provider_spec_rejects_unknown_provider():
    with pytest.raises(ValueError, match="unsupported gateway provider"):
        provider_spec("traefik")


def test_default_pool_name_strips_epp_suffix():
    assert default_pool_name("optimized-baseline-epp") == "optimized-baseline"
    assert default_pool_name("optimized-baseline") == "optimized-baseline"
    assert default_pool_name(None) is None


def test_resource_name_slugifies_model_ids():
    assert resource_name("Qwen/Qwen3-0.6B") == "qwen-qwen3-0-6b"
    assert resource_name("///") == "model"


def test_render_model_route_uses_dns_safe_names_for_model_ids():
    docs = _docs(
        render_model_route(
            namespace="lens-gateway",
            model_name="Qwen/Qwen3-0.6B",
            base_model="Qwen/Qwen3-0.6B",
            pool=PoolBinding("optimized-baseline", 8000, "ns-a"),
            gateway_name="lens-inference-gateway",
        )
    )
    route = next(doc for doc in docs if doc["kind"] == "HTTPRoute")
    assert route["metadata"]["name"] == "qwen-qwen3-0-6b"
    assert route["spec"]["rules"][0]["matches"][0]["headers"][0]["value"] == "Qwen/Qwen3-0.6B"
    grant = next(doc for doc in docs if doc["kind"] == "ReferenceGrant")
    assert grant["metadata"]["name"] == "qwen-qwen3-0-6b-pool-grant"
    config_map = next(doc for doc in docs if doc["kind"] == "ConfigMap")
    assert config_map["metadata"]["name"] == "qwen-qwen3-0-6b-model-map"


def test_rendered_route_documents_carry_a_stable_content_hash():
    route_yaml = render_model_route(
        namespace="lens-gateway",
        model_name="qwen",
        base_model="qwen",
        pools=[PoolBinding("pool", 8000)],
        gateway_name="lens-inference-gateway",
        gateway_namespace="lens-gateway",
    )
    for doc in _docs(route_yaml):
        assert doc["metadata"]["annotations"][CONTENT_HASH_ANNOTATION] == document_content_hash(doc)

    rewrite_yaml = render_model_rewrites(
        namespace="lens-gateway",
        model_service_id="svc-1",
        model_name="qwen",
        public_model="public-qwen",
        served_model="Qwen/Qwen3-0.6B",
        pools=[PoolBinding("pool", 8000)],
        cluster_id="cluster-a",
    )
    for doc in _docs(rewrite_yaml):
        assert doc["metadata"]["annotations"][CONTENT_HASH_ANNOTATION] == document_content_hash(doc)

    document = {
        "apiVersion": "v1",
        "kind": "ConfigMap",
        "metadata": {"name": "x", "annotations": {"other": "kept"}},
        "data": {"a": "b"},
    }
    original_hash = document_content_hash(document)
    stamped = stamp_document_content_hash(document)
    assert stamped["metadata"]["annotations"][CONTENT_HASH_ANNOTATION] == original_hash
    # Re-hashing the stamped document yields the same value: the annotation is
    # excluded from its own hash and canonical JSON is stable.
    assert document_content_hash(stamped) == original_hash
    assert stamped["metadata"]["annotations"]["other"] == "kept"


def test_authz_policy_matches_cluster_requires_every_authorize_path():
    def policy(path: str | None) -> dict:
        http_service = {} if path is None else {"path_prefix": path}
        return {"spec": {"configPatches": [{"patch": {"value": {"typed_config": {"http_service": http_service}}}}]}}

    assert authz_policy_matches_cluster(
        policy("/api/v1/internal/model-gateway/authorize/cluster/cluster-c"),
        "istio",
        "cluster-c",
    )
    assert not authz_policy_matches_cluster(
        policy("/api/v1/internal/model-gateway/authorize/cluster/cluster-a"),
        "istio",
        "cluster-c",
    )
    assert not authz_policy_matches_cluster({"spec": {"configPatches": []}}, "istio", "cluster-c")
    assert not authz_policy_matches_cluster(policy(None), "istio", "cluster-c")

    assert authz_gateway_path("gw-uid") == "/api/v1/internal/model-gateway/authorize/gateway/gw-uid"
    assert authz_path_gateway_uid(authz_gateway_path("gw-uid")) == "gw-uid"
    assert authz_path_cluster_id(authz_gateway_path("gw-uid")) is None
    assert authz_policy_matches_cluster(
        policy(authz_gateway_path("gw-uid")),
        "istio",
        "new-cluster",
        "gw-uid",
    )
    assert not authz_policy_matches_cluster(
        policy(authz_gateway_path("old-uid")),
        "istio",
        "new-cluster",
        "gw-uid",
    )
    # A recorded legacy cluster path is accepted on a reused namespace.
    assert authz_policy_matches_cluster(
        policy("/api/v1/internal/model-gateway/authorize/cluster/deleted-old"),
        "istio",
        "new-cluster",
        legacy_cluster_ids=("deleted-old",),
    )
    assert not authz_policy_matches_cluster(
        policy("/api/v1/internal/model-gateway/authorize/cluster/live-other"),
        "istio",
        "new-cluster",
        legacy_cluster_ids=("deleted-old",),
    )


def test_authz_policy_targets_gateway_for_each_provider():
    istio = {"spec": {"workloadSelector": {"labels": {"gateway.networking.k8s.io/gateway-name": "lens-gateway"}}}}
    assert authz_policy_targets_gateway(istio, "istio", namespace="lens-ns", gateway_name="lens-gateway")
    assert not authz_policy_targets_gateway(istio, "istio", namespace="lens-ns", gateway_name="other-gateway")

    envoy = {"spec": {"targetRefs": [{"group": "gateway.networking.k8s.io", "kind": "Gateway", "name": "gw"}]}}
    assert authz_policy_targets_gateway(envoy, "envoy-ai-gateway", namespace="lens-ns", gateway_name="gw")
    assert not authz_policy_targets_gateway(envoy, "envoy-ai-gateway", namespace="lens-ns", gateway_name="other")

    agent = {"spec": {"targetRef": {"kind": "Gateway", "name": "gw", "namespace": "lens-ns"}}}
    assert authz_policy_targets_gateway(agent, "agentgateway", namespace="lens-ns", gateway_name="gw")
    assert not authz_policy_targets_gateway(agent, "agentgateway", namespace="other-ns", gateway_name="gw")


def test_render_inference_gateway_wires_envoy_proxy_for_service_type():
    docs = _docs(
        render_inference_gateway(
            namespace="lens-gateway",
            gateway_name="lens-inference-gateway",
            provider="envoy-ai-gateway",
            service_type="NodePort",
            service_port=30999,
        )
    )
    gateway = next(doc for doc in docs if doc["kind"] == "Gateway")
    assert gateway["spec"]["infrastructure"]["parametersRef"] == {
        "group": "gateway.envoyproxy.io",
        "kind": "EnvoyProxy",
        "name": "lens-inference-gateway-proxy",
    }
    proxy = next(doc for doc in docs if doc["kind"] == "EnvoyProxy")
    assert proxy["metadata"]["name"] == "lens-inference-gateway-proxy"
    envoy_service = proxy["spec"]["provider"]["kubernetes"]["envoyService"]
    assert envoy_service["type"] == "NodePort"
    assert envoy_service["patch"] == {
        "type": "StrategicMerge",
        "value": {"spec": {"ports": [{"port": 80, "nodePort": 30999}]}},
    }


def test_render_inference_gateway_istio_uses_configmap_and_extproc_label():
    docs = _docs(
        render_inference_gateway(
            namespace="lens-gateway",
            gateway_name="lens-inference-gateway",
            provider="istio",
            service_type="NodePort",
            service_port=30998,
        )
    )
    gateway = next(doc for doc in docs if doc["kind"] == "Gateway")
    assert gateway["metadata"]["labels"]["istio.io/enable-inference-extproc"] == "true"
    assert gateway["spec"]["infrastructure"]["parametersRef"] == {
        "group": "",
        "kind": "ConfigMap",
        "name": "lens-inference-gateway-config",
    }
    config = next(doc for doc in docs if doc["kind"] == "ConfigMap")
    assert "type: NodePort" in config["data"]["service"]
    assert "nodePort: 30998" in config["data"]["service"]


def test_render_inference_gateway_agentgateway_uses_agentgateway_parameters():
    docs = _docs(
        render_inference_gateway(
            namespace="lens-gateway",
            gateway_name="lens-inference-gateway",
            provider="agentgateway",
            service_type="NodePort",
            service_port=30997,
        )
    )
    gateway = next(doc for doc in docs if doc["kind"] == "Gateway")
    assert gateway["spec"]["infrastructure"]["parametersRef"] == {
        "group": "agentgateway.dev",
        "kind": "AgentgatewayParameters",
        "name": "lens-inference-gateway-params",
    }
    params = next(doc for doc in docs if doc["kind"] == "AgentgatewayParameters")
    assert params["apiVersion"] == "agentgateway.dev/v1alpha1"
    assert params["metadata"]["name"] == "lens-inference-gateway-params"
    assert params["metadata"]["namespace"] == "lens-gateway"
    assert params["spec"] == {
        "service": {
            "spec": {
                "type": "NodePort",
                "ports": [{"name": "http", "port": 80, "nodePort": 30997}],
            }
        }
    }

    lb_docs = _docs(
        render_inference_gateway(
            namespace="lens-gateway",
            gateway_name="lens-inference-gateway",
            provider="agentgateway",
            service_type="LoadBalancer",
        )
    )
    lb_params = next(doc for doc in lb_docs if doc["kind"] == "AgentgatewayParameters")
    assert lb_params["spec"] == {"service": {"spec": {"type": "LoadBalancer"}}}


def test_render_inference_gateway_istio_extproc_label_without_service_type():
    docs = _docs(
        render_inference_gateway(namespace="lens-gateway", gateway_name="lens-inference-gateway", provider="istio")
    )
    gateway = next(doc for doc in docs if doc["kind"] == "Gateway")
    assert gateway["metadata"]["labels"]["istio.io/enable-inference-extproc"] == "true"
    assert "infrastructure" not in gateway["spec"]


def test_render_inference_gateway_ignores_service_type_for_other_providers():
    docs = _docs(
        render_inference_gateway(namespace="inference", gateway_name="gw", provider="gke", service_type="NodePort")
    )
    assert all(doc["kind"] not in {"EnvoyProxy", "ConfigMap"} for doc in docs)
    gateway = next(doc for doc in docs if doc["kind"] == "Gateway")
    assert "infrastructure" not in gateway["spec"]


def test_render_inference_gateway_labels_the_provider():
    docs = _docs(
        render_inference_gateway(namespace="lens-gateway", gateway_name="lens-inference-gateway", provider="istio")
    )
    gateway = next(doc for doc in docs if doc["kind"] == "Gateway")
    gateway_class = next(doc for doc in docs if doc["kind"] == "GatewayClass")
    assert gateway["metadata"]["labels"]["lens.ai/gateway-provider"] == "istio"
    assert gateway_class["metadata"]["labels"]["lens.ai/gateway-provider"] == "istio"


def test_render_inference_gateway_envoy_includes_buffer_policy():
    text = render_inference_gateway(namespace="lens-gateway", gateway_name="lens-gateway", provider="envoy-ai-gateway")
    docs = _docs(text)
    kinds = {doc["kind"] for doc in docs}
    assert {"Namespace", "GatewayClass", "Gateway", "ClientTrafficPolicy"} <= kinds
    gateway_class = next(doc for doc in docs if doc["kind"] == "GatewayClass")
    assert gateway_class["spec"]["controllerName"] == "gateway.envoyproxy.io/gatewayclass-controller"
    gateway = next(doc for doc in docs if doc["kind"] == "Gateway")
    assert gateway["spec"]["gatewayClassName"] == "envoy-ai-gateway"
    policy = next(doc for doc in docs if doc["kind"] == "ClientTrafficPolicy")
    # targetRefs.group must be the bare API group, never version-qualified.
    assert policy["spec"]["targetRefs"][0]["group"] == "gateway.networking.k8s.io"


@pytest.mark.parametrize(
    "provider,expected_class",
    [
        ("istio", "istio"),
        ("agentgateway", "agentgateway"),
        ("gke", "gke-l7-regional-external-managed"),
    ],
)
def test_render_inference_gateway_non_envoy_has_no_client_traffic_policy(provider, expected_class):
    docs = _docs(render_inference_gateway(namespace="ns", gateway_name="gw", provider=provider))
    kinds = {doc["kind"] for doc in docs}
    assert "ClientTrafficPolicy" not in kinds
    gateway = next(doc for doc in docs if doc["kind"] == "Gateway")
    assert gateway["spec"]["gatewayClassName"] == expected_class


def test_render_model_route_references_single_pool():
    docs = _docs(
        render_model_route(
            namespace="inference",
            model_name="qwen",
            base_model="Qwen/Qwen3-32B",
            pool=PoolBinding("qwen", 8000),
            gateway_name="lens-gateway",
            gateway_namespace="lens-gateway",
            adapters=["food-review-1"],
        )
    )
    route = next(doc for doc in docs if doc["kind"] == "HTTPRoute")
    rule = route["spec"]["rules"][0]
    assert rule["matches"][0]["headers"][0] == {
        "type": "Exact",
        "name": BASE_MODEL_HEADER,
        "value": "Qwen/Qwen3-32B",
    }
    assert rule["backendRefs"] == [{"group": "inference.networking.k8s.io", "kind": "InferencePool", "name": "qwen"}]
    assert route["spec"]["parentRefs"][0]["group"] == "gateway.networking.k8s.io"
    assert route["spec"]["parentRefs"][0]["namespace"] == "lens-gateway"

    config_map = next(doc for doc in docs if doc["kind"] == "ConfigMap")
    assert config_map["data"]["baseModel"] == "Qwen/Qwen3-32B"
    assert config_map["data"]["adapters"] == "- food-review-1\n"


def test_render_model_route_grants_cross_namespace_pool():
    docs = _docs(
        render_model_route(
            namespace="lens-gateway",
            model_name="qwen",
            base_model="Qwen/Qwen3-32B",
            pool=PoolBinding("qwen", 8000, "ns-a"),
            gateway_name="lens-inference-gateway",
        )
    )
    route = next(doc for doc in docs if doc["kind"] == "HTTPRoute")
    refs = route["spec"]["rules"][0]["backendRefs"]
    assert refs == [
        {
            "group": "inference.networking.k8s.io",
            "kind": "InferencePool",
            "name": "qwen",
            "namespace": "ns-a",
        }
    ]
    grants = [doc for doc in docs if doc["kind"] == "ReferenceGrant"]
    assert [grant["metadata"]["namespace"] for grant in grants] == ["ns-a"]
    assert grants[0]["spec"]["to"][0]["group"] == "inference.networking.k8s.io"


def _ext_auth_docs(provider: str) -> list[dict]:
    return [
        doc
        for doc in yaml.safe_load_all(
            render_inference_gateway(
                namespace="lens-gateway",
                gateway_name="lens-inference-gateway",
                provider=provider,
                authz_host="10.0.0.9",
                authz_port=8084,
            )
        )
        if doc
    ]


def test_ext_auth_renders_shared_backend_for_each_http_provider():
    for provider in ("envoy-ai-gateway", "istio", "agentgateway"):
        docs = _ext_auth_docs(provider)
        assert any(doc["kind"] == "Service" and doc["metadata"]["name"] == "lens-authz" for doc in docs), provider
        endpoints = next(doc for doc in docs if doc["kind"] == "Endpoints" and doc["metadata"]["name"] == "lens-authz")
        assert endpoints["subsets"][0]["addresses"] == [{"ip": "10.0.0.9"}]
        assert endpoints["subsets"][0]["ports"][0]["port"] == 8084


def test_ext_auth_service_port_is_stable_while_endpoints_track_lens_port():
    docs = [
        doc
        for doc in yaml.safe_load_all(
            render_inference_gateway(
                namespace="lens-gateway",
                gateway_name="lens-inference-gateway",
                provider="istio",
                authz_host="10.0.0.9",
                authz_port=8084,
            )
        )
        if doc
    ]
    service = next(doc for doc in docs if doc["kind"] == "Service")
    assert service["spec"]["ports"][0]["port"] == 8081
    endpoints = next(doc for doc in docs if doc["kind"] == "Endpoints")
    assert endpoints["subsets"][0]["ports"][0]["port"] == 8084


def test_render_inference_gateway_requires_authz_port_when_host_is_set():
    with pytest.raises(ValueError, match="authz_port is required"):
        render_inference_gateway(
            namespace="lens-gateway",
            gateway_name="lens-inference-gateway",
            provider="istio",
            authz_host="10.0.0.9",
        )


_EXPECTED_ISTIO_CONNECTION_POOL = {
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
}


def test_istio_authz_tls_insecure_renders_destination_rule():
    docs = _docs(
        render_inference_gateway(
            namespace="lens-gateway",
            gateway_name="lens-inference-gateway",
            provider="istio",
            authz_host="10.0.0.9",
            authz_port=8084,
            authz_tls_insecure=True,
        )
    )
    rule = next(doc for doc in docs if doc["kind"] == "DestinationRule")
    assert rule["metadata"]["name"] == "lens-authz-tls"
    assert rule["spec"]["host"] == "lens-authz.lens-gateway.svc.cluster.local"
    assert rule["spec"]["trafficPolicy"]["tls"] == {"mode": "SIMPLE", "insecureSkipVerify": True}
    assert rule["spec"]["trafficPolicy"]["connectionPool"] == _EXPECTED_ISTIO_CONNECTION_POOL


def test_istio_authz_tls_verification_is_on_by_default():
    docs = _ext_auth_docs("istio")
    rule = next(doc for doc in docs if doc["kind"] == "DestinationRule")
    assert rule["metadata"]["name"] == "lens-authz-tls"
    assert rule["spec"]["host"] == "lens-authz.lens-gateway.svc.cluster.local"
    assert rule["spec"]["trafficPolicy"] == {"connectionPool": _EXPECTED_ISTIO_CONNECTION_POOL}
    assert "tls" not in rule["spec"]["trafficPolicy"]


def test_ext_auth_uses_each_provider_policy_kind():
    envoy = _ext_auth_docs("envoy-ai-gateway")
    policy = next(doc for doc in envoy if doc["kind"] == "SecurityPolicy")
    http = policy["spec"]["extAuth"]["http"]
    assert http["path"] == "/api/v1/internal/model-gateway/authorize"
    assert "x-llm-d-inference-fairness-id" in http["headersToBackend"]

    istio = _ext_auth_docs("istio")
    policy = next(doc for doc in istio if doc["kind"] == "EnvoyFilter")
    assert policy["spec"]["workloadSelector"]["labels"] == {
        "gateway.networking.k8s.io/gateway-name": "lens-inference-gateway"
    }
    patch = policy["spec"]["configPatches"][0]
    assert patch["match"]["context"] == "GATEWAY"
    # IPP prepends itself at priority 0, leaving auth before Istio's EPP.
    # Do not depend on an EPP subfilter: auth must also cover gateways with no pools.
    assert policy["spec"]["priority"] < 0
    assert patch["patch"]["operation"] == "INSERT_FIRST"
    assert patch["match"]["listener"]["filterChain"]["filter"] == {
        "name": "envoy.filters.network.http_connection_manager"
    }
    auth = patch["patch"]["value"]["typed_config"]
    assert auth["failure_mode_allow"] is False
    assert auth["status_on_error"]["code"] == "ServiceUnavailable"
    assert auth["http_service"]["server_uri"]["cluster"] == "outbound|8081||lens-authz.lens-gateway.svc.cluster.local"
    assert {"exact": "authorization"} in auth["allowed_headers"]["patterns"]
    assert not any(doc["kind"] == "AuthorizationPolicy" for doc in istio)

    agent = _ext_auth_docs("agentgateway")
    policy = next(doc for doc in agent if doc["kind"] == "AgentgatewayPolicy")
    ext = policy["spec"]["traffic"]["extAuth"]
    assert ext["backendRef"]["name"] == "lens-authz"
    assert "x-llm-d-inference-fairness-id" in ext["http"]["allowedResponseHeaders"]


def test_gke_has_no_gateway_api_ext_auth():
    docs = _ext_auth_docs("gke")
    assert not any(doc["kind"] in {"SecurityPolicy", "AuthorizationPolicy", "AgentgatewayPolicy"} for doc in docs)
    assert not any(doc.get("metadata", {}).get("name") == "lens-authz" for doc in docs)


def test_ext_auth_absent_without_authz_host():
    docs = _docs(
        render_inference_gateway(
            namespace="lens-gateway", gateway_name="lens-inference-gateway", provider="envoy-ai-gateway"
        )
    )
    assert not any(doc["kind"] in {"SecurityPolicy", "AuthorizationPolicy", "AgentgatewayPolicy"} for doc in docs)


def test_qualified_pool_name_is_namespace_scoped():
    from llm_d_lens.model_service.gateway_providers import qualified_pool_name, split_pool_name

    assert qualified_pool_name("optimized-baseline", "llmd-a") == "llmd-a/optimized-baseline"
    assert qualified_pool_name("ns/pool", "other") == "ns/pool"
    assert qualified_pool_name(None, "ns") is None
    assert split_pool_name("llmd-a/optimized-baseline") == ("llmd-a", "optimized-baseline")
    assert split_pool_name("bare-pool") == (None, "bare-pool")
    assert split_pool_name(None) == (None, None)


def test_istio_authz_overlay_registers_envoy_ext_authz_http():
    """Regression: the Istio provider field is envoyExtAuthzHttp, not envoyHttpService."""
    from llm_d_lens.model_service.gateway_providers import istio_authz_overlay

    spec = yaml.safe_load(istio_authz_overlay("lens-gateway"))
    provider = spec["spec"]["meshConfig"]["extensionProviders"][0]
    assert provider["name"] == "lens-authz"
    assert "envoyHttpService" not in provider
    http = provider["envoyExtAuthzHttp"]
    assert http["service"] == "lens-authz.lens-gateway.svc.cluster.local"
    assert http["port"] == 8081
    assert "authorization" in http["includeRequestHeadersInCheck"]
    assert "x-llm-d-inference-fairness-id" in http["headersToUpstreamOnAllow"]


def test_istio_authz_overlay_forwards_deny_reason_header():
    """ext_authz drops the authz body; the reason is exposed as a downstream header."""
    from llm_d_lens.model_service.gateway_providers import istio_authz_overlay

    spec = yaml.safe_load(istio_authz_overlay("lens-gateway"))
    http = spec["spec"]["meshConfig"]["extensionProviders"][0]["envoyExtAuthzHttp"]
    assert "x-lens-error" in http["headersToDownstreamOnDeny"]


def test_ext_auth_path_carries_cluster_id():
    """A shared public name must resolve per cluster, so the authz path encodes it."""
    from llm_d_lens.model_service.gateway_providers import authz_path, render_gateway_ext_auth

    assert authz_path("cluster-a").endswith("/authorize/cluster/cluster-a")
    docs = render_gateway_ext_auth(
        provider="envoy-ai-gateway",
        namespace="lens-gateway",
        gateway_name="gw",
        authz_host="10.0.0.9",
        authz_port=8084,
        authz_cluster_id="cluster-a",
    )
    policy = next(doc for doc in docs if doc["kind"] == "SecurityPolicy")
    assert policy["spec"]["extAuth"]["http"]["path"].endswith("/cluster/cluster-a")

    uid_docs = render_gateway_ext_auth(
        provider="envoy-ai-gateway",
        namespace="lens-gateway",
        gateway_name="gw",
        authz_host="10.0.0.9",
        authz_port=8084,
        authz_gateway_uid="gw-uid-1",
    )
    uid_policy = next(doc for doc in uid_docs if doc["kind"] == "SecurityPolicy")
    assert uid_policy["spec"]["extAuth"]["http"]["path"].endswith("/gateway/gw-uid-1")
    assert uid_policy["metadata"]["annotations"]["lens.llm-d.ai/authz"] == "true"


def test_istio_auth_is_scoped_to_each_gateway_namespace():
    from llm_d_lens.cluster.registry import gateway_namespace_for

    upstreams = []
    for cluster_id, port in (("dcea6ee0", 8093), ("1234abcd", 8095)):
        namespace = gateway_namespace_for(cluster_id)
        docs = _docs(
            render_inference_gateway(
                namespace=namespace,
                gateway_name="gw",
                provider="istio",
                authz_host="10.0.0.9",
                authz_port=port,
                authz_cluster_id=cluster_id,
            )
        )
        auth_filter = next(doc for doc in docs if doc["kind"] == "EnvoyFilter")
        assert auth_filter["metadata"]["namespace"] == namespace
        assert auth_filter["spec"]["priority"] < 0
        auth = auth_filter["spec"]["configPatches"][0]["patch"]["value"]["typed_config"]
        http = auth["http_service"]
        upstreams.append(http["server_uri"]["cluster"])
        assert http["path_prefix"].endswith(f"/cluster/{cluster_id}")
        assert {"exact": BASE_MODEL_HEADER.lower()} in auth["allowed_headers"]["patterns"]
        assert {"exact": "x-llm-d-inference-fairness-id"} in http["authorization_response"]["allowed_upstream_headers"][
            "patterns"
        ]
        endpoints = next(doc for doc in docs if doc["kind"] == "Endpoints")
        assert endpoints["metadata"]["namespace"] == namespace
        assert endpoints["subsets"][0]["ports"][0]["port"] == port
        assert not any("meshConfig" in doc.get("spec", {}) for doc in docs)
    assert len(set(upstreams)) == 2


def test_render_node_inotify_daemonset_sets_limit():
    from llm_d_lens.model_service.gateway_providers import render_node_inotify_daemonset

    doc = yaml.safe_load(render_node_inotify_daemonset(4096, "lens-gateway"))
    assert doc["kind"] == "DaemonSet"
    assert doc["metadata"]["namespace"] == "lens-gateway"
    spec = doc["spec"]["template"]["spec"]
    assert spec["hostPID"] is True
    assert spec["tolerations"] == [{"operator": "Exists", "effect": "NoSchedule"}]
    container = spec["containers"][0]
    assert container["securityContext"]["privileged"] is True
    assert "fs.inotify.max_user_instances=4096" in container["command"][-1]


def test_gateway_provider_specs_and_envoy_values_include_control_plane_tolerations():
    from llm_d_lens.model_service.gateway_providers import ENVOY_AI_GATEWAY_VALUES

    istio_cmd = PROVIDER_SPECS["istio"].install_commands[0]
    assert "values.pilot.tolerations[0].key=node-role.kubernetes.io/control-plane" in istio_cmd
    assert "values.pilot.tolerations[0].operator=Exists" in istio_cmd
    assert "values.pilot.tolerations[1].key=node-role.kubernetes.io/master" in istio_cmd
    assert "values.pilot.tolerations[1].operator=Exists" in istio_cmd

    envoy_values = yaml.safe_load(ENVOY_AI_GATEWAY_VALUES.read_text(encoding="utf-8"))
    expected = [
        {"key": "node-role.kubernetes.io/control-plane", "operator": "Exists"},
        {"key": "node-role.kubernetes.io/master", "operator": "Exists"},
    ]
    assert envoy_values["deployment"]["pod"]["tolerations"] == expected
    assert envoy_values["certgen"]["job"]["tolerations"] == expected


def test_render_inference_gateway_wires_tolerations_and_strips_kubelet_conditions():
    input_tolerations = [
        {"key": "node-role.kubernetes.io/control-plane", "operator": "Exists"},
        {"key": "nvidia.com/gpu", "operator": "Equal", "value": "present", "effect": "NoSchedule"},
        {"key": "node.kubernetes.io/disk-pressure", "operator": "Exists", "effect": "NoSchedule"},
    ]
    expected_tolerations = [
        {"key": "node-role.kubernetes.io/control-plane", "operator": "Exists"},
        {"key": "nvidia.com/gpu", "operator": "Equal", "value": "present", "effect": "NoSchedule"},
    ]

    # EnvoyProxy emitted even when service_type is None (omitting envoyService)
    envoy_docs = _docs(
        render_inference_gateway(
            namespace="lens-gateway",
            gateway_name="lens-inference-gateway",
            provider="envoy-ai-gateway",
            tolerations=input_tolerations,
        )
    )
    envoy_proxy = next(doc for doc in envoy_docs if doc["kind"] == "EnvoyProxy")
    k8s_cfg = envoy_proxy["spec"]["provider"]["kubernetes"]
    assert "envoyService" not in k8s_cfg
    assert k8s_cfg["envoyDeployment"]["pod"]["tolerations"] == expected_tolerations

    # Istio ConfigMap emitted with data.deployment even when service_type is None
    istio_docs = _docs(
        render_inference_gateway(
            namespace="lens-gateway",
            gateway_name="lens-inference-gateway",
            provider="istio",
            tolerations=input_tolerations,
        )
    )
    istio_cm = next(doc for doc in istio_docs if doc["kind"] == "ConfigMap")
    assert "service" not in istio_cm["data"]
    assert yaml.safe_load(istio_cm["data"]["deployment"]) == {
        "spec": {"template": {"spec": {"tolerations": expected_tolerations}}}
    }

    # AgentgatewayParameters emitted with spec.deployment even when service_type is None
    agw_docs = _docs(
        render_inference_gateway(
            namespace="lens-gateway",
            gateway_name="lens-inference-gateway",
            provider="agentgateway",
            tolerations=input_tolerations,
        )
    )
    agw_params = next(doc for doc in agw_docs if doc["kind"] == "AgentgatewayParameters")
    assert "service" not in agw_params["spec"]
    assert agw_params["spec"]["deployment"] == {"spec": {"template": {"spec": {"tolerations": expected_tolerations}}}}

    # When only kubelet condition taints are passed and service_type is None, no parameter resource is emitted
    condition_only = _docs(
        render_inference_gateway(
            namespace="lens-gateway",
            gateway_name="lens-inference-gateway",
            provider="envoy-ai-gateway",
            tolerations=[{"key": "node.kubernetes.io/memory-pressure", "operator": "Exists", "effect": "NoSchedule"}],
        )
    )
    assert all(doc["kind"] != "EnvoyProxy" for doc in condition_only)
