from llm_d_lens.deploy.capabilities import (
    deployment_capabilities,
    provider_capability,
    provider_supports,
)


def test_capability_lookup_returns_copies() -> None:
    capability = provider_capability("precise-prefix-cache-routing")
    assert capability is not None
    assert capability["supports_kubernetes_service_baseline"] is True
    capability["supports_kubernetes_service_baseline"] = False
    assert provider_supports("precise-prefix-cache-routing", "supports_kubernetes_service_baseline")


def test_unknown_provider_and_capability_are_not_supported() -> None:
    assert provider_capability("unknown") is None
    assert not provider_supports("unknown", "supports_kubernetes_service_baseline")
    assert not provider_supports("optimized-baseline", "unknown_capability")
    assert provider_supports("optimized-baseline", "supports_kubernetes_service_baseline")


def test_deployment_capabilities_expose_provider_ids() -> None:
    capabilities = deployment_capabilities()
    assert len({item["id"] for item in capabilities}) == len(capabilities)
    assert all(item["supported"] is True for item in capabilities)


def test_evaluation_defaults_are_declarative_and_copy_safe() -> None:
    capability = provider_capability("tiered-prefix-cache")
    assert capability is not None
    assert "default_variant" not in capability["evaluation"]
    assert capability["variants"] == []
    assert "unavailable_variants" not in capability["evaluation"]
    capability["evaluation"]["required_baselines"].append("mutated")
    assert provider_capability("tiered-prefix-cache")["evaluation"]["required_baselines"] == ["direct-vllm"]


def test_three_additional_guides_expose_complete_evaluation_plans() -> None:
    expected = {
        "optimized-baseline": (["kubernetes-service", "load-only", "affinity-only"], "shared-prefix"),
        "precise-prefix-cache-routing": (["kubernetes-service", "optimized-baseline"], "shared-prefix"),
        "pd-disaggregation": (["direct-vllm"], "matrix"),
    }
    for provider, (baselines, workload_kind) in expected.items():
        evaluation = provider_capability(provider)["evaluation"]
        assert evaluation["required_baselines"] == baselines
        assert evaluation["recommended_workload"]["kind"] == workload_kind
        assert evaluation["default_goal"] == ("full-evaluation" if provider == "pd-disaggregation" else "quick-check")
        assert evaluation["goals"]
        assert evaluation["comparison_arms"]
        assert evaluation["evidence"]
        assert evaluation["validation"]


def test_routing_workload_instances_do_not_share_nested_mutable_state():
    from llm_d_lens.deploy.capabilities import shared_prefix_routing_workload

    first, second = shared_prefix_routing_workload(), shared_prefix_routing_workload()
    first["stages"][0]["rate"] = -1
    assert second["stages"][0]["rate"] == 0.4
    optimized = provider_capability("optimized-baseline")["evaluation"]
    precise = provider_capability("precise-prefix-cache-routing")["evaluation"]
    assert optimized["recommended_workload"]["shared_prefix"] is not precise["recommended_workload"]["shared_prefix"]
    assert (
        optimized["recommended_workload"]["shared_prefix"]
        is not optimized["goals"][0]["scenarios"][0]["benchmark"]["shared_prefix"]
    )


def test_routing_workload_defaults_are_lightweight_with_explicit_full_profile():
    from llm_d_lens.deploy.capabilities import shared_prefix_routing_workload

    quick = shared_prefix_routing_workload()
    full = shared_prefix_routing_workload(full=True)
    assert sum(int(stage["rate"] * stage["duration"]) for stage in quick["stages"]) == 24
    assert quick["system_prompt_len"] + quick["question_len"] == 640
    assert quick["output_len"] == 64
    assert sum(int(stage["rate"] * stage["duration"]) for stage in full["stages"]) == 780
    assert full["output_len"] == 1000


def _jwt_with_sa(namespace: str, name: str) -> str:
    import base64
    import json

    header = base64.urlsafe_b64encode(b'{"alg":"RS256"}').rstrip(b"=").decode("ascii")
    payload = (
        base64.urlsafe_b64encode(json.dumps({"sub": f"system:serviceaccount:{namespace}:{name}"}).encode("utf-8"))
        .rstrip(b"=")
        .decode("ascii")
    )
    return f"{header}.{payload}.sig"


class _FakeBootstrapRunner:
    def __init__(
        self,
        *,
        username: str = "system:serviceaccount:lens-edit:lens-user",
        whoami_username: str | None = None,
        unauthorized: bool = False,
        namespace_exists: bool = False,
        namespace_forbidden: bool = False,
        sa_accessible: bool = False,
        marker_doc: dict | None = None,
        allowed_fn=None,
        cluster_role_bindings: list[dict] | None = None,
    ) -> None:
        self.username = username
        self.whoami_username = whoami_username
        self.unauthorized = unauthorized
        self.namespace_exists = namespace_exists
        self.namespace_forbidden = namespace_forbidden
        self.sa_accessible = sa_accessible
        self.marker_doc = marker_doc
        self.allowed_fn = allowed_fn or (lambda _attrs: True)
        self.cluster_role_bindings = cluster_role_bindings
        self.calls: list[list[str]] = []

    async def run(self, argv, *, input=None, timeout=15):  # noqa: A002
        import json

        from llm_d_lens.infrastructure.process import CommandResult

        self.calls.append(list(argv))
        if self.unauthorized:
            return CommandResult(
                argv=tuple(argv),
                returncode=1,
                stdout="",
                stderr="error: You must be logged in to the server (Unauthorized)",
            )
        if argv[:4] == ["kubectl", "create", "-o", "json"] and input:
            body = json.loads(input)
            if body.get("kind") == "SelfSubjectReview":
                if not self.username:
                    return CommandResult(argv=tuple(argv), returncode=1, stdout="", stderr="forbidden")
                return CommandResult(
                    argv=tuple(argv),
                    returncode=0,
                    stdout=json.dumps({"status": {"userInfo": {"username": self.username}}}),
                    stderr="",
                )
            if body.get("kind") == "List":
                items = []
                for item in body["items"]:
                    attrs = item["spec"]["resourceAttributes"]
                    items.append({**item, "status": {"allowed": bool(self.allowed_fn(attrs))}})
                return CommandResult(
                    argv=tuple(argv), returncode=0, stdout=json.dumps({"kind": "List", "items": items}), stderr=""
                )
        if argv[:3] == ["kubectl", "auth", "whoami"]:
            if not self.whoami_username:
                return CommandResult(argv=tuple(argv), returncode=1, stdout="", stderr="forbidden")
            return CommandResult(
                argv=tuple(argv),
                returncode=0,
                stdout=json.dumps({"status": {"userInfo": {"username": self.whoami_username}}}),
                stderr="",
            )
        if argv[:3] == ["kubectl", "get", "namespace"]:
            if self.namespace_forbidden:
                return CommandResult(argv=tuple(argv), returncode=1, stdout="", stderr="namespaces is forbidden")
            if self.namespace_exists:
                return CommandResult(
                    argv=tuple(argv), returncode=0, stdout=json.dumps({"metadata": {"name": argv[3]}}), stderr=""
                )
            return CommandResult(argv=tuple(argv), returncode=0, stdout="", stderr="")
        if argv[:3] == ["kubectl", "get", "serviceaccounts"]:
            if self.sa_accessible:
                return CommandResult(argv=tuple(argv), returncode=0, stdout="serviceaccount/default\n", stderr="")
            return CommandResult(argv=tuple(argv), returncode=1, stdout="", stderr="serviceaccounts is forbidden")
        if argv[:3] == ["kubectl", "get", "clusterrolebindings"]:
            if self.cluster_role_bindings is None:
                # The edit identity cannot list cluster-scoped RBAC; the
                # completion marker is the fallback evidence.
                return CommandResult(argv=tuple(argv), returncode=1, stdout="", stderr="forbidden")
            return CommandResult(
                argv=tuple(argv),
                returncode=0,
                stdout=json.dumps({"items": self.cluster_role_bindings}),
                stderr="",
            )
        if argv[:4] == ["kubectl", "get", "configmap", "lens-deployment-bootstrap"]:
            if self.marker_doc is None:
                return CommandResult(argv=tuple(argv), returncode=0, stdout="", stderr="")
            return CommandResult(argv=tuple(argv), returncode=0, stdout=json.dumps(self.marker_doc), stderr="")
        return CommandResult(argv=tuple(argv), returncode=0, stdout="", stderr="")


def test_ssar_preflight_admin_sufficient_and_non_admin_denied(monkeypatch):
    import asyncio

    import llm_d_lens.deploy.capabilities as caps
    from llm_d_lens.cluster import egress as cluster_egress
    from llm_d_lens.cluster import registry as cluster_registry

    monkeypatch.setenv("LLM_D_BENCH_NAMESPACE_PREFIX", "lens-deploy-")
    monkeypatch.setattr(cluster_egress, "validate_stored_cluster_egress", lambda _cid: None)
    monkeypatch.setattr(
        cluster_registry,
        "get_cluster",
        lambda _cid: type(
            "C",
            (),
            {
                "hf_token_secret_namespace": "lens-edit",
                "hf_token_secret_name": "hf-secret",
                "gateway_namespace": "lens-gateway",
            },
        )(),
    )

    req = caps.DeploymentPermissionCheckRequest(
        cluster_id="cluster-a",
        namespace="lens-deploy-45",
        uses_storage=True,
        uses_lws=True,
        uses_router=True,
    )

    admin_runner = _FakeBootstrapRunner()
    admin_report = asyncio.run(caps.check_deployment_permissions(req, runner=admin_runner))
    assert admin_report["status"] == "sufficient"
    assert admin_report["sufficient"] is True
    assert admin_report["adminOperations"] == []

    # Non-Admin denied namespace creation, ns RBAC, and ClusterRoleBinding
    non_admin_runner = _FakeBootstrapRunner(
        allowed_fn=lambda attrs: attrs.get("namespace") == "lens-edit",
    )
    denied_report = asyncio.run(caps.check_deployment_permissions(req, runner=non_admin_runner))
    assert denied_report["status"] == "admin_required"
    assert denied_report["sufficient"] is False
    op_ids = [op["id"] for op in denied_report["adminOperations"]]
    assert op_ids == ["deploy.namespace", "deploy.rbac", "deploy.epp_auth_delegator"]
    missing_resources = {(m["apiGroup"], m["resource"]) for m in denied_report["missing"]}
    assert ("", "persistentvolumeclaims") in missing_resources
    assert ("leaderworkerset.x-k8s.io", "leaderworkersets") in missing_resources
    assert ("inference.networking.k8s.io", "inferencepools") in missing_resources
    assert ("llm-d.ai", "inferencemodelrewrites") in missing_resources
    assert ("gateway.networking.k8s.io", "referencegrants") in missing_resources
    assert ("monitoring.coreos.com", "servicemonitors") in missing_resources
    assert ("monitoring.coreos.com", "podmonitors") in missing_resources


def _cluster_rbac_manifest(*, include_namespaced: bool = True) -> str:
    documents = [
        """
apiVersion: rbac.authorization.k8s.io/v1
kind: ClusterRole
metadata:
  name: optimized-baseline-lens-deploy-45-epp
rules:
  - apiGroups: [authentication.k8s.io]
    resources: [tokenreviews]
    verbs: [create]
  - apiGroups: [authorization.k8s.io]
    resources: [subjectaccessreviews]
    verbs: [create]
""",
        """
apiVersion: rbac.authorization.k8s.io/v1
kind: ClusterRoleBinding
metadata:
  name: optimized-baseline-lens-deploy-45-epp
roleRef:
  apiGroup: rbac.authorization.k8s.io
  kind: ClusterRole
  name: optimized-baseline-lens-deploy-45-epp
subjects:
  - kind: ServiceAccount
    name: optimized-baseline-epp
    namespace: lens-deploy-45
""",
    ]
    if include_namespaced:
        documents.extend(
            [
                """
apiVersion: rbac.authorization.k8s.io/v1
kind: Role
metadata:
  name: namespaced-role
  namespace: lens-deploy-45
rules:
  - apiGroups: [""]
    resources: [configmaps]
    verbs: [get]
""",
                """
apiVersion: rbac.authorization.k8s.io/v1
kind: RoleBinding
metadata:
  name: namespaced-role
  namespace: lens-deploy-45
roleRef:
  apiGroup: rbac.authorization.k8s.io
  kind: Role
  name: namespaced-role
subjects:
  - kind: ServiceAccount
    name: optimized-baseline-epp
    namespace: lens-deploy-45
""",
            ]
        )
    return "\n---\n".join(documents)


def test_cluster_scoped_rbac_preflight_hands_off_optimized_baseline(monkeypatch):
    import asyncio

    import llm_d_lens.deploy.capabilities as caps
    from llm_d_lens.cluster import egress as cluster_egress
    from llm_d_lens.cluster import registry as cluster_registry
    from llm_d_lens.deploy.providers import deployment_bundle

    monkeypatch.setenv("LLM_D_BENCH_NAMESPACE_PREFIX", "lens-deploy-")
    monkeypatch.setattr(cluster_egress, "validate_stored_cluster_egress", lambda _cid: None)
    monkeypatch.setattr(cluster_registry, "get_cluster", lambda _cid: None)

    manifest = _cluster_rbac_manifest()
    marker_doc = {
        "apiVersion": "v1",
        "kind": "ConfigMap",
        "metadata": {"name": caps.BOOTSTRAP_MARKER_NAME, "namespace": "lens-deploy-45"},
        "data": {
            "clusterId": "cluster-a",
            "namespace": "lens-deploy-45",
            "bootstrapDigest": "a" * 64,
            "eppServiceAccounts": "optimized-baseline-epp",
            "status": "completed",
        },
    }
    runner = _FakeBootstrapRunner(
        namespace_exists=True,
        marker_doc=marker_doc,
        allowed_fn=lambda attrs: attrs.get("namespace") == "lens-deploy-45",
    )
    request = caps.DeploymentPermissionCheckRequest(
        cluster_id="cluster-a",
        namespace="lens-deploy-45",
        deployment_name="optimized-baseline",
        provider_ref="optimized-baseline",
        uses_router=True,
        manifest=manifest,
    )

    report = asyncio.run(caps.check_deployment_permissions(request, runner=runner))
    assert report["status"] == "admin_required"
    assert report["sufficient"] is False
    operation = next(item for item in report["adminOperations"] if item["id"] == "deploy.cluster-rbac")
    assert operation["title"] == "Grant cluster-scoped RBAC for optimized-baseline"
    # The per-deployment chart names are rewritten to the stable per-namespace
    # RBAC, so a later deployment in the same pool namespace reuses it.
    assert {(item["kind"], item["name"]) for item in operation["objects"]} == {
        ("ClusterRole", "llm-d-prism-epp-metrics-auth"),
        ("ClusterRoleBinding", "llm-d-prism-epp-metrics-auth-lens-deploy-45"),
    }
    missing = {
        (item["apiGroup"], item["resource"])
        for item in report["missing"]
        if item["operationId"] == "deploy.cluster-rbac"
    }
    assert missing == {
        ("rbac.authorization.k8s.io", "clusterroles"),
        ("rbac.authorization.k8s.io", "clusterrolebindings"),
    }

    remediation = asyncio.run(caps.generate_deployment_bootstrap_script(request, runner=runner))
    script = remediation["script"]
    assert "<<'LENS_CLUSTER_RBAC_EOF'" in script
    assert script.count("llm-d-prism-epp-metrics-auth") >= 3
    assert "optimized-baseline-lens-deploy-45-epp" not in script
    assert "namespaced-role" not in script

    # Once the administrator applied those stable objects, the user's Helm
    # apply set strips the validated metrics-auth RBAC instead of retrying a
    # forbidden create.
    digest = caps._cluster_scoped_objects_digest(report["clusterScopedObjects"])
    runner.marker_doc["data"]["clusterRbac"] = digest
    runner.marker_doc["data"]["eppAuthDelegator"] = "applied"
    runner.marker_doc["data"]["eppSubjectScope"] = "namespace_serviceaccounts"
    assert asyncio.run(deployment_bundle.resolve_helm_rbac_mode("lens-deploy-45", ssar_runner=runner)) is True
    filtered = deployment_bundle.filter_helm_manifest_yaml(manifest, "lens-deploy-45")
    assert "optimized-baseline-lens-deploy-45-epp" not in filtered
    assert "namespaced-role" in filtered

    after = asyncio.run(caps.check_deployment_permissions(request, runner=runner))
    assert after["sufficient"] is True
    assert after["adminOperations"] == []


def test_reused_pool_namespace_auth_delegator_binding_skips_cluster_rbac(monkeypatch):
    import asyncio

    import llm_d_lens.deploy.capabilities as caps
    from llm_d_lens.cluster import egress as cluster_egress
    from llm_d_lens.cluster import registry as cluster_registry

    monkeypatch.setenv("LLM_D_BENCH_NAMESPACE_PREFIX", "lens-deploy-")
    monkeypatch.setattr(cluster_egress, "validate_stored_cluster_egress", lambda _cid: None)
    monkeypatch.setattr(cluster_registry, "get_cluster", lambda _cid: None)
    runner = _FakeBootstrapRunner(
        namespace_exists=True,
        cluster_role_bindings=[
            {
                "metadata": {"name": "llm-d-prism-epp-auth-delegator-lens-deploy-45"},
                "roleRef": {"kind": "ClusterRole", "name": "system:auth-delegator"},
                "subjects": [
                    {"kind": "Group", "name": "system:serviceaccounts:lens-deploy-45"},
                    {"kind": "ServiceAccount", "name": "optimized-baseline-epp", "namespace": "lens-deploy-45"},
                ],
            }
        ],
        allowed_fn=lambda attrs: attrs.get("namespace") == "lens-deploy-45",
    )
    request = caps.DeploymentPermissionCheckRequest(
        cluster_id="cluster-a",
        namespace="lens-deploy-45",
        deployment_name="optimized-baseline",
        provider_ref="optimized-baseline",
        uses_router=True,
        manifest=_cluster_rbac_manifest(),
    )

    report = asyncio.run(caps.check_deployment_permissions(request, runner=runner))

    op_ids = [item["id"] for item in report["adminOperations"]]
    assert "deploy.cluster-rbac" not in op_ids
    assert "deploy.epp_auth_delegator" not in op_ids


def test_cluster_rolebindings_unreadable_marker_grants_skip_cluster_rbac(monkeypatch):
    import asyncio

    import llm_d_lens.deploy.capabilities as caps
    from llm_d_lens.cluster import egress as cluster_egress
    from llm_d_lens.cluster import registry as cluster_registry

    monkeypatch.setenv("LLM_D_BENCH_NAMESPACE_PREFIX", "lens-deploy-")
    monkeypatch.setattr(cluster_egress, "validate_stored_cluster_egress", lambda _cid: None)
    monkeypatch.setattr(cluster_registry, "get_cluster", lambda _cid: None)
    marker_doc = {
        "apiVersion": "v1",
        "kind": "ConfigMap",
        "metadata": {"name": caps.BOOTSTRAP_MARKER_NAME, "namespace": "lens-deploy-45"},
        "data": {
            "clusterId": "cluster-a",
            "namespace": "lens-deploy-45",
            "eppAuthDelegator": "applied",
            "eppSubjectScope": "namespace_serviceaccounts",
            "eppServiceAccounts": "optimized-baseline-epp",
            "status": "completed",
        },
    }
    runner = _FakeBootstrapRunner(
        namespace_exists=True,
        marker_doc=marker_doc,
        allowed_fn=lambda attrs: attrs.get("namespace") == "lens-deploy-45",
    )
    request = caps.DeploymentPermissionCheckRequest(
        cluster_id="cluster-a",
        namespace="lens-deploy-45",
        deployment_name="optimized-baseline",
        provider_ref="optimized-baseline",
        uses_router=True,
        manifest=_cluster_rbac_manifest(),
    )

    report = asyncio.run(caps.check_deployment_permissions(request, runner=runner))

    op_ids = [item["id"] for item in report["adminOperations"]]
    assert "deploy.cluster-rbac" not in op_ids
    assert "deploy.epp_auth_delegator" not in op_ids


def test_stable_metrics_auth_rbac_is_reused_by_a_second_deployment(monkeypatch):
    import asyncio

    import llm_d_lens.deploy.capabilities as caps
    from llm_d_lens.cluster import egress as cluster_egress
    from llm_d_lens.cluster import registry as cluster_registry

    monkeypatch.setenv("LLM_D_BENCH_NAMESPACE_PREFIX", "lens-deploy-")
    monkeypatch.setattr(cluster_egress, "validate_stored_cluster_egress", lambda _cid: None)
    monkeypatch.setattr(cluster_registry, "get_cluster", lambda _cid: None)
    marker_doc = {
        "apiVersion": "v1",
        "kind": "ConfigMap",
        "metadata": {"name": caps.BOOTSTRAP_MARKER_NAME, "namespace": "lens-deploy-45"},
        "data": {"clusterId": "cluster-a", "namespace": "lens-deploy-45", "status": "completed"},
    }
    runner = _FakeBootstrapRunner(
        namespace_exists=True,
        marker_doc=marker_doc,
        allowed_fn=lambda attrs: attrs.get("namespace") == "lens-deploy-45",
    )
    first = caps.DeploymentPermissionCheckRequest(
        cluster_id="cluster-a",
        namespace="lens-deploy-45",
        deployment_name="first-deployment",
        provider_ref="optimized-baseline",
        uses_router=True,
        manifest=_cluster_rbac_manifest(),
    )
    first_report = asyncio.run(caps.check_deployment_permissions(first, runner=runner))
    digest = caps._cluster_scoped_objects_digest(first_report["clusterScopedObjects"])
    runner.marker_doc["data"]["clusterRbac"] = digest

    second_manifest = _cluster_rbac_manifest().replace(
        "optimized-baseline-lens-deploy-45-epp", "optimized-baseline-lens-deploy-45-epp-v2"
    )
    second = caps.DeploymentPermissionCheckRequest(
        cluster_id="cluster-a",
        namespace="lens-deploy-45",
        deployment_name="second-deployment",
        provider_ref="optimized-baseline",
        uses_router=True,
        manifest=second_manifest,
    )
    second_report = asyncio.run(caps.check_deployment_permissions(second, runner=runner))

    assert "deploy.cluster-rbac" not in [item["id"] for item in second_report["adminOperations"]]
    assert {item["name"] for item in second_report["clusterScopedObjects"]} == {
        "llm-d-prism-epp-metrics-auth",
        "llm-d-prism-epp-metrics-auth-lens-deploy-45",
    }


def test_cluster_scoped_rbac_preflight_skips_admin_handoff_for_cluster_admin(monkeypatch):
    import asyncio

    import llm_d_lens.deploy.capabilities as caps
    from llm_d_lens.cluster import egress as cluster_egress
    from llm_d_lens.cluster import registry as cluster_registry

    monkeypatch.setenv("LLM_D_BENCH_NAMESPACE_PREFIX", "lens-deploy-")
    monkeypatch.setattr(cluster_egress, "validate_stored_cluster_egress", lambda _cid: None)
    monkeypatch.setattr(cluster_registry, "get_cluster", lambda _cid: None)

    runner = _FakeBootstrapRunner(namespace_exists=True, allowed_fn=lambda _attrs: True)
    request = caps.DeploymentPermissionCheckRequest(
        cluster_id="cluster-a",
        namespace="lens-deploy-45",
        deployment_name="optimized-baseline",
        provider_ref="optimized-baseline",
        uses_router=True,
        manifest=_cluster_rbac_manifest(),
    )
    report = asyncio.run(caps.check_deployment_permissions(request, runner=runner))
    assert report["sufficient"] is True
    assert report["adminOperations"] == []
    user_operation = next(item for item in report["userOperations"] if item["id"] == "deploy.cluster-rbac")
    assert {item["kind"] for item in user_operation["objects"]} == {"ClusterRole", "ClusterRoleBinding"}


def test_namespaced_rbac_is_not_treated_as_cluster_scoped(monkeypatch):
    import asyncio

    import llm_d_lens.deploy.capabilities as caps
    from llm_d_lens.cluster import egress as cluster_egress
    from llm_d_lens.cluster import registry as cluster_registry

    monkeypatch.setenv("LLM_D_BENCH_NAMESPACE_PREFIX", "lens-deploy-")
    monkeypatch.setattr(cluster_egress, "validate_stored_cluster_egress", lambda _cid: None)
    monkeypatch.setattr(cluster_registry, "get_cluster", lambda _cid: None)

    runner = _FakeBootstrapRunner(namespace_exists=True, allowed_fn=lambda _attrs: False)
    request = caps.DeploymentPermissionCheckRequest(
        cluster_id="cluster-a",
        namespace="lens-deploy-45",
        deployment_name="optimized-baseline",
        uses_router=False,
        manifest=_cluster_rbac_manifest(include_namespaced=True).split("\n---\n", 2)[2],
    )
    report = asyncio.run(caps.check_deployment_permissions(request, runner=runner))
    assert report["clusterScopedObjects"] == []
    admin_ids = [item["id"] for item in report["adminOperations"]]
    assert "deploy.cluster-rbac" not in admin_ids
    assert "deploy.rbac" in admin_ids


def test_ssar_preflight_surfaces_401_immediately_and_validates_inputs(monkeypatch):
    import asyncio

    import pytest

    import llm_d_lens.deploy.capabilities as caps
    from llm_d_lens.cluster import egress as cluster_egress
    from llm_d_lens.cluster import registry as cluster_registry

    monkeypatch.setenv("LLM_D_BENCH_NAMESPACE_PREFIX", "lens-deploy-")
    monkeypatch.setattr(cluster_egress, "validate_stored_cluster_egress", lambda _cid: None)
    monkeypatch.setattr(cluster_registry, "get_cluster", lambda _cid: None)

    req = caps.DeploymentPermissionCheckRequest(cluster_id="cluster-a", namespace="lens-deploy-32")
    with pytest.raises(caps.DeploymentClusterAuthError):
        asyncio.run(caps.check_deployment_permissions(req, runner=_FakeBootstrapRunner(unauthorized=True)))

    for bad_ns in (
        "kube-system",
        "lens-edit",
        "llm-d-monitoring",
        "llm-d-bench-storage",
        "other-ns",
        "lens-deploy-",
        "INVALID_NS",
    ):
        with pytest.raises(caps.DeploymentCapabilityValidationError):
            caps.validate_deployment_namespace(bad_ns, cluster_id="cluster-a")

    with pytest.raises(caps.DeploymentCapabilityValidationError):
        caps.validate_subject_override({"kind": "ServiceAccount", "name": "sa", "namespace": "bad\nns"})


def test_identity_detection_fallback_and_bootstrap_script_generation(monkeypatch):
    import asyncio

    import pytest

    import llm_d_lens.deploy.capabilities as caps
    from llm_d_lens.cluster import egress as cluster_egress
    from llm_d_lens.cluster import registry as cluster_registry

    monkeypatch.setenv("LLM_D_BENCH_NAMESPACE_PREFIX", "lens-deploy-")
    monkeypatch.setattr(cluster_egress, "validate_stored_cluster_egress", lambda _cid: None)
    monkeypatch.setattr(cluster_registry, "get_cluster", lambda _cid: None)
    kubeconfig = (
        "apiVersion: v1\nkind: Config\ncurrent-context: ctx\n"
        "contexts:\n- name: ctx\n  context:\n    user: edit-sa\n"
        f"users:\n- name: edit-sa\n  user:\n    token: {_jwt_with_sa('lens-edit', 'edit-user')}\n"
    )
    monkeypatch.setattr(cluster_registry, "read_kubeconfig", lambda _cid: kubeconfig)

    runner = _FakeBootstrapRunner(username="", whoami_username="")
    manifest = (
        "apiVersion: apps/v1\nkind: Deployment\nmetadata:\n  name: custom-epp\n"
        "spec:\n  template:\n    spec:\n      serviceAccountName: custom-epp-sa\n"
        "      containers:\n      - name: epp\n        image: ghcr.io/llm-d/epp:v1\n"
    )
    req = caps.DeploymentPermissionCheckRequest(
        cluster_id="cluster-a",
        namespace="lens-deploy-44",
        manifest=manifest,
        namespace_labels={"team": "ml-infra"},
        agentic_deployment_run_id="agentic-1",
    )
    remediation = asyncio.run(caps.generate_deployment_bootstrap_script(req, runner=runner))
    script = remediation["script"]
    assert script.startswith("#!/usr/bin/env bash\n")
    assert "set -euo pipefail" in script
    assert "umask 077" in script
    assert "<<'LENS_NS_EOF'" in script
    assert "<<'LENS_RBAC_EOF'" in script
    assert "<<'LENS_EPP_EOF'" in script
    assert "team: ml-infra" in script
    assert "name: custom-epp-sa" in script
    assert "llm-d-prism-epp-auth-delegator-lens-deploy-44" in script
    assert "HF_TOKEN" not in script
    assert "kind: Secret" not in script

    # Unknown identity raises subject_required
    monkeypatch.setattr(cluster_registry, "read_kubeconfig", lambda _cid: None)
    with pytest.raises(caps.DeploymentCapabilityValidationError) as exc:
        asyncio.run(caps.generate_deployment_bootstrap_script(req, runner=runner))
    assert exc.value.code == "subject_required"


def test_verify_bootstrap_marker_and_namespace_binding_and_runner_allowlist(monkeypatch, tmp_path):
    import asyncio
    from types import SimpleNamespace

    import pytest

    import llm_d_lens.deploy.capabilities as caps
    from llm_d_lens.cluster import egress as cluster_egress
    from llm_d_lens.cluster import registry as cluster_registry
    from llm_d_lens.deploy.runtime.composition import (
        RegisteredGuideCommandRunner,
        RestrictedKubectlRunner,
        RuntimeConfigurationError,
        build_namespace_factory,
    )

    monkeypatch.setenv("LLM_D_BENCH_NAMESPACE_PREFIX", "lens-deploy-")
    monkeypatch.setattr(cluster_egress, "validate_stored_cluster_egress", lambda _cid: None)
    monkeypatch.setattr(cluster_registry, "get_cluster", lambda _cid: None)
    caps.clear_verified_namespaces()

    marker_doc = {
        "apiVersion": "v1",
        "kind": "ConfigMap",
        "metadata": {"name": caps.BOOTSTRAP_MARKER_NAME, "namespace": "lens-deploy-53"},
        "data": {
            "clusterId": "cluster-a",
            "namespace": "lens-deploy-53",
            "bootstrapDigest": "a" * 64,
            "eppAuthDelegator": "applied",
            "eppServiceAccounts": "optimized-baseline-epp",
            "status": "completed",
        },
    }
    runner = _FakeBootstrapRunner(
        namespace_exists=True,
        marker_doc=marker_doc,
        allowed_fn=lambda attrs: attrs.get("namespace") == "lens-deploy-53",
    )
    verify_req = caps.DeploymentBootstrapVerifyRequest(
        cluster_id="cluster-a",
        namespace="lens-deploy-53",
        provider_ref="optimized-baseline",
        expected_digest="a" * 64,
        agentic_deployment_run_id="agentic-run-42",
    )
    res = asyncio.run(caps.verify_deployment_bootstrap(verify_req, runner=runner))
    assert res["verified"] is True
    assert res["status"] == "verified"
    assert caps.consume_verified_namespace("cluster-a", agentic_deployment_run_id="agentic-run-42") == "lens-deploy-53"
    assert caps.consume_verified_namespace("cluster-a", agentic_deployment_run_id="agentic-run-42") is None

    # Stale digest fails verification
    stale_req = caps.DeploymentBootstrapVerifyRequest(
        cluster_id="cluster-a",
        namespace="lens-deploy-53",
        expected_digest="b" * 64,
    )
    stale_res = asyncio.run(caps.verify_deployment_bootstrap(stale_req, runner=runner))
    assert stale_res["verified"] is False
    assert stale_res["status"] == "stale"

    # Runner allowlist + build_namespace_factory exact validation
    restricted = RestrictedKubectlRunner(tmp_path / "kubectl", "lens-deploy-")
    restricted._validate(["kubectl", "get", "serviceaccounts", "--namespace", "lens-deploy-53", "-o", "name"])
    restricted._validate(
        [
            "kubectl",
            "get",
            "configmap",
            "lens-deployment-bootstrap",
            "--namespace",
            "lens-deploy-53",
            "--ignore-not-found=true",
            "-o",
            "json",
        ]
    )
    guide_runner = RegisteredGuideCommandRunner(
        tmp_path / "kubectl",
        tmp_path / "helm",
        "lens-deploy-",
        SimpleNamespace(
            readiness_deployment_name="modelserver",
            router_release_name="r",
            router_chart="c",
            router_chart_version="v1",
            router_base_values_path=tmp_path,
            router_values_path=tmp_path,
            neutral_router_values_path=tmp_path,
        ),
        60,
        tmp_path,
    )
    guide_runner._validate_kustomize(
        ["kubectl", "get", "serviceaccounts", "--namespace", "lens-deploy-53", "-o", "name"]
    )
    guide_runner._validate_kustomize(
        [
            "kubectl",
            "get",
            "configmap",
            "lens-deployment-bootstrap",
            "--namespace",
            "lens-deploy-53",
            "--ignore-not-found=true",
            "-o",
            "json",
        ]
    )

    factory = build_namespace_factory("lens-deploy-")
    req_exact = SimpleNamespace(
        provenance={"guide_id": "optimized-baseline"},
        deployment_policy=SimpleNamespace(value={"namespace_policy": {"exact": "lens-deploy-53"}}),
        configuration_artifacts=[SimpleNamespace(content="{}")],
    )
    assert asyncio.run(factory(req_exact)) == "lens-deploy-53"

    req_bad = SimpleNamespace(
        provenance={"guide_id": "optimized-baseline"},
        deployment_policy=SimpleNamespace(value={"namespace_policy": {"exact": "kube-system"}}),
        configuration_artifacts=[SimpleNamespace(content="{}")],
    )
    with pytest.raises(RuntimeConfigurationError):
        asyncio.run(factory(req_bad))


def test_capability_security_hardening_isolation_and_redaction(monkeypatch) -> None:
    import asyncio
    from types import SimpleNamespace

    import pytest

    from llm_d_lens.cluster import registry as cluster_registry
    from llm_d_lens.deploy import capabilities as caps
    from llm_d_lens.deploy import executions as deploy_executions
    from llm_d_lens.deploy.contracts import DeploymentStatus
    from llm_d_lens.infrastructure.process import CommandResult

    caps.clear_verified_namespaces()

    # redact_kubectl_error strips bearer tokens, key/value secrets, --kubeconfig flag and .kubeconfig paths
    redacted = caps.redact_kubectl_error(
        "error --kubeconfig=/tmp/secret.kubeconfig /var/run/cluster.kubeconfig "
        "Authorization: Bearer abc.def.ghi token=tok123 password=pw1"
    )
    assert "/tmp/secret.kubeconfig" not in redacted
    assert "/var/run/cluster.kubeconfig" not in redacted
    assert "abc.def.ghi" not in redacted
    assert "tok123" not in redacted
    assert "pw1" not in redacted

    # Newline injection rejected in cluster_id & identity re-validated in direct render call
    with pytest.raises(caps.DeploymentCapabilityValidationError):
        caps.render_deployment_bootstrap_script(
            cluster_id="cluster-a\nrm -rf /",
            namespace="lens-deploy-46",
            identity={"kind": "User", "name": "alice", "subject": "alice", "overrideRequired": False},
        )
    with pytest.raises(
        caps.DeploymentCapabilityValidationError, match="unsupported characters|valid Kubernetes subject"
    ):
        caps.render_deployment_bootstrap_script(
            cluster_id="cluster-a",
            namespace="lens-deploy-46",
            identity={"kind": "User", "name": 'alice"; id #', "subject": 'alice"; id #', "overrideRequired": False},
        )

    # Overlong / invalid prepared_request_id rejected cleanly instead of truncated
    with pytest.raises(caps.DeploymentCapabilityValidationError) as bad_req:
        caps.render_deployment_bootstrap_script(
            cluster_id="cluster-a",
            namespace="lens-deploy-46",
            identity={"kind": "User", "name": "alice", "subject": "alice", "overrideRequired": False},
            prepared_request_id="req-" + ("x" * 70),
        )
    assert bad_req.value.code == "invalid_labels"

    rendered = caps.render_deployment_bootstrap_script(
        cluster_id="cluster-a",
        namespace="lens-deploy-46",
        identity={"kind": "User", "name": "alice", "subject": "alice", "overrideRequired": False},
        prepared_request_id="req-123",
    )
    assert "set -f\n" in rendered["script"]

    # Cross-user isolation on _VERIFIED_NAMESPACES
    caps.record_verified_namespace(
        "cluster-a",
        "lens-deploy-51",
        owner_user_id="alice",
        agentic_deployment_run_id="run-shared",
    )
    assert (
        caps.consume_verified_namespace("cluster-a", owner_user_id="bob", agentic_deployment_run_id="run-shared")
        is None
    )
    assert (
        caps.consume_verified_namespace("cluster-a", owner_user_id=None, agentic_deployment_run_id="run-shared") is None
    )
    assert (
        caps.consume_verified_namespace("cluster-a", owner_user_id="alice", agentic_deployment_run_id="run-shared")
        == "lens-deploy-51"
    )

    # cluster_kubeconfig_namespace is treated as protected
    monkeypatch.setattr(cluster_registry, "get_cluster", lambda _cid: None)
    monkeypatch.setattr(cluster_registry, "cluster_kubeconfig_namespace", lambda _cid: "lens-deploy-35")
    with pytest.raises(caps.DeploymentCapabilityValidationError) as prot_err:
        caps.validate_deployment_namespace("lens-deploy-35", cluster_id="cluster-a")
    assert prot_err.value.code == "protected_namespace"

    # Mismatched marker namespace becomes stale
    class _StaleMarkerRunner:
        async def run(self, argv, *, input=None, timeout=15):  # noqa: A002
            return CommandResult(
                tuple(argv),
                0,
                '{"data":{"status":"completed","clusterId":"cluster-a","namespace":"lens-deploy-41"}}',
                "",
            )

    stale_marker = asyncio.run(caps.read_bootstrap_marker("cluster-a", "lens-deploy-50", runner=_StaleMarkerRunner()))
    assert stale_marker["status"] == "stale"
    assert stale_marker["present"] is False
    assert stale_marker["verified"] is False

    # Active execution ownership rejects check_deployment_permissions with 409 namespace_in_use
    active_exec = SimpleNamespace(
        execution_id="exec-active",
        namespace="lens-deploy-31",
        status=DeploymentStatus.READY,
    )
    monkeypatch.setattr(deploy_executions, "_store", SimpleNamespace(list_executions=lambda: [active_exec]))
    monkeypatch.setattr(cluster_registry, "cluster_kubeconfig_namespace", lambda _cid: None)
    with pytest.raises(caps.DeploymentCapabilityValidationError) as busy_err:
        asyncio.run(
            caps.check_deployment_permissions(
                caps.DeploymentPermissionCheckRequest(cluster_id="cluster-a", namespace="lens-deploy-31"),
                runner=_StaleMarkerRunner(),
            )
        )
    assert busy_err.value.code == "namespace_in_use"
    assert busy_err.value.status_code == 409
    assert "lens-edit" in caps.PROTECTED_NAMESPACES


def test_namespace_in_use_check_is_scoped_to_the_execution_cluster(monkeypatch):
    """A ready execution on another cluster must not block the same pool namespace here."""
    from types import SimpleNamespace

    import pytest

    from llm_d_lens.deploy import capabilities as caps
    from llm_d_lens.deploy import executions as deploy_executions
    from llm_d_lens.deploy.contracts import DeploymentStatus

    sprocean_exec = SimpleNamespace(
        execution_id="exec-sprocean",
        namespace="lens-deploy-01",
        status=DeploymentStatus.READY,
        provenance={"cluster_server_id": "sprocean"},
    )
    monkeypatch.setattr(deploy_executions, "_store", SimpleNamespace(list_executions=lambda: [sprocean_exec]))

    # a100 may reuse lens-deploy-01 while sprocean's deployment is still ready there...
    caps._ensure_namespace_not_owned("lens-deploy-01", cluster_id="a100")

    # ...but not on sprocean itself.
    with pytest.raises(caps.DeploymentCapabilityValidationError) as busy:
        caps._ensure_namespace_not_owned("lens-deploy-01", cluster_id="sprocean")
    assert busy.value.code == "namespace_in_use"
    assert busy.value.status_code == 409

    # Unknown cluster provenance keeps blocking (fail closed).
    legacy_exec = SimpleNamespace(
        execution_id="exec-legacy",
        namespace="lens-deploy-01",
        status=DeploymentStatus.READY,
    )
    monkeypatch.setattr(deploy_executions, "_store", SimpleNamespace(list_executions=lambda: [legacy_exec]))
    with pytest.raises(caps.DeploymentCapabilityValidationError) as legacy_busy:
        caps._ensure_namespace_not_owned("lens-deploy-01", cluster_id="a100")
    assert legacy_busy.value.code == "namespace_in_use"


def test_source_composition_deploy_handles_already_exists_plus_403_with_bootstrap_marker(tmp_path):
    import asyncio
    import json

    import pytest
    import yaml

    from llm_d_lens.deploy.providers import configuration_manifest as cm_module

    manifest_file = tmp_path / "manifest.yaml"
    manifest_docs = [
        {"apiVersion": "v1", "kind": "ServiceAccount", "metadata": {"name": "epp-sa", "namespace": "lens-deploy-47"}},
        {
            "apiVersion": "apps/v1",
            "kind": "Deployment",
            "metadata": {"name": "epp", "namespace": "lens-deploy-47"},
            "spec": {"template": {"spec": {"serviceAccountName": "epp-sa", "containers": [{"name": "epp"}]}}},
        },
        {
            "apiVersion": "rbac.authorization.k8s.io/v1",
            "kind": "ClusterRole",
            "metadata": {"name": "lens-deploy-47-router-auth-0123456789ab"},
            "rules": [{"apiGroups": ["authentication.k8s.io"], "resources": ["tokenreviews"], "verbs": ["create"]}],
        },
        {
            "apiVersion": "rbac.authorization.k8s.io/v1",
            "kind": "ClusterRoleBinding",
            "metadata": {"name": "lens-deploy-47-router-auth-0123456789ab"},
            "roleRef": {
                "apiGroup": "rbac.authorization.k8s.io",
                "kind": "ClusterRole",
                "name": "lens-deploy-47-router-auth-0123456789ab",
            },
            "subjects": [{"kind": "ServiceAccount", "name": "epp-sa", "namespace": "lens-deploy-47"}],
        },
    ]
    manifest_file.write_text(yaml.safe_dump_all(manifest_docs), encoding="utf-8")

    artifact = cm_module.GuideDeploymentArtifact(
        guide_id="source-composition",
        artifact_hash="hash",
        manifest_ref=str(manifest_file),
        manifest_checksum="sha256:abc",
        source_ref="a" * 40,
        deployment_contract={
            "readinessDeployments": ["epp"],
            "endpoint": {"protocol": "http", "serviceName": "epp", "port": 80},
            "namespaceLabels": {"example.test/team": "ai"},
            "routerRbac": [{"kind": "ClusterRole", "name": "lens-deploy-47-router-auth-0123456789ab"}],
        },
    )

    # Case 1: create namespace returns AlreadyExists, get namespace returns 403 Forbidden, marker has eppAuthDelegator=applied
    commands_case1 = []

    async def runner_already_exists_then_403(cmd):
        commands_case1.append(cmd)
        if cmd[:3] == ["kubectl", "create", "namespace"] or cmd[:3] == ["kubectl", "create", "--filename"]:
            return 1, "", 'Error from server (AlreadyExists): namespaces "lens-deploy-47" already exists'
        if cmd[:3] == ["kubectl", "get", "namespace"]:
            return 1, "", 'Error from server (Forbidden): namespaces "lens-deploy-47" is forbidden'
        if cmd[:4] == ["kubectl", "get", "configmap", "lens-deployment-bootstrap"]:
            return 0, json.dumps({"data": {"status": "completed", "eppAuthDelegator": "applied"}}), ""
        if cmd[:2] == ["kubectl", "apply"]:
            with open(cmd[-1], encoding="utf-8") as handle:
                applied = list(yaml.safe_load_all(handle.read()))
            assert all(doc["kind"] not in {"ClusterRole", "ClusterRoleBinding", "Namespace"} for doc in applied)
            return 0, "applied", ""
        return 1, "", f"unexpected command: {cmd}"

    adapter1 = cm_module.SourceCompositionAdapter(
        runner_already_exists_then_403, "lens-deploy-", 30, output_root=tmp_path / "out1"
    )
    res1 = asyncio.run(
        adapter1.deploy(artifact, {"namespace": "lens-deploy-47", "provenance": {"cluster_server_id": "c1"}})
    )
    assert res1["namespace"] == "lens-deploy-47"
    assert not any(cmd[:3] == ["kubectl", "create", "--namespace"] for cmd in commands_case1)

    # Case 2: create namespace returns AlreadyExists, get namespace succeeds (view role), get clusterrole returns 403 Forbidden
    async def runner_view_ns_then_403_rbac(cmd):
        if cmd[:3] == ["kubectl", "create", "namespace"] or cmd[:3] == ["kubectl", "create", "--filename"]:
            return 1, "", 'Error from server (AlreadyExists): namespaces "lens-deploy-47" already exists'
        if cmd[:3] == ["kubectl", "get", "namespace"]:
            return 0, json.dumps({"metadata": {"name": "lens-deploy-47", "uid": "ns-uid-1"}}), ""
        if cmd[:2] == ["kubectl", "get"] and cmd[2].startswith("clusterrole/"):
            return 1, "", "Error from server (Forbidden): clusterroles.rbac.authorization.k8s.io is forbidden"
        if cmd[:4] == ["kubectl", "get", "configmap", "lens-deployment-bootstrap"]:
            return 0, json.dumps({"data": {"status": "completed", "eppAuthDelegator": "applied"}}), ""
        if cmd[:2] == ["kubectl", "apply"]:
            return 0, "applied", ""
        return 1, "", f"unexpected command: {cmd}"

    adapter2 = cm_module.SourceCompositionAdapter(
        runner_view_ns_then_403_rbac, "lens-deploy-", 30, output_root=tmp_path / "out2"
    )
    res2 = asyncio.run(
        adapter2.deploy(artifact, {"namespace": "lens-deploy-47", "provenance": {"cluster_server_id": "c1"}})
    )
    assert res2["namespace"] == "lens-deploy-47"

    # Case 3: create namespace returns AlreadyExists, get namespace returns 403, marker missing -> raises Orchestration administrator error
    async def runner_missing_marker(cmd):
        if cmd[:3] == ["kubectl", "create", "namespace"]:
            return 1, "", 'Error from server (AlreadyExists): namespaces "lens-deploy-47" already exists'
        if cmd[:3] == ["kubectl", "create", "--filename"]:
            return 1, "", 'Error from server (Forbidden): namespaces "lens-deploy-47" is forbidden'
        if cmd[:3] == ["kubectl", "get", "namespace"]:
            return 1, "", 'Error from server (Forbidden): namespaces "lens-deploy-47" is forbidden'
        if cmd[:4] == ["kubectl", "get", "configmap", "lens-deployment-bootstrap"]:
            return 0, "", ""
        return 1, "", "unexpected"

    adapter3 = cm_module.SourceCompositionAdapter(
        runner_missing_marker, "lens-deploy-", 30, output_root=tmp_path / "out3"
    )
    with pytest.raises(RuntimeError, match="Orchestration administrator"):
        asyncio.run(
            adapter3.deploy(artifact, {"namespace": "lens-deploy-47", "provenance": {"cluster_server_id": "c1"}})
        )

    # Case 4: a pool namespace is shared by every registration of the same
    # physical cluster, so a marker written by an older registration keeps
    # authorizing the 403 fallback.
    async def runner_mismatched_cluster_marker(cmd):
        if cmd[:3] == ["kubectl", "create", "namespace"]:
            return 1, "", 'Error from server (AlreadyExists): namespaces "lens-deploy-47" already exists'
        if cmd[:3] == ["kubectl", "create", "--filename"]:
            return 1, "", 'Error from server (Forbidden): namespaces "lens-deploy-47" is forbidden'
        if cmd[:3] == ["kubectl", "get", "namespace"]:
            return 1, "", 'Error from server (Forbidden): namespaces "lens-deploy-47" is forbidden'
        if cmd[:4] == ["kubectl", "get", "configmap", "lens-deployment-bootstrap"]:
            return (
                0,
                json.dumps(
                    {
                        "data": {
                            "status": "completed",
                            "eppAuthDelegator": "applied",
                            "clusterId": "foreign-cluster",
                            "namespace": "lens-deploy-47",
                        }
                    }
                ),
                "",
            )
        if cmd[:2] == ["kubectl", "apply"]:
            return 0, "applied", ""
        return 1, "", "unexpected"

    adapter4 = cm_module.SourceCompositionAdapter(
        runner_mismatched_cluster_marker, "lens-deploy-", 30, output_root=tmp_path / "out4"
    )
    res4 = asyncio.run(
        adapter4.deploy(artifact, {"namespace": "lens-deploy-47", "provenance": {"cluster_server_id": "c1"}})
    )
    assert res4["namespace"] == "lens-deploy-47"

    async def runner_mismatched_ns_marker(cmd):
        if cmd[:3] == ["kubectl", "create", "namespace"]:
            return 1, "", 'Error from server (Forbidden): namespaces "lens-deploy-47" is forbidden'
        if cmd[:3] == ["kubectl", "create", "--filename"]:
            return 1, "", 'Error from server (Forbidden): namespaces "lens-deploy-47" is forbidden'
        if cmd[:3] == ["kubectl", "get", "serviceaccounts"]:
            return 1, "", 'Error from server (Forbidden): serviceaccounts in namespace "lens-deploy-47" is forbidden'
        if cmd[:4] == ["kubectl", "get", "configmap", "lens-deployment-bootstrap"]:
            return (
                0,
                json.dumps(
                    {
                        "data": {
                            "status": "completed",
                            "eppAuthDelegator": "applied",
                            "clusterId": "c1",
                            "namespace": "lens-deploy-41",
                        }
                    }
                ),
                "",
            )
        return 1, "", "unexpected"

    adapter5 = cm_module.SourceCompositionAdapter(
        runner_mismatched_ns_marker, "lens-deploy-", 30, output_root=tmp_path / "out5"
    )
    with pytest.raises(RuntimeError, match="Orchestration administrator"):
        asyncio.run(
            adapter5.deploy(artifact, {"namespace": "lens-deploy-47", "provenance": {"cluster_server_id": "c1"}})
        )


def test_protected_namespaces_includes_cluster_storage_and_volume_namespaces(monkeypatch):
    from types import SimpleNamespace

    import pytest

    from llm_d_lens.cluster import registry as cluster_registry
    from llm_d_lens.deploy import capabilities as caps
    from llm_d_lens.storage import store as storage_store

    monkeypatch.setenv("LLM_D_BENCH_NAMESPACE_PREFIX", "llm-d-bench-")
    monkeypatch.setattr(cluster_registry, "get_cluster", lambda _cid: None)
    monkeypatch.setattr(cluster_registry, "cluster_kubeconfig_namespace", lambda _cid: None)

    fake_volumes = [
        SimpleNamespace(
            cluster_id="cluster-a",
            local_disk=SimpleNamespace(namespace="llm-d-bench-shared-cache"),
            nfs=None,
            dynamic_pvc=None,
        ),
        SimpleNamespace(
            cluster_id="cluster-b",
            local_disk=SimpleNamespace(namespace="llm-d-bench-other-cluster-cache"),
            nfs=None,
            dynamic_pvc=None,
        ),
    ]
    monkeypatch.setattr(storage_store, "default_store", lambda: SimpleNamespace(list=lambda: fake_volumes))

    for protected_ns in ("llm-d-bench-storage-cluster-a", "llm-d-bench-shared-cache"):
        with pytest.raises(caps.DeploymentCapabilityValidationError) as exc_info:
            caps.validate_deployment_namespace(protected_ns, cluster_id="cluster-a")
        assert exc_info.value.code == "protected_namespace"

    # Storage namespace on cluster-b does not block cluster-a
    assert "llm-d-bench-other-cluster-cache" not in caps._protected_namespaces("cluster-a")


def test_verify_prepared_bootstrap_marker_accepts_empty_and_matching_prepared_request(tmp_path):
    import asyncio
    import json

    from llm_d_lens.deploy import capabilities as caps
    from llm_d_lens.deploy.providers import configuration_manifest as cm_module

    expected = {"metadata": {"name": "lens-deploy-team", "labels": {"lens.io/prepared-request": "req-fresh"}}}

    def make_adapter(marker_data: dict, *, namespace_obj: dict | None = None):
        async def runner(cmd):
            if cmd[:3] == ["kubectl", "get", "namespace"]:
                if namespace_obj is None:
                    return 1, "", "Error from server (Forbidden): is forbidden"
                return 0, json.dumps(namespace_obj), ""
            if cmd[:4] == ["kubectl", "get", "configmap", "lens-deployment-bootstrap"]:
                return 0, json.dumps({"data": marker_data}), ""
            return 1, "", "unexpected"

        return cm_module.ConfigurationManifestAdapter(None, runner, "lens-deploy-", 30, output_root=tmp_path)

    # Admin bootstrapped BEFORE prepare(): ConfigMap has empty preparedRequest
    assert (
        asyncio.run(
            make_adapter(
                {
                    "status": "completed",
                    "clusterId": "cluster-a",
                    "namespace": "lens-deploy-team",
                    "preparedRequest": "",
                }
            )._verify_prepared_bootstrap_marker("lens-deploy-team", expected, cluster_id="cluster-a")
        )
        is True
    )
    # Absent preparedRequest key is also accepted
    assert (
        asyncio.run(
            make_adapter(
                {"status": "completed", "clusterId": "cluster-a", "namespace": "lens-deploy-team"}
            )._verify_prepared_bootstrap_marker("lens-deploy-team", expected, cluster_id="cluster-a")
        )
        is True
    )
    # Exact matching preparedRequest is accepted
    assert (
        asyncio.run(
            make_adapter(
                {
                    "status": "completed",
                    "clusterId": "cluster-a",
                    "namespace": "lens-deploy-team",
                    "preparedRequest": "req-fresh",
                }
            )._verify_prepared_bootstrap_marker("lens-deploy-team", expected, cluster_id="cluster-a")
        )
        is True
    )
    # Non-empty mismatched preparedRequest is rejected
    assert (
        asyncio.run(
            make_adapter(
                {
                    "status": "completed",
                    "clusterId": "cluster-a",
                    "namespace": "lens-deploy-team",
                    "preparedRequest": "req-stale",
                }
            )._verify_prepared_bootstrap_marker("lens-deploy-team", expected, cluster_id="cluster-a")
        )
        is False
    )
    # Mismatched clusterId is rejected
    assert (
        asyncio.run(
            make_adapter(
                {
                    "status": "completed",
                    "clusterId": "cluster-b",
                    "namespace": "lens-deploy-team",
                    "preparedRequest": "",
                }
            )._verify_prepared_bootstrap_marker("lens-deploy-team", expected, cluster_id="cluster-a")
        )
        is False
    )
    # _check_prepared_namespace accepts a pre-bootstrapped namespace without lens.io/prepared-request label
    pre_bootstrapped_artifact = cm_module.GuideDeploymentArtifact(
        guide_id="pd-disaggregation",
        artifact_hash="hash",
        deployment_contract={"preparedNamespace": expected},
    )
    asyncio.run(
        make_adapter(
            {"status": "completed", "clusterId": "cluster-a", "namespace": "lens-deploy-team", "preparedRequest": ""},
            namespace_obj={"metadata": {"name": "lens-deploy-team", "labels": {}}},
        )._check_prepared_namespace(
            {"namespace": "lens-deploy-team", "provenance": {"cluster_server_id": "cluster-a"}},
            pre_bootstrapped_artifact,
        )
    )

    # _check_prepared_namespace accepts prepared_plan_id match in marker & label (post-prepare bootstrap fallback)
    asyncio.run(
        make_adapter(
            {
                "status": "completed",
                "clusterId": "cluster-a",
                "namespace": "lens-deploy-team",
                "preparedRequest": "plan-99",
            },
            namespace_obj={"metadata": {"name": "lens-deploy-team", "labels": {"lens.io/prepared-request": "plan-99"}}},
        )._check_prepared_namespace(
            {
                "namespace": "lens-deploy-team",
                "provenance": {"cluster_server_id": "cluster-a", "_prepared_plan_id": "plan-99"},
            },
            pre_bootstrapped_artifact,
        )
    )

    # peek_verified_namespace reads without popping; prepared_plan_id takes precedence over agentic_run
    caps.clear_verified_namespaces()
    caps.record_verified_namespace(
        "cluster-a", "lens-deploy-40", owner_user_id="alice", agentic_deployment_run_id="run-1"
    )
    caps.record_verified_namespace("cluster-a", "lens-deploy-39", owner_user_id="alice", prepared_plan_id="plan-1")
    assert (
        caps.peek_verified_namespace(
            "cluster-a", owner_user_id="alice", agentic_deployment_run_id="run-1", prepared_plan_id="plan-1"
        )
        == "lens-deploy-39"
    )
    assert (
        caps.consume_verified_namespace("cluster-a", owner_user_id="alice", prepared_plan_id="plan-1")
        == "lens-deploy-39"
    )
    assert (
        caps.peek_verified_namespace("cluster-a", owner_user_id="alice", agentic_deployment_run_id="run-1")
        == "lens-deploy-40"
    )
    assert (
        caps.consume_verified_namespace("cluster-a", owner_user_id="alice", agentic_deployment_run_id="run-1")
        == "lens-deploy-40"
    )
    assert caps.peek_verified_namespace("cluster-a", owner_user_id="alice", agentic_deployment_run_id="run-1") is None


def test_generate_bootstrap_script_resolves_prepared_request_from_prepared_plan(monkeypatch):
    import asyncio
    from types import SimpleNamespace

    from llm_d_lens.db.dao.deployment_plan import DeploymentPlanDao
    from llm_d_lens.deploy import capabilities as caps
    from llm_d_lens.deploy.contracts import DeploymentPreparedPlan

    monkeypatch.setenv("LLM_D_BENCH_NAMESPACE_PREFIX", "lens-deploy-")
    plan = DeploymentPlanDao().create(
        DeploymentPreparedPlan(
            cluster_id="cluster-a",
            digest="sha256:test",
            payload={
                "artifacts": [
                    {
                        "context": {"namespace": "lens-deploy-43"},
                        "artifact": {
                            "deployment_contract": {
                                "preparedNamespace": {
                                    "metadata": {
                                        "name": "lens-deploy-43",
                                        "labels": {"lens.io/prepared-request": "req-case-uuid-1"},
                                    }
                                }
                            }
                        },
                    }
                ]
            },
            preflight={},
        )
    )

    async def fake_check(req, runner=None):
        return {
            "status": "admin_required",
            "sufficient": False,
            "clusterId": req.cluster_id,
            "namespace": req.namespace,
            "namespaceLabels": {},
            "identity": {
                "kind": "ServiceAccount",
                "name": "sa",
                "namespace": "lens",
                "subject": "system:serviceaccount:lens:sa",
            },
            "adminOperations": [{"id": "deploy.namespace"}],
            "eppServiceAccounts": [],
            "usesRouter": False,
            "usesLws": True,
            "usesStorage": False,
            "satelliteStorage": None,
            "warnings": [],
        }

    monkeypatch.setattr(caps, "check_deployment_permissions", fake_check)
    monkeypatch.setattr(caps, "_resolve_prepared_plan_request_id", caps._resolve_prepared_plan_request_id)
    script_payload = asyncio.run(
        caps.generate_deployment_bootstrap_script(
            caps.DeploymentPermissionCheckRequest(
                cluster_id="cluster-a",
                namespace="lens-deploy-43",
                prepared_plan_id=plan.id,
            ),
            runner=SimpleNamespace(),
        )
    )
    assert "PREPARED_REQUEST=req-case-uuid-1" in script_payload["script"]
    assert "lens.io/prepared-request: req-case-uuid-1" in script_payload["script"]

    # Another user must NOT resolve the victim plan's lens.io/prepared-request label
    other_user_script = asyncio.run(
        caps.generate_deployment_bootstrap_script(
            caps.DeploymentPermissionCheckRequest(
                cluster_id="cluster-a",
                namespace="lens-deploy-43",
                prepared_plan_id=plan.id,
            ),
            owner_user_id="attacker",
            runner=SimpleNamespace(),
        )
    )
    assert "req-case-uuid-1" not in other_user_script["script"]
    assert f"PREPARED_REQUEST={plan.id}" in other_user_script["script"]


def test_deployment_service_and_adapter_propagate_provenance_to_check_prepared_namespace(tmp_path):
    import asyncio
    import json
    from types import SimpleNamespace

    import pytest

    from llm_d_lens.deploy.contracts import (
        ConfigurationArtifact,
        DeploymentArtifact,
        DeploymentEndpoint,
        DeploymentExecution,
        DeploymentStatus,
        VersionedPayload,
    )
    from llm_d_lens.deploy.providers import configuration_manifest as cm_module
    from llm_d_lens.deploy.service import GuideAdapterDeploymentService

    manifest_file = tmp_path / "workload.yaml"
    manifest_file.write_text("apiVersion: v1\nkind: Service\nmetadata:\n  name: svc\n", encoding="utf-8")
    expected_ns = {"metadata": {"name": "lens-deploy-manual", "labels": {"lens.io/prepared-request": "req-1"}}}
    artifact = cm_module.GuideDeploymentArtifact(
        guide_id="source-composition",
        artifact_hash="hash-1",
        manifest_ref=str(manifest_file),
        deployment_contract={"readinessDeployments": [], "endpoint": {"port": 80}, "preparedNamespace": expected_ns},
    )

    async def runner(cmd):
        if cmd[:2] == ["kubectl", "apply"]:
            return 0, "applied", ""
        if cmd[:3] == ["kubectl", "get", "namespace"]:
            return 1, "", "Error from server (Forbidden): is forbidden"
        if cmd[:4] == ["kubectl", "get", "configmap", "lens-deployment-bootstrap"]:
            # Marker belongs to foreign-cluster -> must be rejected once provenance.cluster_server_id is propagated!
            return (
                0,
                json.dumps(
                    {
                        "data": {
                            "status": "completed",
                            "clusterId": "foreign-cluster",
                            "namespace": "lens-deploy-manual",
                            "preparedRequest": "",
                        }
                    }
                ),
                "",
            )
        return 1, "", "unexpected"

    adapter = cm_module.ConfigurationManifestAdapter(None, runner, "lens-deploy-", 30, output_root=tmp_path)
    provider_exec = asyncio.run(
        adapter.deploy(
            artifact,
            {
                "namespace": "lens-deploy-manual",
                "provenance": {"cluster_server_id": "cluster-a", "_prepared_plan_id": "plan-1"},
            },
            namespace_created=True,
        )
    )
    assert provider_exec["provenance"] == {"cluster_server_id": "cluster-a", "_prepared_plan_id": "plan-1"}
    with pytest.raises(ValueError, match="not owned by this prepared execution"):
        asyncio.run(adapter.cleanup(provider_exec, artifact))

    # Restored execution state in GuideAdapterDeploymentService also preserves execution.provenance
    svc = GuideAdapterDeploymentService(
        SimpleNamespace(get_adapter=lambda _ref: adapter), lambda _req: "lens-deploy-manual"
    )
    cfg_art = ConfigurationArtifact(
        schema_version="v1",
        kind="pd",
        provider_ref="pd-disaggregation",
        media_type="application/json",
        content="{}",
        checksum="sum",
    )
    restored_exec = DeploymentExecution(
        execution_id="exec-1",
        request_id="req-1",
        status=DeploymentStatus.READY,
        artifact=DeploymentArtifact(
            artifact_hash="hash-1",
            configuration_artifact_ids=[cfg_art.artifact_id],
            manifest_ref=str(manifest_file),
            rendered_payload=VersionedPayload(
                schema_version="v1",
                value={"deployment_contract": {"preparedNamespace": expected_ns}},
            ),
        ),
        namespace="lens-deploy-manual",
        endpoint=DeploymentEndpoint(url="http://svc.lens-deploy-manual.svc.cluster.local:8000"),
        configuration_artifacts=[cfg_art],
        provenance={"cluster_server_id": "cluster-a", "_prepared_plan_id": "plan-1"},
        diagnostics=VersionedPayload(schema_version="v1", value={}),
    )
    _adp, _art, restored_state = svc._restored_provider_state(restored_exec)
    assert restored_state["provenance"] == {"cluster_server_id": "cluster-a", "_prepared_plan_id": "plan-1"}
    with pytest.raises(ValueError, match="not owned by this prepared execution"):
        asyncio.run(adapter.cleanup(restored_state, artifact))


def test_multi_target_permission_check_validation_batching_and_error_payload(monkeypatch) -> None:
    import asyncio
    import json
    from types import SimpleNamespace

    import pytest

    from llm_d_lens.cluster import egress as cluster_egress
    from llm_d_lens.cluster import registry as cluster_registry
    from llm_d_lens.deploy import capabilities as caps
    from llm_d_lens.deploy import executions as deploy_executions
    from llm_d_lens.deploy.contracts import DeploymentStatus
    from llm_d_lens.infrastructure.process import CommandResult

    monkeypatch.setenv("LLM_D_BENCH_NAMESPACE_PREFIX", "lens-deploy-")
    monkeypatch.setattr(cluster_egress, "validate_stored_cluster_egress", lambda _cid: None)
    monkeypatch.setattr(cluster_registry, "get_cluster", lambda _cid: None)
    monkeypatch.setattr(cluster_registry, "cluster_kubeconfig_namespace", lambda _cid: None)
    monkeypatch.setattr(deploy_executions, "_store", SimpleNamespace(list_executions=lambda: []))

    # 1. Validation: duplicate key, empty key, duplicate namespace, protected namespace, active ownership
    with pytest.raises(caps.DeploymentCapabilityValidationError) as dup_key_err:
        asyncio.run(
            caps.check_deployment_permissions(
                caps.DeploymentPermissionCheckRequest(
                    cluster_id="cluster-a",
                    targets=[
                        caps.DeploymentPermissionTarget(key="setup-1:guide"),
                        caps.DeploymentPermissionTarget(key="setup-1:guide"),
                    ],
                ),
                runner=_FakeBootstrapRunner(),
            )
        )
    assert dup_key_err.value.code == "duplicate_target_key"
    assert dup_key_err.value.status_code == 422

    with pytest.raises(caps.DeploymentCapabilityValidationError) as empty_key_err:
        asyncio.run(
            caps.check_deployment_permissions(
                caps.DeploymentPermissionCheckRequest(
                    cluster_id="cluster-a",
                    targets=[caps.DeploymentPermissionTarget(key="   ")],
                ),
                runner=_FakeBootstrapRunner(),
            )
        )
    assert empty_key_err.value.status_code == 422

    with pytest.raises(caps.DeploymentCapabilityValidationError) as dup_ns_err:
        asyncio.run(
            caps.check_deployment_permissions(
                caps.DeploymentPermissionCheckRequest(
                    cluster_id="cluster-a",
                    targets=[
                        caps.DeploymentPermissionTarget(key="a", namespace="lens-deploy-48"),
                        caps.DeploymentPermissionTarget(key="b", namespace="lens-deploy-48"),
                    ],
                ),
                runner=_FakeBootstrapRunner(),
            )
        )
    assert dup_ns_err.value.code == "duplicate_namespace"
    assert dup_ns_err.value.status_code == 422

    with pytest.raises(caps.DeploymentCapabilityValidationError) as prot_err:
        asyncio.run(
            caps.check_deployment_permissions(
                caps.DeploymentPermissionCheckRequest(
                    cluster_id="cluster-a",
                    targets=[caps.DeploymentPermissionTarget(key="a", namespace="kube-system")],
                ),
                runner=_FakeBootstrapRunner(),
            )
        )
    assert prot_err.value.code == "protected_namespace"
    assert prot_err.value.status_code == 422

    # 2. A target without a namespace must claim one from the pool; a namespace an active execution uses is refused
    with pytest.raises(caps.DeploymentCapabilityValidationError) as missing_err:
        caps._resolve_target_namespace_for_entry(
            "cluster-a",
            caps.DeploymentPermissionTarget(key="setup-1:guide", provider_ref="optimized-baseline"),
        )
    assert missing_err.value.code == "namespace_required"
    base_ns = "lens-deploy-05"
    active_exec = SimpleNamespace(execution_id="exec-1", namespace=base_ns, status=DeploymentStatus.READY)
    monkeypatch.setattr(deploy_executions, "_store", SimpleNamespace(list_executions=lambda: [active_exec]))

    with pytest.raises(caps.DeploymentCapabilityValidationError) as busy_err:
        asyncio.run(
            caps.check_deployment_permissions(
                caps.DeploymentPermissionCheckRequest(
                    cluster_id="cluster-a",
                    targets=[caps.DeploymentPermissionTarget(key="setup-1:guide", namespace=base_ns)],
                ),
                runner=_FakeBootstrapRunner(),
            )
        )
    assert busy_err.value.code == "namespace_in_use"
    assert busy_err.value.status_code == 409

    monkeypatch.setattr(deploy_executions, "_store", SimpleNamespace(list_executions=lambda: []))

    # 3. 401 fails loudly without swallowing
    with pytest.raises(caps.DeploymentClusterAuthError):
        asyncio.run(
            caps.check_deployment_permissions(
                caps.DeploymentPermissionCheckRequest(
                    cluster_id="cluster-a",
                    targets=[
                        caps.DeploymentPermissionTarget(key="setup-1:guide", namespace="lens-deploy-37"),
                        caps.DeploymentPermissionTarget(key="setup-2:guide", namespace="lens-deploy-38"),
                    ],
                ),
                runner=_FakeBootstrapRunner(unauthorized=True),
            )
        )

    # 4. Batched SSAR + single identity detection: admin sufficient vs non-admin denied
    targets = [
        caps.DeploymentPermissionTarget(
            key="setup-1:guide",
            namespace="lens-deploy-34",
            provider_ref="optimized-baseline",
            uses_router=True,
        ),
        caps.DeploymentPermissionTarget(
            key="setup-1:baseline:direct-vllm",
            namespace="lens-deploy-30",
            provider_ref="baseline-vllm",
            uses_router=False,
        ),
    ]
    admin_runner = _FakeBootstrapRunner()
    admin_report = asyncio.run(
        caps.check_deployment_permissions(
            caps.DeploymentPermissionCheckRequest(cluster_id="cluster-a", targets=targets),
            runner=admin_runner,
        )
    )
    assert admin_report["sufficient"] is True
    assert admin_report["status"] == "sufficient"
    assert admin_report["namespace"] == "lens-deploy-34"
    assert admin_report["namespaces"] == ["lens-deploy-34", "lens-deploy-30"]
    assert admin_report["target_namespaces"] == {
        "setup-1:guide": "lens-deploy-34",
        "setup-1:baseline:direct-vllm": "lens-deploy-30",
    }
    assert len(admin_report["targets"]) == 2
    # Identity SelfSubjectReview ran only once across all targets
    ssr_calls = [call for call in admin_runner.calls if call[:4] == ["kubectl", "create", "-o", "json"]]
    # 1 SelfSubjectReview + batched SSAR chunks (total >50 keys -> 2 chunks)
    assert len(ssr_calls) >= 2

    non_admin_runner = _FakeBootstrapRunner(allowed_fn=lambda _attrs: False)
    denied_report = asyncio.run(
        caps.check_deployment_permissions(
            caps.DeploymentPermissionCheckRequest(cluster_id="cluster-a", targets=targets),
            runner=non_admin_runner,
        )
    )
    assert denied_report["sufficient"] is False
    assert denied_report["status"] == "admin_required"
    assert [t["sufficient"] for t in denied_report["targets"]] == [False, False]
    assert [op["id"] for op in denied_report["targets"][0]["adminOperations"]] == [
        "deploy.namespace",
        "deploy.rbac",
        "deploy.epp_auth_delegator",
    ]
    # direct-vllm baseline has uses_router=False so no EPP CRB op
    assert [op["id"] for op in denied_report["targets"][1]["adminOperations"]] == [
        "deploy.namespace",
        "deploy.rbac",
    ]
    assert "lens-deploy-34:deploy.epp_auth_delegator" in [op["id"] for op in denied_report["adminOperations"]]
    assert "lens-deploy-30:deploy.rbac" in [op["id"] for op in denied_report["adminOperations"]]

    err_payload = caps.DeploymentAdminSetupRequiredError(denied_report).to_response_payload()
    assert err_payload["code"] == "deployment_admin_setup_required"
    assert err_payload["namespace"] == "lens-deploy-34"
    assert err_payload["namespaces"] == ["lens-deploy-34", "lens-deploy-30"]
    assert err_payload["target_namespaces"] == {
        "setup-1:guide": "lens-deploy-34",
        "setup-1:baseline:direct-vllm": "lens-deploy-30",
    }
    assert len(err_payload["targets"]) == 2
    assert isinstance(json.dumps(err_payload), str)

    # Verify Role/lens-deployment-operator includes benchmark-required resources
    role_rules = caps._deployment_role_manifest("lens-deploy-34")["rules"]
    core_resources = set(next(rule["resources"] for rule in role_rules if rule["apiGroups"] == [""]))
    assert {"configmaps", "endpoints", "persistentvolumeclaims", "pods", "pods/exec", "pods/log", "services"}.issubset(
        core_resources
    )
    all_groups = {grp for rule in role_rules for grp in rule["apiGroups"]}
    assert {"apps", "batch", "monitoring.coreos.com"}.issubset(all_groups)

    # Suppress unused CommandResult lint if needed
    assert CommandResult is not None


def test_multi_target_bootstrap_script_and_verification_lifecycle(monkeypatch) -> None:
    import asyncio
    import json
    from types import SimpleNamespace

    from llm_d_lens.cluster import egress as cluster_egress
    from llm_d_lens.cluster import registry as cluster_registry
    from llm_d_lens.db.dao.deployment_plan import DeploymentPlanDao
    from llm_d_lens.deploy import capabilities as caps
    from llm_d_lens.deploy import executions as deploy_executions
    from llm_d_lens.deploy.contracts import DeploymentPreparedPlan
    from llm_d_lens.infrastructure.process import CommandResult

    monkeypatch.setenv("LLM_D_BENCH_NAMESPACE_PREFIX", "lens-deploy-")
    monkeypatch.setattr(cluster_egress, "validate_stored_cluster_egress", lambda _cid: None)
    monkeypatch.setattr(cluster_registry, "get_cluster", lambda _cid: None)
    monkeypatch.setattr(cluster_registry, "cluster_kubeconfig_namespace", lambda _cid: None)
    monkeypatch.setattr(deploy_executions, "_store", SimpleNamespace(list_executions=lambda: []))
    caps.clear_verified_namespaces()

    plan = DeploymentPlanDao().create(
        DeploymentPreparedPlan(
            cluster_id="cluster-a",
            digest="sha256:test",
            payload={
                "artifacts": [
                    {
                        "context": {"namespace": "lens-deploy-33"},
                        "artifact": {
                            "deployment_contract": {
                                "preparedNamespace": {
                                    "metadata": {
                                        "name": "lens-deploy-33",
                                        "labels": {"lens.io/prepared-request": "req-ds-1"},
                                    }
                                }
                            }
                        },
                    }
                ]
            },
            preflight={},
        )
    )

    class _MultiTargetRunner:
        def __init__(self) -> None:
            self.existing_ns: set[str] = set()
            self.sufficient_ns: set[str] = set()
            self.markers: dict[str, dict] = {}

        async def run(self, argv, *, input=None, timeout=15):  # noqa: A002
            if argv[:4] == ["kubectl", "create", "-o", "json"] and input:
                body = json.loads(input)
                if body.get("kind") == "SelfSubjectReview":
                    return CommandResult(
                        tuple(argv),
                        0,
                        json.dumps({"status": {"userInfo": {"username": "system:serviceaccount:lens-edit:lens-user"}}}),
                        "",
                    )
                if body.get("kind") == "List":
                    items = []
                    for item in body["items"]:
                        attrs = item["spec"]["resourceAttributes"]
                        ns = attrs.get("namespace") or ""
                        allowed = bool(ns and ns in self.sufficient_ns)
                        items.append({**item, "status": {"allowed": allowed}})
                    return CommandResult(tuple(argv), 0, json.dumps({"kind": "List", "items": items}), "")
            if argv[:3] == ["kubectl", "get", "namespace"]:
                ns = argv[3]
                if ns in self.existing_ns:
                    return CommandResult(tuple(argv), 0, json.dumps({"metadata": {"name": ns}}), "")
                return CommandResult(tuple(argv), 0, "", "")
            if argv[:3] == ["kubectl", "get", "clusterrolebindings"]:
                # The edit identity cannot list cluster-scoped RBAC; markers are
                # the fallback evidence for EPP coverage.
                return CommandResult(tuple(argv), 1, "", "forbidden")
            if argv[:4] == ["kubectl", "get", "configmap", caps.BOOTSTRAP_MARKER_NAME]:
                ns = argv[5]
                doc = self.markers.get(ns)
                if doc is None:
                    return CommandResult(tuple(argv), 0, "", "")
                return CommandResult(tuple(argv), 0, json.dumps(doc), "")
            return CommandResult(tuple(argv), 0, "", "")

    runner = _MultiTargetRunner()
    # Both targets share the same deployment_name to verify shared-name collision protection
    req = caps.DeploymentPermissionCheckRequest(
        cluster_id="cluster-a",
        targets=[
            caps.DeploymentPermissionTarget(
                key="setup-1:guide",
                namespace="lens-deploy-33",
                deployment_name="shared-model",
                provider_ref="pd-disaggregation",
                prepared_plan_id=plan.id,
                uses_lws=True,
                uses_router=True,
            ),
            caps.DeploymentPermissionTarget(
                key="setup-1:baseline:direct-vllm",
                namespace="lens-deploy-30",
                deployment_name="shared-model",
                provider_ref="baseline-vllm",
                uses_router=False,
            ),
        ],
    )

    remediation = asyncio.run(caps.generate_deployment_bootstrap_script(req, runner=runner))
    script = remediation["script"]
    assert remediation["filename"].startswith("lens-deploy-bootstrap-batch-")
    assert "# === Target 1/2: lens-deploy-33 ===" in script
    assert "# === Target 2/2: lens-deploy-30 ===" in script
    assert "lens.io/prepared-request: req-ds-1" in script
    assert "llm-d-prism-epp-auth-delegator-lens-deploy-33" in script
    assert "llm-d-prism-epp-auth-delegator-lens-deploy-30" not in script
    assert "HF_TOKEN" not in script
    assert "kind: Secret" not in script
    assert len(remediation["targets"]) == 2
    assert remediation["targets"][0]["alreadySufficient"] is False
    assert remediation["targets"][1]["alreadySufficient"] is False
    digest_1 = remediation["targets"][0]["bootstrapDigest"]
    digest_2 = remediation["targets"][1]["bootstrapDigest"]
    assert digest_1 and digest_2 and digest_1 != digest_2
    assert remediation["bootstrapDigest"] != digest_1

    # Partial sufficiency on remediation: target 1 already sufficient, target 2 pending
    runner.existing_ns.add("lens-deploy-33")
    runner.sufficient_ns.add("lens-deploy-33")
    runner.markers["lens-deploy-33"] = {
        "apiVersion": "v1",
        "kind": "ConfigMap",
        "metadata": {"name": caps.BOOTSTRAP_MARKER_NAME, "namespace": "lens-deploy-33"},
        "data": {
            "clusterId": "cluster-a",
            "namespace": "lens-deploy-33",
            "bootstrapDigest": digest_1,
            "eppAuthDelegator": "applied",
            "eppServiceAccounts": "pd-disaggregation-epp",
            "status": "completed",
        },
    }
    partial_remediation = asyncio.run(caps.generate_deployment_bootstrap_script(req, runner=runner))
    assert len(partial_remediation["targets"]) == 2
    assert partial_remediation["targets"][0]["alreadySufficient"] is True
    assert partial_remediation["targets"][0]["bootstrapDigest"] is None
    assert partial_remediation["targets"][1]["alreadySufficient"] is False
    assert partial_remediation["targets"][1]["bootstrapDigest"] == digest_2
    assert "lens-deploy-30" in partial_remediation["script"]
    assert "TARGET_NAMESPACE=lens-deploy-33" not in partial_remediation["script"]

    # Reset runner for pending -> partial -> stale -> verified lifecycle
    runner2 = _MultiTargetRunner()
    verify_req = caps.DeploymentBootstrapVerifyRequest(
        cluster_id="cluster-a",
        # Pass combined digest at top-level to verify per-target expected_digest is used, NOT combined digest!
        expected_digest=remediation["bootstrapDigest"],
        targets=[
            caps.DeploymentPermissionTarget(
                key="setup-1:guide",
                namespace="lens-deploy-33",
                deployment_name="shared-model",
                provider_ref="pd-disaggregation",
                prepared_plan_id=plan.id,
                uses_lws=True,
                uses_router=True,
                expected_digest=digest_1,
            ),
            caps.DeploymentPermissionTarget(
                key="setup-1:baseline:direct-vllm",
                namespace="lens-deploy-30",
                deployment_name="shared-model",
                uses_router=False,
                expected_digest=digest_2,
            ),
        ],
    )
    pending_res = asyncio.run(caps.verify_deployment_bootstrap(verify_req, owner_user_id="alice", runner=runner2))
    assert pending_res["verified"] is False
    assert pending_res["status"] == "pending"

    # Only target 1 bootstrapped -> partial
    runner2.existing_ns.add("lens-deploy-33")
    runner2.sufficient_ns.add("lens-deploy-33")
    runner2.markers["lens-deploy-33"] = runner.markers["lens-deploy-33"]
    partial_res = asyncio.run(caps.verify_deployment_bootstrap(verify_req, owner_user_id="alice", runner=runner2))
    assert partial_res["verified"] is False
    assert partial_res["status"] == "partial"
    assert partial_res["targets"][0]["verified"] is True
    assert partial_res["targets"][1]["verified"] is False

    # Target 2 has wrong digest -> stale
    runner2.existing_ns.add("lens-deploy-30")
    runner2.sufficient_ns.add("lens-deploy-30")
    runner2.markers["lens-deploy-30"] = {
        "apiVersion": "v1",
        "kind": "ConfigMap",
        "metadata": {"name": caps.BOOTSTRAP_MARKER_NAME, "namespace": "lens-deploy-30"},
        "data": {
            "clusterId": "cluster-a",
            "namespace": "lens-deploy-30",
            "bootstrapDigest": "f" * 64,
            "bootstrapContract": "1",
            "status": "completed",
        },
    }
    stale_res = asyncio.run(caps.verify_deployment_bootstrap(verify_req, owner_user_id="alice", runner=runner2))
    assert stale_res["verified"] is False
    assert stale_res["status"] == "stale"
    assert stale_res["marker"]["status"] == "stale"
    assert stale_res["marker"]["verified"] is False
    assert stale_res["targets"][1]["status"] == "stale"
    assert "contract 2" in stale_res["message"]
    assert "Re-run the pool bootstrap script for lens-deploy-30" in stale_res["message"]

    # Both match per-target digests -> verified; shared deployment_name NOT bound, prepared_plan_id IS bound
    caps.clear_verified_namespaces()
    runner2.markers["lens-deploy-30"]["data"]["bootstrapDigest"] = digest_2
    runner2.markers["lens-deploy-30"]["data"]["bootstrapContract"] = caps.BOOTSTRAP_CONTRACT_VERSION
    verified_res = asyncio.run(caps.verify_deployment_bootstrap(verify_req, owner_user_id="alice", runner=runner2))
    assert verified_res["verified"] is True
    assert verified_res["status"] == "verified"
    assert verified_res["target_namespaces"] == {
        "setup-1:guide": "lens-deploy-33",
        "setup-1:baseline:direct-vllm": "lens-deploy-30",
    }
    assert caps.consume_verified_namespace("cluster-a", owner_user_id="alice", deployment_name="shared-model") is None
    assert (
        caps.consume_verified_namespace("cluster-a", owner_user_id="alice", prepared_plan_id=plan.id)
        == "lens-deploy-33"
    )


def test_multi_target_bootstrap_script_includes_stale_marker_even_when_sufficient(monkeypatch) -> None:
    import asyncio
    import json
    from types import SimpleNamespace

    from llm_d_lens.cluster import egress as cluster_egress
    from llm_d_lens.cluster import registry as cluster_registry
    from llm_d_lens.deploy import capabilities as caps
    from llm_d_lens.deploy import executions as deploy_executions
    from llm_d_lens.infrastructure.process import CommandResult

    monkeypatch.setenv("LLM_D_BENCH_NAMESPACE_PREFIX", "lens-deploy-")
    monkeypatch.setattr(cluster_egress, "validate_stored_cluster_egress", lambda _cid: None)
    monkeypatch.setattr(cluster_registry, "get_cluster", lambda _cid: None)
    monkeypatch.setattr(cluster_registry, "cluster_kubeconfig_namespace", lambda _cid: None)
    monkeypatch.setattr(deploy_executions, "_store", SimpleNamespace(list_executions=lambda: []))

    class _StaleMarkerRunner:
        async def run(self, argv, *, input=None, timeout=15):  # noqa: A002
            if argv[:4] == ["kubectl", "create", "-o", "json"] and input:
                body = json.loads(input)
                if body.get("kind") == "SelfSubjectReview":
                    return CommandResult(
                        tuple(argv),
                        0,
                        json.dumps({"status": {"userInfo": {"username": "system:serviceaccount:lens-edit:lens-user"}}}),
                        "",
                    )
                if body.get("kind") == "List":
                    items = [{**item, "status": {"allowed": True}} for item in body["items"]]
                    return CommandResult(tuple(argv), 0, json.dumps({"kind": "List", "items": items}), "")
            if argv[:3] == ["kubectl", "get", "namespace"]:
                return CommandResult(tuple(argv), 0, json.dumps({"metadata": {"name": argv[3]}}), "")
            if argv[:4] == ["kubectl", "get", "configmap", caps.BOOTSTRAP_MARKER_NAME]:
                ns = argv[5]
                if ns == "lens-deploy-52":
                    doc = {
                        "apiVersion": "v1",
                        "kind": "ConfigMap",
                        "metadata": {"name": caps.BOOTSTRAP_MARKER_NAME, "namespace": ns},
                        "data": {"clusterId": "cluster-a", "namespace": ns, "status": "completed"},
                    }
                else:
                    # Stale marker copied from another namespace
                    doc = {
                        "apiVersion": "v1",
                        "kind": "ConfigMap",
                        "metadata": {"name": caps.BOOTSTRAP_MARKER_NAME, "namespace": ns},
                        "data": {"clusterId": "cluster-a", "namespace": "lens-deploy-07", "status": "completed"},
                    }
                return CommandResult(tuple(argv), 0, json.dumps(doc), "")
            return CommandResult(tuple(argv), 0, "", "")

    req = caps.DeploymentPermissionCheckRequest(
        cluster_id="cluster-a",
        targets=[
            caps.DeploymentPermissionTarget(
                key="setup-1:valid",
                namespace="lens-deploy-52",
                provider_ref="baseline-vllm",
                uses_router=False,
            ),
            caps.DeploymentPermissionTarget(
                key="setup-1:stale",
                namespace="lens-deploy-49",
                provider_ref="baseline-vllm",
                uses_router=False,
            ),
        ],
    )

    remediation = asyncio.run(caps.generate_deployment_bootstrap_script(req, runner=_StaleMarkerRunner()))
    assert len(remediation["targets"]) == 2
    valid_target, stale_target = remediation["targets"]
    assert valid_target["alreadySufficient"] is True
    assert valid_target["bootstrapDigest"] is None
    assert stale_target["alreadySufficient"] is False
    assert isinstance(stale_target["bootstrapDigest"], str) and len(stale_target["bootstrapDigest"]) == 64
    assert stale_target["marker"]["bootstrapDigest"] == stale_target["bootstrapDigest"]
    assert "TARGET_NAMESPACE=lens-deploy-49" in remediation["script"]
    assert "TARGET_NAMESPACE=lens-deploy-52" not in remediation["script"]


def test_epp_auth_delegator_namespace_group_bootstrap_digest_compat_and_hints(monkeypatch) -> None:
    import asyncio
    import hashlib
    import json
    from types import SimpleNamespace

    from llm_d_lens.cluster import egress as cluster_egress
    from llm_d_lens.cluster import registry as cluster_registry
    from llm_d_lens.deploy import capabilities as caps
    from llm_d_lens.deploy import executions as deploy_executions
    from llm_d_lens.infrastructure.process import CommandResult

    monkeypatch.setenv("LLM_D_BENCH_NAMESPACE_PREFIX", "lens-deploy-")
    monkeypatch.setattr(cluster_egress, "validate_stored_cluster_egress", lambda _cid: None)
    monkeypatch.setattr(cluster_registry, "get_cluster", lambda _cid: None)
    monkeypatch.setattr(cluster_registry, "cluster_kubeconfig_namespace", lambda _cid: None)
    monkeypatch.setattr(deploy_executions, "_store", SimpleNamespace(list_executions=lambda: []))

    # 1. _epp_auth_delegator_crb_manifest keeps explicit ServiceAccounts AND appends namespace SA Group
    crb_with_sa = caps._epp_auth_delegator_crb_manifest("lens-deploy-36", ["custom-epp"])
    assert crb_with_sa["subjects"] == [
        {"kind": "ServiceAccount", "name": "custom-epp", "namespace": "lens-deploy-36"},
        {
            "kind": "Group",
            "apiGroup": "rbac.authorization.k8s.io",
            "name": "system:serviceaccounts:lens-deploy-36",
        },
    ]
    crb_empty_sa = caps._epp_auth_delegator_crb_manifest("lens-deploy-36", ())
    assert crb_empty_sa["subjects"] == [
        {
            "kind": "Group",
            "apiGroup": "rbac.authorization.k8s.io",
            "name": "system:serviceaccounts:lens-deploy-36",
        }
    ]

    # 2. _deployment_role_manifest permits coordination.k8s.io (for HA leader-election leases)
    role_manifest = caps._deployment_role_manifest("lens-deploy-36")
    assert any("coordination.k8s.io" in rule.get("apiGroups", []) for rule in role_manifest["rules"])

    # 3. _parse_manifest_hints treats InferenceObjective as uses_router=True
    hints = caps._parse_manifest_hints(
        "apiVersion: llm-d.ai/v1alpha1\nkind: InferenceObjective\nmetadata:\n  name: obj-1\n"
    )
    assert hints["uses_router"] is True

    # 4. bootstrapDigest stays identical to pre-t121 canonical payload even with eppSubjectScope
    identity = {"kind": "User", "name": "alice", "subject": "alice", "overrideRequired": False}
    expected_canonical = {
        "clusterId": "cluster-a",
        "namespace": "lens-deploy-36",
        "namespaceLabels": {},
        "subject": "alice",
        "eppServiceAccounts": ["optimized-baseline-epp"],
        "usesRouter": True,
        "usesLws": False,
        "usesStorage": False,
        "satelliteVolumeId": None,
        "preparedRequest": "",
    }
    expected_digest = hashlib.sha256(
        json.dumps(expected_canonical, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    rendered_router = caps.render_deployment_bootstrap_script(
        cluster_id="cluster-a",
        namespace="lens-deploy-36",
        identity=identity,
        epp_service_accounts=["optimized-baseline-epp"],
        uses_router=True,
    )
    assert rendered_router["bootstrapDigest"] == expected_digest
    assert "EPP_AUTH_DELEGATOR=applied" in rendered_router["script"]
    assert "EPP_SUBJECT_SCOPE=namespace_serviceaccounts" in rendered_router["script"]
    assert '--from-literal="eppSubjectScope=$EPP_SUBJECT_SCOPE"' in rendered_router["script"]
    assert "name: system:serviceaccounts:lens-deploy-36" in rendered_router["script"]

    # uses_router=True with empty epp_service_accounts still emits eppYaml and namespace_serviceaccounts scope
    rendered_empty_sa = caps.render_deployment_bootstrap_script(
        cluster_id="cluster-a",
        namespace="lens-deploy-36",
        identity=identity,
        epp_service_accounts=(),
        uses_router=True,
    )
    assert "EPP_AUTH_DELEGATOR=applied" in rendered_empty_sa["script"]
    assert "EPP_SUBJECT_SCOPE=namespace_serviceaccounts" in rendered_empty_sa["script"]
    assert "<<'LENS_EPP_EOF'" in rendered_empty_sa["script"]

    rendered_non_router = caps.render_deployment_bootstrap_script(
        cluster_id="cluster-a",
        namespace="lens-deploy-36",
        identity=identity,
        uses_router=False,
    )
    assert "EPP_AUTH_DELEGATOR=not_required" in rendered_non_router["script"]
    assert "EPP_SUBJECT_SCOPE=none" in rendered_non_router["script"]

    # 5. read_bootstrap_marker parses eppSubjectScope and allows empty cluster_id fallback
    class _ScopeMarkerRunner:
        def __init__(self, marker_data):
            self.marker_data = marker_data

        async def run(self, argv, *, input=None, timeout=15):  # noqa: A002
            return CommandResult(tuple(argv), 0, json.dumps({"data": self.marker_data}), "")

    scope_data = {
        "status": "completed",
        "clusterId": "cluster-a",
        "namespace": "lens-deploy-36",
        "eppAuthDelegator": "applied",
        "eppSubjectScope": "namespace_serviceaccounts",
        "eppServiceAccounts": "optimized-baseline-epp",
    }
    parsed = asyncio.run(caps.read_bootstrap_marker("", "lens-deploy-36", runner=_ScopeMarkerRunner(scope_data)))
    assert parsed["present"] is True
    assert parsed["eppSubjectScope"] == "namespace_serviceaccounts"

    # Pool namespaces are shared by every registration of the same cluster: another cluster id is not stale
    shared = asyncio.run(
        caps.read_bootstrap_marker("cluster-b", "lens-deploy-36", runner=_ScopeMarkerRunner(scope_data))
    )
    assert shared["present"] is True
    mismatch = asyncio.run(
        caps.read_bootstrap_marker(
            "cluster-a", "lens-deploy-36", runner=_ScopeMarkerRunner({**scope_data, "namespace": "lens-deploy-07"})
        )
    )
    assert mismatch["present"] is False
    assert mismatch["status"] == "stale"

    # 6. _ssar_operation_specs: with no readable ClusterRoleBindings the marker's
    #    namespace_serviceaccounts scope proves EPP coverage even when the
    #    deployment's own SA is not listed (edit identities cannot read CRBs).
    ns_wide_ops = caps._ssar_operation_specs(
        namespace="lens-deploy-36",
        uses_storage=False,
        uses_router=True,
        uses_lws=False,
        namespace_exists=True,
        marker={
            "present": True,
            "eppAuthDelegator": "applied",
            "eppSubjectScope": "namespace_serviceaccounts",
            "eppServiceAccounts": ["optimized-baseline-epp"],
        },
        epp_service_accounts=["very-long-truncated-release-name-epp"],
        satellite_storage=None,
    )
    epp_op = next(op for op in ns_wide_ops if op["id"] == "deploy.epp_auth_delegator")
    assert epp_op["required"] is False
    # The namespace pool claim Lease is part of complete deployment access (the Role grants coordination.k8s.io)
    rbac_op = next(op for op in ns_wide_ops if op["id"] == "deploy.rbac")
    assert {key[0] for key in rbac_op["keys"] if key[2] == "leases"} == {"get", "create", "update", "patch", "delete"}

    legacy_match_ops = caps._ssar_operation_specs(
        namespace="lens-deploy-36",
        uses_storage=False,
        uses_router=True,
        uses_lws=False,
        namespace_exists=True,
        marker={
            "present": True,
            "eppAuthDelegator": "applied",
            "eppServiceAccounts": ["optimized-baseline-epp"],
        },
        epp_service_accounts=["optimized-baseline-epp"],
        satellite_storage=None,
    )
    assert next(op for op in legacy_match_ops if op["id"] == "deploy.epp_auth_delegator")["required"] is False

    legacy_mismatch_ops = caps._ssar_operation_specs(
        namespace="lens-deploy-36",
        uses_storage=False,
        uses_router=True,
        uses_lws=False,
        namespace_exists=True,
        marker={
            "present": True,
            "eppAuthDelegator": "applied",
            "eppServiceAccounts": ["optimized-baseline-epp"],
        },
        epp_service_accounts=["other-epp"],
        satellite_storage=None,
    )
    assert next(op for op in legacy_mismatch_ops if op["id"] == "deploy.epp_auth_delegator")["required"] is True


def test_stale_pool_marker_with_matching_subject_and_covering_binding_is_valid() -> None:
    from llm_d_lens.deploy import capabilities as caps
    from llm_d_lens.deploy.providers.configuration_manifest import ConfigurationManifestAdapter

    marker = {
        "present": True,
        "status": "completed",
        "clusterId": "older-registration",
        "namespace": "lens-deploy-01",
        "eppAuthDelegator": "applied",
        "eppSubjectScope": "namespace_serviceaccounts",
        "eppServiceAccounts": ["optimized-baseline-epp"],
        "subjectKind": "ServiceAccount",
        "subjectName": "system:serviceaccount:lens-edit:lens-edit",
    }
    coverage = {"lens-deploy-01": {"optimized-baseline-epp"}}

    specs = caps._ssar_operation_specs(
        namespace="lens-deploy-01",
        uses_storage=False,
        uses_router=True,
        uses_lws=False,
        namespace_exists=True,
        marker=marker,
        epp_service_accounts=["optimized-baseline-epp"],
        satellite_storage=None,
        epp_coverage=coverage,
    )
    assert next(op for op in specs if op["id"] == "deploy.epp_auth_delegator")["required"] is False

    # The same rule authorizes the deploy-time 403 fallback for a pool namespace.
    assert (
        ConfigurationManifestAdapter._marker_matches_target(
            marker, namespace="lens-deploy-01", cluster_id="current-registration"
        )
        is True
    )
    # A non-pool namespace still rejects a foreign cluster id.
    assert (
        ConfigurationManifestAdapter._marker_matches_target(
            {**marker, "namespace": "lens-deploy-team"},
            namespace="lens-deploy-team",
            cluster_id="current-registration",
        )
        is False
    )
    # A marker written for another identity does not authorize this one.
    assert (
        caps.bootstrap_marker_authorizes(
            marker,
            namespace="lens-deploy-01",
            cluster_id="current-registration",
            subject="system:serviceaccount:lens-edit:other",
        )
        is False
    )


def test_marker_epp_coverage_is_identity_independent_but_requester_rbac_keeps_the_subject_gate() -> None:
    from llm_d_lens.deploy import capabilities as caps

    marker = {
        "present": True,
        "status": "completed",
        "clusterId": "older-registration",
        "namespace": "lens-deploy-01",
        "eppAuthDelegator": "applied",
        "eppSubjectScope": "namespace_serviceaccounts",
        "eppServiceAccounts": ["optimized-baseline-epp"],
        "subjectKind": "ServiceAccount",
        "subjectName": "system:serviceaccount:lens-edit:lens-edit",
    }
    current_subject = "system:serviceaccount:lens-edit:new-sa"

    def epp_required(marker_data: dict, accounts: list[str]) -> bool:
        specs = caps._ssar_operation_specs(
            namespace="lens-deploy-01",
            uses_storage=False,
            uses_router=True,
            uses_lws=False,
            namespace_exists=True,
            marker=marker_data,
            epp_service_accounts=accounts,
            satellite_storage=None,
            # None mirrors a 403 on ClusterRoleBindings listing.
            epp_coverage=None,
        )
        return next(op for op in specs if op["id"] == "deploy.epp_auth_delegator")["required"]

    # The old identity wrote the marker; the EPP grant is still a namespace fact.
    assert epp_required(marker, ["optimized-baseline-epp"]) is False
    # An unlisted SA is only covered by namespace_serviceaccounts; a narrow
    # marker must not claim it.
    assert epp_required({**marker, "eppSubjectScope": "explicit"}, ["other-epp"]) is True
    # No applied delegator means the EPP grant is still required.
    assert epp_required({**marker, "eppAuthDelegator": "not_applied"}, ["optimized-baseline-epp"]) is True
    # The requester's own RBAC proof still rejects a different subject.
    assert (
        caps.bootstrap_marker_authorizes(
            marker,
            namespace="lens-deploy-01",
            cluster_id="current-registration",
            subject=current_subject,
        )
        is False
    )


def test_live_narrowed_epp_coverage_requires_admin_op() -> None:
    """Readable CRBs override an over-claimed namespace_serviceaccounts marker."""
    from llm_d_lens.deploy import capabilities as caps

    specs = caps._ssar_operation_specs(
        namespace="lens-deploy-01",
        uses_storage=False,
        uses_router=True,
        uses_lws=False,
        namespace_exists=True,
        marker={
            "present": True,
            "status": "completed",
            "clusterId": "older-registration",
            "namespace": "lens-deploy-01",
            "eppAuthDelegator": "applied",
            "eppSubjectScope": "namespace_serviceaccounts",
            "eppServiceAccounts": ["other-epp"],
        },
        epp_service_accounts=["optimized-baseline-epp"],
        satellite_storage=None,
        epp_coverage={"lens-deploy-01": {"other-epp"}},
    )
    assert next(op for op in specs if op["id"] == "deploy.epp_auth_delegator")["required"] is True


def test_reconcile_pool_labels_applies_removes_stale_and_honors_permissions(monkeypatch) -> None:
    import asyncio
    import json

    import pytest

    from llm_d_lens.deploy import capabilities as caps
    from llm_d_lens.infrastructure.process import CommandResult

    class _LabelRunner:
        def __init__(self, marker=None):
            self.marker = marker
            self.calls = []
            self.namespace_patch = None
            self.marker_payload = None

        async def run(self, argv, *, input=None, timeout=10):  # noqa: A002
            self.calls.append(list(argv))
            if argv[:4] == ["kubectl", "get", "configmap", "lens-deployment-bootstrap"]:
                payload = ""
                if self.marker is not None:
                    payload = json.dumps({"data": {"managedNamespaceLabels": json.dumps(self.marker)}})
                return CommandResult(tuple(argv), 0, payload, "")
            if argv[1:3] == ["patch", "namespace"]:
                self.namespace_patch = json.loads(argv[argv.index("-p") + 1])
                return CommandResult(tuple(argv), 0, "patched", "")
            if argv[1:3] == ["patch", "configmap"]:
                self.marker_payload = json.loads(argv[argv.index("-p") + 1])["data"]["managedNamespaceLabels"]
                return CommandResult(tuple(argv), 0, "", "")
            if argv[1:3] == ["create", "configmap"]:
                self.marker_payload = argv[-1].split("managedNamespaceLabels=", 1)[1]
                return CommandResult(tuple(argv), 0, "", "")
            raise AssertionError(argv)

    async def allow(keys, *, runner):
        return dict.fromkeys(keys, True)

    async def deny(keys, *, runner):
        return dict.fromkeys(keys, False)

    monkeypatch.setattr(caps, "_run_ssar_checks", allow)
    runner = _LabelRunner(marker={"stale": "1", "shared": "old"})
    asyncio.run(caps.reconcile_pool_labels(runner, "lens-deploy-01", {"shared": "new", "team": "ai"}))
    assert runner.namespace_patch == {"metadata": {"labels": {"stale": None, "shared": "new", "team": "ai"}}}
    assert runner.marker_payload == json.dumps({"shared": "new", "team": "ai"}, sort_keys=True)

    # No difference: no SSAR, no namespace patch and no marker write.
    equal = _LabelRunner(marker={"team": "ai"})
    asyncio.run(caps.reconcile_pool_labels(equal, "lens-deploy-01", {"team": "ai"}))
    assert equal.namespace_patch is None
    assert equal.marker_payload is None
    assert len(equal.calls) == 1

    # Missing permission surfaces the administrator operation instead of silently succeeding.
    denied = _LabelRunner(marker={"stale": "1"})
    monkeypatch.setattr(caps, "_run_ssar_checks", deny)
    with pytest.raises(caps.DeploymentCapabilityUnavailableError, match="Orchestration administrator"):
        asyncio.run(caps.reconcile_pool_labels(denied, "lens-deploy-01", {"team": "ai"}))
    assert denied.namespace_patch is None

    # A missing marker is created with the managed set.
    monkeypatch.setattr(caps, "_run_ssar_checks", allow)
    created = _LabelRunner(marker=None)
    asyncio.run(caps.reconcile_pool_labels(created, "lens-deploy-01", {"team": "ai"}))
    assert created.namespace_patch == {"metadata": {"labels": {"team": "ai"}}}
    assert created.marker_payload == json.dumps({"team": "ai"}, sort_keys=True)


def test_deployment_bootstrap_script_resets_a_released_satellite_pv() -> None:
    import subprocess

    from llm_d_lens.deploy import capabilities as caps
    from llm_d_lens.storage.contracts import NfsSpec, StorageVolume, StorageVolumeKind, StorageVolumeStatus
    from llm_d_lens.storage.service import _satellite_pv_manifest, _satellite_pvc_manifest

    namespace = "lens-deploy-01"
    volume = StorageVolume(
        id="storage-cache1",
        clusterId="cluster-a",
        name="cache",
        kind=StorageVolumeKind.NFS,
        status=StorageVolumeStatus.READY,
        capacity="50Gi",
        readOnly=False,
        nfs=NfsSpec(server="nfs.example.test", path="/exports/models", namespace="lens-system-a"),
        pvcName="prism-storage-storage-cache1",
    )
    satellite = {
        "volumeId": volume.id,
        "pvName": _satellite_pv_manifest(volume, namespace=namespace)["metadata"]["name"],
        "pvcName": "prism-storage-storage-cache1",
        "pvcBound": False,
        "pvNeedsReset": True,
        "pvSpecMatches": True,
        "pvManifest": _satellite_pv_manifest(volume, namespace=namespace),
        "pvcManifest": _satellite_pvc_manifest(volume, namespace=namespace),
    }
    rendered = caps.render_deployment_bootstrap_script(
        cluster_id="cluster-a",
        namespace=namespace,
        identity={"kind": "User", "name": "alice", "subject": "alice", "overrideRequired": False},
        satellite_storage=satellite,
        admin_operations=("deploy.satellite_storage",),
        namespace_exists=True,
    )
    script = rendered["script"]

    assert 'PV_EXISTS="$(kubectl get pv "$PV_NAME" --ignore-not-found=true -o name)"' in script
    assert (
        'OWNER="$(kubectl get pv "$PV_NAME" -o jsonpath=\'{.metadata.labels.prism\\.ai/storage-volume-id}\')"' in script
    )
    assert "ACCEPTED_STORAGE_VOLUME_IDS=" in script
    assert (
        'for accepted in $ACCEPTED_STORAGE_VOLUME_IDS; do [ "$OWNER" = "$accepted" ] && OWNER_ACCEPTED=true; done'
        in script
    )
    assert 'if [ "$OWNER_ACCEPTED" != true ]; then' in script
    assert 'CLAIM_UID="$(kubectl get pv "$PV_NAME" -o jsonpath=\'{.spec.claimRef.uid}\')"' in script
    assert 'kubectl patch pv "$PV_NAME" --type=merge -p \'{"spec":{"claimRef":null}}\'' in script
    assert 'PVC_OWNER="$(kubectl get pvc "$PVC_NAME" --namespace "$TARGET_NAMESPACE"' in script
    assert 'if [ "$PVC_ACCEPTED" != true ]; then' in script
    assert "Refusing to delete PersistentVolumeClaim $PVC_NAME" in script
    assert script.index("kubectl patch pv") < script.index("kubectl apply -f - <<'LENS_STORAGE")
    syntax = subprocess.run(["bash", "-n"], input=script, text=True, capture_output=True, check=False)
    assert syntax.returncode == 0, syntax.stderr


def test_verify_reports_the_released_satellite_pv_reason() -> None:
    from llm_d_lens.deploy import capabilities as caps

    report = {
        "namespace": "lens-deploy-01",
        "sufficient": True,
        "marker": {"present": True, "status": "complete", "verified": True},
        "satelliteStorage": {
            "volumeId": "storage-cache1",
            "pvcName": "prism-storage-storage-cache1",
            "pvcBound": False,
            "pvPhase": "Released",
            "pvNeedsReset": True,
            "reason": (
                "Satellite PersistentVolume prism-storage-storage-cache1-mnt-lens-deploy-01 is Released "
                "and its claimRef UID old-uid does not match the live PVC UID new-uid; it must be reset "
                "before the PVC can bind."
            ),
        },
    }

    verified, status, _marker, warnings = caps._evaluate_bootstrap_target_verification(
        report,
        expected_digest=None,
    )

    assert verified is False
    assert status == "pending"
    assert any("claimRef UID" in warning and "Re-run" in warning for warning in warnings)


def test_resolve_satellite_storage_reports_a_released_pv_as_needing_reset() -> None:
    import asyncio
    import json

    from llm_d_lens.deploy import capabilities as caps
    from llm_d_lens.storage.contracts import (
        LocalDiskSpec,
        StorageVolume,
        StorageVolumeKind,
        StorageVolumeStatus,
    )
    from llm_d_lens.storage.service import _satellite_pv_manifest, _satellite_pvc_manifest
    from llm_d_lens.storage.store import default_store

    namespace = "lens-deploy-01"
    volume = StorageVolume(
        id="storage-reuse1",
        clusterId="cluster-a",
        name="cache",
        kind=StorageVolumeKind.LOCAL_DISK,
        status=StorageVolumeStatus.READY,
        capacity="50Gi",
        readOnly=False,
        localDisk=LocalDiskSpec(hostPath="/data/models", namespace="lens-system-a"),
        pvcName="prism-storage-storage-reuse1",
    )
    default_store().create(volume)
    desired_pv = _satellite_pv_manifest(volume, namespace=namespace)
    desired_pvc = _satellite_pvc_manifest(volume, namespace=namespace)
    released = {
        **desired_pv,
        "spec": {
            **desired_pv["spec"],
            "claimRef": {"namespace": namespace, "name": desired_pvc["metadata"]["name"], "uid": "old-uid"},
        },
        "status": {"phase": "Released"},
    }
    pending = {
        **desired_pvc,
        "metadata": {**desired_pvc["metadata"], "uid": "new-uid"},
        "status": {"phase": "Pending"},
    }

    class Runner:
        async def run(self, argv, **_kwargs):
            from llm_d_lens.infrastructure.process import CommandResult

            joined = " ".join(str(arg) for arg in argv)
            if argv[:2] == ["kubectl", "get"] and argv[2] == "pv":
                return CommandResult(tuple(argv), 0, json.dumps(released), "")
            if argv[:2] == ["kubectl", "get"] and argv[2] == "pvc":
                return CommandResult(tuple(argv), 0, json.dumps(pending), "")
            raise AssertionError(joined)

    status = asyncio.run(
        caps._resolve_satellite_storage(
            "cluster-a",
            volume.id,
            namespace,
            runner=Runner(),
        )
    )

    assert status is not None
    assert status["pvcBound"] is False
    assert status["pvPhase"] == "Released"
    assert status["pvNeedsReset"] is True
    assert "Released" in status["reason"]
    # The deploy bootstrap recovery accepts the current id and adopted aliases.
    assert volume.id in status["acceptedOwnerIds"]


def test_bound_satellite_pvc_is_ready_despite_an_unreadable_pv() -> None:
    import asyncio
    import json

    from llm_d_lens.deploy import capabilities as caps
    from llm_d_lens.infrastructure.process import CommandResult
    from llm_d_lens.storage.contracts import (
        LocalDiskSpec,
        StorageVolume,
        StorageVolumeKind,
        StorageVolumeStatus,
    )
    from llm_d_lens.storage.service import _satellite_pv_manifest, _satellite_pvc_manifest
    from llm_d_lens.storage.store import default_store

    namespace = "lens-deploy-01"
    volume = StorageVolume(
        id="storage-bound1",
        clusterId="cluster-a",
        name="cache",
        kind=StorageVolumeKind.LOCAL_DISK,
        status=StorageVolumeStatus.READY,
        capacity="50Gi",
        readOnly=False,
        localDisk=LocalDiskSpec(hostPath="/data/models", namespace="lens-system-a"),
        pvcName="prism-storage-storage-bound1",
    )
    default_store().create(volume)
    bound_pvc = {
        **_satellite_pvc_manifest(volume, namespace=namespace),
        "status": {"phase": "Bound"},
    }

    class Runner:
        async def run(self, argv, **_kwargs):
            if argv[:2] == ["kubectl", "get"] and argv[2] == "pv":
                return CommandResult(
                    tuple(argv), 1, "", "Error from server (Forbidden): persistentvolumes is forbidden"
                )
            if argv[:2] == ["kubectl", "get"] and argv[2] == "pvc":
                return CommandResult(tuple(argv), 0, json.dumps(bound_pvc), "")
            raise AssertionError(" ".join(str(arg) for arg in argv))

    status = asyncio.run(caps._resolve_satellite_storage("cluster-a", volume.id, namespace, runner=Runner()))

    assert status is not None
    assert status["pvcBound"] is True
    # A Bound PVC implies its PV exists; the edit identity need not read the
    # cluster-scoped PV for readiness.
    assert status["pvExists"] is True
    assert status["reason"] is None

    # A pre-created Bound satellite therefore generates no administrator
    # storage operation: the pool namespace Role only needs PVC get.
    specs = caps._ssar_operation_specs(
        namespace=namespace,
        uses_storage=True,
        uses_router=False,
        uses_lws=False,
        namespace_exists=True,
        marker={"present": True, "status": "complete", "verified": True},
        epp_service_accounts=(),
        satellite_storage=status,
        epp_bound=True,
    )
    satellite_spec = next(spec for spec in specs if spec["id"] == "deploy.satellite_storage")
    assert satellite_spec["required"] is False
    assert satellite_spec["keys"] == []

    verified, verification_status, _marker, warnings = caps._evaluate_bootstrap_target_verification(
        {
            "namespace": namespace,
            "sufficient": True,
            "marker": {"present": True, "status": "completed", "verified": True},
            "satelliteStorage": status,
        },
        expected_digest=None,
    )
    assert verified is True
    assert verification_status == "verified"
    assert warnings == []
    assert (
        status["pvManifest"]["metadata"]["name"]
        == _satellite_pv_manifest(volume, namespace=namespace)["metadata"]["name"]
    )


def test_verify_waits_for_a_just_created_satellite_pvc_to_bind(monkeypatch) -> None:
    import asyncio
    import json

    from llm_d_lens.deploy import capabilities as caps
    from llm_d_lens.infrastructure.process import CommandResult
    from llm_d_lens.storage.contracts import (
        LocalDiskSpec,
        StorageVolume,
        StorageVolumeKind,
        StorageVolumeStatus,
    )
    from llm_d_lens.storage.service import _satellite_pvc_manifest
    from llm_d_lens.storage.store import default_store

    namespace = "lens-deploy-01"
    volume = StorageVolume(
        id="storage-binding1",
        clusterId="cluster-a",
        name="cache",
        kind=StorageVolumeKind.LOCAL_DISK,
        status=StorageVolumeStatus.READY,
        capacity="50Gi",
        readOnly=False,
        localDisk=LocalDiskSpec(hostPath="/data/models", namespace="lens-system-a"),
        pvcName="prism-storage-storage-binding1",
    )
    default_store().create(volume)
    pending_pvc = {
        **_satellite_pvc_manifest(volume, namespace=namespace),
        "status": {"phase": "Pending"},
    }
    bound_pvc = {
        **_satellite_pvc_manifest(volume, namespace=namespace),
        "status": {"phase": "Bound"},
    }

    class Runner:
        def __init__(self) -> None:
            self.pvc_reads = 0

        async def run(self, argv, **_kwargs):
            if argv[:2] == ["kubectl", "get"] and argv[2] == "pv":
                return CommandResult(
                    tuple(argv), 1, "", "Error from server (Forbidden): persistentvolumes is forbidden"
                )
            if argv[:2] == ["kubectl", "get"] and argv[2] == "pvc":
                self.pvc_reads += 1
                payload = bound_pvc if self.pvc_reads > 1 else pending_pvc
                return CommandResult(tuple(argv), 0, json.dumps(payload), "")
            raise AssertionError(" ".join(str(arg) for arg in argv))

    runner = Runner()
    monkeypatch.setattr(caps, "SATELLITE_BIND_POLL_SECONDS", 0)
    status = asyncio.run(
        caps._resolve_satellite_storage(
            "cluster-a",
            volume.id,
            namespace,
            runner=runner,
            wait_for_bind_seconds=1,
        )
    )

    assert runner.pvc_reads == 2
    assert status is not None
    assert status["pvcBound"] is True
    assert status["reason"] is None


def test_pending_satellite_pvc_reports_a_precise_binding_message() -> None:
    import asyncio
    import json

    from llm_d_lens.deploy import capabilities as caps
    from llm_d_lens.infrastructure.process import CommandResult
    from llm_d_lens.storage.contracts import (
        LocalDiskSpec,
        StorageVolume,
        StorageVolumeKind,
        StorageVolumeStatus,
    )
    from llm_d_lens.storage.service import _satellite_pvc_manifest
    from llm_d_lens.storage.store import default_store

    namespace = "lens-deploy-01"
    volume = StorageVolume(
        id="storage-binding-pending",
        clusterId="cluster-a",
        name="cache",
        kind=StorageVolumeKind.LOCAL_DISK,
        status=StorageVolumeStatus.READY,
        capacity="50Gi",
        readOnly=False,
        localDisk=LocalDiskSpec(hostPath="/data/models", namespace="lens-system-a"),
        pvcName="prism-storage-storage-binding-pending",
    )
    default_store().create(volume)
    pending_pvc = {
        **_satellite_pvc_manifest(volume, namespace=namespace),
        "status": {"phase": "Pending"},
    }

    class Runner:
        async def run(self, argv, **_kwargs):
            if argv[:2] == ["kubectl", "get"] and argv[2] == "pv":
                return CommandResult(
                    tuple(argv), 1, "", "Error from server (Forbidden): persistentvolumes is forbidden"
                )
            if argv[:2] == ["kubectl", "get"] and argv[2] == "pvc":
                return CommandResult(tuple(argv), 0, json.dumps(pending_pvc), "")
            raise AssertionError(" ".join(str(arg) for arg in argv))

    status = asyncio.run(caps._resolve_satellite_storage("cluster-a", volume.id, namespace, runner=Runner()))
    assert status is not None
    assert status["pvcBound"] is False
    assert "still binding" in status["reason"]

    verified, verification_status, _marker, warnings = caps._evaluate_bootstrap_target_verification(
        {
            "namespace": namespace,
            "sufficient": True,
            "marker": {"present": True, "status": "completed", "verified": True},
            "satelliteStorage": status,
        },
        expected_digest=None,
    )
    assert verified is False
    assert verification_status == "pending"
    assert any("still binding" in warning and "Re-check in a few seconds" in warning for warning in warnings)
    assert not any("cannot read PersistentVolume" in warning for warning in warnings)


def test_unreadable_satellite_pvc_does_not_poll_or_claim_binding(monkeypatch) -> None:
    import asyncio
    import json

    from llm_d_lens.deploy import capabilities as caps
    from llm_d_lens.infrastructure.process import CommandResult
    from llm_d_lens.storage.contracts import (
        LocalDiskSpec,
        StorageVolume,
        StorageVolumeKind,
        StorageVolumeStatus,
    )
    from llm_d_lens.storage.service import _satellite_pv_manifest
    from llm_d_lens.storage.store import default_store

    namespace = "lens-deploy-01"
    volume = StorageVolume(
        id="storage-pvc-forbidden",
        clusterId="cluster-a",
        name="cache",
        kind=StorageVolumeKind.LOCAL_DISK,
        status=StorageVolumeStatus.READY,
        capacity="50Gi",
        readOnly=False,
        localDisk=LocalDiskSpec(hostPath="/data/models", namespace="lens-system-a"),
        pvcName="prism-storage-storage-pvc-forbidden",
    )
    default_store().create(volume)
    bound_pv = {
        **_satellite_pv_manifest(volume, namespace=namespace),
        "status": {"phase": "Bound"},
    }

    class Runner:
        async def run(self, argv, **_kwargs):
            if argv[:2] == ["kubectl", "get"] and argv[2] == "pv":
                return CommandResult(tuple(argv), 0, json.dumps(bound_pv), "")
            if argv[:2] == ["kubectl", "get"] and argv[2] == "pvc":
                return CommandResult(
                    tuple(argv), 1, "", "Error from server (Forbidden): persistentvolumeclaims is forbidden"
                )
            raise AssertionError(" ".join(str(arg) for arg in argv))

    sleeps: list[float] = []

    async def fake_sleep(seconds):
        sleeps.append(seconds)

    monkeypatch.setattr(caps.asyncio, "sleep", fake_sleep)
    status = asyncio.run(
        caps._resolve_satellite_storage(
            "cluster-a",
            volume.id,
            namespace,
            runner=Runner(),
            wait_for_bind_seconds=5,
        )
    )

    assert sleeps == []
    assert status is not None
    assert status["pvcExists"] is False
    assert "cannot read PersistentVolumeClaim" in status["reason"]

    _verified, _status, _marker, warnings = caps._evaluate_bootstrap_target_verification(
        {
            "namespace": namespace,
            "sufficient": True,
            "marker": {"present": True, "status": "completed", "verified": True},
            "satelliteStorage": status,
        },
        expected_digest=None,
    )
    assert any("cannot read PersistentVolumeClaim" in warning for warning in warnings)
    assert any("Re-run" in warning for warning in warnings)
    assert not any("still binding" in warning or "Re-check in a few seconds" in warning for warning in warnings)


def test_stale_satellite_pv_does_not_poll_or_claim_binding(monkeypatch) -> None:
    import asyncio
    import json

    from llm_d_lens.deploy import capabilities as caps
    from llm_d_lens.infrastructure.process import CommandResult
    from llm_d_lens.storage.contracts import (
        LocalDiskSpec,
        StorageVolume,
        StorageVolumeKind,
        StorageVolumeStatus,
    )
    from llm_d_lens.storage.service import _satellite_pv_manifest, _satellite_pvc_manifest
    from llm_d_lens.storage.store import default_store

    namespace = "lens-deploy-01"
    volume = StorageVolume(
        id="storage-stale-pv",
        clusterId="cluster-a",
        name="cache",
        kind=StorageVolumeKind.LOCAL_DISK,
        status=StorageVolumeStatus.READY,
        capacity="50Gi",
        readOnly=False,
        localDisk=LocalDiskSpec(hostPath="/data/models", namespace="lens-system-a"),
        pvcName="prism-storage-storage-stale-pv",
    )
    default_store().create(volume)
    desired_pv = _satellite_pv_manifest(volume, namespace=namespace)
    desired_pvc = _satellite_pvc_manifest(volume, namespace=namespace)
    released_pv = {
        **desired_pv,
        "spec": {
            **desired_pv["spec"],
            "claimRef": {"namespace": namespace, "name": desired_pvc["metadata"]["name"], "uid": "old-uid"},
        },
        "status": {"phase": "Released"},
    }
    pending_pvc = {
        **desired_pvc,
        "metadata": {**desired_pvc["metadata"], "uid": "new-uid"},
        "status": {"phase": "Pending"},
    }

    class Runner:
        async def run(self, argv, **_kwargs):
            if argv[:2] == ["kubectl", "get"] and argv[2] == "pv":
                return CommandResult(tuple(argv), 0, json.dumps(released_pv), "")
            if argv[:2] == ["kubectl", "get"] and argv[2] == "pvc":
                return CommandResult(tuple(argv), 0, json.dumps(pending_pvc), "")
            raise AssertionError(" ".join(str(arg) for arg in argv))

    sleeps: list[float] = []

    async def fake_sleep(seconds):
        sleeps.append(seconds)

    monkeypatch.setattr(caps.asyncio, "sleep", fake_sleep)
    status = asyncio.run(
        caps._resolve_satellite_storage(
            "cluster-a",
            volume.id,
            namespace,
            runner=Runner(),
            wait_for_bind_seconds=5,
        )
    )

    assert sleeps == []
    assert status is not None
    assert status["pvcExists"] is True
    assert status["pvNeedsReset"] is True
    assert "Released" in status["reason"]

    _verified, _status, _marker, warnings = caps._evaluate_bootstrap_target_verification(
        {
            "namespace": namespace,
            "sufficient": True,
            "marker": {"present": True, "status": "completed", "verified": True},
            "satelliteStorage": status,
        },
        expected_digest=None,
    )
    assert any("Released" in warning and "Re-run" in warning for warning in warnings)
    assert not any("still binding" in warning for warning in warnings)


def test_absent_satellite_pvc_does_not_poll_or_claim_binding(monkeypatch) -> None:
    import asyncio

    from llm_d_lens.deploy import capabilities as caps
    from llm_d_lens.infrastructure.process import CommandResult
    from llm_d_lens.storage.contracts import (
        LocalDiskSpec,
        StorageVolume,
        StorageVolumeKind,
        StorageVolumeStatus,
    )
    from llm_d_lens.storage.store import default_store

    volume = StorageVolume(
        id="storage-pvc-absent",
        clusterId="cluster-a",
        name="cache",
        kind=StorageVolumeKind.LOCAL_DISK,
        status=StorageVolumeStatus.READY,
        capacity="50Gi",
        readOnly=False,
        localDisk=LocalDiskSpec(hostPath="/data/models", namespace="lens-system-a"),
        pvcName="prism-storage-storage-pvc-absent",
    )
    default_store().create(volume)

    class Runner:
        async def run(self, argv, **_kwargs):
            if argv[:2] == ["kubectl", "get"] and argv[2] in {"pv", "pvc"}:
                return CommandResult(tuple(argv), 0, "", "")
            raise AssertionError(" ".join(str(arg) for arg in argv))

    sleeps: list[float] = []

    async def fake_sleep(seconds):
        sleeps.append(seconds)

    monkeypatch.setattr(caps.asyncio, "sleep", fake_sleep)
    status = asyncio.run(
        caps._resolve_satellite_storage(
            "cluster-a",
            volume.id,
            "lens-deploy-01",
            runner=Runner(),
            wait_for_bind_seconds=5,
        )
    )

    assert sleeps == []
    assert status is not None
    assert status["pvcExists"] is False
    assert status["reason"] is None

    _verified, _status, _marker, warnings = caps._evaluate_bootstrap_target_verification(
        {
            "namespace": "lens-deploy-01",
            "sufficient": True,
            "marker": {"present": True, "status": "completed", "verified": True},
            "satelliteStorage": status,
        },
        expected_digest=None,
    )
    assert any("not Bound" in warning and "Re-run" in warning for warning in warnings)
    assert not any("still binding" in warning for warning in warnings)


def test_multi_target_verification_shares_one_satellite_bind_deadline(monkeypatch) -> None:
    import asyncio
    from types import SimpleNamespace

    from llm_d_lens.deploy import capabilities as caps

    request = caps.DeploymentPermissionCheckRequest(
        cluster_id="cluster-a",
        targets=[
            caps.DeploymentPermissionTarget(
                key="a",
                namespace="lens-deploy-01",
                provider_ref="optimized-baseline",
                storage_volume_id="vol-a",
                uses_router=False,
            ),
            caps.DeploymentPermissionTarget(
                key="b",
                namespace="lens-deploy-02",
                provider_ref="optimized-baseline",
                storage_volume_id="vol-b",
                uses_router=False,
            ),
        ],
    )

    monkeypatch.setattr(
        caps,
        "_resolve_multi_target_entries",
        lambda _cluster_id, targets: [(target.key, target, target.namespace) for target in targets],
    )
    monkeypatch.setattr(caps, "validate_namespace_labels", lambda _labels: {})
    monkeypatch.setattr(
        caps,
        "_parse_manifest_hints",
        lambda _manifest: {"uses_storage": True, "uses_lws": False, "uses_router": False},
    )
    monkeypatch.setattr(caps, "_resolve_epp_service_accounts", lambda *_a, **_kw: ())

    async def fake_identity(*_a, **_kw):
        return {"overrideRequired": False}

    async def fake_namespace_exists(*_a, **_kw):
        return True

    async def fake_marker(*_a, **_kw):
        return {"namespace": "x", "present": False, "status": "missing", "verified": False}

    async def fake_ssar(*_a, **_kw):
        return {}

    async def fake_resolve(
        _cluster_id, _volume_id, _namespace, *, runner, wait_for_bind_seconds=0.0, bind_deadline=None
    ):
        deadlines.append(bind_deadline)

    deadlines: list[float | None] = []
    monkeypatch.setattr(caps, "detect_kubeconfig_identity", fake_identity)
    monkeypatch.setattr(caps, "_namespace_exists", fake_namespace_exists)
    monkeypatch.setattr(caps, "read_bootstrap_marker", fake_marker)
    monkeypatch.setattr(caps, "_run_ssar_checks", fake_ssar)
    monkeypatch.setattr(caps, "_resolve_satellite_storage", fake_resolve)
    monkeypatch.setattr(caps, "scoped_runner", lambda _cluster_id: SimpleNamespace())

    asyncio.run(caps.check_deployment_permissions(request, runner=SimpleNamespace(), wait_for_satellite_bind=True))

    assert len(deadlines) == 2
    assert deadlines[0] is not None
    assert deadlines[0] == deadlines[1]


def test_pending_foreign_satellite_pvc_reports_the_rejection_reason(monkeypatch) -> None:
    import asyncio
    import json

    from llm_d_lens.deploy import capabilities as caps
    from llm_d_lens.infrastructure.process import CommandResult
    from llm_d_lens.storage.contracts import (
        LocalDiskSpec,
        StorageVolume,
        StorageVolumeKind,
        StorageVolumeStatus,
    )
    from llm_d_lens.storage.service import _satellite_pvc_manifest
    from llm_d_lens.storage.store import default_store

    namespace = "lens-deploy-01"
    volume = StorageVolume(
        id="storage-foreign-pvc",
        clusterId="cluster-a",
        name="cache",
        kind=StorageVolumeKind.LOCAL_DISK,
        status=StorageVolumeStatus.READY,
        capacity="50Gi",
        readOnly=False,
        localDisk=LocalDiskSpec(hostPath="/data/models", namespace="lens-system-a"),
        pvcName="prism-storage-storage-foreign-pvc",
    )
    default_store().create(volume)
    foreign_pvc = {
        **_satellite_pvc_manifest(volume, namespace=namespace),
        "metadata": {
            **_satellite_pvc_manifest(volume, namespace=namespace)["metadata"],
            "labels": {"app": "someone-else"},
        },
        "status": {"phase": "Pending"},
    }

    class Runner:
        async def run(self, argv, **_kwargs):
            if argv[:2] == ["kubectl", "get"] and argv[2] == "pv":
                return CommandResult(tuple(argv), 0, "", "")
            if argv[:2] == ["kubectl", "get"] and argv[2] == "pvc":
                return CommandResult(tuple(argv), 0, json.dumps(foreign_pvc), "")
            raise AssertionError(" ".join(str(arg) for arg in argv))

    sleeps: list[float] = []

    async def fake_sleep(seconds):
        sleeps.append(seconds)

    monkeypatch.setattr(caps.asyncio, "sleep", fake_sleep)
    status = asyncio.run(
        caps._resolve_satellite_storage(
            "cluster-a",
            volume.id,
            namespace,
            runner=Runner(),
            wait_for_bind_seconds=5,
        )
    )

    assert sleeps == []
    assert status is not None
    assert status["pvcExists"] is True
    assert status["foreign"] is True
    assert status["pvcForbidden"] is False
    assert "not labelled" in status["reason"]

    _verified, _status, _marker, warnings = caps._evaluate_bootstrap_target_verification(
        {
            "namespace": namespace,
            "sufficient": True,
            "marker": {"present": True, "status": "completed", "verified": True},
            "satelliteStorage": status,
        },
        expected_digest=None,
    )
    assert any("not labelled" in warning and "Re-run" in warning for warning in warnings)
    assert not any("still binding" in warning or "Re-check in a few seconds" in warning for warning in warnings)


def test_bound_satellite_pvc_needs_no_admin_storage_operation_on_redeploy() -> None:
    from llm_d_lens.deploy import capabilities as caps

    specs = caps._ssar_operation_specs(
        namespace="lens-deploy-01",
        uses_storage=True,
        uses_router=False,
        uses_lws=False,
        namespace_exists=True,
        marker={"present": True, "status": "complete", "verified": True},
        epp_service_accounts=(),
        satellite_storage={
            "volumeId": "storage-cache1",
            "pvcName": "prism-storage-storage-cache1",
            "pvName": "prism-storage-storage-cache1-mnt-lens-deploy-01",
            "pvcBound": True,
            "pvNeedsReset": False,
            "pvSpecMatches": True,
        },
        epp_bound=True,
    )

    satellite = next(spec for spec in specs if spec["id"] == "deploy.satellite_storage")
    assert satellite["required"] is False
    assert satellite["keys"] == []


def test_satellite_storage_ssar_requests_the_right_pv_verbs() -> None:
    from llm_d_lens.deploy import capabilities as caps

    base = {
        "volumeId": "storage-cache1",
        "pvcName": "prism-storage-storage-cache1",
        "pvName": "prism-storage-storage-cache1-mnt-lens-deploy-01",
        "pvcBound": False,
        "pvNeedsReset": True,
        "pvSpecMatches": True,
        "pvNeedsClaimClear": False,
    }
    common = {
        "namespace": "lens-deploy-01",
        "uses_storage": True,
        "uses_router": False,
        "uses_lws": False,
        "namespace_exists": True,
        "marker": {"present": True, "status": "complete", "verified": True},
        "epp_service_accounts": (),
        "epp_bound": True,
    }

    absent = caps._ssar_operation_specs(
        **common,
        satellite_storage={**base, "pvExists": False, "pvNeedsReset": True},
    )
    absent_keys = next(spec for spec in absent if spec["id"] == "deploy.satellite_storage")["keys"]
    assert absent_keys == [
        caps._ssar_key("delete", "", "persistentvolumeclaims", "lens-deploy-01", name=base["pvcName"]),
        caps._ssar_key("create", "", "persistentvolumes"),
    ]

    mismatched = caps._ssar_operation_specs(
        **common,
        satellite_storage={**base, "pvExists": True, "pvSpecMatches": False, "pvNeedsReset": True},
    )
    mismatch_keys = next(spec for spec in mismatched if spec["id"] == "deploy.satellite_storage")["keys"]
    assert mismatch_keys == [
        caps._ssar_key("delete", "", "persistentvolumeclaims", "lens-deploy-01", name=base["pvcName"]),
        caps._ssar_key("delete", "", "persistentvolumes", name=base["pvName"]),
        caps._ssar_key("create", "", "persistentvolumes"),
    ]

    stale = caps._ssar_operation_specs(
        **common,
        satellite_storage={
            **base,
            "pvExists": True,
            "pvSpecMatches": True,
            "pvNeedsReset": True,
            "pvNeedsClaimClear": True,
        },
    )
    stale_keys = next(spec for spec in stale if spec["id"] == "deploy.satellite_storage")["keys"]
    assert stale_keys == [
        caps._ssar_key("delete", "", "persistentvolumeclaims", "lens-deploy-01", name=base["pvcName"]),
        caps._ssar_key("patch", "", "persistentvolumes", name=base["pvName"]),
    ]

    matching_unbound = caps._ssar_operation_specs(
        **common,
        satellite_storage={
            **base,
            "pvExists": True,
            "pvSpecMatches": True,
            "pvNeedsReset": False,
            "pvNeedsClaimClear": False,
        },
    )
    matching_keys = next(spec for spec in matching_unbound if spec["id"] == "deploy.satellite_storage")["keys"]
    # The bootstrap still applies the existing matching PV manifest, so patch
    # permission is required even without a claimRef reset.
    assert matching_keys == [
        caps._ssar_key("delete", "", "persistentvolumeclaims", "lens-deploy-01", name=base["pvcName"]),
        caps._ssar_key("patch", "", "persistentvolumes", name=base["pvName"]),
    ]


def test_satellite_storage_bash_uses_adopted_volume_names() -> None:
    from llm_d_lens.deploy import capabilities as caps
    from llm_d_lens.storage.contracts import (
        LocalDiskSpec,
        StorageVolume,
        StorageVolumeKind,
        StorageVolumeStatus,
    )
    from llm_d_lens.storage.service import _satellite_pv_manifest, _satellite_pvc_manifest

    namespace = "lens-deploy-01"
    volume = StorageVolume(
        id="storage-562d1887",
        clusterId="cluster-a",
        name="adopted",
        kind=StorageVolumeKind.LOCAL_DISK,
        status=StorageVolumeStatus.READY,
        capacity="50Gi",
        readOnly=False,
        localDisk=LocalDiskSpec(hostPath="/data/models", namespace="lens-system-a"),
        pvcName="prism-storage-storage-955fe625",
        pvName="prism-storage-storage-955fe625",
    )
    lines = caps._satellite_storage_bash(
        {
            "volumeId": volume.id,
            "acceptedOwnerIds": ["storage-562d1887", "storage-prior"],
            "pvManifest": _satellite_pv_manifest(volume, namespace=namespace),
            "pvcManifest": _satellite_pvc_manifest(volume, namespace=namespace),
        }
    )
    script = "\n".join(lines)

    assert "PV_NAME=prism-storage-storage-955fe625-mnt-lens-deploy-01" in script
    assert "PVC_NAME=prism-storage-storage-955fe625" in script
    # A Released satellite PV with a stale claimRef is reset in place.
    assert 'kubectl patch pv "$PV_NAME" --type=merge -p \'{"spec":{"claimRef":null}}\'' in script
    # The owner check accepts the current id and recorded adopted aliases.
    assert "ACCEPTED_STORAGE_VOLUME_IDS='storage-562d1887 storage-prior'" in script
    assert "for accepted in $ACCEPTED_STORAGE_VOLUME_IDS" in script


def test_satellite_storage_bash_aborts_before_any_write_when_the_home_pv_source_mismatches(tmp_path) -> None:
    import os
    import subprocess

    from llm_d_lens.deploy import capabilities as caps
    from llm_d_lens.storage.contracts import (
        LocalDiskSpec,
        StorageVolume,
        StorageVolumeKind,
        StorageVolumeStatus,
    )
    from llm_d_lens.storage.service import _satellite_pv_manifest, _satellite_pvc_manifest

    namespace = "lens-deploy-01"
    home_namespace = "lens-system-a"
    volume = StorageVolume(
        id="storage-spoof",
        clusterId="cluster-a",
        name="spoof",
        kind=StorageVolumeKind.LOCAL_DISK,
        status=StorageVolumeStatus.READY,
        capacity="50Gi",
        readOnly=False,
        localDisk=LocalDiskSpec(hostPath="/data/models", namespace=home_namespace),
        pvcName="prism-storage-storage-spoof",
    )
    lines = caps._satellite_storage_bash(
        {
            "volumeId": volume.id,
            "acceptedOwnerIds": [volume.id],
            "pvManifest": _satellite_pv_manifest(volume, namespace=namespace),
            "pvcManifest": _satellite_pvc_manifest(volume, namespace=namespace),
            "homePvcName": volume.pvc_name,
            "homePvcNamespace": home_namespace,
        }
    )
    script = "\n".join(["set -euo pipefail", f"TARGET_NAMESPACE={namespace}", *lines])

    fake_kubectl = tmp_path / "kubectl"
    fake_kubectl.write_text(
        "#!/usr/bin/env bash\n"
        "set -e\n"
        'all="$*"\n'
        'case "$1" in\n'
        "  get)\n"
        '    case "$2" in\n'
        "      pvc)\n"
        '        case "$all" in\n'
        "          *'jsonpath={.spec.volumeName}'*) printf '%s\\n' \"$HOME_PV\" ;;\n"
        "          *) exit 0 ;;\n"
        "        esac ;;\n"
        "      pv)\n"
        '        case "$all" in\n'
        "          *'-o name'*) printf 'persistentvolume/%s\\n' \"$HOME_PV\" ;;\n"
        "          *'jsonpath={.spec.hostPath.path}'*) printf '%s\\n' \"$LIVE_HOST_PATH\" ;;\n"
        "          *'jsonpath={.spec.nfs.server}'*) printf '' ;;\n"
        "          *'jsonpath={.spec.nfs.path}'*) printf '' ;;\n"
        "          *) exit 0 ;;\n"
        "        esac ;;\n"
        "      *) exit 0 ;;\n"
        "    esac ;;\n"
        "  annotate|apply|delete|patch)\n"
        '    printf \'%s\\n\' "$*" >> "$MUTATION_LOG" ;;\n'
        "  *) exit 0 ;;\n"
        "esac\n"
    )
    fake_kubectl.chmod(0o755)
    mutation_log = tmp_path / "mutations.log"
    env = {
        **os.environ,
        "PATH": f"{tmp_path}:{os.environ['PATH']}",
        "HOME_PV": "prism-storage-storage-spoof",
        "LIVE_HOST_PATH": "/spoofed",
        "MUTATION_LOG": str(mutation_log),
    }

    result = subprocess.run(["bash", "-c", script], env=env, capture_output=True, text=True)

    assert result.returncode != 0
    assert "does not match the plan source" in result.stderr
    assert not mutation_log.exists()


def test_satellite_storage_bash_actually_resets_a_released_pv_and_refuses_foreign(tmp_path) -> None:
    import os
    import subprocess

    from llm_d_lens.deploy import capabilities as caps
    from llm_d_lens.storage.contracts import (
        LocalDiskSpec,
        StorageVolume,
        StorageVolumeKind,
        StorageVolumeStatus,
    )
    from llm_d_lens.storage.service import _satellite_pv_manifest, _satellite_pvc_manifest

    namespace = "lens-deploy-01"
    volume = StorageVolume(
        id="storage-recover1",
        clusterId="cluster-a",
        name="recover",
        kind=StorageVolumeKind.LOCAL_DISK,
        status=StorageVolumeStatus.READY,
        capacity="50Gi",
        readOnly=False,
        localDisk=LocalDiskSpec(hostPath="/data/models", namespace="lens-system-a"),
        pvcName="prism-storage-storage-recover1",
    )
    lines = caps._satellite_storage_bash(
        {
            "volumeId": volume.id,
            "acceptedOwnerIds": [volume.id],
            "pvManifest": _satellite_pv_manifest(volume, namespace=namespace),
            "pvcManifest": _satellite_pvc_manifest(volume, namespace=namespace),
        }
    )
    script = "\n".join(["set -euo pipefail", f"TARGET_NAMESPACE={namespace}", *lines])

    fake_kubectl = tmp_path / "kubectl"
    fake_kubectl.write_text(
        "#!/usr/bin/env bash\n"
        "set -e\n"
        'all="$*"\n'
        'case "$1" in\n'
        "  get)\n"
        '    case "$2" in\n'
        "      pvc)\n"
        '        case "$all" in\n'
        "          *'-o name'*) printf 'persistentvolumeclaim/%s\\n' \"$PVC_NAME\" ;;\n"
        "          *'jsonpath={.metadata.labels.prism\\.ai/storage-volume-id}'*) printf '%s\\n' \"$PVC_OWNER\" ;;\n"
        "          *'jsonpath={.metadata.uid}'*) printf 'new-uid\\n' ;;\n"
        "          *'jsonpath={.spec.volumeName}'*) printf '%s\\n' \"$PV_NAME\" ;;\n"
        "          *'jsonpath={.status.phase}'*) printf 'Pending\\n' ;;\n"
        "          *) printf 'unexpected pvc call: %s\\n' \"$all\" >&2; exit 1 ;;\n"
        "        esac ;;\n"
        "      pv)\n"
        '        case "$all" in\n'
        "          *'-o name'*) printf 'persistentvolume/%s\\n' \"$PV_NAME\" ;;\n"
        "          *'jsonpath={.metadata.labels.prism\\.ai/storage-volume-id}'*) printf '%s\\n' \"$PV_OWNER\" ;;\n"
        "          *'jsonpath={.spec.capacity.storage}'*) printf '%s\\n' \"$PV_CAPACITY\" ;;\n"
        "          *'jsonpath={.spec.accessModes[0]}'*) printf 'ReadWriteMany\\n' ;;\n"
        "          *'jsonpath={.spec.storageClassName}'*) printf '' ;;\n"
        "          *'jsonpath={.spec.persistentVolumeReclaimPolicy}'*) printf 'Retain\\n' ;;\n"
        "          *'jsonpath={.spec.hostPath.path}'*) printf '%s\\n' \"$HOST_PATH\" ;;\n"
        "          *'jsonpath={.status.phase}'*) printf 'Released\\n' ;;\n"
        "          *'jsonpath={.spec.claimRef.uid}'*) printf 'old-uid\\n' ;;\n"
        "          *) printf 'unexpected pv call: %s\\n' \"$all\" >&2; exit 1 ;;\n"
        "        esac ;;\n"
        "      *) exit 1 ;;\n"
        "    esac ;;\n"
        '  patch) printf \'%s\\n\' "$*" >> "$PATCH_LOG" ;;\n'
        "  *) printf 'unexpected call: %s\\n' \"$all\" >&2; exit 1 ;;\n"
        "esac\n"
    )
    fake_kubectl.chmod(0o755)
    patch_log = tmp_path / "patches.log"
    env = {
        **os.environ,
        "PATH": f"{tmp_path}:{os.environ['PATH']}",
        "PVC_NAME": "prism-storage-storage-recover1",
        "PVC_OWNER": volume.id,
        "PV_NAME": "prism-storage-storage-recover1-mnt-lens-deploy-01",
        "PV_CAPACITY": "50Gi",
        "HOST_PATH": "/data/models",
        "PATCH_LOG": str(patch_log),
    }

    accepted = subprocess.run(
        ["bash", "-c", script], env={**env, "PV_OWNER": volume.id}, capture_output=True, text=True
    )
    assert accepted.returncode == 0, accepted.stderr
    patched = patch_log.read_text()
    assert '"spec":{"claimRef":null}' in patched

    patch_log.unlink()
    foreign = subprocess.run(
        ["bash", "-c", script], env={**env, "PV_OWNER": "storage-someone-else"}, capture_output=True, text=True
    )
    assert foreign.returncode != 0
    assert "Refusing to modify PersistentVolume" in foreign.stderr
    assert not patch_log.exists()


def test_multi_target_bootstrap_collects_failures_and_continues(monkeypatch, tmp_path):
    import os
    import subprocess

    import llm_d_lens.deploy.capabilities as caps

    monkeypatch.setenv("LENS_DATA_DIR", str(tmp_path))
    identity = {
        "kind": "User",
        "name": "dev",
        "subject": "User:dev",
        "source": "test",
        "overrideRequired": False,
    }
    report = {
        "clusterId": "cluster-a",
        "identity": identity,
        "namespace": "lens-deploy-01",
        "namespaces": ["lens-deploy-01", "lens-deploy-02"],
        "adminOperations": [],
        "warnings": [],
        "eppServiceAccounts": [],
        "targets": [
            {
                "key": "first",
                "namespace": "lens-deploy-01",
                "sufficient": False,
                "usesRouter": True,
                "usesLws": False,
                "usesStorage": False,
                "eppServiceAccounts": [],
                "namespaceLabels": {},
                "marker": {"present": False, "status": "missing"},
            },
            {
                "key": "second",
                "namespace": "lens-deploy-02",
                "sufficient": False,
                "usesRouter": True,
                "usesLws": False,
                "usesStorage": False,
                "eppServiceAccounts": [],
                "namespaceLabels": {},
                "marker": {"present": False, "status": "missing"},
            },
        ],
    }
    request = caps.DeploymentPermissionCheckRequest(
        cluster_id="cluster-a",
        targets=[
            caps.DeploymentPermissionTarget(key="first", namespace="lens-deploy-01", uses_router=True),
            caps.DeploymentPermissionTarget(key="second", namespace="lens-deploy-02", uses_router=True),
        ],
    )
    rendered = caps._render_multi_target_bootstrap_script(request, report)
    script = rendered["script"]

    assert script.startswith("#!/usr/bin/env bash\n")
    assert "FAILED_TARGETS=()" in script
    assert "FAILED_TARGETS+=(" in script
    assert "exit 1" in script
    syntax = subprocess.run(["bash", "-n"], input=script, text=True, capture_output=True, check=False)
    assert syntax.returncode == 0, syntax.stderr

    log = tmp_path / "kubectl.log"
    fake_kubectl = tmp_path / "kubectl"
    fake_kubectl.write_text(
        "#!/usr/bin/env bash\n"
        "set -u\n"
        'printf "%s\\n" "$*" >> "$FAKE_KUBECTL_LOG"\n'
        'case " $* " in\n'
        '  *" lens-deploy-02 "*) exit 1;;\n'
        "esac\n"
        'if [ "$1" = "create" ] && [ "$2" = "configmap" ]; then\n'
        '  printf "apiVersion: v1\\nkind: ConfigMap\\nmetadata:\\n  name: lens-deployment-bootstrap\\n"\n'
        "  exit 0\n"
        "fi\n"
        "cat >/dev/null 2>&1 || true\n"
        "exit 0\n"
    )
    fake_kubectl.chmod(0o755)
    env = {
        **os.environ,
        "PATH": f"{tmp_path}:{os.environ['PATH']}",
        "FAKE_KUBECTL_LOG": str(log),
    }
    result = subprocess.run(["bash", "-c", script], env=env, text=True, capture_output=True, check=False)

    assert result.returncode != 0
    assert "lens-deploy-02" in result.stderr
    calls = log.read_text()
    assert "lens-deploy-01" in calls
    assert "lens-deploy-02" in calls


def _marker_verify_environment(monkeypatch, marker_doc):
    from llm_d_lens.cluster import egress as cluster_egress
    from llm_d_lens.cluster import registry as cluster_registry

    monkeypatch.setenv("LLM_D_BENCH_NAMESPACE_PREFIX", "lens-deploy-")
    monkeypatch.setattr(cluster_egress, "validate_stored_cluster_egress", lambda _cid: None)
    monkeypatch.setattr(cluster_registry, "get_cluster", lambda _cid: None)
    return _FakeBootstrapRunner(
        namespace_exists=True,
        marker_doc=marker_doc,
        allowed_fn=lambda attrs: attrs.get("namespace") == "lens-deploy-01",
    )


def test_verify_accepts_a_marker_from_an_earlier_pool_registration(monkeypatch):
    import asyncio

    import llm_d_lens.deploy.capabilities as caps

    marker_doc = {
        "apiVersion": "v1",
        "kind": "ConfigMap",
        "metadata": {"name": caps.BOOTSTRAP_MARKER_NAME, "namespace": "lens-deploy-01"},
        "data": {
            "clusterId": "b75cac0d",
            "namespace": "lens-deploy-01",
            "bootstrapDigest": "a" * 64,
            "subjectName": "system:serviceaccount:lens-edit:lens-edit",
            "eppAuthDelegator": "applied",
            "eppSubjectScope": "namespace_serviceaccounts",
            "eppServiceAccounts": "previous-epp",
            "status": "completed",
        },
    }
    runner = _marker_verify_environment(monkeypatch, marker_doc)
    request = caps.DeploymentBootstrapVerifyRequest(
        cluster_id="current-cluster",
        namespace="lens-deploy-01",
        expected_digest="b" * 64,
    )

    result = asyncio.run(caps.verify_deployment_bootstrap(request, runner=runner))

    assert result["verified"] is True
    assert result["status"] == "verified"
    assert "stale" not in result["message"].lower()


def test_verify_rejects_an_incomplete_bootstrap_marker(monkeypatch):
    import asyncio

    import llm_d_lens.deploy.capabilities as caps

    marker_doc = {
        "apiVersion": "v1",
        "kind": "ConfigMap",
        "metadata": {"name": caps.BOOTSTRAP_MARKER_NAME, "namespace": "lens-deploy-01"},
        "data": {
            "clusterId": "b75cac0d",
            "namespace": "lens-deploy-01",
            "eppAuthDelegator": "applied",
            "eppSubjectScope": "namespace_serviceaccounts",
            "status": "partial",
        },
    }
    runner = _marker_verify_environment(monkeypatch, marker_doc)
    request = caps.DeploymentBootstrapVerifyRequest(cluster_id="current-cluster", namespace="lens-deploy-01")

    result = asyncio.run(caps.verify_deployment_bootstrap(request, runner=runner))

    assert result["verified"] is False
    assert result["status"] == "pending"


def test_verify_reports_an_older_bootstrap_contract_with_an_action(monkeypatch):
    import asyncio

    import llm_d_lens.deploy.capabilities as caps

    marker_doc = {
        "apiVersion": "v1",
        "kind": "ConfigMap",
        "metadata": {"name": caps.BOOTSTRAP_MARKER_NAME, "namespace": "lens-deploy-01"},
        "data": {
            "clusterId": "b75cac0d",
            "namespace": "lens-deploy-01",
            "bootstrapContract": "1",
            "eppAuthDelegator": "applied",
            "eppSubjectScope": "namespace_serviceaccounts",
            "status": "completed",
        },
    }
    runner = _marker_verify_environment(monkeypatch, marker_doc)
    request = caps.DeploymentBootstrapVerifyRequest(cluster_id="current-cluster", namespace="lens-deploy-01")

    result = asyncio.run(caps.verify_deployment_bootstrap(request, runner=runner))

    assert result["verified"] is False
    assert result["status"] == "stale"
    assert "contract 1" in result["message"]
    assert "contract 2" in result["message"]
    assert "Re-run the pool bootstrap script for lens-deploy-01" in result["message"]


def _source_manifest_for(namespace: str) -> str:
    return _cluster_rbac_manifest().replace("lens-deploy-45", namespace)


def test_metrics_auth_rbac_with_prism_namespace_placeholder_is_recognized(monkeypatch):
    import asyncio

    import llm_d_lens.deploy.capabilities as caps
    from llm_d_lens.cluster import egress as cluster_egress
    from llm_d_lens.cluster import registry as cluster_registry

    monkeypatch.setenv("LLM_D_BENCH_NAMESPACE_PREFIX", "lens-deploy-")
    monkeypatch.setattr(cluster_egress, "validate_stored_cluster_egress", lambda _cid: None)
    monkeypatch.setattr(cluster_registry, "get_cluster", lambda _cid: None)
    manifest = _cluster_rbac_manifest().replace("namespace: lens-deploy-45", "namespace: __PRISM_NAMESPACE__")
    marker_doc = {
        "apiVersion": "v1",
        "kind": "ConfigMap",
        "metadata": {"name": caps.BOOTSTRAP_MARKER_NAME, "namespace": "lens-deploy-45"},
        "data": {
            "clusterId": "previous-registration",
            "namespace": "lens-deploy-45",
            "eppAuthDelegator": "applied",
            "eppSubjectScope": "namespace_serviceaccounts",
            "status": "completed",
        },
    }
    runner = _FakeBootstrapRunner(
        namespace_exists=True,
        marker_doc=marker_doc,
        allowed_fn=lambda attrs: attrs.get("namespace") == "lens-deploy-45",
    )
    request = caps.DeploymentPermissionCheckRequest(
        cluster_id="cluster-a",
        namespace="lens-deploy-45",
        deployment_name="optimized-baseline",
        uses_router=True,
        manifest=manifest,
    )

    report = asyncio.run(caps.check_deployment_permissions(request, runner=runner))

    assert "deploy.cluster-rbac" not in [item["id"] for item in report["adminOperations"]]


def test_metrics_auth_rbac_rendered_for_a_source_namespace_is_recognized(monkeypatch):
    import asyncio

    import llm_d_lens.deploy.capabilities as caps
    from llm_d_lens.cluster import egress as cluster_egress
    from llm_d_lens.cluster import registry as cluster_registry

    monkeypatch.setenv("LLM_D_BENCH_NAMESPACE_PREFIX", "lens-deploy-")
    monkeypatch.setattr(cluster_egress, "validate_stored_cluster_egress", lambda _cid: None)
    monkeypatch.setattr(cluster_registry, "get_cluster", lambda _cid: None)
    marker_doc = {
        "apiVersion": "v1",
        "kind": "ConfigMap",
        "metadata": {"name": caps.BOOTSTRAP_MARKER_NAME, "namespace": "lens-deploy-45"},
        "data": {
            "clusterId": "previous-registration",
            "namespace": "lens-deploy-45",
            "eppAuthDelegator": "applied",
            "eppSubjectScope": "namespace_serviceaccounts",
            "status": "completed",
        },
    }
    runner = _FakeBootstrapRunner(
        namespace_exists=True,
        marker_doc=marker_doc,
        allowed_fn=lambda attrs: attrs.get("namespace") == "lens-deploy-45",
    )
    request = caps.DeploymentPermissionCheckRequest(
        cluster_id="cluster-a",
        namespace="lens-deploy-45",
        deployment_name="optimized-baseline",
        uses_router=True,
        manifest=_source_manifest_for("lens-system-josh-2"),
    )

    report = asyncio.run(caps.check_deployment_permissions(request, runner=runner))

    assert "deploy.cluster-rbac" not in [item["id"] for item in report["adminOperations"]]
    assert report["clusterScopedObjects"] == []


def test_uncovered_metrics_auth_rbac_binds_the_target_namespace(monkeypatch):
    import asyncio

    import yaml

    import llm_d_lens.deploy.capabilities as caps
    from llm_d_lens.cluster import egress as cluster_egress
    from llm_d_lens.cluster import registry as cluster_registry

    monkeypatch.setenv("LLM_D_BENCH_NAMESPACE_PREFIX", "lens-deploy-")
    monkeypatch.setattr(cluster_egress, "validate_stored_cluster_egress", lambda _cid: None)
    monkeypatch.setattr(cluster_registry, "get_cluster", lambda _cid: None)
    runner = _FakeBootstrapRunner(
        namespace_exists=True,
        allowed_fn=lambda attrs: attrs.get("namespace") == "lens-deploy-45",
    )
    request = caps.DeploymentPermissionCheckRequest(
        cluster_id="cluster-a",
        namespace="lens-deploy-45",
        deployment_name="optimized-baseline",
        uses_router=True,
        manifest=_source_manifest_for("lens-system-josh-2"),
    )

    report = asyncio.run(caps.check_deployment_permissions(request, runner=runner))

    operation = next(item for item in report["adminOperations"] if item["id"] == "deploy.cluster-rbac")
    assert {item["name"] for item in operation["objects"]} == {
        "llm-d-prism-epp-metrics-auth",
        "llm-d-prism-epp-metrics-auth-lens-deploy-45",
    }
    binding = yaml.safe_load(
        next(item["manifest"] for item in report["clusterScopedObjects"] if item["kind"] == "ClusterRoleBinding")
    )
    service_accounts = [subject for subject in binding["subjects"] if subject["kind"] == "ServiceAccount"]
    assert service_accounts
    assert all(subject["namespace"] == "lens-deploy-45" for subject in service_accounts)
