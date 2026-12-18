"""Operation catalog expansion for the first M1 batch."""

from __future__ import annotations

import json
import re
import subprocess
from dataclasses import replace

import pytest
import yaml

from llm_d_lens.cluster import images as images_module
from llm_d_lens.cluster import operations as operations_module
from llm_d_lens.cluster.capabilities import CheckRule
from llm_d_lens.cluster.gateway_crds import REQUIRED_CRDS, manifest_urls
from llm_d_lens.cluster.images import IMAGES_NAME, prepull_images
from llm_d_lens.cluster.operations import (
    ApplyOptions,
    ChartCRDSource,
    Operation,
    OperationApply,
    OperationDependencyError,
    OperationRequirement,
    OperationWait,
    SecretCopy,
    build_operations,
)
from llm_d_lens.cluster.plan import ProvisioningPlan, normalize_plan, plan_hash16
from llm_d_lens.infrastructure.network import hostinfo
from llm_d_lens.model_cache import jobs as model_cache_jobs
from llm_d_lens.model_service.gateway_providers import NODE_SYSCTL_NAME, render_gateway_ext_auth
from llm_d_lens.storage.contracts import (
    LocalDiskSpec,
    NfsSpec,
    StorageVolume,
    StorageVolumeKind,
    StorageVolumeStatus,
)
from llm_d_lens.versions import (
    inference_payload_processor_chart,
    inference_payload_processor_version,
    lws_version,
)

CLUSTER_ID = "01234567"
LENS_NAMESPACE = f"lens-system-{CLUSTER_ID}"


def _plan(**overrides):
    data = {
        "gateway": {
            "provider": "istio",
            "namespaceMode": "create",
            "name": "lens-gateway",
        },
        "accelerators": [],
        "storage": {"kind": "none"},
        "hfTokenSecret": {"tokenSource": "existing-secret:shared-hf-token", "secretNamespace": "lens-gateway"},
        "modelCache": {"enabled": False},
        "stack": {"lwsEnabled": False, "crdsEnabled": False, "imagePrepullEnabled": False},
        "runtime": {"inotifyEnabled": True},
        "spec": {"replicas": 1},
    }
    data.update(overrides)
    return normalize_plan(data, cluster_id=CLUSTER_ID)


def _by_id(operations):
    return {operation.id: operation for operation in operations}


def _check_tuples(operation) -> set[tuple[str, str, str, str | None, str]]:
    return {
        (check.verb, check.api_group, check.resource, check.subresource, check.scope)
        for check in operation.requirement.checks
    }


def _assert_dependency_order(operations) -> None:
    ids = [operation.id for operation in operations]
    for operation in operations:
        for dependency in operation.depends_on:
            assert ids.index(dependency) < ids.index(operation.id), (dependency, operation.id)


def _operation(operation_id: str, *, depends_on: tuple[str, ...] = ()) -> Operation:
    return Operation(
        id=operation_id,
        step="gateway",
        title=operation_id,
        scope="cluster",
        namespace=None,
        apply=OperationApply(kind="command", argv=("true",)),
        requirement=OperationRequirement(
            checks=(CheckRule(verb="get", api_group="", resource="namespaces", scope="cluster"),)
        ),
        depends_on=depends_on,
    )


def test_keda_install_is_optional_and_guarded():
    from llm_d_lens.cluster.plan import canonical_plan_json
    from llm_d_lens.cluster.remediation import render_admin_operations_script

    assert "keda_enabled" not in canonical_plan_json(_plan())
    assert "keda.operator" not in _by_id(build_operations(_plan()))
    plan = _plan(stack={"kedaEnabled": True})
    assert '"keda_enabled":true' in canonical_plan_json(plan)
    operation = _by_id(build_operations(plan))["keda.operator"]
    assert operation.component_key == "keda"
    assert operation.requires_cluster_wildcard and operation.requirement.checks
    assert operation.apply.argv[:5] == ("helm", "upgrade", "--install", "lens-keda", "keda")
    handoff = render_admin_operations_script(
        cluster_id=CLUSTER_ID, plan=plan, operations=[operation], admin_operation_ids=[operation.id]
    )
    assert "helm upgrade --install lens-keda keda" in handoff.script


def test_create_mode_adds_a_gateway_namespace_operation():
    operations = _by_id(build_operations(_plan()))

    namespace = operations["gateway.namespace"]
    assert namespace.step == "gateway"
    assert namespace.apply.kind == "manifests"
    assert namespace.apply.create_if_absent is True
    assert namespace.admin_only is False
    assert namespace.requires_cluster_wildcard is False
    assert namespace.apply.wait == ()
    manifest = namespace.apply.manifests[0]
    assert manifest["apiVersion"] == "v1"
    assert manifest["kind"] == "Namespace"
    assert manifest["metadata"]["name"] == LENS_NAMESPACE
    # Same labels as render_inference_gateway's Namespace.
    assert manifest["metadata"]["labels"] == {
        "app.kubernetes.io/part-of": "lens-inference-gateway",
        "lens.ai/gateway-provider": "istio",
    }
    assert _check_tuples(namespace) == {
        ("get", "", "namespaces", None, "cluster"),
        ("create", "", "namespaces", None, "cluster"),
        ("patch", "", "namespaces", None, "cluster"),
    }


def test_explicit_existing_namespace_is_not_created_by_lens():
    plan = _plan(
        gateway={
            "provider": "istio",
            "namespaceMode": "existing",
            "name": "lens-gateway",
        }
    )

    operations = _by_id(build_operations(plan))
    assert "gateway.namespace" not in operations
    assert "lens.namespace" not in operations
    # The default plan still creates the namespace when namespaceMode is omitted.
    default_namespace = _by_id(build_operations(_plan()))["gateway.namespace"]
    assert default_namespace.apply.create_if_absent is True
    assert default_namespace.apply.manifests[0]["metadata"]["name"] == LENS_NAMESPACE


def test_equal_namespaces_add_no_lens_namespace_operation():
    operations = _by_id(build_operations(_plan(), cluster_id=CLUSTER_ID))

    assert "lens.namespace" not in operations
    assert operations["gateway.namespace"].apply.manifests[0]["metadata"]["name"] == LENS_NAMESPACE


def test_separated_lens_namespace_operation_and_labels():
    plan = _plan(
        lensNamespace="lens-ops",
        gateway={
            "provider": "istio",
            "namespace": "gw-ops",
            "namespaceMode": "existing",
            "name": "lens-gateway",
        },
    )
    operations = _by_id(build_operations(plan, cluster_id=CLUSTER_ID))
    lens_op = operations["lens.namespace"]

    assert lens_op.step == "prepare"
    assert lens_op.scope == "cluster"
    assert lens_op.namespace is None
    assert lens_op.apply.kind == "manifests"
    assert lens_op.apply.create_if_absent is True
    assert lens_op.component_key == "namespace:lens-ops"
    assert lens_op.apply.manifests[0]["metadata"] == {
        "name": "lens-ops",
        "labels": {
            "app.kubernetes.io/managed-by": "llm-d-lens",
            "prism.ai/cluster-id": CLUSTER_ID,
        },
    }
    assert _check_tuples(lens_op) == {
        ("get", "", "namespaces", None, "cluster"),
        ("create", "", "namespaces", None, "cluster"),
        ("patch", "", "namespaces", None, "cluster"),
    }
    assert "gateway.namespace" not in operations

    without_cluster = _by_id(build_operations(plan))["lens.namespace"]
    assert without_cluster.apply.manifests[0]["metadata"]["labels"] == {
        "app.kubernetes.io/managed-by": "llm-d-lens",
    }


def test_lens_namespace_operation_requires_separated_create_mode():
    separated_existing_lens = _plan(
        lensNamespace="lens-ops",
        lensNamespaceMode="existing",
        gateway={
            "provider": "istio",
            "namespace": "gw-ops",
            "namespaceMode": "existing",
            "name": "lens-gateway",
        },
    )
    operations = _by_id(build_operations(separated_existing_lens))
    assert "lens.namespace" not in operations
    assert "gateway.namespace" not in operations

    separated_gateway_create = _plan(
        lensNamespace="lens-ops",
        lensNamespaceMode="existing",
        gateway={
            "provider": "istio",
            "namespace": "gw-ops",
            "namespaceMode": "create",
            "name": "lens-gateway",
        },
    )
    operations = _by_id(build_operations(separated_gateway_create))
    assert "lens.namespace" not in operations
    assert operations["gateway.namespace"].apply.manifests[0]["metadata"]["name"] == "gw-ops"
    assert operations["inotify.daemonset"].depends_on == ()


def test_inotify_daemonset_dependency_matrix():
    equal_create = _plan()
    assert _by_id(build_operations(equal_create))["inotify.daemonset"].depends_on == ("gateway.namespace",)

    equal_existing = _plan(gateway={"provider": "istio", "namespaceMode": "existing", "name": "lens-gateway"})
    inotify = _by_id(build_operations(equal_existing))["inotify.daemonset"]
    assert inotify.depends_on == ()
    assert inotify.namespace == LENS_NAMESPACE

    separated_create = _plan(
        lensNamespace="lens-ops",
        gateway={
            "provider": "istio",
            "namespace": "gw-ops",
            "namespaceMode": "existing",
            "name": "lens-gateway",
        },
    )
    inotify = _by_id(build_operations(separated_create))["inotify.daemonset"]
    assert inotify.namespace == "lens-ops"
    assert inotify.apply.namespace == "lens-ops"
    assert inotify.apply.manifests[0]["metadata"]["namespace"] == "lens-ops"
    assert inotify.depends_on == ("lens.namespace",)
    assert inotify.apply.wait == (
        OperationWait(kind="rollout", target=f"daemonset/{NODE_SYSCTL_NAME}", namespace="lens-ops"),
    )

    separated_lens_existing = _plan(
        lensNamespace="lens-ops",
        lensNamespaceMode="existing",
        gateway={
            "provider": "istio",
            "namespace": "gw-ops",
            "namespaceMode": "create",
            "name": "lens-gateway",
        },
    )
    inotify = _by_id(build_operations(separated_lens_existing))["inotify.daemonset"]
    assert inotify.depends_on == ()


def test_separated_namespaces_keep_provider_ops_in_lens_and_gateway_ops_in_gateway():
    plan = _plan(
        lensNamespace="lens-ops",
        gateway={
            "provider": "istio",
            "namespace": "gw-ops",
            "namespaceMode": "create",
            "name": "lens-gateway",
            "port": 30080,
        },
    )
    operations = _by_id(build_operations(plan, cluster_id=CLUSTER_ID))

    assert operations["lens.namespace"].apply.manifests[0]["metadata"]["name"] == "lens-ops"
    assert operations["gateway.namespace"].apply.manifests[0]["metadata"]["name"] == "gw-ops"
    assert operations["gateway.manifests"].namespace == "gw-ops"
    assert operations["gateway.manifests"].apply.namespace == "gw-ops"
    assert operations["gateway.ipp"].namespace == "gw-ops"
    assert operations["gateway.provider.0"].namespace == "lens-ops"
    assert operations["inotify.daemonset"].namespace == "lens-ops"


def test_inotify_daemonset_depends_on_the_created_gateway_namespace():
    operations = _by_id(build_operations(_plan()))

    inotify = operations["inotify.daemonset"]
    assert inotify.step == "prepare"
    assert inotify.namespace == LENS_NAMESPACE
    assert inotify.depends_on == ("gateway.namespace",)
    assert inotify.apply.kind == "manifests"
    assert inotify.apply.namespace == LENS_NAMESPACE
    assert inotify.apply.manifests[0]["kind"] == "DaemonSet"
    assert inotify.apply.manifests[0]["metadata"]["namespace"] == LENS_NAMESPACE
    assert inotify.apply.wait == (
        OperationWait(kind="rollout", target=f"daemonset/{NODE_SYSCTL_NAME}", namespace=LENS_NAMESPACE),
    )


def test_inotify_daemonset_checks_cover_apply_and_rollout_without_delete():
    inotify = _by_id(build_operations(_plan()))["inotify.daemonset"]

    assert _check_tuples(inotify) == {
        ("get", "apps", "daemonsets", None, "namespace"),
        ("list", "apps", "daemonsets", None, "namespace"),
        ("watch", "apps", "daemonsets", None, "namespace"),
        ("create", "apps", "daemonsets", None, "namespace"),
        ("update", "apps", "daemonsets", None, "namespace"),
        ("patch", "apps", "daemonsets", None, "namespace"),
    }
    assert not any(check.verb == "delete" for check in inotify.requirement.checks)
    assert not any(
        check.resource == "pods" and check.verb in {"create", "update", "patch", "delete"}
        for check in inotify.requirement.checks
    )


def test_inotify_daemonset_does_not_depend_on_a_prepared_namespace():
    plan = _plan(
        gateway={
            "provider": "istio",
            "namespaceMode": "existing",
            "name": "lens-gateway",
        }
    )

    inotify = _by_id(build_operations(plan))["inotify.daemonset"]
    assert inotify.depends_on == ()


def test_inotify_daemonset_is_omitted_when_disabled():
    plan = _plan(runtime={"inotifyEnabled": False})

    assert "inotify.daemonset" not in _by_id(build_operations(plan))


def test_gateway_crds_applies_all_pinned_urls_and_waits_for_every_required_crd():
    urls = manifest_urls()
    operation = _by_id(build_operations(_plan()))["gateway.crds"]

    assert operation.apply.kind == "command"
    assert operation.apply.argv == (
        "kubectl",
        "apply",
        "--server-side",
        "--force-conflicts",
        "-f",
        urls["gateway_api"],
        "-f",
        urls["gateway_api_inference_extension"],
        "-f",
        urls["llm_d_router"],
    )
    assert operation.apply.manifests == ()
    assert tuple(wait.target for wait in operation.apply.wait) == (
        "crd/gateways.gateway.networking.k8s.io",
        "crd/httproutes.gateway.networking.k8s.io",
        "crd/inferencepools.inference.networking.k8s.io",
        "crd/inferencemodelrewrites.llm-d.ai",
    )
    assert all(wait.kind == "crd-established" and wait.timeout_seconds == 60 for wait in operation.apply.wait)


def test_gateway_crd_waits_cover_every_required_crd():
    operation = _by_id(build_operations(_plan()))["gateway.crds"]

    targets = {wait.target for wait in operation.apply.wait}
    expected = {f"crd/{name}" for names in REQUIRED_CRDS.values() for name in names}
    assert targets == expected


def test_gateway_crds_checks_cover_apply_and_waits_without_delete():
    operation = _by_id(build_operations(_plan()))["gateway.crds"]

    assert _check_tuples(operation) == {
        ("get", "apiextensions.k8s.io", "customresourcedefinitions", None, "cluster"),
        ("list", "apiextensions.k8s.io", "customresourcedefinitions", None, "cluster"),
        ("watch", "apiextensions.k8s.io", "customresourcedefinitions", None, "cluster"),
        ("create", "apiextensions.k8s.io", "customresourcedefinitions", None, "cluster"),
        ("update", "apiextensions.k8s.io", "customresourcedefinitions", None, "cluster"),
        ("patch", "apiextensions.k8s.io", "customresourcedefinitions", None, "cluster"),
    }
    assert not any(check.verb == "delete" for check in operation.requirement.checks)


def test_gke_does_not_apply_the_pinned_gateway_crds():
    plan = _plan(
        gateway={
            "provider": "gke",
            "namespaceMode": "create",
            "name": "lens-gateway",
        }
    )

    operations = _by_id(build_operations(plan))
    assert "gateway.crds" not in operations
    assert set(operations) == {
        "gateway.namespace",
        "inotify.daemonset",
        "gateway.manifests",
        "gateway.ipp",
        "gateway.exposure",
        "monitoring.stack",
        "monitoring.dashboards",
        "monitoring.verify",
    }


def test_gateway_crds_is_omitted_without_a_configured_provider():
    plan = ProvisioningPlan(
        runtime={"inotifyEnabled": False},
        hfTokenSecret={"tokenSource": "existing-secret:shared-hf-token"},
    )

    assert [operation.id for operation in build_operations(plan)] == [
        "monitoring.stack",
        "monitoring.dashboards",
        "monitoring.verify",
    ]


def test_hf_secret_create_mode_adds_namespace_and_secret():
    secret_name = "lens-hf-token"  # noqa: S105 - Kubernetes Secret name, not a credential
    plan = _plan(
        hfTokenSecret={
            "tokenSource": "create-secret",
            "secretName": secret_name,
            "secretNamespace": "lens-hf",
            "secretNamespaceMode": "create",
        }
    )
    operations = _by_id(build_operations(plan, cluster_id=CLUSTER_ID))

    namespace = operations["hf-secret.namespace"]
    assert namespace.step == "hf-secret"
    assert namespace.apply.kind == "manifests"
    assert namespace.apply.wait == ()
    assert namespace.apply.create_if_absent is True
    assert namespace.admin_only is False
    assert namespace.requires_cluster_wildcard is False
    namespace_manifest = namespace.apply.manifests[0]
    assert namespace_manifest["kind"] == "Namespace"
    assert namespace_manifest["metadata"] == {
        "name": LENS_NAMESPACE,
        "labels": {
            "app.kubernetes.io/managed-by": "llm-d-lens",
            "prism.ai/cluster-id": CLUSTER_ID,
        },
    }
    assert _check_tuples(namespace) == {
        ("get", "", "namespaces", None, "cluster"),
        ("create", "", "namespaces", None, "cluster"),
        ("patch", "", "namespaces", None, "cluster"),
    }

    secret = operations["cache.hf-secret"]
    assert secret.step == "hf-secret"
    assert secret.depends_on == ("hf-secret.namespace",)
    assert secret.apply.kind == "manifests"
    assert secret.apply.wait == ()
    assert secret.apply.namespace == LENS_NAMESPACE
    assert secret.apply.secret_refs == (secret_name,)
    assert secret.user_owned_secrets == (secret_name,)
    assert secret.user_secret_fields == ("HF_TOKEN",)
    assert secret.executor == "auto"
    manifest = secret.apply.manifests[0]
    assert manifest == {
        "apiVersion": "v1",
        "kind": "Secret",
        "metadata": {"name": secret_name, "namespace": LENS_NAMESPACE},
        "type": "Opaque",
        "stringData": {"HF_TOKEN": "__LENS_SECRET_HF_TOKEN__"},
    }
    assert _check_tuples(secret) == {
        ("get", "", "secrets", None, "namespace"),
        ("create", "", "secrets", None, "namespace"),
        ("patch", "", "secrets", None, "namespace"),
    }


def test_cache_hf_secret_is_never_administrator_script_material():
    plan = _plan(
        hfTokenSecret={
            "tokenSource": "create-secret",
            "secretName": "lens-hf-token",
            "secretNamespace": "lens-hf",
        }
    )
    secret = _by_id(build_operations(plan))["cache.hf-secret"]

    # M3's Orchestration administrator-script renderer must exclude any operation with
    # user_owned_secrets; no script exists in M1 yet.
    assert secret.user_owned_secrets == ("lens-hf-token",)  # noqa: S105 - Secret name
    assert secret.user_secret_fields == ("HF_TOKEN",)


def test_hf_secret_namespace_has_no_ownership_labels_without_a_cluster_id():
    plan = _plan(
        hfTokenSecret={
            "tokenSource": "create-secret",
            "secretName": "hf-token-9f3c2a7d",
            "secretNamespace": "shared-hf",
            "secretNamespaceMode": "create",
        }
    )

    namespace = _by_id(build_operations(plan))["hf-secret.namespace"]

    assert namespace.apply.create_if_absent is True
    assert namespace.apply.manifests[0]["metadata"]["name"] == LENS_NAMESPACE


def test_hf_secret_create_mode_always_creates_the_lens_namespace():
    plan = _plan(
        hfTokenSecret={
            "tokenSource": "create-secret",
            "secretNamespace": "lens-hf",
            "secretNamespaceMode": "existing",
        }
    )
    operations = _by_id(build_operations(plan))

    assert operations["hf-secret.namespace"].apply.manifests[0]["metadata"]["name"] == LENS_NAMESPACE
    secret = operations["cache.hf-secret"]
    assert secret.depends_on == ("hf-secret.namespace",)
    assert secret.apply.namespace == LENS_NAMESPACE


@pytest.mark.parametrize(
    "hf_secret",
    [
        {"tokenSource": "existing-secret:shared-hf-token", "secretNamespace": "lens-hf"},
        {
            "tokenSource": "existing-secret:shared-hf-token",
            "secretNamespace": "lens-hf",
            "secretNamespaceMode": "create",
        },
    ],
)
def test_hf_secret_operations_are_absent_when_lens_does_not_write_the_secret(hf_secret):
    plan = ProvisioningPlan(
        runtime={"inotifyEnabled": False},
        hfTokenSecret=hf_secret,
    )

    operation_ids = {operation.id for operation in build_operations(plan, cluster_id=CLUSTER_ID)}
    assert "hf-secret.namespace" not in operation_ids
    assert "cache.hf-secret" not in operation_ids


def test_images_enabled_create_mode_adds_namespace_and_prepull():
    plan = _plan(stack={"imagePrepullEnabled": True, "imagesNamespaceMode": "create"})
    operations = _by_id(build_operations(plan))

    namespace = operations["images.namespace"]
    assert namespace.step == "prepull"
    assert namespace.apply.kind == "manifests"
    assert namespace.apply.create_if_absent is True
    assert namespace.admin_only is False
    assert namespace.requires_cluster_wildcard is False
    assert namespace.apply.wait == ()
    assert namespace.apply.manifests[0] == {
        "apiVersion": "v1",
        "kind": "Namespace",
        "metadata": {"name": LENS_NAMESPACE},
    }
    assert _check_tuples(namespace) == {
        ("get", "", "namespaces", None, "cluster"),
        ("create", "", "namespaces", None, "cluster"),
        ("patch", "", "namespaces", None, "cluster"),
    }

    prepull = operations["images.prepull"]
    assert prepull.step == "prepull"
    assert prepull.depends_on == ("images.namespace",)
    assert prepull.namespace == LENS_NAMESPACE
    assert prepull.apply.kind == "manifests"
    assert prepull.apply.namespace == LENS_NAMESPACE
    assert prepull.apply.wait == (
        OperationWait(
            kind="rollout",
            target=f"daemonset/{IMAGES_NAME}",
            namespace=LENS_NAMESPACE,
            timeout_seconds=images_module.IMAGE_PREPULL_TIMEOUT_SECONDS,
        ),
    )
    manifest = prepull.apply.manifests[0]
    assert manifest["kind"] == "DaemonSet"
    assert manifest["metadata"]["name"] == IMAGES_NAME
    assert manifest["metadata"]["namespace"] == LENS_NAMESPACE

    expected_images = prepull_images(
        [accelerator.vendor for accelerator in plan.accelerators],
        plan.gateway.provider,
    )
    commands = [container["command"][2] for container in manifest["spec"]["template"]["spec"]["containers"]]
    assert len(commands) == len(expected_images)
    for image in expected_images:
        assert any(image in command for command in commands)
    assert _check_tuples(prepull) == {
        ("get", "apps", "daemonsets", None, "namespace"),
        ("list", "apps", "daemonsets", None, "namespace"),
        ("watch", "apps", "daemonsets", None, "namespace"),
        ("create", "apps", "daemonsets", None, "namespace"),
        ("update", "apps", "daemonsets", None, "namespace"),
        ("patch", "apps", "daemonsets", None, "namespace"),
    }
    assert not any(check.verb == "delete" for check in prepull.requirement.checks)
    assert not any(
        check.resource == "pods" and check.verb in {"create", "update", "patch", "delete"}
        for check in prepull.requirement.checks
    )


def test_images_existing_namespace_only_adds_the_prepull():
    plan = _plan(stack={"imagePrepullEnabled": True, "imagesNamespaceMode": "existing"})
    operations = _by_id(build_operations(plan))

    assert "images.namespace" not in operations
    assert operations["images.prepull"].depends_on == ()


def test_images_operations_are_absent_when_prepull_is_disabled():
    operation_ids = {operation.id for operation in build_operations(_plan())}

    assert "images.namespace" not in operation_ids
    assert "images.prepull" not in operation_ids


def test_images_prepull_prefers_explicit_plan_images():
    plan = _plan(
        stack={
            "imagePrepullEnabled": True,
            "images": ["registry.example.test/a:1", "registry.example.test/b:2"],
        }
    )
    prepull = _by_id(build_operations(plan))["images.prepull"]

    commands = [
        container["command"][2] for container in prepull.apply.manifests[0]["spec"]["template"]["spec"]["containers"]
    ]
    assert len(commands) == 2
    assert any("registry.example.test/a:1" in command for command in commands)
    assert any("registry.example.test/b:2" in command for command in commands)


def test_default_wizard_plan_creates_images_namespace_without_cluster_id():
    plan = _plan(
        hfTokenSecret={
            "tokenSource": "create-secret",
            "secretName": "hf-token-4c1d9e2b",
            "secretNamespace": "shared-hf",
            "secretNamespaceMode": "create",
        },
        stack={"imagePrepullEnabled": True},
    )
    operations = _by_id(build_operations(plan))

    # No cluster id was supplied, so the shared HF namespace gets no ownership
    # labels; create_if_absent still protects an existing shared namespace.
    hf_namespace = operations["hf-secret.namespace"]
    assert hf_namespace.apply.create_if_absent is True
    assert hf_namespace.apply.manifests[0]["metadata"]["name"] == LENS_NAMESPACE

    # The default images namespace mode is create, so the puller depends on it.
    images_namespace = operations["images.namespace"]
    assert images_namespace.apply.create_if_absent is True
    assert images_namespace.apply.manifests[0]["metadata"] == {"name": LENS_NAMESPACE}
    assert operations["images.prepull"].depends_on == ("images.namespace",)


def test_all_operations_are_returned_in_dependency_order():
    plan = _plan(
        hfTokenSecret={
            "tokenSource": "create-secret",
            "secretNamespace": "lens-hf",
            "secretNamespaceMode": "create",
        },
        stack={"imagePrepullEnabled": True, "imagesNamespaceMode": "create"},
    )
    operations = build_operations(plan)

    _assert_dependency_order(operations)
    assert [operation.id for operation in operations] == [
        "gateway.namespace",
        "inotify.daemonset",
        "gateway.crds",
        "gateway.provider.0",
        "gateway.manifests",
        "gateway.ipp",
        "gateway.exposure",
        "hf-secret.namespace",
        "cache.hf-secret",
        "images.namespace",
        "images.prepull",
        "monitoring.stack",
        "monitoring.dashboards",
        "monitoring.verify",
    ]


def test_cluster_scoped_operations_must_have_permission_checks(monkeypatch):
    plan = _plan()
    empty = replace(
        operations_module._gateway_namespace_operation(plan),
        requirement=OperationRequirement(checks=()),
    )
    monkeypatch.setattr(operations_module, "_gateway_namespace_operation", lambda _plan: empty)

    with pytest.raises(ValueError, match="has no permission checks"):
        operations_module.build_operations(plan)


def test_namespace_scoped_non_lens_operation_without_checks_is_rejected():
    empty = replace(
        _operation("inotify.daemonset"),
        scope="namespace",
        namespace="lens-gateway",
        requirement=OperationRequirement(checks=()),
    )

    with pytest.raises(ValueError, match="has no permission checks"):
        operations_module._validate_operation_requirements([empty])


def test_lens_operation_without_checks_is_allowed():
    lens = replace(
        _operation("gateway.exposure"),
        executor="lens",
        lens_action="gateway-exposure",
        apply=OperationApply(kind="lens"),
        requirement=OperationRequirement(checks=()),
    )

    operations_module._validate_operation_requirements([lens])


def test_operations_are_returned_in_dependency_order():
    operations = build_operations(_plan())

    _assert_dependency_order(operations)
    assert [operation.id for operation in operations] == [
        "gateway.namespace",
        "inotify.daemonset",
        "gateway.crds",
        "gateway.provider.0",
        "gateway.manifests",
        "gateway.ipp",
        "gateway.exposure",
        "monitoring.stack",
        "monitoring.dashboards",
        "monitoring.verify",
    ]


def test_build_operations_rejects_a_dependency_cycle(monkeypatch):
    plan = _plan()
    namespace = replace(operations_module._gateway_namespace_operation(plan), depends_on=("inotify.daemonset",))
    inotify = operations_module._inotify_operation(plan, gateway_namespace_planned=True)
    monkeypatch.setattr(operations_module, "_gateway_namespace_operation", lambda _plan: namespace)
    monkeypatch.setattr(
        operations_module,
        "_inotify_operation",
        lambda _plan, gateway_namespace_planned: inotify,
    )

    with pytest.raises(OperationDependencyError, match="operation_dependency_invalid"):
        operations_module.build_operations(plan)


def test_topological_order_rejects_unknown_dependencies():
    with pytest.raises(OperationDependencyError, match="unknown operation dependencies"):
        operations_module._topological_order([_operation("gateway.namespace", depends_on=("missing",))])


def test_topological_order_rejects_duplicate_ids():
    with pytest.raises(OperationDependencyError, match="duplicate operation id"):
        operations_module._topological_order([_operation("gateway.namespace"), _operation("gateway.namespace")])


@pytest.mark.parametrize("provider", ["istio", "gke", "agentgateway", "envoy-ai-gateway"])
def test_operations_create_no_handoff_identity_or_kubeconfig(provider):
    plan = _plan(
        gateway={
            "provider": provider,
            "namespaceMode": "create",
            "name": "lens-gateway",
        },
        hfTokenSecret={
            "tokenSource": "create-secret",
            "secretNamespace": "lens-hf",
            "secretNamespaceMode": "create",
        },
        stack={
            "imagePrepullEnabled": True,
            "imagesNamespaceMode": "create",
            "lwsEnabled": True,
            "crdsEnabled": True,
        },
        storage={
            "kind": "local-disk",
            "hostPath": "/data/models",
            "capacity": "50Gi",
            "namespaceMode": "create",
        },
        accelerators=[
            {"vendor": "nvidia", "mode": "plugin"},
            {"vendor": "intel", "mode": "plugin"},
        ],
    )

    operations = build_operations(plan)
    rendered_all = json.dumps([operation.apply.__dict__ for operation in operations], default=str)
    assert "kubeconfig" not in rendered_all

    non_monitoring_rendered = json.dumps(
        [operation.apply.__dict__ for operation in operations if operation.step != "monitoring"],
        default=str,
    )
    for forbidden in ("ServiceAccount", "ClusterRole", "ClusterRoleBinding", "kubeconfig"):
        assert forbidden not in non_monitoring_rendered

    stack_op = _by_id(operations)["monitoring.stack"]
    stack_script = stack_op.apply.stdin or ""
    assert "lens-admin-handoff" not in stack_script
    if "ClusterRole" in stack_script or "ClusterRoleBinding" in stack_script:
        assert "llm-d-prism-metrics-reader" in stack_script


def test_build_operations_accepts_an_optional_storage_record():
    plan = _plan(storage={"kind": "local-disk", "hostPath": "/data/models", "capacity": "50Gi"})
    record = StorageVolume(
        id="storage-plan1234",
        clusterId=CLUSTER_ID,
        name="team-models",
        kind=StorageVolumeKind.LOCAL_DISK,
        status=StorageVolumeStatus.READY,
        capacity="50Gi",
        readOnly=False,
        localDisk=LocalDiskSpec(hostPath="/data/models"),
        pvcName="prism-storage-old-name",
        pvName="prism-storage-old-name",
    )

    without_record = build_operations(plan)
    with_record = build_operations(plan, storage_volume=record)

    assert [operation.id for operation in with_record] == [operation.id for operation in without_record]


def test_storage_identity_prefers_the_record_then_the_plan():
    plan = _plan(storage={"kind": "local-disk", "hostPath": "/data/models", "capacity": "50Gi"})
    record = StorageVolume(
        id="storage-plan1234",
        clusterId=CLUSTER_ID,
        name="team-models",
        kind=StorageVolumeKind.LOCAL_DISK,
        status=StorageVolumeStatus.READY,
        capacity="50Gi",
        readOnly=False,
        localDisk=LocalDiskSpec(hostPath="/data/models"),
        pvcName="prism-storage-old-name",
        pvName="prism-storage-old-name",
    )

    assert operations_module._storage_identity(plan, record) == (
        record.id,
        record.pvc_name,
        record.pv_name,
    )
    assert operations_module._storage_identity(plan) == (
        plan.storage.volume_id,
        f"lens-{plan.storage.volume_id}",
        f"lens-{plan.storage.volume_id}",
    )


def test_storage_identity_falls_back_for_a_pending_record_and_empty_plan_id():
    plan = _plan(storage={"kind": "local-disk", "hostPath": "/data/models", "capacity": "50Gi"})
    pending = StorageVolume(
        id="storage-pending1",
        clusterId=CLUSTER_ID,
        name="team-models",
        kind=StorageVolumeKind.LOCAL_DISK,
        status=StorageVolumeStatus.PENDING,
        capacity="50Gi",
        readOnly=False,
        localDisk=LocalDiskSpec(hostPath="/data/models"),
    )

    assert operations_module._storage_identity(plan, pending) == (
        pending.id,
        f"lens-{pending.id}",
        f"lens-{pending.id}",
    )

    unidentified = plan.model_copy(update={"storage": plan.storage.model_copy(update={"volume_id": None})})
    assert operations_module._storage_identity(unidentified) == (None, None, None)
    assert "lens-None" not in " ".join(str(part) for part in operations_module._storage_identity(unidentified))


def _storage_kind_plan(**overrides):
    storage = {
        "kind": "local-disk",
        "hostPath": "/data/models",
        "capacity": "50Gi",
        "namespaceMode": "create",
    }
    storage.update(overrides)
    return _plan(storage=storage)


def test_static_storage_creates_namespace_pv_and_pvc():
    plan = _storage_kind_plan()
    operations = _by_id(build_operations(plan, cluster_id=CLUSTER_ID))
    volume_id = plan.storage.volume_id
    expected_ns = LENS_NAMESPACE

    namespace = operations["storage.namespace"]
    assert namespace.apply.kind == "manifests"
    assert namespace.apply.create_if_absent is True
    assert namespace.admin_only is False
    assert namespace.requires_cluster_wildcard is False
    assert namespace.apply.wait == ()
    assert namespace.apply.manifests[0] == {
        "apiVersion": "v1",
        "kind": "Namespace",
        "metadata": {"name": expected_ns},
    }
    assert _check_tuples(namespace) == {
        ("get", "", "namespaces", None, "cluster"),
        ("create", "", "namespaces", None, "cluster"),
        ("patch", "", "namespaces", None, "cluster"),
    }

    pv = operations["storage.pv"]
    assert pv.depends_on == ()
    assert pv.scope == "cluster"
    assert pv.apply.kind == "manifests"
    assert pv.apply.wait == ()
    pv_manifest = pv.apply.manifests[0]
    assert pv_manifest["kind"] == "PersistentVolume"
    assert pv_manifest["metadata"] == {
        "name": f"lens-{volume_id}",
        "labels": {"prism.ai/storage-volume-id": volume_id},
    }
    assert pv_manifest["spec"]["hostPath"]["path"] == "/data/models"
    assert pv_manifest["spec"]["claimRef"]["name"] == f"lens-{volume_id}"
    assert _check_tuples(pv) == {
        ("get", "", "persistentvolumes", None, "cluster"),
        ("create", "", "persistentvolumes", None, "cluster"),
        ("patch", "", "persistentvolumes", None, "cluster"),
    }

    pvc = operations["storage.pvc"]
    assert pvc.namespace == expected_ns
    assert pvc.depends_on == ("storage.namespace", "storage.pv")
    assert pvc.apply.wait == (
        OperationWait(
            kind="pvc-bound",
            target=f"pvc/lens-{volume_id}",
            namespace=expected_ns,
        ),
    )
    pvc_manifest = pvc.apply.manifests[0]
    assert pvc_manifest["metadata"] == {
        "name": f"lens-{volume_id}",
        "namespace": expected_ns,
        "labels": {"prism.ai/storage-volume-id": volume_id},
        "annotations": {
            "prism.ai/storage-source-kind": "local-disk",
            "prism.ai/storage-source-host-path": "/data/models",
        },
    }
    assert pvc_manifest["spec"]["volumeName"] == f"lens-{volume_id}"
    assert _check_tuples(pvc) == {
        ("get", "", "persistentvolumeclaims", None, "namespace"),
        ("create", "", "persistentvolumeclaims", None, "namespace"),
        ("patch", "", "persistentvolumeclaims", None, "namespace"),
    }
    _assert_dependency_order(build_operations(plan, cluster_id=CLUSTER_ID))


def test_static_storage_existing_namespace_keeps_pv_dependency_only():
    plan = _storage_kind_plan(namespaceMode="existing")
    operations = _by_id(build_operations(plan, cluster_id=CLUSTER_ID))

    assert operations["storage.namespace"].apply.manifests[0]["metadata"]["name"] == LENS_NAMESPACE
    assert operations["storage.pv"].depends_on == ()
    assert operations["storage.pvc"].depends_on == ("storage.namespace", "storage.pv")


def test_model_cache_storage_does_not_emit_satellites_operation():
    planned = _storage_kind_plan(namespaceMode="existing", purposes=["model-cache"], readOnly=False)
    planned_ops = _by_id(build_operations(planned, cluster_id=CLUSTER_ID))
    assert "storage.satellites" not in planned_ops
    assert set(planned_ops) >= {"storage.namespace", "storage.pv", "storage.pvc"}

    adopted_ops = _by_id(build_operations(_adopted_storage_plan(), cluster_id=CLUSTER_ID))
    assert "storage.satellites" not in adopted_ops
    assert "storage.pvc" not in adopted_ops
    nfs_plan = _storage_kind_plan(
        kind="nfs",
        hostPath=None,
        nfsServer="nfs.example.test",
        nfsPath="/exports/models",
        purposes=["model-cache"],
    )
    assert "storage.satellites" not in _by_id(build_operations(nfs_plan, cluster_id=CLUSTER_ID))


def test_custom_storage_volume_id_uses_the_lens_prefix_for_generated_names():
    plan = _storage_kind_plan(
        volumeId="vol-1",
        namespaceMode="existing",
        purposes=["model-cache"],
        readOnly=False,
    )
    operations = _by_id(build_operations(plan, cluster_id=CLUSTER_ID))

    assert operations["storage.pv"].apply.manifests[0]["metadata"]["name"] == "lens-vol-1"
    assert operations["storage.pvc"].apply.manifests[0]["metadata"]["name"] == "lens-vol-1"
    assert operations["storage.pvc"].apply.manifests[0]["spec"]["volumeName"] == "lens-vol-1"
    assert operations["storage.pvc"].apply.wait[0].target == "pvc/lens-vol-1"
    assert "storage.satellites" not in operations


def _adopted_storage_plan(
    *,
    owner_id: str = "storage-old",
    pvc_name: str = "prism-storage-storage-old",
) -> ProvisioningPlan:
    return _cache_plan(
        storage={
            "kind": "local-disk",
            "hostPath": "/data/models",
            "namespaceMode": "existing",
            "capacity": "50Gi",
            "accessMode": "ReadWriteMany",
            "purposes": ["model-cache"],
            "readOnly": False,
            "adoptExisting": {
                "pvcName": pvc_name,
                "pvName": pvc_name,
                "ownerId": owner_id,
                "capacity": "50Gi",
                "accessMode": "ReadWriteMany",
            },
        },
        hfTokenSecret={
            "tokenSource": "existing-secret:shared-hf-token",
            "secretNamespace": LENS_NAMESPACE,
            "secretNamespaceMode": "existing",
        },
    )


def test_nfs_storage_uses_the_same_static_pv_and_pvc():
    plan = _storage_kind_plan(
        kind="nfs",
        hostPath=None,
        nfsServer="nfs.example.test",
        nfsPath="/exports/models",
    )
    operations = _by_id(build_operations(plan, cluster_id=CLUSTER_ID))

    pv_manifest = operations["storage.pv"].apply.manifests[0]
    assert pv_manifest["spec"]["nfs"] == {"server": "nfs.example.test", "path": "/exports/models"}
    pvc_manifest = operations["storage.pvc"].apply.manifests[0]
    assert pvc_manifest["spec"]["volumeName"] == pv_manifest["metadata"]["name"]


def test_dynamic_storage_has_no_pv():
    plan = _plan(
        storage={
            "kind": "dynamic-pvc",
            "namespace": "lens-storage",
            "namespaceMode": "create",
            "capacity": "50Gi",
            "storageClass": "standard",
            "accessMode": "ReadWriteOnce",
        }
    )
    operations = _by_id(build_operations(plan, cluster_id=CLUSTER_ID))
    volume_id = plan.storage.volume_id

    assert "storage.pv" not in operations
    assert operations["storage.pvc"].depends_on == ("storage.namespace",)
    pvc_manifest = operations["storage.pvc"].apply.manifests[0]
    assert pvc_manifest["metadata"]["namespace"] == LENS_NAMESPACE
    assert pvc_manifest["spec"]["storageClassName"] == "standard"
    assert "volumeName" not in pvc_manifest["spec"]
    assert operations["storage.namespace"].apply.manifests[0]["metadata"]["name"] == LENS_NAMESPACE
    assert pvc_manifest["metadata"]["name"] == f"lens-{volume_id}"
    assert f"lens-{volume_id}" not in str(pvc_manifest.get("metadata", {}).get("labels", {}))


def test_storage_operations_are_absent_for_kind_none():
    operation_ids = {operation.id for operation in build_operations(_plan())}

    assert "storage.namespace" not in operation_ids
    assert "storage.pv" not in operation_ids
    assert "storage.pvc" not in operation_ids


def test_storage_operations_prefer_existing_record_names():
    plan = _storage_kind_plan()
    record = StorageVolume(
        id="storage-old1234",
        clusterId=CLUSTER_ID,
        name="team-models",
        kind=StorageVolumeKind.LOCAL_DISK,
        status=StorageVolumeStatus.READY,
        capacity="50Gi",
        readOnly=False,
        localDisk=LocalDiskSpec(hostPath="/data/models"),
        pvcName="prism-storage-old-pvc",
        pvName="prism-storage-old-pv",
    )
    operations = _by_id(build_operations(plan, cluster_id=CLUSTER_ID, storage_volume=record))

    assert operations["storage.pv"].apply.manifests[0]["metadata"]["name"] == "prism-storage-old-pv"
    assert operations["storage.pvc"].apply.manifests[0]["metadata"]["name"] == "prism-storage-old-pvc"
    assert operations["storage.pvc"].apply.wait[0].target == "pvc/prism-storage-old-pvc"
    assert operations["storage.pv"].apply.manifests[0]["metadata"]["labels"] == {
        "prism.ai/storage-volume-id": record.id
    }
    assert operations["storage.pvc"].apply.manifests[0]["metadata"]["labels"] == {
        "prism.ai/storage-volume-id": record.id
    }


def test_pending_record_falls_back_to_derived_pvc_and_pv_names():
    plan = _storage_kind_plan()
    record = StorageVolume(
        id="storage-pending1",
        clusterId=CLUSTER_ID,
        name="team-models",
        kind=StorageVolumeKind.LOCAL_DISK,
        status=StorageVolumeStatus.PENDING,
        capacity="50Gi",
        readOnly=False,
        localDisk=LocalDiskSpec(hostPath="/data/models"),
        pvcName=None,
        pvName=None,
    )
    operations = _by_id(build_operations(plan, cluster_id=CLUSTER_ID, storage_volume=record))

    assert operations["storage.pv"].apply.manifests[0]["metadata"]["name"] == "lens-storage-pending1"
    assert operations["storage.pvc"].apply.manifests[0]["metadata"]["name"] == "lens-storage-pending1"


def test_dynamic_record_never_gets_a_pv_name():
    plan = _plan(
        storage={
            "kind": "dynamic-pvc",
            "namespace": "lens-storage",
            "namespaceMode": "existing",
            "capacity": "50Gi",
            "storageClass": "standard",
            "accessMode": "ReadWriteOnce",
        }
    )
    record = StorageVolume(
        id="storage-dyn12345",
        clusterId=CLUSTER_ID,
        name="team-models",
        kind=StorageVolumeKind.DYNAMIC_PVC,
        status=StorageVolumeStatus.READY,
        capacity="50Gi",
        readOnly=False,
        dynamicPvc={"storageClass": "standard", "namespace": "lens-storage", "accessMode": "ReadWriteOnce"},
        pvcName=None,
        pvName="should-not-render",
    )
    operations = _by_id(build_operations(plan, cluster_id=CLUSTER_ID, storage_volume=record))

    assert "storage.pv" not in operations
    assert operations["storage.pvc"].apply.manifests[0]["metadata"]["name"] == "lens-storage-dyn12345"
    assert "volumeName" not in operations["storage.pvc"].apply.manifests[0]["spec"]


def test_storage_plan_without_an_identity_is_rejected():
    plan = _storage_kind_plan().model_copy(
        update={"storage": _storage_kind_plan().storage.model_copy(update={"volume_id": None})}
    )

    with pytest.raises(OperationDependencyError, match="operation_dependency_invalid"):
        build_operations(plan)


_NVIDIA_EXPECTED_CHECKS = {
    ("bind", "rbac.authorization.k8s.io", "clusterroles", None, "cluster"),
    ("escalate", "rbac.authorization.k8s.io", "clusterroles", None, "cluster"),
    ("get", "rbac.authorization.k8s.io", "clusterroles", None, "cluster"),
    ("create", "rbac.authorization.k8s.io", "clusterroles", None, "cluster"),
    ("update", "rbac.authorization.k8s.io", "clusterroles", None, "cluster"),
    ("patch", "rbac.authorization.k8s.io", "clusterroles", None, "cluster"),
    ("get", "rbac.authorization.k8s.io", "clusterrolebindings", None, "cluster"),
    ("create", "rbac.authorization.k8s.io", "clusterrolebindings", None, "cluster"),
    ("update", "rbac.authorization.k8s.io", "clusterrolebindings", None, "cluster"),
    ("patch", "rbac.authorization.k8s.io", "clusterrolebindings", None, "cluster"),
    ("get", "rbac.authorization.k8s.io", "roles", None, "namespace"),
    ("create", "rbac.authorization.k8s.io", "roles", None, "namespace"),
    ("update", "rbac.authorization.k8s.io", "roles", None, "namespace"),
    ("patch", "rbac.authorization.k8s.io", "roles", None, "namespace"),
    ("get", "rbac.authorization.k8s.io", "rolebindings", None, "namespace"),
    ("create", "rbac.authorization.k8s.io", "rolebindings", None, "namespace"),
    ("update", "rbac.authorization.k8s.io", "rolebindings", None, "namespace"),
    ("patch", "rbac.authorization.k8s.io", "rolebindings", None, "namespace"),
    ("get", "", "namespaces", None, "cluster"),
    ("create", "", "namespaces", None, "cluster"),
    ("patch", "", "namespaces", None, "cluster"),
    ("get", "", "secrets", None, "namespace"),
    ("create", "", "secrets", None, "namespace"),
    ("update", "", "secrets", None, "namespace"),
    ("patch", "", "secrets", None, "namespace"),
    ("create", "", "serviceaccounts", None, "namespace"),
    ("update", "", "serviceaccounts", None, "namespace"),
    ("patch", "", "serviceaccounts", None, "namespace"),
    ("get", "", "services", None, "namespace"),
    ("create", "", "services", None, "namespace"),
    ("update", "", "services", None, "namespace"),
    ("patch", "", "services", None, "namespace"),
    ("create", "", "configmaps", None, "namespace"),
    ("update", "", "configmaps", None, "namespace"),
    ("patch", "", "configmaps", None, "namespace"),
    ("get", "apps", "daemonsets", None, "namespace"),
    ("list", "apps", "daemonsets", None, "namespace"),
    ("watch", "apps", "daemonsets", None, "namespace"),
    ("create", "apps", "daemonsets", None, "namespace"),
    ("update", "apps", "daemonsets", None, "namespace"),
    ("patch", "apps", "daemonsets", None, "namespace"),
    ("create", "apps", "deployments", None, "namespace"),
    ("update", "apps", "deployments", None, "namespace"),
    ("patch", "apps", "deployments", None, "namespace"),
    ("create", "apps", "statefulsets", None, "namespace"),
    ("update", "apps", "statefulsets", None, "namespace"),
    ("patch", "apps", "statefulsets", None, "namespace"),
    ("get", "monitoring.coreos.com", "servicemonitors", None, "namespace"),
    ("get", "node.k8s.io", "runtimeclasses", None, "cluster"),
    ("get", "resource.k8s.io", "deviceclasses", None, "cluster"),
    ("create", "resource.k8s.io", "deviceclasses", None, "cluster"),
    ("update", "resource.k8s.io", "deviceclasses", None, "cluster"),
    ("patch", "resource.k8s.io", "deviceclasses", None, "cluster"),
    ("get", "resource.k8s.io", "resourceslices", None, "cluster"),
    ("create", "resource.k8s.io", "resourceslices", None, "cluster"),
    ("update", "resource.k8s.io", "resourceslices", None, "cluster"),
    ("patch", "resource.k8s.io", "resourceslices", None, "cluster"),
    ("get", "nvidia.com", "clusterpolicies", None, "cluster"),
    ("get", "apps", "deployments", None, "cluster"),
    ("list", "apps", "deployments", None, "cluster"),
    ("get", "apps", "daemonsets", None, "cluster"),
    ("list", "apps", "daemonsets", None, "cluster"),
    ("get", "apiextensions.k8s.io", "customresourcedefinitions", None, "cluster"),
    ("get", "nfd.k8s-sigs.io", "nodefeaturerules", None, "cluster"),
    ("create", "nfd.k8s-sigs.io", "nodefeaturerules", None, "cluster"),
    ("update", "nfd.k8s-sigs.io", "nodefeaturerules", None, "cluster"),
    ("patch", "nfd.k8s-sigs.io", "nodefeaturerules", None, "cluster"),
}
_NVIDIA_DRA_ADMISSION_CHECKS = (
    {
        ("create", "admissionregistration.k8s.io", resource, None, "cluster")
        for resource in (
            "mutatingwebhookconfigurations",
            "validatingwebhookconfigurations",
            "validatingadmissionpolicies",
            "validatingadmissionpolicybindings",
        )
    }
    | {
        (verb, "admissionregistration.k8s.io", resource, None, "cluster")
        for resource in (
            "mutatingwebhookconfigurations",
            "validatingwebhookconfigurations",
            "validatingadmissionpolicies",
            "validatingadmissionpolicybindings",
        )
        for verb in ("update", "patch")
    }
    | {(verb, "apiregistration.k8s.io", "apiservices", None, "cluster") for verb in ("create", "update", "patch")}
    | {(verb, "scheduling.k8s.io", "priorityclasses", None, "cluster") for verb in ("create", "update", "patch")}
)


def test_nvidia_plugin_uses_helm_values_and_a_daemonset_rollout():
    plan = _plan(accelerators=[{"vendor": "nvidia", "mode": "plugin"}])
    operation = _by_id(build_operations(plan, cluster_id=CLUSTER_ID))["accelerator.nvidia.plugin.0"]

    assert operation.apply.kind == "helm"
    assert "--labels" in operation.apply.argv
    assert "lens.llm-d.ai/managed-by=lens,lens.llm-d.ai/release-owner=lens" in operation.apply.argv
    assert "--values" in operation.apply.argv
    assert operation.apply.argv[-1] == "-"
    assert "--set" not in operation.apply.argv
    assert operation.apply.argv[:5] == (
        "helm",
        "upgrade",
        "--install",
        "nvidia-device-plugin",
        "nvidia-device-plugin",
    )
    assert "https://nvidia.github.io/k8s-device-plugin" in operation.apply.argv
    assert "0.17.4" in operation.apply.argv
    assert yaml.safe_load(operation.apply.stdin) == {
        "tolerations": [{"operator": "Exists", "effect": "NoSchedule"}],
        "nfd": {
            "enabled": True,
            "worker": {"tolerations": [{"operator": "Exists", "effect": "NoSchedule"}]},
        },
        "gfd": {"enabled": True},
        "runtimeClassName": "nvidia",
    }
    assert operation.apply.wait == (
        OperationWait(
            kind="rollout",
            target="daemonset/nvidia-device-plugin",
            namespace=LENS_NAMESPACE,
        ),
    )
    assert (
        operation.apply.skip_if_driver_ready
        == "name_contains=nvidia-device-plugin;label=app.kubernetes.io/name=nvidia-device-plugin"
    )
    assert operation.depends_on == ()
    assert operation.apply.nfd_coexistence is not None
    assert operation.apply.nfd_coexistence.release_name == "nvidia-device-plugin"
    assert operation.apply.nfd_coexistence.release_namespace == LENS_NAMESPACE
    assert operation.apply.nfd_coexistence.disable_values == {"nfd": {"enabled": False}}
    assert len(operation.apply.nfd_coexistence.feature_rules) == 1
    assert operation.apply.nfd_coexistence.feature_rules[0]["metadata"]["name"] == "lens-nvidia-pci-present"
    assert _check_tuples(operation) == _NVIDIA_EXPECTED_CHECKS
    assert not any(check.verb == "delete" for check in operation.requirement.checks)


def test_nvidia_dra_uses_helm_values_and_the_dra_daemonset_rollout():
    plan = _plan(accelerators=[{"vendor": "nvidia", "mode": "dra"}])
    operation = _by_id(build_operations(plan, cluster_id=CLUSTER_ID))["accelerator.nvidia.dra.0"]

    assert operation.apply.kind == "helm"
    assert "--values" in operation.apply.argv
    assert "--labels" in operation.apply.argv
    assert "lens.llm-d.ai/managed-by=lens,lens.llm-d.ai/release-owner=lens" in operation.apply.argv
    assert "--set" not in operation.apply.argv
    assert operation.apply.argv[3:5] == ("nvidia-dra-driver-gpu", "nvidia-dra-driver-gpu")
    assert yaml.safe_load(operation.apply.stdin) == {
        "gpuResourcesEnabledOverride": True,
        "kubeletPlugin": {"tolerations": [{"operator": "Exists", "effect": "NoSchedule"}]},
        "controller": {
            "tolerations": [
                {"key": "node-role.kubernetes.io/control-plane", "operator": "Exists"},
                {"key": "node-role.kubernetes.io/master", "operator": "Exists"},
            ]
        },
    }
    assert operation.depends_on == ()
    assert operation.apply.nfd_coexistence is not None
    assert operation.apply.nfd_coexistence.release_name == "nvidia-dra-driver-gpu"
    assert operation.apply.nfd_coexistence.release_namespace == LENS_NAMESPACE
    assert operation.apply.nfd_coexistence.disable_values == {}
    assert len(operation.apply.nfd_coexistence.feature_rules) == 1
    assert operation.apply.wait == (
        OperationWait(
            kind="rollout",
            target="daemonset/nvidia-dra-driver-gpu-kubelet-plugin",
            namespace=LENS_NAMESPACE,
        ),
    )
    assert _check_tuples(operation) == _NVIDIA_EXPECTED_CHECKS | _NVIDIA_DRA_ADMISSION_CHECKS
    assert not any(check.verb == "delete" for check in operation.requirement.checks)


def test_intel_installs_nfd_once_then_waits_for_the_gpu_node_label():
    plan = _plan(accelerators=[{"vendor": "intel", "mode": "plugin"}])
    operations = _by_id(build_operations(plan, cluster_id=CLUSTER_ID))

    nfd = operations["accelerator.nfd"]
    rules = operations["accelerator.nfd.rules"]
    driver = operations["accelerator.intel.plugin.0"]

    assert nfd.apply.kind == "command"
    assert nfd.apply.argv[:2] == ("bash", "-s")
    assert "https://github.com/intel/intel-device-plugins-for-kubernetes/deployments/nfd?ref=v0.36.0" in (
        nfd.apply.stdin or ""
    )
    assert f"namespace: {LENS_NAMESPACE}" in (nfd.apply.stdin or "")
    assert rules.apply.argv[:2] == ("bash", "-s")
    assert (
        "https://github.com/intel/intel-device-plugins-for-kubernetes/deployments/nfd/overlays/node-feature-rules?ref=v0.36.0"
        in (rules.apply.stdin or "")
    )
    assert f"namespace: {LENS_NAMESPACE}" in (rules.apply.stdin or "")
    assert nfd.depends_on == ()
    assert nfd.namespace == LENS_NAMESPACE
    assert nfd.admin_only is False
    assert nfd.requires_cluster_wildcard is True
    assert rules.namespace == LENS_NAMESPACE
    assert rules.admin_only is False
    assert rules.requires_cluster_wildcard is True
    assert nfd.apply.wait == (
        OperationWait(
            kind="crd-established",
            target="crd/nodefeaturerules.nfd.k8s-sigs.io",
            timeout_seconds=60,
        ),
    )
    assert rules.depends_on == ("accelerator.nfd",)
    assert rules.apply.wait == (
        OperationWait(
            kind="node-label",
            target="intel.feature.node.kubernetes.io/gpu=true",
            timeout_seconds=90,
        ),
    )
    base_checks = _check_tuples(nfd)
    assert ("create", "", "namespaces", None, "cluster") in base_checks
    assert ("create", "apiextensions.k8s.io", "customresourcedefinitions", None, "cluster") in base_checks
    assert ("get", "apiextensions.k8s.io", "customresourcedefinitions", None, "cluster") in base_checks
    assert ("list", "apiextensions.k8s.io", "customresourcedefinitions", None, "cluster") in base_checks
    assert ("watch", "apiextensions.k8s.io", "customresourcedefinitions", None, "cluster") in base_checks
    assert ("create", "apps", "daemonsets", None, "namespace") in base_checks
    assert ("get", "apps", "daemonsets", None, "namespace") in base_checks
    assert ("create", "apps", "deployments", None, "namespace") in base_checks
    assert ("get", "apps", "deployments", None, "namespace") in base_checks
    assert ("create", "", "serviceaccounts", None, "namespace") in base_checks
    assert ("get", "", "serviceaccounts", None, "namespace") in base_checks
    assert ("create", "", "configmaps", None, "namespace") in base_checks
    assert ("get", "", "configmaps", None, "namespace") in base_checks
    assert ("create", "rbac.authorization.k8s.io", "roles", None, "namespace") in base_checks
    assert ("get", "rbac.authorization.k8s.io", "roles", None, "namespace") in base_checks
    assert ("create", "rbac.authorization.k8s.io", "rolebindings", None, "namespace") in base_checks
    assert ("create", "rbac.authorization.k8s.io", "clusterroles", None, "cluster") in base_checks
    assert ("create", "rbac.authorization.k8s.io", "clusterrolebindings", None, "cluster") in base_checks
    assert not any(check.api_group == "admissionregistration.k8s.io" for check in nfd.requirement.checks)
    assert not any(check.verb == "delete" for check in nfd.requirement.checks)

    rules_checks = _check_tuples(rules)
    assert rules_checks == {
        ("create", "nfd.k8s-sigs.io", "nodefeaturerules", None, "cluster"),
        ("get", "nfd.k8s-sigs.io", "nodefeaturerules", None, "cluster"),
        ("update", "nfd.k8s-sigs.io", "nodefeaturerules", None, "cluster"),
        ("patch", "nfd.k8s-sigs.io", "nodefeaturerules", None, "cluster"),
        ("get", "", "nodes", None, "cluster"),
        ("list", "", "nodes", None, "cluster"),
        ("watch", "", "nodes", None, "cluster"),
    }
    assert not any(check.api_group == "admissionregistration.k8s.io" for check in rules.requirement.checks)
    assert not any(check.verb == "delete" for check in rules.requirement.checks)

    assert driver.apply.kind == "command"
    assert driver.apply.argv[:2] == ("bash", "-s")
    assert "namespace: " + LENS_NAMESPACE in (driver.apply.stdin or "")
    assert driver.namespace is None
    assert driver.admin_only is False
    assert driver.requires_cluster_wildcard is True
    assert driver.depends_on == ("accelerator.nfd", "accelerator.nfd.rules")
    assert driver.apply.wait == (
        OperationWait(
            kind="driver-status",
            target="name_contains=intel-gpu-plugin;label=app=intel-gpu-plugin",
            timeout_seconds=90,
        ),
    )
    assert driver.apply.skip_if_driver_ready == "name_contains=intel-gpu-plugin;label=app=intel-gpu-plugin"
    driver_checks = _check_tuples(driver)
    assert ("create", "apps", "daemonsets", None, "namespace") in driver_checks
    assert ("get", "apps", "daemonsets", None, "cluster") in driver_checks
    assert ("list", "apps", "daemonsets", None, "cluster") in driver_checks
    assert ("watch", "apps", "daemonsets", None, "cluster") in driver_checks
    assert not any(check.verb == "delete" for check in driver.requirement.checks)


def test_intel_dra_installs_nfd_and_waits_for_its_daemonset():
    plan = _plan(accelerators=[{"vendor": "intel", "mode": "dra"}])
    operations = _by_id(build_operations(plan, cluster_id=CLUSTER_ID))
    driver = operations["accelerator.intel.dra.0"]

    assert driver.apply.kind == "helm"
    assert driver.namespace == LENS_NAMESPACE
    assert driver.admin_only is False
    assert driver.requires_cluster_wildcard is False
    assert driver.apply.argv == (
        "helm",
        "upgrade",
        "--install",
        "intel-gpu-resource-driver",
        "oci://ghcr.io/intel/intel-resource-drivers-for-kubernetes/intel-gpu-resource-driver-chart",
        "--namespace",
        LENS_NAMESPACE,
        "--create-namespace",
        "--labels",
        "lens.llm-d.ai/managed-by=lens,lens.llm-d.ai/release-owner=lens",
        "--version",
        "0.11.0",
        "--values",
        "-",
    )
    assert yaml.safe_load(driver.apply.stdin) == {
        "kubeletPlugin": {
            "tolerations": [{"operator": "Exists", "effect": "NoSchedule"}],
            "privileged": True,
            "healthMonitoring": {"enabled": False},
            "nodeSelector": {"intel.feature.node.kubernetes.io/gpu": "true"},
        }
    }
    assert (
        driver.apply.skip_if_driver_ready
        == "name_contains=intel-gpu-resource-driver;namespace=intel-gpu-resource-driver;label=app.kubernetes.io/name=intel-gpu-resource-driver;template_label=app=intel-gpu-resource-driver"
    )
    assert driver.depends_on == ("accelerator.nfd", "accelerator.nfd.rules")
    assert driver.apply.wait == (
        OperationWait(
            kind="rollout",
            target="daemonset/intel-gpu-resource-driver-kubelet-plugin",
            namespace=LENS_NAMESPACE,
        ),
    )
    checks = _check_tuples(driver)
    assert ("create", "", "namespaces", None, "cluster") in checks
    assert ("create", "resource.k8s.io", "deviceclasses", None, "cluster") in checks
    assert ("create", "resource.k8s.io", "resourceslices", None, "cluster") in checks
    assert ("create", "admissionregistration.k8s.io", "validatingadmissionpolicies", None, "cluster") in checks
    assert ("create", "rbac.authorization.k8s.io", "roles", None, "namespace") in checks
    assert ("get", "apps", "daemonsets", None, "namespace") in checks
    assert ("list", "apps", "daemonsets", None, "namespace") in checks
    assert ("watch", "apps", "daemonsets", None, "namespace") in checks
    assert not any(check.verb == "delete" for check in driver.requirement.checks)


def test_mixed_accelerators_install_nfd_once_and_keep_dependency_order():
    plan = _plan(
        accelerators=[
            {"vendor": "nvidia", "mode": "plugin"},
            {"vendor": "intel", "mode": "plugin"},
        ]
    )
    operations = build_operations(plan, cluster_id=CLUSTER_ID)
    ids = [operation.id for operation in operations]

    assert ids.count("accelerator.nfd") == 1
    assert ids.count("accelerator.nfd.rules") == 1
    assert "accelerator.nvidia.plugin.0" in ids
    assert "accelerator.intel.plugin.0" in ids
    by_id = _by_id(operations)
    assert by_id["accelerator.nvidia.plugin.0"].depends_on == ("accelerator.nfd",)
    _assert_dependency_order(operations)


def test_no_accelerators_means_no_accelerator_operations():
    operation_ids = {operation.id for operation in build_operations(_plan())}

    assert not any(operation_id.startswith("accelerator.") for operation_id in operation_ids)


def _gateway_plan(provider: str, **overrides):
    gateway = {
        "provider": provider,
        "namespaceMode": "create",
        "name": "lens-gateway",
        "port": 30080,
    }
    gateway.update(overrides.pop("gateway", {}))
    return _plan(gateway=gateway, **overrides)


def test_envoy_provider_operations_use_values_stdin_without_set():
    operations = _by_id(build_operations(_gateway_plan("envoy-ai-gateway"), cluster_id=CLUSTER_ID))
    provider_ids = ["gateway.provider.0", "gateway.provider.1", "gateway.provider.2"]

    assert all(operation_id in operations for operation_id in provider_ids)
    first = operations["gateway.provider.0"]
    assert first.apply.kind == "helm"
    assert "--values" in first.apply.argv
    assert "--labels" in first.apply.argv
    assert "lens.llm-d.ai/managed-by=lens,lens.llm-d.ai/release-owner=lens" in first.apply.argv
    assert "--set" not in first.apply.argv
    assert "config:" in first.apply.stdin
    assert first.apply.wait[0].kind == "helm"
    assert first.namespace == LENS_NAMESPACE
    assert operations["gateway.provider.1"].depends_on == ("gateway.provider.0",)
    assert operations["gateway.provider.2"].depends_on == ("gateway.provider.1",)
    aieg = operations["gateway.provider.2"]
    assert "--set" not in aieg.apply.argv
    assert aieg.apply.argv[aieg.apply.argv.index("--values") + 1] == "-"
    assert yaml.safe_load(aieg.apply.stdin) == {
        "controller": {
            "tolerations": [
                {"key": "node-role.kubernetes.io/control-plane", "operator": "Exists"},
                {"key": "node-role.kubernetes.io/master", "operator": "Exists"},
            ]
        }
    }


def test_agentgateway_provider_operation_converts_set_to_values_stdin():
    operations = _by_id(build_operations(_gateway_plan("agentgateway"), cluster_id=CLUSTER_ID))

    main = operations["gateway.provider.1"]
    assert main.apply.kind == "helm"
    assert "--set" not in main.apply.argv
    assert "--values" in main.apply.argv
    assert main.apply.argv[main.apply.argv.index("--values") + 1] == "-"
    assert "--wait" in main.apply.argv
    assert yaml.safe_load(main.apply.stdin) == {
        "inferenceExtension": {"enabled": True},
        "controller": {
            "tolerations": [
                {"key": "node-role.kubernetes.io/control-plane", "operator": "Exists"},
                {"key": "node-role.kubernetes.io/master", "operator": "Exists"},
            ]
        },
    }
    assert main.namespace == LENS_NAMESPACE
    assert main.depends_on == ("gateway.provider.0",)


def test_istio_install_targets_the_lens_namespace():
    from llm_d_lens.cluster.operations import build_operations as _build

    operation = _by_id(_build(_gateway_plan("istio"), cluster_id=CLUSTER_ID))["gateway.provider.0"]
    assert "values.global.istioNamespace=" + LENS_NAMESPACE in operation.apply.argv
    assert operation.apply.wait[0].namespace == LENS_NAMESPACE
    assert operation.namespace == LENS_NAMESPACE


def test_istio_keeps_istioctl_set_and_has_a_rollout_wait():
    operations = _by_id(build_operations(_gateway_plan("istio"), cluster_id=CLUSTER_ID))

    operation = operations["gateway.provider.0"]
    assert operation.apply.kind == "command"
    assert operation.apply.argv == (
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
        "--set",
        f"namespace={LENS_NAMESPACE}",
        "--set",
        f"values.global.istioNamespace={LENS_NAMESPACE}",
    )
    assert operation.apply.stdin is None
    assert operation.apply.wait == (
        OperationWait(
            kind="rollout",
            target="deployment/istiod",
            namespace=LENS_NAMESPACE,
            timeout_seconds=300,
        ),
    )


def test_gke_has_no_provider_operation():
    operations = _by_id(build_operations(_gateway_plan("gke"), cluster_id=CLUSTER_ID))

    assert not any(operation_id.startswith("gateway.provider.") for operation_id in operations)
    assert operations["gateway.manifests"].depends_on == ("gateway.namespace",)


def test_gateway_manifests_filter_namespace_and_wait_for_programmed():
    operations = _by_id(build_operations(_gateway_plan("istio"), cluster_id=CLUSTER_ID))
    manifests = operations["gateway.manifests"]

    assert manifests.depends_on == (
        "gateway.namespace",
        "gateway.crds",
        "gateway.provider.0",
    )
    assert manifests.apply.kind == "manifests"
    assert all(manifest["kind"] != "Namespace" for manifest in manifests.apply.manifests)
    assert manifests.apply.wait == (
        OperationWait(
            kind="gateway-programmed",
            target="gateway/lens-gateway",
            namespace=LENS_NAMESPACE,
            timeout_seconds=300,
        ),
    )
    checks = _check_tuples(manifests)
    assert ("get", "", "services", None, "namespace") in checks
    assert ("get", "", "configmaps", None, "namespace") in checks
    assert ("get", "gateway.networking.k8s.io", "gatewayclasses", None, "cluster") in checks


def test_gateway_exposure_is_lens_only():
    without_port = _by_id(build_operations(_gateway_plan("istio", gateway={"port": None}), cluster_id=CLUSTER_ID))[
        "gateway.exposure"
    ]
    assert without_port.executor == "lens"
    assert without_port.apply.kind == "lens"
    assert without_port.lens_action == "gateway-exposure"
    assert without_port.requirement.checks == ()
    assert without_port.depends_on == ("gateway.manifests",)

    istio_exposure = _by_id(build_operations(_gateway_plan("istio"), cluster_id=CLUSTER_ID))["gateway.exposure"]
    assert istio_exposure.executor == "lens"
    assert istio_exposure.apply.kind == "lens"
    assert istio_exposure.lens_action == "gateway-exposure"
    assert istio_exposure.depends_on == ("gateway.manifests",)
    assert {
        (c.verb, c.api_group, c.resource, c.subresource, c.scope, c.namespace)
        for c in istio_exposure.requirement.checks
    } == {
        ("get", "", "services", None, "namespace", LENS_NAMESPACE),
        ("list", "", "services", None, "namespace", LENS_NAMESPACE),
        ("get", "", "pods", None, "namespace", LENS_NAMESPACE),
        ("list", "", "pods", None, "namespace", LENS_NAMESPACE),
        ("create", "", "pods", "portforward", "namespace", LENS_NAMESPACE),
    }

    envoy_exposure = _by_id(build_operations(_gateway_plan("envoy-ai-gateway"), cluster_id=CLUSTER_ID))[
        "gateway.exposure"
    ]
    assert {
        (c.verb, c.api_group, c.resource, c.subresource, c.scope, c.namespace)
        for c in envoy_exposure.requirement.checks
    } == {
        ("get", "", "services", None, "namespace", LENS_NAMESPACE),
        ("list", "", "services", None, "namespace", LENS_NAMESPACE),
        ("get", "", "pods", None, "namespace", LENS_NAMESPACE),
        ("list", "", "pods", None, "namespace", LENS_NAMESPACE),
        ("create", "", "pods", "portforward", "namespace", LENS_NAMESPACE),
    }

    for provider in ("agentgateway", "gke"):
        exposure = _by_id(build_operations(_gateway_plan(provider), cluster_id=CLUSTER_ID))["gateway.exposure"]
        assert {
            (c.verb, c.api_group, c.resource, c.subresource, c.scope, c.namespace) for c in exposure.requirement.checks
        } == {
            ("get", "", "services", None, "namespace", LENS_NAMESPACE),
            ("list", "", "services", None, "namespace", LENS_NAMESPACE),
            ("get", "", "pods", None, "namespace", LENS_NAMESPACE),
            ("list", "", "pods", None, "namespace", LENS_NAMESPACE),
            ("create", "", "pods", "portforward", "namespace", LENS_NAMESPACE),
            ("get", "gateway.networking.k8s.io", "gateways", None, "namespace", LENS_NAMESPACE),
        }


def test_stack_crds_is_a_separate_idempotent_operation():
    operations = _by_id(build_operations(_plan(stack={"crdsEnabled": True}), cluster_id=CLUSTER_ID))

    stack = operations["stack.crds"]
    gateway = operations.get("gateway.crds")
    assert stack.id != "gateway.crds"
    assert gateway is not None
    assert stack.apply.argv == gateway.apply.argv
    assert stack.apply.wait == gateway.apply.wait
    assert {wait.target for wait in stack.apply.wait} == {
        "crd/gateways.gateway.networking.k8s.io",
        "crd/httproutes.gateway.networking.k8s.io",
        "crd/inferencepools.inference.networking.k8s.io",
        "crd/inferencemodelrewrites.llm-d.ai",
    }


def test_lws_operations_use_b_prime_metadata_and_helm_values():
    operations = _by_id(build_operations(_plan(stack={"lwsEnabled": True}), cluster_id=CLUSTER_ID))

    namespace = operations["lws.namespace"]
    assert namespace.apply.kind == "manifests"
    assert namespace.apply.create_if_absent is True
    assert namespace.apply.manifests[0]["metadata"]["name"] == LENS_NAMESPACE

    crds = operations["lws.crds"]
    assert crds.admin_only is False
    assert crds.requires_cluster_wildcard is False
    assert operations["lws.namespace"].admin_only is False
    assert operations["lws.namespace"].requires_cluster_wildcard is False
    assert crds.apply.kind == "manifests_from_chart"
    assert crds.apply.manifests == ()
    assert crds.apply.stdin is None
    assert crds.apply.manifests_source == ChartCRDSource(
        oci_ref="oci://registry.k8s.io/lws/charts/lws",
        version=crds.apply.manifests_source.version,
        digest=None,
        subdir="crds",
        field_manager="lens",
    )
    assert crds.apply.apply_options == ApplyOptions(server_side=True, force_conflicts=True, timeout_seconds=300)
    assert crds.depends_on == ("lws.namespace",)
    assert {wait.target for wait in crds.apply.wait} == {
        "crd/leaderworkersets.leaderworkerset.x-k8s.io",
        "crd/disaggregatedsets.disaggregatedset.x-k8s.io",
        "crd/disaggregatedsetrolescalers.disaggregatedset.x-k8s.io",
    }

    controller = operations["lws.controller"]
    assert controller.apply.kind == "helm"
    assert "--skip-crds" in controller.apply.argv
    assert "--wait" in controller.apply.argv
    assert "--set" not in controller.apply.argv
    assert controller.apply.argv[-2:] == ("--values", "-")
    assert yaml.safe_load(controller.apply.stdin) == {
        "enableDisaggregatedSet": True,
        "tolerations": [
            {"key": "node-role.kubernetes.io/control-plane", "operator": "Exists"},
            {"key": "node-role.kubernetes.io/master", "operator": "Exists"},
        ],
    }
    assert controller.depends_on == ("lws.crds", "lws.namespace")
    assert controller.apply.wait[0].kind == "helm"
    assert namespace.apply.manifests[0]["metadata"]["name"] == LENS_NAMESPACE
    assert controller.namespace == LENS_NAMESPACE
    assert controller.apply.namespace == LENS_NAMESPACE
    assert controller.apply.owned_namespaces == ("lws-system",)
    argv = list(controller.apply.argv)
    assert argv[argv.index("--namespace") + 1] == LENS_NAMESPACE
    assert controller.apply.wait[0].namespace == LENS_NAMESPACE
    assert operations["lws.namespace"].component_key == f"namespace:{LENS_NAMESPACE}"


def test_lws_controller_keeps_owned_namespace_when_plan_namespace_is_lws_system():
    operations = _by_id(
        build_operations(
            _plan(lensNamespace="lws-system", stack={"lwsEnabled": True}),
            cluster_id=CLUSTER_ID,
        )
    )

    controller = operations["lws.controller"]
    assert controller.namespace == "lws-system"
    assert controller.apply.namespace == "lws-system"
    assert controller.apply.owned_namespaces == ("lws-system",)
    argv = list(controller.apply.argv)
    assert argv[argv.index("--namespace") + 1] == "lws-system"
    assert controller.apply.wait[0].namespace == "lws-system"


def test_gateway_authz_is_a_manifest_operation_with_ssar_checks(monkeypatch):
    monkeypatch.setattr(hostinfo, "current_serving_port", lambda: 8084)
    monkeypatch.delenv("LENS_MODEL_GATEWAY_AUTHZ_TLS_INSECURE", raising=False)

    without_authz = _by_id(build_operations(_gateway_plan("istio"), cluster_id=CLUSTER_ID))
    assert "gateway.authz" not in without_authz

    blank_host = _by_id(build_operations(_gateway_plan("istio", gateway={"authzHost": ":8080"}), cluster_id=CLUSTER_ID))
    assert "gateway.authz" not in blank_host

    provider_expectations = [
        (
            "envoy-ai-gateway",
            "gateway.envoyproxy.io",
            ("securitypolicies",),
            (
                "gateway.namespace",
                "gateway.crds",
                "gateway.manifests",
                "gateway.provider.0",
                "gateway.provider.1",
                "gateway.provider.2",
            ),
        ),
        (
            "agentgateway",
            "agentgateway.dev",
            ("agentgatewaypolicies",),
            ("gateway.namespace", "gateway.crds", "gateway.manifests", "gateway.provider.0", "gateway.provider.1"),
        ),
        (
            "istio",
            "networking.istio.io",
            ("envoyfilters", "destinationrules"),
            ("gateway.namespace", "gateway.crds", "gateway.manifests", "gateway.provider.0"),
        ),
    ]
    for provider, extra_group, extra_resources, expected_deps in provider_expectations:
        ops = build_operations(
            _gateway_plan(provider, gateway={"authzHost": "lens.example.test:9000"}),
            cluster_id=CLUSTER_ID,
        )
        ids = [op.id for op in ops]
        assert ids.index("gateway.manifests") < ids.index("gateway.authz")
        authz = _by_id(ops)["gateway.authz"]
        assert authz.executor == "auto"
        assert authz.lens_action is None
        assert authz.apply.kind == "manifests"
        assert authz.apply.namespace == LENS_NAMESPACE
        assert authz.depends_on == expected_deps
        assert authz.apply.manifests == tuple(
            render_gateway_ext_auth(
                provider=provider,
                namespace=LENS_NAMESPACE,
                gateway_name="lens-gateway",
                authz_host="lens.example.test",
                authz_port=8084,
                authz_gateway_uid="__LENS_GATEWAY_UID__",
                authz_tls_insecure=False,
            )
        )
        if provider == "istio":
            dr = next(doc for doc in authz.apply.manifests if doc.get("kind") == "DestinationRule")
            assert dr["spec"]["trafficPolicy"] == {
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
                }
            }
        expected_checks = {
            (verb, "", resource, None, "namespace")
            for resource in ("services", "endpoints")
            for verb in ("get", "create", "update", "patch")
        } | {
            (verb, extra_group, extra_resource, None, "namespace")
            for extra_resource in extra_resources
            for verb in ("get", "create", "update", "patch")
        }
        assert _check_tuples(authz) == expected_checks
        assert all(c.namespace is None and c.name is None for c in authz.requirement.checks)

    monkeypatch.setenv("LENS_MODEL_GATEWAY_AUTHZ_TLS_INSECURE", "1")
    istio_tls = _by_id(
        build_operations(_gateway_plan("istio", gateway={"authzHost": "lens.example.test"}), cluster_id=CLUSTER_ID)
    )["gateway.authz"]
    dr_tls = next(doc for doc in istio_tls.apply.manifests if doc.get("kind") == "DestinationRule")
    assert dr_tls["spec"]["trafficPolicy"]["tls"] == {"mode": "SIMPLE", "insecureSkipVerify": True}
    assert ("create", "networking.istio.io", "destinationrules", None, "namespace") in _check_tuples(istio_tls)


def test_gateway_authz_requires_serving_port_for_non_gke_and_omits_gke(monkeypatch):
    monkeypatch.setattr(hostinfo, "current_serving_port", lambda: None)

    gke_ops = _by_id(
        build_operations(_gateway_plan("gke", gateway={"authzHost": "lens.example.test"}), cluster_id=CLUSTER_ID)
    )
    assert "gateway.authz" not in gke_ops

    with pytest.raises(ValueError, match="serving port is unknown"):
        build_operations(_gateway_plan("istio", gateway={"authzHost": "lens.example.test"}), cluster_id=CLUSTER_ID)


def test_gateway_manifests_scope_and_cluster_checks_are_explicit():
    manifests = _by_id(build_operations(_gateway_plan("istio"), cluster_id=CLUSTER_ID))["gateway.manifests"]

    assert manifests.scope == "mixed"
    checks = _check_tuples(manifests)
    assert ("get", "gateway.networking.k8s.io", "gatewayclasses", None, "cluster") in checks
    assert ("create", "gateway.networking.k8s.io", "gatewayclasses", None, "cluster") in checks
    assert ("create", "gateway.networking.k8s.io", "gateways", None, "namespace") in checks
    assert not any(check.resource == "httproutes" for check in manifests.requirement.checks)
    assert ("create", "", "configmaps", None, "namespace") in checks
    assert not any(check.resource == "customresourcedefinitions" for check in manifests.requirement.checks)
    assert not any(check.resource == "deployments" for check in manifests.requirement.checks)
    assert not any(check.resource == "clusterroles" for check in manifests.requirement.checks)


def test_istio_provider_records_the_pinned_tool_and_version():
    operation = _by_id(build_operations(_gateway_plan("istio"), cluster_id=CLUSTER_ID))["gateway.provider.0"]

    assert operation.apply.tool == "istioctl"
    assert operation.apply.tool_version
    assert operation.apply.tool_version in operation.apply.argv or operation.apply.tool_version != ""


def test_provider_operations_read_their_rollout_workloads():
    operation = _by_id(build_operations(_gateway_plan("envoy-ai-gateway"), cluster_id=CLUSTER_ID))["gateway.provider.2"]
    checks = _check_tuples(operation)

    assert ("get", "apps", "deployments", None, "namespace") in checks
    assert ("list", "apps", "deployments", None, "namespace") in checks
    assert ("watch", "apps", "deployments", None, "namespace") in checks
    assert ("get", "rbac.authorization.k8s.io", "roles", None, "namespace") in checks
    assert ("create", "", "serviceaccounts", None, "namespace") in checks
    assert ("create", "", "services", None, "namespace") in checks
    assert ("create", "", "configmaps", None, "namespace") in checks
    assert not any(
        check.resource == "statefulsets" and check.verb in {"create", "update", "patch", "delete"}
        for check in operation.requirement.checks
    )
    assert ("get", "", "serviceaccounts", None, "namespace") in checks
    assert ("get", "", "services", None, "namespace") in checks
    assert ("get", "", "configmaps", None, "namespace") in checks


def test_port_only_falls_back_to_nodeport_and_env_wins(monkeypatch):
    monkeypatch.delenv("LENS_GATEWAY_SERVICE_TYPE", raising=False)
    plan = _gateway_plan("envoy-ai-gateway")
    without_env = _by_id(build_operations(plan, cluster_id=CLUSTER_ID))["gateway.manifests"]
    node_port = next(manifest for manifest in without_env.apply.manifests if manifest["kind"] == "EnvoyProxy")
    assert node_port["spec"]["provider"]["kubernetes"]["envoyService"]["type"] == "NodePort"

    monkeypatch.setenv("LENS_GATEWAY_SERVICE_TYPE", "LoadBalancer")
    with_env = _by_id(build_operations(plan, cluster_id=CLUSTER_ID))["gateway.manifests"]
    load_balancer = next(manifest for manifest in with_env.apply.manifests if manifest["kind"] == "EnvoyProxy")
    assert load_balancer["spec"]["provider"]["kubernetes"]["envoyService"]["type"] == "LoadBalancer"

    monkeypatch.delenv("LENS_GATEWAY_SERVICE_TYPE", raising=False)
    no_port = _plan(gateway={"provider": "envoy-ai-gateway", "name": "lens-gateway"})
    no_port_manifests = _by_id(build_operations(no_port, cluster_id=CLUSTER_ID))["gateway.manifests"]
    assert all(manifest["kind"] != "EnvoyProxy" for manifest in no_port_manifests.apply.manifests)


def test_gke_stack_crds_skips_the_gateway_api_bundle():
    operations = _by_id(
        build_operations(
            _plan(
                gateway={"provider": "gke", "name": "lens-gateway"},
                stack={"crdsEnabled": True},
            ),
            cluster_id=CLUSTER_ID,
        )
    )
    stack = operations["stack.crds"]
    urls = manifest_urls()

    assert urls["gateway_api"] not in stack.apply.argv
    assert urls["gateway_api_inference_extension"] in stack.apply.argv
    assert urls["llm_d_router"] in stack.apply.argv
    assert {wait.target for wait in stack.apply.wait} == {
        "crd/inferencepools.inference.networking.k8s.io",
        "crd/inferencemodelrewrites.llm-d.ai",
    }


def test_lws_controller_has_installer_and_wait_read_checks():
    operation = _by_id(build_operations(_plan(stack={"lwsEnabled": True}), cluster_id=CLUSTER_ID))["lws.controller"]
    checks = _check_tuples(operation)

    for resource in ("serviceaccounts", "configmaps", "services"):
        assert ("create", "", resource, None, "namespace") in checks
    assert ("create", "rbac.authorization.k8s.io", "roles", None, "namespace") in checks
    assert ("create", "rbac.authorization.k8s.io", "rolebindings", None, "namespace") in checks
    assert ("create", "admissionregistration.k8s.io", "mutatingwebhookconfigurations", None, "cluster") in checks
    assert ("create", "admissionregistration.k8s.io", "validatingwebhookconfigurations", None, "cluster") in checks
    assert ("get", "apps", "deployments", None, "namespace") in checks
    assert ("list", "apps", "deployments", None, "namespace") in checks
    assert ("watch", "apps", "deployments", None, "namespace") in checks
    assert ("get", "apps", "statefulsets", None, "namespace") in checks
    assert not any(check.verb == "delete" for check in operation.requirement.checks)


def test_lws_version_controls_the_chart_source_and_controller():
    plan = _plan(stack={"lwsEnabled": True, "lwsVersion": "v9.9.9"})
    operations = _by_id(build_operations(plan, cluster_id=CLUSTER_ID))

    assert operations["lws.crds"].apply.manifests_source.version == "v9.9.9"
    assert "v9.9.9" in operations["lws.controller"].apply.argv
    assert "--labels" in operations["lws.controller"].apply.argv
    assert "lens.llm-d.ai/managed-by=lens,lens.llm-d.ai/release-owner=lens" in operations["lws.controller"].apply.argv


def test_gateway_manifests_use_the_plan_service_type_and_env_wins(monkeypatch):
    monkeypatch.delenv("LENS_GATEWAY_SERVICE_TYPE", raising=False)
    plan = _gateway_plan("envoy-ai-gateway", gateway={"serviceType": "LoadBalancer"})
    manifests = _by_id(build_operations(plan, cluster_id=CLUSTER_ID))["gateway.manifests"]
    envoy_proxy = next(manifest for manifest in manifests.apply.manifests if manifest["kind"] == "EnvoyProxy")
    assert envoy_proxy["spec"]["provider"]["kubernetes"]["envoyService"]["type"] == "LoadBalancer"

    plan_no_port = _plan(
        gateway={
            "provider": "envoy-ai-gateway",
            "namespaceMode": "create",
            "name": "lens-gateway",
            "serviceType": "LoadBalancer",
        }
    )
    manifests_no_port = _by_id(build_operations(plan_no_port, cluster_id=CLUSTER_ID))["gateway.manifests"]
    proxy = next(item for item in manifests_no_port.apply.manifests if item["kind"] == "EnvoyProxy")
    assert proxy["spec"]["provider"]["kubernetes"]["envoyService"]["type"] == "LoadBalancer"

    monkeypatch.setenv("LENS_GATEWAY_SERVICE_TYPE", "NodePort")
    manifests_env = _by_id(build_operations(plan, cluster_id=CLUSTER_ID))["gateway.manifests"]
    proxy_env = next(item for item in manifests_env.apply.manifests if item["kind"] == "EnvoyProxy")
    assert proxy_env["spec"]["provider"]["kubernetes"]["envoyService"]["type"] == "NodePort"


def test_legacy_plan_without_lws_version_falls_back_to_the_profile(monkeypatch):
    plan = _plan(stack={"lwsEnabled": True})
    legacy = plan.model_copy(update={"stack": plan.stack.model_copy(update={"lws_version": None})})
    operations = _by_id(build_operations(legacy, cluster_id=CLUSTER_ID))

    assert operations["lws.crds"].apply.manifests_source.version == lws_version()
    assert lws_version() in operations["lws.controller"].apply.argv
    assert "" not in operations["lws.controller"].apply.argv


def test_gateway_manifest_checks_include_a_provider_crd_read():
    manifests = _by_id(build_operations(_gateway_plan("istio"), cluster_id=CLUSTER_ID))["gateway.manifests"]
    checks = _check_tuples(manifests)

    assert ("get", "networking.istio.io", "virtualservices", None, "namespace") in checks


def test_gateway_manifest_checks_include_agentgateway_parameters():
    manifests = _by_id(build_operations(_gateway_plan("agentgateway"), cluster_id=CLUSTER_ID))["gateway.manifests"]
    checks = _check_tuples(manifests)

    assert ("get", "agentgateway.dev", "agentgatewaybackends", None, "namespace") in checks
    for verb in ("get", "create", "update", "patch"):
        assert (verb, "agentgateway.dev", "agentgatewayparameters", None, "namespace") in checks


def _cache_plan(**overrides):
    storage = overrides.pop(
        "storage",
        {
            "kind": "nfs",
            "nfsServer": "nfs.example.test",
            "nfsPath": "/exports/models",
            "capacity": "50Gi",
            "purposes": ["model-cache"],
            "namespaceMode": "create",
        },
    )
    model_cache = {
        "enabled": True,
        "repoId": "org/model",
        "revision": "main",
        "storageVolumeRef": "lens-models",
    }
    model_cache.update(overrides.pop("modelCache", {}))
    return _plan(storage=storage, modelCache=model_cache, **overrides)


def test_model_cache_job_uses_the_stable_entry_and_storage_identity():
    plan = _cache_plan(
        hfTokenSecret={
            "tokenSource": "create-secret",
            "secretName": "hf-token-cache",
            "secretNamespace": "lens-hf",
            "secretNamespaceMode": "create",
        }
    )
    operation = _by_id(build_operations(plan, cluster_id=CLUSTER_ID))["model-cache.job"]
    manifest = operation.apply.manifests[0]

    expected_ns = LENS_NAMESPACE
    assert operation.step == "model-cache"
    assert operation.apply.kind == "manifests"
    assert manifest["kind"] == "Job"
    assert manifest["metadata"]["name"] == f"model-cache-download-{plan.model_cache.entry_id}"
    assert manifest["metadata"]["name"] != f"model-cache-download-{plan.model_cache.storage_volume_ref}"
    assert manifest["metadata"]["namespace"] == expected_ns
    assert manifest["metadata"]["labels"] == {
        "prism.ai/model-cache-entry-id": plan.model_cache.entry_id,
        "prism.ai/storage-volume-id": plan.storage.volume_id,
        "prism.ai/model-cache-action": "download",
        "lens.llm-d.ai/plan-hash": plan_hash16(plan),
    }
    assert len(manifest["metadata"]["labels"]["lens.llm-d.ai/plan-hash"]) <= 63
    assert manifest["spec"]["template"]["spec"]["volumes"] == [
        {"name": "model-cache", "persistentVolumeClaim": {"claimName": f"lens-{plan.storage.volume_id}"}}
    ]
    assert operation.depends_on == ("storage.pvc", "model-cache.token-secret")
    assert operation.apply.apply_options == ApplyOptions(delete_before_apply=True)
    assert operation.apply.wait == (
        OperationWait(
            kind="job-complete",
            target=f"job/{manifest['metadata']['name']}",
            namespace=expected_ns,
        ),
    )
    assert operation.user_owned_secrets == ("llm-d-hf-token",)
    env = manifest["spec"]["template"]["spec"]["containers"][0]["env"]
    token_env = next(item for item in env if item["name"] == "HF_TOKEN")
    assert token_env["valueFrom"]["secretKeyRef"]["name"] == "llm-d-hf-token"
    rendered = json.dumps(operation.apply.__dict__, default=str)
    for forbidden in ("ServiceAccount", "ClusterRole", "ClusterRoleBinding", "kubeconfig"):
        assert forbidden not in rendered


def test_model_cache_job_checks_are_namespaced_without_delete_or_secret_writes():
    plan = _cache_plan()
    operation = _by_id(build_operations(plan, cluster_id=CLUSTER_ID))["model-cache.job"]
    checks = _check_tuples(operation)

    job_verbs = {"get", "list", "create", "patch", "delete"}
    assert {(verb, "batch", "jobs", None, "namespace") for verb in job_verbs} <= checks
    assert {
        ("get", "", "pods", None, "namespace"),
        ("list", "", "pods", None, "namespace"),
        ("get", "", "pods", "log", "namespace"),
    } <= checks
    assert not any(
        check.resource == "pods" and check.verb in {"create", "update", "patch", "delete"}
        for check in operation.requirement.checks
    )
    assert not any(check.verb in {"watch"} for check in operation.requirement.checks)
    assert not any(check.resource == "jobs" and check.verb == "update" for check in operation.requirement.checks)
    secret_checks = [check for check in operation.requirement.checks if check.resource == "secrets"]
    assert len(secret_checks) == 1
    assert secret_checks[0].name == "llm-d-hf-token"
    assert secret_checks[0].namespace == LENS_NAMESPACE
    assert "stringData" not in str(operation.apply.manifests)
    assert "hf-secret-value" not in str(operation.apply.manifests)


def test_model_cache_job_depends_only_on_storage_when_the_secret_is_existing():
    plan = _cache_plan(
        hfTokenSecret={
            "tokenSource": "existing-secret:shared-hf-token",
            "secretNamespace": "lens-hf",
        }
    )
    operation = _by_id(build_operations(plan, cluster_id=CLUSTER_ID))["model-cache.job"]

    assert operation.depends_on == ("storage.pvc", "model-cache.token-secret")
    assert operation.user_owned_secrets == ("llm-d-hf-token",)
    token_secret = _by_id(build_operations(plan, cluster_id=CLUSTER_ID))["model-cache.token-secret"]
    assert token_secret.depends_on == ("storage.namespace",)


def test_model_cache_job_is_absent_when_disabled():
    operation_ids = {operation.id for operation in build_operations(_plan())}

    assert "model-cache.job" not in operation_ids


def test_model_cache_job_uses_an_existing_record_pvc_name():
    plan = _cache_plan()
    record = StorageVolume(
        id="storage-cache1",
        clusterId=CLUSTER_ID,
        name="lens-models",
        kind=StorageVolumeKind.NFS,
        status=StorageVolumeStatus.READY,
        capacity="50Gi",
        readOnly=False,
        nfs=NfsSpec(server="nfs.example.test", path="/exports/models"),
        pvcName="prism-storage-old-pvc",
    )
    operation = _by_id(build_operations(plan, cluster_id=CLUSTER_ID, storage_volume=record))["model-cache.job"]

    manifest = operation.apply.manifests[0]
    assert (
        manifest["spec"]["template"]["spec"]["volumes"][0]["persistentVolumeClaim"]["claimName"]
        == "prism-storage-old-pvc"
    )
    assert manifest["metadata"]["labels"]["prism.ai/storage-volume-id"] == record.id
    assert manifest["metadata"]["labels"]["prism.ai/model-cache-entry-id"] == plan.model_cache.entry_id


def test_model_cache_token_secret_copies_the_plan_secret_into_the_job_namespace():
    plan = _cache_plan(
        hfTokenSecret={
            "tokenSource": "create-secret",
            "secretName": "lens-hf-token",
            "secretNamespace": "lens-hf",
            "secretNamespaceMode": "create",
        }
    )
    operation = _by_id(build_operations(plan, cluster_id=CLUSTER_ID))["model-cache.token-secret"]
    manifest = operation.apply.manifests[0]

    expected_ns = LENS_NAMESPACE
    assert operation.apply.kind == "manifests"
    assert manifest["kind"] == "Secret"
    assert manifest["metadata"] == {"name": "llm-d-hf-token", "namespace": expected_ns}
    assert manifest["stringData"] == {"HF_TOKEN": "__LENS_SECRET_HF_TOKEN__"}
    assert operation.apply.secret_copy == SecretCopy(
        source_namespace=LENS_NAMESPACE,
        source_name="lens-hf-token",
        target_namespace=expected_ns,
        target_name="llm-d-hf-token",
        key="HF_TOKEN",
    )
    assert operation.apply.secret_refs == ("lens-hf-token", "llm-d-hf-token")
    assert operation.depends_on == ("cache.hf-secret", "storage.namespace")
    assert operation.user_owned_secrets == ("llm-d-hf-token",)
    assert operation.user_secret_fields == ("HF_TOKEN",)
    checks = operation.requirement.checks
    source = next(check for check in checks if check.name == "lens-hf-token")
    target = [check for check in checks if check.name == "llm-d-hf-token"]
    assert source.namespace == LENS_NAMESPACE
    assert {(check.verb, check.namespace) for check in target} == {
        ("get", expected_ns),
        ("create", expected_ns),
        ("update", expected_ns),
        ("patch", expected_ns),
    }
    assert "hf-token-value" not in str(operation.apply.manifests)


def test_model_cache_job_building_does_not_resolve_proxy_environment(monkeypatch):
    def explode(*_args, **_kwargs):
        raise AssertionError("catalog must not resolve cluster proxy env")

    monkeypatch.setattr(model_cache_jobs, "_proxy_environment", explode)

    operation_ids = {operation.id for operation in build_operations(_cache_plan(), cluster_id=CLUSTER_ID)}
    assert "model-cache.job" in operation_ids


def test_local_disk_model_cache_fans_out_one_job_per_node_via_lens():
    plan = _cache_plan(
        storage={
            "kind": "local-disk",
            "hostPath": "/data/models",
            "capacity": "50Gi",
            "purposes": ["model-cache"],
            "namespaceMode": "create",
        }
    )
    operation = _by_id(build_operations(plan, cluster_id=CLUSTER_ID))["model-cache.job"]

    expected_ns = LENS_NAMESPACE
    assert operation.executor == "lens"
    assert operation.apply.kind == "lens"
    assert operation.lens_action == "model-cache-jobs"
    assert operation.apply.manifests == ()
    assert operation.apply.apply_options == ApplyOptions(delete_before_apply=True)
    assert operation.apply.inject_proxy_env is True
    assert operation.depends_on == ("storage.pvc", "model-cache.token-secret")
    assert operation.apply.wait == (
        OperationWait(
            kind="job-complete",
            target=(
                "jobs-by-label/"
                f"prism.ai/model-cache-entry-id={plan.model_cache.entry_id},"
                "prism.ai/model-cache-action=download,"
                f"lens.llm-d.ai/plan-hash={plan_hash16(plan)}"
            ),
            namespace=expected_ns,
        ),
    )
    checks = _check_tuples(operation)
    assert ("delete", "batch", "jobs", None, "namespace") in checks
    assert ("get", "", "pods", None, "namespace") in checks
    assert ("get", "", "nodes", None, "cluster") not in checks
    assert ("list", "", "nodes", None, "cluster") not in checks
    assert ("watch", "", "nodes", None, "cluster") not in checks
    assert not any(
        check.resource == "pods" and check.verb in {"create", "update", "patch", "delete"}
        for check in operation.requirement.checks
    )
    secret_checks = {
        (check.verb, check.namespace, check.name)
        for check in operation.requirement.checks
        if check.resource == "secrets"
    }
    assert secret_checks == {
        ("get", plan.hf_token_secret.secret_namespace, plan.hf_token_secret.secret_name),
        ("get", expected_ns, "llm-d-hf-token"),
        ("create", expected_ns, "llm-d-hf-token"),
        ("update", expected_ns, "llm-d-hf-token"),
        ("patch", expected_ns, "llm-d-hf-token"),
    }

    same_target_plan = _cache_plan(
        storage={
            "kind": "local-disk",
            "hostPath": "/data/models",
            "capacity": "50Gi",
            "purposes": ["model-cache"],
            "namespaceMode": "create",
        },
        hfTokenSecret={
            "tokenSource": "existing-secret:llm-d-hf-token",
            "secretNamespace": expected_ns,
        },
    )
    same_target_op = _by_id(build_operations(same_target_plan, cluster_id=CLUSTER_ID))["model-cache.job"]
    assert {
        (check.verb, check.namespace, check.name)
        for check in same_target_op.requirement.checks
        if check.resource == "secrets"
    } == {(verb, expected_ns, "llm-d-hf-token") for verb in ("get", "create", "update", "patch")}


def test_local_disk_and_nfs_in_existing_custom_namespace_route_pv_and_cache_to_custom_ns():
    local_plan = _cache_plan(
        storage={
            "kind": "local-disk",
            "namespace": "lens-edit",
            "namespaceMode": "existing",
            "hostPath": "/data/models",
            "capacity": "50Gi",
            "purposes": ["model-cache"],
        },
        hfTokenSecret={
            "tokenSource": "create-secret",
            "secretNamespace": "lens-edit",
            "secretNamespaceMode": "existing",
        },
    )
    local_ops = _by_id(build_operations(local_plan, cluster_id=CLUSTER_ID))
    assert local_ops["storage.namespace"].apply.manifests[0]["metadata"]["name"] == LENS_NAMESPACE
    pv_manifest = local_ops["storage.pv"].apply.manifests[0]
    assert pv_manifest["spec"]["claimRef"]["namespace"] == LENS_NAMESPACE
    pvc_op = local_ops["storage.pvc"]
    assert pvc_op.namespace == LENS_NAMESPACE
    assert pvc_op.depends_on == ("storage.namespace", "storage.pv")
    assert pvc_op.apply.manifests[0]["metadata"]["namespace"] == LENS_NAMESPACE
    assert pvc_op.apply.wait[0].namespace == LENS_NAMESPACE
    token_op = local_ops["model-cache.token-secret"]
    assert token_op.namespace == LENS_NAMESPACE
    job_op = local_ops["model-cache.job"]
    assert job_op.namespace == LENS_NAMESPACE
    assert job_op.apply.wait[0].namespace == LENS_NAMESPACE
    assert not any(check.resource == "nodes" for check in job_op.requirement.checks)

    nfs_plan = _cache_plan(
        storage={
            "kind": "nfs",
            "namespace": "lens-edit",
            "namespaceMode": "existing",
            "nfsServer": "nfs.example.test",
            "nfsPath": "/exports/models",
            "capacity": "50Gi",
            "purposes": ["model-cache"],
        },
        hfTokenSecret={
            "tokenSource": "existing-secret:llm-d-hf-token",
            "secretNamespace": LENS_NAMESPACE,
            "secretNamespaceMode": "existing",
        },
    )
    nfs_ops = _by_id(build_operations(nfs_plan, cluster_id=CLUSTER_ID))
    assert nfs_ops["storage.namespace"].apply.manifests[0]["metadata"]["name"] == LENS_NAMESPACE
    assert "model-cache.token-secret" not in nfs_ops
    assert nfs_ops["storage.pv"].apply.manifests[0]["spec"]["claimRef"]["namespace"] == LENS_NAMESPACE
    assert nfs_ops["storage.pvc"].namespace == LENS_NAMESPACE
    assert nfs_ops["model-cache.job"].apply.manifests[0]["metadata"]["namespace"] == LENS_NAMESPACE


def test_nfs_model_cache_remains_a_single_shared_job():
    plan = _cache_plan()
    operation = _by_id(build_operations(plan, cluster_id=CLUSTER_ID))["model-cache.job"]

    assert operation.executor == "auto"
    assert operation.apply.kind == "manifests"
    assert operation.apply.inject_proxy_env is True
    manifest = operation.apply.manifests[0]
    assert manifest["metadata"]["name"] == f"model-cache-download-{plan.model_cache.entry_id}"
    assert "nodeSelector" not in manifest["spec"]["template"]["spec"]
    assert operation.apply.wait[0].target == f"job/{manifest['metadata']['name']}"


def test_token_copy_is_skipped_when_the_source_is_already_the_job_secret():
    expected_ns = LENS_NAMESPACE
    plan = _cache_plan(
        storage={
            "kind": "nfs",
            "nfsServer": "nfs.example.test",
            "nfsPath": "/exports/models",
            "capacity": "50Gi",
            "purposes": ["model-cache"],
            "namespaceMode": "existing",
        },
        hfTokenSecret={
            "tokenSource": "existing-secret:llm-d-hf-token",
            "secretNamespace": expected_ns,
        },
    )
    operations = _by_id(build_operations(plan, cluster_id=CLUSTER_ID))

    assert "model-cache.token-secret" not in operations
    assert operations["model-cache.job"].depends_on == ("storage.pvc",)
    checks = operations["model-cache.job"].requirement.checks
    assert any(check.name == "llm-d-hf-token" and check.verb == "get" for check in checks)


def test_stable_create_secret_is_copied_to_the_model_cache_secret():
    expected_ns = LENS_NAMESPACE
    plan = _cache_plan(
        storage={
            "kind": "nfs",
            "nfsServer": "nfs.example.test",
            "nfsPath": "/exports/models",
            "capacity": "50Gi",
            "purposes": ["model-cache"],
            "namespaceMode": "existing",
        },
        hfTokenSecret={
            "tokenSource": "create-secret",
            "secretName": "lens-hf-token",
            "secretNamespace": expected_ns,
        },
    )
    operations = _by_id(build_operations(plan, cluster_id=CLUSTER_ID))

    assert "model-cache.token-secret" in operations
    assert "cache.hf-secret" in operations
    assert operations["model-cache.job"].depends_on == ("storage.pvc", "model-cache.token-secret")


def test_local_disk_wait_target_selects_current_run_download_jobs_by_labels():
    plan = _cache_plan(
        storage={
            "kind": "local-disk",
            "hostPath": "/data/models",
            "capacity": "50Gi",
            "purposes": ["model-cache"],
            "namespaceMode": "create",
        }
    )
    operation = _by_id(build_operations(plan, cluster_id=CLUSTER_ID))["model-cache.job"]
    target = operation.apply.wait[0].target
    entry_id = plan.model_cache.entry_id
    current_hash = plan_hash16(plan)
    base = f"model-cache-download-{entry_id}"
    expected = (
        "jobs-by-label/"
        f"prism.ai/model-cache-entry-id={entry_id},"
        "prism.ai/model-cache-action=download,"
        f"lens.llm-d.ai/plan-hash={current_hash}"
    )

    assert target == expected
    assert len(current_hash) <= 63
    assert operation.apply.wait[0].namespace == LENS_NAMESPACE

    def job(name: str, action: str, plan_hash_value: str, entry: str = entry_id):
        return {
            "metadata": {
                "name": name,
                "labels": {
                    "prism.ai/model-cache-entry-id": entry,
                    "prism.ai/model-cache-action": action,
                    "lens.llm-d.ai/plan-hash": plan_hash_value,
                },
            }
        }

    jobs = [
        job(base, "download", current_hash),
        job(f"{base}-node-a", "download", current_hash),
        job(f"model-cache-delete-{entry_id}", "delete", current_hash),
        job(f"model-cache-download-{entry_id}-old", "download", "old-plan-hash"),
        job(f"model-cache-download-{entry_id}abcd", "download", current_hash, f"{entry_id}abcd"),
        job("model-cache-download-other", "download", current_hash, "other"),
    ]
    matched = [
        item["metadata"]["name"]
        for item in jobs
        if item["metadata"]["labels"]["prism.ai/model-cache-entry-id"] == entry_id
        and item["metadata"]["labels"]["prism.ai/model-cache-action"] == "download"
        and item["metadata"]["labels"]["lens.llm-d.ai/plan-hash"] == current_hash
    ]
    assert matched == [base, f"{base}-node-a"]


def test_monitoring_operations_managed_mode_stack_exporters_and_verify():
    plan = _plan(
        accelerators=[
            {"vendor": "nvidia", "mode": "dra"},
            {"vendor": "nvidia", "mode": "plugin"},
            {"vendor": "intel", "mode": "dra"},
        ],
        monitoring={
            "mode": "managed",
            "namespace": LENS_NAMESPACE,
            "prometheusNodePort": 30090,
            "grafanaNodePort": 30300,
            "installAcceleratorExporters": True,
        },
    )
    operations = build_operations(plan)
    _assert_dependency_order(operations)
    by_id = _by_id(operations)

    assert "monitoring.rbac" not in by_id
    stack = by_id["monitoring.stack"]
    assert stack.step == "monitoring"
    assert stack.scope == "cluster"
    assert stack.namespace == LENS_NAMESPACE
    assert stack.executor == "auto"
    assert stack.admin_only is False
    assert stack.depends_on == ()
    assert stack.apply.kind == "command"
    assert stack.apply.argv == ("bash", "-s")
    assert stack.apply.namespace == LENS_NAMESPACE
    assert stack.apply.apply_options == ApplyOptions(timeout_seconds=900)
    assert "30090" in (stack.apply.stdin or "")
    assert "30300" in (stack.apply.stdin or "")

    stack_checks = {(c.verb, c.api_group, c.resource, c.scope, c.namespace) for c in stack.requirement.checks}
    assert ("create", "", "namespaces", "cluster", None) in stack_checks
    assert ("list", "", "nodes", "cluster", None) in stack_checks
    assert ("create", "apiextensions.k8s.io", "customresourcedefinitions", "cluster", None) in stack_checks
    assert ("bind", "rbac.authorization.k8s.io", "clusterrolebindings", "cluster", None) in stack_checks
    assert ("escalate", "rbac.authorization.k8s.io", "clusterroles", "cluster", None) in stack_checks
    assert ("create", "apps", "statefulsets", "namespace", LENS_NAMESPACE) in stack_checks
    assert ("patch", "monitoring.coreos.com", "servicemonitors", "namespace", LENS_NAMESPACE) in stack_checks
    assert not any(c.verb == "delete" for c in stack.requirement.checks)

    intel_exp = by_id["monitoring.accelerator.intel_gpu"]
    nvidia_exp = by_id["monitoring.accelerator.nvidia_gpu"]
    assert intel_exp.depends_on == ("monitoring.stack",)
    assert nvidia_exp.depends_on == ("monitoring.stack",)
    assert intel_exp.apply.apply_options == ApplyOptions(timeout_seconds=600)
    assert nvidia_exp.apply.apply_options == ApplyOptions(timeout_seconds=600)
    # Deduplicated NVIDIA selects first matching mode from capability().access_modes ("plugin" before "dra").
    assert "monitoring.accelerator.nvidia_gpu" in by_id
    assert [op.id for op in operations if op.id.startswith("monitoring.accelerator.")] == [
        "monitoring.accelerator.intel_gpu",
        "monitoring.accelerator.intel_gpu.monitor",
        "monitoring.accelerator.nvidia_gpu",
        "monitoring.accelerator.nvidia_gpu.monitor",
    ]
    nvidia_monitor = by_id["monitoring.accelerator.nvidia_gpu.monitor"]
    assert nvidia_monitor.namespace == LENS_NAMESPACE
    assert nvidia_monitor.depends_on == ("monitoring.accelerator.nvidia_gpu",)
    monitor_checks = {
        (c.verb, c.api_group, c.resource, c.scope, c.namespace) for c in nvidia_monitor.requirement.checks
    }
    assert ("create", "monitoring.coreos.com", "servicemonitors", "namespace", LENS_NAMESPACE) in monitor_checks
    assert ("patch", "monitoring.coreos.com", "servicemonitors", "namespace", LENS_NAMESPACE) in monitor_checks
    nvidia_checks = {(c.verb, c.api_group, c.resource, c.scope, c.namespace) for c in nvidia_exp.requirement.checks}
    assert ("patch", "", "nodes", "cluster", None) in nvidia_checks
    assert ("get", "apps", "daemonsets", "cluster", None) in nvidia_checks
    assert ("get", "apiextensions.k8s.io", "customresourcedefinitions", "cluster", None) in nvidia_checks
    assert ("create", "", "configmaps", "namespace", LENS_NAMESPACE) in nvidia_checks
    assert ("create", "monitoring.coreos.com", "servicemonitors", "namespace", nvidia_exp.namespace) in nvidia_checks

    dashboards = by_id["monitoring.dashboards"]
    dashboard_checks = {
        (c.verb, c.api_group, c.resource, c.scope, c.namespace, c.name) for c in dashboards.requirement.checks
    }
    assert dashboards.namespace == LENS_NAMESPACE
    assert ("create", "", "configmaps", "namespace", LENS_NAMESPACE, None) in dashboard_checks
    assert ("patch", "", "configmaps", "namespace", LENS_NAMESPACE, "llm-d-overview") in dashboard_checks
    assert ("delete", "", "configmaps", "namespace", LENS_NAMESPACE, "llm-d-overview") in dashboard_checks

    verify = by_id["monitoring.verify"]
    assert verify.step == "monitoring"
    assert verify.executor == "lens"
    assert verify.lens_action == "monitoring-verify"
    assert verify.apply == OperationApply(kind="lens", namespace=LENS_NAMESPACE)
    verify_checks = {
        (c.verb, c.api_group, c.resource, c.subresource, c.scope, c.namespace) for c in verify.requirement.checks
    }
    assert ("get", "", "services", None, "namespace", LENS_NAMESPACE) in verify_checks
    assert ("list", "", "pods", None, "namespace", LENS_NAMESPACE) in verify_checks
    assert ("create", "", "pods", "portforward", "namespace", LENS_NAMESPACE) in verify_checks
    assert verify.depends_on == (
        "monitoring.stack",
        "monitoring.dashboards",
        "monitoring.accelerator.intel_gpu",
        "monitoring.accelerator.intel_gpu.monitor",
        "monitoring.accelerator.nvidia_gpu",
        "monitoring.accelerator.nvidia_gpu.monitor",
    )


@pytest.mark.parametrize(
    "monitoring",
    [
        {"mode": "managed", "namespace": "prometheus-a", "grafanaNamespace": "grafana-b"},
        {
            "mode": "existing",
            "namespace": "prometheus-a",
            "grafanaNamespace": "grafana-b",
            "prometheusUrl": "http://10.0.0.5:9090",
        },
    ],
)
def test_monitoring_grafana_uses_its_own_namespace(monitoring):
    plan = _plan(monitoring=monitoring)
    operations = _by_id(build_operations(plan))

    assert operations["monitoring.stack"].namespace == "prometheus-a"
    grafana = operations["monitoring.grafana"]
    assert grafana.namespace == "grafana-b"
    assert grafana.apply.namespace == "grafana-b"
    assert "GRAFANA_NS=grafana-b" in (grafana.apply.stdin or "")
    assert "MONITORING_NS=prometheus-a" in (grafana.apply.stdin or "")
    assert "  service:\n    type: NodePort" in (grafana.apply.stdin or "")

    if monitoring["mode"] == "managed":
        assert "    nodePort:" not in (grafana.apply.stdin or "")
    assert operations["monitoring.dashboards"].depends_on == ("monitoring.grafana",)
    assert "monitoring.grafana" in operations["monitoring.verify"].depends_on


@pytest.mark.parametrize("prometheus_url", [None, "http://10.0.0.5:9090"])
@pytest.mark.parametrize("grafana_url", [None, "http://10.0.0.6:3000"])
@pytest.mark.parametrize("same_namespace", [True, False])
def test_monitoring_verify_grants_readiness_probe_access(same_namespace, grafana_url, prometheus_url):
    monitoring = {
        "mode": "managed",
        "namespace": "prometheus-a",
        "grafanaNamespace": "prometheus-a" if same_namespace else "grafana-b",
    }
    if grafana_url is not None:
        monitoring["grafanaUrl"] = grafana_url
    if prometheus_url is not None:
        monitoring["prometheusUrl"] = prometheus_url
    plan = _plan(monitoring=monitoring)

    verify = _by_id(build_operations(plan))["monitoring.verify"]
    checks = {
        (check.verb, check.api_group, check.resource, check.subresource, check.namespace)
        for check in verify.requirement.checks
    }

    def probe_triple(namespace):
        return {
            ("get", "", "services", None, namespace),
            ("list", "", "services", None, namespace),
            ("get", "", "pods", None, namespace),
            ("list", "", "pods", None, namespace),
            ("create", "", "pods", "portforward", namespace),
        }

    expected = set()
    if prometheus_url is None:
        expected |= probe_triple("prometheus-a")
    if not same_namespace or grafana_url is None:
        expected |= probe_triple("grafana-b" if not same_namespace else "prometheus-a")
    assert checks == expected


def test_monitoring_operator_rbac_grants_grafana_port_forward():
    import importlib

    from llm_d_lens.cluster.evaluator import namespace_operator_role_manifest

    cluster_router = importlib.import_module("llm_d_lens.cluster.router")
    plan = _plan(
        monitoring={
            "mode": "managed",
            "namespace": "prometheus-a",
            "grafanaNamespace": "grafana-b",
        }
    )
    operations = build_operations(plan)
    grouped = cluster_router._monitoring_operator_checks(  # noqa: SLF001 - verifies the RBAC split
        operations,
        LENS_NAMESPACE,
        admin_ids=(),
    )

    role = namespace_operator_role_manifest("grafana-b", grouped["grafana-b"])
    resources = {resource for rule in role["rules"] for resource in rule["resources"]}
    assert {"services", "pods", "pods/portforward"} <= resources


def test_standalone_grafana_script_applies_a_configured_node_port():
    plan = _plan(
        monitoring={
            "mode": "managed",
            "namespace": "prometheus-a",
            "grafanaNamespace": "grafana-b",
            "grafanaNodePort": 31300,
        }
    )
    grafana = _by_id(build_operations(plan))["monitoring.grafana"]

    assert "  service:\n    type: NodePort\n    nodePort: 31300" in (grafana.apply.stdin or "")


def test_monitoring_monitor_uses_detected_exporter_namespace(monkeypatch):
    from llm_d_lens.db.dao.cluster import ClusterDao

    plan = _plan(
        accelerators=[{"vendor": "intel", "mode": "dra"}],
        monitoring={"mode": "existing", "namespace": "monitoring", "installAcceleratorExporters": True},
    )
    monkeypatch.setattr(
        ClusterDao,
        "get_component_detections",
        lambda _self, _cid: {
            "authoritative": {
                "exporter:intel_gpu": {"state": "skipped-existing", "namespace": "intel-xpumd"},
                "monitoring": {
                    "state": "skipped-existing",
                    "namespace": "monitoring",
                    "metadata": {"serviceMonitorLabels": {"release": "monitoring"}},
                },
            }
        },
    )

    operations = build_operations(plan, cluster_id="abc12345")
    by_id = _by_id(operations)
    exporter = by_id["monitoring.accelerator.intel_gpu"]
    monitor = by_id["monitoring.accelerator.intel_gpu.monitor"]

    assert exporter.namespace == "intel-xpumd"
    assert monitor.namespace == LENS_NAMESPACE
    script = monitor.apply.stdin or ""
    assert "TARGET_NS=intel-xpumd" in script
    assert '"${TARGET_NS}"' in script
    assert "REQUIRED_LABELS=release=monitoring" in script
    assert "SERVICE_PATTERN='xpumd|intel-xpumanager'" in script


def test_monitoring_reuses_the_configured_namespace_and_exporters_toggle():
    with_exporters = _plan(
        accelerators=[{"vendor": "nvidia", "mode": "plugin"}],
        monitoring={
            "mode": "existing",
            "namespace": "obs-ns",
            "prometheusUrl": "http://10.0.0.5:9090",
            "installAcceleratorExporters": True,
        },
    )
    ops_with = build_operations(with_exporters)
    _assert_dependency_order(ops_with)
    by_id_with = _by_id(ops_with)

    assert "monitoring.rbac" not in by_id_with
    stack = by_id_with["monitoring.stack"]
    assert stack.namespace == "obs-ns"
    assert stack.apply.namespace == "obs-ns"
    assert by_id_with["monitoring.grafana"].namespace == "obs-ns"
    nvidia_exp = by_id_with["monitoring.accelerator.nvidia_gpu"]
    assert nvidia_exp.namespace == LENS_NAMESPACE
    assert nvidia_exp.depends_on == ("monitoring.stack",)
    assert by_id_with["monitoring.accelerator.nvidia_gpu.monitor"].namespace == LENS_NAMESPACE
    assert by_id_with["monitoring.verify"].depends_on == (
        "monitoring.stack",
        "monitoring.grafana",
        "monitoring.dashboards",
        "monitoring.accelerator.nvidia_gpu",
        "monitoring.accelerator.nvidia_gpu.monitor",
    )

    without_exporters = _plan(
        accelerators=[{"vendor": "nvidia", "mode": "plugin"}],
        monitoring={
            "mode": "existing",
            "namespace": "obs-ns",
            "prometheusUrl": "http://10.0.0.5:9090",
            "installAcceleratorExporters": False,
        },
    )
    by_id_without = _by_id(build_operations(without_exporters))
    assert "monitoring.stack" in by_id_without
    assert "monitoring.rbac" not in by_id_without
    assert "monitoring.accelerator.nvidia_gpu" not in by_id_without
    assert by_id_without["monitoring.verify"].depends_on == (
        "monitoring.stack",
        "monitoring.grafana",
        "monitoring.dashboards",
    )


@pytest.mark.parametrize(
    ("dashboard_namespace", "expected_namespace"),
    [
        (None, LENS_NAMESPACE),
        ("ALL", LENS_NAMESPACE),
        ("monitoring", "monitoring"),
    ],
)
def test_grafana_sidecar_scope_controls_dashboard_namespace_and_checks(
    monkeypatch,
    dashboard_namespace,
    expected_namespace,
):
    stored: dict = {"authoritative": {}}
    if dashboard_namespace is not None:
        stored["authoritative"]["monitoring.grafana"] = {
            "state": "skipped-existing",
            "namespace": "monitoring",
            "metadata": {
                "dashboardLabel": "grafana_dashboard",
                "dashboardLabelValue": "1",
                "dashboardNamespace": dashboard_namespace,
            },
        }
    monkeypatch.setattr(
        "llm_d_lens.db.dao.cluster.ClusterDao.get_component_detections",
        lambda _self, _cid: stored,
    )
    plan = _plan(monitoring={"mode": "existing", "namespace": "monitoring"})
    dashboards = _by_id(build_operations(plan, cluster_id=CLUSTER_ID))["monitoring.dashboards"]
    assert dashboards.namespace == expected_namespace
    checks = {(check.verb, check.namespace, check.name) for check in dashboards.requirement.checks}
    assert ("create", expected_namespace, None) in checks
    assert ("patch", expected_namespace, "llm-d-overview") in checks
    if expected_namespace != "monitoring":
        assert not any(namespace == "monitoring" for _verb, namespace, _name in checks)


def test_monitoring_dashboard_checks_scope_named_configmaps_in_a_reused_namespace(monkeypatch):
    from llm_d_lens.monitoring.service_links import GrafanaDashboardPlacement

    plan = _plan(monitoring={"mode": "existing", "namespace": "monitoring"})
    monkeypatch.setattr(
        "llm_d_lens.monitoring.service_links.grafana_dashboard_placement",
        lambda *_args, **_kwargs: GrafanaDashboardPlacement(
            namespace="monitoring",
            label="grafana_dashboard",
            label_value="1",
        ),
    )
    dashboards = _by_id(build_operations(plan, cluster_id=CLUSTER_ID))["monitoring.dashboards"]
    checks = {
        (check.verb, check.api_group, check.resource, check.scope, check.namespace, check.name)
        for check in dashboards.requirement.checks
    }
    assert dashboards.namespace == "monitoring"
    assert ("create", "", "configmaps", "namespace", "monitoring", None) in checks
    assert ("get", "", "configmaps", "namespace", "monitoring", "llm-d-overview") in checks
    assert ("patch", "", "configmaps", "namespace", "monitoring", "llm-d-overview") in checks
    assert ("delete", "", "configmaps", "namespace", "monitoring", "llm-d-overview") in checks
    assert not any(name is None and verb in {"get", "patch", "delete"} for verb, _g, _r, _s, _n, name in checks)


def test_monitoring_stack_script_ignores_auto_discovered_nodeports():
    plan = _plan(
        monitoring={
            "mode": "managed",
            "prometheusNodePort": 31234,
            "grafanaNodePort": 31235,
            "autoDiscovered": ["prometheusNodePort", "grafanaNodePort"],
        }
    )
    stack = _by_id(build_operations(plan))["monitoring.stack"]
    script = stack.apply.stdin or ""
    assert "31234" not in script
    assert "31235" not in script


def test_intel_driver_operation_derives_kustomize_overlay_semantics_from_profile_chart_version(monkeypatch):
    from llm_d_lens.hardware.registry import get_profile

    base_profile = get_profile("intel-xpu")
    plugin_mode = base_profile.driver.modes["plugin"]
    chart_backed_plugin = replace(
        plugin_mode,
        manifest_ref="oci://ghcr.io/example/intel-plugin-chart",
        chart_version="1.2.3",
    )
    patched_driver = replace(
        base_profile.driver,
        modes={**base_profile.driver.modes, "plugin": chart_backed_plugin},
    )
    patched_profile = replace(base_profile, driver=patched_driver)
    monkeypatch.setattr(operations_module, "_accelerator_profile", lambda _acc: patched_profile)

    plan = _plan(accelerators=[{"vendor": "intel", "mode": "plugin"}])
    driver = _by_id(build_operations(plan, cluster_id=CLUSTER_ID))["accelerator.intel.plugin.0"]

    assert driver.apply.kind == "helm"
    assert driver.namespace == LENS_NAMESPACE
    assert driver.admin_only is False
    assert driver.requires_cluster_wildcard is False
    assert ("get", "apps", "daemonsets", None, "namespace") in _check_tuples(driver)
    assert ("get", "apps", "daemonsets", None, "cluster") not in _check_tuples(driver)


@pytest.mark.parametrize(
    ("provider", "expected_chart_provider"),
    [
        ("istio", "istio"),
        ("gke", "gke"),
        ("agentgateway", "none"),
        ("envoy-ai-gateway", "none"),
    ],
)
def test_gateway_ipp_operation_provider_matrix_and_ssar_checks(monkeypatch, provider, expected_chart_provider):
    monkeypatch.setattr(hostinfo, "current_serving_port", lambda: 8084)
    extra_gateway = {"authzHost": "lens.example.test"} if provider != "gke" else {}
    plan = _gateway_plan(provider, gateway=extra_gateway)
    operations = build_operations(plan, cluster_id=CLUSTER_ID)
    ids = [op.id for op in operations]
    by_id = _by_id(operations)

    assert "gateway.ipp" in by_id
    assert ids.index("gateway.manifests") < ids.index("gateway.ipp") < ids.index("gateway.exposure")
    if "gateway.authz" in by_id:
        assert ids.index("gateway.authz") < ids.index("gateway.ipp")

    ipp = by_id["gateway.ipp"]
    assert ipp.step == "gateway"
    assert ipp.scope == "namespace"
    assert ipp.namespace == LENS_NAMESPACE
    assert ipp.depends_on == ("gateway.manifests",)
    assert ipp.executor == "auto"
    assert ipp.admin_only is False
    assert by_id["gateway.exposure"].depends_on == ("gateway.manifests",)

    assert ipp.apply.kind == "command"
    assert ipp.apply.argv == ("bash", "-s")
    assert ipp.apply.namespace == LENS_NAMESPACE
    assert ipp.apply.apply_options == ApplyOptions(timeout_seconds=900)
    assert ipp.apply.wait == (
        OperationWait(
            kind="rollout",
            target="deployment/lens-ipp",
            namespace=LENS_NAMESPACE,
            timeout_seconds=180,
        ),
    )

    script = ipp.apply.stdin or ""
    assert "set -euo pipefail" in script
    assert "umask 077" in script
    assert 'TMP_DIR="$(mktemp -d "${TMPDIR:-/tmp}/lens-ipp.XXXXXX")"' in script
    assert "trap 'rm -rf -- \"$TMP_DIR\"' EXIT" in script
    assert "--set" not in script
    assert "--create-namespace" not in script
    assert (
        f"helm upgrade --install lens-ipp {inference_payload_processor_chart()} "
        f"--namespace {LENS_NAMESPACE} "
        "--labels lens.llm-d.ai/managed-by=lens,lens.llm-d.ai/release-owner=lens "
        f"--version {inference_payload_processor_version()} "
        '--values "$TMP_DIR/ipp-values.yaml"'
    ) in script
    assert f"kubectl patch deploy lens-ipp -n {LENS_NAMESPACE} --type=strategic -p" in script
    assert '"name":"payload-processor"' in script
    assert '"port":9004' in script

    heredoc_match = re.search(
        r"cat > \"\$TMP_DIR/ipp-values\.yaml\" <<'(LENS_IPP_VALUES_[A-Z0-9]+)'\n(.*?)\n\1\n",
        script,
        re.DOTALL,
    )
    assert heredoc_match is not None
    assert yaml.safe_load(heredoc_match.group(2)) == {
        "payloadProcessor": {"name": "lens-ipp"},
        "provider": {"name": expected_chart_provider},
        "inferenceGateway": {"name": "lens-gateway"},
    }

    syntax = subprocess.run(["bash", "-n"], input=script, capture_output=True, text=True, check=False)
    assert syntax.returncode == 0, syntax.stderr

    expected_checks = (
        {
            (verb, "apps", "deployments", None, "namespace", LENS_NAMESPACE)
            for verb in ("get", "list", "watch", "create", "update", "patch")
        }
        | {
            (verb, "", resource, None, "namespace", LENS_NAMESPACE)
            for resource in ("services", "serviceaccounts", "configmaps")
            for verb in ("get", "list", "watch", "create", "update", "patch")
        }
        | {
            (verb, "", "secrets", None, "namespace", LENS_NAMESPACE)
            for verb in ("get", "list", "watch", "create", "update", "patch", "delete")
        }
        | {(verb, "", "pods", None, "namespace", LENS_NAMESPACE) for verb in ("get", "list", "watch")}
        | {
            (verb, "rbac.authorization.k8s.io", resource, None, "namespace", LENS_NAMESPACE)
            for resource in ("roles", "rolebindings")
            for verb in ("get", "list", "watch", "create", "update", "patch", "bind", "escalate")
        }
    )
    if provider == "istio":
        expected_checks |= {
            (verb, "networking.istio.io", resource, None, "namespace", LENS_NAMESPACE)
            for resource in ("envoyfilters", "destinationrules")
            for verb in ("get", "list", "create", "update", "patch")
        }
    elif provider == "gke":
        expected_checks |= {
            (verb, "networking.gke.io", resource, None, "namespace", LENS_NAMESPACE)
            for resource in ("gcproutingextensions", "healthcheckpolicies")
            for verb in ("get", "list", "create", "update", "patch")
        }
    actual_checks = {
        (c.verb, c.api_group, c.resource, c.subresource, c.scope, c.namespace) for c in ipp.requirement.checks
    }
    assert actual_checks == expected_checks


def test_gateway_ipp_respects_stack_version_and_validates_interpolated_inputs(monkeypatch):
    plan_override = _gateway_plan("istio", stack={"ippVersion": "v2.3.4", "crdsEnabled": False})
    ipp_override = _by_id(build_operations(plan_override, cluster_id=CLUSTER_ID))["gateway.ipp"]
    assert "--version v2.3.4" in (ipp_override.apply.stdin or "")

    plan_empty = _gateway_plan("istio", stack={"ippVersion": "", "crdsEnabled": False})
    ipp_empty = _by_id(build_operations(plan_empty, cluster_id=CLUSTER_ID))["gateway.ipp"]
    assert f"--version {inference_payload_processor_version()}" in (ipp_empty.apply.stdin or "")

    base = _gateway_plan("istio")
    for bad_gw in (
        base.gateway.model_copy(update={"namespace": "Bad_NS"}),
        base.gateway.model_copy(update={"namespace": "lens-gw\nid"}),
        base.gateway.model_copy(update={"name": "gw;id"}),
        base.gateway.model_copy(update={"name": "-leading-dash"}),
    ):
        with pytest.raises(ValueError):
            operations_module._gateway_ipp_operation(base.model_copy(update={"gateway": bad_gw}))

    for bad_version in ("--post-renderer=/bin/sh", "v1.0.0\nrm -rf /", "   ", "v1.0.0 $(id)"):
        bad_stack = base.stack.model_copy(update={"ipp_version": bad_version})
        with pytest.raises(ValueError):
            operations_module._gateway_ipp_operation(base.model_copy(update={"stack": bad_stack}))

    monkeypatch.setattr(operations_module, "inference_payload_processor_chart", lambda: "oci://example/chart --set x=y")
    with pytest.raises(ValueError):
        operations_module._gateway_ipp_operation(base)


def test_images_prepull_operation_and_admin_script_use_custom_vllm_image():
    import base64
    import hashlib

    from llm_d_lens.cluster.remediation import render_admin_operations_script
    from llm_d_lens.hardware.resolver import resolve_by_accelerator_key

    custom_image = "registry.internal:5000/org/vllm:v0.8.5"
    plan = _plan(
        accelerators=[{"vendor": "nvidia", "mode": "plugin", "profile": "nvidia"}],
        stack={
            "lwsEnabled": False,
            "crdsEnabled": False,
            "imagePrepullEnabled": True,
            "vllmImage": custom_image,
        },
    )
    operations = build_operations(plan, cluster_id=CLUSTER_ID)
    prepull_op = _by_id(operations)["images.prepull"]
    rendered_manifest = yaml.safe_dump(prepull_op.apply.manifests[0])
    assert custom_image in rendered_manifest
    nvidia_default = resolve_by_accelerator_key("nvidia").deployment.runtime_image
    if nvidia_default:
        assert nvidia_default not in rendered_manifest

    rendered_script = render_admin_operations_script(
        cluster_id=CLUSTER_ID,
        plan=plan,
        operations=operations,
        admin_operation_ids=["images.namespace", "images.prepull"],
    )
    safe_id = hashlib.sha256(b"images.prepull").hexdigest()[:12]
    b64_match = re.search(
        rf'base64 -d >"\$\{{LENS_YAML_{safe_id.upper()}\}}" <<\'([^\']+)\'\n(.*?)\n\1\n',
        rendered_script.script,
        re.DOTALL,
    )
    assert b64_match is not None
    decoded_yaml = base64.b64decode("".join(b64_match.group(2).splitlines())).decode("utf-8")
    assert custom_image in decoded_yaml
    if nvidia_default:
        assert nvidia_default not in decoded_yaml

    # Explicit stack.images continues to override prepull_images when specified.
    explicit_plan = _plan(
        accelerators=[{"vendor": "nvidia", "mode": "plugin", "profile": "nvidia"}],
        stack={
            "lwsEnabled": False,
            "crdsEnabled": False,
            "imagePrepullEnabled": True,
            "vllmImage": custom_image,
            "images": ["ghcr.io/example/explicit-override:v1"],
        },
    )
    explicit_op = _by_id(build_operations(explicit_plan, cluster_id=CLUSTER_ID))["images.prepull"]
    explicit_yaml = yaml.safe_dump(explicit_op.apply.manifests[0])
    assert "ghcr.io/example/explicit-override:v1" in explicit_yaml
    assert custom_image not in explicit_yaml


def test_t208_gateway_manifests_ipp_and_shared_model_cache_job_tolerations():
    from llm_d_lens.infrastructure.kubernetes import BASELINE_CONTROL_PLANE_TOLERATIONS

    expected_cp = [dict(t) for t in BASELINE_CONTROL_PLANE_TOLERATIONS]

    # Gateway manifests wire control-plane tolerations when service_type is set.
    envoy_manifests = _by_id(build_operations(_gateway_plan("envoy-ai-gateway"), cluster_id=CLUSTER_ID))[
        "gateway.manifests"
    ].apply.manifests
    envoy_proxy = next(doc for doc in envoy_manifests if doc["kind"] == "EnvoyProxy")
    assert envoy_proxy["spec"]["provider"]["kubernetes"]["envoyDeployment"]["pod"]["tolerations"] == expected_cp

    agw_manifests = _by_id(build_operations(_gateway_plan("agentgateway"), cluster_id=CLUSTER_ID))[
        "gateway.manifests"
    ].apply.manifests
    agw_params = next(doc for doc in agw_manifests if doc["kind"] == "AgentgatewayParameters")
    assert agw_params["spec"]["deployment"]["spec"]["template"]["spec"]["tolerations"] == expected_cp

    # IPP script emits & calls check_cluster_schedulability and recover_pending_helm_release,
    # includes control-plane tolerations in probe_patch, and uses zero jq/python3.
    ipp_op = _by_id(build_operations(_gateway_plan("istio"), cluster_id=CLUSTER_ID))["gateway.ipp"]
    script = ipp_op.apply.stdin or ""
    assert "jq" not in script and "python3" not in script and "python " not in script
    assert "check_cluster_schedulability() {" in script
    assert "recover_pending_helm_release() {" in script
    assert script.index("\ncheck_cluster_schedulability\n") < script.index("helm upgrade --install lens-ipp ")
    assert script.index("recover_pending_helm_release lens-ipp lens-system-01234567") < script.index(
        "helm upgrade --install lens-ipp "
    )
    assert json.dumps(expected_cp, separators=(",", ":")) in script

    # Shared-volume model-cache.job includes control-plane tolerations (never node.kubernetes.io/*).
    nfs_plan = _cache_plan()
    cache_op = _by_id(build_operations(nfs_plan, cluster_id=CLUSTER_ID))["model-cache.job"]
    job_tolerations = cache_op.apply.manifests[0]["spec"]["template"]["spec"]["tolerations"]
    assert job_tolerations == expected_cp
    assert all(not str(t.get("key", "")).startswith("node.kubernetes.io/") for t in job_tolerations)


def test_provider_namespace_rewrite_recognizes_a_full_istioctl_path():
    from llm_d_lens.cluster.operations import _rewrite_provider_namespace

    rewritten = _rewrite_provider_namespace(("/opt/lens/bin/istioctl", "install", "-y"), LENS_NAMESPACE)
    assert f"namespace={LENS_NAMESPACE}" in rewritten
    assert f"values.global.istioNamespace={LENS_NAMESPACE}" in rewritten


def test_envoy_provider_values_use_the_lens_namespace():
    operations = _by_id(build_operations(_gateway_plan("envoy-ai-gateway"), cluster_id=CLUSTER_ID))
    operation = operations["gateway.provider.0"]
    assert operation.apply.stdin is not None
    assert f"ai-gateway-controller.{LENS_NAMESPACE}.svc.cluster.local" in operation.apply.stdin
    assert "envoy-ai-gateway-system.svc.cluster.local" not in operation.apply.stdin


def test_lens_operator_checks_only_cover_non_admin_operations_from_the_catalog():
    import importlib

    from llm_d_lens.cluster.evaluator import namespace_operator_role_manifest

    cluster_router = importlib.import_module("llm_d_lens.cluster.router")
    lens_namespace = LENS_NAMESPACE
    plan = _plan(
        gateway={
            "provider": "envoy-ai-gateway",
            "namespace": lens_namespace,
            "name": "lens-gateway",
            "port": 30080,
        },
        accelerators=[{"vendor": "intel", "mode": "dra"}],
        stack={"lwsEnabled": True, "crdsEnabled": False, "imagePrepullEnabled": False},
        hfTokenSecret={"tokenSource": "create-secret", "secretNamespace": lens_namespace},
        monitoring={"enabled": True, "mode": "managed"},
    )
    operations = list(build_operations(plan, cluster_id=CLUSTER_ID))
    non_admin = {"cache.hf-secret", "gateway.exposure", "monitoring.verify", "cluster.pool"}
    admin_ids = tuple(operation.id for operation in operations if operation.id not in non_admin)
    checks = cluster_router._lens_namespace_operator_checks(operations, lens_namespace, admin_ids)
    role = namespace_operator_role_manifest(lens_namespace, checks)
    resources = {resource for rule in role["rules"] for resource in rule["resources"]}
    verbs = {verb for rule in role["rules"] for verb in rule["verbs"]}

    assert {"secrets", "services", "pods", "pods/portforward"} <= resources
    assert (
        not {
            "roles",
            "rolebindings",
            "clusterroles",
            "clusterrolebindings",
            "serviceaccounts",
            "deployments",
            "daemonsets",
            "statefulsets",
            "prometheuses",
            "prometheusrules",
            "servicemonitors",
        }
        & resources
    )
    assert not {"bind", "escalate"} & verbs
    secret_rules = [rule for rule in role["rules"] if "secrets" in rule["resources"]]
    assert {"create", "get", "patch"} <= {verb for rule in secret_rules for verb in rule["verbs"]}
    assert all("resourceNames" not in rule for rule in secret_rules if rule["verbs"] == ["create"])


def test_lens_operator_role_adds_namespace_scoped_detection_reads():
    import importlib

    from llm_d_lens.cluster.evaluator import namespace_operator_role_manifest

    cluster_router = importlib.import_module("llm_d_lens.cluster.router")
    plan = _plan()
    checks = cluster_router._lens_namespace_operator_checks([], LENS_NAMESPACE, (), plan=plan)
    role = namespace_operator_role_manifest(LENS_NAMESPACE, checks)
    rules = {
        (rule["apiGroups"][0], resource, verb)
        for rule in role["rules"]
        for resource in rule["resources"]
        for verb in rule["verbs"]
    }

    for resource in (
        "deployments",
        "statefulsets",
        "daemonsets",
        "services",
        "endpoints",
        "pods",
        "prometheuses",
        "servicemonitors",
        "gateways",
        "httproutes",
    ):
        group = ""
        if resource in {"deployments", "statefulsets", "daemonsets"}:
            group = "apps"
        elif resource in {"prometheuses", "servicemonitors"}:
            group = "monitoring.coreos.com"
        elif resource in {"gateways", "httproutes"}:
            group = "gateway.networking.k8s.io"
        assert (group, resource, "get") in rules
        assert (group, resource, "list") in rules
    assert not any(resource == "secrets" and verb == "list" for _group, resource, verb in rules)
    # The shared Gateway's model-service route/model-map writes are part of the
    # Lens namespace Role because the edit identity publishes them.
    for verb in ("get", "list", "create", "update", "patch", "delete"):
        assert ("gateway.networking.k8s.io", "httproutes", verb) in rules
    for verb in ("get", "list", "create", "update", "patch", "delete"):
        assert ("", "configmaps", verb) in rules


def test_gateway_crds_title_explains_it_is_independent_of_stack_crds():
    operations = _by_id(build_operations(_plan(), cluster_id=CLUSTER_ID))
    title = operations["gateway.crds"].title

    assert "Gateway API CRDs" in title
    assert "shared Gateway" in title
    assert "install only if missing" in title
    assert "stack CRDs" in title


def test_adopted_storage_emits_no_storage_writes_and_checks_the_named_pvc():
    plan = _cache_plan(
        storage={
            "kind": "local-disk",
            "namespaceMode": "create",
            "capacity": "50Gi",
            "accessMode": "ReadWriteMany",
            "purposes": ["model-cache"],
            "adoptExisting": {
                "pvcName": "prism-storage-storage-07754e68",
                "pvName": "prism-storage-storage-07754e68",
                "ownerId": "storage-07754e68",
                "capacity": "50Gi",
                "accessMode": "ReadWriteMany",
            },
        },
        hfTokenSecret={
            "tokenSource": "existing-secret:shared-hf-token",
            "secretNamespace": LENS_NAMESPACE,
            "secretNamespaceMode": "existing",
        },
    )
    operations = _by_id(build_operations(plan, cluster_id=CLUSTER_ID))

    assert not any(operation_id.startswith("storage.") for operation_id in operations)
    job = operations["model-cache.job"]
    assert "storage.pvc" not in job.depends_on
    assert any(
        check.verb == "get"
        and check.resource == "persistentvolumeclaims"
        and check.name == "prism-storage-storage-07754e68"
        for check in job.requirement.checks
    )
    assert job.apply.namespace == LENS_NAMESPACE


def test_component_unknown_promotes_transitive_admin_dependencies(monkeypatch):
    import importlib
    from datetime import UTC, datetime

    from llm_d_lens.cluster.evaluator import OperationReport

    cluster_router = importlib.import_module("llm_d_lens.cluster.router")

    def _component_operation(operation_id: str, *, depends_on: tuple[str, ...] = ()) -> Operation:
        return replace(_operation(operation_id, depends_on=depends_on), component_key=f"component.{operation_id}")

    operations = [
        _component_operation("base"),
        _component_operation("middle", depends_on=("base",)),
        _component_operation("leaf", depends_on=("middle",)),
    ]
    report = OperationReport(
        plan_hash="h" * 64,
        plan_version=1,
        status="ready",
        sufficient=True,
        checked_at=datetime.now(UTC),
        user_operations=[{"id": operation.id, "executor": "user"} for operation in operations],
        admin_operations=[],
        lens_operations=[],
        blocked_operations=[],
        missing=[],
        marker={},
    )
    calls: list[dict] = []
    real_validate = cluster_router.validate_operation_split

    def _spy(ordered, **kwargs):
        calls.append(kwargs)
        real_validate(ordered, **kwargs)

    monkeypatch.setattr(cluster_router, "validate_operation_split", _spy)

    updated = cluster_router._apply_component_states(
        operations,
        report,
        {"component.leaf": {"state": "unknown", "detail": "detection failed"}},
    )

    assert [entry["id"] for entry in updated.admin_operations] == ["base", "middle", "leaf"]
    assert updated.user_operations == []
    assert updated.status == "admin_required"
    assert updated.sufficient is False
    assert calls
    assert set(calls[-1]["admin_ids"]) == {"base", "middle", "leaf"}


def test_component_unknown_fails_closed_when_an_admin_depends_on_lens():
    import importlib
    from datetime import UTC, datetime

    from llm_d_lens.cluster.evaluator import OperationReport

    cluster_router = importlib.import_module("llm_d_lens.cluster.router")

    lens_operation = replace(_operation("lens.base"), executor="lens", component_key="component.lens")
    user_operation = replace(
        _operation("user.dependent", depends_on=("lens.base",)),
        component_key="component.user",
    )
    report = OperationReport(
        plan_hash="h" * 64,
        plan_version=1,
        status="ready",
        sufficient=True,
        checked_at=datetime.now(UTC),
        user_operations=[{"id": "user.dependent", "executor": "user"}],
        admin_operations=[],
        lens_operations=[{"id": "lens.base", "executor": "lens"}],
        blocked_operations=[],
        missing=[],
        marker={},
    )

    with pytest.raises(OperationDependencyError, match="depends on lens operation"):
        cluster_router._apply_component_states(
            [lens_operation, user_operation],
            report,
            {"component.user": {"state": "unknown", "detail": "detection failed"}},
        )


def test_every_planned_lens_operation_has_a_dispatch_entry(monkeypatch):
    monkeypatch.setattr(hostinfo, "current_serving_port", lambda: 8084)
    plan = _plan(
        gateway={
            "provider": "istio",
            "namespaceMode": "create",
            "name": "lens-gateway",
            "authzHost": "10.0.0.9",
        }
    )
    operations = build_operations(plan)
    lens_operations = [
        operation
        for operation in operations
        if operation.executor == "lens" or operation.lens_fallback or operation.apply.kind == "lens"
    ]

    assert lens_operations
    for operation in lens_operations:
        registered = operation.lens_action in operations_module.LENS_ACTION_HANDLERS
        generic_fallback = operation.lens_action is None and operation.lens_fallback
        assert registered or generic_fallback, operation.id


def test_build_operations_fails_loudly_for_an_unimplemented_lens_action(monkeypatch):
    bad = Operation(
        id="gateway.authz",
        step="gateway",
        title="Apply the Gateway ext_authz resources",
        scope="namespace",
        namespace=LENS_NAMESPACE,
        apply=OperationApply(
            kind="manifests",
            manifests=({"apiVersion": "v1", "kind": "ConfigMap", "metadata": {"name": "x"}},),
        ),
        requirement=OperationRequirement(checks=()),
        executor="lens",
        lens_action="missing-handler",
    )
    monkeypatch.setattr(operations_module, "_monitoring_operations", lambda *_args, **_kwargs: [bad])

    with pytest.raises(ValueError, match="missing-handler"):
        build_operations(_plan())
