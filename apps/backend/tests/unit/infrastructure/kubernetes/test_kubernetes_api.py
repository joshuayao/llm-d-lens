"""Raw SDK contracts using the isolated local API fixture."""

import pytest

from tests.unit.infrastructure.kubernetes.test_kubernetes_reads import cluster_api as cluster_api


@pytest.mark.asyncio
async def test_custom_resource_discovery_uses_served_preferred_version(cluster_api):
    from llm_d_lens.infrastructure.kubernetes.api import query_resource

    responses = {
        "/apis": {
            "groups": [{"name": "resource.k8s.io", "preferredVersion": {"groupVersion": "resource.k8s.io/v1beta1"}}]
        },
        "/apis/resource.k8s.io/v1beta1": {
            "resources": [
                {"name": "resourceslices", "kind": "ResourceSlice", "namespaced": False, "verbs": ["get", "list"]},
            ]
        },
        "/apis/resource.k8s.io/v1beta1/resourceslices": {"items": [{"metadata": {"name": "gpu"}}]},
    }
    cluster_api.response = lambda req: responses[req.path]
    result = await query_resource("resourceslices.resource.k8s.io", kubeconfig=str(cluster_api.config))
    assert result["items"] == [{"metadata": {"name": "gpu"}}]


@pytest.mark.asyncio
async def test_custom_resource_missing_from_preferred_version_uses_other_served_version(cluster_api):
    """A sibling CRD serving v1 makes v1 preferred; v1alpha2-only CRDs must still resolve."""
    from llm_d_lens.infrastructure.kubernetes.api import query_resource

    responses = {
        "/api/v1": {"resources": []},
        "/apis": {
            "groups": [
                {
                    "name": "llm-d.ai",
                    "preferredVersion": {"groupVersion": "llm-d.ai/v1"},
                    "versions": [{"groupVersion": "llm-d.ai/v1"}, {"groupVersion": "llm-d.ai/v1alpha2"}],
                }
            ]
        },
        "/apis/llm-d.ai/v1": {
            "resources": [{"name": "inferenceobjectives", "kind": "InferenceObjective", "namespaced": True}]
        },
        "/apis/llm-d.ai/v1alpha2": {
            "resources": [
                {"name": "inferenceobjectives", "kind": "InferenceObjective", "namespaced": True},
                {
                    "name": "inferencemodelrewrites",
                    "singularName": "inferencemodelrewrite",
                    "kind": "InferenceModelRewrite",
                    "namespaced": True,
                },
            ]
        },
        "/apis/llm-d.ai/v1/inferenceobjectives": {"items": []},
        "/apis/llm-d.ai/v1alpha2/inferencemodelrewrites": {"items": [{"metadata": {"name": "alias"}}]},
    }
    cluster_api.response = lambda req: responses[req.path]
    result = await query_resource("inferencemodelrewrite", all_namespaces=True, kubeconfig=str(cluster_api.config))
    assert result["items"] == [{"metadata": {"name": "alias"}}]
    await query_resource("inferenceobjective", all_namespaces=True, kubeconfig=str(cluster_api.config))
    assert cluster_api.calls[-1][0] == "/apis/llm-d.ai/v1/inferenceobjectives"


@pytest.mark.asyncio
async def test_named_get_retains_fields_and_selector_list_retains_resource_version(cluster_api):
    from llm_d_lens.infrastructure.kubernetes.api import query_resource

    cluster_api.response = {"kind": "Secret", "data": {"key": "eA=="}}
    assert await query_resource("secrets", name="credential", namespace="ns", kubeconfig=str(cluster_api.config)) == {
        "kind": "Secret",
        "data": {"key": "eA=="},
    }
    assert cluster_api.calls[-1][0] == "/api/v1/namespaces/ns/secrets/credential"
    cluster_api.response = {"metadata": {"resourceVersion": "123"}, "items": []}
    result = await query_resource(
        "pods", field_selector="status.phase=Running", all_namespaces=True, kubeconfig=str(cluster_api.config)
    )
    assert result["metadata"]["resourceVersion"] == "123"
    assert cluster_api.calls[-1][1]["fieldSelector"] == "status.phase=Running"


@pytest.mark.asyncio
async def test_strict_query_does_not_swallow_forbidden(cluster_api):
    from kubernetes.aio.client.exceptions import ApiException

    from llm_d_lens.infrastructure.kubernetes.api import query_resource

    cluster_api.status = 403
    with pytest.raises(ApiException) as error:
        await query_resource("nodes", kubeconfig=str(cluster_api.config))
    assert error.value.status == 403


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "alias,path",
    [
        ("ingress", "/apis/networking.k8s.io/v1/namespaces/selected/ingresses"),
        ("networkpolicy", "/apis/networking.k8s.io/v1/namespaces/selected/networkpolicies"),
        ("storageclass", "/apis/storage.k8s.io/v1/storageclasses"),
        ("deployment.apps", "/apis/apps/v1/namespaces/selected/deployments"),
        ("Deployment.apps", "/apis/apps/v1/namespaces/selected/deployments"),
        ("ServiceAccount", "/api/v1/namespaces/selected/serviceaccounts"),
        ("PersistentVolumeClaim", "/api/v1/namespaces/selected/persistentvolumeclaims"),
        ("ClusterRole", "/apis/rbac.authorization.k8s.io/v1/clusterroles"),
    ],
)
async def test_builtin_singular_aliases(cluster_api, alias, path):
    from llm_d_lens.infrastructure.kubernetes.api import query_resource

    await query_resource(alias, kubeconfig=str(cluster_api.config))
    assert cluster_api.calls[-1][0] == path


@pytest.mark.asyncio
async def test_core_version_is_not_an_api_group(cluster_api):
    from kubernetes.aio.client.exceptions import ApiException

    from llm_d_lens.infrastructure.kubernetes.api import query_resource

    cluster_api.response = {"groups": []}
    with pytest.raises(ApiException) as error:
        await query_resource("nodes.v1", kubeconfig=str(cluster_api.config))
    assert error.value.status == 404
    assert all(path != "/api/v1/nodes" for path, _, _ in cluster_api.calls)


@pytest.mark.asyncio
async def test_later_page_forbidden_never_returns_partial_data(cluster_api):
    from kubernetes.aio.client.exceptions import ApiException

    from llm_d_lens.infrastructure.kubernetes.api import query_resource

    def response(request):
        if request.query.get("continue"):
            cluster_api.status = 403
            return {"message": "forbidden"}
        return {"items": [{"metadata": {"name": "first"}}], "metadata": {"continue": "next"}}

    cluster_api.response = response
    with pytest.raises(ApiException) as error:
        await query_resource("pods", kubeconfig=str(cluster_api.config))
    assert error.value.status == 403
    assert len(cluster_api.calls) == 2


@pytest.mark.asyncio
async def test_raw_labels_unknown_fields_and_list_metadata_survive_pages(cluster_api):
    from llm_d_lens.infrastructure.kubernetes.api import query_resource

    first = {"metadata": {"labels": {"example.com/key": "v"}, "name": "first"}, "futureField": {"flag": True}}
    cluster_api.response = lambda request: (
        {"apiVersion": "v1", "kind": "PodList", "items": [{"metadata": {"name": "second"}}]}
        if request.query.get("continue")
        else {
            "apiVersion": "v1",
            "kind": "PodList",
            "items": [first],
            "metadata": {"continue": "next", "resourceVersion": "42", "remainingItemCount": 1},
        }
    )
    result = await query_resource("pods", kubeconfig=str(cluster_api.config))
    assert result["items"] == [
        {**first, "kind": "Pod", "apiVersion": "v1"},
        {"metadata": {"name": "second"}, "kind": "Pod", "apiVersion": "v1"},
    ]
    assert result["metadata"] == {"resourceVersion": "42", "continue": ""}
    assert result["kind"] == "PodList"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "list_kind,version,kind",
    [
        ("PodList", "v1", "Pod"),
        ("DeploymentList", "apps/v1", "Deployment"),
        ("PersistentVolumeClaimList", "v1", "PersistentVolumeClaim"),
        ("PersistentVolumeList", "v1", "PersistentVolume"),
        ("ResourceSliceList", "resource.k8s.io/v1beta1", "ResourceSlice"),
    ],
)
async def test_list_items_receive_missing_type_metadata(cluster_api, list_kind, version, kind):
    from llm_d_lens.infrastructure.kubernetes.api import query_resource

    cluster_api.response = {
        "kind": list_kind,
        "apiVersion": version,
        "items": [{"metadata": {"name": "first"}}, {"kind": "ExistingKind", "apiVersion": "example.com/v2"}],
    }
    result = await query_resource("pods", kubeconfig=str(cluster_api.config))
    assert result["items"][0] == {"metadata": {"name": "first"}, "kind": kind, "apiVersion": version}
    assert result["items"][1] == {"kind": "ExistingKind", "apiVersion": "example.com/v2"}


@pytest.mark.asyncio
async def test_generic_list_does_not_invent_item_types(cluster_api):
    from llm_d_lens.infrastructure.kubernetes.api import query_resource

    cluster_api.response = {"kind": "List", "apiVersion": "v1", "items": [{"metadata": {"name": "mixed"}}]}
    result = await query_resource("pods", kubeconfig=str(cluster_api.config))
    assert result["items"] == [{"metadata": {"name": "mixed"}}]


@pytest.mark.asyncio
async def test_pooled_session_revalidates_token_and_deleted_configuration(cluster_api):
    from kubernetes.aio.config.config_exception import ConfigException

    from llm_d_lens.infrastructure.kubernetes.api import api_session, query_resource
    from llm_d_lens.infrastructure.kubernetes.pool import close_pool, start_pool

    await start_pool()
    try:
        async with api_session(str(cluster_api.config)) as (first, _):
            pass
        async with api_session(str(cluster_api.config)) as (second, _):
            assert second is first
        await query_resource("nodes", kubeconfig=str(cluster_api.config))
        cluster_api.write_config(credential="rotated")
        async with api_session(str(cluster_api.config)) as (rotated, _):
            assert rotated is not first
        await query_resource("nodes", kubeconfig=str(cluster_api.config))
        assert [call[2] for call in cluster_api.calls] == ["Bearer test-a", "Bearer rotated"]
        cluster_api.config.unlink()
        with pytest.raises(ConfigException):
            await query_resource("nodes", kubeconfig=str(cluster_api.config))
        assert len(cluster_api.calls) == 2
    finally:
        await close_pool()


@pytest.mark.asyncio
async def test_static_client_certificate_over_local_mutual_tls(tmp_path):
    import ipaddress
    import ssl
    from datetime import UTC, datetime, timedelta

    import yaml
    from aiohttp import web

    pytest.importorskip("cryptography")
    from cryptography import x509
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import rsa
    from cryptography.x509.oid import NameOID

    from llm_d_lens.infrastructure.kubernetes.api import query_resource
    from llm_d_lens.infrastructure.kubernetes.pool import close_pool, start_pool

    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "local-fixture")])
    now = datetime.now(UTC)
    certificate = (
        x509.CertificateBuilder()
        .subject_name(name)
        .issuer_name(name)
        .public_key(key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - timedelta(minutes=1))
        .not_valid_after(now + timedelta(days=1))
        .add_extension(x509.BasicConstraints(ca=True, path_length=None), critical=True)
        .add_extension(x509.SubjectAlternativeName([x509.IPAddress(ipaddress.ip_address("127.0.0.1"))]), critical=False)
        .sign(key, hashes.SHA256())
    )
    cert_path, key_path = tmp_path / "cert.pem", tmp_path / "key.pem"
    cert_path.write_bytes(certificate.public_bytes(serialization.Encoding.PEM))
    key_path.write_bytes(
        key.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, serialization.NoEncryption())
    )
    key_path.chmod(0o600)
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    context.load_cert_chain(cert_path, key_path)
    context.load_verify_locations(cafile=cert_path)
    context.verify_mode = ssl.CERT_REQUIRED
    peers = []

    async def handle(request):
        peers.append(request.transport.get_extra_info("peercert"))
        return web.json_response({"items": [{"metadata": {"name": "tls-node"}}]})

    app = web.Application()
    app.router.add_get("/api/v1/nodes", handle)
    runner = web.AppRunner(app)
    await runner.setup()
    try:
        await web.TCPSite(runner, "127.0.0.1", 0, ssl_context=context).start()
        host, port = runner.addresses[0]
        config = tmp_path / "config.yaml"
        config.write_text(
            yaml.safe_dump(
                {
                    "apiVersion": "v1",
                    "kind": "Config",
                    "current-context": "local",
                    "clusters": [
                        {
                            "name": "local",
                            "cluster": {"server": f"https://{host}:{port}", "certificate-authority": str(cert_path)},
                        }
                    ],
                    "users": [
                        {"name": "reader", "user": {"client-certificate": str(cert_path), "client-key": str(key_path)}}
                    ],
                    "contexts": [{"name": "local", "context": {"cluster": "local", "user": "reader"}}],
                }
            )
        )
        await start_pool()
        try:
            for _ in range(2):
                result = await query_resource("nodes", kubeconfig=str(config))
                assert result["items"][0]["metadata"]["name"] == "tls-node"
        finally:
            await close_pool()
        assert len(peers) == 2 and all(peers)
        assert cert_path.exists() and key_path.exists()
    finally:
        await runner.cleanup()


def test_taint_toleration_and_condition_helpers():
    from llm_d_lens.infrastructure.kubernetes import (
        BASELINE_CONTROL_PLANE_TOLERATIONS,
        CONTROL_PLANE_TAINT_KEYS,
        DAEMONSET_NOSCHEDULE_TOLERATIONS,
        KUBELET_CONDITION_TAINT_PREFIX,
        KUBELET_PRESSURE_CONDITIONS,
        STATIC_TOLERABLE_EFFECTS,
        common_cluster_static_tolerations,
        extract_node_conditions,
        extract_node_taints,
        is_kubelet_condition_taint,
        merge_tolerations,
        static_tolerations_for_node,
        taint_to_toleration,
    )

    assert KUBELET_CONDITION_TAINT_PREFIX == "node.kubernetes.io/"
    assert KUBELET_PRESSURE_CONDITIONS == ("DiskPressure", "MemoryPressure", "PIDPressure", "NetworkUnavailable")
    assert CONTROL_PLANE_TAINT_KEYS == ("node-role.kubernetes.io/control-plane", "node-role.kubernetes.io/master")
    assert frozenset({"NoSchedule", "PreferNoSchedule"}) == STATIC_TOLERABLE_EFFECTS
    assert DAEMONSET_NOSCHEDULE_TOLERATIONS == ({"operator": "Exists", "effect": "NoSchedule"},)

    assert is_kubelet_condition_taint(None) is True
    assert is_kubelet_condition_taint("") is True
    assert is_kubelet_condition_taint("node.kubernetes.io/disk-pressure") is True
    assert is_kubelet_condition_taint("nvidia.com/gpu") is False

    # taint_to_toleration omits "value" for Exists and rejects condition / NoExecute taints
    assert taint_to_toleration(
        {"key": "node-role.kubernetes.io/control-plane", "value": "", "effect": "NoSchedule"}
    ) == {
        "key": "node-role.kubernetes.io/control-plane",
        "operator": "Exists",
        "effect": "NoSchedule",
    }
    assert "value" not in (taint_to_toleration({"key": "dedicated", "value": None, "effect": "PreferNoSchedule"}) or {})
    assert taint_to_toleration({"key": "nvidia.com/gpu", "value": "present", "effect": "NoSchedule"}) == {
        "key": "nvidia.com/gpu",
        "operator": "Equal",
        "value": "present",
        "effect": "NoSchedule",
    }
    assert taint_to_toleration({"key": "node.kubernetes.io/disk-pressure", "effect": "NoSchedule"}) is None
    assert taint_to_toleration({"key": "nvidia.com/gpu", "value": "present", "effect": "NoExecute"}) is None

    # extract_node_conditions cross-checks both status.conditions and node.kubernetes.io/* taints
    tainted_node = {
        "metadata": {"name": "n-tainted"},
        "spec": {
            "taints": [
                {"key": "node.kubernetes.io/disk-pressure", "effect": "NoSchedule"},
                {"key": "node.kubernetes.io/network-unavailable", "effect": "NoSchedule"},
                {"key": "nvidia.com/gpu", "value": "true", "effect": "NoSchedule"},
            ]
        },
        "status": {"conditions": [{"type": "Ready", "status": "True"}]},
    }
    conds = extract_node_conditions(tainted_node)
    assert conds == {
        "ready": True,
        "unschedulable": False,
        "diskPressure": True,
        "memoryPressure": False,
        "pidPressure": False,
        "networkUnavailable": True,
    }
    assert len(extract_node_taints(tainted_node)) == 3
    assert static_tolerations_for_node(tainted_node) == [
        {"key": "nvidia.com/gpu", "operator": "Equal", "value": "true", "effect": "NoSchedule"}
    ]

    # merge_tolerations strips condition/wildcard entries when strip_kubelet_conditions=True and returns fresh dicts
    merged = merge_tolerations(
        BASELINE_CONTROL_PLANE_TOLERATIONS,
        [
            {"key": "node.kubernetes.io/disk-pressure", "operator": "Exists"},
            {"operator": "Exists", "effect": "NoSchedule"},
            {"key": "nvidia.com/gpu", "operator": "Equal", "value": "true", "effect": "NoSchedule"},
            {"key": "nvidia.com/gpu", "operator": "Equal", "value": "true", "effect": "NoSchedule"},
        ],
        strip_kubelet_conditions=True,
    )
    assert len(merged) == 3
    assert merged[0] is not BASELINE_CONTROL_PLANE_TOLERATIONS[0]
    assert merged[-1]["key"] == "nvidia.com/gpu"

    # common_cluster_static_tolerations: mixed CPU + GPU keeps CPU-safe (excludes GPU taint), GPU-only includes GPU taint
    cpu_node = {
        "metadata": {"name": "cpu-1"},
        "status": {"conditions": [{"type": "Ready", "status": "True"}]},
    }
    gpu_node = {
        "metadata": {"name": "gpu-1"},
        "spec": {"taints": [{"key": "nvidia.com/gpu", "value": "true", "effect": "NoSchedule"}]},
        "status": {"conditions": [{"type": "Ready", "status": "True"}]},
    }
    mixed = common_cluster_static_tolerations([cpu_node, gpu_node], include_control_plane_baseline=False)
    assert mixed == []
    gpu_only = common_cluster_static_tolerations([gpu_node, tainted_node], include_control_plane_baseline=False)
    # tainted_node has disk-pressure so it is excluded from intersection; gpu_node contributes nvidia.com/gpu
    assert gpu_only == [{"key": "nvidia.com/gpu", "operator": "Equal", "value": "true", "effect": "NoSchedule"}]


@pytest.mark.asyncio
async def test_cluster_schedulability_python_and_disk_pressure_enrichment():
    import json

    from llm_d_lens.infrastructure.kubernetes import (
        ClusterUnschedulableError,
        check_cluster_schedulability,
        ensure_cluster_schedulable,
        inspect_node_disk_pressure_details,
    )
    from llm_d_lens.infrastructure.process import CommandResult

    class _FakeRunner:
        def __init__(self, nodes_payload, *, stats_rc=0, cfg_rc=0, nodes_rc=0):
            self.nodes_payload = nodes_payload
            self.stats_rc = stats_rc
            self.cfg_rc = cfg_rc
            self.nodes_rc = nodes_rc
            self.raw_calls: list[str] = []

        async def run(self, argv, **_kwargs):
            if list(argv[:3]) == ["kubectl", "get", "nodes"]:
                return CommandResult(tuple(argv), self.nodes_rc, json.dumps(self.nodes_payload), "")
            if list(argv[:3]) == ["kubectl", "get", "--raw"]:
                path = argv[3]
                self.raw_calls.append(path)
                if path.endswith("/proxy/stats/summary"):
                    if self.stats_rc != 0:
                        return CommandResult(tuple(argv), self.stats_rc, "", "Forbidden")
                    return CommandResult(
                        tuple(argv),
                        0,
                        json.dumps(
                            {
                                "node": {
                                    "fs": {"availableBytes": 5 * 1024**3, "capacityBytes": 100 * 1024**3},
                                    "runtime": {
                                        "imageFs": {"availableBytes": 2 * 1024**3, "capacityBytes": 50 * 1024**3}
                                    },
                                }
                            }
                        ),
                        "",
                    )
                if path.endswith("/proxy/configz"):
                    if self.cfg_rc != 0:
                        return CommandResult(tuple(argv), self.cfg_rc, "", "Forbidden")
                    return CommandResult(
                        tuple(argv),
                        0,
                        json.dumps(
                            {"kubeletconfig": {"evictionHard": {"nodefs.available": "10%", "imagefs.available": "15%"}}}
                        ),
                        "",
                    )
            return CommandResult(tuple(argv), 1, "", "unexpected")

    # Invalid node_name rejected without running kubectl
    bad_runner = _FakeRunner({"items": []})
    assert await inspect_node_disk_pressure_details(bad_runner, "../etc/passwd") is None
    assert bad_runner.raw_calls == []

    # 0/1 DiskPressure -> ClusterUnschedulableError with nodefs/imagefs + evictionHard
    pressured_node = {
        "metadata": {"name": "worker-1"},
        "spec": {"taints": [{"key": "node.kubernetes.io/disk-pressure", "effect": "NoSchedule"}]},
        "status": {
            "conditions": [
                {"type": "Ready", "status": "True"},
                {"type": "DiskPressure", "status": "True"},
            ]
        },
    }
    dp_runner = _FakeRunner({"items": [pressured_node]})
    with pytest.raises(ClusterUnschedulableError) as exc_info:
        await ensure_cluster_schedulable(runner=dp_runner)
    summary = exc_info.value.report.summary
    assert "0/1 schedulable healthy nodes" in summary
    assert "worker-1" in summary
    assert "nodefs: 5.0/100.0 GiB (5.0% free)" in summary
    assert "nodefs.available=10%" in summary
    assert "imagefs: 2.0/50.0 GiB (4.0% free)" in summary

    # 403 on proxy endpoints degrades gracefully without crashing
    rbac_runner = _FakeRunner({"items": [pressured_node]}, stats_rc=1, cfg_rc=1)
    with pytest.raises(ClusterUnschedulableError) as exc_rbac:
        await ensure_cluster_schedulable(runner=rbac_runner)
    assert "worker-1" in exc_rbac.value.report.summary

    # 1/2 partial pressure returns report without raising
    healthy_node = {
        "metadata": {"name": "worker-2"},
        "status": {"conditions": [{"type": "Ready", "status": "True"}]},
    }
    partial_runner = _FakeRunner({"items": [pressured_node, healthy_node]})
    partial_report = await ensure_cluster_schedulable(runner=partial_runner)
    assert partial_report is not None
    assert partial_report.has_schedulable_node is True
    assert partial_report.schedulable_nodes == ["worker-2"]
    assert len(partial_report.unschedulable_nodes) == 1

    # Failed / empty node list returns None gracefully
    assert await check_cluster_schedulability(runner=_FakeRunner({"items": []})) is None
    assert await check_cluster_schedulability(runner=_FakeRunner({"items": [healthy_node]}, nodes_rc=1)) is None


@pytest.mark.asyncio
async def test_recover_pending_helm_release_cleans_incomplete_hook_jobs_only():
    import json

    from llm_d_lens.infrastructure.kubernetes import recover_pending_helm_release
    from llm_d_lens.infrastructure.process import CommandResult

    class _HookJobRunner:
        def __init__(self):
            self.deleted_jobs: list[str] = []

        async def run(self, argv, **_kwargs):
            if argv[:2] == ["helm", "status"]:
                return CommandResult(tuple(argv), 0, json.dumps({"info": {"status": "pending-install"}}), "")
            if argv[:2] == ["helm", "uninstall"]:
                return CommandResult(tuple(argv), 0, "uninstalled", "")
            if argv[:3] == ["kubectl", "get", "jobs"]:
                jobs = [
                    {
                        "metadata": {
                            "name": "llmd-admission-create",
                            "annotations": {"helm.sh/hook": "pre-install", "meta.helm.sh/release-name": "llmd"},
                            "labels": {"app.kubernetes.io/instance": "llmd"},
                        },
                        "status": {"succeeded": 0},
                    },
                    {
                        "metadata": {
                            "name": "llmd-done-hook",
                            "annotations": {"helm.sh/hook": "post-install"},
                            "labels": {"release": "llmd"},
                        },
                        "status": {"succeeded": 1},
                    },
                    {
                        "metadata": {
                            "name": "llmd-non-hook-job",
                            "labels": {"app.kubernetes.io/instance": "llmd"},
                        },
                        "status": {"succeeded": 0},
                    },
                    {
                        "metadata": {
                            "name": "other-rel-hook",
                            "annotations": {"helm.sh/hook": "pre-install"},
                            "labels": {"app.kubernetes.io/instance": "other-rel"},
                        },
                        "status": {"succeeded": 0},
                    },
                    {
                        "metadata": {
                            "name": "llmd-adapter-hook",
                            "annotations": {
                                "helm.sh/hook": "pre-install",
                                "meta.helm.sh/release-name": "llmd-adapter",
                            },
                            "labels": {"app.kubernetes.io/instance": "llmd-adapter", "release": "llmd-adapter"},
                        },
                        "status": {"succeeded": 0},
                    },
                    {
                        "metadata": {
                            "name": "llmd-unlabeled-hook",
                            "annotations": {"helm.sh/hook": "pre-install"},
                        },
                        "status": {"succeeded": 0},
                    },
                    {
                        "metadata": {
                            "name": "Bad_Job_Name",
                            "annotations": {"helm.sh/hook": "pre-install"},
                            "labels": {"app.kubernetes.io/instance": "llmd"},
                        },
                        "status": {"succeeded": 0},
                    },
                ]
                return CommandResult(tuple(argv), 0, json.dumps({"items": jobs}), "")
            if argv[:3] == ["kubectl", "delete", "job"]:
                self.deleted_jobs.append(argv[-1])
                return CommandResult(tuple(argv), 0, "deleted", "")
            return CommandResult(tuple(argv), 1, "", "unexpected")

    runner = _HookJobRunner()
    res = await recover_pending_helm_release(runner, "llmd", "obs-mon")
    assert res == "uninstalled"
    assert runner.deleted_jobs == ["llmd-admission-create", "llmd-unlabeled-hook"]


def test_bash_schedulability_overlay_and_hook_job_cleanup_runtime(tmp_path):
    import json
    import os
    import subprocess

    import yaml

    from llm_d_lens.infrastructure.kubernetes import (
        render_helm_pending_recovery_function,
        render_node_schedulability_preflight_function,
        render_static_taint_tolerations_overlay_function,
    )

    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    calls_log = tmp_path / "calls.log"
    kubectl_script = f"""#!/usr/bin/env bash
set -euo pipefail
echo "kubectl $*" >> {str(calls_log)!r}
if [[ "$1" == "get" && "$2" == "nodes" ]]; then
  printf '%s' "${{NODES_OUT:-}}"
  exit 0
fi
if [[ "$1" == "get" && "$2" == "--raw" ]]; then
  if [[ "$3" == *"/proxy/stats/summary" ]]; then
    if [[ "${{PROXY_DENY:-0}}" == "1" ]]; then exit 1; fi
    printf '%s' "${{STATS_JSON:-}}"
    exit 0
  fi
  if [[ "$3" == *"/proxy/configz" ]]; then
    if [[ "${{PROXY_DENY:-0}}" == "1" ]]; then exit 1; fi
    printf '%s' "${{CONFIGZ_JSON:-}}"
    exit 0
  fi
fi
if [[ "$1" == "get" && "$2" == "jobs" ]]; then
  printf '%s' "${{JOBS_OUT:-}}"
  exit 0
fi
exit 0
"""
    helm_script = f"""#!/usr/bin/env bash
set -euo pipefail
echo "helm $*" >> {str(calls_log)!r}
if [[ "$1" == "status" ]]; then
  printf 'STATUS: pending-install\\n'
  exit 0
fi
exit 0
"""
    (bin_dir / "kubectl").write_text(kubectl_script, encoding="utf-8")
    (bin_dir / "kubectl").chmod(0o755)
    (bin_dir / "helm").write_text(helm_script, encoding="utf-8")
    (bin_dir / "helm").chmod(0o755)
    env = dict(os.environ, PATH=f"{bin_dir}:{os.environ.get('PATH', '')}")

    preflight_script = "\n".join(
        [
            "#!/usr/bin/env bash",
            "set -euo pipefail",
            *render_node_schedulability_preflight_function(),
            'check_cluster_schedulability "${1:-}"',
        ]
    )
    assert "jq" not in preflight_script
    assert "python" not in preflight_script
    assert subprocess.run(["bash", "-n"], input=preflight_script, text=True, capture_output=True).returncode == 0

    # 1. 0/1 DiskPressure fail-fast with pretty-printed stats/summary + configz
    stats_pretty = json.dumps(
        {
            "node": {
                "fs": {"availableBytes": 5 * 1024**3, "capacityBytes": 100 * 1024**3},
                "runtime": {"imageFs": {"availableBytes": 2 * 1024**3, "capacityBytes": 50 * 1024**3}},
            }
        },
        indent=2,
    )
    cfg_pretty = json.dumps(
        {"kubeletconfig": {"evictionHard": {"nodefs.available": "10%", "imagefs.available": "15%"}}},
        indent=2,
    )
    env_dp = dict(
        env,
        NODES_OUT="worker-1\tfalse\tTrue\tTrue\tFalse\tFalse\tFalse\tnode.kubernetes.io/disk-pressure=:NoSchedule;\n",
        STATS_JSON=stats_pretty,
        CONFIGZ_JSON=cfg_pretty,
    )
    proc_dp = subprocess.run(["bash", "-s"], input=preflight_script, text=True, env=env_dp, capture_output=True)
    assert proc_dp.returncode == 1
    assert "0/1 schedulable healthy nodes" in proc_dp.stderr
    assert "worker-1: DiskPressure=True" in proc_dp.stderr
    assert "nodefs: 5.0/100.0 GiB (5.0% free)" in proc_dp.stderr
    assert "nodefs.available=10%" in proc_dp.stderr
    assert "imagefs: 2.0/50.0 GiB (4.0% free)" in proc_dp.stderr

    # --warn-only degrades 0/1 to exit 0 while still emitting diagnostics
    proc_warn = subprocess.run(
        ["bash", "-s", "--", "--warn-only"], input=preflight_script, text=True, env=env_dp, capture_output=True
    )
    assert proc_warn.returncode == 0
    assert "0/1 schedulable healthy nodes" in proc_warn.stderr

    # Empty/denied stats/summary with valid configz still reports evictionHard thresholds
    env_cfg_only = dict(env_dp, STATS_JSON="")
    proc_cfg_only = subprocess.run(
        ["bash", "-s"], input=preflight_script, text=True, env=env_cfg_only, capture_output=True
    )
    assert proc_cfg_only.returncode == 1
    assert "evictionHard: nodefs.available=10%, imagefs.available=15%" in proc_cfg_only.stderr

    # 2. 1/2 partial pressure warns and continues (rc=0)
    env_partial = dict(
        env_dp,
        PROXY_DENY="1",
        NODES_OUT=(
            "worker-1\tfalse\tTrue\tTrue\tFalse\tFalse\tFalse\tnode.kubernetes.io/disk-pressure=:NoSchedule;\n"
            "worker-2\tfalse\tTrue\tFalse\tFalse\tFalse\tFalse\t\n"
        ),
    )
    proc_partial = subprocess.run(
        ["bash", "-s"], input=preflight_script, text=True, env=env_partial, capture_output=True
    )
    assert proc_partial.returncode == 0
    assert "1/2 schedulable healthy nodes" in proc_partial.stderr

    # 3. Static taint YAML overlay rejects node.kubernetes.io/* & malformed keys/values, omits value for Exists
    overlay_out = tmp_path / "overlay.yaml"
    overlay_script = "\n".join(
        [
            "#!/usr/bin/env bash",
            "set -euo pipefail",
            *render_static_taint_tolerations_overlay_function(),
            f"build_static_taint_tolerations_overlay {str(overlay_out)!r}",
        ]
    )
    assert subprocess.run(["bash", "-n"], input=overlay_script, text=True, capture_output=True).returncode == 0

    env_gpu_only = dict(
        env,
        NODES_OUT=(
            "gpu-1\tfalse\tTrue\tFalse\tFalse\tFalse\tFalse\t"
            "nvidia.com/gpu=present:NoSchedule;dedicated=:PreferNoSchedule;"
            "bad key!:val:NoSchedule;good.key/ok=bad val!:NoSchedule;k=v:NoExecute;\n"
            "bad-node\tfalse\tTrue\tTrue\tFalse\tFalse\tFalse\t"
            "node.kubernetes.io/disk-pressure=:NoSchedule;nvidia.com/gpu=present:NoSchedule;\n"
        ),
    )
    proc_ov = subprocess.run(["bash", "-s"], input=overlay_script, text=True, env=env_gpu_only, capture_output=True)
    assert proc_ov.returncode == 0, proc_ov.stderr
    assert overlay_out.exists()
    overlay_doc = yaml.safe_load(overlay_out.read_text(encoding="utf-8"))
    expected_tols = [
        {"key": "node-role.kubernetes.io/control-plane", "operator": "Exists"},
        {"key": "node-role.kubernetes.io/master", "operator": "Exists"},
        {"key": "nvidia.com/gpu", "operator": "Equal", "value": "present", "effect": "NoSchedule"},
        {"key": "dedicated", "operator": "Exists", "effect": "PreferNoSchedule"},
    ]
    assert overlay_doc["prometheusOperator"]["tolerations"] == expected_tols
    assert overlay_doc["prometheusOperator"]["admissionWebhooks"]["patch"]["tolerations"] == expected_tols
    assert overlay_doc["prometheus"]["prometheusSpec"]["tolerations"] == expected_tols
    assert overlay_doc["grafana"]["tolerations"] == expected_tols
    assert overlay_doc["kube-state-metrics"]["tolerations"] == expected_tols
    assert overlay_doc["alertmanager"]["alertmanagerSpec"]["tolerations"] == expected_tols
    # Ensure Exists entries omit value completely in raw YAML
    assert 'value: ""' not in overlay_out.read_text(encoding="utf-8")

    # Mixed CPU + GPU cluster does not create overlay
    overlay_out.unlink()
    env_mixed = dict(
        env,
        NODES_OUT=(
            "cpu-1\tfalse\tTrue\tFalse\tFalse\tFalse\tFalse\t\n"
            "gpu-1\tfalse\tTrue\tFalse\tFalse\tFalse\tFalse\tnvidia.com/gpu=present:NoSchedule;\n"
        ),
    )
    proc_mixed = subprocess.run(["bash", "-s"], input=overlay_script, text=True, env=env_mixed, capture_output=True)
    assert proc_mixed.returncode == 0
    assert not overlay_out.exists()

    # 4. Pending Helm hook Job cleanup in bash
    calls_log.write_text("", encoding="utf-8")
    hook_script = "\n".join(
        [
            "#!/usr/bin/env bash",
            "set -euo pipefail",
            *render_helm_pending_recovery_function(),
            'recover_pending_helm_release "llmd" "obs-mon"',
        ]
    )
    env_hooks = dict(
        env,
        JOBS_OUT=(
            "llmd-admission-create\t0\tpre-install\tllmd\t\t\n"
            "llmd-adapter-hook\t0\tpre-install\tllmd-adapter\tllmd-adapter\tllmd-adapter\n"
            "llmd-unlabeled-hook\t0\tpre-install\t\t\t\n"
            "llmd-done\t1\tpost-install\tllmd\t\t\n"
            "llmd-no-hook\t0\t\tllmd\t\t\n"
            "other-hook\t0\tpre-install\tother\t\t\n"
            "Bad_Name\t0\tpre-install\tllmd\t\t\n"
        ),
    )
    proc_hook = subprocess.run(["bash", "-s"], input=hook_script, text=True, env=env_hooks, capture_output=True)
    assert proc_hook.returncode == 0, proc_hook.stderr
    logged = calls_log.read_text(encoding="utf-8")
    assert "kubectl delete job --namespace obs-mon --ignore-not-found -- llmd-admission-create" in logged
    assert "kubectl delete job --namespace obs-mon --ignore-not-found -- llmd-unlabeled-hook" in logged
    assert "llmd-adapter-hook" not in logged
    assert "llmd-done" not in logged
    assert "llmd-no-hook" not in logged
    assert "other-hook" not in logged
    assert "Bad_Name" not in logged


@pytest.mark.asyncio
async def test_unlisted_core_types_are_discovered_from_the_core_api(cluster_api):
    from llm_d_lens.infrastructure.kubernetes.api import query_resource

    responses = {
        "/api/v1": {
            "resources": [
                {"name": "widgets", "singularName": "widget", "kind": "Widget", "namespaced": True},
            ]
        },
        "/api/v1/namespaces/ns/widgets": {"items": [{"metadata": {"name": "one"}}]},
    }
    cluster_api.response = lambda req: responses[req.path]
    result = await query_resource("widget", namespace="ns", kubeconfig=str(cluster_api.config))
    assert result["items"] == [{"metadata": {"name": "one"}}]
    assert cluster_api.calls[-1][0] == "/api/v1/namespaces/ns/widgets"
