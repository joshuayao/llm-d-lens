import pytest

from llm_d_lens.deploy.placement_preflight import max_feasible_slices, node_matches, placement_preflight, slice_capacity


def node(name, domain, devices):
    return {
        "metadata": {"name": name, "labels": {"example.com/fabric": domain}},
        "status": {
            "conditions": [{"type": "Ready", "status": "True"}],
            "allocatable": {"example.com/device": devices, "pods": 100},
        },
    }


def document(slices=2):
    return {
        "kind": "DisaggregatedSet",
        "metadata": {"name": "pd"},
        "spec": {
            "slices": slices,
            "placementPolicy": {"type": "ExclusiveSlice", "topology": "example.com/fabric"},
            "roles": [
                {
                    "name": role,
                    "spec": {
                        "replicas": replicas,
                        "leaderWorkerTemplate": {
                            "size": 1,
                            "workerTemplate": {
                                "spec": {"containers": [{"resources": {"requests": {"example.com/device": devices}}}]}
                            },
                        },
                    },
                }
                for role, replicas, devices in [("prefill", 2, 1), ("decode", 1, 4)]
            ],
        },
    }


def test_two_slices_fit_two_domains_without_claiming_full_scheduler_validation():
    report = placement_preflight(
        [document()], [node("a1", "a", 4), node("a2", "a", 2), node("b1", "b", 4), node("b2", "b", 2)], []
    )
    assert report["modeledConstraints"] == "pass"
    assert report["status"] == "pass"
    assert "Physical topology source is unverified" in report["unmodeled"]
    assert any("quota" in reason for reason in report["unmodeled"])
    assert len(report["assignments"]) == 6
    domains = {(item["slice"], item["domain"]) for item in report["assignments"]}
    assert len(domains) == 2 and {domain for _, domain in domains} == {"a", "b"}


def test_slice_capacity_reports_per_policy_ceilings_and_occupied_domains():
    nodes = [node("a1", "a", 6), node("b1", "b", 6), node("c1", "c", 3)]
    other = {
        "metadata": {"labels": {"disaggregatedset.x-k8s.io/name": "other"}},
        "spec": {"nodeName": "b1", "containers": []},
        "status": {"phase": "Running"},
    }
    capacity = slice_capacity([document(1)], nodes, [other])
    assert capacity["sliceRequests"] == {"example.com/device": 6}
    assert capacity["podsPerSlice"] == 3
    assert capacity["maxSlices"] == {"None": 2}
    fabric = capacity["topologyKeys"][0]
    assert fabric["key"] == "example.com/fabric" and fabric["wellKnown"] is False
    assert (fabric["feasibleDomains"], fabric["exclusiveTopologyDomains"]) == (2, 1)
    assert max_feasible_slices(capacity, {"type": "ExclusiveSlice", "topology": "example.com/fabric"}) == 2
    assert max_feasible_slices(capacity, {"type": "ExclusiveTopology", "topology": "example.com/fabric"}) == 1
    assert max_feasible_slices(capacity, {"type": "ExclusiveSlice", "topology": "missing"}) is None
    assert max_feasible_slices(capacity, None) == 2
    assert capacity["unmodeled"] == []


def test_slice_capacity_flags_dra_claims_as_unmodeled():
    claimed = document(1)
    for role in claimed["spec"]["roles"]:
        role["spec"]["leaderWorkerTemplate"]["workerTemplate"]["spec"] = {
            "containers": [{"resources": {"requests": {"cpu": "1"}}}],
            "resourceClaims": [{"name": "xpu", "resourceClaimTemplateName": "xpu-claim"}],
        }
    capacity = slice_capacity([claimed], [node("a1", "a", 6)], [])
    assert capacity["acceleratorResources"] == []
    assert capacity["unmodeled"] == ["DRA"]


def test_fragmented_domain_and_one_domain_are_rejected():
    for nodes in ([node("a", "a", 12)], [node("a", "a", 6), node("b1", "b", 3), node("b2", "b", 3)]):
        assert placement_preflight([document()], nodes, [])["status"] == "fail"


def test_node_label_mismatch_and_missing_prometheus_accelerator_metrics_are_reported():
    limited = document(1)
    for role in limited["spec"]["roles"]:
        role["spec"]["leaderWorkerTemplate"]["workerTemplate"]["spec"]["nodeSelector"] = {
            "intel.feature.node.kubernetes.io/gpu": "true"
        }
    report = placement_preflight(
        [limited],
        [node("smc-18", "a", 6)],
        [],
        inventory_source="prometheus",
    )

    assert report["status"] == "fail"
    message = report["errors"][0]["message"]
    assert "smc-18: missing label intel.feature.node.kubernetes.io/gpu=true" in message
    assert "No accelerator metrics were found in Prometheus" in message
    assert "ensure the accelerator exporter is scraped" in message


def test_incomplete_inventory_and_search_timeout_are_unknown():
    assert placement_preflight([document()], [], [], complete=False)["status"] == "unknown"
    report = placement_preflight([document()], [node("a", "a", 6), node("b", "b", 6)], [], search_limit=0)
    assert report["status"] == "unknown"
    assert not report["errors"]


def test_terminating_pods_still_consume_resources():
    pods = [
        {
            "metadata": {"deletionTimestamp": "now"},
            "spec": {"nodeName": "a", "containers": [{"resources": {"requests": {"example.com/device": 4}}}]},
            "status": {"phase": "Running"},
        }
    ]
    assert placement_preflight([document(1)], [node("a", "a", 6)], pods)["status"] == "fail"


def test_exclusive_topology_is_symmetric_across_different_policy_types():
    exclusive, shared = document(1), document(1)
    exclusive["spec"]["placementPolicy"]["type"] = "ExclusiveTopology"
    shared["metadata"]["name"] = "other"
    for documents in ([exclusive, shared], [shared, exclusive]):
        assert placement_preflight(documents, [node("a", "a", 20)], [])["status"] == "fail"


def test_runtime_class_constraints_and_overhead_are_included():
    workload = document(1)
    for role in workload["spec"]["roles"]:
        role["spec"]["leaderWorkerTemplate"]["workerTemplate"]["spec"]["runtimeClassName"] = "sandbox"
    runtime = {
        "metadata": {"name": "sandbox"},
        "scheduling": {"nodeSelector": {"example.com/fabric": "a"}},
        "overhead": {"podFixed": {"example.com/device": "1"}},
    }
    report = placement_preflight([workload], [node("a", "a", 8)], [], runtime_classes=[runtime])
    assert report["status"] == "fail"
    assert report["summary"]["resourceRequests"]["example.com/device"] == 9
    assert placement_preflight([workload], [node("b", "b", 20)], [], runtime_classes=[runtime])["status"] == "fail"
    report = placement_preflight([workload], [node("a", "a", 20)], [], runtime_classes=[runtime])
    assert report["modeledConstraints"] == "pass"
    assert "RuntimeClass scheduling and overhead" not in report["unmodeled"]
    report = placement_preflight([workload], [node("a", "a", 20)], [], runtime_classes=[])
    assert any(item["code"] == "RUNTIMECLASS_UNAVAILABLE" for item in report["errors"])


def test_placement_preflight_records_prometheus_inventory_source_as_unmodeled():
    report = placement_preflight(
        [document(1)],
        [node("a", "a", 6)],
        [],
        inventory_source="prometheus",
    )
    assert report["modeledConstraints"] == "pass"
    assert report["status"] == "pass"
    assert (
        "Node inventory synthesized from Prometheus; node taints and custom labels may be incomplete"
        in report["unmodeled"]
    )


def test_node_matches_rejects_pressure_conditions_and_condition_taints():
    for pressure_type in ("DiskPressure", "MemoryPressure", "PIDPressure", "NetworkUnavailable"):
        pressured_node = {
            "metadata": {"name": "n1"},
            "status": {
                "conditions": [
                    {"type": "Ready", "status": "True"},
                    {"type": pressure_type, "status": "True"},
                ]
            },
        }
        assert node_matches({"tolerations": [{"operator": "Exists"}]}, pressured_node) is False

    taint_pressured_node = {
        "metadata": {"name": "n2"},
        "spec": {"taints": [{"key": "node.kubernetes.io/disk-pressure", "effect": "NoSchedule"}]},
        "status": {"conditions": [{"type": "Ready", "status": "True"}]},
    }
    assert node_matches({"tolerations": [{"operator": "Exists"}]}, taint_pressured_node) is False


def _storage_document(volume: dict, *, container_name: str = "modelserver"):
    workload = document(1)
    role = workload["spec"]["roles"][0]
    pod = role["spec"]["leaderWorkerTemplate"]["workerTemplate"]["spec"]
    pod["containers"] = [
        {
            "name": container_name,
            "resources": {"requests": {"example.com/device": 1}},
            "volumeMounts": [{"name": "model-cache", "mountPath": "/model-cache", "readOnly": False}],
        }
    ]
    pod["volumes"] = [{"name": "model-cache", **volume}]
    return workload


NFS_VOLUME = {"nfs": {"server": "nfs.example.com", "path": "/export/models"}}
HOST_PATH_VOLUME = {"hostPath": {"path": "/data/models", "type": "DirectoryOrCreate"}}


def test_inline_nfs_volume_is_marked_unmodeled():
    report = placement_preflight([_storage_document(NFS_VOLUME)], [node("a1", "a", 6)], [])
    assert "Volume placement and availability" in report["unmodeled"]


def test_pod_security_baseline_allows_nfs_and_rejects_host_path():
    nodes = [node("a1", "a", 6)]
    allowed = placement_preflight(
        [_storage_document(NFS_VOLUME)],
        nodes,
        [],
        namespace="lens-deploy-1",
        namespace_labels={"pod-security.kubernetes.io/enforce": "baseline"},
    )
    assert allowed["status"] == "pass"
    assert not any(error["code"] == "POD_SECURITY_ENFORCE" for error in allowed["errors"])

    rejected = placement_preflight(
        [_storage_document(HOST_PATH_VOLUME)],
        nodes,
        [],
        namespace="lens-deploy-1",
        namespace_labels={"pod-security.kubernetes.io/enforce": "baseline"},
    )
    assert rejected["status"] == "fail"
    assert any(error["code"] == "POD_SECURITY_ENFORCE" for error in rejected["errors"])


@pytest.mark.parametrize("volume", [NFS_VOLUME, HOST_PATH_VOLUME])
def test_pod_security_restricted_rejects_host_path_and_nfs(volume):
    report = placement_preflight(
        [_storage_document(volume)],
        [node("a1", "a", 6)],
        [],
        namespace="lens-deploy-1",
        namespace_labels={"pod-security.kubernetes.io/enforce": "restricted"},
    )
    assert report["status"] == "fail"
    assert any(error["code"] == "POD_SECURITY_ENFORCE" for error in report["errors"])


@pytest.mark.parametrize(
    "labels",
    [
        {"pod-security.kubernetes.io/enforce": "privileged"},
        {"pod-security.kubernetes.io/enforce": "exempt"},
        {},
    ],
)
def test_pod_security_privileged_absent_and_exempt_allow_inline_storage(labels):
    report = placement_preflight(
        [_storage_document(HOST_PATH_VOLUME)],
        [node("a1", "a", 6)],
        [],
        namespace="lens-deploy-1",
        namespace_labels=labels,
    )
    assert report["status"] == "pass"
    assert not any(error["code"] == "POD_SECURITY_ENFORCE" for error in report["errors"])


def test_pod_security_unreadable_label_warns_without_failing_closed():
    report = placement_preflight(
        [_storage_document(NFS_VOLUME)],
        [node("a1", "a", 6)],
        [],
        namespace="lens-deploy-1",
        namespace_labels_unreadable=True,
    )
    assert report["status"] == "pass"
    assert not any(error["code"] == "POD_SECURITY_ENFORCE" for error in report["errors"])
    assert any("could not be read" in warning for warning in report["warnings"])


def test_pod_security_check_is_scoped_to_serving_pods():
    report = placement_preflight(
        [_storage_document(HOST_PATH_VOLUME, container_name="router")],
        [node("a1", "a", 6)],
        [],
        namespace="lens-deploy-1",
        namespace_labels={"pod-security.kubernetes.io/enforce": "restricted"},
    )
    assert report["status"] == "pass"
    assert not any(error["code"] == "POD_SECURITY_ENFORCE" for error in report["errors"])


def test_placement_preflight_enriches_no_node_fits_pod_with_blocker_details():
    nodes = [
        {
            "metadata": {"name": "n-disk", "labels": {"example.com/fabric": "a"}},
            "status": {
                "conditions": [
                    {"type": "Ready", "status": "True"},
                    {"type": "DiskPressure", "status": "True"},
                ],
                "allocatable": {"example.com/device": 8, "pods": 100},
            },
        },
        {
            "metadata": {"name": "n-tainted", "labels": {"example.com/fabric": "b"}},
            "spec": {
                "unschedulable": True,
                "taints": [{"key": "nvidia.com/gpu", "effect": "NoSchedule"}],
            },
            "status": {
                "conditions": [{"type": "Ready", "status": "True"}],
                "allocatable": {"example.com/device": 8, "pods": 100},
            },
        },
    ]
    report = placement_preflight([document(1)], nodes, [])
    assert report["status"] == "fail"
    no_fit_errors = [err for err in report["errors"] if err["code"] == "NO_NODE_FITS_POD"]
    assert no_fit_errors
    message = no_fit_errors[0]["message"]
    assert "n-disk: DiskPressure=True" in message
    assert "n-tainted: cordoned" in message
    assert "untolerated taint nvidia.com/gpu:NoSchedule" in message
