"""Guide planning primitives shared by the Python compatibility API."""

from __future__ import annotations

import contextlib
import json
import logging
import math
import os
import re
import time
from collections.abc import Mapping
from copy import deepcopy
from typing import Any

import yaml
from fastapi import APIRouter, Query, Request
from fastapi.responses import JSONResponse

from llm_d_lens.cluster.registry import validate_container_image_ref
from llm_d_lens.configuration.disaggregated_set import (
    apply_disaggregated_set,
    normalize_disaggregated_set,
    validate_disaggregated_sets,
    workload_summary,
)
from llm_d_lens.configuration.manifest_facts import _invocation_tokens, workload_roles
from llm_d_lens.configuration.optimization_policy import resolve_optimization_policy
from llm_d_lens.core.exceptions import DomainError
from llm_d_lens.deploy.providers.hardware_profile import pin_runtime_image, resolve_cluster_vllm_image, runtime_image
from llm_d_lens.hardware.registry import all_profiles
from llm_d_lens.hardware.resolver import (
    deployment_mode,
    resolve_by_accelerator_key,
    resolve_by_device_class,
    resolve_by_resource,
)
from llm_d_lens.infrastructure import yaml_dumps_all
from llm_d_lens.infrastructure.kubernetes import (
    CONTROL_PLANE_TAINT_KEYS,
    common_cluster_static_tolerations,
    extract_node_conditions,
    extract_node_taints,
    is_kubelet_condition_taint,
    merge_tolerations,
    run_kubectl,
)
from llm_d_lens.versions import router_pd_sidecar_image

from .guide_runtime import apply_runtime_overrides, configure_cpu_cache, configure_model_server, runtime_overrides
from .remote_deploy import RemoteError

router = APIRouter(prefix="/api/guide-planning", include_in_schema=False)
logger = logging.getLogger(__name__)

# Evaluation/Benchmark runs must stay on a fixed, comparable configuration: workload
# autoscaling changes replica counts mid-run and invalidates the benchmark's numbers.
AUTOSCALING_GUIDE_PREFIX = "workload-autoscaling/"


class GuideError(Exception):
    def __init__(self, message: str, status: int = 400):
        super().__init__(message)
        self.status = status
        self.public_message = message if status < 500 else "Guide source could not be prepared"


def profile_for_key(key: str):
    return resolve_by_accelerator_key(key) or next(
        (profile for profile in all_profiles() if profile.upstream_variant == key), None
    )


def overlay_root(profile, guide: str, model_server: str) -> str:
    if profile is None:
        raise GuideError("Hardware profile is unavailable")
    return profile.deployment.overlay_root.format(
        guide=guide,
        variant=profile.upstream_variant,
        model_server=model_server,
        vendor=profile.upstream_vendor,
    )


def select_manifest_paths(paths: list[str], guide: str, accelerator: str, model_server: str, variant: str = "") -> dict:
    profile = profile_for_key(accelerator)
    prefix = overlay_root(profile, guide, model_server) + "/"
    matching = [path for path in paths if path.startswith(prefix)]
    if not matching:
        raise GuideError("No official YAML manifests match the selected guide, accelerator, and model server", 404)
    normalized = variant.strip().strip("/")
    if normalized and (".." in normalized.split("/") or not re.fullmatch(r"[A-Za-z0-9._/-]+", normalized)):
        raise GuideError("Guide variant path is invalid")
    if normalized and not any(path.startswith(f"{prefix}{normalized}/") for path in matching):
        alternate, *parts = normalized.split("/")
        alternate_prefix = overlay_root(profile, guide, alternate) + "/"
        alternate_matching = [path for path in paths if path.startswith(alternate_prefix)]
        roots = [path for path in alternate_matching if "/" not in path[len(alternate_prefix) :]]
        if roots or parts and alternate_matching:
            model_server, prefix, matching, normalized = (
                alternate,
                alternate_prefix,
                alternate_matching,
                "/".join(parts),
            )
    entries = [
        path[len(prefix) :].rsplit("/", 1)[0] if "/" in path[len(prefix) :] else "."
        for path in matching
        if re.search(r"(?:^|/)(?:kustomization\.ya?ml|Kustomization)$", path, re.IGNORECASE)
    ]
    selected_variant = normalized or (
        "." if "." in entries else "base" if "base" in entries else min(entries, default="")
    )
    if selected_variant not in entries:
        raise GuideError("Selected variant has no Kustomization entry point", 404)
    selected = [
        path
        for path in matching
        if (
            "/" not in path[len(prefix) :]
            if selected_variant == "."
            else path.startswith(f"{prefix}{selected_variant}/")
        )
    ]
    return {
        "modelServer": model_server,
        "variant": selected_variant,
        "selected": selected,
        "guidePath": prefix.rstrip("/") if selected_variant == "." else prefix + selected_variant,
    }


def merge_patch(target, patch):
    if isinstance(patch, list):
        if any(isinstance(item, dict) and item.get("$patch") == "replace" for item in patch):
            return [
                deepcopy(item) for item in patch if not (isinstance(item, dict) and item.get("$patch") == "replace")
            ]
        if not isinstance(target, list) or not all(
            isinstance(item, dict) and isinstance(item.get("name"), str) for item in [*target, *patch]
        ):
            return deepcopy(patch)
        result = deepcopy(target)
        for item in patch:
            index = next((index for index, value in enumerate(result) if value["name"] == item["name"]), None)
            if item.get("$patch") == "delete":
                if index is not None:
                    result.pop(index)
            elif index is None:
                result.append(deepcopy(item))
            else:
                result[index] = merge_patch(result[index], item)
        return result
    if isinstance(patch, dict):
        result = deepcopy(target) if isinstance(target, dict) else {}
        for key, value in patch.items():
            result[key] = merge_patch(result.get(key), value)
        return result
    return deepcopy(patch)


def apply_custom_patches(
    documents: list[dict], patches: list[dict], errors: list[str], warnings: list[str]
) -> list[dict]:
    applied = []
    if len(patches) > 20:
        errors.append(f"Too many custom patch files ({len(patches)}); at most 20 are allowed per plan request.")
        return applied
    for patch in patches:
        label = str(patch.get("path") or "uploaded-patch.yaml").strip() or "uploaded-patch.yaml"
        content = str(patch.get("content") or "")
        if not content.strip():
            continue
        if len(content.encode()) > 262144:
            errors.append(f"Custom patch {label} is larger than the 256 KiB per-file limit.")
            continue
        try:
            parsed = [document for document in yaml.safe_load_all(content) if document]
        except yaml.YAMLError:
            logger.warning("Custom Guide patch could not be parsed as YAML", exc_info=True)
            errors.append(f"Custom patch {label} could not be parsed as YAML.")
            continue
        if not parsed:
            warnings.append(f"Custom patch {label} did not contain any YAML documents.")
        for document in parsed:
            if not isinstance(document, dict):
                errors.append(f"Custom patch {label} contains a document that is not a YAML mapping.")
                continue
            kind, name = document.get("kind"), (document.get("metadata") or {}).get("name")
            if not kind:
                errors.append(
                    f'Custom patch {label} has a document with no "kind"; '
                    "it cannot be matched to a base manifest resource."
                )
                continue
            matches = [
                index
                for index, value in enumerate(documents)
                if value.get("kind") == kind and (not name or value.get("metadata", {}).get("name") == name)
            ]
            if not name and len(matches) > 1:
                errors.append(
                    f'Custom patch {label} targets kind "{kind}" without metadata.name, '
                    f"and the base manifest has {len(matches)} matching resources. Add metadata.name to disambiguate."
                )
                continue
            if matches:
                documents[matches[0]] = merge_patch(documents[matches[0]], document)
            else:
                documents.append(deepcopy(document))
                identity = f"{kind}/{name}" if name else kind
                warnings.append(
                    f"Custom patch {label} ({identity}) did not match an existing resource in the base manifest; "
                    "it was added as a new resource."
                )
            applied.append(
                {"path": label, "kind": kind, "name": name or None, "action": "merged" if matches else "appended"}
            )
    return applied


def accelerator_total(resources: dict) -> float:
    return sum(
        float(value)
        for key, value in resources.items()
        if (profile := resolve_by_resource(key))
        and not any(key.endswith(suffix) for suffix in profile.monitor_resource_suffixes)
    )


def runtime_argument(container: dict, name: str):
    tokens = _invocation_tokens(container, "guide")
    found = []
    for index, token in enumerate(tokens):
        if token.startswith(f"--{name}="):
            found.append(token[len(name) + 3 :])
        elif token == f"--{name}" and index + 1 < len(tokens):
            found.append(tokens[index + 1])
    if len(found) > 1:
        raise GuideError(f"Duplicate --{name} arguments are ambiguous.")
    return found[0] if found else None


def validate_manifest_capacity(documents: list[dict], budget: float, basis: str, errors: list[str]) -> float:
    claims = [document for document in documents if document.get("kind") in {"ResourceClaimTemplate", "ResourceClaim"}]
    demand = 0

    def container_demand(container):
        resources = container.get("resources") or {}
        return accelerator_total({**(resources.get("limits") or {}), **(resources.get("requests") or {})})

    for workload in workload_roles(documents):
        document = workload["document"]
        pod = workload["pod"]
        containers = pod.get("containers", [])
        regular = sum(container_demand(container) for container in containers)
        persistent, peak = 0, 0
        for container in pod.get("initContainers", []):
            count = container_demand(container)
            if container.get("restartPolicy") == "Always":
                persistent += count
            peak = max(peak, persistent + (0 if container.get("restartPolicy") == "Always" else count))
        claim_demand = 0
        for reference in pod.get("resourceClaims", []):
            name = reference.get("resourceClaimTemplateName") or reference.get("resourceClaimName")
            namespace = document.get("metadata", {}).get("namespace", "default")
            claim = next(
                (
                    claim
                    for claim in claims
                    if claim.get("metadata", {}).get("name") == name
                    and claim.get("metadata", {}).get("namespace", "default") == namespace
                ),
                {},
            )
            spec = claim.get("spec", {})
            if claim.get("kind") == "ResourceClaimTemplate":
                spec = spec.get("spec", {})
            for request in spec.get("devices", {}).get("requests", []):
                choices = [request["exactly"]] if request.get("exactly") else request.get("firstAvailable", [request])
                claim_demand += max(
                    [
                        0,
                        *[
                            float(choice.get("count", 1))
                            for choice in choices
                            if resolve_by_device_class(choice.get("deviceClassName", ""))
                        ],
                    ]
                )
        model_tp = sum(
            float(runtime_argument(container, "tensor-parallel-size") or 1)
            for container in containers
            if container.get("name") == "modelserver"
        )
        demand += (
            float(workload.get("replicas", 1))
            * float(workload.get("slices", 1))
            * max(max(regular + persistent, peak) + claim_demand, model_tp)
        )
    if any(workload["document"].get("kind") == "DisaggregatedSet" for workload in workload_roles(documents)):
        demand = accelerator_total(workload_summary(documents)["resourceRequests"])
    errors[:] = [error for error in errors if not error.startswith("Insufficient resources:")]
    if not math.isfinite(demand) or demand > budget or (budget == 0 and demand == 0):
        label = "physical" if basis == "total" else "currently available"
        errors.append(
            f"Insufficient resources: this configuration requires {demand:g} accelerators; "
            f"the {label} budget is {budget:g}. Reduce replicas / TP or choose a sufficient resource budget "
            "before generating YAML."
        )
    return demand


def resolve_accelerator_variant(requested: str, cluster: dict | None) -> str:
    if not cluster:
        return requested
    resource_keys = cluster.get("allocatable", {}).get("accelerators", {})
    profiles = {profile.id for key in resource_keys if (profile := resolve_by_resource(key))}
    devices = (cluster.get("accelerator") or {}).get("devices") or [{}]
    for device_class in [*cluster.get("deviceClasses", []), devices[0].get("driver", "")]:
        profile = resolve_by_device_class(device_class)
        if profile:
            profiles.add(profile.id)
    return (
        next(profile.upstream_variant for profile in all_profiles() if profile.id in profiles)
        if len(profiles) == 1
        else requested
    )


def runtime_class_for_accelerator(cluster: dict | None, accelerator: str) -> str | None:
    profile = profile_for_key(accelerator)
    if not cluster or profile is None:
        return None
    for runtime in cluster.get("runtimeClasses", []):
        if any(
            pattern.lower() in str(runtime.get(key) or "").lower()
            for pattern in profile.deployment.runtime_class_matchers
            for key in ("name", "handler")
        ):
            return runtime["name"]
    if cluster.get("runtimeClassesVerified") is not False:
        return None
    accelerators = (cluster.get("allocatable") or {}).get("accelerators") or {}
    if any((resolved := resolve_by_resource(key)) is not None and resolved.id == profile.id for key in accelerators):
        req_model: str | None = "extended-resource"
    elif (cluster.get("accelerator") or {}).get("source") == "kubernetes-dra":
        req_model = "dra"
    else:
        req_model = None
    try:
        mode = deployment_mode(profile, request_model=req_model)
    except ValueError:
        return None
    return mode.get("runtime_class_name") or None


def quantity_number(value) -> float:
    text = str(value or "0")
    match = re.match(r"^[+-]?(?:\d+(?:\.\d*)?|\.\d+)", text)
    if not match:
        return 0
    number = float(match.group())
    for suffix, scale in (("Ki", 1 / 1024**2), ("Mi", 1 / 1024), ("Gi", 1), ("Ti", 1024), ("m", 0.001)):
        if text.endswith(suffix):
            return number * scale
    return number


def estimate_model(model: str) -> dict:
    match = re.search(r"(?:^|[-_])(\d+(?:\.\d+)?)b(?:[-_]|$)", model, re.IGNORECASE)
    billions = float(match[1]) if match else None
    return {
        "id": model,
        "parametersBillions": billions,
        "estimatedWeightMemoryGiB": round(billions * 2 * 1.2 * 1e9 / 1024**3, 1) if billions else None,
        "assumption": "BF16/FP16 weights plus 20% runtime overhead"
        if billions
        else "Model size could not be inferred from its ID",
    }


def normalize_guide_settings(guide: str, settings) -> dict:
    from llm_d_lens.configuration.guide_settings import predicted_latency_mode

    if not isinstance(settings, dict):
        raise ValueError("Guide settings must be an object.")
    if set(settings) - {"cacheCpuGiB", "rdmaNicCount", "routerValues", "predictedLatencyMode"}:
        raise ValueError("Unknown Guide setting.")
    result = {}
    if "predictedLatencyMode" in settings:
        result["predictedLatencyMode"] = predicted_latency_mode(guide, settings)
    for field in ("cacheCpuGiB", "rdmaNicCount"):
        raw = settings.get(field)
        if raw is None or str(raw).strip() == "":
            continue
        try:
            value = float(raw)
            if not math.isfinite(value) or value <= 0 or (field == "rdmaNicCount" and not value.is_integer()):
                raise ValueError
        except (TypeError, ValueError) as error:
            label = "integer" if field == "rdmaNicCount" else "number"
            raise ValueError(f"{field} must be a positive {label}.") from error
        result[field] = int(value) if value.is_integer() else value
    if "cacheCpuGiB" in result and guide != "tiered-prefix-cache":
        raise ValueError("CPU cache capacity requires a supported CPU offload variant.")
    if "rdmaNicCount" in result and guide != "pd-disaggregation":
        raise ValueError("NIC count requires the P/D RDMA variant.")
    values = settings.get("routerValues")
    if values is not None and not isinstance(values, str):
        raise ValueError("Router values must be YAML text.")
    if values and values.strip():
        result["routerValues"] = values.strip()
    return result


def resource_role(document: dict, fallback="serving") -> str:
    metadata = document.get("metadata") or {}
    label = str((metadata.get("labels") or {}).get("llm-d.ai/role") or "").lower()
    name = str(metadata.get("name") or "").lower()
    for role in ("prefill", "decode"):
        if label == role or role in name:
            return role
    return fallback


def pin_model_server_image(
    image: str,
    *,
    accelerator: str | None = None,
    cluster_vllm_image: str | None = None,
    explicit_override: bool = False,
) -> str:
    return pin_runtime_image(
        image,
        accelerator=accelerator,
        cluster_vllm_image=cluster_vllm_image,
        explicit_override=explicit_override,
    )


def _planning_pod_specs(documents: list[dict]) -> list[tuple[dict, dict, str]]:
    """Return ``(document, pod_spec, pod_pointer)`` for all workload pod templates."""
    targets: list[tuple[dict, dict, str]] = []
    for document_index, document in enumerate(documents):
        if not isinstance(document, dict):
            continue
        kind = document.get("kind")
        spec = document.get("spec")
        if not isinstance(spec, dict):
            continue
        if kind in {"Deployment", "StatefulSet"}:
            pod = (spec.get("template") or {}).get("spec")
            if isinstance(pod, dict):
                targets.append((document, pod, f"/documents/{document_index}/spec/template/spec"))
        elif kind == "LeaderWorkerSet":
            template = spec.get("leaderWorkerTemplate")
            if isinstance(template, dict):
                for key in ("workerTemplate", "leaderTemplate"):
                    pod = (template.get(key) or {}).get("spec")
                    if isinstance(pod, dict):
                        targets.append(
                            (document, pod, f"/documents/{document_index}/spec/leaderWorkerTemplate/{key}/spec")
                        )
        elif kind == "DisaggregatedSet":
            for role_index, role in enumerate(spec.get("roles") or []):
                if not isinstance(role, dict):
                    continue
                role_spec = role.get("spec")
                if not isinstance(role_spec, dict):
                    continue
                template = role_spec.get("leaderWorkerTemplate")
                if isinstance(template, dict):
                    for key in ("workerTemplate", "leaderTemplate"):
                        pod = (template.get(key) or {}).get("spec")
                        if isinstance(pod, dict):
                            targets.append(
                                (
                                    document,
                                    pod,
                                    f"/documents/{document_index}/spec/roles/{role_index}/spec/leaderWorkerTemplate/{key}/spec",
                                )
                            )
    return targets


def _k8s_node_from_cluster_entry(node_entry: Mapping[str, Any]) -> dict[str, Any]:
    if "metadata" in node_entry or "spec" in node_entry or "status" in node_entry:
        return dict(node_entry)
    return {
        "metadata": {
            "name": node_entry.get("name"),
            "labels": node_entry.get("labels") or {},
        },
        "spec": {
            "taints": node_entry.get("taints") or [],
            "unschedulable": bool(node_entry.get("unschedulable", False)),
        },
        "status": {
            "conditions": node_entry.get("conditions") or [],
            "allocatable": node_entry.get("allocatable") or {},
        },
    }


def _pod_accelerator_requirements(
    document: dict,
    pod: dict,
    documents: list[dict],
) -> tuple[set[str], set[str]]:
    req_resources: set[str] = set()
    for container in [*(pod.get("containers") or []), *(pod.get("initContainers") or [])]:
        if not isinstance(container, Mapping):
            continue
        resources = container.get("resources") or {}
        if not isinstance(resources, Mapping):
            continue
        for group in ("limits", "requests"):
            entries = resources.get(group) or {}
            if not isinstance(entries, Mapping):
                continue
            for key, value in entries.items():
                if resolve_by_resource(key) and quantity_number(value) > 0:
                    req_resources.add(str(key))

    dra_drivers: set[str] = set()
    claims = [
        doc
        for doc in documents
        if isinstance(doc, Mapping) and doc.get("kind") in {"ResourceClaimTemplate", "ResourceClaim"}
    ]
    namespace = (document.get("metadata") or {}).get("namespace", "default")
    for reference in pod.get("resourceClaims") or []:
        if not isinstance(reference, Mapping):
            continue
        claim_name = reference.get("resourceClaimTemplateName") or reference.get("resourceClaimName")
        if not claim_name:
            continue
        claim = next(
            (
                item
                for item in claims
                if (item.get("metadata") or {}).get("name") == claim_name
                and (item.get("metadata") or {}).get("namespace", "default") == namespace
            ),
            None,
        )
        if not claim:
            continue
        claim_spec = claim.get("spec") or {}
        if claim.get("kind") == "ResourceClaimTemplate":
            claim_spec = claim_spec.get("spec") or {}
        for req in (claim_spec.get("devices") or {}).get("requests") or []:
            if not isinstance(req, Mapping):
                continue
            choices = [req["exactly"]] if req.get("exactly") else req.get("firstAvailable", [req])
            for choice in choices:
                if not isinstance(choice, Mapping):
                    continue
                device_class = str(choice.get("deviceClassName") or "")
                if device_class and resolve_by_device_class(device_class):
                    dra_drivers.add(device_class)
    return req_resources, dra_drivers


def _prefer_non_control_plane_healthy_nodes(nodes: list[dict[str, Any]]) -> list[dict[str, Any]]:
    healthy: list[dict[str, Any]] = []
    for node in nodes:
        conds = extract_node_conditions(node)
        if not conds["ready"] or conds["unschedulable"]:
            continue
        if any(conds[f] for f in ("diskPressure", "memoryPressure", "pidPressure", "networkUnavailable")):
            continue
        taints = extract_node_taints(node)
        if any(is_kubelet_condition_taint(t["key"]) for t in taints):
            continue
        healthy.append(node)
    non_cp = [
        node
        for node in healthy
        if not any(
            t["key"] in CONTROL_PLANE_TAINT_KEYS and t["effect"] in {"NoSchedule", "NoExecute"}
            for t in extract_node_taints(node)
        )
    ]
    return non_cp if non_cp else healthy


def _matching_nodes_for_pod(
    document: dict,
    pod: dict,
    documents: list[dict],
    k8s_nodes: list[dict[str, Any]],
    cluster: Mapping[str, Any],
) -> list[dict[str, Any]]:
    candidates = list(k8s_nodes)
    node_name = pod.get("nodeName")
    if node_name:
        candidates = [n for n in candidates if (n.get("metadata") or {}).get("name") == node_name]
    node_selector = pod.get("nodeSelector")
    if isinstance(node_selector, Mapping) and node_selector:
        candidates = [
            n
            for n in candidates
            if all(((n.get("metadata") or {}).get("labels") or {}).get(k) == v for k, v in node_selector.items())
        ]
    req_resources, dra_drivers = _pod_accelerator_requirements(document, pod, documents)
    if req_resources:
        candidates = [
            n
            for n in candidates
            if all(
                quantity_number(((n.get("status") or {}).get("allocatable") or {}).get(key)) > 0
                for key in req_resources
            )
        ]
    if dra_drivers:
        dra_profile_ids = {p.id for d in dra_drivers if (p := resolve_by_device_class(d)) is not None}
        slices = cluster.get("resourceSlices") or []
        slice_nodes = {
            s.get("nodeName")
            for s in slices
            if isinstance(s, Mapping)
            and s.get("nodeName")
            and (
                s.get("driver") in dra_drivers
                or (
                    (slice_profile := resolve_by_device_class(str(s.get("driver") or ""))) is not None
                    and slice_profile.id in dra_profile_ids
                )
            )
        }
        if slice_nodes:
            candidates = [n for n in candidates if (n.get("metadata") or {}).get("name") in slice_nodes]
    return _prefer_non_control_plane_healthy_nodes(candidates)


def _requested_model_source(requested: Mapping[str, Any]) -> str:
    if requested.get("modelSource"):
        return str(requested["modelSource"])
    if requested.get("modelPath"):
        return "shared-path"
    if requested.get("_modelMount") or requested.get("storageVolumeId") or requested.get("modelPvcClaimName"):
        return "auto-cache"
    return "huggingface"


def _has_inline_storage(documents: list[dict]) -> bool:
    for workload in workload_roles(documents):
        for volume in workload["pod"].get("volumes") or []:
            if isinstance(volume, Mapping) and (volume.get("hostPath") is not None or volume.get("nfs") is not None):
                return True
    return False


def _namespace_security_context(
    documents: list[dict], requested: Mapping[str, Any]
) -> tuple[str | None, dict[str, str]]:
    namespace = str(requested.get("namespace") or "").strip() or None
    labels: dict[str, str] = {}
    source_plan = requested.get("sourcePlan")
    for source in (
        requested.get("namespaceLabels"),
        source_plan.get("namespaceLabels") if isinstance(source_plan, Mapping) else None,
    ):
        if isinstance(source, Mapping):
            labels.update({str(key): str(value) for key, value in source.items() if isinstance(key, str)})
    namespace_documents = [
        document
        for document in documents
        if isinstance(document, Mapping)
        and document.get("kind") == "Namespace"
        and isinstance(document.get("metadata"), Mapping)
    ]
    if namespace is None and len(namespace_documents) == 1:
        namespace = str(namespace_documents[0]["metadata"].get("name") or "").strip() or None
    if namespace is None:
        observed = {
            str((document.get("metadata") or {}).get("namespace") or "").strip()
            for document in documents
            if isinstance(document, Mapping) and isinstance(document.get("metadata"), Mapping)
        }
        observed.discard("")
        if len(observed) == 1:
            namespace = observed.pop()
    for document in namespace_documents:
        metadata = document["metadata"]
        if namespace is not None and str(metadata.get("name") or "") != namespace:
            continue
        document_labels = metadata.get("labels")
        if isinstance(document_labels, Mapping):
            labels.update({str(key): str(value) for key, value in document_labels.items() if isinstance(key, str)})
    return namespace, labels


def _guide_cluster_id(request, session, body: Mapping[str, Any]) -> str | None:
    if session is not None:
        return session.server_id
    cluster_id = str(body.get("clusterId") or "").strip() or None
    if not cluster_id:
        return None
    from llm_d_lens.auth.access import current_principal, require_cluster_access

    require_cluster_access(current_principal(request), cluster_id)
    return cluster_id


def _authorized_storage_cluster(request, cluster_id: str | None) -> str:
    from llm_d_lens.auth.access import current_principal, require_cluster_access
    from llm_d_lens.core.exceptions import ForbiddenError
    from llm_d_lens.storage.router import _require_storage_cluster_access

    if not cluster_id:
        raise ForbiddenError("Model cache storage requires an authorized cluster")
    principal = current_principal(request)
    require_cluster_access(principal, cluster_id)
    _require_storage_cluster_access(principal, cluster_id, "storage:volume:read")
    return cluster_id


async def _namespace_security_labels(namespace: str | None, cluster_id: str | None) -> tuple[dict[str, str], bool]:
    if not namespace or not cluster_id:
        return {}, True
    from llm_d_lens.deploy.slice_capacity import is_unauthorized_result

    try:
        result = await run_kubectl(["get", "namespace", namespace, "-o", "json"], timeout=10, cluster_id=cluster_id)
    except (OSError, TimeoutError):
        return {}, True
    if not result.ok:
        if is_unauthorized_result(result):
            raise GuideError("Cluster kubeconfig is unauthorized (401).", 401)
        return {}, True
    try:
        payload = json.loads(result.stdout)
    except (TypeError, ValueError):
        return {}, True
    metadata = payload.get("metadata") if isinstance(payload, Mapping) else None
    labels = metadata.get("labels") if isinstance(metadata, Mapping) else None
    if not isinstance(labels, Mapping):
        return {}, True
    return {str(key): str(value) for key, value in labels.items() if isinstance(key, str)}, False


async def _resolve_model_mount(body: Mapping[str, Any], cluster_id: str | None, request=None) -> dict[str, Any] | None:
    """Resolve a model-cache storage volume into inline Pod volume coordinates."""
    from llm_d_lens.auth.access import current_principal, visible_cluster_ids
    from llm_d_lens.deploy.slice_capacity import ClusterInventoryAuthError
    from llm_d_lens.storage.contracts import StorageVolumePurpose, StorageVolumeStatus
    from llm_d_lens.storage.router import _require_storage_cluster_access
    from llm_d_lens.storage.service import StorageVolumeProvisionError, resolve_mount_source
    from llm_d_lens.storage.store import default_store

    model_source = _requested_model_source(body)
    storage_volume_id = str(body.get("storageVolumeId") or "").strip()
    claim_name = str(body.get("modelPvcClaimName") or "").strip()
    if model_source != "auto-cache" or (not storage_volume_id and not claim_name):
        return None
    cluster_id = _authorized_storage_cluster(request, cluster_id)
    principal = current_principal(request)
    store = default_store()
    if storage_volume_id:
        volume = store.get(storage_volume_id)
        if volume is None:
            raise GuideError(f"Storage volume {storage_volume_id} is unavailable; regenerate the plan.", 409)
        _require_storage_cluster_access(principal, volume.cluster_id, "storage:volume:read")
        if volume.cluster_id != cluster_id:
            raise GuideError(
                f"Storage volume {storage_volume_id} belongs to a different cluster; regenerate the plan.", 409
            )
        if volume.status != StorageVolumeStatus.READY:
            raise GuideError(f"Storage volume {storage_volume_id} is not ready; regenerate the plan.", 409)
    else:
        allowed_clusters = visible_cluster_ids(principal)
        matches = [
            item
            for item in store.list()
            if item.cluster_id == cluster_id
            and (allowed_clusters is None or item.cluster_id in allowed_clusters)
            and item.status == StorageVolumeStatus.READY
            and StorageVolumePurpose.MODEL_CACHE in item.purposes
            and (item.pvc_name or f"lens-{item.id}") == claim_name
        ]
        if len(matches) != 1:
            raise GuideError(
                f"Cached model PVC {claim_name} does not match a unique ready storage volume; regenerate the plan.",
                409,
            )
        volume = matches[0]
    _require_storage_cluster_access(principal, volume.cluster_id, "storage:volume:read")
    try:
        resolution = await resolve_mount_source(volume, cluster_id=cluster_id, model_source=model_source)
    except ClusterInventoryAuthError as error:
        raise GuideError(str(error), 401) from error
    except (ValueError, StorageVolumeProvisionError) as error:
        raise GuideError(str(error), 409) from error
    return {
        "storageVolumeId": volume.id,
        "volumeSource": resolution.volume_source,
        "readOnly": resolution.read_only,
    }


def plan_documents(
    documents: list[dict],
    model: str,
    machine: dict,
    cluster: dict | None,
    requested: dict | None = None,
    *,
    cluster_vllm_image: str | None = None,
) -> dict:
    requested = requested or {}
    try:
        requested_image = validate_container_image_ref(requested.get("runtimeImage"), field="runtimeImage")
        effective_cluster_image = validate_container_image_ref(cluster_vllm_image, field="vllmImage")
    except ValueError as error:
        raise GuideError(str(error)) from error
    explicit_override = bool(requested.get("runtimeImageOverride")) and bool(requested_image)
    patches, warnings, errors = [], [], []
    settings = {}
    try:
        settings = normalize_guide_settings(requested.get("guide", ""), requested.get("guideSettings", {}))
    except ValueError:
        logger.warning("Invalid Guide settings", exc_info=True)
        errors.append("Invalid Guide settings; check cacheCpuGiB, rdmaNicCount and routerValues.")
    profile = profile_for_key(requested.get("accelerator", ""))
    if explicit_override:
        resolved_model_image = requested_image
    elif requested_image:
        resolved_model_image = pin_model_server_image(
            requested_image,
            accelerator=requested.get("accelerator"),
            cluster_vllm_image=effective_cluster_image,
        )
    else:
        resolved_model_image = effective_cluster_image or (profile.deployment.runtime_image if profile else None)
    workloads = workload_roles(documents)
    cluster_accel = (cluster or {}).get("accelerator") or {}
    machine_accel = machine.get("accelerator") or {}
    cluster_count = cluster_accel.get("count") or accelerator_total(
        (cluster or {}).get("allocatable", {}).get("accelerators", {})
    )
    addresses = {str(device.get("pciAddress") or "").strip().lower() for device in cluster_accel.get("devices", [])} - {
        ""
    }
    configured = [value.strip() for value in os.environ.get("PRISM_GPU_PCI_ALLOWLIST", "").split(",") if value.strip()]
    target_node = os.environ.get("PRISM_K8S_TARGET_NODE", "").strip()
    node_names = {node.get("name") for node in (cluster or {}).get("nodes", [])} - {None, ""}
    if cluster and target_node and node_names and target_node not in node_names:
        errors.append(
            f"Selected cluster does not contain configured target node {target_node}; "
            "choose the cluster that owns the configured GPU allowlist."
        )
    invalid = [value for value in configured if value.lower() not in addresses] if addresses else []
    if cluster and invalid:
        errors.append(f"Configured GPU PCI address(es) are not present in the selected cluster: {', '.join(invalid)}")
    if cluster and configured and not addresses:
        warnings.append(
            f"Kubernetes did not return DRA PCI-address inventory; using the {len(configured)}-device allowlist "
            f"pinned to {target_node or 'the Lens target node'}."
        )
    devices = [value for value in configured if value.lower() in addresses] if addresses else configured
    scoped = len(devices) or cluster_count or machine_accel.get("count", 0)
    total = cluster_count or machine_accel.get("count", 0)
    basis = "total" if requested.get("resourceBasis") == "total" else "available"
    observed = requested.get("recommendationGpuCount")
    available = total if basis == "total" else scoped
    if (
        basis != "total"
        and isinstance(observed, (int, float))
        and not isinstance(observed, bool)
        and math.isfinite(observed)
        and int(observed) == observed
        and observed >= 0
    ):
        available = min(scoped, observed)
    if basis == "total" and devices and total > len(devices):
        warnings.append(
            f"Recommendations include all {total} physical cards; scheduling remains restricted to the "
            f"{len(devices)}-card allowlist until its scope is expanded."
        )
    model_estimate = estimate_model(model)
    model_source = _requested_model_source(requested)
    host_path = str(requested.get("modelPath") or "").strip()
    if host_path and (not host_path.startswith("/") or ".." in host_path.split("/") or re.search(r"[\r\n]", host_path)):
        errors.append("Shared model path must be an absolute worker-node path without .. segments or newlines.")
    resolved_mount = requested.get("_modelMount") if isinstance(requested.get("_modelMount"), Mapping) else None
    mount_source = resolved_mount.get("volumeSource") if resolved_mount else None
    if mount_source is not None and (
        not isinstance(mount_source, Mapping) or not mount_source or set(mount_source) - {"hostPath", "nfs"}
    ):
        errors.append("Model cache storage source is invalid; regenerate the plan.")
        mount_source = None
    if mount_source is not None:
        mount_source = deepcopy(dict(mount_source))
    elif model_source == "auto-cache" and str(requested.get("modelPvcClaimName") or "").strip():
        errors.append("Legacy modelPvcClaimName cannot be mounted directly; regenerate the plan with storageVolumeId.")
    elif model_source == "auto-cache" and str(requested.get("storageVolumeId") or "").strip():
        errors.append("Model cache storage volume was not resolved; regenerate the plan.")
    model_argument = "/model-cache" if model_source == "shared-path" and host_path else model
    dual = requested.get("guide") == "pd-disaggregation"
    claims, tp_by_role, guide_by_role, planned_by_role = {}, {}, {}, {}
    guide_replicas = planned_replicas = accelerators_per_replica = cpu_per_replica = memory_per_replica = (
        nic_requests
    ) = 0
    tensor_parallel = 1

    def replace(target, key, value, pointer, reason):
        if key in target and target[key] == value:
            return
        patch = {"op": "replace", "path": pointer, "value": deepcopy(value), "reason": reason}
        if key in target:
            patch["from"] = deepcopy(target[key])
        patches.append(patch)
        target[key] = value

    def selected_value(role, suffix, flat):
        return float(requested.get(role + suffix) or (requested.get(flat) if role == "serving" or not dual else 0) or 0)

    unverified_device_classes: set[str] = set()
    for document_index, document in enumerate(documents):
        if document.get("kind") != "ResourceClaimTemplate":
            continue
        role = resource_role(document)
        tp = selected_value(role, "TensorParallelSize", "tensorParallelSize")
        requests = document.get("spec", {}).get("spec", {}).get("devices", {}).get("requests", [])
        name = document.get("metadata", {}).get("name", document_index)
        if not requests:
            errors.append(f"ResourceClaimTemplate {name} has no DRA device requests.")
        # A template may split one role's devices into several aligned groups (for example two
        # "gpu-N + nic-N" groups that each share a PCIe root). Distribute counts evenly across groups.
        accelerator_requests = [
            request
            for request in requests
            if request.get("exactly") and resolve_by_device_class(request["exactly"].get("deviceClassName", ""))
        ]
        nic_claim_requests = [
            request
            for request in requests
            if profile
            and request.get("exactly")
            and request["exactly"].get("deviceClassName", "") == profile.dranet_device_class
        ]
        request_share = 0
        if tp > 0 and len(accelerator_requests) > 1:
            if int(tp) % len(accelerator_requests):
                errors.append(
                    f"Requested TP={int(tp)} cannot be split evenly across the {len(accelerator_requests)} "
                    f"accelerator requests of ResourceClaimTemplate {name}."
                )
            else:
                request_share = int(tp) // len(accelerator_requests)
        nic_request_share = None
        if "rdmaNicCount" in settings and len(nic_claim_requests) > 1:
            requested_nics = int(settings["rdmaNicCount"])
            if requested_nics % len(nic_claim_requests):
                errors.append(
                    f"Requested rdmaNicCount={requested_nics} cannot be split evenly across the "
                    f"{len(nic_claim_requests)} NIC requests of ResourceClaimTemplate {name}."
                )
            else:
                nic_request_share = requested_nics // len(nic_claim_requests)
        template_accelerators = 0
        for request_index, request in enumerate(requests):
            exactly = request.get("exactly")
            if not exactly:
                errors.append(f"ResourceClaimTemplate {name} uses an unsupported DRA request shape.")
                continue
            device_class = exactly.get("deviceClassName", "")
            pointer = f"/documents/{document_index}/spec/spec/devices/requests/{request_index}/exactly"
            if cluster and device_class and device_class not in (cluster.get("deviceClasses") or []):
                if cluster.get("deviceClassesVerified") is not False:
                    errors.append(f"DRA device class {device_class} is not available in the selected cluster.")
                elif device_class not in unverified_device_classes:
                    unverified_device_classes.add(device_class)
                    warnings.append(
                        f"Could not verify DRA device class {device_class} in the selected cluster "
                        "(cluster-scoped DeviceClass read returned 403 Forbidden)."
                    )
            if profile and device_class == profile.dranet_device_class:
                nic_requests += 1
                if "rdmaNicCount" in settings and (nic_request_share is not None or len(nic_claim_requests) <= 1):
                    replace(
                        exactly,
                        "count",
                        nic_request_share if nic_request_share is not None else settings["rdmaNicCount"],
                        pointer + "/count",
                        "apply requested NIC count independently of GPU topology",
                    )
            if not resolve_by_device_class(device_class):
                continue
            if tp > 0 and (request_share or len(accelerator_requests) <= 1):
                replace(
                    exactly,
                    "count",
                    request_share or int(tp),
                    pointer + "/count",
                    "match accelerator claim to requested tensor parallel size",
                )
            template_accelerators += (
                exactly.get("count", 0) if len(accelerator_requests) > 1 else (tp or exactly.get("count", 0))
            )
            if devices:
                deployment = profile.deployment if profile else None
                if (
                    not deployment
                    or not deployment.supports_pci_allowlist
                    or not deployment.pci_attribute_domain
                    or not deployment.pci_attribute
                ):
                    errors.append("Selected hardware does not support PCI selectors")
                    continue
                expression = (
                    f"device.attributes[{json.dumps(deployment.pci_attribute_domain)}]"
                    f"[{json.dumps(deployment.pci_attribute)}] in {json.dumps(devices)}"
                )
                replace(
                    exactly,
                    "selectors",
                    [*exactly.get("selectors", []), {"cel": {"expression": expression}}],
                    pointer + "/selectors",
                    "restrict allocation to configured devices present in the selected cluster",
                )
        if template_accelerators:
            claims[role] = max(claims.get(role, 0), template_accelerators)

    for workload in workloads:
        spec = workload["spec"]
        role = workload["role"]
        slices = int(workload["slices"] or 1)
        spec_pointer = workload["spec_pointer"]
        pod_pointer = workload["pod_pointer"]
        if workload["kind"] == "Deployment" and spec.get("progressDeadlineSeconds", 0) < 1800:
            replace(
                spec,
                "progressDeadlineSeconds",
                1800,
                spec_pointer + "/progressDeadlineSeconds",
                "allow accelerator allocation and model initialization to complete",
            )
        guide_count = spec.get("replicas") or 1
        guide_replicas += guide_count * slices
        guide_by_role[role] = guide_by_role.get(role, 0) + guide_count * slices
        pod = workload["pod"]
        if profile and profile.deployment.node_selector:
            replace(
                pod,
                "nodeSelector",
                {**profile.deployment.node_selector, **pod.get("nodeSelector", {})},
                pod_pointer + "/nodeSelector",
                "apply hardware scheduling defaults",
            )
        per_replica = cpu = memory = 0
        for container_index, container in enumerate(pod.get("containers", [])):
            container_pointer = pod_pointer + f"/containers/{container_index}"
            if container.get("name") == "modelserver":
                if resolved_model_image:
                    replace(
                        container,
                        "image",
                        resolved_model_image,
                        container_pointer + "/image",
                        "apply selected runtime image",
                    )
                for entry in container.get("env", []):
                    secret = entry.get("valueFrom", {}).get("secretKeyRef", {})
                    if secret.get("name") == "llm-d-hf-token":
                        secret["optional"] = True
                if host_path or mount_source:
                    volumes = pod.setdefault("volumes", [])
                    volume = next((value for value in volumes if value.get("name") == "model-cache"), None)
                    if volume is None:
                        volume = {"name": "model-cache"}
                        volumes.append(volume)
                    for key in ("hostPath", "nfs", "persistentVolumeClaim"):
                        volume.pop(key, None)
                    if mount_source is not None:
                        volume.update(deepcopy(mount_source))
                    else:
                        volume.update({"hostPath": {"path": host_path, "type": "DirectoryOrCreate"}})
                    mounts = container.setdefault("volumeMounts", [])
                    if not any(value.get("name") == "model-cache" for value in mounts):
                        mounts.append(
                            {
                                "name": "model-cache",
                                "mountPath": "/model-cache",
                                "readOnly": model_source == "shared-path",
                            }
                        )
                    environment = container.setdefault("env", [])
                    if model_source != "auto-cache":
                        environment[:] = [
                            value
                            for value in environment
                            if value.get("valueFrom", {}).get("secretKeyRef", {}).get("name") != "llm-d-hf-token"
                        ]
                    injected = {"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"}
                    if model_source == "auto-cache":
                        injected.update(HF_HOME="/model-cache", HF_HUB_DISABLE_XET="1")
                    for key, value in injected.items():
                        entry = next((entry for entry in environment if entry.get("name") == key), None)
                        if entry is not None:
                            entry["value"] = value
                        else:
                            environment.append({"name": key, "value": value})
            for key in ("HTTP_PROXY", "HTTPS_PROXY", "NO_PROXY"):
                value = os.environ.get(key) or os.environ.get(key.lower())
                if not value:
                    continue
                if "env" not in container:
                    replace(container, "env", [], container_pointer + "/env", "add runtime environment")
                environment = container["env"]
                entry = next((entry for entry in environment if entry.get("name") == key), None)
                if entry is not None:
                    replace(
                        entry,
                        "value",
                        value,
                        container_pointer + f"/env/{environment.index(entry)}/value",
                        "apply deployment network proxy",
                    )
                else:
                    environment.append({"name": key, "value": value})
                    patches.append(
                        {
                            "op": "add",
                            "path": container_pointer + "/env/-",
                            "value": {"name": key, "value": value},
                            "reason": "apply deployment network proxy",
                        }
                    )
            resources = container.get("resources") or {}
            limits = resources.get("limits") or resources.get("requests") or {}
            per_replica += next((float(value) for key, value in limits.items() if resolve_by_resource(key)), 0)
            cpu += quantity_number(limits.get("cpu"))
            memory += quantity_number(limits.get("memory"))
        for index, container in enumerate(pod.get("initContainers", [])):
            if container.get("name") == "routing-proxy" and dual:
                location = pod_pointer + f"/initContainers/{index}"
                replace(
                    container,
                    "image",
                    router_pd_sidecar_image(),
                    location + "/image",
                    "pin routing proxy to the Guide release",
                )
                if container.get("imagePullPolicy") == "Always":
                    replace(
                        container,
                        "imagePullPolicy",
                        "IfNotPresent",
                        location + "/imagePullPolicy",
                        "avoid mutable nightly proxy pulls",
                    )
        per_replica = max(per_replica, claims.get(role) or claims.get("serving", 0))
        accelerators_per_replica, cpu_per_replica, memory_per_replica = (
            max(accelerators_per_replica, per_replica),
            max(cpu_per_replica, cpu),
            max(memory_per_replica, memory),
        )
        replicas = selected_value(role, "Replicas", "replicas")
        allocatable = (cluster or {}).get("allocatable") or {}
        capacity = math.inf
        if cpu > 0:
            capacity = min(
                capacity, math.floor((allocatable.get("cpu") or machine.get("cpu", {}).get("logicalCores", 0)) / cpu)
            )
        if memory > 0:
            capacity = min(capacity, math.floor((allocatable.get("memoryGiB") or machine.get("memoryGiB", 0)) / memory))
        capacity = max(0, capacity)
        if replicas > capacity:
            errors.append(
                f"{role} replicas={replicas:g} exceed selected cluster CPU/RAM capacity ({capacity}); "
                "reduce the topology in the configuration editor."
            )
        if available > 0 and per_replica > 0:
            capacity = min(capacity, math.floor(available / per_replica))
        if not math.isfinite(capacity):
            capacity = guide_count
        planned_count = int(replicas) if replicas > 0 else min(guide_count, capacity)
        if planned_count != guide_count:
            replace(
                spec,
                "replicas",
                planned_count,
                workload["replicas_pointer"],
                "apply requested topology" if replicas > 0 else "fit detected machine or cluster capacity",
            )
        planned_replicas += planned_count * slices
        planned_by_role[role] = planned_by_role.get(role, 0) + planned_count * slices

    def walk(value, pointer=""):
        if isinstance(value, list):
            for index, child in enumerate(value):
                walk(child, f"{pointer}/{index}")
        elif isinstance(value, dict):
            for key, child in list(value.items()):
                if key == "model" and isinstance(child, str):
                    replace(
                        value,
                        key,
                        model_argument,
                        pointer + "/" + key,
                        "serve selected shared model directory" if host_path else "replace guide model",
                    )
                elif key == "llm-d.ai/model" and isinstance(child, str):
                    replace(value, key, model.rsplit("/", 1)[-1], pointer + "/" + key, "update model label")
                else:
                    walk(child, pointer + "/" + str(key).replace("~", "~0").replace("/", "~1"))

    walk(documents, "/documents")
    try:
        overrides, applied = runtime_overrides(requested), set()
        for workload in workloads:
            role = workload["role"]
            pod_pointer = workload["pod_pointer"]
            for container_index, container in enumerate(workload["pod"].get("containers", [])):
                if container.get("name") != "modelserver":
                    continue
                selected = [item for item in overrides if item["target"] in {"both", role if dual else "decode"}]
                before = deepcopy(container)
                tp = selected_value(role, "TensorParallelSize", "tensorParallelSize")
                if profile and tp > 0:
                    for group in ("limits", "requests"):
                        for key in container.get("resources", {}).get(group, {}):
                            if resolve_by_resource(key) == profile:
                                container["resources"][group][key] = str(int(tp))
                configure_model_server(
                    container, model_argument, int(tp), model, requested.get("guide") == "precise-prefix-cache-routing"
                )
                if tp > 0:
                    tensor_parallel = int(tp)
                    tp_by_role[role] = int(tp)
                apply_runtime_overrides(container, selected)
                if requested.get("guide") == "precise-prefix-cache-routing":
                    events = json.loads(runtime_argument(container, "kv-events-config") or "{}")
                    topic = events.get("topic")
                    if (
                        not isinstance(topic, str)
                        or not re.match(r"^kv@[^@]+@.+$", topic)
                        or "@".join(topic.split("@")[2:]) != model
                    ):
                        raise ValueError("Precise KV event topic must match the configured model.")
                if "cacheCpuGiB" in settings:
                    if any(item["name"] in {"kv-transfer-config", "LMCACHE_MAX_LOCAL_CPU_SIZE"} for item in selected):
                        raise ValueError("CPU cache capacity conflicts with a custom connector/cache override.")
                    configure_cpu_cache(container, settings["cacheCpuGiB"])
                for key in ("command", "args", "env"):
                    if before.get(key) != container.get(key):
                        patch = {
                            "op": "add" if key not in before else "replace",
                            "path": f"{pod_pointer}/containers/{container_index}/{key}",
                            "value": deepcopy(container[key]),
                            "reason": "apply explicit runtime configuration",
                        }
                        if key in before:
                            patch["from"] = before[key]
                        patches.append(patch)
                applied.update(id(item) for item in selected)
        for item in overrides:
            if id(item) not in applied:
                errors.append(f"No model server matched runtime override {item['target']}:{item['name']}.")
    except (ValueError, TypeError, KeyError):
        logger.warning("Invalid model-server runtime configuration", exc_info=True)
        errors.append("Invalid model-server runtime configuration; check arguments, environment and cache settings.")
    if "rdmaNicCount" in settings and not nic_requests:
        errors.append("The selected Guide has no supported RDMA NIC request.")
    if not any(
        container.get("name") == "modelserver"
        for workload in workloads
        for container in workload["pod"].get("containers", [])
    ):
        errors.append("The selected Guide has no identifiable modelserver workload.")
    if not guide_replicas:
        warnings.append("No workload replica field was found; replica capacity was inherited from the guide unchanged.")
    for role, count in claims.items():
        if tp_by_role.get(role) and count and tp_by_role[role] != count:
            warnings.append(
                f"{role} TP={tp_by_role[role]}, while the manifest requests {count:g} accelerator(s) per replica."
            )
    if (
        tensor_parallel > 1
        and any(document.get("kind") == "ResourceClaimTemplate" for document in documents)
        and not claims
    ):
        errors.append(
            f"Requested TP={tensor_parallel}, but the selected Guide has no usable DRA ResourceClaimTemplate."
        )
    reported = cluster_accel.get("memoryGiB") or machine_accel.get("memoryGiB") or 0
    accelerator_model = cluster_accel.get("model") or machine_accel.get("model") or ""
    accelerator_memory = reported or next(
        (
            entry["gib"]
            for registered in all_profiles()
            for entry in registered.planning.memory_models
            if re.search(entry["pattern"], accelerator_model, re.IGNORECASE)
        ),
        0,
    )
    memory_source = "cluster-reported" if reported else "known-model-fallback" if accelerator_memory else None
    if memory_source == "known-model-fallback":
        warnings.append(
            f"Accelerator memory was not reported by DRA; using the known {accelerator_memory} GiB "
            f"capacity for {accelerator_model}."
        )
    weight_memory = model_estimate["estimatedWeightMemoryGiB"]
    recommended_tp = (
        max(1, math.ceil(weight_memory / (accelerator_memory * 0.9))) if weight_memory and accelerator_memory else None
    )
    if recommended_tp:
        roles = ("prefill", "decode") if dual else ("serving",)
        for role in roles:
            role_tp = (
                requested.get(role + "TensorParallelSize") or tp_by_role.get(role) or 1
                if dual
                else requested.get("tensorParallelSize") or tensor_parallel
            )
            label = role.capitalize() + " TP" if dual else "TP"
            if float(role_tp) < recommended_tp:
                errors.append(
                    f"{label}={role_tp} is too small for the estimated {weight_memory} GiB model footprint "
                    f"on {accelerator_memory} GiB accelerators. Recommended TP is at least {recommended_tp}."
                )
            elif weight_memory > accelerator_memory * float(role_tp):
                errors.append(
                    f"Estimated model weight memory {weight_memory} GiB exceeds {label}={role_tp} "
                    f"accelerator memory {accelerator_memory * float(role_tp)} GiB."
                )
    else:
        warnings.append(model_estimate["assumption"])
    runtime_class = runtime_class_for_accelerator(cluster, requested.get("accelerator", ""))
    if runtime_class:
        applied_runtime_class = False
        for workload in workloads:
            pod = workload["pod"]
            if pod.get("runtimeClassName"):
                continue
            pod["runtimeClassName"] = runtime_class
            applied_runtime_class = True
            patches.append(
                {
                    "op": "add",
                    "path": workload["pod_pointer"] + "/runtimeClassName",
                    "value": runtime_class,
                    "reason": (
                        f"run under the {runtime_class} container runtime so the container can access the accelerator"
                    ),
                }
            )
        if applied_runtime_class and cluster and cluster.get("runtimeClassesVerified") is False:
            warnings.append(
                f"Could not verify RuntimeClass {runtime_class} in the selected cluster "
                "(cluster-scoped RuntimeClass read returned 403 Forbidden); applied profile default unverified."
            )
    if cluster and cluster.get("nodes"):
        k8s_nodes = [_k8s_node_from_cluster_entry(node) for node in cluster["nodes"] if isinstance(node, Mapping)]
        for document, pod, pod_pointer in _planning_pod_specs(documents):
            matching_nodes = _matching_nodes_for_pod(document, pod, documents, k8s_nodes, cluster)
            auto_tolerations = common_cluster_static_tolerations(matching_nodes, include_control_plane_baseline=False)
            if not auto_tolerations:
                continue
            raw_existing = pod.get("tolerations")
            existing = raw_existing if isinstance(raw_existing, list) else []
            baseline_existing = merge_tolerations(existing)
            merged_tolerations = merge_tolerations(existing, auto_tolerations)
            if len(merged_tolerations) > len(baseline_existing):
                replace(
                    pod,
                    "tolerations",
                    merged_tolerations,
                    pod_pointer + "/tolerations",
                    "tolerate static node taints on matching healthy cluster nodes",
                )
    demand = validate_manifest_capacity(documents, available, basis, errors)
    if cluster and not cluster.get("preflightPassed"):
        errors.append("Kubernetes preflight did not pass.")
    if mount_source is not None:
        source = {
            "mode": model_source,
            "storageVolumeId": resolved_mount.get("storageVolumeId"),
            **deepcopy(mount_source),
            "id": model,
        }
    elif host_path:
        source = {"mode": model_source, "path": host_path, "id": model}
    else:
        source = {"mode": "huggingface", "id": model}
    return {
        "documents": documents,
        "planningPatch": patches,
        "validation": {
            "status": "invalid" if errors else "warnings" if warnings else "valid",
            "errors": errors,
            "warnings": warnings,
        },
        "summary": {
            "guideReplicas": guide_replicas,
            "plannedReplicas": planned_replicas or guide_replicas or None,
            "tensorParallelSize": tensor_parallel,
            "tensorParallelSizeByRole": tp_by_role,
            "guideReplicasByRole": guide_by_role,
            "plannedReplicasByRole": planned_by_role,
            "acceleratorsPerReplica": accelerators_per_replica,
            "cpuPerReplica": cpu_per_replica,
            "memoryPerReplicaGiB": memory_per_replica,
            "availableAccelerators": available,
            "resourceBasis": basis,
            "totalAccelerators": total,
            "acceleratorSource": "validated-pci-allowlist"
            if devices
            else cluster_accel.get("source") or "machine-discovery",
            "selectedDevicePciAddresses": devices,
            "modelEstimate": model_estimate,
            "modelSource": source,
            "acceleratorMemoryGiB": accelerator_memory or None,
            "acceleratorMemorySource": memory_source,
            "recommendedTensorParallelSize": recommended_tp,
            "maxRecommendedReplicas": math.floor(available / (recommended_tp or tensor_parallel)),
            "requestedAccelerators": demand,
        },
    }


def deployment_contract(documents: list[dict], guide: str) -> dict:
    workloads = workload_roles(documents)
    readiness = list(dict.fromkeys(workload["name"] for workload in workloads if workload["name"]))
    if not readiness:
        raise GuideError("Generated Guide YAML contains no model-server workload", 422)
    service = next(
        (
            document
            for document in documents
            if document.get("kind") == "Service"
            and document.get("metadata", {}).get("name")
            and document.get("spec", {}).get("ports")
        ),
        None,
    )
    if service is None:
        serving = next(
            (workload for workload in workloads if workload["role"] in {"decode", "serving"}),
            workloads[0],
        )
        container_port = next(
            (
                port
                for container in serving["pod"].get("containers", [])
                for port in container.get("ports", [])
                if float(port.get("containerPort") or 0) > 0
            ),
            {},
        )
        port = container_port.get("containerPort") or 8000
        if serving["kind"] == "Deployment":
            selector = (serving["spec"].get("selector") or {}).get("matchLabels") or serving["pod_labels"]
        else:
            selector = {
                key: serving["pod_labels"][key]
                for key in ("llm-d.ai/guide", "llm-d.ai/role")
                if serving["pod_labels"].get(key)
            } or serving["pod_labels"]
        service = {
            "apiVersion": "v1",
            "kind": "Service",
            "metadata": {"name": f"{guide}-modelserver", "labels": {"llm-d.ai/guide": guide}},
            "spec": {
                "selector": selector,
                "ports": [{"name": "http", "port": port, "targetPort": container_port.get("name") or port}],
            },
        }
        documents.append(service)
    return {
        "readinessDeployments": readiness,
        "endpoint": {
            "protocol": "http",
            "serviceName": service["metadata"]["name"],
            "port": service["spec"]["ports"][0]["port"],
        },
    }


async def source_response(operation):
    try:
        return await operation
    except GuideError as error:
        logger.warning("Source composition rejected: %s", error)
        return JSONResponse({"error": error.public_message}, status_code=error.status)
    except (OSError, TimeoutError, ValueError):
        logger.exception("Source composition failed")
        return JSONResponse({"error": "Source composition failed; inspect server logs."}, status_code=502)


@router.get(
    "/source-catalog",
    operation_id="get_deployment_source_catalog",
    summary="Inspect the selected cluster's pinned Guide sources",
    description="Return Guide recipes, source units, parameters and the full optimization catalog for clusterId. "
    "Requires cluster access and a clean downloaded source revision. Does not run Guide scripts or deploy resources.",
)
async def source_catalog(request: Request, cluster_id: str = Query(alias="clusterId")):
    from .source_catalog import authorized_inventory

    async def load():
        _, result = await authorized_inventory(request, {"clusterId": cluster_id})
        return result

    return await source_response(load())


@router.post(
    "/source-preview",
    operation_id="preview_deployment_source",
    summary="Render one pinned source component for parameter editing",
    description="Provide clusterId, commit and unit to render a selected resource, Kustomize component or chart. "
    "Return rendered documents and observed optimization flags without deploying. Reject a changed revision "
    "or inputs outside the authorized source catalog.",
)
async def source_preview(request: Request, body: dict):
    from .source_catalog import authorized_inventory
    from .source_composition import render_unit, rendered_optimizations

    async def preview():
        from llm_d_lens.cluster.sessions import require_active_session

        if not re.fullmatch(r"[a-f0-9]{40}", body.get("commit", "")):
            raise GuideError("Pin the catalog commit before previewing.")
        root, inventory = await authorized_inventory(request, body)
        if not isinstance(body.get("unit"), dict):
            raise GuideError("Select a source unit.")
        unit = dict(body["unit"])
        try:
            explicit_unit_image = validate_container_image_ref(unit.get("runtimeImage"), field="runtimeImage")
        except ValueError as error:
            raise GuideError(str(error)) from error
        if explicit_unit_image:
            unit["runtimeImage"] = explicit_unit_image
        else:
            cluster_id = str(body.get("clusterId") or "").strip() or None
            if not cluster_id and body.get("clusterSessionId"):
                with contextlib.suppress(ValueError):
                    cluster_id = require_active_session(body["clusterSessionId"]).server_id
            fallback_image = resolve_cluster_vllm_image(cluster_id) or runtime_image(
                accelerator=(body.get("guideSelection") or {}).get("accelerator") or unit.get("accelerator")
            )
            if fallback_image:
                unit["runtimeImage"] = fallback_image
        rendered = await render_unit(root, inventory, unit)
        return {**rendered, "optimizations": rendered_optimizations(rendered["documents"], inventory["commit"])}

    return await source_response(preview())


@router.post(
    "/compose",
    operation_id="compose_deployment_sources",
    summary="Compose selected Guide sources and edited parameters",
    description="Render 1-60 pinned source units and router values for an authorized cluster and ready model cache. "
    "Validate parameters, resource conflicts and current device limits; optionally run an admission dry-run. "
    "DRA sizing supports generated ExactCount ResourceClaimTemplates and one matching cluster hardware profile; "
    "external claims and ambiguous allocations are rejected. Device demand includes replicas and autoscaler ceilings. "
    "Automatic hard P/D slice placement restricts role Pods to capacity-fitting topology domains, reported in "
    "sliceLayout.recommended.eligibleDomains; this does not reserve devices. "
    "Explicit placement policies are preserved. "
    "Managed source deployment permits only Router ClusterRoles creating TokenReviews/SubjectAccessReviews and "
    "bindings to the deployment's EPP ServiceAccount; arbitrary cluster-scoped provisioning remains unsupported. "
    "Return deployment YAML, provenance and effective optimization evidence. Never deploy or mutate existing "
    "workloads. Stale source/final-edit checksums return 409; invalid inputs and compatibility failures return 400.",
)
async def source_compose(request: Request, body: dict):
    from .source_composition import compose

    return await source_response(compose(request, body))


@router.get("/catalog")
async def catalog(request: Request):
    from .guide_sources import catalog_from_paths, load_guide_paths, rdma_accelerators

    try:
        source = await load_guide_paths(request, dict(request.query_params))
        try:
            rdma = await rdma_accelerators(str(request.query_params.get("clusterId") or ""))
        except (OSError, ValueError, TimeoutError):
            logger.warning("RDMA discovery unavailable for Guide defaults", exc_info=True)
            rdma = []
        return {
            "repository": os.environ.get("LLM_D_GUIDES_REPOSITORY", "llm-d/llm-d"),
            "ref": source["ref"],
            "guides": catalog_from_paths(source["paths"]),
            "rdmaAccelerators": rdma,
        }
    except DomainError:
        raise
    except GuideError as error:
        logger.warning("Guide catalog request failed", exc_info=True)
        return JSONResponse({"error": error.public_message}, status_code=502)
    except (OSError, ValueError):
        logger.exception("Guide catalog could not be loaded")
        return JSONResponse({"error": "Guide catalog could not be loaded"}, status_code=502)


def _content_slices(content: dict) -> int | None:
    slices = (content.get("disaggregatedSet") or {}).get("slices")
    if isinstance(slices, int):
        return slices
    manifest = (content.get("officialGuide") or {}).get("renderedManifest")
    if not isinstance(manifest, str) or "DisaggregatedSet" not in manifest:
        return None
    try:
        return validate_disaggregated_sets([item for item in yaml.safe_load_all(manifest) if isinstance(item, dict)])[
            "slices"
        ]
    except (ValueError, yaml.YAMLError):
        return None


def _evidence_profile(benchmark: dict, targets: dict) -> tuple[str, str]:
    """Readable workload label and a key that groups runs with the same request shape and SLO targets."""
    shared = benchmark.get("shared_prefix") or {}
    if shared:
        fields = ("num_groups", "num_prompts_per_group", "system_prompt_len", "question_len", "output_len")
        shape = {key: shared.get(key) for key in (*fields, "enable_multi_turn_chat")}
        label = (
            f"shared-prefix {shared.get('num_groups')}x{shared.get('num_prompts_per_group')}, "
            f"prompt {shared.get('system_prompt_len')}+{shared.get('question_len')}, output {shared.get('output_len')}"
        )
    elif benchmark.get("matrix"):
        points = [[point.get("isl"), point.get("osl")] for point in benchmark["matrix"] if isinstance(point, dict)]
        shape = {"matrix": points}
        label = "matrix ISL/OSL " + ", ".join(f"{isl}/{osl}" for isl, osl in points)
    else:
        shape = {"workload": benchmark.get("workload"), "yaml": benchmark.get("workload_yaml")}
        label = str(benchmark.get("workload") or "custom workload")
    return label, json.dumps({"shape": shape, "slo": targets}, sort_keys=True)


def _evaluation_history(model: str, cluster_id: str, guide: str) -> list[dict]:
    """Recent measured Slice configurations for this model and cluster; evidence, never a capacity claim."""
    from llm_d_lens.infrastructure.storage.paths import storage_path

    if not model or not cluster_id:
        return []
    results = []
    for path in sorted(storage_path("data", "metadata", "evaluations", "workflows").glob("*.json")):
        try:
            workflow = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if not isinstance(workflow, dict) or workflow.get("cluster_id") != cluster_id:
            continue
        for case in workflow.get("cases") or []:
            if not isinstance(case, dict) or case.get("status") != "succeeded" or case.get("kind") != "guide":
                continue
            embedded = case.get("deployment_configuration")
            if not isinstance(embedded, dict) or embedded.get("provider_ref") != guide:
                continue
            content = embedded.get("content")
            if not isinstance(content, dict):
                continue
            if str((content.get("model") or {}).get("name") or "").strip().lower() != model.strip().lower():
                continue
            metrics = case.get("metrics") or {}
            throughput = metrics.get("throughput_tps")
            stable = metrics.get("maximum_stable_qps")
            if not isinstance(throughput, (int, float)) and not isinstance(stable, (int, float)):
                continue
            settings = content.get("disaggregatedSet") or {}
            decode = content.get("decode") or content.get("serving") or {}
            prefill = content.get("prefill") or {}
            source = (content.get("officialGuide") or {}).get("source") or {}
            slices = _content_slices(content)
            shape = [
                prefill.get("replicaCount"),
                prefill.get("tensorParallelSize"),
                decode.get("replicaCount"),
                decode.get("tensorParallelSize"),
            ]
            per_slice = shape[0] * shape[1] + shape[2] * shape[3] if all(isinstance(v, int) for v in shape) else None
            targets = case.get("sla_targets") or {}
            workload_label, evidence_key = _evidence_profile(case.get("benchmark") or {}, targets)
            results.append(
                {
                    "workflowId": workflow.get("id"),
                    "caseId": case.get("id"),
                    "finishedAt": case.get("finished_at") or workflow.get("finished_at"),
                    "throughputTps": throughput if isinstance(throughput, (int, float)) else None,
                    "maximumStableQps": stable if isinstance(stable, (int, float)) else None,
                    "slaTargets": targets,
                    "workload": (case.get("benchmark") or {}).get("workload"),
                    "workloadLabel": workload_label,
                    "evidenceKey": evidence_key,
                    "accelerator": source.get("accelerator"),
                    "guideCommit": source.get("commit"),
                    "slices": slices,
                    "placementPolicy": settings.get("placementPolicy"),
                    "sliceRouting": settings.get("sliceRouting", "inherit"),
                    "prefillReplicas": shape[0],
                    "prefillTensorParallelSize": shape[1],
                    "decodeReplicas": shape[2],
                    "decodeTensorParallelSize": shape[3],
                    "accelerators": slices * per_slice if slices and per_slice else None,
                }
            )
    results.sort(key=lambda item: str(item["finishedAt"] or ""), reverse=True)
    return results[:20]


async def _cluster_slice_capacity(documents: list[dict], cluster_id: str) -> dict:
    from .slice_capacity import inventory, slice_capacity

    return slice_capacity(documents, await inventory(cluster_id, "nodes"), await inventory(cluster_id, "pods"))


async def _slice_recommendation(documents: list[dict], cluster_id: str, model: str, guide: str) -> dict:
    """Capacity ceilings and evidence for the Slice panel; Slice counts are never chosen from throughput alone."""
    from llm_d_lens.configuration.disaggregated_set import disaggregated_sets

    from .slice_capacity import HOSTNAME_LABEL

    workloads = disaggregated_sets(documents)
    spec = (workloads[0].get("spec") or {}) if workloads else {}
    result = {
        "source": "unavailable",
        "guideDefault": {
            "slices": spec.get("slices", 1),
            "placementPolicy": spec.get("placementPolicy") or {"type": "None"},
        },
        "history": _evaluation_history(model, cluster_id, guide),
        "capacity": None,
        "topologyKeys": [],
        "reasons": [],
    }
    if not cluster_id:
        result["reasons"] = ["No cluster selected; capacity estimation is unavailable"]
        return result
    try:
        capacity = await _cluster_slice_capacity(documents, cluster_id)
    except (ValueError, TimeoutError, OSError):
        result["reasons"] = ["Cluster inventory is unavailable"]
        return result
    result.update(source="capacity", capacity=capacity, topologyKeys=capacity["topologyKeys"])
    suggested = next(
        (item for item in capacity["topologyKeys"] if item["key"] != HOSTNAME_LABEL and item["feasibleDomains"]), None
    )
    if suggested:
        result["placementPolicy"] = {"type": "ExclusiveSlice", "topology": suggested["key"]}
        result["maxSlices"] = suggested["feasibleDomains"]
        result["reasons"] = [
            f"{suggested['feasibleDomains']} domains under {suggested['key']} can each fit one Slice",
            "Keeps P/D KV transfer inside one domain; Slices do not share domains",
            "Source: capacity estimate from current free resources, not a reservation",
        ]
    else:
        count = capacity["maxSlices"]["None"]
        result["placementPolicy"] = {"type": "None"}
        result["maxSlices"] = count
        result["reasons"] = [
            "No node label key forms two or more domains that each fit one Slice",
            f"Current free capacity fits up to {count} Slice(s)"
            if count
            else "Current free capacity cannot fit one Slice",
            "Source: capacity estimate from current free resources, not a reservation",
        ]
    return result


@router.post(
    "/prepare",
    summary="Inspect a pinned official Guide source",
    description=(
        "Accept guide, accelerator and modelServer selections; resolve a full commit and render from its isolated "
        "snapshot. Return ready, commit and capabilities, including disaggregatedSet support. For DS sources, "
        "recommendation carries the Guide default Slice settings, per-placement Slice ceilings and discovered "
        "topology keys estimated from current free resources for the Guide default roles (not a reservation; "
        "capacity.unmodeled lists demands such as DRA claims that the estimate does not count), a "
        "suggested placementPolicy with reasons, and recent same-model measured history on this cluster. It never "
        "chooses a Slice count. Downloads source but does not create Kubernetes resources. Missing selections "
        "return 400; unavailable preparation returns 502."
    ),
)
async def prepare(request: Request):
    from .guide_runtime import guide_settings_capabilities
    from .guide_sources import load_manifests

    body = await request.json()
    if not all(isinstance(body.get(key), str) and body[key].strip() for key in ("guide", "accelerator", "modelServer")):
        return JSONResponse({"error": "Guide, accelerator and model server are required"}, status_code=400)
    if str(body.get("guide") or "").startswith(AUTOSCALING_GUIDE_PREFIX):
        return JSONResponse(
            {"error": "Workload autoscaling Guides are not available for Evaluation/Benchmark runs."},
            status_code=400,
        )
    try:
        manifest = await load_manifests(request, body)
        documents = [document for document in yaml.safe_load_all(manifest["rendered"]) if isinstance(document, dict)]
        profile = profile_for_key(body["accelerator"])
        response = {
            "ready": True,
            "commit": manifest["source"]["commit"],
            "capabilities": guide_settings_capabilities(documents, profile.dranet_device_class if profile else None),
        }
        if response["capabilities"].get("disaggregatedSet"):
            try:
                response["recommendation"] = await _slice_recommendation(
                    documents,
                    str(body.get("clusterId") or "").strip(),
                    str(body.get("model") or "").strip(),
                    body["guide"],
                )
            except Exception:
                logger.exception("Slice recommendation failed")
                response["recommendation"] = {
                    "source": "unavailable",
                    "reasons": ["Recommendation could not be computed"],
                    "history": [],
                    "capacity": None,
                    "topologyKeys": [],
                }
        return response
    except DomainError:
        raise
    except Exception:
        logger.exception("Guide preparation failed")
        return JSONResponse({"error": "Guide preparation failed; retry when generating configuration"}, status_code=502)


@router.post(
    "/plan",
    summary="Render a configuration from selected Guide inputs",
    description=(
        "Render official, local or remote Guide inputs and validate resource and runtime settings. "
        "predicted-latency-routing accepts guideSettings.predictedLatencyMode (routing-only by default, "
        "or slo-aware). Optional "
        "disaggregatedSet selects slices, placementPolicy and soft sliceRouting. Official expectedSourceCommit "
        "rejects source drift. Returns rendered manifests, saved Router inputs and workloadSummary; DS plans with "
        "a cluster session also return sliceCapacity, per-placement Slice ceilings for the rendered roles (an "
        "estimate, null when inventory is unavailable). This is a reusable configuration, not an executable "
        "reviewed deployment plan. No Kubernetes resources are created. "
        "Unsupported DS settings or conflicting patches return 422."
    ),
)
async def plan(request: Request):
    return await plan_resources(request, await request.json())


async def plan_resources(request: Request, body: dict):
    """Render the same source-bound resources for interactive and deployment-plan callers."""
    from .guide_bundle import build_guide_deployment_bundle
    from .guide_sources import (
        discover_local_cluster,
        discover_remote_environment,
        load_selected_manifests,
        machine_profile,
        validate_planning_session,
    )

    started, timings = time.monotonic(), {}

    def finish(payload, status=200):
        timings["total"] = round((time.monotonic() - started) * 1000)
        return JSONResponse(
            payload,
            status_code=status,
            headers={"Server-Timing": ", ".join(f"{key};dur={value}" for key, value in timings.items())},
        )

    async def measure(name, work):
        began = time.monotonic()
        try:
            return await work
        finally:
            timings[name] = round((time.monotonic() - began) * 1000)

    try:
        guide, accelerator, model_server, model = (
            str(body.get(key) or "").strip() for key in ("guide", "accelerator", "modelServer", "model")
        )
        if not all((guide, accelerator, model_server, model)):
            return finish({"error": "Guide, accelerator, model server, and model are required"}, 400)
        if guide.startswith(AUTOSCALING_GUIDE_PREFIX):
            return finish(
                {"error": "Workload autoscaling Guides are not available for Evaluation/Benchmark runs."}, 400
            )
        environment = body.get("environment") or {}
        mode = environment.get("kubernetesMode")
        mode = mode if mode in {"auto", "required", "disabled"} else "auto"
        session_id = str(body.get("clusterSessionId") or "").strip()
        session = await validate_planning_session(request, session_id) if session_id else None
        effective_cluster_id = _guide_cluster_id(request, session, body)
        cluster_vllm_image = resolve_cluster_vllm_image(session.server_id if session is not None else None)
        remote = (
            await discover_remote_environment(environment.get("target"), environment.get("credentials"))
            if environment.get("mode") == "remote"
            else None
        )
        try:
            detected_cluster = (
                None
                if mode == "disabled"
                else remote["cluster"]
                if remote
                else await measure("cluster_checks", discover_local_cluster(request, session_id or None))
            )
        except ValueError as error:
            if session_id:
                raise GuideError("The selected cluster session is no longer active", 409) from error
            raise
        if mode == "required" and not (detected_cluster or {}).get("preflightPassed"):
            raise GuideError(
                "No accessible Kubernetes cluster was found in the selected machine's current kubectl context"
            )
        resolved = resolve_accelerator_variant(accelerator, detected_cluster)
        body = {k: v for k, v in body.items() if k != "_clusterVllmImage"}
        body.update(guide=guide, accelerator=resolved, modelServer=model_server)
        manifest = await measure("guide_source", load_selected_manifests(request, body))
        machine = remote["machine"] if remote else await machine_profile(not detected_cluster)
        if (detected_cluster or {}).get("accelerator"):
            machine = dict(machine, accelerator=detected_cluster["accelerator"])
        model_mount = await measure("model_storage", _resolve_model_mount(body, effective_cluster_id, request))
        if model_mount is not None:
            body["_modelMount"] = model_mount
        render_started = time.monotonic()
        documents = [document for document in yaml.safe_load_all(manifest["rendered"]) if document]
        planned = plan_documents(
            documents, model, machine, detected_cluster, body, cluster_vllm_image=cluster_vllm_image
        )
        try:
            body, optimization_decisions = resolve_optimization_policy(body, planned["documents"])
        except ValueError as error:
            raise GuideError(str(error)) from error
        composition = body.get("guideComposition")
        if composition:
            from llm_d_lens.configuration.guide_composition import (
                compose_native_cpu_cache,
                compose_precise_routing_servers,
            )

            allowed_composition_keys = {"nativeCpuCacheGiB", "precisePrefixRouting"}
            if not isinstance(composition, dict) or not composition or not set(composition) <= allowed_composition_keys:
                raise GuideError("Unknown Guide composition; select supported composable Guide optimizations.")
            if body.get("modelServer") != "vllm" or (body.get("source") or {}).get("mode", "official") != "official":
                raise GuideError("Guide composition requires a pinned official vLLM source.")
            if composition.get("precisePrefixRouting") is True and guide != "precise-prefix-cache-routing":
                precise_request = {
                    **body,
                    "guide": "precise-prefix-cache-routing",
                    "guideVariant": "vllm",
                    "source": {"mode": "official"},
                }
                try:
                    precise_donor = await load_selected_manifests(request, precise_request)
                except GuideError as error:
                    if error.status != 404:
                        raise
                    precise_donor = await load_selected_manifests(request, {**precise_request, "guideVariant": ""})
                if precise_donor["source"]["commit"] != manifest["source"]["commit"]:
                    raise GuideError("Composed Guides must come from the same source revision.")
                try:
                    planned["documents"] = compose_precise_routing_servers(
                        planned["documents"],
                        list(yaml.safe_load_all(precise_donor["rendered"])),
                        model=model,
                    )
                except (ValueError, TypeError) as error:
                    raise GuideError(str(error)) from error
                optimization_decisions = [
                    item for item in optimization_decisions if item["id"] != "precise-prefix-cache-routing"
                ]
                optimization_decisions.append(
                    {
                        "id": "precise-prefix-cache-routing",
                        "label": "Precise prefix-cache routing",
                        "status": "composed",
                        "reason": (
                            "Composed from the same source revision; KV-cache event emission, render Service, "
                            "and precise EPP plugins merged onto this serving Guide."
                        ),
                    }
                )
            if composition.get("nativeCpuCacheGiB") is not None:
                donor_request = {
                    **body,
                    "guide": "tiered-prefix-cache",
                    "guideVariant": "native/cpu",
                    "source": {"mode": "official"},
                }
                try:
                    donor = await load_selected_manifests(request, donor_request)
                except GuideError as error:
                    if error.status != 404:
                        raise
                    donor = await load_selected_manifests(request, {**donor_request, "guideVariant": "native/cpu/base"})
                if donor["source"]["commit"] != manifest["source"]["commit"]:
                    raise GuideError("Composed Guides must come from the same source revision.")
                try:
                    planned["documents"] = compose_native_cpu_cache(
                        planned["documents"],
                        list(yaml.safe_load_all(donor["rendered"])),
                        guide=guide,
                        capacity_gib=composition["nativeCpuCacheGiB"],
                    )
                except (ValueError, TypeError) as error:
                    raise GuideError(str(error)) from error
                optimization_decisions = [
                    item for item in optimization_decisions if item["id"] != "tiered-prefix-cache"
                ]
                optimization_decisions.append(
                    {
                        "id": "tiered-prefix-cache",
                        "label": "Native CPU KV cache",
                        "status": "composed",
                        "reason": (
                            f"Composed from the same source revision; {composition['nativeCpuCacheGiB']} GiB of "
                            "additional host memory requested per model replica. Performance awaits measurement; "
                            "NIXL P/D uses ordered transport and per-role local cache connectors, checked in the "
                            "runtime image before startup."
                        ),
                    }
                )
        ds_settings = normalize_disaggregated_set(body.get("disaggregatedSet"))
        apply_disaggregated_set(planned["documents"], ds_settings)
        if accelerator != resolved:
            planned["validation"]["warnings"].append(
                f'Guide accelerator variant corrected from "{accelerator}" to "{resolved}" '
                "to match the selected cluster's hardware."
            )
        patches = body.get("customPatches") if isinstance(body.get("customPatches"), list) else []
        applied = apply_custom_patches(
            planned["documents"], patches, planned["validation"]["errors"], planned["validation"]["warnings"]
        )
        if composition:
            from llm_d_lens.configuration.guide_settings import validate_configuration_extensions

            try:
                validate_configuration_extensions(
                    {"officialGuide": {"source": {"guide": guide}}, "guideComposition": composition},
                    yaml_dumps_all(planned["documents"]),
                )
            except (ValueError, TypeError) as error:
                planned["validation"]["errors"].append(str(error))
        validate_disaggregated_sets(planned["documents"], ds_settings)
        if _has_inline_storage(planned["documents"]):
            from .placement_preflight import pod_security_preflight

            target_namespace, planned_namespace_labels = _namespace_security_context(planned["documents"], body)
            if effective_cluster_id is not None:
                actual_namespace_labels, namespace_labels_unreadable = await measure(
                    "pod_security", _namespace_security_labels(target_namespace, effective_cluster_id)
                )
            else:
                actual_namespace_labels, namespace_labels_unreadable = {}, True
            security = pod_security_preflight(
                planned["documents"],
                namespace=target_namespace,
                namespace_labels=actual_namespace_labels,
                planned_namespace_labels=planned_namespace_labels,
                namespace_labels_unreadable=namespace_labels_unreadable,
            )
            for error in security["errors"]:
                planned["validation"]["errors"].append(str(error.get("message") or error))
            planned["validation"]["warnings"].extend(str(item) for item in security["warnings"])
        facts = workload_summary(planned["documents"])
        planned["summary"]["requestedAccelerators"] = validate_manifest_capacity(
            planned["documents"],
            planned["summary"]["availableAccelerators"],
            planned["summary"]["resourceBasis"],
            planned["validation"]["errors"],
        )
        validation = planned["validation"]
        validation["status"] = "invalid" if validation["errors"] else "warnings" if validation["warnings"] else "valid"
        deployment = deployment_contract(planned["documents"], guide)
        bundle = None
        if not validation["errors"]:
            settings = normalize_guide_settings(guide, body.get("guideSettings", {}))
            modelserver_workloads = [
                workload
                for workload in workload_roles(planned["documents"])
                if any(container.get("name") == "modelserver" for container in workload["pod"].get("containers", []))
            ]
            servers = [
                container
                for workload in modelserver_workloads
                for container in workload["pod"].get("containers", [])
                if container.get("name") == "modelserver"
            ]
            block_sizes = [
                int(value) for container in servers if (value := runtime_argument(container, "block-size")) is not None
            ]
            precise_composed = bool((composition or {}).get("precisePrefixRouting"))
            if (guide == "precise-prefix-cache-routing" or precise_composed) and (
                len(block_sizes) != len(servers) or len(set(block_sizes)) != 1
            ):
                raise ValueError("Precise routing requires matching block sizes on all model servers.")
            try:
                bundle = await measure(
                    "bundle",
                    build_guide_deployment_bundle(
                        guide,
                        manifest,
                        model,
                        resolved,
                        block_sizes[0] if block_sizes else None,
                        settings.get("routerValues", ""),
                        prefix_routing=body.get("prefixRouting"),
                        slice_routing=ds_settings.get("sliceRouting", "inherit"),
                        precise_routing=precise_composed,
                        modelserver_pod=modelserver_workloads[0]["pod"] if modelserver_workloads else None,
                        **(
                            {"latency_mode": settings["predictedLatencyMode"]}
                            if "predictedLatencyMode" in settings
                            else {}
                        ),
                    ),
                )
            except (TypeError, ValueError) as error:
                raise GuideError(str(error)) from error
        timings["render"] = round((time.monotonic() - render_started) * 1000)
        response = {
            "status": "VERIFIED"
            if (detected_cluster or {}).get("preflightPassed") and not validation["errors"]
            else "PLANNED",
            "timings": timings,
            "source": {
                **manifest["source"],
                "guide": guide,
                "accelerator": resolved,
                "modelServer": manifest.get("modelServer") or model_server,
                "variant": manifest["variant"],
                "files": [file["path"] for file in manifest["files"]],
            },
            "environment": {
                "machineMode": "remote" if environment.get("mode") == "remote" else "current",
                "kubernetesMode": mode,
                "kubernetesDetected": bool((detected_cluster or {}).get("preflightPassed")),
                "clusterSessionId": session_id or None,
            },
            "baseManifest": manifest["files"],
            "machineProfile": machine,
            "clusterProfile": detected_cluster,
            "modelConfig": planned["summary"]["modelEstimate"],
            "optimizationDecisions": optimization_decisions,
            "planningPatch": planned["planningPatch"],
            "appliedCustomPatches": applied,
            "plannedDeployment": {
                "format": "yaml",
                "content": yaml_dumps_all(planned["documents"], sort_keys=False),
            }
            if not validation["errors"]
            else None,
            "deployment": deployment,
            "validation": validation,
            "summary": planned["summary"],
            "workloadSummary": facts,
            "disaggregatedSet": ds_settings,
        }
        if bundle is not None:
            response["deploymentBundle"] = bundle
        if facts["disaggregatedSet"] and session is not None and not validation["errors"]:
            try:
                response["sliceCapacity"] = await measure(
                    "slice_capacity", _cluster_slice_capacity(planned["documents"], session.server_id)
                )
            except (ValueError, TimeoutError, OSError):
                response["sliceCapacity"] = None
        return finish(response)
    except DomainError:
        raise
    except (GuideError, RemoteError) as error:
        logger.warning("Guide planning request failed", exc_info=True)
        return finish({"error": error.public_message}, error.status)
    except ValueError as error:
        return finish({"error": str(error)}, 422)
    except Exception:
        logger.exception("Guide planning failed")
        return finish({"error": "Guide planning failed"}, 500)
