"""Render selected Guide inputs and validate the exact, editable deployment snapshot."""

from __future__ import annotations

import asyncio
import hashlib
import inspect
import json
import logging
import math
import os
import posixpath
import re
import shutil
import tarfile
import tempfile
import time
from collections import defaultdict
from collections.abc import Mapping, Sequence
from copy import deepcopy
from pathlib import Path, PurePosixPath
from typing import Any

import yaml

from llm_d_lens.cluster.registry import validate_container_image_ref
from llm_d_lens.configuration.manifest_facts import _invocation_tokens, workload_roles
from llm_d_lens.deploy.data_plane import PLAINTEXT_EPP_VALUES_PATH
from llm_d_lens.deploy.providers.hardware_profile import resolve_cluster_vllm_image, runtime_image
from llm_d_lens.deploy.providers.model_cache_environment import patch_precise_tokenizer, tokenizer_binding_from_pod
from llm_d_lens.hardware.registry import all_profiles
from llm_d_lens.hardware.resolver import resolve_by_device_class, resolve_by_resource
from llm_d_lens.infrastructure import yaml_dumps, yaml_dumps_all
from llm_d_lens.infrastructure.kubernetes import (
    CONTROL_PLANE_TAINT_KEYS,
    common_cluster_static_tolerations,
    evaluate_cluster_schedulability,
    extract_node_conditions,
    extract_node_taints,
    is_kubelet_condition_taint,
    merge_tolerations,
    run_kubectl,
)
from llm_d_lens.infrastructure.storage.paths import storage_path

from .guide_planning import GuideError, quantity_number
from .guide_runtime import apply_runtime_overrides, configure_model_server, runtime_overrides
from .guide_sources import require_internal_permission, validate_planning_session
from .source_catalog import DEFINITION, authorized_inventory, checksum, command, documents, source_facts, source_file

logger = logging.getLogger(__name__)
# Uvicorn's handler is the only INFO sink configured for this service.
timing_logger = logging.getLogger("uvicorn.error").getChild("guide_composition")
_CACHE_LOCKS: dict[str, asyncio.Lock] = {}

# Production deployments opt in to workload autoscaling explicitly (autoscalingEnabled),
# and only the in-flight-request signal is supported today; the other KEDA signals and
# the WVA/slo-aware/multi-inference-pool/kueue-rebalancing Guides require Flow Control or
# an existing pool and are not yet validated end-to-end.
AUTOSCALING_GUIDE_PREFIX = "workload-autoscaling/"
SUPPORTED_AUTOSCALING_GUIDE = "workload-autoscaling/keda-epp"
SUPPORTED_AUTOSCALING_SIGNAL = "inflight"

CLUSTER_KINDS = {
    "Namespace",
    "Node",
    "PersistentVolume",
    "StorageClass",
    "CustomResourceDefinition",
    "ClusterRole",
    "ClusterRoleBinding",
    "GatewayClass",
    "RuntimeClass",
    "PriorityClass",
    "MutatingWebhookConfiguration",
    "ValidatingWebhookConfiguration",
    "APIService",
    "ClusterQueue",
    "ResourceFlavor",
}


def dump(parsed: list[dict]) -> str:
    return yaml_dumps_all(parsed, sort_keys=False, width=100000)


def text_input(value, limit=5_000_000) -> str:
    if not isinstance(value, str) or not value.strip() or len(value) > limit:
        raise GuideError(f"Provide nonempty YAML text below {limit} characters.")
    return value


def scalar_edits(parsed: list[dict], edits: list | None = None) -> list[dict]:
    result = deepcopy(parsed)
    if not isinstance(edits or [], list) or len(edits or []) > 10000:
        raise GuideError("Invalid parameter edits.")
    for edit in edits or []:
        path = edit.get("path") if isinstance(edit, dict) else None
        if (
            not isinstance(path, list)
            or not path
            or any(type(key) not in {str, int} or key in ("__proto__", "constructor", "prototype") for key in path)
        ):
            raise GuideError("Invalid parameter path.")
        owner = result
        for key in path:
            if (
                isinstance(owner, list)
                and type(key) is int
                and 0 <= key < len(owner)
                or isinstance(owner, dict)
                and key in owner
            ):
                child = owner[key]
            else:
                raise GuideError("Parameter path no longer exists. Reload source.")
            owner = child
        previous = owner
        value = edit.get("value")
        if type(previous) not in {str, int, float, bool} or type(value) is not type(previous):
            raise GuideError("Parameter type does not match source.")
        if isinstance(value, float) and not math.isfinite(value):
            raise GuideError("Parameter must be finite.")
        owner = result
        for key in path[:-1]:
            owner = owner[key]
        owner[path[-1]] = value
    return result


def transform(value, replace):
    if isinstance(value, str):
        return replace(value)
    if isinstance(value, list):
        return [transform(item, replace) for item in value]
    if isinstance(value, dict):
        return {key: transform(item, replace) for key, item in value.items()}
    return value


def substitute(parsed: list[dict], catalog: dict, asset: dict, selection: dict) -> list[dict]:
    guide = next((item for item in catalog["guides"] if item["id"] == asset["guide"]), {})
    variables = dict(catalog.get("environment", {}))
    for key, spec in guide.get("variables", {}).items():
        value = spec.get("default") if isinstance(spec, dict) else spec
        if isinstance(value, (str, int, float)):
            variables[key] = str(value)
    variables.update(selection.get("variables") or {})
    if selection.get("namespace"):
        variables["NAMESPACE"] = selection["namespace"]

    def expand(text):
        if text == "REPLACE_MODEL_SERVER_IMAGE" and selection.get("runtimeImage"):
            return selection["runtimeImage"]
        return re.sub(
            r"\$\{([A-Z][A-Z0-9_]*)\}|\$([A-Z][A-Z0-9_]*)\b",
            lambda match: str(variables.get(match[1] or match[2], match[0])),
            text,
        )

    for _ in range(12):
        variables = {key: expand(str(value)) for key, value in variables.items()}
    return transform(parsed, expand)


def scratch_directory():
    base = storage_path("scratch", "guide-composition")
    base.mkdir(parents=True, exist_ok=True)
    return tempfile.TemporaryDirectory(prefix="render-", dir=base)


async def chart_archive(chart: str, version: str) -> Path:
    """Return the pinned chart archive, pulling it once per (chart, version) into the tool cache."""
    if not re.fullmatch(r"oci://ghcr\.io/[\w.-]+/[\w./-]+", chart) or ".." in chart.split("/"):
        raise GuideError("Only revision-declared GHCR OCI charts are supported.")
    if not re.fullmatch(r"[v0-9][A-Za-z0-9._+-]{0,80}", version or ""):
        raise GuideError("Inspect the chart and pin a concrete version before generating.")
    key = hashlib.sha256(f"{chart}@{version}".encode()).hexdigest()[:32]
    target = storage_path("cache", "helm-charts", key)
    async with _CACHE_LOCKS.setdefault(str(target), asyncio.Lock()):
        archives = list(target.glob("*.tgz")) if target.is_dir() else []
        if len(archives) == 1:
            return archives[0]
        started = time.perf_counter()
        target.parent.mkdir(parents=True, exist_ok=True)
        staging = Path(tempfile.mkdtemp(prefix=f".{key}-", dir=target.parent))
        try:
            await command(["helm", "pull", chart, "--version", version, "--destination", str(staging)])
            archives = list(staging.glob("*.tgz"))
            if len(archives) != 1:
                raise GuideError("Chart pull did not return one archive.", 502)
            shutil.rmtree(target, ignore_errors=True)
            staging.rename(target)
        finally:
            shutil.rmtree(staging, ignore_errors=True)
        timing_logger.info("Pulled Helm chart %s:%s in %.1fs", chart, version, time.perf_counter() - started)
        return target / archives[0].name


def _validate_source_archive(members: list[tarfile.TarInfo]) -> None:
    """Allow regular files, directories and in-checkout symlinks; reject unsafe members."""
    entries: dict[str, str] = {}
    symlink_members: dict[str, tarfile.TarInfo] = {}
    message = "Source archive contains escaping paths or unsupported links."
    for member in members:
        name = member.name
        path = PurePosixPath(name)
        if "\x00" in name or name.startswith("/") or path.is_absolute() or ".." in path.parts:
            raise GuideError(message)
        normalized = path.as_posix()
        if normalized in {"", "."} or normalized in entries:
            raise GuideError(message)
        if member.isreg():
            kind = "file"
        elif member.isdir():
            kind = "dir"
        elif member.issym():
            kind = "symlink"
            symlink_members[normalized] = member
        else:
            raise GuideError(message)
        entries[normalized] = kind

    directories = {name for name, kind in entries.items() if kind == "dir"}
    for name in entries:
        for parent in PurePosixPath(name).parents:
            key = parent.as_posix()
            if key != ".":
                if entries.get(key) in {"file", "symlink"}:
                    raise GuideError(message)
                directories.add(key)

    symlinks = set(symlink_members)
    directory_edges: dict[str, set[str]] = defaultdict(set)
    for name in directories:
        directory_edges[posixpath.dirname(name)].add(name)
    for name, member in symlink_members.items():
        linkname = member.linkname
        if not linkname or "\x00" in linkname or PurePosixPath(linkname).is_absolute():
            raise GuideError(message)
        target_is_directory = linkname.endswith(("/", "/.")) or linkname == "."
        stack = name.split("/")[:-1]
        parts = PurePosixPath(linkname).parts
        for index, part in enumerate(parts):
            if part == ".":
                continue
            if part == "..":
                if not stack:
                    raise GuideError(message)
                stack.pop()
                continue
            stack.append(part)
            candidate = "/".join(stack)
            if candidate in symlinks:
                raise GuideError(message)
            is_final = index == len(parts) - 1
            if entries.get(candidate) == "file":
                if not is_final or target_is_directory:
                    raise GuideError(message)
                continue
            if candidate not in directories:
                raise GuideError(message)
        resolved = "/".join(stack)
        if not resolved or resolved in symlinks:
            raise GuideError(message)
        if entries.get(resolved) == "file":
            if target_is_directory:
                raise GuideError(message)
        elif resolved in directories:
            directory_edges[posixpath.dirname(name)].add(resolved)
        else:
            raise GuideError(message)

    nodes = {"", *directories}
    indegree = dict.fromkeys(nodes, 0)
    for children in directory_edges.values():
        for child in children:
            indegree[child] += 1
    queue = [node for node, degree in indegree.items() if degree == 0]
    visited = 0
    while queue:
        node = queue.pop()
        visited += 1
        for child in directory_edges.get(node, ()):
            indegree[child] -= 1
            if indegree[child] == 0:
                queue.append(child)
    if visited != len(nodes):
        raise GuideError(message)


async def source_checkout(root: Path, commit: str) -> Path:
    """Return a read-only extracted checkout of `commit`, built once per source and commit."""
    key = hashlib.sha256(f"{root.resolve()}@{commit}".encode()).hexdigest()[:32]
    target = storage_path("cache", "guide-sources", key)
    async with _CACHE_LOCKS.setdefault(str(target), asyncio.Lock()):
        # The directory appears only by atomic rename, so its presence means a complete extraction.
        if (target / "source").is_dir():
            return target / "source"
        started = time.perf_counter()
        target.parent.mkdir(parents=True, exist_ok=True)
        staging = Path(tempfile.mkdtemp(prefix=f".{key}-", dir=target.parent))
        try:
            archive = staging / "source.tar"
            await command(["git", "-C", str(root), "archive", "--format=tar", "--output", str(archive), commit])
            checkout = staging / "source"
            checkout.mkdir()
            with tarfile.open(archive) as source:
                members = source.getmembers()
                _validate_source_archive(members)
                source.extractall(checkout, filter="data")
            archive.unlink()
            shutil.rmtree(target, ignore_errors=True)
            staging.rename(target)
        finally:
            shutil.rmtree(staging, ignore_errors=True)
        timing_logger.info("Extracted Guide source %s in %.1fs", commit[:12], time.perf_counter() - started)
        return target / "source"


async def shared_result(shared: dict | None, key: tuple, factory):
    """Resolve `factory` once per key within one multi-candidate request."""
    if shared is None:
        return await factory()
    if key not in shared:
        shared[key] = asyncio.ensure_future(factory())
    return await asyncio.shield(shared[key])


def binding_key(body: dict) -> tuple:
    return ("binding", body.get("clusterId"), body.get("modelCacheEntryId"), body.get("namespace"))


def validate_local_kustomization(root: Path, entry: Path, visited: set[Path] | None = None) -> None:
    visited = set() if visited is None else visited
    resolved = entry.resolve()
    if not resolved.is_relative_to(root.resolve()):
        raise GuideError("Kustomize input escapes the pinned checkout.")
    if resolved in visited:
        return
    visited.add(resolved)
    if resolved.is_dir():
        resolved = next(
            (
                resolved / name
                for name in ("kustomization.yaml", "kustomization.yml", "Kustomization")
                if (resolved / name).is_file()
            ),
            resolved,
        )
    if not resolved.is_file():
        raise GuideError("Kustomize input is missing from the pinned checkout.")
    parsed = documents(resolved.read_text(encoding="utf-8"))
    if resolved.name.lower() not in {"kustomization.yaml", "kustomization.yml", "kustomization"}:
        return
    for doc in parsed:
        for reference in [*doc.get("resources", []), *doc.get("components", []), *doc.get("bases", [])]:
            if not isinstance(reference, str) or re.search(r"://|[?$]|^git::", reference):
                raise GuideError("Remote or dynamic Kustomize references require a pinned local source adapter.")
            validate_local_kustomization(root, resolved.parent / reference, visited)


def _is_llm_d_router_chart(chart: str) -> bool:
    """Return True when the Helm chart reference names an llm-d router chart."""
    if not isinstance(chart, str) or not chart.strip():
        return False
    return PurePosixPath(chart.strip().rstrip("/")).name in {
        "llm-d-router-standalone",
        "llm-d-router-gateway",
    }


def _explicitly_sets_secure_serving(value_docs: list[dict], set_overrides: list[str]) -> bool:
    """Return True when caller values or --set entries explicitly set router.epp.flags.secure-serving."""
    for doc in value_docs:
        if not isinstance(doc, Mapping):
            continue
        router = doc.get("router")
        if not isinstance(router, Mapping):
            continue
        epp = router.get("epp")
        if not isinstance(epp, Mapping):
            continue
        flags = epp.get("flags")
        if isinstance(flags, Mapping) and "secure-serving" in flags:
            return True
    for entry in set_overrides:
        if not isinstance(entry, str):
            continue
        for part in re.split(r"(?<!\\),", entry):
            key, sep, _value = part.partition("=")
            if sep and key.strip().replace("\\-", "-") == "router.epp.flags.secure-serving":
                return True
    return False


def _container_has_plaintext_epp_flag(container: Mapping) -> bool:
    tokens = [str(item) for item in [*(container.get("command") or []), *(container.get("args") or [])]]
    for index, token in enumerate(tokens):
        lowered = token.lower()
        if lowered == "--secure-serving=false":
            return True
        if lowered == "--secure-serving" and index + 1 < len(tokens) and tokens[index + 1].lower() == "false":
            return True
    return False


def _reconcile_envoy_ext_proc_transport(parsed: list[dict]) -> None:
    """Strip TLS transport settings from Envoy ext_proc when EPP runs with --secure-serving=false."""
    has_plaintext_epp = False
    scoped_cm_names: set[str] = set()
    fallback_cm_names: set[str] = set()
    for doc in parsed:
        if not isinstance(doc, dict) or doc.get("kind") != "Deployment":
            continue
        pod = ((doc.get("spec") or {}).get("template") or {}).get("spec") or {}
        if not isinstance(pod, dict):
            continue
        containers = [c for c in (pod.get("containers") or []) if isinstance(c, dict)]
        epp_plaintext = any(c.get("name") == "epp" and _container_has_plaintext_epp_flag(c) for c in containers)
        if epp_plaintext:
            has_plaintext_epp = True
        volume_to_cm = {
            vol["name"]: cm_name
            for vol in (pod.get("volumes") or [])
            if isinstance(vol, dict)
            and isinstance(vol.get("name"), str)
            and isinstance((vol.get("configMap") or {}).get("name"), str)
            and (cm_name := vol["configMap"]["name"])
        }
        envoy_cms = {
            volume_to_cm[mount["name"]]
            for container in containers
            if container.get("name") == "envoy-proxy"
            for mount in (container.get("volumeMounts") or [])
            if isinstance(mount, dict) and mount.get("name") in volume_to_cm
        }
        if epp_plaintext:
            scoped_cm_names.update(envoy_cms)
        else:
            fallback_cm_names.update(envoy_cms)
    if not has_plaintext_epp:
        return
    target_cm_names = scoped_cm_names or fallback_cm_names
    if not target_cm_names:
        return
    for doc in parsed:
        if not isinstance(doc, dict) or doc.get("kind") != "ConfigMap":
            continue
        name = (doc.get("metadata") or {}).get("name")
        if name not in target_cm_names:
            continue
        data = doc.get("data")
        if not isinstance(data, dict) or not isinstance(data.get("envoy.yaml"), str):
            continue
        try:
            envoy_cfg = yaml.safe_load(data["envoy.yaml"])
        except yaml.YAMLError:
            continue
        if not isinstance(envoy_cfg, dict):
            continue
        clusters = (envoy_cfg.get("static_resources") or {}).get("clusters")
        if not isinstance(clusters, list):
            continue
        modified = False
        for cluster in clusters:
            if not isinstance(cluster, dict) or cluster.get("name") != "ext_proc":
                continue
            ts = cluster.get("transport_socket")
            if isinstance(ts, dict) and ts.get("name") == "envoy.transport_sockets.tls":
                cluster.pop("transport_socket", None)
                modified = True
            health_checks = cluster.get("health_checks")
            if isinstance(health_checks, list):
                for hc in health_checks:
                    if isinstance(hc, dict) and "tls_options" in hc:
                        hc.pop("tls_options", None)
                        modified = True
        if modified:
            data["envoy.yaml"] = yaml_dumps(envoy_cfg, sort_keys=False)


async def render_unit(root: Path, catalog: dict, selection: dict) -> dict:
    asset = next((item for item in catalog["assets"] if item["path"] == selection.get("path")), None)
    if not asset or asset["kind"] == "values":
        raise GuideError("Select a resource, chart or Kustomize source from the authorized catalog.")
    extras = {}
    if asset["kind"] in {"kustomize", "component"}:
        pristine = await source_checkout(root, catalog["commit"])
        with scratch_directory() as temporary:
            directory = Path(temporary)
            checkout = pristine
            if asset.get("requiredFiles"):
                # Generator inputs are request-specific; never write them into the shared checkout.
                checkout = directory / "source"
                await asyncio.to_thread(shutil.copytree, pristine, checkout)
            for name in asset.get("requiredFiles", []):
                content = (selection.get("files") or {}).get(name)
                target = (checkout / asset["path"] / name).resolve()
                if not target.is_relative_to(checkout):
                    raise GuideError("Generator input escapes source checkout.")
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_text(text_input(content, 2_000_000), encoding="utf-8")
                target.chmod(0o600)
            entry = checkout / asset["path"]
            validate_local_kustomization(checkout, entry)
            extra_kustomize_args: list[str] = []
            if asset["kind"] == "component":
                wrapper = directory / "component"
                wrapper.mkdir()
                (wrapper / "kustomization.yaml").write_text(
                    yaml_dumps(
                        {
                            "apiVersion": "kustomize.config.k8s.io/v1beta1",
                            "kind": "Kustomization",
                            "components": [os.path.relpath(entry, wrapper)],
                        }
                    ),
                    encoding="utf-8",
                )
                entry = wrapper
                # The wrapper's relative reference escapes its own root to reach the
                # already-authorized checkout; kubectl's default loader forbids that.
                extra_kustomize_args = ["--load-restrictor=LoadRestrictionsNone"]
            content = await command(["kubectl", "kustomize", str(entry), *extra_kustomize_args])
    elif asset["kind"] == "chart":
        with scratch_directory() as temporary:
            directory = Path(temporary)
            version = selection.get("chartVersion") or asset.get("version")
            if not version:
                version = documents(await command(["helm", "show", "chart", asset["chart"]]))[0].get("version")
            archive = await chart_archive(asset["chart"], version)
            values = selection.get("values") or await command(["helm", "show", "values", str(archive)])
            base_value_docs = documents(text_input(values))
            caller_value_docs = (
                [doc for doc in base_value_docs if isinstance(doc, dict)] if selection.get("values") else []
            )
            value_file = directory / "values.yaml"
            value_file.write_text(values, encoding="utf-8")
            args = [
                "helm",
                "template",
                asset["release"],
                str(archive),
                "--include-crds",
                "--namespace",
                selection.get("namespace") or "default",
                "-f",
                str(value_file),
            ]
            for index, name in enumerate(selection.get("chartValues") or []):
                layer = next(
                    (item for item in catalog["assets"] if item["path"] == name and item["kind"] == "values"), None
                )
                if not layer:
                    raise GuideError("Unknown chart values source.")
                caller_value_docs.extend(doc for doc in documents(layer["content"]) if isinstance(doc, dict))
                file = directory / f"layer-{index}.yaml"
                file.write_text(layer["content"], encoding="utf-8")
                args.extend(["-f", str(file)])
            if _is_llm_d_router_chart(asset["chart"]) and not _explicitly_sets_secure_serving(
                caller_value_docs, selection.get("chartSet") or []
            ):
                args.extend(["-f", str(PLAINTEXT_EPP_VALUES_PATH)])
            for value in selection.get("chartSet") or []:
                if not isinstance(value, str) or "=" not in value:
                    raise GuideError("Invalid chart override.")
                args.extend(["--set", value])
            content = await command(args)
            extras = {
                "values": values,
                "chartVersion": version,
                "chartChecksum": hashlib.sha256(archive.read_bytes()).hexdigest(),
            }
    else:
        source_file(root, asset["file"])
        content = asset["content"]
    parsed = substitute(documents(content), catalog, asset, selection)
    if "replacementContent" in selection:
        parsed = documents(text_input(selection["replacementContent"], 2_000_000))
    parsed = scalar_edits(parsed, selection.get("edits"))
    if asset["kind"] == "chart" and _is_llm_d_router_chart(asset["chart"]):
        _reconcile_envoy_ext_proc_transport(parsed)
    return dict(path=asset["path"], checksum=asset["checksum"], documents=parsed, content=dump(parsed), **extras)


def compose_documents(groups: list[list[dict]], namespace: str) -> list[dict]:
    if (
        not isinstance(namespace, str)
        or len(namespace) > 63
        or not re.fullmatch(r"[a-z0-9](?:[-a-z0-9]*[a-z0-9])?", namespace)
    ):
        raise GuideError("Enter a valid Kubernetes namespace.")
    by_identity = {}
    scopes = {
        (doc.get("spec", {}).get("group"), doc.get("spec", {}).get("names", {}).get("kind")): doc.get("spec", {}).get(
            "scope"
        )
        for group in groups
        for doc in group
        if doc.get("kind") == "CustomResourceDefinition"
    }

    def add(document):
        if not isinstance(document, dict):
            raise GuideError("Composition documents must be mappings.")
        if document.get("kind") == "List":
            for child in document.get("items", []):
                add(child)
            return
        doc = deepcopy(document)
        if (
            not isinstance(doc.get("apiVersion"), str)
            or not isinstance(doc.get("kind"), str)
            or not isinstance(doc.get("metadata"), dict)
            or not isinstance(doc["metadata"].get("name"), str)
            or not doc["metadata"]["name"]
        ):
            raise GuideError("Composition contains a patch or values file instead of a named resource.")
        group = doc["apiVersion"].split("/")[0] if "/" in doc["apiVersion"] else ""
        if doc["kind"] not in CLUSTER_KINDS and scopes.get((group, doc["kind"])) != "Cluster":
            doc["metadata"].setdefault("namespace", namespace)
            if doc["metadata"]["namespace"] != namespace:
                raise GuideError("All namespaced resources must target the selected deployment namespace.")
        identity = (group, doc["kind"], doc["metadata"].get("namespace", ""), doc["metadata"]["name"])
        if identity in by_identity and by_identity[identity] != doc:
            raise GuideError(f"Conflicting definitions for {doc['kind']}/{doc['metadata']['name']}.")
        by_identity[identity] = doc

    for group in groups:
        for doc in group:
            add(doc)
    return list(by_identity.values())


def _storage_volume_record(volume: dict) -> Any:
    from llm_d_lens.storage.contracts import StorageVolume

    payload = dict(volume)
    payload.setdefault("name", payload.get("name") or payload.get("id") or "")
    payload.setdefault("capacity", "1Gi")
    payload.setdefault("readOnly", True)
    payload.setdefault("purposes", ["model-cache"])
    if not payload.get("kind"):
        if payload.get("localDisk") is not None:
            payload["kind"] = "local-disk"
        elif payload.get("nfs") is not None:
            payload["kind"] = "nfs"
        elif payload.get("dynamicPvc") is not None:
            payload["kind"] = "dynamic-pvc"
    allowed = {}
    for name, field in StorageVolume.model_fields.items():
        key = field.alias or name
        if key in payload:
            allowed[key] = payload[key]
        elif name in payload:
            allowed[name] = payload[name]
    return StorageVolume.model_validate(allowed)


def _has_inline_storage(documents: list[dict]) -> bool:
    for workload in workload_roles(documents):
        for volume in workload["pod"].get("volumes") or []:
            if isinstance(volume, Mapping) and (volume.get("hostPath") is not None or volume.get("nfs") is not None):
                return True
    return False


def _source_namespace_security_context(body: dict, documents: list[dict]) -> tuple[str | None, dict[str, str]]:
    namespace = str(body.get("namespace") or "").strip() or None
    labels: dict[str, str] = {}
    source_plan = body.get("sourcePlan")
    if isinstance(source_plan, Mapping):
        planned = source_plan.get("namespaceLabels")
        if isinstance(planned, Mapping):
            labels.update({str(key): str(value) for key, value in planned.items() if isinstance(key, str)})
    namespace_documents = [
        document
        for document in documents
        if isinstance(document, Mapping)
        and document.get("kind") == "Namespace"
        and isinstance(document.get("metadata"), Mapping)
    ]
    if namespace is None and len(namespace_documents) == 1:
        namespace = str(namespace_documents[0]["metadata"].get("name") or "").strip() or None
    for document in namespace_documents:
        metadata = document["metadata"]
        if namespace is not None and str(metadata.get("name") or "") != namespace:
            continue
        document_labels = metadata.get("labels")
        if isinstance(document_labels, Mapping):
            labels.update({str(key): str(value) for key, value in document_labels.items() if isinstance(key, str)})
    return namespace, labels


async def _source_namespace_security_labels(namespace: str | None, session_id: str) -> tuple[dict[str, str], bool]:
    if not namespace:
        return {}, True
    from .slice_capacity import is_unauthorized_result

    try:
        result = await run_kubectl(["get", "namespace", namespace, "-o", "json"], timeout=15, cluster_id=session_id)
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


async def model_binding(request, body: dict) -> dict:
    from llm_d_lens.deploy.slice_capacity import ClusterInventoryAuthError
    from llm_d_lens.model_cache.router import get_entry
    from llm_d_lens.storage.router import get_volume
    from llm_d_lens.storage.service import StorageVolumeProvisionError, resolve_mount_source

    entry_id = body.get("modelCacheEntryId")
    if not isinstance(entry_id, str) or not entry_id:
        raise GuideError("Select a ready cached model.")
    await require_internal_permission(request, f"/api/v1/model-cache/entries/{entry_id}")
    entry = await get_entry(entry_id, request)
    volume_id = entry["storageVolumeId"]
    await require_internal_permission(request, f"/api/v1/storage/volumes/{volume_id}")
    volume = await get_volume(volume_id, request)
    cluster_id = body.get("clusterId")
    if entry["clusterId"] != cluster_id or volume.get("clusterId") != cluster_id:
        raise GuideError("Cached model and storage must belong to the selected cluster.")
    if (
        entry["status"] != "ready"
        or volume.get("status") != "ready"
        or entry.get("pendingSyncNodes")
        or any(node.get("status") != "ready" for node in entry.get("nodeProgress", []))
    ):
        raise GuideError("Model cache and storage must be ready and synchronized.", 409)
    source = entry.get("source", {})
    if source.get("kind") != "huggingface" or not source.get("huggingface", {}).get("repoId"):
        raise GuideError("The cached model has no deployable repository identity.")
    namespace = str(body.get("namespace") or "").strip()
    if not namespace:
        raise GuideError("Enter a valid Kubernetes namespace.")
    try:
        record = _storage_volume_record(volume)
        resolution = await resolve_mount_source(record, cluster_id=cluster_id)
    except ClusterInventoryAuthError as error:
        raise GuideError(str(error), 401) from error
    except (ValueError, StorageVolumeProvisionError) as error:
        raise GuideError(str(error)) from error
    binding = {
        "entryId": entry_id,
        "storageVolumeId": volume_id,
        "namespace": namespace,
        "volumeSource": resolution.volume_source,
        "model": source["huggingface"]["repoId"],
        "revision": source["huggingface"].get("revision") or "main",
    }
    pvc_name = volume.get("pvcName")
    if isinstance(pvc_name, str) and pvc_name:
        binding["pvcName"] = pvc_name
    return binding


def _is_hf_secret_env(item: object) -> bool:
    if not isinstance(item, dict):
        return False
    if item.get("name") in {"HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"}:
        return True
    value_from = item.get("valueFrom")
    if isinstance(value_from, dict):
        secret_ref = value_from.get("secretKeyRef")
        if isinstance(secret_ref, dict) and secret_ref.get("name") == "llm-d-hf-token":
            return True
    return False


def _strip_hf_secret_env(container: object) -> None:
    if not isinstance(container, dict):
        return
    env_items = container.get("env")
    if not isinstance(env_items, list) or not any(_is_hf_secret_env(item) for item in env_items):
        return
    filtered = [item for item in env_items if not _is_hf_secret_env(item)]
    if filtered:
        container["env"] = filtered
    else:
        container.pop("env", None)


def bind_model(parsed: list[dict], binding: dict, image: str | None = None) -> None:
    volume_source = binding.get("volumeSource")
    if not isinstance(volume_source, Mapping) or not volume_source or set(volume_source) - {"hostPath", "nfs"}:
        raise GuideError("Model cache storage requires an inline hostPath or NFS source.")
    count = 0
    for workload in workload_roles(parsed):
        leader = workload["spec"].get("leaderWorkerTemplate", {}).get("leaderTemplate", {}).get("spec", {})
        if any(container.get("name") == "modelserver" for container in leader.get("containers", [])):
            raise GuideError("Model-serving leader templates require a dedicated cache and runtime adapter.")
        pod = workload["pod"]
        has_modelserver = False
        for container in pod.get("containers", []):
            if container.get("name") != "modelserver":
                _strip_hf_secret_env(container)
                continue
            has_modelserver = True
            configure_model_server(container, binding["model"], 0, binding["model"], True)
            apply_runtime_overrides(container, [{"kind": "argument", "name": "revision", "value": binding["revision"]}])
            if image:
                container["image"] = image
            name = "lens-model-cache"
            volume = {"name": name, **deepcopy(dict(volume_source))}
            volumes = pod.setdefault("volumes", [])
            existing_index = next((index for index, item in enumerate(volumes) if item.get("name") == name), None)
            if existing_index is not None:
                existing = volumes[existing_index]
                if existing != volume:
                    claim_name = (existing.get("persistentVolumeClaim") or {}).get("claimName")
                    legacy_keys = set(existing) - {"name"}
                    if (
                        legacy_keys == {"persistentVolumeClaim"}
                        and isinstance(claim_name, str)
                        and claim_name
                        and claim_name == binding.get("pvcName")
                    ):
                        volumes[existing_index] = volume
                    else:
                        raise GuideError("Conflicting lens-model-cache volume.")
            else:
                volumes.append(volume)
            mount = {"name": name, "mountPath": "/model-cache", "readOnly": True}
            mounts = container.setdefault("volumeMounts", [])
            if any(
                item != mount and (item.get("mountPath") == "/model-cache" or item.get("name") == name)
                for item in mounts
            ):
                raise GuideError("Conflicting /model-cache mount.")
            if mount not in mounts:
                mounts.append(mount)
            env = {"HF_HOME": "/model-cache", "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"}
            container["env"] = [
                item for item in container.get("env", []) if item.get("name") not in env and not _is_hf_secret_env(item)
            ]
            container["env"].extend({"name": key, "value": value} for key, value in env.items())
            count += 1
        for init_container in pod.get("initContainers", []):
            _strip_hf_secret_env(init_container)
            if image and has_modelserver and init_container.get("name") == "lens-kv-connector-check":
                init_container["image"] = image
        if isinstance(leader, dict) and leader:
            for leader_container in [*leader.get("containers", []), *leader.get("initContainers", [])]:
                _strip_hf_secret_env(leader_container)
    if not count:
        raise GuideError("No supported modelserver workload was found for the cached model.")

    def identity(value):
        if isinstance(value, dict):
            for key, child in value.items():
                if key in {"model", "modelName", "model_name", "baseModel", "llm-d.ai/model-id"} and isinstance(
                    child, str
                ):
                    value[key] = binding["model"]
                elif key == "llm-d.ai/model" and isinstance(child, str):
                    value[key] = re.sub(r"[^A-Za-z0-9_.-]", "-", binding["model"].split("/")[-1])[:63].rstrip("._-")
                else:
                    identity(child)
            if (
                isinstance(value.get("name"), str)
                and value["name"] in {"MODEL", "MODEL_NAME", "MODEL_ID"}
                and isinstance(value.get("value"), str)
            ):
                value["value"] = binding["model"]
        elif isinstance(value, list):
            for child in value:
                identity(child)

    identity(parsed)
    for doc in parsed:
        if doc.get("kind") != "ConfigMap":
            continue
        data = doc.get("data")
        if not isinstance(data, dict):
            continue
        for name, text in data.items():
            if not isinstance(text, str) or not re.search(r"\.ya?ml$|\.json$", name, re.IGNORECASE):
                continue
            try:
                configs = documents(text)
            except GuideError:
                continue
            original = deepcopy(configs)
            identity(configs)
            if configs != original:
                is_json = name.lower().endswith(".json") and len(configs) == 1
                data[name] = json.dumps(configs[0], indent=2) if is_json else dump(configs)


def _bind_precise_tokenizer(parsed: list[dict], model: str) -> None:
    # Use the upstream tokenizer Service selector to avoid binding unrelated render workloads.
    workloads = workload_roles(parsed)
    pools = [
        workload["document"]
        for workload in workloads
        if workload["kind"] == "Deployment"
        and workload["pod_labels"].get("app.kubernetes.io/part-of") == "precise-prefix-cache-routing"
        and workload["pod_labels"].get("app.kubernetes.io/component") == "tokenizer"
    ]
    if not pools:
        return
    # bind_model has already bound every serving role to the same read-only cache.
    for workload in workloads:
        binding = tokenizer_binding_from_pod(workload["pod"], model=model)
        if binding is not None:
            patch_precise_tokenizer(pools, binding)
            return


def pod_claim_templates(parsed: list[dict], pod: dict, namespace: str) -> list[dict]:
    claims = []
    for reference in pod.get("resourceClaims", []):
        name = reference.get("resourceClaimTemplateName")
        claim = next(
            (
                doc
                for doc in parsed
                if doc.get("kind") == "ResourceClaimTemplate"
                and doc.get("metadata", {}).get("name") == name
                and doc.get("metadata", {}).get("namespace", "default") == namespace
            ),
            None,
        )
        if not name or claim is None:
            raise GuideError("DRA sizing requires a generated ResourceClaimTemplate; external claims are unsupported.")
        requests = claim.get("spec", {}).get("spec", {}).get("devices", {}).get("requests", [])
        if not requests or any(
            not request.get("exactly")
            or request["exactly"].get("allocationMode", "ExactCount") != "ExactCount"
            or request.get("firstAvailable")
            for request in requests
        ):
            raise GuideError("DRA sizing supports only explicit ExactCount template requests.")
        for request in requests:
            positive_int(request["exactly"].get("count", 1), "DRA device count")
        if claim not in claims:
            claims.append(claim)
    return claims


def apply_runtime(parsed: list[dict], runtime: dict, model: str) -> None:
    if not runtime:
        return
    profile = next((item for item in all_profiles() if item.id == runtime.get("profileId")), None)
    if not profile:
        raise GuideError("A registered hardware profile is required.")
    rows = runtime_overrides({**runtime, "modelServer": "vllm"})
    counts = defaultdict(int)
    claim_sizes = {}
    for workload in workload_roles(parsed):
        engines = [
            container for container in workload["pod"].get("containers", []) if container.get("name") == "modelserver"
        ]
        if not engines:
            continue
        if workload["kind"] != "Deployment":
            group = workload["spec"].get("leaderWorkerTemplate", {})
            if group.get("size", 1) != 1 or group.get("leaderTemplate") or workload["slices"] != 1:
                raise GuideError("Automatic topology sizing requires single-node, single-slice roles without a leader.")
        prefill = workload["role"] == "prefill"
        role = "prefill" if prefill else "decode"
        counts[role] += 1
        tp = positive_int(runtime.get("prefillTp" if prefill else "tp"), f"{role} TP")
        workload["spec"]["replicas"] = positive_int(
            runtime.get("prefillReplicas" if prefill else "replicas"), f"{role} replicas"
        )
        claims = pod_claim_templates(
            parsed, workload["pod"], workload["document"].get("metadata", {}).get("namespace", "default")
        )
        matching = [
            (claim, request)
            for claim in claims
            for request in claim["spec"]["spec"]["devices"]["requests"]
            if request["exactly"].get("deviceClassName") in profile.device_classes
        ]
        if claims and len(matching) != 1:
            raise GuideError("DRA sizing requires one unambiguous accelerator request matching the hardware profile.")
        if matching:
            from .providers.hardware_profile import set_accelerator_request

            claim = matching[0][0]
            references = {
                item["name"]
                for item in workload["pod"]["resourceClaims"]
                if item.get("resourceClaimTemplateName") == claim["metadata"]["name"]
            }
            if any(
                not any(
                    item.get("name") in references
                    and item.get("request", matching[0][1]["name"]) == matching[0][1]["name"]
                    for item in engine.get("resources", {}).get("claims", [])
                )
                for engine in engines
            ):
                raise GuideError("The model server must consume the DRA accelerator request being resized.")
            identity = (claim["metadata"].get("namespace", "default"), claim["metadata"]["name"])
            if identity in claim_sizes and claim_sizes[identity] != tp:
                raise GuideError("A shared DRA template cannot use different tensor parallel sizes.")
            claim_sizes[identity] = tp
            set_accelerator_request(engines[0], claim, tp, accelerator=profile.id)
        for container in engines:
            configure_model_server(container, model, tp, model, True)
            apply_runtime_overrides(container, [row for row in rows if row.get("target") in {"both", role}])
            for group in ("requests", "limits"):
                for key in container.get("resources", {}).get(group, {}):
                    owner = resolve_by_resource(key)
                    if owner and owner.id == profile.id:
                        container["resources"][group][key] = tp
    if counts["decode"] != 1 or counts["prefill"] != (1 if runtime.get("prefillReplicas") is not None else 0):
        raise GuideError("Rendered serving roles do not match the requested topology.")


def router_controls(parsed: list[dict], catalog: dict, overrides: dict) -> None:
    defaults = []
    for asset in catalog["assets"]:
        if asset["guide"] != "optimized-baseline" or asset["kind"] != "values":
            continue
        for layer in documents(asset.get("content") or "{}"):
            for text in layer.get("router", {}).get("epp", {}).get("pluginsCustomConfig", {}).values():
                for config in documents(text):
                    defaults.extend(config.get("plugins", []))
    for doc in parsed:
        if doc.get("kind") != "ConfigMap":
            continue
        for name, text in doc.get("data", {}).items():
            if not re.search(r"\.ya?ml$|\.json$", name) or not isinstance(text, str):
                continue
            try:
                configs = documents(text)
            except GuideError:
                continue  # Non-YAML application data is not an EPP policy.
            for config in configs:
                if config.get("kind") != "EndpointPickerConfig":
                    continue
                plugins = config.setdefault("plugins", [])
                for identifier, types in (
                    ("affinity", ["approx-prefix-cache-producer", "prefix-cache-affinity-filter"]),
                    ("load-routing", ["inflight-load-producer", "token-load-scorer"]),
                ):
                    if identifier not in overrides:
                        continue
                    if overrides[identifier]:
                        for plugin_type in types:
                            plugin = next((entry for entry in plugins if entry.get("type") == plugin_type), None)
                            if plugin is None:
                                definition = next(
                                    (entry for entry in defaults if entry.get("type") == plugin_type), None
                                )
                                if definition is None:
                                    raise GuideError(f"{identifier}: plugin is absent from this source revision.")
                                plugin = deepcopy(definition)
                                plugins.append(plugin)
                            if plugin_type == types[-1]:
                                ref = plugin.get("name") or plugin["type"]
                                for profile in config.get("schedulingProfiles", []):
                                    if identifier == "affinity" and profile.get("name") not in {"default", "prefill"}:
                                        continue
                                    refs = profile.setdefault("plugins", [])
                                    if not any(entry.get("pluginRef") == ref for entry in refs):
                                        refs.append({"pluginRef": ref})
                    else:
                        removed = {
                            entry.get("name") or entry.get("type")
                            for entry in plugins
                            if entry.get("type") == types[-1]
                        }
                        plugins[:] = [entry for entry in plugins if entry.get("type") != types[-1]]
                        for profile in config.get("schedulingProfiles", []):
                            profile["plugins"] = [
                                entry for entry in profile.get("plugins", []) if entry.get("pluginRef") not in removed
                            ]
                            if not profile["plugins"]:
                                raise GuideError("A routing profile must retain at least one scheduling policy.")
                doc["data"][name] = dump(configs)


PREDICTED_LATENCY_ROUTER = "guides/predicted-latency-routing/router/"


def effective_epp_config(parsed: list[dict]) -> dict | None:
    """The EndpointPickerConfig named by the router's --config-file argument."""
    for doc in parsed:
        if doc.get("kind") != "Deployment":
            continue
        for container in doc.get("spec", {}).get("template", {}).get("spec", {}).get("containers", []):
            args = [str(arg) for arg in container.get("args") or []]
            for index, arg in enumerate(args):
                value = arg.partition("=")[2] if arg.startswith("--config-file=") else None
                if value is None and arg == "--config-file" and index + 1 < len(args):
                    value = args[index + 1]
                if not value:
                    continue
                name = value.rsplit("/", 1)[-1]
                for config_map in parsed:
                    text = (config_map.get("data") or {}).get(name) if config_map.get("kind") == "ConfigMap" else None
                    for config in documents(text) if isinstance(text, str) else []:
                        if config.get("kind") == "EndpointPickerConfig":
                            return config
    return None


def verify_predicted_latency_mode(parsed: list[dict], body: dict) -> None:
    """Keep the selected latency mode and the router the final YAML starts with in agreement."""
    paths = [layer.get("path", "") for layer in (body.get("router") or {}).get("values", [])]
    slo = any(path == PREDICTED_LATENCY_ROUTER + "predicted-latency-slo.values.yaml" for path in paths)
    routing_only = any(path == PREDICTED_LATENCY_ROUTER + "predicted-latency.values.yaml" for path in paths)
    if not slo and not routing_only:
        return
    config = effective_epp_config(parsed)
    if config is None:
        raise GuideError("Predicted latency routing: the final YAML has no readable router plugin configuration.")
    plugins = config.get("plugins", [])
    types = {plugin.get("type") for plugin in plugins}
    streaming = any(
        plugin.get("type") == "predicted-latency-producer"
        and (plugin.get("parameters") or {}).get("streamingMode") is True
        for plugin in plugins
    )
    if slo and not ({"latency-slo-admitter", "slo-headroom-tier-filter"} <= types and streaming):
        raise GuideError(
            "SLO-aware predicted latency routing: the final YAML must keep latency-slo-admitter, "
            "slo-headroom-tier-filter and the streaming predictor."
        )
    if routing_only and "latency-slo-admitter" in types:
        raise GuideError("Routing-only predicted latency routing: the final YAML must not contain SLO admission.")


def engine_controls(parsed: list[dict], overrides: dict, intent: dict) -> None:
    for workload in workload_roles(parsed):
        for container in workload["pod"].get("containers", []):
            if container.get("name") != "modelserver":
                continue
            words = _invocation_tokens(container, workload["name"])
            switches = [
                (identifier, flag)
                for identifier, flag in (("prefix", "prefix-caching"), ("chunked", "chunked-prefill"))
                if identifier in overrides
            ]
            if switches:
                if not words or words[0].startswith("--"):
                    raise GuideError("Independent engine switches require a direct vLLM serve invocation.")
                container["command"], container["args"] = ["vllm", "serve"], words
                for identifier, flag in switches:
                    cleaned, skip = [], False
                    for index, value in enumerate(container["args"]):
                        if skip:
                            skip = False
                            continue
                        if re.match(rf"^--(?:no-)?enable-{flag}(?:=|$)", value):
                            skip = (
                                "=" not in value
                                and index + 1 < len(container["args"])
                                and (container["args"][index + 1] in {"true", "false"})
                            )
                        else:
                            cleaned.append(value)
                    container["args"] = cleaned
                    container["args"].append(f"--{'no-' if not overrides[identifier] else ''}enable-{flag}")
            controls = [
                (key, flag)
                for key, flag in (("contextLength", "max-model-len"), ("concurrency", "max-num-seqs"))
                if intent.get(key) not in (None, "")
            ]
            apply_runtime_overrides(
                container,
                [
                    {"kind": "argument", "name": flag, "value": str(positive_int(intent[key], key))}
                    for key, flag in controls
                ],
            )


def positive_int(value, name: str) -> int:
    if isinstance(value, bool) or not re.fullmatch(r"[1-9]\d*", str(value)):
        raise GuideError(f"{name} must be a positive integer.")
    return int(value)


def validate_engine_parameters(parsed: list[dict]) -> None:
    positive = {
        "tensor-parallel-size",
        "pipeline-parallel-size",
        "data-parallel-size",
        "prefill-context-parallel-size",
        "max-model-len",
        "max-num-seqs",
        "max-num-batched-tokens",
        "block-size",
    }
    for workload in workload_roles(parsed):
        for container in workload["pod"].get("containers", []):
            if container.get("name") != "modelserver":
                continue
            words = _invocation_tokens(container, workload["name"])
            seen = set()
            for index, word in enumerate(words):
                name, _, value = word.removeprefix("--").partition("=")
                if not word.startswith("--") or name not in positive | {"gpu-memory-utilization"}:
                    continue
                if name in seen:
                    raise GuideError(f"Duplicate --{name} parameters.")
                seen.add(name)
                value = value or (words[index + 1] if index + 1 < len(words) else "")
                if name in positive:
                    positive_int(value, name)
                elif not re.fullmatch(r"\d+(?:\.\d+)?", value) or not 0 < float(value) <= 1:
                    raise GuideError("gpu-memory-utilization must be greater than zero and at most one.")


def rendered_optimizations(parsed: list[dict], commit: str) -> dict:
    evidence = []
    mounted = set()
    for workload in workload_roles(parsed):
        for volume in workload["pod"].get("volumes", []):
            if volume.get("configMap", {}).get("name"):
                mounted.add(volume["configMap"]["name"])
        for container in workload["pod"].get("containers", []):
            if container.get("name") == "modelserver":
                fact = source_facts(
                    f"{workload['kind']}/{workload['name']}/{workload['role']}/modelserver", [container]
                )
                fact["role"] = workload["role"]
                evidence.append(fact)
    for doc in parsed:
        if doc.get("kind") == "ConfigMap" and doc.get("metadata", {}).get("name") in mounted:
            for name, text in doc.get("data", {}).items():
                if not re.search(r"\.ya?ml$|\.json$", name) or not isinstance(text, str):
                    continue
                try:
                    configs = documents(text)
                except GuideError:
                    continue
                for config in configs:
                    if config.get("kind") != "EndpointPickerConfig":
                        continue
                    refs = {
                        plugin.get("pluginRef")
                        for profile in config.get("schedulingProfiles", [])
                        for plugin in profile.get("plugins", [])
                    }
                    config["plugins"] = [
                        plugin
                        for plugin in config.get("plugins", [])
                        if (plugin.get("name") or plugin.get("type")) in refs
                    ]
                    evidence.append(source_facts(f"ConfigMap/{doc['metadata']['name']}/{name}", [config]))
    roles = sorted({fact["role"] for fact in evidence if "role" in fact})
    features = []
    for identifier, _ in DEFINITION["detectors"]:
        enabled = [fact["path"] for fact in evidence if identifier in fact["features"]]
        disabled = [fact["path"] for fact in evidence if identifier in fact["disabled"]]
        state = (
            "mixed"
            if enabled and disabled
            else "configured"
            if enabled
            else ("disabled" if disabled else "not-declared")
        )
        features.append(
            {
                "id": identifier,
                "state": state,
                "paths": enabled + disabled,
                "evidence": "rendered-manifest",
                "reason": "Explicit final YAML configuration; engine defaults and runtime are not verified.",
            }
        )
    features.append(
        {
            "id": "transfer",
            "state": "configured" if "prefill" in roles and "decode" in roles else "not-declared",
            "paths": [fact["path"] for fact in evidence if "role" in fact],
            "evidence": "rendered-manifest",
            "reason": "Separate Prefill/Decode roles are evaluated from the final YAML.",
        }
    )
    router_types = {plugin.get("type") for plugin in (effective_epp_config(parsed) or {}).get("plugins", [])}
    predicted = {"predicted-latency-producer", "latency-scorer"} <= router_types
    features.append(
        {
            "id": "latency",
            "state": "configured" if predicted else "not-declared",
            "paths": [],
            "evidence": "rendered-manifest",
            "reason": "The router the final YAML starts with scores endpoints by predicted latency.",
            "mode": ("slo-aware" if "latency-slo-admitter" in router_types else "routing-only") if predicted else None,
        }
    )
    return {
        "schemaVersion": DEFINITION["schemaVersion"],
        "commit": commit,
        "checksum": checksum(dump(parsed)),
        "features": features,
        "roles": roles,
        "evidence": evidence,
        "unresolved": [],
    }


def pod_demand(pod: dict) -> dict[str, float]:
    def resources(container):
        requests = container.get("resources", {}).get("requests", {})
        limits = container.get("resources", {}).get("limits", {})
        result = {}
        for key in requests.keys() | limits.keys():
            if resolve_by_resource(key):
                value = max(float(requests.get(key, 0)), float(limits.get(key, 0)))
                if not math.isfinite(value) or value < 0 or not value.is_integer():
                    raise GuideError("Accelerator requests must be nonnegative integers.")
                result[key] = value
        return result

    total = defaultdict(float)
    for container in pod.get("containers", []):
        for key, value in resources(container).items():
            total[key] += value
    restartable, init_peak = defaultdict(float), defaultdict(float)
    for container in pod.get("initContainers", []):
        current = resources(container)
        if container.get("restartPolicy") == "Always":
            for key, value in current.items():
                restartable[key] += value
                total[key] += value
        for key in current.keys() | restartable.keys():
            init_peak[key] = max(
                init_peak[key],
                current.get(key, 0) + restartable[key]
                if container.get("restartPolicy") != "Always"
                else restartable[key],
            )
    return {key: max(total[key], init_peak[key]) for key in total.keys() | init_peak.keys()}


def accelerator_demand(parsed: list[dict]) -> tuple[dict[str, float], list[str]]:
    total, warnings = defaultdict(float), []
    covered = set()
    scaling = {}
    for doc in parsed:
        if doc.get("kind") in {"ScaledObject", "HorizontalPodAutoscaler"}:
            spec = doc.get("spec", {})
            target = spec.get("scaleTargetRef", {})
            key = (target.get("kind", "Deployment"), target.get("name"))
            if key in scaling:
                raise GuideError("Multiple autoscalers target the same workload.")
            scaling[key] = positive_int(spec.get("maxReplicaCount", spec.get("maxReplicas", 100)), "autoscaler max")
    for workload in workload_roles(parsed):
        if not re.fullmatch(r"\d+", str(workload["replicas"])):
            raise GuideError("Replicas must be a nonnegative integer.")
        replicas = max(int(workload["replicas"]), scaling.get((workload["kind"], workload["name"]), 0))
        template = workload["spec"].get("leaderWorkerTemplate", {})
        size = positive_int(template.get("size", 1), "worker group size")
        copies = positive_int(workload["slices"], "slices") * replicas
        pods = [(workload["pod"], copies * (size - 1 if template.get("leaderTemplate") else size))]
        if template.get("leaderTemplate"):
            pods.append((template["leaderTemplate"].get("spec", {}), copies))
        for pod, count in pods:
            covered.add(id(pod))
            namespace = workload["document"].get("metadata", {}).get("namespace", "default")
            for claim in pod_claim_templates(parsed, pod, namespace):
                for request in claim["spec"]["spec"]["devices"]["requests"]:
                    exactly = request["exactly"]
                    profile = resolve_by_device_class(exactly.get("deviceClassName", ""))
                    if profile:
                        total[f"dra:{profile.id}"] += positive_int(exactly.get("count", 1), "DRA device count") * count
            for key, value in pod_demand(pod).items():
                total[key] += value * count

    def check_layout(value):
        if isinstance(value, dict):
            if (
                isinstance(value.get("containers"), list)
                and id(value) not in covered
                and (pod_demand(value) or value.get("resourceClaims"))
            ):
                raise GuideError("Device budget validation does not support this additional workload layout.")
            for child in value.values():
                check_layout(child)
        elif isinstance(value, list):
            for child in value:
                check_layout(child)

    check_layout(parsed)
    return dict(total), warnings


def bind_autoscaling_targets(parsed: list[dict], cluster_id: str | None) -> None:
    """Point Guide ScaledObjects at the rendered model-server workload and the cluster's Prometheus.

    Guide defaults name one accelerator's decode Deployment and the bundled monitoring Service;
    the composed workload name depends on the selected accelerator and model server.
    """
    scaled_objects = [doc for doc in parsed if doc.get("kind") == "ScaledObject"]
    if not scaled_objects:
        return
    workloads = [
        item
        for item in workload_roles(parsed)
        if item["kind"] in {"Deployment", "LeaderWorkerSet"}
        and any(container.get("name") == "modelserver" for container in item["pod"].get("containers", []))
    ]
    from llm_d_lens.monitoring.service_links import monitoring_service_reference

    prometheus = monitoring_service_reference(cluster_id, "prometheus")
    for doc in scaled_objects:
        spec = doc.setdefault("spec", {})
        target = spec.setdefault("scaleTargetRef", {})
        if not any(
            item["kind"] == target.get("kind", "Deployment") and item["name"] == target.get("name")
            for item in workloads
        ):
            candidates = [item for item in workloads if item["role"] == "decode"] or workloads
            if len(candidates) != 1:
                raise GuideError(
                    f"Automatic scaling needs exactly one model-server workload to target; found {len(candidates)}."
                )
            workload = candidates[0]
            target.update(
                {
                    "apiVersion": workload["document"].get("apiVersion", "apps/v1"),
                    "kind": workload["kind"],
                    "name": workload["name"],
                }
            )
        if prometheus:
            host = f"{prometheus['service']}.{prometheus['namespace']}.svc.cluster.local"
            address = f"http://{host}:{prometheus['port'] or 9090}"
            for trigger in spec.get("triggers") or []:
                if isinstance(trigger, dict) and trigger.get("type") == "prometheus":
                    trigger.setdefault("metadata", {})["serverAddress"] = address


def fit_autoscalers(parsed: list[dict], available: Mapping[str, float] | None, budget: int | None) -> list[str]:
    """Lower each ScaledObject's maxReplicaCount until peak demand fits free devices and the budget.

    The deployment itself only needs the minimum replica count; the maximum is scale-out headroom,
    so it is sized to what the cluster can actually schedule instead of the Guide's fixed ceiling.
    """
    warnings = []

    def fits(demand: Mapping[str, float]) -> bool:
        if budget is not None and sum(demand.values()) > budget:
            return False
        return available is None or all(count <= available.get(key, 0) for key, count in demand.items())

    for doc in parsed:
        if doc.get("kind") != "ScaledObject":
            continue
        spec = doc.setdefault("spec", {})
        if fits(accelerator_demand(parsed)[0]):
            continue
        original = positive_int(spec.get("maxReplicaCount", 100), "autoscaler max")
        floor = max(1, int(spec.get("minReplicaCount") or 0))
        target = spec.get("scaleTargetRef") or {}
        targets = [
            workload["spec"]
            for workload in workload_roles(parsed)
            if workload["kind"] == target.get("kind", "Deployment")
            and workload["name"] == target.get("name")
            and re.fullmatch(r"\d+", str(workload["replicas"]))
        ]
        maximum = original
        while maximum > floor:
            maximum -= 1
            spec["maxReplicaCount"] = maximum
            for workload_spec in targets:
                workload_spec["replicas"] = min(int(workload_spec.get("replicas", 1)), maximum)
            if fits(accelerator_demand(parsed)[0]):
                break
        if maximum == original:
            continue
        reason = "currently available devices" if available is not None else f"the device budget of {budget}"
        warnings.append(
            f"Automatic scaling for {target.get('kind', 'Deployment')}/{target.get('name')}: maximum replicas "
            f"lowered from {original} to {maximum} to fit {reason}."
        )
    return warnings


def resource_references(parsed: list[dict]) -> list[dict]:
    external = {}
    workloads = workload_roles(parsed)
    for workload in list(workloads):
        leader = workload["spec"].get("leaderWorkerTemplate", {}).get("leaderTemplate")
        if leader:
            workloads.append(
                {**workload, "pod": leader.get("spec", {}), "pod_labels": leader.get("metadata", {}).get("labels", {})}
            )

    def require(kind, name, namespace):
        if not name or any(
            doc.get("kind") == kind
            and doc.get("metadata", {}).get("name") == name
            and doc["metadata"].get("namespace", namespace) == namespace
            for doc in parsed
        ):
            return
        external[(kind, namespace, name)] = {"kind": kind, "name": name, "namespace": namespace}

    for workload in workloads:
        namespace = workload["document"]["metadata"]["namespace"]
        pod = workload["pod"]
        for claim in pod_claim_templates(parsed, pod, namespace):
            for request in claim["spec"]["spec"]["devices"]["requests"]:
                require("DeviceClass", request["exactly"].get("deviceClassName"), None)
        if pod.get("serviceAccountName") != "default":
            require("ServiceAccount", pod.get("serviceAccountName"), namespace)
        for volume in pod.get("volumes", []):
            for key, kind, name in (
                ("secret", "Secret", "secretName"),
                ("configMap", "ConfigMap", "name"),
                ("persistentVolumeClaim", "PersistentVolumeClaim", "claimName"),
            ):
                ref = volume.get(key, {})
                if not ref.get("optional"):
                    require(kind, ref.get(name), namespace)
        for container in [*pod.get("containers", []), *pod.get("initContainers", [])]:
            for env in container.get("env", []):
                for key, kind in (("secretKeyRef", "Secret"), ("configMapKeyRef", "ConfigMap")):
                    ref = env.get("valueFrom", {}).get(key, {})
                    if not ref.get("optional"):
                        require(kind, ref.get("name"), namespace)
            for env in container.get("envFrom", []):
                for key, kind in (("secretRef", "Secret"), ("configMapRef", "ConfigMap")):
                    ref = env.get(key, {})
                    if not ref.get("optional"):
                        require(kind, ref.get("name"), namespace)
    for doc in parsed:
        namespace = doc["metadata"].get("namespace", "default")
        spec = doc.get("spec", {})
        if doc["kind"] == "HTTPRoute":
            for ref in spec.get("parentRefs", []):
                require(ref.get("kind", "Gateway"), ref.get("name"), ref.get("namespace", namespace))
            for rule in spec.get("rules", []):
                for ref in rule.get("backendRefs", []):
                    require(ref.get("kind", "Service"), ref.get("name"), ref.get("namespace", namespace))
        elif doc["kind"] == "InferencePool":
            selector = spec.get("selector", {})
            selector = selector.get("matchLabels", selector)
            if not selector or not any(
                workload["document"]["metadata"].get("namespace") == namespace
                and all(workload["pod_labels"].get(key) == value for key, value in selector.items())
                for workload in workloads
            ):
                raise GuideError(f"InferencePool/{doc['metadata']['name']} selects no generated workload.")
            endpoint = spec.get("endpointPickerRef", {})
            require(endpoint.get("kind", "Service"), endpoint.get("name"), namespace)
        elif doc["kind"] in {"ScaledObject", "HorizontalPodAutoscaler"}:
            target = spec.get("scaleTargetRef", {})
            require(target.get("kind", "Deployment"), target.get("name"), namespace)
    return list(external.values())


def _all_dra_claims_verified(
    parsed: list[dict],
    device_class_to_profile: Mapping[str, str],
    dra_profiles: set[str],
) -> bool:
    """Return True when every DRA claim request across workload pods maps to a verified profile."""
    for workload in workload_roles(parsed):
        namespace = workload["document"].get("metadata", {}).get("namespace", "default")
        pods = [workload["pod"]]
        leader = workload["spec"].get("leaderWorkerTemplate", {}).get("leaderTemplate")
        if leader:
            pods.append(leader.get("spec", {}))
        for pod in pods:
            for claim in pod_claim_templates(parsed, pod, namespace):
                for request in claim["spec"]["spec"]["devices"]["requests"]:
                    dc_name = request["exactly"].get("deviceClassName", "")
                    if device_class_to_profile.get(dc_name) not in dra_profiles:
                        return False
    return True


def _composition_workload_pods(parsed: list[dict]) -> list[tuple[dict, dict]]:
    """Return ``(document, pod_spec)`` pairs for all workload pod specs in ``parsed``."""
    pods: list[tuple[dict, dict]] = []
    for document in parsed:
        if not isinstance(document, dict):
            continue
        kind = document.get("kind")
        spec = document.get("spec")
        if not isinstance(spec, dict):
            continue
        if kind in {"Deployment", "StatefulSet"}:
            pod = (spec.get("template") or {}).get("spec")
            if isinstance(pod, dict):
                pods.append((document, pod))
        elif kind == "LeaderWorkerSet":
            template = spec.get("leaderWorkerTemplate")
            if isinstance(template, dict):
                for key in ("workerTemplate", "leaderTemplate"):
                    pod = (template.get(key) or {}).get("spec")
                    if isinstance(pod, dict):
                        pods.append((document, pod))
        elif kind == "DisaggregatedSet":
            for role in spec.get("roles") or []:
                if not isinstance(role, dict):
                    continue
                template = (role.get("spec") or {}).get("leaderWorkerTemplate")
                if isinstance(template, dict):
                    for key in ("workerTemplate", "leaderTemplate"):
                        pod = (template.get(key) or {}).get("spec")
                        if isinstance(pod, dict):
                            pods.append((document, pod))
    return pods


def _prefer_non_control_plane_healthy_nodes(nodes: list[Mapping[str, Any]]) -> list[Mapping[str, Any]]:
    healthy: list[Mapping[str, Any]] = []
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


def _apply_cluster_static_tolerations(parsed: list[dict], node_items: Sequence[Mapping[str, Any]]) -> None:
    """Merge common static non-condition tolerations from matching healthy cluster nodes."""
    if not node_items:
        return
    for document, pod in _composition_workload_pods(parsed):
        candidates = [node for node in node_items if isinstance(node, Mapping)]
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

        req_resources = {
            str(key)
            for container in [*(pod.get("containers") or []), *(pod.get("initContainers") or [])]
            if isinstance(container, Mapping)
            for group in ("limits", "requests")
            for key, value in ((container.get("resources") or {}).get(group) or {}).items()
            if resolve_by_resource(key) and quantity_number(value) > 0
        }
        if req_resources:
            candidates = [
                n
                for n in candidates
                if all(
                    quantity_number(((n.get("status") or {}).get("allocatable") or {}).get(key)) > 0
                    for key in req_resources
                )
            ]
        elif pod.get("resourceClaims"):
            namespace = (document.get("metadata") or {}).get("namespace", "default")
            dra_profiles = {
                profile.id: profile
                for claim in pod_claim_templates(parsed, pod, namespace)
                for req in ((claim.get("spec") or {}).get("spec") or {}).get("devices", {}).get("requests", [])
                if (dc_name := (req.get("exactly") or {}).get("deviceClassName"))
                and (profile := resolve_by_device_class(dc_name)) is not None
            }
            if dra_profiles:
                labeled = [
                    n
                    for n in candidates
                    if any(
                        profile.node_label_selector
                        and all(
                            ((n.get("metadata") or {}).get("labels") or {}).get(k) == v
                            for k, v in profile.node_label_selector.items()
                        )
                        for profile in dra_profiles.values()
                    )
                ]
                if labeled:
                    candidates = labeled

        candidates = _prefer_non_control_plane_healthy_nodes(candidates)
        auto_tolerations = common_cluster_static_tolerations(candidates, include_control_plane_baseline=False)
        if not auto_tolerations:
            continue
        raw_existing = pod.get("tolerations")
        existing = raw_existing if isinstance(raw_existing, list) else []
        baseline_existing = merge_tolerations(existing)
        merged = merge_tolerations(existing, auto_tolerations)
        if len(merged) > len(baseline_existing):
            pod["tolerations"] = merged


async def check_target(
    request,
    body: dict,
    parsed: list[dict],
    *,
    prefetched_nodes: Any | None = None,
) -> dict:
    intent = body.get("deploymentIntent") or {}
    budget = intent.get("maxDevices")
    limit = positive_int(budget, "Device budget") if budget not in (None, "") else None
    autoscaling_warnings = fit_autoscalers(parsed, None, limit) if limit is not None else []
    demand, warnings = accelerator_demand(parsed)
    warnings.extend(autoscaling_warnings)
    if limit is not None and sum(demand.values()) > limit:
        raise GuideError(f"Deployment requires {sum(demand.values()):g} devices, above the budget of {limit}.")
    session_id = body.get("clusterSessionId")
    if not session_id:
        raise GuideError("An authorized cluster session is required for resource checks.")
    session = await validate_planning_session(request, session_id)
    if session.server_id != body["clusterId"]:
        raise GuideError("Cluster and session do not match.", 409)
    from .slice_capacity import (
        ClusterInventoryForbiddenError,
        is_forbidden_result,
        is_unauthorized_result,
        prometheus_inventory_nodes_and_pods,
    )

    forbidden_device_classes: list[str] = []
    for ref in resource_references(parsed):
        args = ["get", ref["kind"], ref["name"]]
        if ref["namespace"] is not None:
            args.extend(["-n", ref["namespace"]])
        result = await run_kubectl(
            [*args, "-o", "name"],
            timeout=15,
            cluster_id=session_id,
        )
        if not result.ok:
            if is_unauthorized_result(result):
                raise GuideError("Cluster kubeconfig is unauthorized (401).", 401)
            location = f" in {ref['namespace']}" if ref["namespace"] is not None else ""
            if is_forbidden_result(result):
                if ref["kind"] == "DeviceClass" and ref["namespace"] is None:
                    forbidden_device_classes.append(ref["name"])
                else:
                    warnings.append(f"Could not verify external {ref['kind']}/{ref['name']}{location} (403 Forbidden).")
                continue
            raise GuideError(f"Required {ref['kind']}/{ref['name']} is unavailable{location}.")
    available = defaultdict(float)
    nodes = (
        prefetched_nodes
        if prefetched_nodes is not None
        else await run_kubectl(["get", "nodes", "-o", "json"], timeout=20, cluster_id=session_id)
    )
    pods = await run_kubectl(["get", "pods", "--all-namespaces", "-o", "json"], timeout=20, cluster_id=session_id)
    for response in (nodes, pods):
        if not response.ok and is_unauthorized_result(response):
            raise GuideError("Cluster kubeconfig is unauthorized (401).", 401)
    inventory_source = "kubernetes"
    failing = [response for response in (nodes, pods) if not response.ok]
    if failing:
        if all(is_forbidden_result(response) for response in failing):
            try:
                node_items, pod_items = await prometheus_inventory_nodes_and_pods(session.server_id)
                inventory_source = "prometheus"
            except ClusterInventoryForbiddenError:
                inventory_source = "unavailable"
                node_items, pod_items = [], []
        else:
            raise GuideError("Could not verify current cluster device availability.", 502)
    else:
        node_items = json.loads(nodes.stdout).get("items", [])
        pod_items = json.loads(pods.stdout).get("items", [])
    if inventory_source == "kubernetes" and node_items:
        schedulability_report = evaluate_cluster_schedulability(node_items)
        if not schedulability_report.has_schedulable_node:
            raise GuideError(schedulability_report.summary)
    unmodeled: list[str] = []
    constrained = any(
        workload["kind"] == "DisaggregatedSet"
        or workload["pod"].get("nodeSelector")
        or workload["pod"].get("nodeName")
        or workload["pod"].get("affinity", {}).get("nodeAffinity")
        for workload in workload_roles(parsed)
    )
    inline_storage = _has_inline_storage(parsed)
    target_namespace, planned_namespace_labels = _source_namespace_security_context(body, parsed)
    actual_namespace_labels, namespace_labels_unreadable = (
        await _source_namespace_security_labels(target_namespace, session_id) if inline_storage else ({}, False)
    )
    security_args = {
        "namespace": target_namespace,
        "namespace_labels": actual_namespace_labels,
        "planned_namespace_labels": planned_namespace_labels,
        "namespace_labels_unreadable": namespace_labels_unreadable,
    }
    security = None
    if constrained:
        from .placement_preflight import placement_preflight

        placement = placement_preflight(
            parsed,
            node_items,
            pod_items,
            complete=inventory_source != "unavailable",
            inventory_source=inventory_source,
            **security_args,
        )
        if placement["status"] == "fail":
            raise GuideError(
                "Placement validation failed: " + "; ".join(item["message"] for item in placement["errors"])
            )
        for item in placement.get("warnings") or []:
            message = item.get("message") if isinstance(item, dict) else str(item)
            if message:
                warnings.append(str(message))
        unmodeled.extend(placement.get("unmodeled") or [])
        if inventory_source == "unavailable" and inline_storage:
            from .placement_preflight import pod_security_preflight

            security = pod_security_preflight(parsed, **security_args)
    elif inline_storage:
        from .placement_preflight import pod_security_preflight

        security = pod_security_preflight(parsed, **security_args)
    if security is not None:
        if security["errors"]:
            raise GuideError(
                "Placement validation failed: " + "; ".join(item["message"] for item in security["errors"])
            )
        for item in security["warnings"]:
            message = item.get("message") if isinstance(item, dict) else str(item)
            if message:
                warnings.append(str(message))
    if inventory_source == "prometheus" and not any("prometheus" in note.lower() for note in unmodeled):
        unmodeled.append("Node capacity derived from Prometheus metrics (cluster-wide Kubernetes read restricted).")
    elif inventory_source == "unavailable":
        warnings.append(
            "Cluster-wide node and device availability could not be verified because Kubernetes node/pod "
            "listing is restricted (403) and Prometheus metrics are unavailable; scheduling capacity will "
            "be enforced by Kubernetes at deploy time."
        )
        unmodeled.append(
            "Cluster-wide device availability unverified "
            "(Kubernetes node/pod listing restricted and Prometheus unavailable)."
        )
    for node in node_items:
        if node.get("spec", {}).get("unschedulable") or not any(
            condition.get("type") == "Ready" and condition.get("status") == "True"
            for condition in node.get("status", {}).get("conditions", [])
        ):
            continue
        for key, value in node.get("status", {}).get("allocatable", {}).items():
            if resolve_by_resource(key):
                available[key] += float(value)
    for pod in pod_items:
        if pod.get("status", {}).get("phase") not in {"Succeeded", "Failed"}:
            for key, value in pod_demand(pod.get("spec", {})).items():
                available[key] -= value
    dra_profiles = {key.removeprefix("dra:") for key in demand if key.startswith("dra:")}
    overview: dict | None = None
    if (dra_profiles and inventory_source != "unavailable") or forbidden_device_classes:
        from llm_d_lens.cluster import registry
        from llm_d_lens.cluster.service import build_overview

        if dra_profiles and inventory_source != "unavailable":
            overview = await build_overview(registry.require_cluster(session.server_id))
        else:
            try:
                overview = await build_overview(registry.require_cluster(session.server_id))
            except Exception:
                logger.warning("Failed to fetch cluster overview for DeviceClass verification", exc_info=True)
                overview = None
    hardware = (overview or {}).get("hardware") or {}
    detected = {item["id"] for item in hardware.get("accelerators", []) if (item.get("gpuCount") or 0) > 0}
    dra_verified = False
    if dra_profiles and inventory_source != "unavailable":
        if len(dra_profiles) != 1 or detected != dra_profiles:
            raise GuideError("DRA availability requires an unambiguous matching cluster hardware profile.")
        profile_id = next(iter(dra_profiles))
        free = hardware.get("usableGpuCount")
        if isinstance(free, bool) or not isinstance(free, int) or free < 0:
            raise GuideError("Cluster inventory did not establish usable DRA device capacity.")
        shared = sum(
            value for key, value in demand.items() if (owner := resolve_by_resource(key)) and owner.id == profile_id
        )
        available[f"dra:{profile_id}"] = max(0, free - shared)
        dra_verified = True
    device_class_to_profile = (
        {device_class: profile.id for profile in all_profiles() for device_class in profile.device_classes}
        if dra_verified or forbidden_device_classes
        else {}
    )
    if forbidden_device_classes:
        for dc_name in forbidden_device_classes:
            profile_id = device_class_to_profile.get(dc_name)
            if profile_id and profile_id in detected:
                continue
            warnings.append(f"Could not verify external DeviceClass/{dc_name} (403 Forbidden).")
    if dra_verified and _all_dra_claims_verified(parsed, device_class_to_profile, dra_profiles):
        unmodeled = [item for item in unmodeled if item != "DRA allocation"]
    elif dra_profiles:
        unmodeled.append("DRA allocation")
    unmodeled = list(dict.fromkeys(unmodeled))
    if inventory_source != "unavailable":
        if autoscaling_warnings := fit_autoscalers(parsed, available, limit):
            warnings.extend(autoscaling_warnings)
            demand, _ = accelerator_demand(parsed)
        for key, count in demand.items():
            if count > available[key]:
                raise GuideError(f"{key}: requires {count:g}; only {max(0, available[key]):g} currently available.")
    return {
        "demand": demand,
        "available": None if inventory_source == "unavailable" else dict(available),
        "warnings": warnings,
        "unmodeled": unmodeled,
        "level": "unverified" if inventory_source == "unavailable" else "device-count",
    }


async def render_router(catalog: dict, body: dict) -> list[dict]:
    from .data_plane import router_data_plane_args

    router = body.get("router") or {}
    if not router.get("values"):
        return []
    if router.get("mode") not in {"standalone", "gateway"} or not re.fullmatch(
        r"[a-z0-9][a-z0-9.-]{0,52}", router.get("release", "")
    ):
        raise GuideError("Configure a valid router mode and release.")
    with scratch_directory() as temporary:
        directory = Path(temporary)
        chart = f"oci://ghcr.io/llm-d/charts/llm-d-router-{router['mode']}"
        archive = await chart_archive(chart, router.get("version"))
        args = ["helm", "template", router["release"], str(archive), "--include-crds", "--namespace", body["namespace"]]
        parsed_value_docs: list[dict] = []
        for index, layer in enumerate(router["values"]):
            asset = next(
                (item for item in catalog["assets"] if item["path"] == layer.get("path") and item["kind"] == "values"),
                None,
            )
            if not asset:
                raise GuideError("Unknown router values source.")
            content = layer.get("content", asset["content"])
            values = documents(content)
            if len(values) > 1:
                raise GuideError("Router values must be one YAML mapping.")
            parsed_value_docs.extend(doc for doc in values if isinstance(doc, dict))
            overrides = (body.get("guideSelection") or {}).get("capabilities") or {}
            if "tracing" in overrides:
                value = values[0] if values else {}
                value.setdefault("router", {}).setdefault("tracing", {})["enabled"] = overrides["tracing"]
                content = dump([value])
            file = directory / f"values-{index}.yaml"
            file.write_text(content, encoding="utf-8")
            args.extend(["-f", str(file)])
        if _is_llm_d_router_chart(chart) and not _explicitly_sets_secure_serving(
            parsed_value_docs, router.get("set") or []
        ):
            args.extend(["-f", str(PLAINTEXT_EPP_VALUES_PATH)])
        for value in router.get("set") or []:
            if not isinstance(value, str) or "=" not in value:
                raise GuideError("Invalid router override.")
            args.extend(["--set", value])
        # Keep the independent proxy and EPP on the same protocol from the first
        # render. Publication must not later flip only the EPP's transport.
        args.extend(
            router_data_plane_args(
                {
                    "data_plane": "standalone_router" if router["mode"] == "standalone" else "shared_gateway",
                    "provenance": {"cluster_server_id": body.get("clusterId")},
                }
            )
        )
        rendered_docs = documents(await command(args))
        from llm_d_lens.deploy.capabilities import deployment_rbac_labels

        labels = deployment_rbac_labels(body["namespace"])
        for doc in rendered_docs:
            if doc.get("kind") not in {"Role", "RoleBinding", "ServiceAccount"}:
                continue
            metadata = doc.get("metadata")
            if not isinstance(metadata, dict):
                continue
            metadata["labels"] = {
                **(metadata.get("labels") if isinstance(metadata.get("labels"), dict) else {}),
                **labels,
            }
        _reconcile_envoy_ext_proc_transport(rendered_docs)
        return rendered_docs


async def resolve_slice_layout(request, body: dict, parsed: list[dict]) -> dict | None:
    """Apply explicit slice settings and fill omitted ones from the cluster's free topology domains."""
    from .slice_placement import (
        apply_layout,
        disaggregated_sets,
        node_inventory,
        pod_placement_conflict,
        recommend_layout,
        validate_policy,
        validate_slices,
    )

    runtime = body.get("runtimeConfiguration") or {}
    sets = disaggregated_sets(parsed)
    if not sets:
        if (
            runtime.get("slices") not in (None, 1)
            or (runtime.get("placementPolicy") or {}).get("type", "None") != "None"
        ):
            raise GuideError("Slices and slice placement apply only to P/D DisaggregatedSet roles.")
        return None
    if len(sets) != 1:
        raise GuideError("Slice sizing supports one DisaggregatedSet per deployment.")
    slices = validate_slices(runtime["slices"]) if runtime.get("slices") is not None else None
    policy = validate_policy(runtime["placementPolicy"]) if runtime.get("placementPolicy") is not None else None
    pod_placement = runtime.get("podPlacement")
    if pod_placement not in {None, "none", "prefer-same-node", "same-node", "balanced", "spread"}:
        raise GuideError("Unsupported Pod placement.")
    current = validate_slices(sets[0].get("spec", {}).get("slices") or 1)
    if slices is None and not runtime:
        slices = current
    roles = defaultdict(int)
    for workload in workload_roles(parsed):
        if workload["kind"] == "DisaggregatedSet":
            roles[workload["role"]] += positive_int(workload["replicas"], f"{workload['role']} replicas")
    session_id = body.get("clusterSessionId")
    if not session_id:
        raise GuideError("An authorized cluster session is required for slice placement.")
    session = await validate_planning_session(request, session_id)
    if session.server_id != body["clusterId"]:
        raise GuideError("Cluster and session do not match.", 409)
    nodes = await node_inventory(session_id)
    demand = sum(accelerator_demand(parsed)[0].values()) / current
    objective = (body.get("deploymentIntent") or {}).get("objective", "balanced")
    recommended = recommend_layout(
        nodes,
        prefill_replicas=roles["prefill"],
        decode_replicas=roles["decode"],
        slice_devices=demand,
        objective=objective,
        slices=slices,
        pod_placement=pod_placement,
    )
    layout = {
        "slices": slices or recommended["slices"],
        "placementPolicy": policy or recommended["placementPolicy"],
    }
    conflict = pod_placement_conflict(pod_placement, layout["slices"], layout["placementPolicy"])
    if conflict:
        raise GuideError(conflict)
    split = 1 if slices is not None else layout["slices"]
    warnings = []
    topology = layout["placementPolicy"].get("topology")
    if topology:
        if not any(topology in node["labels"] for node in nodes):
            raise GuideError(f"No ready node carries the slice topology label {topology}.")
        if policy and recommended["placementPolicy"] != policy:
            warnings.append(
                f"Slice placement {policy['type']} on {topology} differs from the recommendation; "
                "hard co-location may leave Pods Pending if no domain fits a whole slice."
            )
    applied_layout = {**layout, "eligibleDomains": recommended.get("eligibleDomains", [])} if policy is None else layout
    apply_layout(parsed, applied_layout, split=split)
    return {
        **layout,
        "prefillReplicas": roles["prefill"] // split,
        "replicas": roles["decode"] // split,
        "explicit": {"slices": runtime.get("slices") is not None, "placementPolicy": policy is not None},
        "recommended": recommended,
        "warnings": warnings,
    }


def apply_reviewed_placement(parsed: list[dict], runtime: dict, placement: dict | None = None) -> list[dict]:
    from .providers.target_node import apply_placement, configured_target_node, pin_manifest_to_node

    content = dump(parsed)
    if placement is None and runtime.get("podPlacement") is not None:
        placement = {"replicas": runtime["podPlacement"]}
        if runtime.get("nodeLabel"):
            placement["nodeLabel"] = runtime["nodeLabel"]
    if placement is not None:
        content, _ = apply_placement(content, placement)
    target = configured_target_node()
    if target:
        content, _ = pin_manifest_to_node(content, target)
    return documents(content)


def validate_autoscaling_request(units: list[dict], catalog: dict, body: dict) -> None:
    """Reject workload-autoscaling Guides for production composition unless explicitly enabled.

    Only ``workload-autoscaling/keda-epp`` with the ``inflight`` signal is supported today; the
    other KEDA signals and the WVA/slo-aware/multi-inference-pool/kueue-rebalancing Guides
    require Flow Control or an existing pool and are not yet validated end-to-end.
    """
    requested_guides = {
        asset["guide"]
        for selection in units
        if (asset := next((item for item in catalog["assets"] if item["path"] == selection.get("path")), None))
    }
    requested_autoscaling_guides = {guide for guide in requested_guides if guide.startswith(AUTOSCALING_GUIDE_PREFIX)}
    if not requested_autoscaling_guides:
        if body.get("autoscalingEnabled") is True:
            raise GuideError(
                f"Automatic scaling is enabled, so {SUPPORTED_AUTOSCALING_GUIDE} must be included in the composition."
            )
        return
    if body.get("autoscalingEnabled") is not True:
        raise GuideError(
            "Automatic scaling is disabled for this deployment; enable it explicitly before including a "
            "workload-autoscaling Guide."
        )
    plan_guides = set((body.get("sourcePlan") or {}).get("guides") or [])
    capabilities = (body.get("guideSelection") or {}).get("capabilities") or {}
    if "pd-disaggregation" in requested_guides | plan_guides or capabilities.get("transfer") is True:
        raise GuideError("Automatic scaling cannot be combined with Prefill / Decode separation (pd-disaggregation).")
    unsupported = requested_autoscaling_guides - {SUPPORTED_AUTOSCALING_GUIDE}
    if unsupported:
        raise GuideError(
            f"Only {SUPPORTED_AUTOSCALING_GUIDE} with the in-flight signal is supported for production "
            f"autoscaling today; remove {', '.join(sorted(unsupported))}."
        )
    signal = ((body.get("variables") or {}).get(SUPPORTED_AUTOSCALING_GUIDE) or {}).get(
        "SIGNAL", SUPPORTED_AUTOSCALING_SIGNAL
    )
    if signal != SUPPORTED_AUTOSCALING_SIGNAL:
        raise GuideError("Only the in-flight scaling signal is supported for production autoscaling today.")
    if any(
        str(layer.get("path", "")).startswith(PREDICTED_LATENCY_ROUTER)
        for layer in (body.get("router") or {}).get("values") or []
    ):
        raise GuideError(
            "Automatic scaling requires the baseline in-flight load producer and cannot be combined with "
            "predicted latency routing."
        )


async def compose(request, body: dict, shared: dict | None = None) -> dict:
    if not isinstance(body.get("clusterId"), str) or not body["clusterId"]:
        raise GuideError("Select a target cluster.")
    compose_documents([], body.get("namespace"))
    for field in ("sourcePlan", "guideSelection", "deploymentIntent", "variables", "router"):
        if body.get(field) is not None and not isinstance(body[field], dict):
            raise GuideError(f"{field} must be a mapping.")
    if not re.fullmatch(r"[a-f0-9]{40}", body.get("commit", "")):
        raise GuideError("Pin the catalog commit before generating.")
    try:
        explicit_image = validate_container_image_ref(body.get("runtimeImage"), field="runtimeImage")
    except ValueError as error:
        raise GuideError(str(error)) from error
    explicit_override = bool(body.get("runtimeImageOverride")) and bool(explicit_image)
    started = last = time.perf_counter()
    timings: dict[str, float] = {}

    def lap(stage: str) -> None:
        nonlocal last
        now = time.perf_counter()
        timings[stage] = round(timings.get(stage, 0) + now - last, 2)
        last = now

    root, catalog = await shared_result(
        shared,
        ("inventory", body["clusterId"], body.get("clusterSessionId"), body["commit"]),
        lambda: authorized_inventory(request, body),
    )
    binding = await shared_result(shared, binding_key(body), lambda: model_binding(request, body))
    lap("inputs")
    units = body.get("units")
    if not isinstance(units, list) or not 1 <= len(units) <= 60 or any(not isinstance(unit, dict) for unit in units):
        raise GuideError("Select between 1 and 60 source components.")
    intent = body.get("deploymentIntent") or {}
    if intent.get("scenario", "chat") not in {"chat", "agent", "batch", "multimodal"} or intent.get(
        "objective", "balanced"
    ) not in {"balanced", "latency", "throughput", "cost", "reliability"}:
        raise GuideError("Select a supported workload scenario and objective.")
    for key in ("contextLength", "concurrency", "maxDevices"):
        if intent.get(key) not in (None, ""):
            positive_int(intent[key], key)
    groups, provenance = [], []
    plan = body.get("sourcePlan") or {}
    if plan.get("workloadPatches") or plan.get("existingModelIntegration") or plan.get("existingPoolIntegration"):
        raise GuideError("Existing-workload mutations require a separate operational workflow.")
    cluster_vllm_image = resolve_cluster_vllm_image(body["clusterId"])
    # Sources like pd-disaggregation base leave REPLACE_MODEL_SERVER_IMAGE for the caller to fill.
    effective_unit_image = (
        explicit_image
        or cluster_vllm_image
        or runtime_image(accelerator=(body.get("guideSelection") or {}).get("accelerator"))
        or None
    )
    validate_autoscaling_request(units, catalog, body)
    for selection in units:
        asset = next((item for item in catalog["assets"] if item["path"] == selection.get("path")), None)
        if not asset:
            raise GuideError("Unknown source component.")
        selected = {
            **selection,
            "namespace": body["namespace"],
            "runtimeImage": effective_unit_image,
            "variables": (body.get("variables") or {}).get(asset["guide"], selection.get("variables")),
        }
        rendered = await render_unit(root, catalog, selected)
        replacements = [item for item in plan.get("replacements", []) if selection["path"] in item.get("paths", [])]

        def replace(text, replacements=replacements):
            for replacement in replacements:
                if not isinstance(replacement.get("from"), str) or not replacement["from"]:
                    raise GuideError("Invalid source substitution.")
                text = text.replace(replacement["from"], str(replacement.get("to", "")))
            return text

        groups.append(transform(rendered["documents"], replace))
        provenance.append({"path": selection["path"], "checksum": checksum(rendered["content"])})
    lap("units")
    groups.append(await render_router(catalog, body))
    for layer in (body.get("router") or {}).get("values", []):
        path = layer.get("path", "")
        if path.startswith("guides/predicted-latency-routing/router/"):
            asset = next(item for item in catalog["assets"] if item["path"] == path)
            provenance.append({"path": path, "checksum": asset["checksum"]})
    groups.append(plan.get("documents") or [])
    lap("router")

    def namespace_value(text):
        for name in plan.get("sourceNamespaces") or []:
            text = body["namespace"] if text == name else text.replace(f".{name}.svc", f".{body['namespace']}.svc")
        return text

    parsed = compose_documents(transform(groups, namespace_value), body["namespace"])
    if not any(doc["kind"] == "Namespace" and doc["metadata"]["name"] == body["namespace"] for doc in parsed):
        parsed.insert(0, {"apiVersion": "v1", "kind": "Namespace", "metadata": {"name": body["namespace"]}})
    for doc in parsed:
        if doc["kind"] == "Namespace" and doc["metadata"]["name"] == body["namespace"]:
            labels = plan.get("namespaceLabels") or {}
            if any(not isinstance(key, str) or not isinstance(value, str) for key, value in labels.items()):
                raise GuideError("Namespace labels must be string pairs.")
            doc["metadata"]["labels"] = {**doc["metadata"].get("labels", {}), **labels}
    overrides = (body.get("guideSelection") or {}).get("capabilities") or {}
    if any(type(value) is not bool for value in overrides.values()):
        raise GuideError("Optimization overrides must be booleans.")
    router_controls(parsed, catalog, overrides)
    engine_controls(parsed, overrides, intent)
    from llm_d_lens.configuration.guide_composition import (
        compose_precise_routing,
        has_precise_router_policy,
        reconcile_precise_routing,
    )

    if overrides.get("index") is True and not has_precise_router_policy(parsed):
        if any(
            str(layer.get("path", "")).startswith(PREDICTED_LATENCY_ROUTER)
            for layer in (body.get("router") or {}).get("values", [])
        ):
            raise GuideError("Precise prefix-cache routing cannot be added to predicted latency routing.")
        if overrides.get("prefix") is False:
            raise GuideError("Enable prefix caching before enabling precise prefix-cache routing.")
        if overrides.get("affinity") is False:
            raise GuideError("Enable prefix-cache affinity before enabling precise prefix-cache routing.")
        variant = (body.get("guideSelection") or {}).get("accelerator")
        precise_candidates = [
            asset
            for asset in catalog["assets"]
            if asset["kind"] == "kustomize"
            and asset["guide"] == "precise-prefix-cache-routing"
            and f"/{variant}/" in asset["path"]
            and re.search(r"/vllm(?:/base)?$", asset["path"])
        ]
        precise_donor = next(
            (item for item in precise_candidates if item["path"].endswith(("/vllm/base", f"/{variant}/vllm"))),
            precise_candidates[0] if precise_candidates else None,
        )
        router_candidates = [
            asset
            for asset in catalog["assets"]
            if asset["kind"] == "values" and asset["guide"] == "precise-prefix-cache-routing"
        ]
        router_donor = next(
            (item for item in router_candidates if item["path"].endswith("/precise-prefix-cache-routing.values.yaml")),
            router_candidates[0] if router_candidates else None,
        )
        if precise_donor is None or router_donor is None:
            raise GuideError("The pinned source has no precise prefix-cache routing adapter for this accelerator.")
        rendered_precise = await render_unit(
            root,
            catalog,
            {
                "path": precise_donor["path"],
                "namespace": body["namespace"],
                "runtimeImage": effective_unit_image,
                "variables": (body.get("variables") or {}).get("precise-prefix-cache-routing"),
            },
        )
        router_values_docs = documents(router_donor["content"])
        parsed = compose_precise_routing(
            parsed,
            rendered_precise["documents"],
            router_values_docs[0] if router_values_docs else {},
            model=binding["model"],
            namespace=body["namespace"],
        )
        provenance.append({"path": precise_donor["path"], "checksum": checksum(rendered_precise["content"])})
        provenance.append({"path": router_donor["path"], "checksum": router_donor["checksum"]})
        lap("precise_routing")
    if body.get("nativeCpuCacheGiB") is not None:
        from llm_d_lens.configuration.guide_composition import compose_native_cpu_cache

        variant = (body.get("guideSelection") or {}).get("accelerator")
        donor = next(
            (
                asset
                for asset in catalog["assets"]
                if asset["kind"] == "kustomize"
                and asset["guide"] == "tiered-prefix-cache"
                and f"/{variant}/" in asset["path"]
                and "/vllm/" in asset["path"]
                and re.search(r"/native/cpu(?:/base)?$", asset["path"])
            ),
            None,
        )
        if donor is None:
            raise GuideError("The pinned source has no native CPU cache adapter for this accelerator.")
        rendered = await render_unit(
            root,
            catalog,
            {
                "path": donor["path"],
                "namespace": body["namespace"],
                "runtimeImage": effective_unit_image,
                "variables": (body.get("variables") or {}).get("tiered-prefix-cache"),
            },
        )
        guide = (
            "pd-disaggregation"
            if any(item["role"] == "prefill" for item in workload_roles(parsed))
            else "optimized-baseline"
        )
        parsed = compose_native_cpu_cache(
            parsed, rendered["documents"], guide=guide, capacity_gib=body["nativeCpuCacheGiB"]
        )
        provenance.append({"path": donor["path"], "checksum": checksum(rendered["content"])})
        lap("cpu_cache")
    bind_model(parsed, binding, explicit_image if explicit_override else cluster_vllm_image)
    apply_runtime(parsed, body.get("runtimeConfiguration"), binding["model"])
    reconcile_precise_routing(parsed, binding["model"])
    _bind_precise_tokenizer(parsed, binding["model"])
    bind_autoscaling_targets(parsed, body["clusterId"])
    slice_layout = await resolve_slice_layout(request, body, parsed)
    lap("slice_layout")
    validate_engine_parameters(parsed)
    parsed = apply_reviewed_placement(parsed, body.get("runtimeConfiguration") or {}, body.get("_placement"))
    prefetched_nodes_response: Any | None = None
    prefetched_node_items: list[dict[str, Any]] | None = None
    session_id = body.get("clusterSessionId")
    if session_id:
        try:
            prefetched_nodes_response = await run_kubectl(
                ["get", "nodes", "-o", "json"], timeout=20, cluster_id=session_id
            )
            if getattr(prefetched_nodes_response, "ok", False) and getattr(prefetched_nodes_response, "stdout", ""):
                payload = json.loads(prefetched_nodes_response.stdout)
                items = payload.get("items") if isinstance(payload, Mapping) else None
                if isinstance(items, list):
                    prefetched_node_items = [dict(item) for item in items if isinstance(item, Mapping)]
        except Exception:
            logger.debug("Best-effort node discovery skipped during compose", exc_info=True)
    if prefetched_node_items:
        _apply_cluster_static_tolerations(parsed, prefetched_node_items)
    base_checksum = checksum(dump(parsed))
    if "finalConfiguration" in body and body["finalConfiguration"] is not None:
        edited = body["finalConfiguration"]
        if not isinstance(edited, dict) or edited.get("baseChecksum") != base_checksum:
            raise GuideError("Configuration changed. Reload before editing final YAML.", 409)
        parsed = compose_documents([documents(text_input(edited.get("content")))], body["namespace"])
        if not any(doc["kind"] == "Namespace" and doc["metadata"]["name"] == body["namespace"] for doc in parsed):
            raise GuideError("Final YAML must retain the deployment namespace.")
        bind_model(parsed, binding, explicit_image if explicit_override else None)
        _bind_precise_tokenizer(parsed, binding["model"])
        bind_autoscaling_targets(parsed, body["clusterId"])
        validate_engine_parameters(parsed)
        parsed = apply_reviewed_placement(parsed, body.get("runtimeConfiguration") or {}, body.get("_placement"))
    has_scaled_object = any(doc.get("kind") == "ScaledObject" for doc in parsed)
    if body.get("autoscalingEnabled") is True and not has_scaled_object:
        raise GuideError("Automatic scaling is enabled, but the rendered manifest contains no ScaledObject.")
    if body.get("autoscalingEnabled") is not True and has_scaled_object:
        raise GuideError(
            "Automatic scaling is disabled for this deployment; enable it explicitly before including a ScaledObject."
        )
    if has_scaled_object and any(
        item["role"] == "prefill" or item["kind"] == "DisaggregatedSet" for item in workload_roles(parsed)
    ):
        raise GuideError("Automatic scaling cannot be combined with Prefill / Decode separation (pd-disaggregation).")

    def resolved(text):
        placeholders = re.findall(r"\$\{[A-Z][A-Z0-9_]*\}|REPLACE_MODEL_SERVER_IMAGE", text)
        if placeholders:
            names = ", ".join(dict.fromkeys(placeholders))
            raise GuideError(f"Final YAML contains unresolved source placeholders: {names}.")
        return text

    transform(parsed, resolved)
    for workload in workload_roles(parsed):
        for container in workload["pod"].get("containers", []):
            if container.get("name") == "modelserver":
                try:
                    validate_container_image_ref(container.get("image"), field="modelserver.image", allow_empty=False)
                except ValueError as error:
                    raise GuideError(str(error)) from error
    resource_references(parsed)
    verify_predicted_latency_mode(parsed, body)
    facts = rendered_optimizations(parsed, catalog["commit"])
    for identifier in ("prefix", "chunked", "affinity", "load-routing", "index"):
        if identifier not in overrides:
            continue
        state = next(item["state"] for item in facts["features"] if item["id"] == identifier)
        if (
            overrides[identifier]
            and state != "configured"
            or not overrides[identifier]
            and state in {"configured", "mixed"}
        ):
            raise GuideError(f"{identifier}: final YAML does not match the explicit optimization selection.")
    if "prefetched_nodes" in inspect.signature(check_target).parameters:
        hardware = await check_target(request, body, parsed, prefetched_nodes=prefetched_nodes_response)
    else:
        hardware = await check_target(request, body, parsed)
    lap("resource_check")
    content = dump(parsed)
    validation = {
        "errors": [],
        "warnings": hardware["warnings"],
        "unmodeled": list(hardware.get("unmodeled") or []),
        "level": "rendered",
        "clusterValidated": False,
        "hardware": hardware,
        "runtimeVerified": False,
    }
    if slice_layout:
        validation["warnings"] = [*validation["warnings"], *slice_layout["warnings"]]
    if body.get("validateCluster"):
        with scratch_directory() as temporary:
            file = Path(temporary) / "deployment.yaml"
            file.write_text(content, encoding="utf-8")
            file.chmod(0o600)
            result = await run_kubectl(
                ["apply", "--dry-run=server", "--validate=strict", "-f", str(file)],
                timeout=90,
                cluster_id=body["clusterSessionId"],
            )
            if not result.ok:
                from .slice_capacity import is_forbidden_result, is_unauthorized_result

                if is_unauthorized_result(result):
                    raise GuideError("Cluster kubeconfig is unauthorized (401).", 401)
                if is_forbidden_result(result):
                    validation["warnings"] = [
                        *validation["warnings"],
                        "Cluster admission dry-run skipped (namespace or resource permissions not yet granted).",
                    ]
                else:
                    raise GuideError(
                        "Kubernetes admission dry-run failed. Check required CRDs, namespaces and references."
                    )
            else:
                validation.update(clusterValidated=True, level="admission")
        lap("admission")
    timing_logger.info(
        "Guide composition units=%s stage_seconds=%s total=%.1fs",
        [unit.get("path") for unit in units],
        timings,
        time.perf_counter() - started,
    )
    return {
        "commit": catalog["commit"],
        "compositionChecksum": base_checksum,
        "resourceCount": len(parsed),
        "optimizations": facts,
        "validation": validation,
        "sliceLayout": slice_layout,
        "files": [
            {"name": "deployment.yaml", "content": content},
            {
                "name": "provenance.json",
                "content": json.dumps(
                    {
                        "commit": catalog["commit"],
                        "components": provenance,
                        "modelBinding": binding,
                        "deploymentIntent": intent,
                        "checksum": facts["checksum"],
                        "optimizations": facts,
                        "validation": validation,
                    },
                    indent=2,
                ),
            },
        ],
    }
