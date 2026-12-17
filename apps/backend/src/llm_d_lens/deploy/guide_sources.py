"""Read pinned Guide inputs and discover planning hardware without mutating a cluster."""

from __future__ import annotations

import asyncio
import csv
import hashlib
import json
import os
import re
import shlex
import tarfile
import tempfile
from pathlib import Path
from urllib.parse import quote

import httpx
import yaml

from llm_d_lens.auth.access import current_principal, require_cluster_access
from llm_d_lens.auth.context import require_route_permission
from llm_d_lens.cluster import registry
from llm_d_lens.cluster.deployment_source import resolve_cluster_deployment_source
from llm_d_lens.cluster.sessions import require_active_session
from llm_d_lens.hardware.registry import all_profiles
from llm_d_lens.hardware.resolver import resolve_by_device_class, resolve_by_resource
from llm_d_lens.infrastructure.hostos import current_host
from llm_d_lens.infrastructure.kubernetes import run_kubectl
from llm_d_lens.infrastructure.process import CommandResult, ShellClient
from llm_d_lens.infrastructure.storage.paths import prism_temp_root

from .guide_planning import GuideError, overlay_root, quantity_number, select_manifest_paths
from .providers.hardware_profile import precise_render_source
from .remote_deploy import execute_remote_inspection


async def command_output(argv: list[str], timeout=4) -> str:
    try:
        result = await ShellClient().run(argv, timeout=timeout)
        return result.stdout.strip() if result.ok else ""
    except (OSError, TimeoutError):
        return ""


async def command_result(argv: list[str], timeout=4) -> CommandResult:
    """Run a command and return stdout, stderr and exit status; failures carry a reason."""
    try:
        return await ShellClient().run(argv, timeout=timeout)
    except (OSError, TimeoutError) as error:
        return CommandResult(argv=tuple(argv), returncode=1, stdout="", stderr=str(error) or type(error).__name__)


async def require_internal_permission(request, path: str):
    from starlette.requests import Request

    await require_route_permission(Request(dict(request.scope, path=path, method="GET")))


async def validate_planning_session(request, session_id: str):
    await require_internal_permission(request, f"/api/cluster-overview/sessions/{session_id}")
    try:
        session = require_active_session(session_id)
    except ValueError as error:
        raise GuideError("The selected cluster session is no longer active", 409) from error
    require_cluster_access(current_principal(request), session.server_id)
    return session


async def load_guide_paths(request, selection: dict) -> dict:
    cluster_id = str(selection.get("clusterId") or "").strip()
    if selection.get("clusterSessionId"):
        session_id = selection["clusterSessionId"]
        await require_internal_permission(request, f"/api/cluster-overview/sessions/{session_id}")
        try:
            session = require_active_session(session_id)
        except ValueError as error:
            raise GuideError("Cluster session is no longer active", 404) from error
        if cluster_id and cluster_id != session.server_id:
            raise GuideError("Cluster and session do not match", 409)
        cluster_id = session.server_id
    if not cluster_id:
        raise GuideError("Select a cluster and download its Software Versions first")
    await require_internal_permission(request, "/api/cluster/clusters")
    require_cluster_access(current_principal(request), cluster_id)
    cluster = registry.get_cluster(cluster_id)
    if cluster is None:
        raise GuideError("Selected cluster was not found", 404)
    try:
        resolve_cluster_deployment_source(cluster)
        if not cluster.llm_d_repo_path:
            raise ValueError
    except ValueError as error:
        raise GuideError("Download the selected cluster's llm-d Software Versions first", 409) from error
    root = cluster.llm_d_repo_path
    commit, listing = await asyncio.gather(
        command_output(["git", "-C", root, "rev-parse", "HEAD"]),
        command_output(["git", "-C", root, "ls-files", "guides"]),
    )
    paths = [
        path for path in listing.splitlines() if re.search(r"^guides/.+(?:\.ya?ml|Kustomization)$", path, re.IGNORECASE)
    ]
    if not re.fullmatch(r"[0-9a-f]{40}", commit) or not paths:
        raise GuideError("The cluster llm-d source has no usable guides; download its Software Versions", 409)
    return {"paths": paths, "commit": commit, "localRoot": root, "ref": cluster.llm_d_ref or ""}


async def rdma_accelerators(cluster_id: str) -> list[str]:
    """Discover advertised RDMA classes using the registered hardware profiles."""
    from llm_d_lens.infrastructure.kubernetes import scoped_runner

    if not cluster_id:
        return []
    profiles = [profile for profile in all_profiles() if profile.dranet_device_class]
    if not profiles:
        return []
    result = await scoped_runner(cluster_id).run(
        ["kubectl", "get", "deviceclasses.resource.k8s.io", "-o", "json"], timeout=10
    )
    if not result.ok:
        return []
    classes = {item.get("metadata", {}).get("name") for item in json.loads(result.stdout).get("items", [])}
    return [profile.upstream_variant for profile in profiles if profile.dranet_device_class in classes]


def catalog_from_paths(paths: list[str]) -> list[dict]:
    guides = {}
    for path in paths:
        if not re.search(r"(?:^|/)(?:kustomization\.ya?ml|Kustomization)$", path, re.IGNORECASE):
            continue
        for profile in all_profiles():
            template = overlay_root(profile, "__GUIDE__", "__SERVER__")
            pattern = re.escape(template).replace("__GUIDE__", "([^/]+)").replace("__SERVER__", "([^/]+)")
            match = re.fullmatch(pattern + r"/(.*)", path)
            if not match:
                continue
            guide, server, suffix = match.groups()
            variant = suffix.rsplit("/", 1)[0] if "/" in suffix else "."
            guides.setdefault(guide, {}).setdefault(profile.upstream_variant, {}).setdefault(server, set()).add(variant)
            break
    return [
        {
            "id": guide,
            "label": " ".join(word[:1].upper() + word[1:] for word in guide.split("-")),
            "accelerators": [
                {
                    "id": accelerator,
                    "modelServers": [
                        {"id": server, "variants": sorted(variants, key=lambda value: (value != "base", value))}
                        for server, variants in sorted(servers.items())
                    ],
                }
                for accelerator, servers in sorted(accelerators.items())
            ],
        }
        for guide, accelerators in sorted(guides.items())
    ]


async def snapshot_guide_source(root: Path, commit: str) -> Path:
    if not re.fullmatch(r"[0-9a-f]{40}", commit):
        raise GuideError("Guide source requires a full immutable commit", 409)
    cache = prism_temp_root("guide-source-snapshots")
    cache.mkdir(parents=True, exist_ok=True)
    directory = Path(tempfile.mkdtemp(prefix=commit + "-", dir=cache))
    archive = directory / "source.tar"
    result = await ShellClient().run(
        ["git", "-C", str(root), "archive", "--format=tar", "--output", str(archive), commit], timeout=30
    )
    if not result.ok:
        raise GuideError("Could not snapshot the pinned Guide commit", 409)
    snapshot = directory / "source"
    snapshot.mkdir()
    with tarfile.open(archive) as source:
        source.extractall(snapshot, filter="data")
    archive.unlink()
    return snapshot


def validate_kustomize_dependencies(root: Path, target: Path, visited=None, files=None) -> dict:
    visited = set() if visited is None else visited
    files = {} if files is None else files
    logical = Path(os.path.abspath(target))
    target = target.resolve()
    if logical != target or not logical.is_relative_to(root.resolve()):
        raise GuideError("Guide dependency escapes its snapshot or uses an unvendored symbolic link", 409)
    if not target.is_relative_to(root.resolve()) or target in visited:
        if target in visited:
            return files
        raise GuideError("Guide dependency escapes its pinned source snapshot", 409)
    visited.add(target)
    if not target.is_dir():
        if not target.is_file() or target.stat().st_size > 20 * 1024 * 1024:
            raise GuideError("Guide dependency is missing or exceeds 20 MiB", 409)
        files[logical.relative_to(root.resolve())] = target.read_bytes()
        return files
    manifest = next(
        (
            target / name
            for name in ("kustomization.yaml", "kustomization.yml", "Kustomization")
            if (target / name).is_file()
        ),
        None,
    )
    if manifest is None:
        raise GuideError("Guide dependency directory has no Kustomization", 409)
    files[logical.relative_to(root.resolve()) / manifest.name] = manifest.read_bytes()
    content = yaml.safe_load(manifest.read_text()) or {}
    if content.get("helmCharts"):
        raise GuideError("Kustomize Helm dependencies must be vendored into the pinned source", 409)
    references = []
    for field in (
        "resources",
        "bases",
        "components",
        "configurations",
        "crds",
        "generators",
        "transformers",
        "patchesStrategicMerge",
    ):
        references.extend(content.get(field, []))
    for field in ("patches", "patchesJson6902", "replacements"):
        references.extend(item["path"] for item in content.get(field, []) if isinstance(item, dict) and "path" in item)
    if content.get("openapi", {}).get("path"):
        references.append(content["openapi"]["path"])
    for field in ("configMapGenerator", "secretGenerator"):
        for generator in content.get(field, []):
            references.extend(item.partition("=")[-1] for item in generator.get("files", []))
            references.extend(generator.get("envs", []))
            if generator.get("env"):
                references.append(generator["env"])
    for reference in references:
        if not isinstance(reference, str):
            raise GuideError("Kustomize resource references must be strings", 409)
        if "\n" in reference:
            continue
        if "://" in reference or reference.startswith(("github.com/", "git::", "git@")):
            raise GuideError(
                "Remote Kustomize dependencies must be vendored into the pinned source for recursive reproducibility",
                409,
            )
        validate_kustomize_dependencies(root, logical / reference, visited, files)
    return files


def snapshot_local_source(root: Path, target: Path, extra_files=()) -> tuple[Path, str]:
    files = validate_kustomize_dependencies(root, target)
    for path in extra_files:
        validate_kustomize_dependencies(root, path, files=files)
    cache = prism_temp_root("guide-source-snapshots")
    cache.mkdir(parents=True, exist_ok=True)
    snapshot = Path(tempfile.mkdtemp(prefix="local-", dir=cache))
    fingerprints = {}
    for relative, content in files.items():
        destination = snapshot / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(content)
        fingerprints[str(relative)] = hashlib.sha256(content).hexdigest()
    digest = hashlib.sha256(json.dumps(fingerprints, sort_keys=True).encode()).hexdigest()
    return snapshot, digest


async def load_manifests(request, body: dict) -> dict:
    source = await load_guide_paths(request, body)
    selected = select_manifest_paths(
        source["paths"], body["guide"], body["accelerator"], body["modelServer"], str(body.get("guideVariant") or "")
    )
    if body.get("expectedSourceCommit") and body["expectedSourceCommit"] != source["commit"]:
        raise GuideError("Guide source changed since preparation; refresh source capabilities before planning", 409)
    root = await snapshot_guide_source(Path(source["localRoot"]), source["commit"])
    validate_kustomize_dependencies(root, root / selected["guidePath"])
    rendered = await command_output(["kubectl", "kustomize", str(root / selected["guidePath"])], 60)
    if not rendered:
        raise GuideError("Could not render the selected official guide with kubectl kustomize", 502)
    files = [{"path": path, "content": (root / path).read_text()} for path in selected["selected"]]
    return {
        "modelServer": selected["modelServer"],
        "localRoot": str(root),
        "variant": selected["variant"],
        "files": files,
        "rendered": rendered,
        "source": {
            "repository": os.environ.get("LLM_D_GUIDES_REPOSITORY", "llm-d/llm-d"),
            "requestedRef": source["ref"],
            "commit": source["commit"],
        },
    }


async def fetch_source(url: str, accept="application/vnd.github+json") -> str:
    headers = {"Accept": accept, "User-Agent": "llm-d-prism"}
    if os.environ.get("GITHUB_TOKEN"):
        headers["Authorization"] = "Bearer " + os.environ["GITHUB_TOKEN"]
    async with httpx.AsyncClient(timeout=60, follow_redirects=True) as client:
        response = await client.get(url, headers=headers)
        response.raise_for_status()
        return response.text


def github_content_url(repository: str, path: str, commit: str) -> str:
    return f"https://api.github.com/repos/{repository}/contents/{quote(path, safe='/')}?ref={quote(commit, safe='')}"


async def load_selected_manifests(request, body: dict) -> dict:
    source = body.get("source") or {"mode": "official"}
    mode = source.get("mode", "official")
    if mode == "official":
        return await load_manifests(request, body)
    if mode == "local":
        requested = Path(str(source.get("path") or "")).expanduser().resolve()
        roots = [
            Path(value).resolve()
            for value in os.environ.get("PRISM_GUIDE_LOCAL_ROOTS", os.getcwd()).split(os.pathsep)
            if value
        ]
        if not any(requested.is_relative_to(root) for root in roots):
            raise GuideError("Local YAML path must be under an allowed root: " + ", ".join(map(str, roots)), 403)
        if not requested.exists():
            raise GuideError("Local YAML/Kustomize path does not exist", 404)
        kustomization = (
            next(
                (
                    requested / name
                    for name in ("kustomization.yaml", "kustomization.yml")
                    if (requested / name).is_file()
                ),
                None,
            )
            if requested.is_dir()
            else (requested if requested.name.lower() in {"kustomization.yaml", "kustomization.yml"} else None)
        )
        input_file = kustomization or requested
        if not input_file.is_file() or input_file.suffix.lower() not in {".yaml", ".yml"}:
            raise GuideError("Local source must be a YAML file or a directory containing kustomization.yaml")
        allowed_root = max((root for root in roots if requested.is_relative_to(root)), key=lambda root: len(root.parts))
        git_root = await command_output(["git", "-C", str(input_file.parent), "rev-parse", "--show-toplevel"])
        source_root = Path(git_root).resolve() if git_root else input_file.parent
        if not source_root.is_relative_to(allowed_root) or not input_file.is_relative_to(source_root):
            source_root = input_file.parent
        router_files = list((source_root / "guides" / str(body.get("guide", "")) / "router").rglob("*.yaml"))
        base_values = source_root / "guides/recipes/router/base.values.yaml"
        if base_values.is_file():
            router_files.append(base_values)
        extra_files = list(router_files)
        if body.get("guide") == "precise-prefix-cache-routing":
            render_source = precise_render_source(source_root, body.get("accelerator"))
            if render_source is None:
                raise GuideError("Precise routing tokenizer or render source is unavailable in the local source", 409)
            extra_files.append(render_source)
            calibration_sources = [
                source_root / "guides/recipes/router/calibration" / name
                for name in ("calibrate.sh", "calibration-peak-throughput.yaml")
            ]
            missing = [str(path.relative_to(source_root)) for path in calibration_sources if not path.is_file()]
            if missing:
                raise GuideError(
                    "Precise routing calibration assets are unavailable in the local source: " + ", ".join(missing),
                    409,
                )
            extra_files.extend(calibration_sources)
        snapshot, digest = snapshot_local_source(
            allowed_root, input_file.parent if kustomization else input_file, extra_files
        )
        frozen_file = snapshot / input_file.relative_to(allowed_root)
        content = frozen_file.read_text()
        rendered = (
            await command_output(["kubectl", "kustomize", str(frozen_file.parent)], 60) if kustomization else content
        )
        if not rendered:
            raise GuideError("Could not render the frozen local source", 409)
        return {
            "variant": "custom-local",
            "localRoot": str(snapshot / source_root.relative_to(allowed_root)),
            "files": [{"path": str(input_file), "content": content}],
            "rendered": rendered,
            "source": {
                "repository": str(allowed_root),
                "requestedRef": str(source.get("ref") or "working-tree"),
                "commit": digest[:40],
                "snapshotChecksum": "sha256:" + digest,
                "revisionKind": "content-snapshot",
            },
        }
    if mode != "remote":
        raise GuideError("Guide source mode must be official, local, or remote")
    repository = str(source.get("repository") or "").strip().rstrip("/").removesuffix(".git")
    match = re.fullmatch(r"(?:https://github\.com/)?([A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+)", repository)
    if not match or any(part in {".", ".."} for part in match[1].split("/")):
        raise GuideError(
            "Remote repository must be a GitHub owner/repository name or https://github.com/owner/repository URL"
        )
    repository = match[1]
    path = str(source.get("path") or "").strip().lstrip("/").replace("\\", "/")
    if not path or ".." in path.split("/"):
        raise GuideError("Repository YAML path must be a relative path without .. segments")
    ref = str(source.get("ref") or source.get("branch") or "main").strip()
    if not ref or re.search(r"[\s\x00-\x1f]", ref):
        raise GuideError("Remote branch/ref is invalid")
    commit = json.loads(
        await fetch_source(f"https://api.github.com/repos/{repository}/commits/{quote(ref, safe='')}")
    ).get("sha", "")
    if not re.fullmatch(r"[0-9a-f]{40}", commit):
        raise GuideError("Remote branch/ref could not be resolved to a commit", 404)
    content = await fetch_source(github_content_url(repository, path, commit), "application/vnd.github.raw+json")
    snapshot = None
    rendered = content
    if Path(path).name.lower() in {"kustomization.yaml", "kustomization.yml", "kustomization"}:
        cache = prism_temp_root("guide-source-snapshots")
        cache.mkdir(parents=True, exist_ok=True)
        checkout = Path(tempfile.mkdtemp(prefix="remote-", dir=cache))
        for arguments in (
            ["git", "init", str(checkout)],
            ["git", "-C", str(checkout), "fetch", "--depth=1", f"https://github.com/{repository}.git", commit],
        ):
            result = await ShellClient().run(arguments, timeout=120)
            if not result.ok:
                raise GuideError("Could not fetch the immutable custom Guide commit", 409)
        snapshot = await snapshot_guide_source(checkout, commit)
        validate_kustomize_dependencies(snapshot, (snapshot / path).parent)
        rendered = await command_output(["kubectl", "kustomize", str((snapshot / path).parent)], 60)
        if not rendered:
            raise GuideError("Could not render the frozen remote source", 409)
    return {
        "variant": "custom-remote",
        **({"localRoot": str(snapshot)} if snapshot else {}),
        "files": [{"path": path, "content": content}],
        "rendered": rendered,
        "source": {"repository": repository, "requestedRef": ref, "commit": commit},
    }


def accelerator_output(profile, output: str) -> dict | None:
    if not output.strip():
        return None
    settings = profile.planning.discovery
    if settings.get("format") == "csv":
        devices = [
            {"model": row[0].strip(), "memoryGiB": float(row[1]) / float(settings.get("memory_divisor", 1))}
            for row in csv.reader(output.strip().splitlines())
            if len(row) >= 2
        ]
        return {
            "vendor": profile.vendor,
            "model": devices[0]["model"] if devices else None,
            "count": len(devices),
            "memoryGiB": devices[0]["memoryGiB"] if devices else None,
            "devices": devices,
        }
    match = re.search(settings["model_pattern"], output, re.IGNORECASE) if settings.get("model_pattern") else None
    return {
        "vendor": profile.vendor,
        "model": match[1].strip() if match else profile.display_name,
        "count": len(re.findall(settings["device_pattern"], output, re.IGNORECASE))
        if settings.get("device_pattern")
        else 0,
        "raw": output[:2000],
    }


async def machine_profile(inspect=True) -> dict:
    accelerator = {"vendor": "unknown" if inspect else "none", "count": 0, "devices": []}
    if inspect:
        for profile in all_profiles():
            argv = profile.planning.discovery.get("command") or []
            if argv and (detected := accelerator_output(profile, await command_output(argv))):
                accelerator = detected
                break
    machine = current_host().machine_info()
    return {
        **machine,
        "accelerator": accelerator,
    }


def cluster_profile(
    version: dict,
    nodes: dict,
    device_classes=None,
    resource_slices=None,
    runtime_classes=None,
    *,
    device_classes_verified: bool = True,
    runtime_classes_verified: bool = True,
) -> dict:
    node_profiles, totals = [], {"cpu": 0, "memoryGiB": 0, "accelerators": {}}
    for node in nodes.get("items", []):
        status = node.get("status") or {}
        spec = node.get("spec") or {}
        allocatable = status.get("allocatable", {})
        node_profiles.append(
            {
                "name": node.get("metadata", {}).get("name"),
                "labels": node.get("metadata", {}).get("labels", {}),
                "taints": spec.get("taints", []),
                "conditions": status.get("conditions", []),
                "unschedulable": bool(spec.get("unschedulable", False)),
                "allocatable": allocatable,
            }
        )
        totals["cpu"] += quantity_number(allocatable.get("cpu"))
        totals["memoryGiB"] += quantity_number(allocatable.get("memory"))
        for key, value in allocatable.items():
            if resolve_by_resource(key):
                totals["accelerators"][key] = totals["accelerators"].get(key, 0) + quantity_number(value)
    devices, slices = [], []
    for item in (resource_slices or {}).get("items", []):
        spec = item.get("spec", {})
        slices.append(
            {
                "name": item.get("metadata", {}).get("name"),
                "nodeName": spec.get("nodeName"),
                "driver": spec.get("driver"),
                "deviceCount": len(spec.get("devices", [])),
            }
        )
        if not resolve_by_device_class(spec.get("driver", "")):
            continue
        for device in spec.get("devices", []):
            attributes = device.get("attributes", {})
            memory = device.get("capacity", {}).get("memory", 0)
            devices.append(
                {
                    "name": device.get("name"),
                    "driver": spec.get("driver"),
                    "model": attributes.get("model", {}).get("string") or attributes.get("family", {}).get("string"),
                    "family": attributes.get("family", {}).get("string"),
                    "pciAddress": attributes.get("pciAddress", {}).get("string")
                    or attributes.get("resource.kubernetes.io/pciBusID", {}).get("string"),
                    "memoryGiB": quantity_number(memory.get("value") if isinstance(memory, dict) else memory),
                    "health": attributes.get("health", {}).get("string"),
                }
            )
    accelerator = None
    if devices:
        accelerator = {
            "vendor": resolve_by_device_class(devices[0]["driver"]).vendor,
            "model": devices[0]["model"],
            "count": len(devices),
            "memoryGiB": devices[0]["memoryGiB"] or None,
            "devices": devices,
            "source": "kubernetes-dra",
        }
    return {
        "version": version.get("serverVersion", {}).get("gitVersion"),
        "nodes": node_profiles,
        "allocatable": totals,
        "accelerator": accelerator,
        "deviceClasses": [item.get("metadata", {}).get("name") for item in (device_classes or {}).get("items", [])],
        "deviceClassesVerified": device_classes_verified is not False,
        "runtimeClasses": [
            {"name": item.get("metadata", {}).get("name"), "handler": item.get("handler")}
            for item in (runtime_classes or {}).get("items", [])
        ],
        "runtimeClassesVerified": runtime_classes_verified is not False,
        "resourceSlices": slices,
        "preflightPassed": True,
    }


async def discover_local_cluster(request, session_id=None):
    from . import slice_capacity

    cluster_id = None
    if session_id:
        session = require_active_session(session_id)
        require_cluster_access(current_principal(request), session.server_id)
        await require_internal_permission(request, f"/api/cluster/sessions/{session_id}/planning-discovery/nodes")
        cluster_id = session.server_id

    async def query(argv):
        try:
            result = await run_kubectl(argv, timeout=10, cluster_id=session_id)
            if not result.ok:
                if slice_capacity.is_unauthorized_result(result):
                    raise GuideError("Cluster kubeconfig is unauthorized (401).", 401)
                return None, slice_capacity.is_forbidden_result(result)
            return json.loads(result.stdout), False
        except (OSError, TimeoutError, ValueError):
            return None, False

    (
        (version, version_forbidden),
        (nodes, nodes_forbidden),
        (classes, classes_forbidden),
        (slices, slices_forbidden),
        (runtimes, runtimes_forbidden),
    ) = await asyncio.gather(
        *[
            query(argv)
            for argv in [
                ["version", "-o", "json"],
                ["get", "nodes", "-o", "json"],
                ["get", "deviceclasses.resource.k8s.io", "-o", "json"],
                ["get", "resourceslices.resource.k8s.io", "-o", "json"],
                ["get", "runtimeclasses.node.k8s.io", "-o", "json"],
            ]
        ]
    )
    target_id = cluster_id or session_id
    used_prometheus = False

    async def load_prometheus_inventory():
        if not target_id:
            return None
        fetcher = slice_capacity.fetch_prometheus_node_inventory
        if fetcher is None:
            from llm_d_lens.cluster.service import fetch_prometheus_node_inventory as fetcher

        try:
            return await fetcher(slice_capacity._resolve_cluster_id(target_id))
        except Exception:
            return None

    if (nodes is None and nodes_forbidden) or (version is None and version_forbidden and nodes is None):
        inv = await load_prometheus_inventory()
        used_prometheus = True
        if inv is not None and inv.reachable and inv.all_nodes:
            synth_nodes, _synth_pods = slice_capacity.synthetic_inventory_from_prometheus(inv)
            nodes = {"items": synth_nodes}
            if version is None:
                git_version = str(inv.all_nodes[0].get("version") or "unknown")
                version = {"serverVersion": {"gitVersion": git_version}}
    elif version is None and version_forbidden and nodes is not None:
        version = {"serverVersion": {"gitVersion": "unknown"}}

    if not used_prometheus and nodes is not None and slices is None and slices_forbidden:
        node_items = nodes.get("items") or []
        has_allocatable_accelerators = any(
            resolve_by_resource(key) and quantity_number(value) > 0
            for node in node_items
            for key, value in ((node.get("status") or {}).get("allocatable") or {}).items()
        )
        if not has_allocatable_accelerators:
            inv = await load_prometheus_inventory()
            if inv is not None and inv.reachable and inv.all_nodes:
                synth_nodes, _synth_pods = slice_capacity.synthetic_inventory_from_prometheus(inv)
                synth_by_name = {
                    (node.get("metadata") or {}).get("name"): node
                    for node in synth_nodes
                    if (node.get("metadata") or {}).get("name")
                }
                for node in node_items:
                    node_name = (node.get("metadata") or {}).get("name")
                    synth = synth_by_name.get(node_name)
                    if not synth:
                        continue
                    synth_alloc = (synth.get("status") or {}).get("allocatable") or {}
                    accel_entries = {key: value for key, value in synth_alloc.items() if resolve_by_resource(key)}
                    if not accel_entries:
                        continue
                    status = node.get("status")
                    if status is None:
                        status = {}
                        node["status"] = status
                    if not isinstance(status, dict):
                        continue
                    allocatable = status.get("allocatable")
                    if allocatable is None:
                        allocatable = {}
                        status["allocatable"] = allocatable
                    if not isinstance(allocatable, dict):
                        continue
                    for key, value in accel_entries.items():
                        if key not in allocatable:
                            allocatable[key] = value

    return (
        cluster_profile(
            version,
            nodes,
            classes,
            slices,
            runtimes,
            device_classes_verified=not classes_forbidden,
            runtime_classes_verified=not runtimes_forbidden,
        )
        if version and nodes
        else None
    )


def hardware_inspection_commands() -> list[str]:
    return [
        f"printf '__PRISM_HARDWARE_{index}__\\n'; "
        f"({shlex.join(profile.planning.discovery['command'])} 2>/dev/null || true)"
        for index, profile in enumerate(all_profiles())
        if profile.planning.discovery.get("command")
    ]


async def discover_remote_environment(target, credentials):
    from . import slice_capacity

    commands = [
        'printf "__PRISM_HOST__\\n"; hostname',
        'printf "__PRISM_PLATFORM__\\n"; uname -srm',
        'printf "__PRISM_CPU__\\n"; (lscpu -J 2>/dev/null || true)',
        'printf "__PRISM_CORES__\\n"; (getconf _NPROCESSORS_ONLN 2>/dev/null || nproc 2>/dev/null || echo 0)',
        "printf \"__PRISM_MEMORY__\\n\"; awk '/MemTotal/ {print $2}' /proc/meminfo 2>/dev/null",
        *hardware_inspection_commands(),
    ]
    for marker, command in (
        ("K8S_VERSION", "version"),
        ("K8S_NODES", "get nodes"),
        ("DEVICE_CLASSES", "get deviceclasses.resource.k8s.io"),
        ("RESOURCE_SLICES", "get resourceslices.resource.k8s.io"),
    ):
        if marker == "DEVICE_CLASSES":
            commands.append(
                'printf "__PRISM_DEVICE_CLASSES__\\n"; '
                "{ __prism_err=$(kubectl get deviceclasses.resource.k8s.io -o json 2>&1 1>&3 3>&-); __prism_rc=$?; } "
                '3>&1; if [ "$__prism_rc" -ne 0 ]; then printf "\\n__PRISM_DEVICE_CLASSES_ERR__\\n%s\\n" '
                '"$__prism_err"; fi'
            )
        else:
            commands.append(f'printf "__PRISM_{marker}__\\n"; (kubectl {command} -o json 2>/dev/null || true)')
    result = await execute_remote_inspection(target, credentials, "; ".join(commands))
    parts = re.split(r"^__PRISM_([A-Z_0-9]+)__\s*$", result["stdout"], flags=re.MULTILINE)
    sections = {parts[index]: parts[index + 1].strip() for index in range(1, len(parts) - 1, 2)}

    def parsed(name):
        try:
            return json.loads(sections.get(name, ""))
        except ValueError:
            return None

    accelerator = {"vendor": "unknown", "count": 0, "devices": []}
    for index, profile in enumerate(all_profiles()):
        if detected := accelerator_output(profile, sections.get(f"HARDWARE_{index}", "")):
            accelerator = detected
            break
    cpu = parsed("CPU") or {}
    machine = {
        "hostname": sections.get("HOST") or "remote-machine",
        "platform": sections.get("PLATFORM") or "unknown",
        "cpu": {
            "model": next(
                (item.get("data") for item in cpu.get("lscpu", []) if item.get("field") == "Model name:"), "unknown"
            ),
            "logicalCores": int(sections.get("CORES") or 0),
        },
        "memoryGiB": round(float(sections.get("MEMORY") or 0) / 1024**2, 1),
        "accelerator": accelerator,
        "connection": "ssh",
    }
    version, nodes = parsed("K8S_VERSION"), parsed("K8S_NODES")
    cluster = None
    if version and nodes:
        device_classes = parsed("DEVICE_CLASSES")
        device_classes_err = sections.get("DEVICE_CLASSES_ERR", "")
        if device_classes is None and slice_capacity.is_unauthorized_output("", device_classes_err):
            raise GuideError("Cluster kubeconfig is unauthorized (401).", 401)
        device_classes_forbidden = device_classes is None and slice_capacity.is_forbidden_output("", device_classes_err)
        cluster = cluster_profile(
            version,
            nodes,
            device_classes,
            parsed("RESOURCE_SLICES"),
            device_classes_verified=not device_classes_forbidden,
        )
    return {
        "machine": machine,
        "cluster": cluster,
    }
