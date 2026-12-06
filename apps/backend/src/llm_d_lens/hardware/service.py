"""Use-case helpers for the hardware profile API and NFD coexistence."""

from __future__ import annotations

import copy
import json
import logging
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import yaml

from llm_d_lens.core.hashing import stable_hash
from llm_d_lens.infrastructure import yaml_dumps, yaml_dumps_all
from llm_d_lens.infrastructure.process import CommandResult, CommandTimeoutError

from .models import HardwareCapabilitiesResponse
from .registry import all_profiles

logger = logging.getLogger(__name__)

NFD_FEATURE_RULES_CRD = "nodefeaturerules.nfd.k8s-sigs.io"


class NfdAccessError(RuntimeError):
    """Failed to query or configure Node Feature Discovery on the cluster."""


class NfdPermissionError(NfdAccessError):
    """Cluster RBAC rejected an NFD or NodeFeatureRule operation (HTTP 403)."""


class NfdUnauthorizedError(NfdAccessError):
    """Kubernetes authentication failed during an NFD operation (HTTP 401)."""


@dataclass(frozen=True)
class NfdState:
    """Detected presence of external and release-owned NFD master workloads."""

    external_nfd: bool
    bundled_nfd: bool

    @property
    def dual_nfd(self) -> bool:
        return self.external_nfd and self.bundled_nfd


def is_nfd_master_workload(item: Mapping[str, Any]) -> bool:
    """Return True if a Deployment or DaemonSet is an active NFD master controller."""
    spec = item.get("spec")
    if isinstance(spec, Mapping):
        replicas = spec.get("replicas")
        if replicas is not None and not isinstance(replicas, bool):
            try:
                if int(replicas) == 0:
                    return False
            except (TypeError, ValueError):
                pass
    metadata = item.get("metadata")
    if not isinstance(metadata, Mapping):
        return False
    name = str(metadata.get("name") or "").strip().lower()
    raw_labels = metadata.get("labels")
    labels = {str(k): str(v).strip().lower() for k, v in raw_labels.items()} if isinstance(raw_labels, Mapping) else {}
    if labels.get("app.kubernetes.io/name") == "node-feature-discovery" and labels.get("role") == "master":
        return True
    if labels.get("app") == "nfd-master":
        return True
    if labels.get("app.kubernetes.io/component") == "master" and (
        "nfd" in name
        or "node-feature-discovery" in name
        or labels.get("app.kubernetes.io/name") == "node-feature-discovery"
    ):
        return True
    return name in {"nfd-master", "node-feature-discovery-master"} or name.endswith(
        ("-nfd-master", "-node-feature-discovery-master")
    )


def is_release_owned_workload(
    item: Mapping[str, Any],
    release_name: str,
    release_namespace: str,
) -> bool:
    """Return True when ``item`` belongs to ``release_name`` in ``release_namespace``."""
    metadata = item.get("metadata")
    if not isinstance(metadata, Mapping):
        return False
    namespace = str(metadata.get("namespace") or "")
    if namespace != release_namespace:
        return False
    raw_annotations = metadata.get("annotations")
    annotations = (
        {str(k): str(v).strip() for k, v in raw_annotations.items()} if isinstance(raw_annotations, Mapping) else {}
    )
    raw_labels = metadata.get("labels")
    labels = {str(k): str(v).strip() for k, v in raw_labels.items()} if isinstance(raw_labels, Mapping) else {}
    helm_release = annotations.get("meta.helm.sh/release-name", "")
    if helm_release:
        helm_namespace = annotations.get("meta.helm.sh/release-namespace", "")
        return helm_release == release_name and helm_namespace in ("", release_namespace)
    instance = labels.get("app.kubernetes.io/instance", "")
    if instance:
        return instance == release_name
    release_label = labels.get("release", "")
    if release_label:
        return release_label == release_name
    name = str(metadata.get("name") or "").strip().lower()
    return bool(release_name) and name.startswith(f"{release_name.lower()}-")


def _classify_command_error(result: CommandResult, context: str) -> NfdAccessError:
    detail = f"{result.stderr or ''} {result.stdout or ''}".strip()
    lowered = detail.lower()
    if "forbidden" in lowered or "http 403" in lowered:
        return NfdPermissionError(f"{context}: {detail or 'forbidden'}")
    if "unauthorized" in lowered or "must be logged in" in lowered or "http 401" in lowered:
        return NfdUnauthorizedError(f"{context}: {detail or 'unauthorized'}")
    return NfdAccessError(f"{context}: {detail or f'exit status {result.returncode}'}")


async def _run_checked(
    runner: Any,
    argv: list[str],
    *,
    context: str,
    input: str | None = None,  # noqa: A002 - subprocess-compatible keyword
    timeout: float = 30.0,
) -> CommandResult:
    try:
        if input is None:
            result = await runner.run(argv, timeout=timeout)
        else:
            result = await runner.run(argv, input=input, timeout=timeout)
    except (CommandTimeoutError, TimeoutError, FileNotFoundError, OSError) as error:
        raise NfdAccessError(f"{context}: {error}") from error
    if not isinstance(result, CommandResult):
        raise NfdAccessError(f"{context}: invalid command result")
    if result.returncode != 0:
        raise _classify_command_error(result, context)
    return result


async def detect_nfd_state(
    runner: Any,
    *,
    release_name: str,
    release_namespace: str,
    timeout: float = 30.0,
) -> NfdState:
    """Detect external and release-owned NFD master workloads across the cluster."""
    external = False
    bundled = False
    for resource in ("deployments", "daemonsets"):
        result = await _run_checked(
            runner,
            ["kubectl", "get", resource, "--all-namespaces", "-o", "json"],
            context=f"query cluster {resource} for NFD coexistence",
            timeout=timeout,
        )
        raw_stdout = (result.stdout or "").strip() or "{}"
        try:
            payload = json.loads(raw_stdout)
        except json.JSONDecodeError as error:
            raise NfdAccessError(f"invalid JSON from kubectl get {resource}: {error}") from error
        if not isinstance(payload, Mapping):
            raise NfdAccessError(f"unexpected non-object payload from kubectl get {resource}")
        items = payload.get("items", [])
        if not isinstance(items, list):
            raise NfdAccessError(f"unexpected items field from kubectl get {resource}")
        for item in items:
            if not isinstance(item, Mapping) or not is_nfd_master_workload(item):
                continue
            if is_release_owned_workload(item, release_name, release_namespace):
                bundled = True
            else:
                external = True
    return NfdState(external_nfd=external, bundled_nfd=bundled)


async def apply_nfd_feature_rules(
    runner: Any,
    feature_rules: Sequence[Mapping[str, Any]],
    *,
    timeout: float = 30.0,
) -> bool:
    """Apply ``NodeFeatureRule`` manifests idempotently when the NFD CRD is present."""
    if not feature_rules:
        return False
    probe = await _run_checked(
        runner,
        [
            "kubectl",
            "get",
            "customresourcedefinitions.apiextensions.k8s.io",
            NFD_FEATURE_RULES_CRD,
            "--ignore-not-found",
            "-o",
            "name",
        ],
        context=f"probe CRD {NFD_FEATURE_RULES_CRD}",
        timeout=timeout,
    )
    if not (probe.stdout or "").strip():
        logger.warning(
            "CRD %s not found; skipping NodeFeatureRule application while keeping external NFD coexistence active",
            NFD_FEATURE_RULES_CRD,
        )
        return False
    yaml_text = yaml_dumps_all(list(feature_rules), sort_keys=False, default_flow_style=False)
    await _run_checked(
        runner,
        ["kubectl", "apply", "-f", "-"],
        context="apply NFD NodeFeatureRule manifests",
        input=yaml_text,
        timeout=timeout,
    )
    return True


def _deep_merge(base: dict[str, Any], overrides: Mapping[str, Any]) -> dict[str, Any]:
    merged = copy.deepcopy(base)
    for key, value in overrides.items():
        if isinstance(value, Mapping) and isinstance(merged.get(key), Mapping):
            merged[key] = _deep_merge(dict(merged[key]), value)
        else:
            merged[key] = copy.deepcopy(value)
    return merged


def merge_helm_values(base_yaml: str | None, overrides: Mapping[str, Any]) -> str:
    """Recursively merge ``overrides`` onto ``base_yaml`` and serialize as YAML."""
    parsed = yaml.safe_load(base_yaml) if (base_yaml and base_yaml.strip()) else {}
    if parsed is None:
        parsed = {}
    if not isinstance(parsed, Mapping):
        raise ValueError("Helm base values must decode to a YAML mapping")
    merged = _deep_merge(dict(parsed), overrides)
    return yaml_dumps(merged, sort_keys=False)


def capabilities() -> HardwareCapabilitiesResponse:
    """Return every registered profile plus a content-hash version."""
    profiles = [profile.to_dict() for profile in all_profiles()]
    version = stable_hash({"profiles": profiles})
    return HardwareCapabilitiesResponse(version=version, profiles=profiles)
