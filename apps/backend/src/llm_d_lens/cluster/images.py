"""Pre-pull llm-d container images onto every cluster node.

A heterogeneous cluster may need the model-server image for each accelerator it
hosts plus the shared llm-d-router images. Pulling them at cluster creation (a
one-shot privileged DaemonSet that runs the host's ``crictl`` through
``nsenter``) avoids a slow lazy pull at first deployment. The DaemonSet stays
running so its per-node readiness can be polled; uninstall removes it.

Router/gateway versions come from the pinned stack profile
(``llm_d_lens.versions``); each model-server image comes from the hardware
profile the accelerator resolves to, never from the caller.
"""

from __future__ import annotations

import contextlib
import json
import os
import shlex
from collections import Counter
from collections.abc import Sequence
from typing import Any

from llm_d_lens.cluster.registry import validate_container_image_ref
from llm_d_lens.hardware.resolver import resolve_by_accelerator_key
from llm_d_lens.infrastructure.kubernetes import DAEMONSET_NOSCHEDULE_TOLERATIONS, scoped_runner
from llm_d_lens.versions import (
    inference_payload_processor_image,
    router_epp_image,
    router_pd_sidecar_image,
)

IMAGES_NAMESPACE = "lens-images"
IMAGES_NAME = "lens-image-puller"
#: BusyBox ships ``nsenter``; the host already has ``crictl`` and the containerd
#: config (including any proxy), so pulls run in the host namespaces.
PULLER_IMAGE = os.environ.get("LENS_IMAGE_PULLER_IMAGE", "busybox:1.36")
DONE_FILE = "/tmp/lens-image-pull-done"  # noqa: S108 - marker inside the puller container
_APPLY_TIMEOUT = 120.0
_QUERY_TIMEOUT = 60.0
#: Large model-server images take many minutes on a slow registry; the default
#: 300 s wait aborted a pull that later succeeded. 30 minutes covers the
#: observed 8 GiB / 16 MB/s pull with headroom.
IMAGE_PREPULL_TIMEOUT_SECONDS = 1800
_IMAGE_PREPULL_TIMEOUT_ENV = "LENS_IMAGE_PREPULL_TIMEOUT_SECONDS"


def prepull_timeout_seconds() -> int:
    """The prepull wait timeout, overridable with ``LENS_IMAGE_PREPULL_TIMEOUT_SECONDS``."""
    raw = os.environ.get(_IMAGE_PREPULL_TIMEOUT_ENV, "").strip()
    try:
        value = int(raw)
    except ValueError:
        return IMAGE_PREPULL_TIMEOUT_SECONDS
    return value if value > 0 else IMAGE_PREPULL_TIMEOUT_SECONDS


#: Longest label the execution view should render for one image reference.
_IMAGE_LABEL_MAX_LENGTH = 44
#: A digest-pinned label keeps this many hex characters.
_IMAGE_DIGEST_HEX_LENGTH = 12
#: Hard cap for the ``@algorithm:<hex>`` suffix so the repository stays visible.
_IMAGE_DIGEST_SUFFIX_MAX_LENGTH = 24
#: Longest per-image failure message carried in the progress item.
_IMAGE_MESSAGE_MAX_LENGTH = 160


def _short_image_digest(digest: str) -> str:
    """``sha256:<64 hex>`` -> ``sha256:<12 hex>``; leave a bare digest short too."""
    value = str(digest or "").strip()
    algorithm, separator, hex_part = value.partition(":")
    if separator and hex_part:
        return f"{algorithm}:{hex_part[:_IMAGE_DIGEST_HEX_LENGTH]}"
    return value[:_IMAGE_DIGEST_HEX_LENGTH]


def _image_prepull_label(image: str, *, include_host: bool = False) -> str:
    """A short, identifiable label for an image reference.

    A digest is shortened to ``@sha256:<12 hex>`` and the repository stays
    visible. The registry host is dropped unless ``include_host`` is set (the
    collision fallback). A still-long reference keeps its last two path
    components and then its tail.
    """
    ref = str(image or "").strip()
    if not ref:
        return ""
    repository, at_sign, digest = ref.partition("@")
    digest_suffix = ""
    if at_sign and digest:
        digest_suffix = f"@{_short_image_digest(digest)}"[:_IMAGE_DIGEST_SUFFIX_MAX_LENGTH]
    if not include_host:
        host, separator, remainder = repository.partition("/")
        if separator and ("." in host or ":" in host or host == "localhost"):
            repository = remainder
    repository_budget = _IMAGE_LABEL_MAX_LENGTH - len(digest_suffix)
    if repository_budget <= 0:
        return (repository + digest_suffix)[-_IMAGE_LABEL_MAX_LENGTH:]
    if len(repository) > repository_budget:
        parts = repository.split("/")
        if len(parts) > 2:
            repository = "/".join(parts[-2:])
        if len(repository) > repository_budget:
            if repository_budget <= 1:
                repository = repository[-repository_budget:]
            else:
                repository = "…" + repository[-(repository_budget - 1) :]
    return repository + digest_suffix


def _image_prepull_labels(names: Sequence[str]) -> list[str]:
    """Labels for ``names``; colliding labels re-add the registry host."""
    labels = [_image_prepull_label(name) for name in names]
    counts = Counter(labels)
    if all(count == 1 for count in counts.values()):
        return labels
    resolved: list[str] = []
    used: set[str] = set()
    for name, label in zip(names, labels, strict=True):
        candidate = label
        if counts[label] > 1 or candidate in used:
            candidate = _image_prepull_label(name, include_host=True)
        if candidate in used:
            base = candidate
            suffix = 2
            while candidate in used:
                tail = f"#{suffix}"
                candidate = f"{base[: _IMAGE_LABEL_MAX_LENGTH - len(tail)]}{tail}"
                suffix += 1
        used.add(candidate)
        resolved.append(candidate)
    return resolved


def image_prepull_progress_items(status: dict[str, Any]) -> list[dict[str, str]]:
    """Per-image progress items for the execution view.

    States map the DaemonSet's per-image readiness to the four values the
    frontend renders: ``ready``, ``pulling`` (the pull is running), ``waiting``
    (a container is still starting or retrying and reports a message) and
    ``failed``. Labels are disambiguated when two images shorten alike. A failed
    item carries a bounded message; nothing here is secret.
    """
    images = [
        entry
        for entry in status.get("images") or []
        if isinstance(entry, dict) and str(entry.get("name") or "").strip()
    ]
    labels = _image_prepull_labels([str(entry.get("name") or "") for entry in images])
    items: list[dict[str, str]] = []
    for entry, label in zip(images, labels, strict=True):
        state = str(entry.get("state") or "pulling")
        if state == "ready":
            normalized = "ready"
        elif state == "failed":
            normalized = "failed"
        elif state == "pulling" and str(entry.get("message") or "").strip():
            normalized = "waiting"
        else:
            normalized = "pulling"
        item = {"label": label, "state": normalized}
        if normalized == "failed":
            message = str(entry.get("message") or "").strip()
            if message:
                item["message"] = message[:_IMAGE_MESSAGE_MAX_LENGTH]
        items.append(item)
    return items


def image_prepull_progress_message(status: dict[str, Any]) -> str:
    """A short aggregate progress line for the execution view."""
    images = status.get("images") or []
    if not images:
        return "Pulling images · waiting for the puller DaemonSet"
    ready = sum(1 for entry in images if entry.get("state") == "ready")
    return f"Pulling images · {ready} of {len(images)} ready"


#: Canonical accelerator name -> hardware profile accelerator key. The profile
#: (loaded from the registry, not a hardcoded file) owns the model-server image.
_ACCELERATOR_PROFILE_KEYS = {
    "nvidia": "nvidia",
    "intel": "xpu",
}

#: The image set last applied per cluster, so a status poll can report which
#: images are being pulled (the DaemonSet itself only reports per-node readiness).
_LAST_IMAGES: dict[str, list[str]] = {}


def _canonical_accelerator(accelerator: str) -> str | None:
    value = str(accelerator or "").lower()
    if "nvidia" in value or "cuda" in value:
        return "nvidia"
    if "intel" in value or "xpu" in value:
        return "intel"
    return None


def gateway_provider_images(provider: str | None) -> list[str]:
    """Controller/data-plane images for a supported Gateway provider.

    Only Istio is selectable today; its version comes from the stack profile.
    """
    from llm_d_lens.versions import gateway_provider_version  # noqa: PLC0415

    if provider == "istio":
        version = gateway_provider_version("istio")
        return [f"docker.io/istio/pilot:{version}", f"docker.io/istio/proxyv2:{version}"]
    return []


def prepull_images(
    accelerators: list[str],
    provider: str | None = None,
    *,
    vllm_image: str | None = None,
) -> list[str]:
    """The images to pre-pull: router + IPP + gateway provider + model server(s)."""
    images = [
        router_epp_image(),
        router_pd_sidecar_image(),
        inference_payload_processor_image(),
        *gateway_provider_images(provider),
    ]
    custom_image = validate_container_image_ref(vllm_image, field="vllmImage")
    if custom_image:
        images.append(custom_image)
    else:
        for accelerator in accelerators:
            canonical = _canonical_accelerator(accelerator)
            key = _ACCELERATOR_PROFILE_KEYS.get(canonical) if canonical else None
            if not key:
                continue
            profile = resolve_by_accelerator_key(key)
            image = profile.deployment.runtime_image if profile else None
            if image:
                images.append(image)
    return list(dict.fromkeys(images))  # de-duplicate, keep order


def _done_file(index: int) -> str:
    return f"{DONE_FILE}-{index}"


def render_image_puller_daemonset(images: list[str], *, namespace: str, name: str, image: str) -> str:
    """Render the privileged DaemonSet that pulls ``images`` per node.

    One container per image, each with its own readiness probe, so the pod's
    container statuses report per-image completion (the pod is Ready only once
    every image is pulled on that node).
    """
    validated_images = [validate_container_image_ref(item, field="images", allow_empty=False) for item in images]
    containers = []
    for index, item in enumerate(validated_images):
        assert item is not None
        done = _done_file(index)
        command = f"nsenter -t 1 -m -u -i -n -p -- crictl pull {shlex.quote(item)} && touch {done} && sleep infinity"
        probe = f"test -f {done} || {{ echo {shlex.quote('image not pulled yet: ' + item)}; exit 1; }}"
        containers.append(
            {
                "name": f"pull-{index}",
                "image": image,
                "securityContext": {"privileged": True},
                "command": ["sh", "-c", command],
                "readinessProbe": {
                    "exec": {"command": ["sh", "-c", probe]},
                    "initialDelaySeconds": 5,
                    "periodSeconds": 5,
                },
            }
        )
    manifest = {
        "apiVersion": "apps/v1",
        "kind": "DaemonSet",
        "metadata": {"name": name, "namespace": namespace, "labels": {"app": name}},
        "spec": {
            "selector": {"matchLabels": {"app": name}},
            "template": {
                "metadata": {"labels": {"app": name}},
                "spec": {
                    "hostPID": True,
                    "tolerations": [dict(t) for t in DAEMONSET_NOSCHEDULE_TOLERATIONS],
                    "containers": containers,
                },
            },
        },
    }
    from llm_d_lens.infrastructure import yaml_dumps  # noqa: PLC0415

    return yaml_dumps(manifest, sort_keys=False)


def _images_from_stored_plan(cluster_id: str) -> list[str]:
    try:
        from llm_d_lens.cluster.guard import load_plan  # noqa: PLC0415

        state = load_plan(cluster_id)
    except Exception:  # noqa: BLE001 - DB-less unit tests or invalid plan must not break status polling
        state = None
    if state is not None:
        plan = state.plan
        if plan.stack.images:
            return list(plan.stack.images)
        return prepull_images(
            [accelerator.vendor for accelerator in plan.accelerators],
            plan.gateway.provider or None,
            vllm_image=plan.stack.vllm_image,
        )
    try:
        from llm_d_lens.cluster.registry import get_cluster  # noqa: PLC0415

        cluster = get_cluster(cluster_id)
    except Exception:  # noqa: BLE001
        cluster = None
    if cluster is not None and cluster.vllm_image:
        return prepull_images([], cluster.gateway_provider, vllm_image=cluster.vllm_image)
    return []


def _images_namespace(cluster_id: str) -> str:
    """The unified lens namespace for this cluster (legacy fallback if no plan)."""
    with contextlib.suppress(Exception):
        from llm_d_lens.cluster.guard import load_plan  # noqa: PLC0415

        state = load_plan(cluster_id)
        if state is not None:
            namespace = state.plan.stack.images_namespace or state.plan.lens_namespace
            if namespace:
                return namespace
    with contextlib.suppress(Exception):
        from llm_d_lens.cluster.registry import get_cluster  # noqa: PLC0415

        cluster = get_cluster(cluster_id)
        if cluster is not None and cluster.lens_namespace:
            return cluster.lens_namespace
    return IMAGES_NAMESPACE


async def start_image_prepull(
    cluster_id: str,
    accelerators: list[str],
    provider: str | None = None,
    *,
    vllm_image: str | None = None,
) -> dict[str, Any]:
    """Apply the puller DaemonSet for the selected accelerators/provider."""
    effective_vllm_image = vllm_image
    if effective_vllm_image is None:
        with contextlib.suppress(Exception):
            from llm_d_lens.cluster.registry import get_cluster  # noqa: PLC0415

            cluster = get_cluster(cluster_id)
            if cluster is not None:
                effective_vllm_image = cluster.vllm_image
    images = prepull_images(accelerators, provider, vllm_image=effective_vllm_image)
    if not images:
        return {"state": "idle", "desired": 0, "ready": 0, "nodes": [], "images": []}
    _LAST_IMAGES[cluster_id] = images
    runner = scoped_runner(cluster_id)
    images_namespace = _images_namespace(cluster_id)
    namespace_manifest = json.dumps({"apiVersion": "v1", "kind": "Namespace", "metadata": {"name": images_namespace}})
    await runner.run(["kubectl", "apply", "-f", "-"], input=namespace_manifest, timeout=_APPLY_TIMEOUT)
    manifest = render_image_puller_daemonset(images, namespace=images_namespace, name=IMAGES_NAME, image=PULLER_IMAGE)
    await runner.run(["kubectl", "apply", "-f", "-"], input=manifest, timeout=_APPLY_TIMEOUT)
    return await image_prepull_status(cluster_id, images=images)


async def image_prepull_status(
    cluster_id: str, *, images: list[str] | None = None, runner: Any | None = None
) -> dict[str, Any]:
    """Read the puller DaemonSet's per-node readiness."""
    resolved_images = images if images is not None else _LAST_IMAGES.get(cluster_id, [])
    if not resolved_images and images is None:
        resolved_images = _images_from_stored_plan(cluster_id)
    runner = runner or scoped_runner(cluster_id)
    result = await runner.run(
        ["kubectl", "get", "daemonset", IMAGES_NAME, "-n", _images_namespace(cluster_id), "-o", "json"],
        timeout=_QUERY_TIMEOUT,
    )
    if result.returncode != 0:
        return {"state": "idle", "desired": 0, "ready": 0, "nodes": [], "images": []}
    desired = int(json.loads(result.stdout).get("status", {}).get("desiredNumberScheduled") or 0)

    pods = await runner.run(
        ["kubectl", "get", "pods", "-n", _images_namespace(cluster_id), "-l", f"app={IMAGES_NAME}", "-o", "json"],
        timeout=_QUERY_TIMEOUT,
    )
    # Per-image readiness, keyed by the container name `pull-<index>`.
    per_image = [{"name": name, "ready": 0, "desired": desired, "state": "pulling"} for name in resolved_images]
    nodes: list[dict[str, Any]] = []
    if pods.returncode == 0:
        for item in json.loads(pods.stdout).get("items", []):
            statuses = {c.get("name"): c for c in item.get("status", {}).get("containerStatuses", [])}
            node_ready = bool(statuses) and all(c.get("ready") for c in statuses.values())
            nodes.append(
                {
                    "node": item.get("spec", {}).get("nodeName"),
                    "phase": item.get("status", {}).get("phase"),
                    "ready": node_ready,
                    "restarts": sum(int(c.get("restartCount") or 0) for c in statuses.values()),
                }
            )
            for index, entry in enumerate(per_image):
                container = statuses.get(f"pull-{index}")
                if container and container.get("ready"):
                    entry["ready"] += 1
                    continue
                if not container:
                    continue
                state = container.get("state") or {}
                waiting = state.get("waiting") or {}
                terminated = state.get("terminated") or {}
                message = waiting.get("message") or waiting.get("reason") or terminated.get("message")
                if message:
                    entry["message"] = str(message)
                # A transient registry/network failure retries; only a repeated
                # failure (CrashLoop) is surfaced.
                if int(container.get("restartCount") or 0) >= 3 and not container.get("ready"):
                    entry["state"] = "failed"
    for entry in per_image:
        if entry["state"] != "failed":
            entry["state"] = "ready" if desired and entry["ready"] >= desired else "pulling"

    if per_image and all(entry["state"] == "ready" for entry in per_image):
        state = "ready"
    elif any(entry["state"] == "failed" for entry in per_image):
        state = "failed"
    else:
        state = "pulling"
    ready = sum(1 for entry in per_image if entry["state"] == "ready")
    return {"state": state, "desired": desired, "ready": ready, "nodes": nodes, "images": per_image}


async def stop_image_prepull(cluster_id: str) -> None:
    """Remove the puller DaemonSet (best effort)."""
    runner = scoped_runner(cluster_id)
    await runner.run(
        ["kubectl", "delete", "daemonset", IMAGES_NAME, "-n", _images_namespace(cluster_id), "--ignore-not-found=true"],
        timeout=_QUERY_TIMEOUT,
    )
