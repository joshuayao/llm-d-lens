"""Offline Hugging Face environment for serving models downloaded by Model Cache."""

from __future__ import annotations

from collections.abc import Mapping
from copy import deepcopy
from typing import Any

from llm_d_lens.configuration.manifest_facts import _invocation_tokens

from .guide_adapter import set_vllm_argument

MODEL_CACHE_MOUNT_PATH = "/model-cache"

_RENDER_OPTIONS = frozenset(
    {
        "enable-auto-tool-choice",
        "tool-call-parser",
        "tool-parser-plugin",
        "reasoning-parser",
        "chat-template",
        "max-model-len",
        "revision",
        "tokenizer",
        "tokenizer-revision",
        "tokenizer-mode",
        "trust-remote-code",
    }
)
_BOOLEAN_RENDER_OPTIONS = frozenset({"enable-auto-tool-choice", "trust-remote-code"})

_HF_OFFLINE_ENVIRONMENT = {"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"}
_MIRRORED_LITERAL_ENVIRONMENT = (
    "HF_HOME",
    "HF_HUB_OFFLINE",
    "TRANSFORMERS_OFFLINE",
    "HF_HUB_DISABLE_XET",
    "HF_ENDPOINT",
    "HTTP_PROXY",
    "HTTPS_PROXY",
    "NO_PROXY",
    "http_proxy",
    "https_proxy",
    "no_proxy",
)
_UPSTREAM_SCRATCH_VOLUME = "hf-cache"
_UPSTREAM_SCRATCH_MOUNT = "/tmp/hf"  # noqa: S108 - upstream's fixed scratch mount, not a local temp file


def model_cache_environment(
    model_source: str, *, mount_path: str = MODEL_CACHE_MOUNT_PATH, cache_mounted: bool = False, offline: bool = True
) -> dict[str, str]:
    """Never allow serving Pods to download models, including legacy online inputs.

    ``offline`` and ``cache_mounted`` remain accepted for existing callers but
    cannot disable offline resolution. Model Cache owns all model downloads.
    """
    del offline, cache_mounted
    if model_source == "auto-cache":
        return {"HF_HOME": mount_path, **_HF_OFFLINE_ENVIRONMENT}
    return dict(_HF_OFFLINE_ENVIRONMENT)


def tokenizer_binding_from_pod(pod: Mapping[str, Any], *, model: str) -> dict[str, Any] | None:
    """Describe how the render/tokenizer pool must mirror the model-server Pod.

    Returns ``None`` when the Pod has no ``modelserver`` container. Without a
    Model Cache volume/mount (Hugging Face download mode) the binding keeps
    ``volume``/``mount`` as ``None`` while still mirroring proxy/credential
    environment; the upstream scratch cache stays untouched.
    """
    containers = [item for item in pod.get("containers") or [] if isinstance(item, Mapping)]
    container = next((item for item in containers if item.get("name") == "modelserver"), None)
    if container is None:
        return None
    volumes = [item for item in pod.get("volumes") or [] if isinstance(item, Mapping)]
    mounts = [item for item in container.get("volumeMounts") or [] if isinstance(item, Mapping)]
    # Source composition and Guide bundles use different names for the same cache mount.
    mount = next((item for item in mounts if item.get("mountPath") == MODEL_CACHE_MOUNT_PATH), None) or next(
        (item for item in mounts if item.get("name") == "model-cache"), None
    )
    volume_name = mount.get("name") if mount else "model-cache"
    volume = next((item for item in volumes if item.get("name") == volume_name), None)
    if (volume is None) != (mount is None):
        raise ValueError("modelserver Model Cache volume and mount must be configured together")
    environment_items = [item for item in container.get("env") or [] if isinstance(item, Mapping)]
    environment = {
        str(item["name"]): deepcopy(dict(item))
        for item in environment_items
        if item.get("name") in _MIRRORED_LITERAL_ENVIRONMENT and ("value" in item or item.get("valueFrom") is not None)
    }
    token = next((item for item in environment_items if item.get("name") == "HF_TOKEN"), None)
    hf_token_literal = None
    if token is None:
        hf_credential_mode = "absent"
    elif "value" in token:
        hf_credential_mode = "literal"
        hf_token_literal = deepcopy(dict(token))
    else:
        secret = (token.get("valueFrom") or {}).get("secretKeyRef") or {}
        hf_credential_mode = "optional" if secret.get("optional") is True else "required"
    args = list(container.get("args") or [])
    shared_path = bool(args) and args[0] == MODEL_CACHE_MOUNT_PATH
    render_arguments = _render_arguments(container) if container.get("command") or args else []
    return {
        "volume": deepcopy(dict(volume)) if volume is not None else None,
        "mount": deepcopy(dict(mount)) if mount is not None else None,
        "environment": environment,
        "hf_token": hf_credential_mode,
        "hf_token_literal": hf_token_literal,
        "model_argument": MODEL_CACHE_MOUNT_PATH if shared_path else model,
        "served_model_name": model if shared_path else None,
        "render_arguments": render_arguments,
    }


def patch_precise_tokenizer(documents: list[dict[str, Any]], binding: Mapping[str, Any]) -> int:
    """Mirror the model-server Model Cache binding onto every render container.

    Returns the number of containers patched and raises when the render source
    has no ``vllm launch render`` container.
    """
    environment = binding.get("environment") or {}
    patched = 0
    for document in documents:
        if not isinstance(document, dict) or document.get("kind") != "Deployment":
            continue
        pod = ((document.get("spec") or {}).get("template") or {}).get("spec") or {}
        for container in pod.get("containers") or []:
            if not isinstance(container, dict):
                continue
            command = [str(item) for item in container.get("command") or []]
            if command[:3] != ["vllm", "launch", "render"]:
                continue
            patched += 1
            args = list(container.get("args") or [])
            if args:
                args[0] = binding["model_argument"]
            else:
                args = [binding["model_argument"]]
            args = _without_render_arguments(args)
            args.extend(binding.get("render_arguments") or [])
            if binding.get("served_model_name"):
                args = set_vllm_argument(args, "served-model-name", binding["served_model_name"])
            container["args"] = args
            values = [item for item in container.get("env") or [] if isinstance(item, dict)]
            for entry in environment.values():
                values = _set_environment(values, entry)
            if "HF_HOME" in environment:
                pod["volumes"] = [
                    item
                    for item in pod.get("volumes") or []
                    if isinstance(item, dict)
                    if item.get("name") != _UPSTREAM_SCRATCH_VOLUME
                ]
                container["volumeMounts"] = [
                    item
                    for item in container.get("volumeMounts") or []
                    if isinstance(item, dict)
                    if item.get("name") != _UPSTREAM_SCRATCH_VOLUME
                    if item.get("mountPath") != _UPSTREAM_SCRATCH_MOUNT
                ]
            if binding.get("hf_token") == "absent":
                values = [item for item in values if item.get("name") != "HF_TOKEN"]
            elif binding.get("hf_token") == "literal":
                literal = binding.get("hf_token_literal")
                if isinstance(literal, Mapping):
                    values = _set_environment(values, literal)
            elif binding.get("hf_token") == "optional":
                for item in values:
                    if item.get("name") != "HF_TOKEN":
                        continue
                    value_from = item.get("valueFrom")
                    if not isinstance(value_from, dict):
                        value_from = item["valueFrom"] = {}
                    secret = value_from.get("secretKeyRef")
                    if not isinstance(secret, dict):
                        secret = value_from["secretKeyRef"] = {}
                    secret["optional"] = True
            container["env"] = values
            if binding.get("volume") is not None and binding.get("mount") is not None:
                volume = deepcopy(binding["volume"])
                mount = deepcopy(binding["mount"])
                old_mounts = [
                    item
                    for item in container.get("volumeMounts") or []
                    if isinstance(item, dict)
                    if item.get("name") == mount["name"]
                    or item.get("mountPath") in {mount["mountPath"], MODEL_CACHE_MOUNT_PATH}
                ]
                container["volumeMounts"] = [
                    item
                    for item in container.get("volumeMounts") or []
                    if isinstance(item, dict)
                    if item.get("name") != mount["name"]
                    if item.get("mountPath") != mount["mountPath"]
                ] + [mount]
                stale_names = {
                    item.get("name") for item in old_mounts if item.get("name") and item.get("name") != volume["name"]
                }
                referenced = {
                    mount_entry.get("name")
                    for pod_container in [*(pod.get("containers") or []), *(pod.get("initContainers") or [])]
                    if isinstance(pod_container, dict)
                    for mount_entry in pod_container.get("volumeMounts") or []
                    if isinstance(mount_entry, dict)
                }
                pod["volumes"] = [
                    item
                    for item in pod.get("volumes") or []
                    if isinstance(item, dict)
                    if item.get("name") != volume["name"]
                    if item.get("name") not in stale_names or item.get("name") in referenced
                ] + [volume]
    if patched == 0:
        raise ValueError("precise routing render source has no vllm launch render container")
    return patched


def _render_option_name(token: str) -> str | None:
    if not token.startswith("--"):
        return None
    name = token[2:].partition("=")[0]
    if name in _RENDER_OPTIONS:
        return name
    if name.startswith("no-") and name[3:] in _BOOLEAN_RENDER_OPTIONS:
        return name[3:]
    return None


def _option_span(tokens: list[Any], index: int, name: str) -> int:
    token = tokens[index]
    if not isinstance(token, str) or "=" in token or index + 1 >= len(tokens):
        return index + 1
    following = tokens[index + 1]
    if name in _BOOLEAN_RENDER_OPTIONS:
        return index + 2 if isinstance(following, str) and following.lower() in {"true", "false"} else index + 1
    return index + 2 if not (isinstance(following, str) and following.startswith("--")) else index + 1


def _render_arguments(container: Mapping[str, Any]) -> list[str]:
    tokens = _invocation_tokens(dict(container), "modelserver")
    result: list[str] = []
    index = 0
    while index < len(tokens):
        token = tokens[index]
        if isinstance(token, str) and (name := _render_option_name(token)) is not None:
            end = _option_span(tokens, index, name)
            result.extend(tokens[index:end])
            index = end
        else:
            index += 1
    return result


def _without_render_arguments(args: list[Any]) -> list[Any]:
    result: list[Any] = []
    index = 0
    while index < len(args):
        token = args[index]
        if isinstance(token, str) and (name := _render_option_name(token)) is not None:
            index = _option_span(args, index, name)
        else:
            result.append(token)
            index += 1
    return result


def _set_environment(items: list[dict[str, Any]], entry: Mapping[str, Any]) -> list[dict[str, Any]]:
    name = entry.get("name")
    replacement = deepcopy(dict(entry))
    if any(item.get("name") == name for item in items):
        return [replacement if item.get("name") == name else item for item in items]
    return [*items, replacement]
