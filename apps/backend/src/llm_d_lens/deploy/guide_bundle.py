"""Build immutable Guide deployment inputs using the backend's pinned stack."""

from __future__ import annotations

import asyncio
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import httpx
import yaml

from llm_d_lens.configuration.guide_settings import _mapping, _merge
from llm_d_lens.configuration.router_compatibility import (
    compatible_router_values,
    compose_prefix_routing,
    configure_slice_routing,
)
from llm_d_lens.infrastructure import yaml_dumps, yaml_dumps_all
from llm_d_lens.versions import router_chart, router_chart_version

from .guide_planning import profile_for_key
from .guide_sources import command_result, fetch_source, github_content_url
from .providers.deployment_bundle import text_checksum, validate_deployment_bundle
from .providers.guide_adapter import set_rendering_model
from .providers.hardware_profile import precise_render_relatives, precise_render_source
from .providers.model_cache_environment import patch_precise_tokenizer, tokenizer_binding_from_pod

ROUTER_PATHS = {
    "optimized-baseline": "optimized-baseline.values.yaml",
    "pd-disaggregation": "pd-disaggregation.values.yaml",
    "tiered-prefix-cache": "tiered-prefix-cache-cpu.values.yaml",
    "precise-prefix-cache-routing": "precise-prefix-cache-routing.values.yaml",
    "predicted-latency-routing": "predicted-latency.values.yaml",
    "predicted-latency-routing-slo": "predicted-latency-slo.values.yaml",
}


def asset(name: str, content: str) -> dict:
    return {"name": name, "content": content, "checksum": text_checksum(content)}


def _needs_render_service(values: dict) -> bool:
    """Whether the Router config renders tokens in a separate Service.

    llm-d v1.0 vLLM discovered tokenization on the model-server pods through
    ``vllm.endpointDiscovery``; v1.1 moved tokenization to a dedicated
    tokenizer pool that the config points at with ``vllm.url``. SGLang has
    always used a dedicated render pool.
    """
    epp = (values.get("router") or {}).get("epp") or {}
    key = epp.get("pluginsConfigFile")
    custom = epp.get("pluginsCustomConfig") or {}
    try:
        document = yaml.safe_load(custom[key])
    except (KeyError, TypeError, yaml.YAMLError):
        return True
    if not isinstance(document, dict):
        return True
    token = next((item for item in document.get("plugins") or [] if item.get("type") == "token-producer"), None)
    if not isinstance(token, dict):
        return True
    vllm = (token.get("parameters") or {}).get("vllm") or {}
    return "endpointDiscovery" not in vllm


async def build_guide_deployment_bundle(
    guide: str,
    manifest: dict,
    model: str,
    accelerator: str,
    block_size=None,
    router_values="",
    prefix_routing=None,
    slice_routing="inherit",
    precise_routing: bool = False,
    latency_mode: str = "routing-only",
    *,
    modelserver_pod: Mapping[str, Any] | None = None,
) -> dict:
    if guide not in ROUTER_PATHS:
        raise ValueError("This Guide does not have a supported deployment bundle.")
    source = manifest["source"]
    local_root = manifest.get("localRoot")

    async def read_source(path):
        if local_root:
            return (Path(local_root) / path).read_text()
        return await fetch_source(
            github_content_url(source["repository"], path, source["commit"]), "application/vnd.github.raw+json"
        )

    async def read_router(selected_guide=guide):
        directory = "predicted-latency-routing" if selected_guide == "predicted-latency-routing-slo" else selected_guide
        profile = profile_for_key(accelerator)
        topology = (profile.deployment.router_topology if profile else None) or "single-host"
        try:
            return await read_source(f"guides/{directory}/router/{topology}/{ROUTER_PATHS[selected_guide]}")
        except httpx.HTTPStatusError as error:
            if error.response.status_code != 404:
                raise
            return await read_source(f"guides/{directory}/router/{ROUTER_PATHS[selected_guide]}")
        except (OSError, ValueError):
            return await read_source(f"guides/{directory}/router/{ROUTER_PATHS[selected_guide]}")

    router_source = guide
    if guide == "predicted-latency-routing" and latency_mode == "slo-aware":
        router_source = "predicted-latency-routing-slo"
    elif latency_mode != "routing-only":
        raise ValueError("Unsupported predicted latency routing mode for this Guide")
    if guide.startswith("predicted-latency-routing") and (
        precise_routing or prefix_routing is True or slice_routing != "inherit"
    ):
        raise ValueError("Predicted latency routing cannot be combined with another router policy")
    base_text, guide_text = await asyncio.gather(
        read_source("guides/recipes/router/base.values.yaml"), read_router(router_source)
    )
    values = _merge(_mapping(base_text), _mapping(guide_text))
    if router_values.strip():
        _merge(values, _mapping(router_values))
    if guide == "precise-prefix-cache-routing":
        epp = values.get("router", {}).get("epp", {})
        key = epp.get("pluginsConfigFile")
        plugins = _mapping(epp.get("pluginsCustomConfig", {}).get(key, ""))
        token = next((item for item in plugins.get("plugins", []) if item.get("type") == "token-producer"), None)
        index = next(
            (
                item
                for item in plugins.get("plugins", [])
                if item.get("type") in {"precise-prefix-cache-producer", "precise-prefix-cache-scorer"}
            ),
            None,
        )
        if token is None or index is None:
            raise ValueError("Precise routing requires token-producer and precise-prefix-cache plugins.")
        if not isinstance(block_size, int) or isinstance(block_size, bool) or block_size <= 0:
            raise ValueError("Precise routing requires an explicit or inherited model-server block size.")
        token.setdefault("parameters", {})["modelName"] = model
        index.setdefault("parameters", {}).setdefault("tokenProcessorConfig", {})["blockSizeTokens"] = block_size
        epp["pluginsCustomConfig"][key] = yaml_dumps(plugins, sort_keys=False)
        if epp.get("replicas", 1) != 1:
            raise ValueError("Precise token-load routing currently requires one EPP replica.")
    routing_assets = []
    if prefix_routing is not None:
        if not isinstance(prefix_routing, bool):
            raise ValueError("Prefix routing must be enabled or disabled.")
        donor = None
        if prefix_routing:
            donor_text = await read_router("optimized-baseline")
            routing_assets.append(asset("router-prefix-source.yaml", donor_text))
            donor = _merge(_mapping(base_text), _mapping(donor_text))
        values = compose_prefix_routing(values, donor, prefix_routing)
    if precise_routing and guide != "precise-prefix-cache-routing":
        from llm_d_lens.configuration.guide_composition import compose_precise_router_values

        precise_text = await read_router("precise-prefix-cache-routing")
        routing_assets.append(asset("router-precise-source.yaml", precise_text))
        precise_donor = _merge(_mapping(base_text), _mapping(precise_text))
        values = compose_precise_router_values(
            values,
            precise_donor,
            model=model,
            block_size=block_size,
        )
    values = compatible_router_values(values, router_chart_version())
    values = configure_slice_routing(values, slice_routing, router_chart_version())
    bundle = {
        "schemaVersion": "guide-deployment-bundle.v1",
        "guide": guide,
        "sourceCommit": source["commit"],
        "helm": {
            "chart": router_chart(),
            "version": router_chart_version(),
            "releaseName": guide,
            "values": [
                asset("router-base.yaml", base_text),
                asset("router-guide.yaml", guide_text),
                *routing_assets,
                asset("router-effective.yaml", yaml_dumps(values, sort_keys=False)),
            ],
        },
        "resources": [],
    }
    if guide == "predicted-latency-routing":
        bundle["predictedLatencyMode"] = latency_mode
    if guide == "precise-prefix-cache-routing":

        async def render_overlay(path: str):
            return await command_result(["kubectl", "kustomize", path], 60)

        def render_failure(result, path: str) -> str:
            detail = result.stderr.strip() or f"kubectl kustomize exited with status {result.returncode}"
            return f"Precise routing tokenizer overlay could not be rendered: {path}: {detail}"

        def rendered_for_model(rendered: str, binding: Mapping[str, Any] | None) -> str:
            documents = [item for item in yaml.safe_load_all(rendered) if isinstance(item, dict)]
            if set_rendering_model(documents, model) == 0:
                raise ValueError("precise routing render source has no vllm launch render container")
            if not any(item.get("kind") == "Service" for item in documents):
                raise ValueError("precise routing render source has no tokenizer Service")
            if binding is not None:
                patch_precise_tokenizer(documents, binding)
            return yaml_dumps_all(documents, sort_keys=False)

        async def render_asset() -> str:
            if not _needs_render_service(values):
                return ""
            if modelserver_pod is None:
                raise ValueError("Precise routing requires the planned modelserver Pod spec")
            binding = tokenizer_binding_from_pod(modelserver_pod, model=model)
            if local_root:
                local_source = precise_render_source(Path(local_root), accelerator)
                if local_source is None:
                    raise ValueError(
                        "Precise routing tokenizer or render source is unavailable in the selected Guide source; "
                        "expected one of: " + ", ".join(precise_render_relatives(accelerator))
                    )
                result = await render_overlay(str(local_source))
                if not result.ok:
                    raise ValueError(render_failure(result, str(local_source)))
                rendered = result.stdout.strip()
                if not rendered:
                    raise ValueError(f"Precise routing tokenizer overlay produced no output: {local_source}")
                return rendered_for_model(rendered, binding)
            tried = []
            for relative in precise_render_relatives(accelerator):
                url = f"https://github.com/{source['repository']}//{relative}?ref={source['commit']}"
                result = await render_overlay(url)
                rendered = result.stdout.strip() if result.ok else ""
                if rendered:
                    return rendered_for_model(rendered, binding)
                reason = result.stderr.strip() if not result.ok else "empty output"
                if not result.ok and not reason:
                    reason = f"exit status {result.returncode}"
                tried.append(f"{relative} ({reason})")
            raise ValueError(
                "Precise routing tokenizer or render source is unavailable at the pinned Guide source: "
                + ", ".join(tried)
            )

        async def read_calibration(name: str) -> str:
            path = f"guides/recipes/router/calibration/{name}"
            try:
                return await read_source(path)
            except (OSError, httpx.HTTPStatusError) as error:
                raise ValueError(
                    "Precise routing calibration assets are unavailable in the selected Guide source: " + path
                ) from error

        rendered, script, job = await asyncio.gather(
            render_asset(),
            read_calibration("calibrate.sh"),
            read_calibration("calibration-peak-throughput.yaml"),
        )
        root = Path(__file__).parent / "providers/guide_overlays/precise-prefix-cache-routing/baseline"
        baseline, overlay = (
            _mapping((root / "service.yaml").read_text()),
            _mapping((root / "kustomization.yaml").read_text()),
        )
        baseline["metadata"]["name"] = overlay.get("namePrefix", "") + baseline["metadata"]["name"]
        for labels in overlay.get("labels", []):
            baseline["metadata"].setdefault("labels", {}).update(labels.get("pairs", {}))
        resources = [asset("baseline.yaml", yaml_dumps(baseline, sort_keys=False))]
        if rendered.strip():
            resources.insert(0, asset("render.yaml", rendered))
        bundle["resources"] = resources
        bundle["calibration"] = [asset("calibrate.sh", script), asset("calibration-peak-throughput.yaml", job)]
    return validate_deployment_bundle(bundle, guide, source["commit"])
