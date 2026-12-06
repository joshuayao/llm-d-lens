"""Check guide-specific settings against the resources that will be deployed."""

from __future__ import annotations

import json
import math
from copy import deepcopy
from typing import Any

import yaml

from llm_d_lens.infrastructure import yaml_dumps

from .manifest_facts import _invocation_tokens, _option
from .router_compatibility import compatible_router_values, compose_prefix_routing, configure_slice_routing


def _rdma_device_class(content: dict) -> str | None:
    from llm_d_lens.hardware.resolver import resolve_configuration_profile

    profile = resolve_configuration_profile(content)
    return profile.dranet_device_class if profile else None


def _mapping(text: str) -> dict:
    value = yaml.safe_load(text)
    if not isinstance(value, dict):
        raise ValueError("Router values must be a YAML mapping")
    return value


def _merge(base: dict, overlay: dict) -> dict:
    for key, value in overlay.items():
        if key in {"__proto__", "constructor", "prototype"}:
            raise ValueError("Invalid router values key")
        base[key] = (
            _merge(base[key], value) if isinstance(base.get(key), dict) and isinstance(value, dict) else deepcopy(value)
        )
    return base


def validate_guide_settings(content: dict[str, Any], manifest: str, guide: str) -> None:
    settings = content.get("guideSettings", {})
    if settings is None:
        settings = {}
    if not isinstance(settings, dict) or set(settings) - {"cacheCpuGiB", "rdmaNicCount", "routerValues"}:
        raise ValueError("Unknown Guide settings")
    for key in ("cacheCpuGiB", "rdmaNicCount"):
        value = settings.get(key)
        if value is not None and (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
            or value <= 0
            or (key == "rdmaNicCount" and int(value) != value)
        ):
            raise ValueError(f"Invalid Guide setting {key}")
    capacity = settings.get("cacheCpuGiB")
    nic_count = settings.get("rdmaNicCount")
    if capacity is not None and guide != "tiered-prefix-cache":
        raise ValueError("CPU cache capacity requires a supported offload variant")
    if nic_count is not None and not _rdma_device_class(content):
        raise ValueError("NIC count requires the P/D RDMA variant")
    documents = [doc for doc in yaml.safe_load_all(manifest) if isinstance(doc, dict)]
    servers = [
        container
        for doc in documents
        if doc.get("kind") == "Deployment"
        for container in doc.get("spec", {}).get("template", {}).get("spec", {}).get("containers", [])
        if container.get("name") == "modelserver"
    ]
    if capacity is not None:
        if not servers:
            raise ValueError("CPU cache settings require model servers")
        for container in servers:
            tokens = _invocation_tokens(container, "cache")
            connector = json.loads(_option(tokens, {"--kv-transfer-config"}, "cache") or "{}")
            if connector.get("kv_connector") == "OffloadingConnector":
                if connector.get("kv_connector") != "OffloadingConnector" or connector.get(
                    "kv_connector_extra_config", {}
                ).get("cpu_bytes_to_use") != int(capacity * 1024**3):
                    raise ValueError("CPU cache capacity does not match the native connector")
            else:
                environment = {entry.get("name"): entry.get("value") for entry in container.get("env", [])}
                if (
                    not str(connector.get("kv_connector", "")).startswith("LMCacheConnector")
                    or "LMCACHE_CONFIG_FILE" in environment
                    or float(environment.get("LMCACHE_MAX_LOCAL_CPU_SIZE") or 0) != capacity
                ):
                    raise ValueError("CPU cache capacity does not match LMCache configuration")
    if nic_count is not None:
        requests = [
            request
            for doc in documents
            if doc.get("kind") == "ResourceClaimTemplate"
            for request in doc.get("spec", {}).get("spec", {}).get("devices", {}).get("requests", [])
            if request.get("exactly", {}).get("deviceClassName") == _rdma_device_class(content)
        ]
        if not requests or any(request["exactly"].get("count") != nic_count for request in requests):
            raise ValueError("NIC count does not match the rendered RDMA requests")
    router_values = settings.get("routerValues", "")
    if not isinstance(router_values, str):
        raise ValueError("Router values must be YAML text")
    bundle = (content.get("officialGuide") or {}).get("deploymentBundle")
    if not bundle:
        if content.get("prefixRouting") is not None:
            raise ValueError("Independent prefix routing requires a saved deployment bundle.")
        if router_values.strip():
            raise ValueError("Router settings require a saved deployment bundle")
        return
    layers = {asset["name"]: asset["content"] for asset in bundle["helm"]["values"]}
    if not {"router-base.yaml", "router-guide.yaml", "router-effective.yaml"}.issubset(layers):
        raise ValueError("Deployment bundle requires original and effective router values")
    expected = _merge(_mapping(layers["router-base.yaml"]), _mapping(layers["router-guide.yaml"]))
    if router_values.strip():
        _merge(expected, _mapping(router_values))
    if guide == "precise-prefix-cache-routing":
        sizes = {
            _option(_invocation_tokens(container, "precise"), {"--block-size"}, "precise") for container in servers
        }
        if not servers or len(sizes) != 1 or None in sizes:
            raise ValueError("Precise routing requires one consistent model-server block size")
        size = int(next(iter(sizes)))
        try:
            epp = expected["router"]["epp"]
            key = epp["pluginsConfigFile"]
            plugins = _mapping(epp["pluginsCustomConfig"][key])
            token = next(item for item in plugins["plugins"] if item["type"] == "token-producer")
            index = next(
                item
                for item in plugins["plugins"]
                if item["type"] in {"precise-prefix-cache-producer", "precise-prefix-cache-scorer"}
            )
            token.setdefault("parameters", {})["modelName"] = content["model"]["name"]
            index.setdefault("parameters", {}).setdefault("tokenProcessorConfig", {})["blockSizeTokens"] = size
            epp["pluginsCustomConfig"][key] = yaml_dumps(plugins)
            if epp.get("replicas", 1) != 1:
                raise ValueError("Precise token-load routing requires one EPP replica")
        except (KeyError, StopIteration, TypeError) as error:
            raise ValueError("Precise router plugins are incomplete") from error
    routing = content.get("prefixRouting")
    if routing is not None:
        if not isinstance(routing, bool):
            raise ValueError("Prefix routing must be enabled or disabled.")
        donor = None
        if routing:
            if "router-prefix-source.yaml" not in layers:
                raise ValueError("Prefix routing requires its saved pinned plugin source.")
            donor = _merge(_mapping(layers["router-base.yaml"]), _mapping(layers["router-prefix-source.yaml"]))
        expected = compose_prefix_routing(expected, donor, routing)
    precise_composed = bool((content.get("guideComposition") or {}).get("precisePrefixRouting"))
    if precise_composed and guide != "precise-prefix-cache-routing":
        from .guide_composition import compose_precise_router_values, composition_servers

        if "router-precise-source.yaml" not in layers:
            raise ValueError("Composed precise routing requires its saved pinned plugin source.")
        composed_servers = [container for _, container in composition_servers(documents)]
        sizes = {
            _option(_invocation_tokens(container, "precise"), {"--block-size"}, "precise")
            for container in composed_servers
        }
        if not composed_servers or len(sizes) != 1 or None in sizes:
            raise ValueError("Precise routing requires one consistent model-server block size")
        precise_donor = _merge(_mapping(layers["router-base.yaml"]), _mapping(layers["router-precise-source.yaml"]))
        expected = compose_precise_router_values(
            expected,
            precise_donor,
            model=content["model"]["name"],
            block_size=int(next(iter(sizes))),
        )
    effective = _mapping(layers["router-effective.yaml"])
    expected = compatible_router_values(expected, bundle["helm"]["version"])
    expected = configure_slice_routing(
        expected, (content.get("disaggregatedSet") or {}).get("sliceRouting", "inherit"), bundle["helm"]["version"]
    )
    effective = compatible_router_values(effective, bundle["helm"]["version"])
    # Nested plugin YAML may be serialized differently by js-yaml and PyYAML.
    for values in (expected, effective):
        custom = values.get("router", {}).get("epp", {}).get("pluginsCustomConfig", {})
        for key, value in custom.items():
            if isinstance(value, str):
                custom[key] = yaml.safe_load(value)
    if effective != expected:
        raise ValueError("Effective router values do not match the saved Guide settings and model configuration")


def validate_configuration_extensions(content: dict[str, Any], manifest: str) -> None:
    official = content.get("officialGuide") or {}
    source = official.get("source") or {}
    bundle = official.get("deploymentBundle")
    if bundle is not None:
        from llm_d_lens.deploy.providers.deployment_bundle import validate_deployment_bundle

        validate_deployment_bundle(bundle, source.get("guide"), source.get("commit"))
    validate_guide_settings(content, manifest, source.get("guide", ""))
    composition = content.get("guideComposition")
    if composition:
        from kubernetes.utils.quantity import parse_quantity

        from .guide_composition import composed_cache_config, composition_servers, runtime_probe

        allowed_keys = {"nativeCpuCacheGiB", "precisePrefixRouting"}
        if not isinstance(composition, dict) or not composition or not set(composition) <= allowed_keys:
            raise ValueError("Unsupported Guide composition")
        servers = composition_servers(list(yaml.safe_load_all(manifest)))
        if not servers:
            raise ValueError("Composed configuration requires model servers")
        if "precisePrefixRouting" in composition:
            precise_flag = composition["precisePrefixRouting"]
            if not isinstance(precise_flag, bool):
                raise ValueError("precisePrefixRouting must be a boolean")
            if precise_flag:
                if source.get("guide") not in {
                    "optimized-baseline",
                    "precise-prefix-cache-routing",
                    "pd-disaggregation",
                    "tiered-prefix-cache",
                }:
                    raise ValueError("Unsupported Guide composition")
                for _, server in servers:
                    tokens = _invocation_tokens(server, "composition")
                    if _option(tokens, {"--kv-events-config"}, "composition") is None:
                        raise ValueError("Composed precise routing requires --kv-events-config on model servers")
        if "nativeCpuCacheGiB" in composition:
            if source.get("guide") not in {"optimized-baseline", "precise-prefix-cache-routing", "pd-disaggregation"}:
                raise ValueError("Unsupported Guide composition")
            capacity = composition["nativeCpuCacheGiB"]
            if (
                isinstance(capacity, bool)
                or not isinstance(capacity, (float, int))
                or not math.isfinite(capacity)
                or not 0 < capacity <= 1024
            ):
                raise ValueError("Invalid composed CPU cache budget")
            pd = source.get("guide") == "pd-disaggregation"
            if pd and {w["role"] for w, _ in servers} != {"prefill", "decode"}:
                raise ValueError("P/D composition requires both prefill and decode roles")
            for workload, server in servers:
                connector = json.loads(
                    _option(_invocation_tokens(server, "composition"), {"--kv-transfer-config"}, "composition") or "{}"
                )
                cache = composed_cache_config(connector, pd=pd)
                if pd and runtime_probe(server, connector) not in workload["pod"].get("initContainers", []):
                    raise ValueError("P/D composition requires a matching runtime capability probe")
                if cache.get("kv_connector_extra_config", {}).get("cpu_bytes_to_use") != int(capacity * 1024**3):
                    raise ValueError("Composed cache does not match the saved manifest")
                if parse_quantity(str(server.get("resources", {}).get("requests", {}).get("memory", "0"))) < int(
                    capacity * 1024**3
                ):
                    raise ValueError("Composed cache host memory is not reserved")
