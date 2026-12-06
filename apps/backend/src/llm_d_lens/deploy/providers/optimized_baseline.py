"""Controlled lifecycle adapter for a pinned local optimized-baseline Guide."""

from __future__ import annotations

import asyncio
import re
import shutil
import subprocess
import tempfile
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import yaml

from llm_d_lens.cluster.registry import validate_container_image_ref
from llm_d_lens.configuration.service import CONFIGURATION_OUTPUT_DIR
from llm_d_lens.core.hashing import stable_hash
from llm_d_lens.deploy.data_plane import router_data_plane_args, router_data_plane_effective_values
from llm_d_lens.deploy.providers import deployment_bundle
from llm_d_lens.deploy.providers.deployment_bundle import (
    install_deployment_bundle,
    subprocess_bundle_runner,
    validate_deployment_bundle,
)
from llm_d_lens.deploy.providers.gpu_selection import gpu_device_selectors
from llm_d_lens.deploy.providers.guide_adapter import (
    GuideAdapter,
    GuideDefinition,
    GuideDeploymentArtifact,
    ValidationResult,
    serving_arguments,
    set_vllm_argument,
)
from llm_d_lens.deploy.providers.hardware_profile import active_profile, apply_runtime_class, set_accelerator_request
from llm_d_lens.deploy.providers.model_cache_environment import model_cache_environment
from llm_d_lens.deploy.providers.storage_mount import resolve_mount
from llm_d_lens.deploy.providers.target_node import configured_target_node
from llm_d_lens.infrastructure import yaml_dumps, yaml_dumps_all

CommandRunner = Callable[[list[str]], Awaitable[tuple[int, str, str]]]


@dataclass(frozen=True)
class OptimizedBaselineGuidePolicy:
    """Immutable paths and release identities approved for one local Guide."""

    namespace_prefix: str
    guide_root: Path
    overlay_path: Path
    router_base_values_path: Path
    router_values_path: Path
    neutral_router_values_path: Path
    gateway_mode_values_path: Path
    router_chart: str
    router_chart_version: str
    router_release_name: str
    model_deployment_name: str
    endpoint_service_name: str
    endpoint_service_port: int
    baseline_service_name: str
    baseline_service_port: int
    model_token_file: Path | None = None
    accelerator: str | None = None
    rendered_overlay_root: Path = Path()
    proxy_environment: dict[str, str] = field(default_factory=dict)
    retain_namespace_on_failure: bool = False
    readiness_timeout_seconds: int = 900
    docker_path: Path | None = None
    source_error: str | None = None


class OptimizedBaselineGuideAdapter(GuideAdapter):
    """Deploy the upstream local XPU overlay without reimplementing the Guide."""

    published_manifest_lifecycle = True

    def __init__(
        self,
        definition: GuideDefinition,
        command_runner: CommandRunner,
        *,
        policy: OptimizedBaselineGuidePolicy,
    ) -> None:
        self._definition = definition
        self._command_runner = command_runner
        self._policy = policy
        kubectl_runner = getattr(command_runner, "_kubectl", command_runner)
        self._bundle_command_runner = subprocess_bundle_runner(
            Path(getattr(command_runner, "_helm_path", "helm")),
            Path(getattr(kubectl_runner, "_kubectl_path", "kubectl")),
            getattr(kubectl_runner, "_environment", None),
        )

    def discover(self) -> GuideDefinition:
        return self._definition

    def _gateway_mode_args(self, execution_context: Mapping[str, Any] | None) -> list[str]:
        """Keep the standalone proxy with provider-compatible EPP transport."""
        return router_data_plane_args(execution_context)

    def register_restored_namespace(self, namespace: str) -> None:
        register = getattr(self._command_runner, "register_restored_namespace", None)
        if callable(register):
            register(namespace)

    def validate_inputs(
        self,
        definition: GuideDefinition,
        cluster_snapshot: dict[str, Any],
        overrides: dict[str, Any],
    ) -> ValidationResult:
        if definition.guide_id != self._definition.guide_id:
            return ValidationResult(accepted=False, reasons=["unsupported_guide_mapping"])
        if self._policy.source_error:
            return ValidationResult(accepted=False, reasons=[self._policy.source_error])
        try:
            deployment, _model_name, _runtime = self._deployment_parameters(overrides)
        except (TypeError, ValueError) as error:
            return ValidationResult(accepted=False, reasons=[f"invalid deployment override: {error}"])
        if any(value is not None and value <= 0 for value in deployment.values()):
            return ValidationResult(accepted=False, reasons=["deployment overrides must be positive integers"])
        if deployment["accelerator_count"] != deployment["tensor_parallel_size"]:
            return ValidationResult(
                accepted=False,
                reasons=[
                    "accelerator_count must equal tensor_parallel_size for the registered single-node XPU overlay"
                ],
            )
        # Capacity is advisory: Kubernetes may keep the requested pods Pending.
        required_paths = (
            self._policy.guide_root,
            self._policy.overlay_path,
            self._policy.router_values_path,
        )
        if not all(path.exists() and path.is_relative_to(self._policy.guide_root) for path in required_paths):
            return ValidationResult(accepted=False, reasons=["registered_guide_artifact_missing"])
        return ValidationResult(accepted=True)

    async def render(self, definition: GuideDefinition, overrides: dict[str, Any]) -> GuideDeploymentArtifact:
        if definition.guide_id != self._definition.guide_id:
            raise ValueError("adapter cannot render a different guide")
        if self._policy.source_error:
            raise ValueError(self._policy.source_error)
        deployment, model_id, runtime = self._deployment_parameters(overrides)
        runtime["resolved_mount"] = await resolve_mount(
            overrides.get("runtime") or {},
            cluster_id=overrides.get("_cluster_id"),
            namespace=overrides.get("_deployment_namespace"),
        )
        if runtime["image_mode"] == "build-from-source":
            await self._build_image(runtime["build_source_url"], runtime["image"])
        rendered_overlay = self._render_overlay(deployment, model_id, runtime)
        placement = overrides.get("_placement")
        if placement is not None:
            from llm_d_lens.deploy.providers.target_node import apply_placement

            manifest = rendered_overlay / "manifest.yaml"
            placed, _ = apply_placement(manifest.read_text(encoding="utf-8"), placement)
            manifest.write_text(placed, encoding="utf-8")
        contents = {
            "overlay": _tree_checksum(self._policy.overlay_path),
            "router_values": self._policy.router_values_path.read_text(encoding="utf-8"),
        }
        manifest_checksum = stable_hash(contents)
        return GuideDeploymentArtifact(
            guide_id=definition.guide_id,
            artifact_hash=stable_hash(
                {
                    "guide": definition.content_hash,
                    "source_ref": definition.source_ref,
                    "manifest_checksum": manifest_checksum,
                    "overrides": overrides,
                    "rendered_overlay": str(rendered_overlay),
                }
            ),
            manifest_ref=str(rendered_overlay),
            values_checksum=stable_hash({"overrides": overrides}),
            source_ref=definition.source_ref,
            guide_content_hash=definition.content_hash,
            manifest_checksum=manifest_checksum,
            deployment_contract={
                "routerProfile": overrides.get("routerProfile", "optimized-baseline"),
                "placementApplied": placement is not None,
                # llm-d router data plane: non-evaluation deployments run no proxy
                # and are reached through the cluster's shared Gateway;
                # evaluation-owned deployments keep their own proxy (see deploy()).
                "data_plane_kind": "llm-d-router",
            },
        )

    async def install_published_router(
        self, artifact: GuideDeploymentArtifact, execution_context: dict[str, Any]
    ) -> None:
        """Install the routed data plane before an exact published manifest is applied."""
        namespace = self._namespace(execution_context)
        provenance = execution_context.get("provenance")
        cluster_id = provenance.get("cluster_server_id") if isinstance(provenance, Mapping) else None
        environment, kubectl_path = deployment_bundle.adapter_kubectl_context(self)
        strip_rbac = await deployment_bundle.resolve_helm_rbac_mode(
            namespace,
            cluster_id=cluster_id,
            environment=environment,
            kubectl_path=kubectl_path,
        )
        profile = artifact.deployment_contract.get("routerProfile", "optimized-baseline")
        bundle = artifact.deployment_contract.get("deploymentBundle")
        if bundle is not None:
            validate_deployment_bundle(bundle, artifact.guide_id, str(artifact.source_ref or ""))
            manifest_ref = Path(artifact.manifest_ref or "").resolve()
            output_root = (manifest_ref if manifest_ref.is_dir() else manifest_ref.parent) / "deployment-bundle"
            saved_effective = bundle["helm"]["values"][-1]["content"]
            base_values = (
                saved_effective
                if profile == "optimized-baseline" or bundle.get("frozen")
                else self._profiled_router_values_content(saved_effective, profile)
            )
            effective_values = router_data_plane_effective_values(base_values, execution_context)
            result = await install_deployment_bundle(
                bundle,
                guide=artifact.guide_id,
                source_commit=str(artifact.source_ref or ""),
                namespace=namespace,
                command_runner=self._bundle_command_runner,
                output_root=output_root,
                effective_values_content=effective_values,
                effective_values_name=f"router-effective-{profile}.yaml",
                strip_metrics_auth_rbac=strip_rbac,
            )
            execution_context.update(result)
            return
        values = self._router_values_for_profile(profile, Path(artifact.manifest_ref or "").resolve())
        command = [
            "helm",
            "upgrade",
            "--install",
            self._policy.router_release_name,
            self._policy.router_chart,
            "--namespace",
            namespace,
            "--version",
            self._policy.router_chart_version,
            "--values",
            str(self._policy.router_base_values_path),
            "--values",
            str(values),
            *self._gateway_mode_args(execution_context),
        ]
        if strip_rbac:
            helm_bin = getattr(self._command_runner, "_helm_path", "helm")
            with deployment_bundle.helm_metrics_auth_post_renderer(namespace, helm_bin=helm_bin) as post_renderer:
                status, stdout, stderr = await self._command_runner([*command, *post_renderer.helm_args()])
        else:
            status, stdout, stderr = await self._command_runner(command)
        if status != 0:
            raise RuntimeError((stderr or stdout or "Router deployment failed").strip())

    async def deploy(self, artifact: GuideDeploymentArtifact, execution_context: dict[str, Any]) -> dict[str, Any]:
        from llm_d_lens.deploy.providers.kubernetes import ensure_namespace_accessible

        self._validate_artifact(artifact)
        namespace = self._namespace(execution_context)
        rendered_overlay = Path(artifact.manifest_ref or "").resolve()
        await ensure_namespace_accessible(self._command_runner, namespace)
        deployment_policy = execution_context.get("deployment_policy") or {}
        model_secret = deployment_policy.get("model_secret") or {}
        model_token = execution_context.get("model_token")
        if model_token:
            create_secret = getattr(self._command_runner, "create_model_secret_from_token", None)
            if not callable(create_secret):
                raise RuntimeError("registered guide runner cannot provision the supplied model token")
            await create_secret(namespace, model_token)
        elif model_secret.get("mode") == "existing-secret":
            copy_secret = getattr(self._command_runner, "copy_model_secret", None)
            if not callable(copy_secret):
                raise RuntimeError("registered guide runner cannot copy the selected model secret")
            await copy_secret(
                namespace,
                str(model_secret.get("sourceNamespace") or ""),
                str(model_secret.get("sourceName") or ""),
            )
        elif (
            model_secret.get("mode") == "host"
            and self._policy.model_token_file
            and not self._deployment_parameters_from_artifact(artifact).get("mount_path")
        ):
            create_secret = getattr(self._command_runner, "create_model_secret", None)
            if not callable(create_secret):
                raise RuntimeError("registered guide runner cannot provision the required model secret")
            await create_secret(namespace, self._policy.model_token_file)
        provenance = execution_context.get("provenance")
        cluster_id = provenance.get("cluster_server_id") if isinstance(provenance, Mapping) else None
        environment, kubectl_path = deployment_bundle.adapter_kubectl_context(self)
        strip_rbac = await deployment_bundle.resolve_helm_rbac_mode(
            namespace,
            cluster_id=cluster_id,
            environment=environment,
            kubectl_path=kubectl_path,
        )
        helm_command = [
            "helm",
            "upgrade",
            "--install",
            self._policy.router_release_name,
            self._policy.router_chart,
            "--namespace",
            namespace,
            "--version",
            self._policy.router_chart_version,
            "--values",
            str(self._policy.router_base_values_path),
            "--values",
            str(
                self._router_values_for_profile(
                    artifact.deployment_contract.get("routerProfile", "optimized-baseline"),
                    rendered_overlay,
                )
            ),
            *self._gateway_mode_args(execution_context),
        ]
        if strip_rbac:
            helm_bin = getattr(self._command_runner, "_helm_path", "helm")
            with deployment_bundle.helm_metrics_auth_post_renderer(namespace, helm_bin=helm_bin) as post_renderer:
                status, stdout, stderr = await self._command_runner([*helm_command, *post_renderer.helm_args()])
        else:
            status, stdout, stderr = await self._command_runner(helm_command)
        if status != 0:
            raise RuntimeError((stderr or stdout or "registered guide deployment failed").strip())
        status, stdout, stderr = await self._command_runner(
            ["kubectl", "apply", "--namespace", namespace, "--kustomize", str(rendered_overlay)]
        )
        if status != 0:
            raise RuntimeError((stderr or stdout or "registered guide deployment failed").strip())
        execution = {"namespace": namespace, "artifact_hash": artifact.artifact_hash}
        take_evidence_refs = getattr(self._command_runner, "take_evidence_refs", None)
        if callable(take_evidence_refs):
            execution["evidence_refs"] = take_evidence_refs()
        return execution

    def _router_values_for_profile(self, profile: str, rendered_overlay: Path) -> Path:
        """Resolve full/neutral/ablation EPP policy values without mutating the upstream Guide."""
        if profile in {"router-neutral", "router-round-robin"}:
            return self._policy.neutral_router_values_path
        if profile == "optimized-baseline":
            return self._policy.router_values_path
        if profile not in {"load-only", "affinity-only"}:
            raise ValueError(f"unsupported optimized-baseline router profile: {profile}")
        if not rendered_overlay.is_dir() or not rendered_overlay.is_relative_to(
            self._policy.rendered_overlay_root.resolve()
        ):
            raise ValueError("router ablation values must be generated inside the rendered deployment overlay")
        content = self._profiled_router_values_content(
            self._policy.router_values_path.read_text(encoding="utf-8"),
            profile,
        )
        target = rendered_overlay / f"router-{profile}.values.yaml"
        target.write_text(content, encoding="utf-8")
        return target

    @staticmethod
    def _profiled_router_values_content(content: str, profile: str) -> str:
        values = yaml.safe_load(content)
        if not isinstance(values, dict):
            raise ValueError("optimized-baseline Router values must be a YAML mapping")
        epp = ((values or {}).get("router") or {}).get("epp") or {}
        if profile in {"router-neutral", "router-round-robin"}:
            generated_name = "router-neutral-plugins.yaml"
            epp["pluginsConfigFile"] = generated_name
            epp["pluginsCustomConfig"] = {
                generated_name: yaml_dumps(
                    {
                        "apiVersion": "llm-d.ai/v1alpha1",
                        "kind": "EndpointPickerConfig",
                        "plugins": [{"type": "random-picker"}],
                        "schedulingProfiles": [
                            {
                                "name": "default",
                                "plugins": [{"pluginRef": "random-picker"}],
                            }
                        ],
                    },
                    sort_keys=False,
                )
            }
            return yaml_dumps(values, sort_keys=False)
        if profile not in {"load-only", "affinity-only"}:
            raise ValueError(f"unsupported optimized-baseline router profile: {profile}")
        custom = epp.get("pluginsCustomConfig") or {}
        config_name = epp.get("pluginsConfigFile")
        if not config_name or not isinstance(custom.get(config_name), str):
            raise ValueError("optimized-baseline router values do not contain the configured EPP plugin document")
        plugin_document = yaml.safe_load(custom[config_name])
        plugins = plugin_document.get("plugins") or []
        profiles = plugin_document.get("schedulingProfiles") or []
        keep_types = (
            {"inflight-load-producer", "token-load-scorer"}
            if profile == "load-only"
            else {"approx-prefix-cache-producer", "inflight-load-producer", "prefix-cache-affinity-filter"}
        )
        plugin_document["plugins"] = [item for item in plugins if item.get("type") in keep_types]
        kept_names = {item.get("name") or item.get("type") for item in plugin_document["plugins"]}
        for scheduling_profile in profiles:
            scheduling_profile["plugins"] = [
                item for item in scheduling_profile.get("plugins") or [] if item.get("pluginRef") in kept_names
            ]
        generated_name = f"optimized-baseline-{profile}-plugins.yaml"
        epp["pluginsConfigFile"] = generated_name
        epp["pluginsCustomConfig"] = {generated_name: yaml_dumps(plugin_document, sort_keys=False)}
        return yaml_dumps(values, sort_keys=False)

    @staticmethod
    def _deployment_parameters_from_artifact(artifact: GuideDeploymentArtifact) -> dict[str, Any]:
        manifest_ref = Path(artifact.manifest_ref or "")
        if not manifest_ref.is_dir():
            return {}
        patch = manifest_ref / "patch-vllm.yaml"
        if not patch.is_file():
            return {}
        try:
            return {"mount_path": "/model-cache" if "/model-cache" in patch.read_text(encoding="utf-8") else ""}
        except OSError:
            return {}

    def _register_published_deployments(self, namespace: str, contract: dict[str, Any]) -> None:
        register = getattr(self._command_runner, "register_published_deployments", None)
        if callable(register) and contract.get("readinessDeployments"):
            register(namespace, contract["readinessDeployments"])

    async def readiness(self, execution: dict[str, Any]) -> ValidationResult:
        namespace = str(execution["namespace"])
        timeout = f"--timeout={self._policy.readiness_timeout_seconds}s"
        artifact = execution.get("_artifact")
        contract = artifact.deployment_contract if isinstance(artifact, GuideDeploymentArtifact) else {}
        self._register_published_deployments(namespace, contract)
        for name in contract.get("readinessDeployments", [self._policy.model_deployment_name]):
            # Kustomize apply and rollout status use separate API requests.  A
            # newly created Deployment may briefly be invisible to the latter,
            # so absorb that narrow race without hiding genuine rollout errors.
            for attempt in range(10):
                status, stdout, stderr = await self._command_runner(
                    [
                        "kubectl",
                        "rollout",
                        "status",
                        f"deployment/{name}",
                        "--namespace",
                        namespace,
                        timeout,
                    ]
                )
                message = (stderr or stdout or "deployment_not_ready").strip()
                normalized = message.lower()
                transient_not_found = "deployments.apps" in normalized and "not found" in normalized
                if status == 0 or not transient_not_found or attempt == 9:
                    break
                await asyncio.sleep(1)
            if status != 0:
                return ValidationResult(accepted=False, reasons=[message])
        endpoint_url = (
            f"http://{self._policy.endpoint_service_name}.{namespace}.svc.cluster.local:"
            f"{self._policy.endpoint_service_port}"
        )
        baseline = contract.get("endpoint", {})
        baseline_endpoint_url = (
            f"{baseline.get('protocol', 'http')}://"
            f"{baseline.get('serviceName', self._policy.baseline_service_name)}.{namespace}.svc:"
            f"{baseline.get('port', self._policy.baseline_service_port)}"
        )
        execution["endpoint_url"] = endpoint_url
        execution["baseline_endpoint_url"] = baseline_endpoint_url
        execution["endpoint_classification"] = "routed_guide_endpoint"
        return ValidationResult(accepted=True)

    async def diagnostics(self, execution: dict[str, Any]) -> dict[str, Any]:
        namespace = str(execution["namespace"])

        async def capture(command: list[str]) -> str:
            status, stdout, stderr = await self._command_runner(command)
            return (stdout if status == 0 else stderr).strip()

        pods = await capture(["kubectl", "get", "pods", "--namespace", namespace, "-o", "wide"])
        events = await capture(["kubectl", "get", "events", "--namespace", namespace, "--sort-by=.lastTimestamp"])
        logs = await capture(
            [
                "kubectl",
                "logs",
                "--namespace",
                namespace,
                "-l",
                "llm-d.ai/role=decode",
                "-c",
                "modelserver",
                "--tail=120",
            ]
        )
        return {
            "namespace": namespace,
            "pods": pods,
            "events": events,
            "modelserver_logs": logs,
            **self._router_reproducibility(execution),
            "captured_at": datetime.now(UTC).isoformat(),
        }

    @staticmethod
    def _router_reproducibility(execution: dict[str, Any]) -> dict[str, Any]:
        return {
            key: value
            for key, value in execution.items()
            if key.startswith("router_effective_") or key.startswith("router_rendered_")
        }

    async def stop(self, execution: dict[str, Any], artifact: GuideDeploymentArtifact) -> dict[str, Any]:
        namespace = str(execution["namespace"])
        self._register_published_deployments(namespace, artifact.deployment_contract)
        results = []
        for name in artifact.deployment_contract.get("readinessDeployments", [self._policy.model_deployment_name]):
            results.append(
                await self._command_runner(
                    [
                        "kubectl",
                        "scale",
                        f"deployment/{name}",
                        "--namespace",
                        namespace,
                        "--replicas=0",
                    ]
                )
            )
        return {
            "stopped": all(status == 0 for status, _, _ in results),
            "output": "\n".join(stdout for _, stdout, _ in results),
            "error": "\n".join(stderr for _, _, stderr in results if stderr) or None,
        }

    async def rollback(self, execution: dict[str, Any], artifact: GuideDeploymentArtifact) -> dict[str, Any]:
        namespace = str(execution["namespace"])
        status, stdout, stderr = await self._command_runner(
            ["helm", "uninstall", self._policy.router_release_name, "--namespace", namespace]
        )
        return {"rolled_back": status == 0, "output": stdout, "error": stderr or None}

    async def cleanup(
        self, execution: dict[str, Any], artifact: GuideDeploymentArtifact, *, force: bool = False
    ) -> dict[str, Any]:
        namespace = str(execution["namespace"])
        if self._policy.retain_namespace_on_failure and not force:
            return {"cleaned_up": False, "retained": True, "output": "", "error": None}
        release = str(execution.get("router_release_name") or self._policy.router_release_name or "")
        helm_error: str | None = None
        if release:
            # Uninstall the Router release before deleting the namespace. Helm
            # owns cluster-scoped Router RBAC (e.g. <release>-<namespace>-epp);
            # deleting only the namespace leaves those objects behind.
            try:
                helm_status, helm_stdout, helm_stderr = await self._command_runner(
                    ["helm", "uninstall", release, "--namespace", namespace]
                )
            except (FileNotFoundError, OSError, TimeoutError) as error:
                helm_error = f"Router Helm release cleanup failed: {error}"
            else:
                if helm_status != 0:
                    helm_detail = (helm_stderr or helm_stdout or "").strip()
                    if "not found" not in helm_detail.lower():
                        helm_error = helm_detail or "Router Helm release cleanup failed"
        status, stdout, stderr = await self._command_runner(
            ["kubectl", "delete", "namespace", namespace, "--ignore-not-found=true"]
        )
        error = helm_error or stderr or None
        return {"cleaned_up": status == 0 and helm_error is None, "output": stdout, "error": error}

    def remove_rendered_overlay(self, artifact: GuideDeploymentArtifact) -> bool:
        """Remove a deployment-owned overlay without touching the upstream Guide."""
        rendered_overlay = Path(artifact.manifest_ref or "").resolve()
        root = self._policy.rendered_overlay_root.resolve()
        if (
            not rendered_overlay.is_dir()
            or not rendered_overlay.is_relative_to(root)
            or not rendered_overlay.name.startswith("llm-d-bench-")
        ):
            return False
        shutil.rmtree(rendered_overlay)
        return True

    def _validate_artifact(self, artifact: GuideDeploymentArtifact) -> None:
        if artifact.guide_id != self._definition.guide_id:
            raise ValueError("artifact guide identity does not match registered adapter")
        source_matches = artifact.source_ref == self._definition.source_ref
        content_matches = artifact.guide_content_hash == self._definition.content_hash
        if not source_matches or not content_matches:
            raise ValueError("guide source drift detected before deployment")
        rendered_overlay = Path(artifact.manifest_ref or "").resolve()
        if not rendered_overlay.is_dir() or not rendered_overlay.is_relative_to(
            self._policy.rendered_overlay_root.resolve()
        ):
            raise ValueError("artifact manifest reference is outside the rendered overlay allowlist")
        current_checksum = stable_hash(
            {
                "overlay": _tree_checksum(self._policy.overlay_path),
                "router_values": self._policy.router_values_path.read_text(encoding="utf-8"),
            }
        )
        if artifact.manifest_checksum != current_checksum:
            raise ValueError("artifact manifest content drift detected before deployment")

    def _render_overlay(self, deployment: dict[str, int | None], model_id: str, runtime: dict[str, Any]) -> Path:
        image = runtime["image"]
        resolved_mount = runtime.get("resolved_mount")
        # The registered storage volume's read-only flag can flip the effective
        # source (see storage_mount.resolve_mount), so derive it from the resolved
        # mount when present rather than the requested runtime.modelSource.
        active_model_source = resolved_mount["model_source"] if resolved_mount else runtime["model_source"]
        cache_mounted = resolved_mount is not None or bool(runtime["mount_host_path"])
        served_model = (
            resolved_mount["mount_path"]
            if resolved_mount and active_model_source == "shared-path"
            else runtime["mounted_model_path"] or model_id
        )
        overlay_hash = stable_hash(
            {
                "guide": self._definition.content_hash,
                "deployment": deployment,
                "model_id": model_id,
                "runtime": runtime,
            }
        )
        self._policy.rendered_overlay_root.mkdir(parents=True, exist_ok=True)
        rendered_overlay = Path(
            tempfile.mkdtemp(prefix=f"llm-d-bench-{overlay_hash}-", dir=self._policy.rendered_overlay_root)
        )
        result = subprocess.run(
            [
                str(getattr(self._command_runner, "_kubectl_path", "kubectl")),
                "kustomize",
                str(self._policy.overlay_path),
            ],
            capture_output=True,
            text=True,
            timeout=60,
            check=True,
        )
        documents = [item for item in yaml.safe_load_all(result.stdout) if isinstance(item, dict)]
        profile = active_profile(self._policy.accelerator)
        if profile is None:
            raise ValueError("Deployment hardware profile is unresolved")
        claims = {item["metadata"]["name"]: item for item in documents if item.get("kind") == "ResourceClaimTemplate"}
        workload_names = []
        for workload in documents:
            if workload.get("kind") != "Deployment":
                continue
            pod = workload["spec"]["template"]["spec"]
            container = next((item for item in pod.get("containers", []) if item.get("name") == "modelserver"), None)
            if container is None:
                continue
            workload_names.append(workload["metadata"]["name"])
            workload["spec"]["replicas"] = deployment["replicas"]
            container["image"] = image
            args = container.setdefault("args", [])
            options = {
                "tensor-parallel-size": deployment["tensor_parallel_size"],
                "max-model-len": deployment["max_model_len"],
                "max-num-seqs": deployment["max_num_seqs"],
                **(runtime.get("serving_arguments") or {}),
            }
            custom_parameters = [
                item for item in runtime.get("custom_parameters") or [] if item.get("target") in {"decode", "both"}
            ]
            shell = bool(args and "vllm serve" in args[0])
            if shell:
                import shlex

                from llm_d_lens.deploy.providers.helm_kustomize import HelmKustomizeGuideAdapter

                command = re.sub(
                    r"(vllm serve\s+)([^\s]+)", lambda match: match[1] + shlex.quote(served_model), args[0], count=1
                )
                for key, value in options.items():
                    if value is not None:
                        command = HelmKustomizeGuideAdapter._set_shell_argument(command, key, value)
                for item in custom_parameters:
                    if item.get("kind") == "argument":
                        command = HelmKustomizeGuideAdapter._set_shell_argument(command, item["name"], item["value"])
                args[0] = command
            else:
                if not args:
                    args.append(served_model)
                elif args[0] == "serve":
                    args[1] = served_model
                else:
                    args[0] = served_model
                for key, value in options.items():
                    if value is None:
                        continue
                    args = set_vllm_argument(args, key, value)
                for item in custom_parameters:
                    if item.get("kind") == "argument":
                        args = set_vllm_argument(args, item["name"], item["value"])
                container["args"] = args
            claim = next(
                (
                    claims.get(item.get("resourceClaimTemplateName"))
                    for item in pod.get("resourceClaims", [])
                    if claims.get(item.get("resourceClaimTemplateName"))
                    and any(
                        request.get("exactly", {}).get("deviceClassName") in profile.device_classes
                        for request in claims[item["resourceClaimTemplateName"]]["spec"]["spec"]["devices"]["requests"]
                    )
                ),
                None,
            )
            set_accelerator_request(container, claim, deployment["accelerator_count"], accelerator=profile.id)
            apply_runtime_class(pod, accelerator=profile.id)
            selectors = gpu_device_selectors(accelerator=profile.id)
            if selectors and claim:
                for request in claim["spec"]["spec"]["devices"]["requests"]:
                    if request.get("exactly", {}).get("deviceClassName") in profile.device_classes:
                        request["exactly"].setdefault("selectors", []).extend(selectors)
            pod.setdefault("nodeSelector", {}).update(profile.deployment.node_selector)
            if configured_target_node():
                pod["nodeSelector"]["kubernetes.io/hostname"] = configured_target_node()
            environment = {
                **(runtime.get("environment") or {}),
                **{item["name"]: item["value"] for item in custom_parameters if item.get("kind") == "environment"},
                **model_cache_environment(active_model_source, cache_mounted=cache_mounted),
            }
            for name, value in environment.items():
                entries = container.setdefault("env", [])
                entries[:] = [item for item in entries if item.get("name") != name]
                entries.append({"name": name, "value": str(value)})
            if resolved_mount or runtime["mount_host_path"]:
                volume = (
                    resolved_mount["volume_source"]
                    if resolved_mount
                    else {"hostPath": {"path": runtime["mount_host_path"], "type": "DirectoryOrCreate"}}
                )
                mount_path = resolved_mount["mount_path"] if resolved_mount else "/model-cache"
                pod.setdefault("volumes", []).append({"name": "model-cache", **volume})
                container.setdefault("volumeMounts", []).append(
                    {
                        "name": "model-cache",
                        "mountPath": mount_path,
                        "readOnly": resolved_mount["read_only"]
                        if resolved_mount
                        else active_model_source == "shared-path",
                    }
                )
        if not workload_names:
            raise ValueError("Selected overlay has no model-server Deployment")
        self._policy = replace(self._policy, model_deployment_name=workload_names[0])
        guide = getattr(self._command_runner, "_guide", None)
        if guide is not None:
            self._command_runner._guide = replace(guide, readiness_deployment_name=workload_names[0])
        (rendered_overlay / "manifest.yaml").write_text(yaml_dumps_all(documents, sort_keys=False), encoding="utf-8")
        (rendered_overlay / "kustomization.yaml").write_text("resources:\n  - manifest.yaml\n", encoding="utf-8")
        return rendered_overlay.resolve()

    def _deployment_parameters(self, overrides: dict[str, Any]) -> tuple[dict[str, int | None], str, dict[str, Any]]:
        """Map Configuration content to the registered Guide's render parameters."""
        model = overrides.get("model")
        decode = overrides.get("decode")
        if not isinstance(model, dict) or not isinstance(model.get("name"), str) or not model["name"]:
            raise ValueError("configuration content requires model.name")
        if not isinstance(decode, dict):
            raise ValueError("optimized-baseline configuration requires decode values")
        runtime = overrides.get("runtime")
        if not isinstance(runtime, dict):
            raise ValueError("configuration content requires runtime.image")
        source_document = self._configuration_source_document(runtime)
        source_content = source_document.get("deployable_configuration", source_document) if source_document else None
        if source_content is not None:
            if not isinstance(source_content, dict):
                raise ValueError("configuration source must contain a deployable configuration object")
            source_content = source_content.get("content", source_content)
            if not isinstance(source_content, dict):
                raise ValueError("configuration source content must be an object")
            model = source_content.get("model")
            decode = source_content.get("decode")
            if not isinstance(model, dict) or not isinstance(model.get("name"), str) or not model["name"]:
                raise ValueError("configuration source requires content.model.name")
            if not isinstance(decode, dict):
                raise ValueError("configuration source requires content.decode")
        image = runtime.get("image")
        image_mode = runtime.get("imageMode")
        if not isinstance(image, str) or not image or not isinstance(image_mode, str):
            raise ValueError("runtime.image and runtime.imageMode are required")
        image = validate_container_image_ref(image, field="runtime.image", allow_empty=False) or ""
        build_source_url = runtime.get("buildSourceUrl")
        mount_path = runtime.get("mountPath", "")
        model_source = runtime.get("modelSource") or ("shared-path" if mount_path else "huggingface")
        if not isinstance(mount_path, str):
            raise ValueError("runtime.mountPath must be a string")
        if mount_path and (not mount_path.startswith("/") or "\n" in mount_path or "\r" in mount_path):
            raise ValueError("runtime.mountPath must be an absolute host path")
        if image_mode == "build-from-source":
            if not isinstance(build_source_url, str) or not re.fullmatch(
                r"https?://[^\s]+(?:\.git)?", build_source_url
            ):
                raise ValueError("runtime.buildSourceUrl must be an HTTP(S) Git URL")
        elif image_mode != "use-upstream-image":
            raise ValueError("runtime.imageMode must be use-upstream-image or build-from-source")
        replicas = decode.get("replicaCount")
        tensor_parallel_size = decode.get("tensorParallelSize")
        if isinstance(replicas, bool) or not isinstance(replicas, int):
            raise ValueError("decode.replicaCount must be an integer")
        if isinstance(tensor_parallel_size, bool) or not isinstance(tensor_parallel_size, int):
            raise ValueError("decode.tensorParallelSize must be an integer")
        return (
            {
                "replicas": replicas,
                "tensor_parallel_size": tensor_parallel_size,
                "accelerator_count": tensor_parallel_size,
                "max_num_seqs": _optional_positive_integer(decode, "maxNumSeqs"),
                "max_model_len": _optional_positive_integer(decode, "maxModelLen"),
            },
            model["name"],
            {
                "image": image,
                "image_mode": image_mode,
                "build_source_url": build_source_url or "",
                "mount_host_path": mount_path,
                "mounted_model_path": "/model-cache" if mount_path and model_source == "shared-path" else "",
                "model_source": model_source,
                "configuration_source_document": source_document,
                "serving_arguments": serving_arguments(model, decode),
                "custom_parameters": (source_content if source_content is not None else overrides).get(
                    "customParameters"
                )
                or [],
                "environment": (
                    dict(runtime.get("environment")) if isinstance(runtime.get("environment"), dict) else {}
                ),
                "official_guide": overrides.get("officialGuide")
                if isinstance(overrides.get("officialGuide"), dict)
                else None,
            },
        )

    def _configuration_source_document(self, runtime: dict[str, Any]) -> dict[str, Any] | None:
        source = runtime.get("configurationSource")
        if source is None:
            return None
        if not isinstance(source, dict):
            raise ValueError("runtime.configurationSource must be an object")
        mode = source.get("mode")
        if mode == "suggested-yaml":
            file_path = source.get("filePath")
            expected_path = (self._policy.overlay_path / "patch-vllm.yaml").resolve()
            if (
                file_path
                != "llm-d/" + str((self._policy.overlay_path / "patch-vllm.yaml").relative_to(self._policy.guide_root))
                or not expected_path.is_file()
            ):
                raise ValueError("suggested deployment YAML is not available from the registered Guide")
            return None
        if mode == "generated-file":
            file_path = source.get("filePath")
            if not isinstance(file_path, str) or not file_path.startswith("/configs/"):
                raise ValueError("generated configuration source must use a controlled /configs path")
            file_name = file_path.removeprefix("/configs/")
            if not file_name or ".." in Path(file_name).parts or Path(file_name).is_absolute():
                raise ValueError("generated configuration source path is invalid")
            path = (CONFIGURATION_OUTPUT_DIR / file_name).resolve()
            if not path.is_relative_to(CONFIGURATION_OUTPUT_DIR.resolve()) or not path.is_file():
                raise ValueError("generated configuration source was not found")
            raw = path.read_text(encoding="utf-8")
        elif mode == "upload-yaml":
            raw = source.get("content")
            if not isinstance(raw, str) or not raw.strip():
                raise ValueError("uploaded configuration source must contain YAML content")
        else:
            raise ValueError("unsupported configuration source mode")
        try:
            document = yaml.safe_load(raw)
        except yaml.YAMLError as error:
            raise ValueError(f"configuration source is not valid YAML: {error}") from error
        if not isinstance(document, dict):
            raise ValueError("configuration source must be a YAML object")
        return document

    async def _build_image(self, source_url: str, target_image: str) -> None:
        docker_path = self._policy.docker_path
        if docker_path is None or not docker_path.is_file():
            raise ValueError("Docker is required to build an image from source")
        process = await asyncio.create_subprocess_exec(
            str(docker_path),
            "build",
            "--tag",
            target_image,
            source_url,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        try:
            _stdout, stderr = await asyncio.wait_for(
                process.communicate(), timeout=self._policy.readiness_timeout_seconds
            )
        except TimeoutError:
            process.kill()
            await process.communicate()
            raise ValueError("Docker image build timed out") from None
        if process.returncode != 0:
            raise ValueError(f"Docker image build failed: {stderr.decode(errors='replace').strip()}")

    def _namespace(self, execution_context: dict[str, Any]) -> str:
        namespace = str(execution_context.get("namespace") or "")
        if not namespace.startswith(self._policy.namespace_prefix) or namespace == self._policy.namespace_prefix:
            raise ValueError("deployment namespace is outside the guide execution allowlist")
        return namespace

    def _inject_model_environment(self, patch: str, runtime_environment: dict[str, Any]) -> str:
        values = {**(self._policy.proxy_environment or {}), **runtime_environment}
        values = {name: value for name, value in values.items() if isinstance(value, str) and value}
        if any(name in values for name in ("HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy")):
            # A proxy is in play, so the in-cluster bypass entries must always be
            # present: a caller-provided NO_PROXY overrides the ones
            # ``_model_environment`` adds, which would send cluster-internal
            # (<svc>.cluster.local) traffic to the proxy and fail it.
            entries: list[str] = []
            for entry in f"{values.get('NO_PROXY', '')},{values.get('no_proxy', '')}".split(","):
                entry = entry.strip()
                if entry and entry not in entries:
                    entries.append(entry)
            for entry in ("localhost", "127.0.0.1", ".svc", ".svc.cluster.local", ".cluster.local"):
                if entry not in entries:
                    entries.append(entry)
            merged_no_proxy = ",".join(entries)
            values["NO_PROXY"] = merged_no_proxy
            values["no_proxy"] = merged_no_proxy
        if not values:
            return patch
        environment = "\n".join(
            f"            - name: {name}\n              value: {value!r}" for name, value in sorted(values.items())
        )
        marker = "          env:\n"
        if marker not in patch:
            raise ValueError("registered vLLM patch is missing the modelserver environment section")
        return patch.replace(marker, f"{marker}{environment}\n", 1)

    @staticmethod
    def _inject_model_cache_mount(patch: str, host_path: str, *, read_only: bool = True) -> str:
        volume_mount_marker = "          volumeMounts:\n"
        volumes_marker = "      volumes:\n"
        if volume_mount_marker not in patch or volumes_marker not in patch:
            raise ValueError("registered vLLM patch is missing volume sections")
        patch = patch.replace(
            volume_mount_marker,
            f"{volume_mount_marker}            - mountPath: /model-cache\n"
            "              name: model-cache\n"
            f"              readOnly: {str(read_only).lower()}\n",
            1,
        )
        return patch.replace(
            volumes_marker,
            f"{volumes_marker}        - name: model-cache\n"
            "          hostPath:\n"
            f"            path: {host_path}\n"
            "            type: DirectoryOrCreate\n",
            1,
        )

    @staticmethod
    def _inject_model_cache_volume(patch: str, volume_source: dict[str, Any], *, read_only: bool = True) -> str:
        """Generalized ``_inject_model_cache_mount`` for a Storage-resolved volume.

        Unlike ``_inject_model_cache_mount`` (hostPath only), this accepts any
        Pod ``volumes[]`` body (``persistentVolumeClaim``, ``nfs``, ``hostPath``,
        ...) so a new storage type needs no change here.
        """
        volume_mount_marker = "          volumeMounts:\n"
        volumes_marker = "      volumes:\n"
        if volume_mount_marker not in patch or volumes_marker not in patch:
            raise ValueError("registered vLLM patch is missing volume sections")
        patch = patch.replace(
            volume_mount_marker,
            f"{volume_mount_marker}            - mountPath: /model-cache\n"
            "              name: model-cache\n"
            f"              readOnly: {str(read_only).lower()}\n",
            1,
        )
        dumped = yaml_dumps({"name": "model-cache", **volume_source}, sort_keys=False).rstrip("\n")
        lines = dumped.splitlines()
        volume_block = "\n".join([f"        - {lines[0]}", *(f"          {line}" for line in lines[1:])]) + "\n"
        return patch.replace(volumes_marker, f"{volumes_marker}{volume_block}", 1)


def _tree_checksum(path: Path) -> dict[str, str]:
    return {
        str(item.relative_to(path)): stable_hash({"content": item.read_text(encoding="utf-8")})
        for item in sorted(path.rglob("*"))
        if item.is_file()
    }


def _optional_positive_integer(values: dict[str, Any], name: str) -> int | None:
    value = values.get(name)
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"decode.{name} must be a positive integer")
    return value


def _image_parts(image: str) -> tuple[str, str]:
    normalized = validate_container_image_ref(image, field="runtime.image", allow_empty=False) or ""
    if "@" in normalized:
        name_with_tag, _, digest = normalized.partition("@")
        if ":" in name_with_tag.rsplit("/", 1)[-1]:
            name, _, tag = name_with_tag.rpartition(":")
            return name, f"{tag}@{digest}"
        return name_with_tag, digest
    name, _, tag = normalized.rpartition(":")
    return name, tag
