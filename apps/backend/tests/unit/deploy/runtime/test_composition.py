"""Tests for portable Deploy runtime path discovery."""

import asyncio
import json
import os
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
import yaml
from pydantic import ValidationError

from llm_d_lens.configuration.models import ModelSecretConfiguration
from llm_d_lens.deploy.data_plane import GATEWAY_MODE_VALUES_PATH, PLAINTEXT_EPP_VALUES_PATH
from llm_d_lens.deploy.runtime.composition import (
    RegisteredGuideCommandRunner,
    RegisteredGuideRuntime,
    RestrictedKubectlRunner,
    RuntimeConfigurationError,
    RuntimeEnvironment,
    _build_optimized_baseline_provider,
    _build_precise_prefix_cache_routing_provider,
    _build_tiered_prefix_cache_provider,
    build_deployment_service_from_environment,
)


def _executable(directory: Path, name: str) -> Path:
    path = directory / name
    path.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    path.chmod(0o755)
    return path


def _environment(tmp_path: Path) -> tuple[dict[str, str], Path]:
    root = tmp_path / "llm-d"
    (root / "guides").mkdir(parents=True)
    for relative in ("recipes/router/base.values.yaml", "optimized-baseline/router/optimized-baseline.values.yaml"):
        path = root / "guides" / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("{}")
    for relative in (
        "tiered-prefix-cache/modelserver/xpu/vllm/base",
        "tiered-prefix-cache/modelserver/xpu/vllm/native/cpu/base",
        "tiered-prefix-cache/modelserver/xpu/vllm/lmcache-connector/cpu/base",
        "precise-prefix-cache-routing/modelserver/xpu/vllm",
        "precise-prefix-cache-routing/modelserver/gpu/vllm/base",
    ):
        overlay = root / "guides" / relative
        overlay.mkdir(parents=True)
        (overlay / "kustomization.yaml").write_text("resources: []")
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    kubectl = _executable(bin_dir, "kubectl")
    _executable(bin_dir, "helm")
    _executable(bin_dir, "docker")
    return {
        "PRISM_DEPLOY_ACCELERATOR": "xpu",
        "LLM_D_ROOT": str(root),
        "PATH": str(bin_dir),
        "LLM_D_BENCH_KUBECTL_PATH": "",
        "LLM_D_BENCH_HELM_PATH": "",
        "LLM_D_BENCH_DOCKER_PATH": "",
    }, kubectl


def test_runtime_discovers_executables_from_path(tmp_path: Path):
    environment, kubectl = _environment(tmp_path)

    runtime = RuntimeEnvironment.from_environment(environment)

    assert runtime is not None
    assert runtime.kubectl_path == kubectl
    assert runtime.helm_path == kubectl.with_name("helm")
    assert runtime.docker_path == kubectl.with_name("docker")


def test_runtime_rejects_relative_executable_override(tmp_path: Path):
    environment, _ = _environment(tmp_path)
    environment["LLM_D_BENCH_DOCKER_PATH"] = "bin/docker"

    with pytest.raises(RuntimeConfigurationError, match="executable absolute path"):
        RuntimeEnvironment.from_environment(environment)


@pytest.mark.parametrize("entries", [[], ["gke", "coreweave"]])
def test_optimized_baseline_reports_missing_generic_entry(tmp_path, entries):
    environment, _ = _environment(tmp_path)
    environment["PRISM_DEPLOY_ACCELERATOR"] = "nvidia"
    runtime = RuntimeEnvironment.from_environment(environment)
    for entry in entries:
        overlay = runtime.manifest_root / "guides/optimized-baseline/modelserver/gpu/vllm" / entry
        overlay.mkdir(parents=True)
        (overlay / "kustomization.yaml").write_text("resources: []")

    adapter = _build_optimized_baseline_provider(runtime)
    validation = adapter.validate_inputs(adapter.discover(), {}, {})
    assert not validation.accepted
    message = "; ".join(validation.reasons)
    assert "optimized-baseline" in message
    assert "nvidia" in message
    assert "expected '.' or 'base'" in message
    assert "available variants:" in message
    with pytest.raises(ValueError, match="no generic Kustomize entry point"):
        asyncio.run(adapter.render(adapter.discover(), {}))


@pytest.mark.parametrize("accelerator,tree,entry", [("nvidia", "gpu", "base"), ("intel-xpu", "xpu", ".")])
def test_optimized_baseline_resolves_registered_hardware_entry(tmp_path, accelerator, tree, entry):
    environment, _ = _environment(tmp_path)
    environment["PRISM_DEPLOY_ACCELERATOR"] = accelerator
    root = Path(environment["LLM_D_ROOT"])
    overlay = root / "guides/optimized-baseline/modelserver" / tree / "vllm" / entry
    overlay.mkdir(parents=True)
    (overlay / "kustomization.yaml").write_text("resources: []")

    adapter = _build_optimized_baseline_provider(RuntimeEnvironment.from_environment(environment))

    assert adapter._policy.overlay_path == overlay
    assert adapter._policy.source_error is None


def test_catalog_registration_does_not_require_resolved_hardware(tmp_path, monkeypatch):
    environment, _ = _environment(tmp_path)
    environment["PRISM_DEPLOY_ACCELERATOR"] = ""
    monkeypatch.delenv("PRISM_DEPLOY_ACCELERATOR", raising=False)

    configured = build_deployment_service_from_environment(environment)

    assert configured is not None


def test_tiered_prefix_cache_provider_registers_all_upstream_xpu_variants(tmp_path: Path):
    environment, _ = _environment(tmp_path)
    runtime = RuntimeEnvironment.from_environment(environment)

    adapter = _build_tiered_prefix_cache_provider(runtime)

    assert set(adapter._descriptor.variants) == {
        "base",
        "native/cpu/base",
        "lmcache-connector/cpu/base",
    }
    assert adapter._descriptor.variants["lmcache-connector/cpu/base"].name == "base"
    assert adapter._descriptor.variants["lmcache-connector/cpu/base"].parent.name == "cpu"
    # Native OffloadingConnector stays the recommended default; LMCache is opt-in.
    assert adapter._descriptor.default_variant == "native/cpu/base"


def test_existing_model_secret_requires_namespace_and_name():
    with pytest.raises(ValidationError, match="sourceNamespace and sourceName"):
        ModelSecretConfiguration(mode="existing-secret")


def test_model_secret_defaults_to_no_credential():
    assert ModelSecretConfiguration().mode == "none"


def test_precise_prefix_cache_routing_provider_registers_modelserver_render_and_baseline(tmp_path: Path):
    environment, _ = _environment(tmp_path)
    runtime = RuntimeEnvironment.from_environment(environment)

    adapter = _build_precise_prefix_cache_routing_provider(runtime)

    # _environment()'s fixture guides/ tree has no nested llm-d/ subdirectory, so the
    # provider's guide_root fallback resolves directly to manifest_root (same fallback
    # tiered-prefix-cache's builder uses).
    guide_root = runtime.manifest_root
    assert adapter._modelserver_source == guide_root / "guides/precise-prefix-cache-routing/modelserver/xpu/vllm"
    assert adapter._render_source == guide_root / "guides/precise-prefix-cache-routing/render"
    assert adapter._baseline_source.name == "baseline"
    assert adapter._baseline_source.is_dir()
    assert (
        adapter._router_values
        == guide_root / "guides/precise-prefix-cache-routing/router/precise-prefix-cache-routing.values.yaml"
    )
    assert adapter.discover().guide_id == "precise-prefix-cache-routing"

    configured = ModelSecretConfiguration(
        mode="existing-secret", sourceNamespace="model-secrets", sourceName="huggingface"
    )
    assert configured.source_namespace == "model-secrets"


def test_tiered_prefix_cache_provider_renders_gpu_when_the_run_recorded_an_nvidia_accelerator(tmp_path: Path):
    environment, _ = _environment(tmp_path)
    runtime = RuntimeEnvironment.from_environment({**environment, "PRISM_DEPLOY_ACCELERATOR": "gpu"})

    adapter = _build_tiered_prefix_cache_provider(runtime)

    assert all(str(path).count("/gpu/") == 1 for path in adapter._descriptor.variants.values())


def test_precise_prefix_cache_routing_provider_renders_gpu_when_the_run_recorded_an_nvidia_accelerator(
    tmp_path: Path,
):
    environment, _ = _environment(tmp_path)
    runtime = RuntimeEnvironment.from_environment({**environment, "PRISM_DEPLOY_ACCELERATOR": "gpu"})

    adapter = _build_precise_prefix_cache_routing_provider(runtime)

    guide_root = runtime.manifest_root
    assert adapter._modelserver_source == guide_root / "guides/precise-prefix-cache-routing/modelserver/gpu/vllm/base"


def test_concurrent_runs_with_different_accelerators_do_not_share_overlay_state(tmp_path: Path):
    """Two runs for different clusters must each render their own vendor's overlay.

    Nothing here is process-global (no shared env var is mutated), so building
    an XPU-run provider after a GPU-run provider must not leak the GPU choice,
    and vice versa -- this is the regression the per-run ``accelerator`` field
    protects against.
    """
    environment, _ = _environment(tmp_path)
    gpu_runtime = RuntimeEnvironment.from_environment({**environment, "PRISM_DEPLOY_ACCELERATOR": "gpu"})
    xpu_runtime = RuntimeEnvironment.from_environment({**environment, "PRISM_DEPLOY_ACCELERATOR": "xpu"})

    gpu_adapter = _build_precise_prefix_cache_routing_provider(gpu_runtime)
    xpu_adapter = _build_precise_prefix_cache_routing_provider(xpu_runtime)
    gpu_adapter_again = _build_precise_prefix_cache_routing_provider(gpu_runtime)

    guide_root = gpu_runtime.manifest_root
    assert (
        gpu_adapter._modelserver_source == guide_root / "guides/precise-prefix-cache-routing/modelserver/gpu/vllm/base"
    )
    assert xpu_adapter._modelserver_source == guide_root / "guides/precise-prefix-cache-routing/modelserver/xpu/vllm"
    assert gpu_adapter_again._modelserver_source == gpu_adapter._modelserver_source


def test_registered_guide_allows_idempotent_namespace_cleanup(tmp_path: Path):
    namespace = "llm-d-bench-optimized-baseline-test"
    runner = RegisteredGuideCommandRunner(
        kubectl_path=tmp_path / "kubectl",
        helm_path=tmp_path / "helm",
        namespace_prefix="llm-d-bench-",
        guide=RegisteredGuideRuntime(
            guide_id="optimized-baseline",
            source_ref="main",
            content_hash="test",
            maturity="supported",
            manifest_path=tmp_path / "kustomization.yaml",
            readiness_deployment_name="optimized-baseline-xpu-vllm-decode",
        ),
        timeout_seconds=30,
        rendered_overlay_root=tmp_path,
    )
    runner.register_restored_namespace(namespace)

    runner._validate_kustomize(
        [
            "kubectl",
            "delete",
            "namespace",
            namespace,
            "--wait=false",
            "--ignore-not-found=true",
        ]
    )
    runner._validate_kustomize(
        [
            "kubectl",
            "delete",
            "namespace",
            namespace,
            "--ignore-not-found=true",
        ]
    )
    runner._validate_kustomize(
        [
            "kubectl",
            "delete",
            "namespace",
            namespace,
        ]
    )


def test_registered_guide_helm_allows_only_planned_data_plane_values(tmp_path: Path):
    namespace = "llm-d-bench-router"
    guide = RegisteredGuideRuntime(
        guide_id="optimized-baseline",
        source_ref="main",
        content_hash="test",
        maturity="supported",
        manifest_path=tmp_path / "kustomization.yaml",
        router_chart="oci://charts/router",
        router_chart_version="1.0.0",
        router_release_name="optimized-baseline",
        router_base_values_path=tmp_path / "base.yaml",
        router_values_path=tmp_path / "optimized.yaml",
        neutral_router_values_path=tmp_path / "neutral.yaml",
    )
    runner = RegisteredGuideCommandRunner(
        kubectl_path=tmp_path / "kubectl",
        helm_path=tmp_path / "helm",
        namespace_prefix="llm-d-bench-",
        guide=guide,
        timeout_seconds=30,
        rendered_overlay_root=tmp_path,
    )
    install = [
        "helm",
        "upgrade",
        "--install",
        guide.router_release_name,
        guide.router_chart,
        "--namespace",
        namespace,
        "--version",
        guide.router_chart_version,
        "--values",
        str(guide.router_base_values_path),
        "--values",
        str(guide.router_values_path),
    ]
    plaintext = ["--values", str(PLAINTEXT_EPP_VALUES_PATH)]
    gateway = ["--values", str(GATEWAY_MODE_VALUES_PATH)]

    runner._validate_helm(install)
    runner._validate_helm([*install, *plaintext])
    runner._validate_helm([*install, *plaintext, *gateway])
    for secure in ("true", "false"):
        for values, enabled in ((plaintext, "true"), ([*plaintext, *gateway], "false")):
            runner._validate_helm(
                [
                    *install,
                    *values,
                    "--set",
                    f"router.epp.flags.secure-serving={secure}",
                    "--set",
                    f"router.proxy.enabled={enabled}",
                ]
            )
    with pytest.raises(RuntimeConfigurationError):
        runner._validate_helm([*install, *plaintext, "--set", "router.proxy.image=unreviewed"])

    neutral_install = [*install[:-1], str(guide.neutral_router_values_path)]
    runner._validate_helm([*neutral_install, *plaintext])
    with pytest.raises(RuntimeConfigurationError, match="outside the registered Guide plan"):
        runner._validate_helm([*install, *gateway])
    with pytest.raises(RuntimeConfigurationError, match="outside the registered Guide plan"):
        runner._validate_helm([*install, "--set", "router.enabled=false"])
    with pytest.raises(RuntimeConfigurationError, match="outside the registered Guide plan"):
        runner._validate_helm([*install, "--values", str(tmp_path / "unregistered.yaml")])


@pytest.mark.parametrize(
    "command_tail",
    [
        ["-l", "llm-d.ai/role=decode", "-c", "modelserver", "--tail=120", "--prefix=true"],
        ["-l", "llm-d.ai/role=prefill", "-c", "modelserver", "--tail=120", "--prefix=true"],
        ["-l", "llm-d.ai/role=decode", "-c", "routing-proxy", "--tail=120", "--prefix=true"],
        ["-l", "llm-d.ai/role=decode", "-c", "routing-proxy", "--previous", "--tail=120", "--prefix=true"],
    ],
)
def test_restricted_kubectl_allows_pd_diagnostic_logs(tmp_path: Path, command_tail: list[str]):
    runner = RestrictedKubectlRunner(tmp_path / "kubectl", "llm-d-bench-")

    runner._validate(
        [
            "kubectl",
            "logs",
            "--namespace",
            "llm-d-bench-pd-test",
            *command_tail,
        ]
    )


def test_restricted_kubectl_allows_disaggregatedset_readiness_and_stop(tmp_path: Path):
    runner = RestrictedKubectlRunner(tmp_path / "kubectl", "llm-d-bench-")
    namespace = "llm-d-bench-pd-test"

    runner._validate(
        [
            "kubectl",
            "wait",
            "disaggregatedset/pd-disagg-xpu",
            "--namespace",
            namespace,
            "--for=condition=Available",
            "--timeout=30s",
        ]
    )
    runner._validate(
        [
            "kubectl",
            "patch",
            "disaggregatedset/pd-disagg-xpu",
            "--namespace",
            namespace,
            "--type=json",
            "--patch",
            "[]",
        ]
    )
    with pytest.raises(RuntimeConfigurationError, match="outside the configured allowlist"):
        runner._validate(["kubectl", "wait", "deployment/other", "--namespace", namespace])


def test_restricted_kubectl_allows_only_prepared_namespace_commands(tmp_path: Path):
    runner = RestrictedKubectlRunner(tmp_path / "kubectl", "llm-d-bench-")
    owned = tmp_path / "owned.yaml"
    owned.write_text("apiVersion: v1\nkind: Namespace\nmetadata:\n  name: llm-d-bench-pd-test\n", encoding="utf-8")
    runner._validate(["kubectl", "create", "--filename", str(owned)])
    runner._validate(["kubectl", "get", "namespace", "llm-d-bench-pd-test", "--ignore-not-found=true", "-o", "json"])

    other = tmp_path / "other.yaml"
    other.write_text("apiVersion: v1\nkind: Namespace\nmetadata:\n  name: kube-system\n", encoding="utf-8")
    role = tmp_path / "role.yaml"
    role.write_text("apiVersion: rbac.authorization.k8s.io/v1\nkind: ClusterRole\nmetadata:\n  name: x\n")
    for path in (other, role):
        with pytest.raises(RuntimeConfigurationError, match="outside the configured allowlist"):
            runner._validate(["kubectl", "create", "--filename", str(path)])
    with pytest.raises(RuntimeConfigurationError, match="outside the configured allowlist"):
        runner._validate(["kubectl", "get", "namespace", "kube-system", "--ignore-not-found=true", "-o", "json"])


def test_structured_startup_diagnostics_remain_namespace_scoped(tmp_path: Path):
    runner = RestrictedKubectlRunner(tmp_path / "kubectl", "llm-d-bench-")
    runner._validate(["kubectl", "get", "pods", "--namespace", "llm-d-bench-pd-test", "-o", "json"])
    with pytest.raises(RuntimeConfigurationError, match="outside the configured allowlist"):
        runner._validate(["kubectl", "get", "pods", "--namespace", "default", "-o", "json"])


@pytest.mark.asyncio
async def test_failed_cli_logs_selected_cluster_without_credentials(tmp_path, monkeypatch, caplog):
    from unittest.mock import AsyncMock

    from llm_d_lens.deploy.runtime import composition

    kubeconfig = tmp_path / "cluster.yaml"
    kubeconfig.write_text(
        """apiVersion: v1
kind: Config
current-context: selected
contexts:
- name: selected
  context: {cluster: target, user: admin}
clusters:
- name: unused
  cluster: {server: 'https://unused.example:6443'}
- name: target
  cluster:
    server: https://api-user:api-password@10.1.2.3:6443/private-path?token=api-token
    proxy-url: http://explicit-user:explicit-password@explicit.example:3128/private
users:
- name: admin
  user: {token: kube-token}
""",
        encoding="utf-8",
    )
    monkeypatch.setenv("PRISM_KUBERNETES_BACKEND", "cli")
    monkeypatch.setenv("HTTPS_PROXY", "http://proxy-user:proxy-password@proxy.example:3128/private")
    monkeypatch.setenv("NO_PROXY", "localhost,10.1.2.3")
    monkeypatch.setenv("no_proxy", "localhost")
    runner = RestrictedKubectlRunner(tmp_path / "kubectl", "llmd-", kubeconfig=str(kubeconfig))
    monkeypatch.setenv("HTTPS_PROXY", "http://different.example:8080")
    process = AsyncMock()
    process.pid = 123
    process.returncode = 1
    process.communicate.return_value = (b"", b"couldn't get current server API group list")
    spawn = AsyncMock(return_value=process)
    monkeypatch.setattr(composition, "spawn", spawn)

    result = await runner(["kubectl", "rollout", "status", "deployment/vllm", "--namespace", "llmd-test"])

    assert result == (1, "", "couldn't get current server API group list")
    spawn.assert_awaited_once()
    record = next(record for record in caplog.records if "deployment_kubernetes_command_failed" in record.message)
    details = json.loads(record.message.split(" ", 1)[1])
    assert details["transport"] == "cli"
    assert details["pid"] == 123
    assert details["namespace"] == "llmd-test"
    assert details["api_server"] == "https://10.1.2.3:6443"
    assert details["HTTPS_PROXY"] == "http://proxy.example:3128"
    assert details["kubeconfig_proxy"] == "http://explicit.example:3128"
    assert details["NO_PROXY"]["api_host_explicit"] is True
    assert details["no_proxy"]["api_host_explicit"] is False
    for sensitive in (
        "api-user",
        "api-password",
        "api-token",
        "kube-token",
        "private-path",
        "explicit-user",
        "explicit-password",
        "proxy-user",
        "proxy-password",
    ):
        assert sensitive not in record.message


@pytest.mark.parametrize("content", [None, "", "clusters: [invalid"])
def test_failure_diagnostics_do_not_raise_for_invalid_kubeconfig(tmp_path, caplog, content):
    if content is not None:
        (tmp_path / "missing.yaml").write_text(content, encoding="utf-8")
    runner = RestrictedKubectlRunner(tmp_path / "kubectl", "llmd-", kubeconfig=str(tmp_path / "missing.yaml"))

    runner._log_failure(["kubectl", "get", "pods", "--namespace", "llmd-test"], 1, transport="cli", pid=123)

    details = json.loads(caplog.records[-1].message.split(" ", 1)[1])
    assert details["kubeconfig_error"] in {"ConfigException", "ValueError", "ParserError", "TypeError"}
    assert details["returncode"] == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("status", [0, 1, 124])
async def test_sdk_failure_diagnostics_use_live_proxy_environment(tmp_path, monkeypatch, caplog, status):
    from unittest.mock import AsyncMock

    from llm_d_lens.deploy.runtime import composition
    from llm_d_lens.infrastructure.kubernetes import commands
    from llm_d_lens.infrastructure.process import CommandResult

    monkeypatch.setenv("HTTPS_PROXY", "http://snapshot.example:3128")
    runner = RestrictedKubectlRunner(tmp_path / "kubectl", "llmd-", kubeconfig=str(tmp_path / "missing.yaml"))
    monkeypatch.setenv("HTTPS_PROXY", "http://live.example:3128")
    monkeypatch.setattr(commands, "sdk_enabled", lambda: True)
    execute = AsyncMock(return_value=CommandResult(("kubectl",), status, "out", "err"))
    monkeypatch.setattr(commands, "execute_sdk_command", execute)
    spawn = AsyncMock()
    monkeypatch.setattr(composition, "spawn", spawn)

    result = await runner(["kubectl", "get", "pods", "--namespace", "llmd-test", "-o", "json"])

    assert result == (status, "out", "err")
    spawn.assert_not_awaited()
    execute.assert_awaited_once()
    records = [record for record in caplog.records if "deployment_kubernetes_command_failed" in record.message]
    assert len(records) == (1 if status else 0)
    if records:
        details = json.loads(records[0].message.split(" ", 1)[1])
        assert details["transport"] == "sdk"
        assert details["HTTPS_PROXY"] == "http://live.example:3128"


@pytest.mark.asyncio
async def test_published_deployment_names_scope_commands(tmp_path):
    namespace = "llm-d-bench-published"
    runner = RegisteredGuideCommandRunner(
        kubectl_path=tmp_path / "kubectl",
        helm_path=tmp_path / "helm",
        namespace_prefix="llm-d-bench-",
        guide=RegisteredGuideRuntime(
            guide_id="optimized-baseline",
            source_ref="main",
            content_hash="test",
            maturity="supported",
            manifest_path=tmp_path / "kustomization.yaml",
            readiness_deployment_name="old-decode",
            endpoint_service_name="epp",
            endpoint_service_port=80,
        ),
        timeout_seconds=30,
        rendered_overlay_root=tmp_path,
    )
    runner.register_published_deployments(namespace, ["published-decode"])
    runner._validate_kustomize(
        ["kubectl", "rollout", "status", "deployment/published-decode", "--namespace", namespace, "--timeout=30s"]
    )
    runner._validate_kustomize(
        ["kubectl", "scale", "deployment/published-decode", "--namespace", namespace, "--replicas=0"]
    )
    with pytest.raises(RuntimeConfigurationError):
        runner._validate_kustomize(
            ["kubectl", "scale", "deployment/unrelated", "--namespace", namespace, "--replicas=0"]
        )
    with pytest.raises(RuntimeConfigurationError):
        runner._validate_kustomize(
            ["kubectl", "scale", "deployment/published-decode", "--namespace", "llm-d-bench-other", "--replicas=0"]
        )
    with pytest.raises(RuntimeConfigurationError):
        runner.register_published_deployments("default", ["published-decode"])


def test_registered_guide_helm_validates_post_renderer_allowlist(tmp_path: Path, monkeypatch):
    from llm_d_lens.deploy.providers import deployment_bundle

    monkeypatch.setattr(deployment_bundle, "prism_temp_root", lambda *args: tmp_path / "post-renderers")
    monkeypatch.setattr(deployment_bundle, "_helm_major_version", lambda _helm_bin="helm": 3)
    namespace = "llm-d-bench-router"
    guide = RegisteredGuideRuntime(
        guide_id="optimized-baseline",
        source_ref="main",
        content_hash="test",
        maturity="supported",
        manifest_path=tmp_path / "kustomization.yaml",
        router_chart="oci://charts/router",
        router_chart_version="1.0.0",
        router_release_name="optimized-baseline",
        router_base_values_path=tmp_path / "base.yaml",
        router_values_path=tmp_path / "optimized.yaml",
        neutral_router_values_path=tmp_path / "neutral.yaml",
    )
    runner = RegisteredGuideCommandRunner(
        kubectl_path=tmp_path / "kubectl",
        helm_path=tmp_path / "helm",
        namespace_prefix="llm-d-bench-",
        guide=guide,
        timeout_seconds=30,
        rendered_overlay_root=tmp_path,
    )
    install = [
        "helm",
        "upgrade",
        "--install",
        guide.router_release_name,
        guide.router_chart,
        "--namespace",
        namespace,
        "--version",
        guide.router_chart_version,
        "--values",
        str(guide.router_base_values_path),
        "--values",
        str(guide.router_values_path),
    ]
    neutral_install = [*install[:-1], str(guide.neutral_router_values_path)]
    uninstall = ["helm", "uninstall", guide.router_release_name, "--namespace", namespace]

    with deployment_bundle.helm_metrics_auth_post_renderer(namespace) as post_renderer:
        script = post_renderer.script_path
        runner._validate_helm([*install, "--post-renderer", str(post_renderer)])
        runner._validate_helm(
            [*neutral_install, "--values", str(PLAINTEXT_EPP_VALUES_PATH), "--post-renderer", str(post_renderer)]
        )
        with pytest.raises(RuntimeConfigurationError):
            runner._validate_helm([*uninstall, "--post-renderer", str(post_renderer)])

        # World-readable permissions rejected
        script.chmod(0o755)
        with pytest.raises(RuntimeConfigurationError):
            runner._validate_helm([*install, "--post-renderer", str(post_renderer)])
        script.chmod(0o700)

        # Symlink inside post-renderer root rejected
        symlink_script = script.parent.parent / "symlink-dir"
        symlink_script.mkdir(exist_ok=True)
        symlink_path = symlink_script / "strip-metrics-auth-rbac"
        symlink_path.symlink_to("/bin/sh")
        with pytest.raises(RuntimeConfigurationError):
            runner._validate_helm([*install, "--post-renderer", str(symlink_path)])

        # Helm v4 plugin name rejected when no bound plugins_dir is active
        with pytest.raises(RuntimeConfigurationError):
            runner._validate_helm([*install, "--post-renderer", "strip-metrics-auth-rbac"])

    # Arbitrary / outside-root / nonexistent scripts rejected
    outside = tmp_path / "strip-metrics-auth-rbac"
    outside.write_text("#!/bin/sh\n", encoding="utf-8")
    outside.chmod(0o700)
    with pytest.raises(RuntimeConfigurationError):
        runner._validate_helm([*install, "--post-renderer", str(outside)])
    with pytest.raises(RuntimeConfigurationError):
        runner._validate_helm([*install, "--post-renderer", "/bin/sh"])
    with pytest.raises(RuntimeConfigurationError):
        runner._validate_helm(
            [*install, "--post-renderer", str(tmp_path / "post-renderers/missing/strip-metrics-auth-rbac")]
        )


@pytest.mark.asyncio
async def test_registered_guide_helm_v4_validates_plugin_and_passes_env(tmp_path: Path, monkeypatch):
    from llm_d_lens.deploy.providers import deployment_bundle
    from llm_d_lens.deploy.runtime import composition

    monkeypatch.setattr(deployment_bundle, "prism_temp_root", lambda *args: tmp_path / "post-renderers")
    monkeypatch.setattr(deployment_bundle, "_helm_major_version", lambda _helm_bin="helm": 4)
    monkeypatch.delenv("HELM_PLUGINS", raising=False)

    spawned: list[tuple[list[str], dict[str, str] | None]] = []

    async def fake_spawn(command, **kwargs):
        spawned.append((command, kwargs.get("env")))
        return SimpleNamespace(returncode=0, communicate=AsyncMock(return_value=(b"ok", b"")))

    monkeypatch.setattr(composition, "spawn", fake_spawn)

    namespace = "llm-d-bench-router"
    guide = RegisteredGuideRuntime(
        guide_id="optimized-baseline",
        source_ref="main",
        content_hash="test",
        maturity="supported",
        manifest_path=tmp_path / "kustomization.yaml",
        router_chart="oci://charts/router",
        router_chart_version="1.0.0",
        router_release_name="optimized-baseline",
        router_base_values_path=tmp_path / "base.yaml",
        router_values_path=tmp_path / "optimized.yaml",
        neutral_router_values_path=tmp_path / "neutral.yaml",
    )
    kubeconfig_path = str(tmp_path / "kubeconfig")
    runner = RegisteredGuideCommandRunner(
        kubectl_path=tmp_path / "kubectl",
        helm_path=tmp_path / "helm",
        namespace_prefix="llm-d-bench-",
        guide=guide,
        timeout_seconds=30,
        rendered_overlay_root=tmp_path,
        kubeconfig=kubeconfig_path,
    )
    install = [
        "helm",
        "upgrade",
        "--install",
        guide.router_release_name,
        guide.router_chart,
        "--namespace",
        namespace,
        "--version",
        guide.router_chart_version,
        "--values",
        str(guide.router_base_values_path),
        "--values",
        str(guide.router_values_path),
    ]
    uninstall = ["helm", "uninstall", guide.router_release_name, "--namespace", namespace]

    # Outside active context, v4 plugin name is rejected
    with pytest.raises(RuntimeConfigurationError):
        runner._validate_helm([*install, "--post-renderer", "strip-metrics-auth-rbac"])

    with deployment_bundle.helm_metrics_auth_post_renderer(namespace, helm_bin=runner._helm_path) as post_renderer:
        assert str(post_renderer) == "strip-metrics-auth-rbac"
        plugins_dir = post_renderer.plugins_dir
        assert plugins_dir is not None

        # Valid v4 call passes validation and receives per-invocation HELM_PLUGINS
        status, _, _ = await runner([*install, *post_renderer.helm_args()])
        assert status == 0
        assert spawned[-1][0][-2:] == ["--post-renderer", "strip-metrics-auth-rbac"]
        assert spawned[-1][1] is not None
        assert spawned[-1][1]["HELM_PLUGINS"] == str(plugins_dir)
        assert spawned[-1][1]["KUBECONFIG"] == kubeconfig_path
        assert "HELM_PLUGINS" not in (runner._kubectl._environment or {})
        assert "HELM_PLUGINS" not in os.environ

        # Non-post-renderer helm command inside active context does not receive HELM_PLUGINS
        await runner(install)
        assert spawned[-1][1] is runner._kubectl._environment
        assert "HELM_PLUGINS" not in (spawned[-1][1] or {})

        # Arbitrary plugin name and uninstall with --post-renderer are rejected
        with pytest.raises(RuntimeConfigurationError):
            runner._validate_helm([*install, "--post-renderer", "arbitrary-plugin"])
        with pytest.raises(RuntimeConfigurationError):
            runner._validate_helm([*uninstall, "--post-renderer", "strip-metrics-auth-rbac"])

        # Loose permissions on plugins_dir, plugin_dir, plugin.yaml, and wrapper are rejected
        plugin_dir = plugins_dir / "strip-metrics-auth-rbac"
        plugin_yaml = plugin_dir / "plugin.yaml"
        for target, restore_mode in (
            (plugins_dir, 0o700),
            (plugin_dir, 0o700),
            (plugin_yaml, 0o600),
            (post_renderer.script_path, 0o700),
        ):
            target.chmod(0o755)
            with pytest.raises(RuntimeConfigurationError):
                runner._validate_helm([*install, "--post-renderer", "strip-metrics-auth-rbac"])
            target.chmod(restore_mode)

        # Tampered plugin.yaml (wrong type or outside command) is rejected
        original_manifest = plugin_yaml.read_text(encoding="utf-8")
        outside = tmp_path / "strip-metrics-auth-rbac"
        outside.write_text("#!/bin/sh\n", encoding="utf-8")
        outside.chmod(0o700)
        tampered = yaml.safe_load(original_manifest)
        tampered["runtimeConfig"]["platformCommand"] = [{"command": str(outside)}]
        plugin_yaml.write_text(yaml.safe_dump(tampered, sort_keys=False), encoding="utf-8")
        with pytest.raises(RuntimeConfigurationError):
            runner._validate_helm([*install, "--post-renderer", "strip-metrics-auth-rbac"])

        tampered = yaml.safe_load(original_manifest)
        tampered["type"] = "cli/v1"
        plugin_yaml.write_text(yaml.safe_dump(tampered, sort_keys=False), encoding="utf-8")
        with pytest.raises(RuntimeConfigurationError):
            runner._validate_helm([*install, "--post-renderer", "strip-metrics-auth-rbac"])

        # Unknown top-level keys (such as description), unknown runtimeConfig keys,
        # and empty/whitespace/non-string version are rejected
        tampered = yaml.safe_load(original_manifest)
        tampered["description"] = "unexpected"
        plugin_yaml.write_text(yaml.safe_dump(tampered, sort_keys=False), encoding="utf-8")
        with pytest.raises(RuntimeConfigurationError):
            runner._validate_helm([*install, "--post-renderer", "strip-metrics-auth-rbac"])

        tampered = yaml.safe_load(original_manifest)
        tampered["runtimeConfig"]["extra"] = True
        plugin_yaml.write_text(yaml.safe_dump(tampered, sort_keys=False), encoding="utf-8")
        with pytest.raises(RuntimeConfigurationError):
            runner._validate_helm([*install, "--post-renderer", "strip-metrics-auth-rbac"])

        for bad_version in ("", "   ", 1, None):
            tampered = yaml.safe_load(original_manifest)
            tampered["version"] = bad_version
            plugin_yaml.write_text(yaml.safe_dump(tampered, sort_keys=False), encoding="utf-8")
            with pytest.raises(RuntimeConfigurationError):
                runner._validate_helm([*install, "--post-renderer", "strip-metrics-auth-rbac"])
        plugin_yaml.write_text(original_manifest, encoding="utf-8")

        # Symlink plugin.yaml rejected
        plugin_yaml.unlink()
        evil_yaml = tmp_path / "evil.yaml"
        evil_yaml.write_text(original_manifest, encoding="utf-8")
        evil_yaml.chmod(0o600)
        plugin_yaml.symlink_to(evil_yaml)
        with pytest.raises(RuntimeConfigurationError):
            runner._validate_helm([*install, "--post-renderer", "strip-metrics-auth-rbac"])
        plugin_yaml.unlink()
        plugin_yaml.write_text(original_manifest, encoding="utf-8")
        plugin_yaml.chmod(0o600)

        # Symlink plugins_dir rejected via ContextVar override
        symlink_plugins = tmp_path / "post-renderers" / "symlink-plugins"
        symlink_plugins.symlink_to(plugins_dir)
        token = deployment_bundle._ACTIVE_HELM_POST_RENDERER_PLUGINS_DIR.set(symlink_plugins)
        try:
            with pytest.raises(RuntimeConfigurationError):
                runner._validate_helm([*install, "--post-renderer", "strip-metrics-auth-rbac"])
        finally:
            deployment_bundle._ACTIVE_HELM_POST_RENDERER_PLUGINS_DIR.reset(token)


@pytest.mark.asyncio
async def test_ensure_cluster_hf_secret_copies_the_clusters_recorded_secret(monkeypatch):
    from llm_d_lens.cluster import registry
    from llm_d_lens.deploy.runtime import composition as composition_module

    cluster = registry.create_cluster("hf-copy", "", "kubeconfig: {}")
    registry.update_cluster(
        cluster.id,
        hf_token_secret_namespace="lens-keep",  # noqa: S106 -- k8s namespace, not a credential
        hf_token_secret_name="lens-hf-token",  # noqa: S106 -- k8s Secret name, not a credential
    )
    calls: list[tuple[str, ...]] = []

    class _Runner:
        def __init__(self, *_args, **_kwargs) -> None:
            pass

        def register_namespace(self, namespace: str) -> None:
            calls.append(("register", namespace))

        async def copy_model_secret(self, namespace: str, source_namespace: str, source_name: str, **kwargs) -> None:
            calls.append(("copy", namespace, source_namespace, source_name, kwargs))

    monkeypatch.setattr(composition_module, "RestrictedKubectlRunner", _Runner)

    assert await composition_module.ensure_cluster_hf_secret("lens-deploy-01", cluster.id) is True
    assert calls == [
        ("register", "lens-deploy-01"),
        (
            "copy",
            "lens-deploy-01",
            "lens-keep",
            "lens-hf-token",
            {"overwrite": False, "labels": {"app.kubernetes.io/managed-by": "lens"}},
        ),
    ]


@pytest.mark.asyncio
async def test_ensure_cluster_hf_secret_skips_when_no_coordinates_or_explicit_source(monkeypatch):
    from llm_d_lens.cluster import registry
    from llm_d_lens.deploy.runtime import composition as composition_module

    instantiated: list[object] = []

    class _Runner:
        def __init__(self, *_args, **_kwargs) -> None:
            instantiated.append(self)

    monkeypatch.setattr(composition_module, "RestrictedKubectlRunner", _Runner)

    plain = registry.create_cluster("hf-none", "", "kubeconfig: {}")
    assert await composition_module.ensure_cluster_hf_secret("lens-deploy-01", plain.id) is True
    assert instantiated == []

    with_secret = registry.create_cluster("hf-explicit", "", "kubeconfig: {}")
    registry.update_cluster(
        with_secret.id,
        hf_token_secret_namespace="lens-keep",  # noqa: S106 -- k8s namespace, not a credential
        hf_token_secret_name="lens-hf-token",  # noqa: S106 -- k8s Secret name, not a credential
    )
    assert (
        await composition_module.ensure_cluster_hf_secret(
            "lens-deploy-01",
            with_secret.id,
            model_token="hf_supplied",  # noqa: S106
        )
        is True
    )
    assert (
        await composition_module.ensure_cluster_hf_secret(
            "lens-deploy-01", with_secret.id, deployment_policy={"model_secret": {"mode": "host"}}
        )
        is True
    )
    assert (
        await composition_module.ensure_cluster_hf_secret(
            "lens-deploy-01",
            with_secret.id,
            deployment_policy={
                "model_secret": {
                    "mode": "existing-secret",
                    "sourceNamespace": "other-ns",
                    "sourceName": "other-secret",
                }
            },
        )
        is True
    )
    assert instantiated == []


@pytest.mark.asyncio
async def test_ensure_cluster_hf_secret_warns_and_continues_when_copy_is_forbidden(monkeypatch, caplog):
    import logging

    from llm_d_lens.cluster import registry
    from llm_d_lens.deploy.runtime import composition as composition_module

    cluster = registry.create_cluster("hf-denied", "", "kubeconfig: {}")
    registry.update_cluster(
        cluster.id,
        hf_token_secret_namespace="lens-keep",  # noqa: S106 -- k8s namespace, not a credential
        hf_token_secret_name="lens-hf-token",  # noqa: S106 -- k8s Secret name, not a credential
    )

    class _DeniedRunner:
        def __init__(self, *_args, **_kwargs) -> None:
            pass

        def register_namespace(self, _namespace: str) -> None:
            pass

        async def copy_model_secret(self, *_args) -> None:
            raise RuntimeError("Error from server (Forbidden): forbidden")

    monkeypatch.setattr(composition_module, "RestrictedKubectlRunner", _DeniedRunner)
    caplog.set_level(logging.WARNING, logger="llm_d_lens.deploy.runtime.composition")

    assert await composition_module.ensure_cluster_hf_secret("lens-deploy-01", cluster.id) is False
    assert "cluster_hf_secret_copy_failed" in caplog.text
    assert "lens-hf-token" in caplog.text


@pytest.mark.asyncio
async def test_ensure_cluster_hf_secret_skips_when_target_is_the_source(monkeypatch):
    from llm_d_lens.cluster import registry
    from llm_d_lens.deploy.runtime import composition as composition_module

    cluster = registry.create_cluster("hf-same", "", "kubeconfig: {}")
    registry.update_cluster(
        cluster.id,
        hf_token_secret_namespace="lens-deploy-01",  # noqa: S106 -- k8s namespace, not a credential
        hf_token_secret_name="llm-d-hf-token",  # noqa: S106 -- k8s Secret name, not a credential
    )
    instantiated: list[object] = []

    class _Runner:
        def __init__(self, *_args, **_kwargs) -> None:
            instantiated.append(self)

    monkeypatch.setattr(composition_module, "RestrictedKubectlRunner", _Runner)

    assert await composition_module.ensure_cluster_hf_secret("lens-deploy-01", cluster.id) is True
    assert instantiated == []


@pytest.mark.asyncio
async def test_copy_model_secret_create_only_never_overwrites_an_existing_secret(monkeypatch, tmp_path):
    from llm_d_lens.deploy.runtime import composition as composition_module

    calls: list[list[str]] = []

    class _Process:
        def __init__(self, returncode: int, stdout: bytes = b"", stderr: bytes = b"") -> None:
            self.returncode = returncode
            self.stdout = stdout
            self.stderr = stderr
            self.input = None

        async def communicate(self, input=None):  # noqa: A002
            self.input = input
            return self.stdout, self.stderr

    async def fake_spawn(argv, *, env=None, stdin=None, stdout=None, stderr=None):  # noqa: A002
        calls.append(list(argv))
        if argv[1] == "get" and argv[2] == "secret" and argv[3] == "llm-d-hf-token":
            return _Process(0, b'{"data":{"HF_TOKEN":"existing"}}')
        raise AssertionError(f"unexpected command: {argv}")

    monkeypatch.setattr(composition_module, "spawn", fake_spawn)
    runner = composition_module.RestrictedKubectlRunner(tmp_path / "kubectl", "lens-deploy-")

    await runner.copy_model_secret("lens-deploy-01", "lens-keep", "lens-hf-token", overwrite=False)

    assert len(calls) == 1
    assert calls[0][1:4] == ["get", "secret", "llm-d-hf-token"]


@pytest.mark.asyncio
async def test_copy_model_secret_create_only_refreshes_a_lens_managed_copy(monkeypatch, tmp_path):
    import json

    from llm_d_lens.deploy.runtime import composition as composition_module

    calls: list[list[str]] = []
    applies: list[object] = []

    class _Process:
        def __init__(self, returncode: int, stdout: bytes = b"", stderr: bytes = b"") -> None:
            self.returncode = returncode
            self.stdout = stdout
            self.stderr = stderr
            self.input = None

        async def communicate(self, input=None):  # noqa: A002
            self.input = input
            return self.stdout, self.stderr

    async def fake_spawn(argv, *, env=None, stdin=None, stdout=None, stderr=None):  # noqa: A002
        calls.append(list(argv))
        if argv[1] == "get" and argv[2] == "secret" and argv[3] == "llm-d-hf-token":
            return _Process(
                0,
                b'{"metadata":{"labels":{"app.kubernetes.io/managed-by":"lens"}},"data":{"HF_TOKEN":"b2xk"}}',
            )
        if argv[1] == "get" and argv[2] == "secret" and argv[3] == "lens-hf-token":
            return _Process(0, b'{"data":{"HF_TOKEN":"c291cmNl"}}')
        if argv[1] == "apply":
            process = _Process(0, b"secret/llm-d-hf-token configured")
            applies.append(process)
            return process
        raise AssertionError(f"unexpected command: {argv}")

    monkeypatch.setattr(composition_module, "spawn", fake_spawn)
    runner = composition_module.RestrictedKubectlRunner(tmp_path / "kubectl", "lens-deploy-")

    await runner.copy_model_secret(
        "lens-deploy-01",
        "lens-keep",
        "lens-hf-token",
        overwrite=False,
        labels={"app.kubernetes.io/managed-by": "lens"},
    )

    assert calls[-1][1] == "apply"
    manifest = json.loads(applies[-1].input)
    assert manifest["metadata"]["labels"] == {"app.kubernetes.io/managed-by": "lens"}
    assert manifest["data"] == {"HF_TOKEN": "c291cmNl"}


@pytest.mark.asyncio
async def test_copy_model_secret_create_only_creates_a_labelled_secret_when_missing(monkeypatch, tmp_path):
    import json

    from llm_d_lens.deploy.runtime import composition as composition_module

    calls: list[list[str]] = []
    creates: list[object] = []

    class _Process:
        def __init__(self, returncode: int, stdout: bytes = b"", stderr: bytes = b"") -> None:
            self.returncode = returncode
            self.stdout = stdout
            self.stderr = stderr
            self.input = None

        async def communicate(self, input=None):  # noqa: A002
            self.input = input
            return self.stdout, self.stderr

    async def fake_spawn(argv, *, env=None, stdin=None, stdout=None, stderr=None):  # noqa: A002
        calls.append(list(argv))
        if argv[1] == "get" and argv[2] == "secret" and argv[3] == "llm-d-hf-token":
            return _Process(0, b"")
        if argv[1] == "get" and argv[2] == "secret" and argv[3] == "lens-hf-token":
            return _Process(0, b'{"data":{"HF_TOKEN":"c291cmNl"}}')
        if argv[1] == "create":
            process = _Process(0, b"secret/llm-d-hf-token created")
            creates.append(process)
            return process
        raise AssertionError(f"unexpected command: {argv}")

    monkeypatch.setattr(composition_module, "spawn", fake_spawn)
    runner = composition_module.RestrictedKubectlRunner(tmp_path / "kubectl", "lens-deploy-")

    await runner.copy_model_secret(
        "lens-deploy-01",
        "lens-keep",
        "lens-hf-token",
        overwrite=False,
        labels={"app.kubernetes.io/managed-by": "lens"},
    )

    assert calls[-1][1] == "create"
    assert creates
    manifest = json.loads(creates[-1].input)
    assert manifest["metadata"]["name"] == "llm-d-hf-token"
    assert manifest["metadata"]["namespace"] == "lens-deploy-01"
    assert manifest["metadata"]["labels"] == {"app.kubernetes.io/managed-by": "lens"}
    assert manifest["data"] == {"HF_TOKEN": "c291cmNl"}


@pytest.mark.asyncio
async def test_copy_model_secret_create_only_treats_already_exists_as_success(monkeypatch, tmp_path):
    from llm_d_lens.deploy.runtime import composition as composition_module

    class _Process:
        def __init__(self, returncode: int, stdout: bytes = b"", stderr: bytes = b"") -> None:
            self.returncode = returncode
            self.stdout = stdout
            self.stderr = stderr

        async def communicate(self, input=None):  # noqa: A002
            return self.stdout, self.stderr

    async def fake_spawn(argv, *, env=None, stdin=None, stdout=None, stderr=None):  # noqa: A002
        if argv[1] == "get" and argv[2] == "secret" and argv[3] == "llm-d-hf-token":
            return _Process(0, b"")
        if argv[1] == "get" and argv[2] == "secret" and argv[3] == "lens-hf-token":
            return _Process(0, b'{"data":{"HF_TOKEN":"c291cmNl"}}')
        if argv[1] == "create":
            return _Process(1, b"", b'Error from server (AlreadyExists): secrets "llm-d-hf-token" already exists')
        raise AssertionError(f"unexpected command: {argv}")

    monkeypatch.setattr(composition_module, "spawn", fake_spawn)
    runner = composition_module.RestrictedKubectlRunner(tmp_path / "kubectl", "lens-deploy-")

    await runner.copy_model_secret("lens-deploy-01", "lens-keep", "lens-hf-token", overwrite=False)
