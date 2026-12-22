"""Admin operation script rendering and chart-source resolution."""

from __future__ import annotations

import os
import subprocess
import tarfile
from pathlib import Path

import pytest

from llm_d_lens.cluster.operations import (
    ApplyOptions,
    ChartCRDSource,
    Operation,
    OperationApply,
    OperationRequirement,
    OperationWait,
    build_operations,
)
from llm_d_lens.cluster.plan import normalize_plan, plan_hash, plan_hash16
from llm_d_lens.cluster.remediation import (
    PROTECTED_NAMESPACES,
    AdminScriptSourceUnavailableError,
    AdminScriptValidationError,
    CleanupOperation,
    ResolvedChartCRDs,
    cleanup_cluster_label_value,
    cleanup_digest,
    cleanup_marker_name,
    cleanup_marker_reader_role_name,
    gateway_operator_role_name,
    operator_role_name_for_namespace,
    render_admin_cleanup_script,
    render_admin_operations_script,
    resolve_chart_crds,
    validate_crd_yaml,
    validate_field_manager,
)

CLUSTER_ID = "0123456789abcdef"
LENS_NAMESPACE = f"lens-system-{CLUSTER_ID}"


def _plan(**overrides):
    data = {
        "gateway": {"provider": "gke", "name": "lens-gateway"},
        "accelerators": [],
        "storage": {"kind": "none"},
        "hfTokenSecret": {"tokenSource": "create-secret", "secretNamespace": "lens-gateway"},
        "modelCache": {"enabled": False},
        "stack": {"lwsEnabled": False, "crdsEnabled": False, "imagePrepullEnabled": False},
        "runtime": {"inotifyEnabled": False},
    }
    data.update(overrides)
    return normalize_plan(data, cluster_id=CLUSTER_ID)


def _operations(plan):
    return build_operations(plan, cluster_id=CLUSTER_ID)


def _render(plan, operation_ids, *, resolver=None, completed_operation_ids=()):
    operations = _operations(plan)
    ids = list(operation_ids)
    if "gateway.manifests" in ids and "gateway.namespace" not in ids:
        ids.insert(0, "gateway.namespace")
    return render_admin_operations_script(
        cluster_id=CLUSTER_ID,
        plan=plan,
        operations=operations,
        admin_operation_ids=ids,
        completed_operation_ids=completed_operation_ids,
        resolver=resolver,
    )


def _custom_operation(operation_id: str, *, apply: OperationApply, depends_on=()) -> Operation:
    return Operation(
        id=operation_id,
        step="custom",
        title=operation_id,
        scope="cluster",
        namespace=None,
        apply=apply,
        requirement=OperationRequirement(checks=()),
        depends_on=depends_on,
    )


def _fake_resolver(_source):
    return ResolvedChartCRDs(
        yaml="apiVersion: apiextensions.k8s.io/v1\nkind: CustomResourceDefinition\nmetadata:\n  name: widgets.example.io\n",
        digest="sha256:" + "a" * 64,
    )


def test_manifests_render_with_wait_and_completion_marker():
    plan = _plan()

    generated = _render(plan, ["gateway.manifests"])

    assert "set -euo pipefail" in generated.script
    assert "umask 077" in generated.script
    assert "base64 -d >" in generated.script
    assert f'kubectl apply --namespace {LENS_NAMESPACE} -f "${{LENS_YAML_' in generated.script
    assert "kubectl wait --for=condition=Programmed gateway/lens-gateway" in generated.script
    assert "--timeout=300s" in generated.script
    assert "AddressNotAssigned" not in generated.script
    assert "append_done gateway.manifests" in generated.script
    assert "trap on_exit EXIT" in generated.script
    assert generated.script.rindex("write_marker complete") > generated.script.rindex("append_done gateway.manifests")
    assert generated.marker == {
        "namespace": "default",
        "name": f"lens-admin-handoff-{plan_hash16(plan)}",
    }
    assert generated.plan_hash == plan_hash(plan)
    assert generated.admin_operations == ("gateway.namespace", "gateway.manifests")
    assert f"PLAN_HASH16={plan_hash16(plan)}" in generated.script
    assert 'lens.llm-d.ai/plan-hash: "$PLAN_HASH16"' in generated.script
    assert 'planHash: "$PLAN_HASH"' in generated.script
    assert len(plan_hash16(plan)) <= 63


def test_helm_uses_values_stdin_and_never_set():
    plan = _plan(accelerators=[{"vendor": "nvidia", "mode": "plugin", "rbac": ["escalation"]}])

    generated = _render(plan, ["accelerator.nvidia.plugin.0"])

    assert "helm upgrade --install nvidia-device-plugin" in generated.script
    assert '--values "${LENS_STDIN_' in generated.script
    assert "LENS_STDIN_" in generated.script
    assert "base64 -d >" in generated.script
    assert "--set" not in generated.script
    assert (
        "kubectl rollout status daemonset/nvidia-device-plugin --namespace lens-system-0123456789abcdef"
        in generated.script
    )


def test_admin_script_records_crds_created_by_install_steps():
    plan = _plan()
    crd = {
        "apiVersion": "apiextensions.k8s.io/v1",
        "kind": "CustomResourceDefinition",
        "metadata": {"name": "widgets.example.io"},
        "spec": {"group": "example.io", "names": {"kind": "Widget", "plural": "widgets"}, "scope": "Namespaced"},
    }
    operation = Operation(
        id="crd.install",
        step="crds",
        title="Install a CRD",
        scope="cluster",
        namespace=None,
        apply=OperationApply(
            kind="manifests",
            manifests=(crd,),
            wait=(OperationWait(kind="crd-established", target="crd/widgets.example.io", timeout_seconds=60),),
        ),
        requirement=OperationRequirement(checks=()),
        component_key="gateway.crds",
    )

    generated = render_admin_operations_script(
        cluster_id=CLUSTER_ID,
        plan=plan,
        operations=(operation,),
        admin_operation_ids=("crd.install",),
    )

    assert "CRD_SNAPSHOT_OK=0" in generated.script
    assert 'CRD_CREATED_FILE="$TMP_DIR/crds-created"' in generated.script
    assert "kubectl get crd -o name" in generated.script
    assert 'lens_marker_line "crd.created.$safe_crd"' in generated.script
    assert "DECLARED_CRDS=widgets.example.io" in generated.script
    assert "gateway.crds" in generated.script
    assert generated.script.index("CRD_AFTER=") < generated.script.index("kubectl wait")
    syntax = subprocess.run(["bash", "-n"], input=generated.script, text=True, capture_output=True, check=False)
    assert syntax.returncode == 0, syntax.stderr


def test_pool_cleanup_script_aborts_when_the_claim_cannot_be_read():
    operation = CleanupOperation(
        id="deploy.clean.lens-deploy-01.contents",
        title="Clean deployment resources",
        kind="namespace-contents",
        name="lens-deploy-01",
    )
    rendered = render_admin_cleanup_script(
        cluster_id=CLUSTER_ID,
        operations=(operation,),
        marker_namespace="lens-edit",
    )

    assert "2>/dev/null || true" not in rendered.script
    assert "--ignore-not-found=true -o jsonpath='{.spec.holderIdentity}'" in rendered.script
    assert "Cannot read the claim Lease" in rendered.script
    assert "exit 1" in rendered.script
    syntax = subprocess.run(["bash", "-n"], input=rendered.script, text=True, capture_output=True, check=False)
    assert syntax.returncode == 0, syntax.stderr


def test_pool_cleanup_script_does_not_delete_after_a_claim_read_failure(tmp_path):
    operation = CleanupOperation(
        id="deploy.clean.lens-deploy-01.contents",
        title="Clean deployment resources",
        kind="namespace-contents",
        name="lens-deploy-01",
    )
    rendered = render_admin_cleanup_script(
        cluster_id=CLUSTER_ID,
        operations=(operation,),
        marker_namespace="lens-edit",
    )
    log = tmp_path / "kubectl.log"
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    fake = bin_dir / "kubectl"
    fake.write_text(
        "#!/usr/bin/env bash\n"
        'if [[ "$1" == "get" && "$2" == "lease" ]]; then\n'
        '  printf "forbidden\\n" >&2\n'
        "  exit 1\n"
        "fi\n"
        'printf "%s\\n" "$*" >> "$KUBECTL_LOG"\n',
        encoding="utf-8",
    )
    fake.chmod(0o755)

    result = subprocess.run(
        ["bash", "-c", rendered.script],
        env={
            **os.environ,
            "PATH": f"{bin_dir}:{os.environ.get('PATH', '')}",
            "KUBECTL_LOG": str(log),
        },
        text=True,
        capture_output=True,
        check=False,
    )

    assert result.returncode != 0
    assert "Cannot read the claim Lease" in result.stderr
    calls = log.read_text(encoding="utf-8") if log.exists() else ""
    assert "delete" not in calls


def test_admin_script_embeds_the_pool_initialization_script():
    plan = _plan()
    embedded = render_admin_operations_script(
        cluster_id=CLUSTER_ID,
        plan=plan,
        operations=_operations(plan),
        admin_operation_ids=("gateway.namespace", "gateway.manifests"),
        pool_script="#!/usr/bin/env bash\nset -euo pipefail\necho 'pool ready'\n",
    )
    assert "deployment namespace pool initialization" in embedded.script
    assert "lens-pool.sh" in embedded.script
    syntax = subprocess.run(["bash", "-n"], input=embedded.script, text=True, capture_output=True, check=False)
    assert syntax.returncode == 0, syntax.stderr


def test_command_operations_use_quoted_argv():
    plan = _plan(accelerators=[{"vendor": "intel", "mode": "dra"}])

    generated = _render(plan, ["accelerator.nfd"])

    assert "https://github.com/intel/intel-device-plugins-for-kubernetes" in generated.script
    assert "namespace: lens-system-0123456789abcdef" in generated.script
    assert 'kubectl apply -k "$tmp"' in generated.script
    assert "kubectl wait --for=condition=Established crd/nodefeaturerules.nfd.k8s-sigs.io" in generated.script


def test_manifests_from_chart_embeds_crds_and_never_helm_pull():
    plan = _plan(stack={"lwsEnabled": True, "crdsEnabled": False, "imagePrepullEnabled": False})

    generated = _render(plan, ["lws.namespace", "lws.crds"], resolver=_fake_resolver)

    assert "helm pull" not in generated.script
    assert "kubectl apply --server-side --force-conflicts --field-manager=lens" in generated.script
    assert "base64 -d >" in generated.script
    assert "# source: oci://registry.k8s.io/lws/charts/lws@" in generated.script
    assert generated.source_digests["lws.crds"] == "sha256:" + "a" * 64


def test_apply_options_wait_kinds_and_delete_before_apply():
    operation = _custom_operation(
        "custom.manifests",
        apply=OperationApply(
            kind="manifests",
            manifests=(
                {
                    "apiVersion": "v1",
                    "kind": "ConfigMap",
                    "metadata": {"name": "widgets", "namespace": "team-a"},
                    "data": {"key": "value"},
                },
            ),
            namespace="team-a",
            apply_options=ApplyOptions(
                server_side=True,
                force_conflicts=True,
                timeout_seconds=42,
            ),
            wait=(
                OperationWait(kind="rollout", target="deployment/widgets", namespace="team-a", timeout_seconds=30),
                OperationWait(kind="pvc-bound", target="pvc/cache", namespace="team-a", timeout_seconds=31),
                OperationWait(kind="crd-established", target="crd/widgets.example.io", timeout_seconds=32),
                OperationWait(kind="job-complete", target="job/import", namespace="team-a", timeout_seconds=33),
                OperationWait(kind="gateway-programmed", target="gateway/main", namespace="team-a", timeout_seconds=34),
                OperationWait(kind="helm", target="widget-release", namespace="team-a", timeout_seconds=34),
                OperationWait(kind="node-label", target="example.io/gpu=true", timeout_seconds=35),
                OperationWait(kind="driver-status", target="a=b;c=d", timeout_seconds=36),
            ),
        ),
    )

    generated = render_admin_operations_script(
        cluster_id=CLUSTER_ID,
        plan=_plan(),
        operations=[operation],
        admin_operation_ids=[operation.id],
    )

    script = generated.script
    assert "--server-side --force-conflicts --timeout=42s" in script
    assert "kubectl rollout status deployment/widgets --namespace team-a --timeout=30s" in script
    assert "kubectl wait --for='jsonpath={.status.phase}=Bound' pvc/cache" in script
    assert "kubectl wait --for=condition=Established crd/widgets.example.io" in script
    assert "kubectl wait --for=condition=Complete job/import" in script
    assert "kubectl wait --for=condition=Programmed gateway/main" in script
    assert "helm status widget-release --namespace team-a" in script
    assert "kubectl get nodes -l example.io/gpu=true -o name" in script
    assert "kubectl get daemonsets --all-namespaces -l a=b" in script
    assert "kubectl get daemonsets --all-namespaces -l c=d" in script


def test_driver_status_and_skip_if_driver_ready_support_profile_matchers():
    operation = _custom_operation(
        "accelerator.intel.dra.0",
        apply=OperationApply(
            kind="helm",
            argv=(
                "helm",
                "upgrade",
                "--install",
                "intel-gpu-resource-driver",
                "oci://ghcr.io/intel/intel-resource-drivers-for-kubernetes/intel-gpu-resource-driver-chart",
                "--namespace",
                "intel-gpu-resource-driver",
                "--create-namespace",
                "--version",
                "0.11.0",
                "--values",
                "-",
            ),
            stdin="kubeletPlugin:\n  privileged: true\n",
            namespace="intel-gpu-resource-driver",
            wait=(
                OperationWait(
                    kind="rollout",
                    target="daemonset/intel-gpu-resource-driver-kubelet-plugin",
                    namespace="intel-gpu-resource-driver",
                ),
            ),
            skip_if_driver_ready=(
                "name_contains=intel-gpu-resource-driver;"
                "namespace=intel-gpu-resource-driver;"
                "label=app.kubernetes.io/name=intel-gpu-resource-driver"
            ),
        ),
    )

    generated = render_admin_operations_script(
        cluster_id=CLUSTER_ID,
        plan=_plan(),
        operations=[operation],
        admin_operation_ids=[operation.id],
    )

    script = generated.script
    assert 'index(tolower($1), "intel-gpu-resource-driver")>0' in script
    assert "kubectl get daemonsets --namespace intel-gpu-resource-driver " in script
    assert "kubectl get daemonsets --all-namespaces -l app.kubernetes.io/name=intel-gpu-resource-driver " in script
    assert "Driver already ready for %s; skipping install." in script
    assert "append_done accelerator.intel.dra.0" in script


def test_delete_before_apply_is_rejected_for_admin_operations():
    operation = _custom_operation(
        "custom.delete",
        apply=OperationApply(
            kind="manifests",
            manifests=(
                {
                    "apiVersion": "v1",
                    "kind": "ConfigMap",
                    "metadata": {"name": "widgets"},
                },
            ),
            apply_options=ApplyOptions(delete_before_apply=True),
        ),
    )
    with pytest.raises(AdminScriptValidationError):
        render_admin_operations_script(
            cluster_id=CLUSTER_ID,
            plan=_plan(),
            operations=[operation],
            admin_operation_ids=[operation.id],
        )


def test_dependencies_must_be_rendered_before_dependents():
    first = _custom_operation("first", apply=OperationApply(kind="command", argv=("true",)))
    second = _custom_operation(
        "second",
        apply=OperationApply(kind="command", argv=("true",)),
        depends_on=("first",),
    )

    generated = render_admin_operations_script(
        cluster_id=CLUSTER_ID,
        plan=_plan(),
        operations=[first, second],
        admin_operation_ids=["first", "second"],
    )
    assert generated.script.index("operation: first") < generated.script.index("operation: second")

    with pytest.raises(AdminScriptValidationError):
        render_admin_operations_script(
            cluster_id=CLUSTER_ID,
            plan=_plan(),
            operations=[second, first],
            admin_operation_ids=["first", "second"],
        )


def test_user_secret_lens_and_handoff_identity_objects_are_rejected():
    for operation_id, kind in (
        ("secret.write", "Secret"),
        ("sa.write", "ServiceAccount"),
        ("role.write", "ClusterRole"),
        ("binding.write", "ClusterRoleBinding"),
    ):
        operation = _custom_operation(
            operation_id,
            apply=OperationApply(
                kind="manifests",
                manifests=({"apiVersion": "v1", "kind": kind, "metadata": {"name": "x"}},),
            ),
        )
        with pytest.raises(AdminScriptValidationError):
            render_admin_operations_script(
                cluster_id=CLUSTER_ID,
                plan=_plan(),
                operations=[operation],
                admin_operation_ids=[operation.id],
            )

    lens = _custom_operation("lens.op", apply=OperationApply(kind="lens"))
    lens = Operation(
        id=lens.id,
        step=lens.step,
        title=lens.title,
        scope=lens.scope,
        namespace=lens.namespace,
        apply=lens.apply,
        requirement=lens.requirement,
        executor="lens",
    )
    with pytest.raises(AdminScriptValidationError):
        render_admin_operations_script(
            cluster_id=CLUSTER_ID,
            plan=_plan(),
            operations=[lens],
            admin_operation_ids=[lens.id],
        )


def test_command_values_are_quoted_and_newlines_are_rejected():
    operation = _custom_operation(
        "command.quoted",
        apply=OperationApply(kind="command", argv=("printf", "%s", "a b; $(rm -rf /)")),
    )

    generated = render_admin_operations_script(
        cluster_id=CLUSTER_ID,
        plan=_plan(),
        operations=[operation],
        admin_operation_ids=[operation.id],
    )
    assert "'a b; $(rm -rf /)'" in generated.script

    invalid = _custom_operation(
        "command.invalid",
        apply=OperationApply(kind="command", argv=("printf", "line\nbreak")),
    )
    with pytest.raises(AdminScriptValidationError):
        render_admin_operations_script(
            cluster_id=CLUSTER_ID,
            plan=_plan(),
            operations=[invalid],
            admin_operation_ids=[invalid.id],
        )


@pytest.mark.parametrize("flag", ["--set", "--set=", "--set-string", "--set-file", "--set-literal"])
def test_helm_set_variants_are_rejected(flag):
    helm = _custom_operation(
        "helm.set",
        apply=OperationApply(kind="helm", argv=("helm", "upgrade", "--install", "x", flag, "a=b")),
    )
    with pytest.raises(AdminScriptValidationError):
        render_admin_operations_script(
            cluster_id=CLUSTER_ID,
            plan=_plan(),
            operations=[helm],
            admin_operation_ids=[helm.id],
        )


def _chart_archive(base: Path, *, files: dict[str, str]) -> Path:
    source = base / "source"
    for relative, content in files.items():
        path = source / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content)
    archive = base / "lws.tgz"
    with tarfile.open(archive, "w:gz") as handle:
        for path in sorted(source.rglob("*")):
            handle.add(path, arcname=str(path.relative_to(source)))
    return archive


def _patch_helm_pull(monkeypatch, archive: Path):
    def fake_pull(_source, destination):
        copied = destination / "lws.tgz"
        copied.write_bytes(archive.read_bytes())
        return copied

    monkeypatch.setattr("llm_d_lens.cluster.remediation._helm_pull", fake_pull)


def _fake_execution_bin(bindir: Path) -> Path:
    bindir.mkdir()
    kubectl = bindir / "kubectl"
    kubectl.write_text(
        """#!/usr/bin/env bash
set -e
case "$1" in
  apply)
    file=""
    previous=""
    for argument in "$@"; do
      if [[ "$previous" == "-f" ]]; then file="$argument"; fi
      previous="$argument"
    done
    if [[ -z "$file" || "$file" == "-" ]]; then
      cat > "${MARKER_STDIN:-/dev/null}"
      exit 0
    fi
    # The admin script also writes the stable lens-namespace verification
    # record; tests assert the last *operation* manifest, not that copy.
    [[ "$(basename "$file")" == "record.yaml" ]] && exit 0
    [[ -f "$file" ]] && printf 'yes' >"$RECORD_DIR/exists"
    stat -c '%a' "$file" >"$RECORD_DIR/mode"
    cp "$file" "$RECORD_DIR/content"
    printf '%s' "$file" >"$RECORD_DIR/path"
    exit 0
    ;;
  get)
    if [[ "${2:-}" == "gatewayclass" ]]; then
      echo "Error from server (NotFound): gatewayclasses.gateway.networking.k8s.io not found" >&2
      exit 1
    fi
    exit 0
    ;;
  *) exit 0 ;;
esac
"""
    )
    kubectl.chmod(0o755)
    helm = bindir / "helm"
    helm.write_text(
        """#!/usr/bin/env bash
set -e
previous=""
for argument in "$@"; do
  if [[ "$previous" == "--values" ]]; then
    [[ -f "$argument" ]] && printf 'yes' >"$RECORD_DIR/exists"
    stat -c '%a' "$argument" >"$RECORD_DIR/mode"
    cp "$argument" "$RECORD_DIR/content"
    printf '%s' "$argument" >"$RECORD_DIR/path"
  fi
  previous="$argument"
done
exit 0
"""
    )
    helm.chmod(0o755)
    return bindir


def _run_admin_script(tmp_path: Path, script_text: str) -> tuple[subprocess.CompletedProcess, Path]:
    bindir = _fake_execution_bin(tmp_path / "bin")
    record = tmp_path / "record"
    record.mkdir()
    marker = tmp_path / "marker.yaml"
    script = tmp_path / "admin.sh"
    script.write_text(script_text)
    env = {
        **os.environ,
        "PATH": f"{bindir}:{os.environ['PATH']}",
        "MARKER_CAPTURE": str(marker),
        "MARKER_STDIN": str(marker),
        "RECORD_DIR": str(record),
    }
    result = subprocess.run(["bash", str(script)], env=env, capture_output=True, text=True, timeout=15)
    return result, record


def test_manifest_temp_file_is_created_0600_and_applied(tmp_path):
    generated = _render(_plan(), ["gateway.manifests"])

    result, record = _run_admin_script(tmp_path, generated.script)

    assert result.returncode == 0, result.stderr
    assert (record / "exists").read_text() == "yes"
    assert (record / "mode").read_text().strip() == "600"
    assert "kind: GatewayClass" in (record / "content").read_text()
    assert not Path((record / "path").read_text()).exists()


def test_helm_stdin_temp_file_is_created_0600_and_passed_to_helm(tmp_path):
    generated = _render(
        _plan(accelerators=[{"vendor": "nvidia", "mode": "plugin", "rbac": ["escalation"]}]),
        ["accelerator.nvidia.plugin.0"],
    )

    result, record = _run_admin_script(tmp_path, generated.script)

    assert result.returncode == 0, result.stderr
    assert (record / "exists").read_text() == "yes"
    assert (record / "mode").read_text().strip() == "600"
    assert "nfd:" in (record / "content").read_text()
    assert not Path((record / "path").read_text()).exists()


def test_chart_source_downloads_verifies_caches_and_embed_crds(tmp_path, monkeypatch):
    archive = _chart_archive(
        tmp_path,
        files={"lws/crds/leaderworkersets.yaml": "kind: CustomResourceDefinition\nmetadata:\n  name: lws\n"},
    )
    _patch_helm_pull(monkeypatch, archive)
    source = ChartCRDSource(oci_ref="oci://registry.k8s.io/lws/charts/lws", version="v1.0.0")

    first = resolve_chart_crds(source, cache_root=tmp_path / "cache")
    digest = first.digest
    assert digest.startswith("sha256:")
    assert "kind: CustomResourceDefinition" in first.yaml

    def fail_pull(_source, _destination):
        raise AssertionError("cached chart must not be downloaded again")

    monkeypatch.setattr("llm_d_lens.cluster.remediation._helm_pull", fail_pull)
    second = resolve_chart_crds(source, cache_root=tmp_path / "cache")
    assert second == first


def test_crd_only_rejects_non_crd_and_list(tmp_path, monkeypatch):
    plan = _plan(stack={"lwsEnabled": True, "crdsEnabled": False, "imagePrepullEnabled": False})
    non_crd = ResolvedChartCRDs(
        yaml="apiVersion: v1\nkind: ConfigMap\nmetadata:\n  name: not-a-crd\n",
        digest="sha256:" + "b" * 64,
    )
    with pytest.raises(AdminScriptSourceUnavailableError):
        _render(plan, ["lws.namespace", "lws.crds"], resolver=lambda _source: non_crd)

    listed = ResolvedChartCRDs(
        yaml=(
            "apiVersion: v1\nkind: List\nitems:\n"
            "  - apiVersion: apiextensions.k8s.io/v1\n"
            "    kind: CustomResourceDefinition\n    metadata:\n      name: nested\n"
        ),
        digest="sha256:" + "c" * 64,
    )
    with pytest.raises(AdminScriptSourceUnavailableError):
        _render(plan, ["lws.namespace", "lws.crds"], resolver=lambda _source: listed)


def test_normal_manifest_list_recurses_and_rejects_forbidden_items():
    operation = _custom_operation(
        "list.manifests",
        apply=OperationApply(
            kind="manifests",
            manifests=(
                {
                    "apiVersion": "v1",
                    "kind": "List",
                    "items": [{"apiVersion": "v1", "kind": "Secret", "metadata": {"name": "token"}}],
                },
            ),
        ),
    )
    with pytest.raises(AdminScriptValidationError):
        render_admin_operations_script(
            cluster_id=CLUSTER_ID,
            plan=_plan(),
            operations=[operation],
            admin_operation_ids=[operation.id],
        )


def test_admin_dependency_on_non_admin_is_rejected():
    user = _custom_operation("user.op", apply=OperationApply(kind="command", argv=("true",)))
    admin = _custom_operation(
        "admin.op",
        apply=OperationApply(kind="command", argv=("true",)),
        depends_on=("user.op",),
    )
    with pytest.raises(AdminScriptValidationError):
        render_admin_operations_script(
            cluster_id=CLUSTER_ID,
            plan=_plan(),
            operations=[user, admin],
            admin_operation_ids=["admin.op"],
        )


def test_chart_yaml_delimiter_cannot_escape_base64_block():
    from llm_d_lens.cluster.remediation import _heredoc_name

    malicious = "LENS_BASE64_86A1A717F12F"
    plan = _plan(stack={"lwsEnabled": True, "crdsEnabled": False, "imagePrepullEnabled": False})
    generated = _render(
        plan,
        ["lws.namespace", "lws.crds"],
        resolver=lambda _source: ResolvedChartCRDs(
            yaml=(
                "apiVersion: apiextensions.k8s.io/v1\n"
                "kind: CustomResourceDefinition\n"
                "metadata:\n  name: widgets.example.io\n"
                "  annotations:\n    description: |\n"
                f"      {malicious}\n"
            ),
            digest="sha256:" + "d" * 64,
        ),
    )

    delimiter = _heredoc_name("LENS_BASE64", "lws.crds")
    assert generated.script.count(delimiter) == 2
    assert malicious not in generated.script


def test_source_parse_error_is_fail_closed():
    plan = _plan(stack={"lwsEnabled": True, "crdsEnabled": False, "imagePrepullEnabled": False})
    with pytest.raises(AdminScriptSourceUnavailableError):
        _render(
            plan,
            ["lws.namespace", "lws.crds"],
            resolver=lambda _source: ResolvedChartCRDs(
                yaml="not: [valid",
                digest="sha256:" + "e" * 64,
            ),
        )


def test_node_label_timeout_writes_partial_marker(tmp_path):
    operation = _custom_operation(
        "wait.node",
        apply=OperationApply(
            kind="command",
            argv=("true",),
            wait=(OperationWait(kind="node-label", target="example.io/gpu=true", timeout_seconds=1),),
        ),
    )
    generated = render_admin_operations_script(
        cluster_id=CLUSTER_ID,
        plan=_plan(),
        operations=[operation],
        admin_operation_ids=[operation.id],
    )
    bindir = tmp_path / "bin"
    bindir.mkdir()
    marker = tmp_path / "marker.yaml"
    kubectl = bindir / "kubectl"
    kubectl.write_text(
        "#!/usr/bin/env bash\n"
        'if [[ "$1" == "apply" ]]; then cat >> "$MARKER_CAPTURE"; echo >> "$MARKER_CAPTURE"; exit 0; fi\n'
        'if [[ "$1" == "get" ]]; then exit 0; fi\n'
        "exit 0\n"
    )
    kubectl.chmod(0o755)
    sleep = bindir / "sleep"
    sleep.write_text("#!/usr/bin/env bash\n/bin/sleep 0.2\n")
    sleep.chmod(0o755)
    script = tmp_path / "admin.sh"
    script.write_text(generated.script)
    env = {
        **__import__("os").environ,
        "PATH": f"{bindir}:{__import__('os').environ['PATH']}",
        "MARKER_CAPTURE": str(marker),
    }
    result = __import__("subprocess").run(["bash", str(script)], env=env, capture_output=True, text=True, timeout=10)

    assert result.returncode != 0
    assert "Timed out waiting for the node label" in result.stderr
    assert 'status: "failed"' in marker.read_text()
    assert 'status: "complete"' not in marker.read_text()


def test_chart_pull_oserror_fail_closed(tmp_path, monkeypatch):
    def fail_pull(_source, _destination):
        raise FileNotFoundError("helm unavailable")

    monkeypatch.setattr("llm_d_lens.cluster.remediation._helm_pull", fail_pull)
    with pytest.raises(AdminScriptSourceUnavailableError):
        resolve_chart_crds(
            ChartCRDSource(oci_ref="oci://registry.k8s.io/lws/charts/lws", version="v1.0.3"),
            cache_root=tmp_path / "cache",
        )


def test_chart_crds_invalid_utf8_fail_closed(tmp_path, monkeypatch):
    source = tmp_path / "source"
    crd = source / "lws" / "crds" / "bad.yaml"
    crd.parent.mkdir(parents=True)
    crd.write_bytes(b"\xff\xfe\x00bad")
    archive = tmp_path / "bad.tgz"
    with tarfile.open(archive, "w:gz") as handle:
        for path in sorted(source.rglob("*")):
            handle.add(path, arcname=str(path.relative_to(source)))
    _patch_helm_pull(monkeypatch, archive)

    with pytest.raises(AdminScriptSourceUnavailableError):
        resolve_chart_crds(
            ChartCRDSource(oci_ref="oci://registry.k8s.io/lws/charts/lws", version="v1.0.2"),
            cache_root=tmp_path / "cache",
        )


def test_chart_source_digest_mismatch_and_missing_subdir_fail_closed(tmp_path, monkeypatch):
    archive = _chart_archive(
        tmp_path,
        files={"lws/crds/leaderworkersets.yaml": "kind: CustomResourceDefinition\nmetadata:\n  name: lws\n"},
    )
    _patch_helm_pull(monkeypatch, archive)
    source = ChartCRDSource(
        oci_ref="oci://registry.k8s.io/lws/charts/lws",
        version="v1.0.0",
        digest="sha256:" + "0" * 64,
    )
    with pytest.raises(AdminScriptSourceUnavailableError):
        resolve_chart_crds(source, cache_root=tmp_path / "cache")

    empty_base = tmp_path / "empty"
    empty_base.mkdir()
    empty_archive = _chart_archive(empty_base, files={"lws/Chart.yaml": "name: lws\n"})
    _patch_helm_pull(monkeypatch, empty_archive)
    with pytest.raises(AdminScriptSourceUnavailableError):
        resolve_chart_crds(
            ChartCRDSource(oci_ref="oci://registry.k8s.io/lws/charts/lws", version="v1.0.1"),
            cache_root=tmp_path / "cache-2",
        )


def test_script_has_no_handoff_identity_or_user_secret():
    plan = _plan(accelerators=[{"vendor": "nvidia", "mode": "plugin", "rbac": ["escalation"]}])
    operations = _operations(plan)
    admin_ids = [
        operation.id
        for operation in operations
        if operation.id in {"gateway.namespace", "gateway.manifests", "accelerator.nvidia.plugin.0"}
    ]

    generated = render_admin_operations_script(
        cluster_id=CLUSTER_ID,
        plan=plan,
        operations=operations,
        admin_operation_ids=admin_ids,
    )

    assert "cache.hf-secret" not in generated.script
    assert "HF_TOKEN" not in generated.script
    assert "kind: ServiceAccount" not in generated.script
    assert "kind: ClusterRole" not in generated.script
    assert "kind: ClusterRoleBinding" not in generated.script
    assert "KUBECONFIG" not in generated.script


def test_istio_gateway_wait_is_300s_and_falls_back_to_nodeport(tmp_path):
    plan = _plan(
        gateway={
            "provider": "istio",
            "name": "lens-gateway",
        }
    )
    generated = _render(plan, ["gateway.crds", "gateway.provider.0", "gateway.manifests"])

    script = generated.script
    assert "gw_deadline=$((SECONDS + 300))" in script
    assert "gw_slice=$(( gw_remaining < 15 ? gw_remaining : 15 ))" in script
    assert "kubectl wait --for=condition=Programmed gateway/lens-gateway" in script
    assert 'gw_reason="$(kubectl get gateway/lens-gateway' in script
    assert '"AddressNotAssigned"' in script
    assert "retrying with NodePort" in script
    assert "kind: ConfigMap" in script
    assert "type: NodePort" in script
    assert "kubectl patch gateway/lens-gateway" in script
    # A failed fallback still leaves partial state for a safe rerun.
    assert "trap on_exit EXIT" in script
    script_path = tmp_path / "istio-admin.sh"
    script_path.write_text(script)
    syntax = subprocess.run(["bash", "-n", str(script_path)], capture_output=True, text=True, check=False)
    assert syntax.returncode == 0, syntax.stderr


def test_cleanup_marker_name_dns1123_and_long_id_fallback():
    assert cleanup_marker_name("1234abcd") == "lens-admin-cleanup-1234abcd"
    long_or_upper = cleanup_marker_name("Cluster_Upper_" + "x" * 50)
    assert long_or_upper.startswith("lens-admin-cleanup-")
    assert len(long_or_upper) <= 63
    assert long_or_upper == long_or_upper.lower()


def test_cleanup_digest_deterministic_over_required_ops_only():
    op_a = CleanupOperation(
        id="gateway.namespace",
        title="Delete gw",
        kind="namespace",
        name="lens-gateway-1234abcd",
        required=True,
    )
    op_b = CleanupOperation(
        id="hf-secret.secret",
        title="Delete secret",
        kind="secret",
        name="hf-token",
        namespace="lens-edit",
        required=True,
    )
    op_opt = CleanupOperation(
        id="handoff.marker",
        title="Delete handoff marker",
        kind="configmap",
        name="lens-admin-handoff-1234",
        namespace="lens-edit",
        required=False,
    )

    d1 = cleanup_digest("1234abcd", [op_a, op_b, op_opt])
    d2 = cleanup_digest("1234abcd", [op_b, op_a])
    assert d1 == d2
    assert len(d1) == 64
    assert d1 != cleanup_digest("different", [op_a, op_b])
    assert d1 != cleanup_digest("1234abcd", [op_a])


def test_render_admin_cleanup_script_orders_namespaced_before_namespace_and_writes_marker_last(tmp_path):
    ops = [
        CleanupOperation(
            id="gateway.namespace",
            title="Delete Gateway namespace",
            kind="namespace",
            name="lens-gateway-1234abcd",
            required=True,
        ),
        CleanupOperation(
            id="gateway.resource",
            title="Delete shared Gateway",
            kind="gateway.gateway.networking.k8s.io",
            name="lens-inference-gateway",
            namespace="shared-gw",
            required=True,
        ),
        CleanupOperation(
            id="inotify.daemonset",
            title="Delete sysctl DaemonSet",
            kind="daemonset.apps",
            name="lens-node-sysctl",
            namespace="shared-gw",
            required=False,
        ),
        CleanupOperation(
            id="handoff.marker",
            title="Delete provisioning handoff marker",
            kind="configmap",
            name="lens-admin-handoff-abcd",
            namespace="lens-edit",
            required=False,
        ),
    ]
    rendered = render_admin_cleanup_script(
        cluster_id="1234abcd",
        operations=ops,
        marker_namespace="lens-edit",
        protected_namespaces=("lens-edit",),
    )

    script = rendered.script
    assert rendered.filename == "lens-admin-cleanup-1234abcd.sh"
    assert "write_marker in-progress || true" in script
    assert rendered.can_verify_marker is True
    assert "set -euo pipefail" in script
    assert "umask 077" in script
    assert "--ignore-not-found=true" in script
    assert "if kubectl get crd gateways.gateway.networking.k8s.io >/dev/null 2>&1; then" in script
    assert script.index("kubectl delete gateway.gateway.networking.k8s.io") < script.index(
        "kubectl delete namespace lens-gateway-1234abcd"
    )
    assert script.index("kubectl delete daemonset.apps lens-node-sysctl") < script.index(
        "kubectl delete namespace lens-gateway-1234abcd"
    )
    assert script.rindex("write_marker completed") > script.rindex("kubectl delete namespace lens-gateway-1234abcd")

    # Execute the rendered script against a fake kubectl binary: CRD missing
    # skips the CRD delete without failing, and marker ConfigMap is written last.
    bindir = tmp_path / "bin"
    bindir.mkdir()
    log = tmp_path / "kubectl.log"
    marker = tmp_path / "marker.yaml"
    kubectl = bindir / "kubectl"
    kubectl.write_text(
        "#!/usr/bin/env bash\n"
        "set -e\n"
        'printf "%s\\n" "$*" >> "$KUBECTL_LOG"\n'
        'if [[ "$1" == "get" && "$2" == "crd" ]]; then exit 1; fi\n'
        'if [[ "$1" == "apply" ]]; then cat > "$MARKER_OUT"; fi\n'
        "exit 0\n"
    )
    kubectl.chmod(0o755)
    script_path = tmp_path / rendered.filename
    script_path.write_text(script)
    env = {
        **os.environ,
        "PATH": f"{bindir}:{os.environ['PATH']}",
        "KUBECTL_LOG": str(log),
        "MARKER_OUT": str(marker),
    }
    res = subprocess.run(["bash", str(script_path)], env=env, capture_output=True, text=True, timeout=15)
    assert res.returncode == 0, res.stderr
    calls = log.read_text().splitlines()
    assert not any("gateway.gateway.networking.k8s.io" in line and line.startswith("delete") for line in calls)
    assert any("delete namespace lens-gateway-1234abcd --ignore-not-found=true" in line for line in calls)
    marker_text = marker.read_text()
    assert 'clusterId: "1234abcd"' in marker_text
    assert f'cleanupDigest: "{rendered.cleanup_digest}"' in marker_text
    assert 'status: "completed"' in marker_text
    assert "gateway.namespace" in marker_text
    assert 'op.gateway.namespace.state: "done"' in marker_text


@pytest.mark.parametrize(
    "blocked_ns",
    [
        *sorted(PROTECTED_NAMESPACES),
        "lens-gateway",
        "lens-monitoring",
        "llm-d-bench-storage",
        "lens-storage",
        "lens-edit",
    ],
)
def test_render_admin_cleanup_script_rejects_protected_and_marker_namespaces(blocked_ns):
    op = CleanupOperation(
        id="bad.ns",
        title="Delete protected namespace",
        kind="namespace",
        name=blocked_ns,
        required=True,
    )
    with pytest.raises(AdminScriptValidationError):
        render_admin_cleanup_script(
            cluster_id="1234abcd",
            operations=[op],
            marker_namespace="lens-edit",
        )


def test_render_admin_cleanup_script_allows_cluster_scoped_lens_monitoring_namespace():
    rendered = render_admin_cleanup_script(
        cluster_id="1234abcd",
        operations=[
            CleanupOperation(
                id="monitoring.namespace",
                title="Delete cluster monitoring namespace",
                kind="namespace",
                name="lens-monitoring-1234abcd",
                required=True,
            )
        ],
        marker_namespace="lens-edit",
    )
    assert "kubectl delete namespace lens-monitoring-1234abcd --ignore-not-found=true" in rendered.script


def test_render_admin_cleanup_script_rejects_injection_invalid_names_and_unsupported_kinds():
    bad_ops = [
        CleanupOperation(id="bad.kind", title="Bad", kind="deployment", name="foo", namespace="ns"),
        CleanupOperation(id="bad.inj", title="Bad", kind="secret", name="foo; $(id)", namespace="ns"),
        CleanupOperation(id="bad.nl", title="Bad", kind="secret", name="foo\nbar", namespace="ns"),
        CleanupOperation(id="bad.long", title="Bad", kind="namespace", name="a" * 64),
        CleanupOperation(id="bad.ns", title="Bad", kind="namespace", name="valid-ns", namespace="extra"),
        CleanupOperation(id="bad.no_ns", title="Bad", kind="secret", name="foo", namespace=None),
    ]
    for op in bad_ops:
        with pytest.raises(AdminScriptValidationError):
            render_admin_cleanup_script(cluster_id="1234abcd", operations=[op], marker_namespace="lens-edit")


def test_render_admin_cleanup_script_without_marker_namespace_emits_warning_and_omits_marker():
    op = CleanupOperation(
        id="gateway.namespace",
        title="Delete Gateway namespace",
        kind="namespace",
        name="lens-gateway-1234abcd",
        required=True,
    )
    rendered = render_admin_cleanup_script(
        cluster_id="1234abcd",
        operations=[op],
        marker_namespace=None,
    )
    assert rendered.can_verify_marker is False
    assert rendered.marker == {"namespace": None, "name": "lens-admin-cleanup-1234abcd"}
    assert rendered.warnings
    assert "write_marker" not in rendered.script
    assert "MARKER_YAML" not in rendered.script


def test_cleanup_marker_label_value_handles_long_and_trailing_punctuation_cluster_ids():
    assert cleanup_cluster_label_value("1234abcd") == "1234abcd"
    for bad_id in ("a" * 65, "cluster-trailing-"):
        label = cleanup_cluster_label_value(bad_id)
        assert len(label) == 16
        assert label.isalnum()
        rendered = render_admin_cleanup_script(
            cluster_id=bad_id,
            operations=[
                CleanupOperation(
                    id="gateway.namespace",
                    title="Delete gw ns",
                    kind="namespace",
                    name="lens-gateway-abc",
                    required=True,
                )
            ],
            marker_namespace="lens-edit",
        )
        assert f"CLUSTER_ID={bad_id}" in rendered.script
        assert f"CLUSTER_LABEL={label}" in rendered.script
        assert 'lens.llm-d.ai/cleanup-cluster: "$CLUSTER_LABEL"' in rendered.script
        assert 'clusterId: "$CLUSTER_ID"' in rendered.script


def _assert_bash32_script(name: str, script: str) -> None:
    for forbidden in ("declare -A", "local -A", "mapfile", "readarray", ",,}", "^^}", "|&", ";;&"):
        assert forbidden not in script, f"{name} uses Bash 4 syntax: {forbidden}"
    plain = subprocess.run(["bash", "-n", "-"], input=script, text=True, capture_output=True)
    assert plain.returncode == 0, f"{name}: {plain.stderr}"
    delimiter = f"LENS_ADMIN_SCRIPT_{name}".replace("-", "_").upper()
    assert delimiter not in script
    wrapped = f"bash <<'{delimiter}'\n{script}{delimiter}\n"
    heredoc = subprocess.run(["bash", "-n", "-"], input=wrapped, text=True, capture_output=True)
    assert heredoc.returncode == 0, f"{name} wrapped: {heredoc.stderr}"


def test_generated_admin_scripts_are_bash32_and_heredoc_safe(monkeypatch):
    from llm_d_lens.cluster import registry
    from llm_d_lens.infrastructure.network import hostinfo

    monkeypatch.setattr(
        registry,
        "legacy_authz_cluster_ids",
        lambda _cluster_id: ("deleted-legacy-1", "deleted-legacy-2"),
    )
    monkeypatch.setattr(hostinfo, "current_serving_port", lambda: 3003)
    plan = _plan(
        gateway={
            "provider": "istio",
            "namespace": LENS_NAMESPACE,
            "name": "lens-gw.v1",
            "authzHost": "10.0.0.9",
        },
        stack={"lwsEnabled": False, "crdsEnabled": False, "imagePrepullEnabled": False},
    )
    operations = _operations(plan)
    admin_ids = [
        operation.id
        for operation in operations
        if getattr(operation, "executor", "") != "lens"
        and getattr(getattr(operation, "apply", None), "kind", None) != "lens"
        and not getattr(operation, "user_owned_secrets", False)
    ]
    rendered = render_admin_operations_script(
        cluster_id=CLUSTER_ID,
        plan=plan,
        operations=operations,
        admin_operation_ids=admin_ids,
    )

    scripts = {"cluster-admin": rendered.script}

    from llm_d_lens.model_service.gateway_ops import GatewayOpsService

    apply_docs = [
        {
            "apiVersion": "gateway.networking.k8s.io/v1",
            "kind": "HTTPRoute",
            "metadata": {"name": "public-msg", "namespace": LENS_NAMESPACE},
            "spec": {"rules": []},
        },
        {
            "apiVersion": "v1",
            "kind": "ConfigMap",
            "metadata": {"name": "public-msg-model-map", "namespace": LENS_NAMESPACE},
            "data": {"modelName": "qwen"},
        },
    ]
    ipp_release = {
        "name": "lens-ipp",
        "chart": "oci://registry.example.com/llm-d/llm-d-inference-payload-processor",
        "version": "0.3.0",
        "valuesYaml": "payloadProcessor:\n  name: lens-ipp\n",
        "restart": True,
    }
    for mode in ("routes", "gateway_repair", "ipp_config", "all"):
        scripts[f"handoff-{mode}"] = GatewayOpsService._build_handoff_script(
            cluster_id=CLUSTER_ID,
            gw_ns=LENS_NAMESPACE,
            mode=mode,
            desired_hash="d" * 64,
            marker_namespace="lens-edit",
            marker_name="lens-ms-handoff-" + "d" * 16,
            apply_docs=apply_docs,
            delete_items=[],
            epp_targets=[("lens-deploy-01", "public-epp")],
            ipp_release=ipp_release if mode in ("gateway_repair", "ipp_config", "all") else None,
            gw_name="lens-gw.v1",
            gw_provider="istio",
        )

    from llm_d_lens.storage.contracts import LocalDiskSpec, StorageVolume, StorageVolumeKind
    from llm_d_lens.storage.service import (
        render_storage_cleanup_script,
        render_storage_create_script,
    )

    volume = StorageVolume(
        clusterId=CLUSTER_ID,
        name="cache",
        kind=StorageVolumeKind.LOCAL_DISK,
        capacity="100Gi",
        readOnly=True,
        localDisk=LocalDiskSpec(hostPath="/data/models", namespace="lens-deploy-01"),
    )
    scripts["storage-create"] = render_storage_create_script(volume)
    scripts["storage-cleanup"] = render_storage_cleanup_script(volume, keep_model_files=False)

    from llm_d_lens.monitoring.cluster_stack.service import (
        render_grafana_script,
        render_metrics_reader_rbac_script,
        render_monitoring_stack_script,
    )
    from llm_d_lens.monitoring.deployment.service import render_deployment_monitoring_admin_script

    scripts["monitoring-stack"] = render_monitoring_stack_script(namespace="lens-monitoring")
    scripts["monitoring-grafana"] = render_grafana_script(
        namespace="lens-monitoring", monitoring_namespace="lens-monitoring"
    )
    scripts["monitoring-rbac"] = render_metrics_reader_rbac_script(monitoring_namespace="lens-monitoring")
    scripts["deployment-monitoring"] = render_deployment_monitoring_admin_script(
        "install", namespace="lens-deploy-01", epp_service={"name": "public-epp"}
    )

    for name, script in scripts.items():
        _assert_bash32_script(name, script)

    # Source guard for renderers whose scripts need live cluster state to render
    # (namespace pool) or are tiny wrappers: no Bash 4-only construct may reach a
    # generated script from any renderer module.
    renderer_modules = [
        "llm_d_lens.cluster.component_detection",
        "llm_d_lens.cluster.remediation",
        "llm_d_lens.model_service.gateway_ops",
        "llm_d_lens.deploy.namespace_pool",
        "llm_d_lens.deploy.capabilities",
        "llm_d_lens.deploy.orphans",
        "llm_d_lens.storage.service",
        "llm_d_lens.monitoring.deployment.service",
        "llm_d_lens.monitoring.cluster_stack.service",
        "llm_d_lens.monitoring.accelerator.nvidia_gpu",
        "llm_d_lens.monitoring.accelerator.intel_gpu",
        "llm_d_lens.model_cache.jobs",
    ]
    import importlib

    for module_name in renderer_modules:
        source = Path(importlib.import_module(module_name).__file__).read_text()
        for forbidden in ("declare -A", "local -A", "mapfile", "readarray", ",,}", "^^}", "|&", ";;&"):
            assert forbidden not in source, f"{module_name} renders Bash 4 syntax: {forbidden}"


def test_render_admin_script_includes_gateway_authz_without_requiring_gateway_manifests_as_admin(monkeypatch):
    import base64
    import re

    from llm_d_lens.cluster.remediation import _heredoc_name
    from llm_d_lens.infrastructure.network import hostinfo

    monkeypatch.setattr(hostinfo, "current_serving_port", lambda: 8084)
    monkeypatch.delenv("LENS_MODEL_GATEWAY_AUTHZ_TLS_INSECURE", raising=False)
    plan = _plan(
        gateway={
            "provider": "istio",
            "namespaceMode": "create",
            "name": "lens-gateway",
            "authzHost": "10.0.0.5",
        }
    )
    # gateway.manifests is intentionally omitted from admin_operation_ids (simulating user-owned)
    # while gateway.authz is admin-owned and depends on gateway.namespace, gateway.crds, gateway.provider.0.
    generated = _render(
        plan,
        ["gateway.namespace", "gateway.crds", "gateway.provider.0", "gateway.authz"],
        completed_operation_ids=("gateway.manifests",),
    )

    assert "gateway.authz" in generated.admin_operations
    assert "append_done gateway.authz" in generated.script
    assert "Apply the Gateway ext_authz resources" in generated.script
    assert 'GATEWAY_UID="$(kubectl get gateway' in generated.script
    assert 'sed "s/__LENS_GATEWAY_UID__/$GATEWAY_UID/g"' in generated.script
    delimiter = _heredoc_name("LENS_BASE64", "gateway.authz")
    match = re.search(rf"<<'{delimiter}'\n([A-Za-z0-9+/=\n]+)\n{delimiter}", generated.script)
    assert match is not None
    decoded = base64.b64decode(match.group(1)).decode("utf-8")
    assert "kind: EnvoyFilter" in decoded
    assert "__LENS_GATEWAY_UID__" in decoded
    assert "kind: DestinationRule" in decoded
    assert "idleTimeout: 90s" in decoded
    assert "insecureSkipVerify" not in decoded
    assert "kind: Service" in decoded
    assert "kind: Endpoints" in decoded
    # The record patch must carry the same UID the policy was rendered with.
    assert 'LENS_DETECT_META="${LENS_DETECT_META}gatewayUid=$GATEWAY_UID;"' in generated.script
    assert "op.gateway.authz.gatewayUid" in generated.script
    subprocess.run(["bash", "-n", "-"], input=generated.script, text=True, check=True)


def test_render_admin_cleanup_script_guards_istio_destinationrule_with_crd_check():
    rendered = render_admin_cleanup_script(
        cluster_id="1234abcd",
        operations=[
            CleanupOperation(
                id="gateway.authz_tls_dr",
                title="Delete Istio DestinationRule shared-gw/lens-authz-tls",
                kind="destinationrule.networking.istio.io",
                name="lens-authz-tls",
                namespace="shared-gw",
                required=False,
            )
        ],
        marker_namespace="lens-edit",
    )
    assert "if kubectl get crd destinationrules.networking.istio.io >/dev/null 2>&1; then" in rendered.script
    assert (
        "kubectl delete destinationrule.networking.istio.io lens-authz-tls --namespace shared-gw --ignore-not-found=true"
        in rendered.script
    )


def test_command_bash_s_uses_single_quoted_heredoc_and_falls_back_on_delimiter_or_cr(tmp_path):
    from llm_d_lens.cluster.remediation import _heredoc_name, _render_command

    op_id = "monitoring.stack"
    delimiter = _heredoc_name("LENS_SCRIPT", op_id)
    script_body = 'set -euo pipefail\necho "$HOME" literal\n'
    rendered = _render_command(
        OperationApply(kind="command", argv=("bash", "-s"), stdin=script_body),
        op_id,
    )
    rendered_text = "\n".join(rendered)
    assert f"bash -s <<'{delimiter}'" in rendered_text
    assert "base64 -d" not in rendered_text

    # Single-quoted heredoc executes safely without expanding $HOME inside stdin.
    capture = tmp_path / "out.txt"
    proc = subprocess.run(
        ["bash", "-c", rendered_text.replace("bash -s", f"cat > {capture}")],
        capture_output=True,
        text=True,
        timeout=10,
        check=True,
    )
    assert proc.returncode == 0
    assert "$HOME" in capture.read_text()

    # Fallback to base64 if delimiter appears as a line or stdin contains CR.
    for unsafe_stdin in (f"echo ok\n{delimiter}\necho done\n", "echo ok\r\n"):
        fallback = "\n".join(
            _render_command(
                OperationApply(kind="command", argv=("bash", "-s"), stdin=unsafe_stdin),
                op_id,
            )
        )
        assert "base64 -d >" in fallback
        assert f"<<'{delimiter}'" not in fallback


def test_monitoring_stack_appends_nodeport_discovery_and_populates_marker(monkeypatch, tmp_path):
    from llm_d_lens.monitoring.cluster_stack import service as cluster_stack_service

    seen_calls: list[dict] = []

    def fake_snippet(
        *,
        monitoring_namespace: str = "llm-d-monitoring",
        grafana_namespace: str | None = None,
        emit_marker_vars: bool = True,
    ) -> list[str]:
        seen_calls.append(
            {
                "monitoring_namespace": monitoring_namespace,
                "grafana_namespace": grafana_namespace,
                "emit_marker_vars": emit_marker_vars,
            }
        )
        return [
            'MONITORING_PROMETHEUS_NODE_PORT="30900"',
            'MONITORING_GRAFANA_NODE_PORT="30300"',
            'MONITORING_HOST="10.0.0.42"',
        ]

    monkeypatch.setattr(cluster_stack_service, "render_nodeport_discovery_snippet", fake_snippet, raising=False)
    plan = _plan(monitoring={"mode": "managed", "namespace": "obs-mon"})
    mon_op = _custom_operation(
        "monitoring.stack",
        apply=OperationApply(
            kind="command",
            argv=("bash", "-s"),
            stdin="echo installing monitoring\n",
            namespace="obs-mon",
        ),
    )

    generated = render_admin_operations_script(
        cluster_id=CLUSTER_ID,
        plan=plan,
        operations=[mon_op],
        admin_operation_ids=["monitoring.stack"],
    )

    assert seen_calls == [{"monitoring_namespace": "obs-mon", "grafana_namespace": "obs-mon", "emit_marker_vars": True}]
    assert generated.script.rindex("write_marker complete") > generated.script.rindex(
        'MONITORING_PROMETHEUS_NODE_PORT="30900"'
    )
    assert generated.script.rindex('MONITORING_PROMETHEUS_NODE_PORT="30900"') > generated.script.rindex(
        "append_done monitoring.stack"
    )

    result, _record = _run_admin_script(tmp_path, generated.script)
    assert result.returncode == 0, result.stderr
    marker_text = (tmp_path / "marker.yaml").read_text()
    assert 'prometheusNodePort: "30900"' in marker_text
    assert 'grafanaNodePort: "30300"' in marker_text
    assert 'monitoringHost: "10.0.0.42"' in marker_text


def _admin_script_operation_ids(script: str) -> list[str]:
    return [
        operation_id
        for line in script.splitlines()
        if line.startswith("CURRENT_OP=")
        if (operation_id := line.split("=", 1)[1].strip().strip("'\""))
    ]


@pytest.mark.parametrize(
    ("monitoring", "standalone_grafana"),
    [
        ({"mode": "managed"}, False),
        (
            {
                "mode": "existing",
                "namespace": "monitoring",
                "prometheusUrl": "http://10.0.0.5:9090",
            },
            True,
        ),
    ],
)
def test_admin_script_operations_are_known_to_the_operation_catalog(monitoring, standalone_grafana):
    """Every id the script runs must be a real plan operation.

    A managed stack installs its Grafana inside the same Helm release, so the
    script must not emit a second ``monitoring.grafana`` step for that namespace;
    a reused stack keeps the standalone Grafana operation.
    """

    plan = _plan(monitoring=monitoring)
    operations = _operations(plan)
    known_ids = {operation.id for operation in operations}
    admin_ids = [
        operation.id
        for operation in operations
        if operation.executor != "lens" and operation.apply.kind != "lens" and not operation.user_owned_secrets
    ]

    generated = render_admin_operations_script(
        cluster_id=CLUSTER_ID,
        plan=plan,
        operations=operations,
        admin_operation_ids=admin_ids,
    )

    emitted_ids = _admin_script_operation_ids(generated.script)
    assert emitted_ids
    assert set(emitted_ids) <= known_ids
    assert set(emitted_ids) == set(generated.admin_operations)
    assert ("monitoring.grafana" in emitted_ids) is standalone_grafana
    if standalone_grafana:
        assert "Install or reuse the cluster Grafana" in generated.script
    else:
        # The managed kube-prometheus-stack release owns Grafana in this namespace.
        assert "\ngrafana:" in generated.script
        assert "\n  enabled: true" in generated.script
        assert "Install or reuse the cluster Grafana" not in generated.script
    subprocess.run(["bash", "-n", "-"], input=generated.script, text=True, check=True)


@pytest.mark.parametrize("mode", ["managed", "existing"])
def test_admin_script_grafana_step_uses_the_grafana_namespace(mode):
    monitoring = {
        "mode": mode,
        "namespace": "prometheus-a",
        "grafanaNamespace": "grafana-b",
    }
    if mode == "existing":
        monitoring["prometheusUrl"] = "http://10.0.0.5:9090"
    plan = _plan(monitoring=monitoring)
    operations = _operations(plan)
    admin_ids = [
        operation.id
        for operation in operations
        if operation.executor != "lens" and operation.apply.kind != "lens" and not operation.user_owned_secrets
    ]

    generated = render_admin_operations_script(
        cluster_id=CLUSTER_ID,
        plan=plan,
        operations=operations,
        admin_operation_ids=admin_ids,
    )

    assert "CURRENT_OP=monitoring.grafana" in generated.script
    assert "GRAFANA_NS=grafana-b" in generated.script
    assert "MONITORING_NS=prometheus-a" in generated.script
    assert "Install or reuse the cluster Grafana" in generated.script
    subprocess.run(["bash", "-n", "-"], input=generated.script, text=True, check=True)


def test_nodeport_discovery_runs_after_a_standalone_grafana_install(monkeypatch, tmp_path):
    from llm_d_lens.monitoring.cluster_stack import service as cluster_stack_service

    seen_calls: list[dict] = []

    def fake_snippet(
        *,
        monitoring_namespace: str = "llm-d-monitoring",
        grafana_namespace: str | None = None,
        emit_marker_vars: bool = True,
    ) -> list[str]:
        seen_calls.append(
            {
                "monitoring_namespace": monitoring_namespace,
                "grafana_namespace": grafana_namespace,
                "emit_marker_vars": emit_marker_vars,
            }
        )
        return [
            'MONITORING_PROMETHEUS_NODE_PORT="30900"',
            'MONITORING_GRAFANA_NODE_PORT="31300"',
            'MONITORING_HOST="10.0.0.42"',
        ]

    monkeypatch.setattr(cluster_stack_service, "render_nodeport_discovery_snippet", fake_snippet, raising=False)
    plan = _plan(monitoring={"mode": "managed", "namespace": "prometheus-a", "grafanaNamespace": "grafana-b"})
    stack = _custom_operation(
        "monitoring.stack",
        apply=OperationApply(
            kind="command",
            argv=("bash", "-s"),
            stdin="echo installing stack\n",
            namespace="prometheus-a",
        ),
    )
    grafana = _custom_operation(
        "monitoring.grafana",
        apply=OperationApply(
            kind="command",
            argv=("bash", "-s"),
            stdin="echo installing grafana\n",
            namespace="grafana-b",
        ),
        depends_on=("monitoring.stack",),
    )

    generated = render_admin_operations_script(
        cluster_id=CLUSTER_ID,
        plan=plan,
        operations=[stack, grafana],
        admin_operation_ids=["monitoring.stack", "monitoring.grafana"],
    )

    assert seen_calls == [
        {
            "monitoring_namespace": "prometheus-a",
            "grafana_namespace": "grafana-b",
            "emit_marker_vars": True,
        }
    ]
    assert generated.script.index('MONITORING_GRAFANA_NODE_PORT="31300"') > generated.script.index(
        "append_done monitoring.grafana"
    )

    result, _record = _run_admin_script(tmp_path, generated.script)
    assert result.returncode == 0, result.stderr
    marker_text = (tmp_path / "marker.yaml").read_text()
    assert 'prometheusNodePort: "30900"' in marker_text
    assert 'grafanaNodePort: "31300"' in marker_text


def test_render_admin_cleanup_script_orders_helm_rbac_and_namespace_and_validates_cluster_scoped(tmp_path):
    ops = [
        CleanupOperation(
            id="monitoring.namespace",
            title="Delete monitoring namespace",
            kind="namespace",
            name="llm-d-monitoring",
            required=True,
        ),
        CleanupOperation(
            id="monitoring.rbac.role",
            title="Delete ClusterRole",
            kind="clusterrole",
            name="llm-d-prism-metrics-reader",
            required=True,
        ),
        CleanupOperation(
            id="monitoring.rbac.binding",
            title="Delete ClusterRoleBinding",
            kind="clusterrolebinding",
            name="llm-d-prism-metrics-reader",
            required=True,
        ),
        CleanupOperation(
            id="monitoring.release.llmd",
            title="Uninstall llmd release",
            kind="helm_release",
            name="llmd",
            namespace="llm-d-monitoring",
            required=True,
            lens_owned=True,
        ),
    ]
    rendered = render_admin_cleanup_script(
        cluster_id="1234abcd",
        operations=ops,
        marker_namespace="lens-edit",
    )
    script = rendered.script
    assert [op.kind for op in rendered.operations] == [
        "helm_release",
        "clusterrole",
        "clusterrolebinding",
        "namespace",
    ]
    assert (
        "if command -v helm >/dev/null 2>&1 && helm status llmd --namespace llm-d-monitoring >/dev/null 2>&1; then"
        in script
    )
    assert "helm uninstall llmd --namespace llm-d-monitoring" in script
    assert "helm is required to uninstall the Lens Helm releases in this script." in script
    assert script.index("if ! command -v helm") < script.index("helm uninstall llmd")
    assert "--ignore-not-found" not in script.split("helm uninstall")[1].splitlines()[0]
    assert script.index("helm uninstall llmd --namespace llm-d-monitoring") < script.index(
        "kubectl delete clusterrolebinding llm-d-prism-metrics-reader --ignore-not-found=true"
    )
    assert script.index("kubectl delete clusterrole llm-d-prism-metrics-reader --ignore-not-found=true") < script.index(
        "kubectl delete namespace llm-d-monitoring --ignore-not-found=true"
    )

    with pytest.raises(AdminScriptValidationError):
        render_admin_cleanup_script(
            cluster_id="1234abcd",
            operations=[
                CleanupOperation(
                    id="bad.cr",
                    title="Bad ClusterRole",
                    kind="clusterrole",
                    name="llm-d-prism-metrics-reader",
                    namespace="default",
                )
            ],
            marker_namespace="lens-edit",
        )

    bindir = tmp_path / "bin"
    bindir.mkdir()
    log = tmp_path / "cmd.log"
    marker = tmp_path / "marker.yaml"
    kubectl = bindir / "kubectl"
    kubectl.write_text(
        "#!/usr/bin/env bash\n"
        "set -e\n"
        'printf "kubectl %s\\n" "$*" >> "$CMD_LOG"\n'
        'if [[ "$1" == "apply" ]]; then cat > "$MARKER_CAPTURE"; fi\n'
        "exit 0\n"
    )
    kubectl.chmod(0o755)
    helm = bindir / "helm"
    helm.write_text('#!/usr/bin/env bash\nset -e\nprintf "helm %s\\n" "$*" >> "$CMD_LOG"\nexit 0\n')
    helm.chmod(0o755)
    script_path = tmp_path / "cleanup.sh"
    script_path.write_text(script)
    proc = subprocess.run(
        ["bash", str(script_path)],
        env={
            **os.environ,
            "PATH": f"{bindir}:{os.environ['PATH']}",
            "CMD_LOG": str(log),
            "MARKER_CAPTURE": str(marker),
        },
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert proc.returncode == 0, proc.stderr
    cmds = log.read_text().splitlines()
    assert cmds[0] == "kubectl get namespace lens-edit"
    assert cmds[1] == "kubectl apply -f -"
    assert cmds[2] == "helm status llmd --namespace llm-d-monitoring"
    assert cmds[3] == "helm uninstall llmd --namespace llm-d-monitoring"
    assert "kubectl delete clusterrolebinding llm-d-prism-metrics-reader --ignore-not-found=true" in cmds
    assert "kubectl delete clusterrole llm-d-prism-metrics-reader --ignore-not-found=true" in cmds
    assert "kubectl delete namespace llm-d-monitoring --ignore-not-found=true" in cmds


def test_completed_operation_ids_allows_completed_upstream_and_rejects_uncompleted_or_out_of_order():
    plan = _plan(stack={"lwsEnabled": True, "crdsEnabled": False, "imagePrepullEnabled": False})
    operations = _operations(plan)

    # Without completed_operation_ids, lws.crds alone fails because lws.namespace is not in admin_operation_ids.
    with pytest.raises(AdminScriptValidationError, match="depends on non-admin operation 'lws.namespace'"):
        render_admin_operations_script(
            cluster_id=CLUSTER_ID,
            plan=plan,
            operations=operations,
            admin_operation_ids=["lws.crds"],
            resolver=_fake_resolver,
        )

    # When lws.namespace is already completed (e.g. user_done before runtime 403 on lws.crds),
    # rendering lws.crds alone succeeds and omits lws.namespace from the script.
    generated = render_admin_operations_script(
        cluster_id=CLUSTER_ID,
        plan=plan,
        operations=operations,
        admin_operation_ids=["lws.crds"],
        completed_operation_ids=("lws.namespace",),
        resolver=_fake_resolver,
    )
    assert generated.admin_operations == ("lws.crds",)
    assert "# operation: lws.crds" in generated.script
    assert "# operation: lws.namespace" not in generated.script

    # Unrelated completed_operation_ids do NOT satisfy an uncompleted non-admin dependency.
    with pytest.raises(AdminScriptValidationError, match="depends on non-admin operation 'lws.namespace'"):
        render_admin_operations_script(
            cluster_id=CLUSTER_ID,
            plan=plan,
            operations=operations,
            admin_operation_ids=["lws.crds"],
            completed_operation_ids=("gateway.manifests",),
            resolver=_fake_resolver,
        )

    # Out-of-order admin dependencies are still rejected even if listed in completed_operation_ids.
    first = _custom_operation("first", apply=OperationApply(kind="command", argv=("true",)))
    second = _custom_operation(
        "second",
        apply=OperationApply(kind="command", argv=("true",)),
        depends_on=("first",),
    )
    with pytest.raises(AdminScriptValidationError, match="ordered before dependency 'first'"):
        render_admin_operations_script(
            cluster_id=CLUSTER_ID,
            plan=_plan(),
            operations=[second, first],
            admin_operation_ids=["first", "second"],
            completed_operation_ids=["first"],
        )


def test_validate_crd_yaml_and_validate_field_manager_enforce_strict_contracts():
    valid_crd_yaml = (
        "apiVersion: apiextensions.k8s.io/v1\n"
        "kind: CustomResourceDefinition\n"
        "metadata:\n"
        "  name: leaderworkersets.leaderworkerset.x-k8s.io\n"
        "---\n"
        "apiVersion: apiextensions.k8s.io/v1\n"
        "kind: CustomResourceDefinition\n"
        "metadata:\n"
        "  name: disaggregatedsets.disaggregatedset.x-k8s.io\n"
    )
    validate_crd_yaml(valid_crd_yaml, "lws.crds")

    for bad_yaml in (
        "",
        "   \n---\n",
        "not: [valid",
        "- item1\n- item2\n",
        "apiVersion: v1\nkind: ConfigMap\nmetadata:\n  name: cfg\n",
        "apiVersion: v1\nkind: Secret\nmetadata:\n  name: sec\n",
        "apiVersion: rbac.authorization.k8s.io/v1\nkind: ClusterRole\nmetadata:\n  name: cr\n",
        "apiVersion: apiextensions.k8s.io/v1beta1\nkind: CustomResourceDefinition\nmetadata:\n  name: old.io\n",
        (
            "apiVersion: v1\nkind: List\nitems:\n"
            "  - apiVersion: apiextensions.k8s.io/v1\n"
            "    kind: CustomResourceDefinition\n"
            "    metadata:\n      name: nested.io\n"
        ),
    ):
        with pytest.raises(AdminScriptValidationError):
            validate_crd_yaml(bad_yaml, "lws.crds")

    assert validate_field_manager("lens") == "lens"
    assert validate_field_manager("lens.crd-manager_1") == "lens.crd-manager_1"

    for bad_manager in (
        "",
        "   ",
        "--kubeconfig=/tmp/evil",
        "-f",
        "lens manager",
        "lens=evil",
        "lens/evil",
        "lens\nevil",
        "lens\x00evil",
        "a" * 129,
    ):
        with pytest.raises(AdminScriptValidationError):
            validate_field_manager(bad_manager)

    for bad_source in (
        ChartCRDSource(oci_ref="--post-renderer=/bin/sh", version="1.0.0"),
        ChartCRDSource(oci_ref="oci://registry.k8s.io/lws/charts/lws", version="--help"),
        ChartCRDSource(oci_ref="oci://registry.k8s.io/lws/charts/lws", version="1.0.0", subdir="../outside"),
        ChartCRDSource(oci_ref="oci://registry.k8s.io/lws/charts/lws", version="1.0.0", subdir="/etc"),
    ):
        with pytest.raises(AdminScriptSourceUnavailableError):
            resolve_chart_crds(bad_source)


def test_render_admin_cleanup_script_allows_cluster_storage_namespace_and_role_kinds():
    ops = [
        CleanupOperation(
            id="storage.namespace",
            title="Delete cluster storage namespace",
            kind="namespace",
            name="lens-storage-283db094",
            required=True,
        ),
        CleanupOperation(
            id="storage.rolebinding",
            title="Delete storage operator RoleBinding",
            kind="rolebinding",
            name="lens-storage-operator",
            namespace="lens-storage-283db094",
            required=True,
        ),
        CleanupOperation(
            id="storage.role",
            title="Delete storage operator Role",
            kind="role",
            name="lens-storage-operator",
            namespace="lens-storage-283db094",
            required=True,
        ),
    ]
    rendered = render_admin_cleanup_script(
        cluster_id="283db094",
        operations=ops,
        marker_namespace="team-inference",
    )
    script = rendered.script
    idx_rb = script.index("kubectl delete rolebinding lens-storage-operator --namespace lens-storage-283db094")
    idx_role = script.index("kubectl delete role lens-storage-operator --namespace lens-storage-283db094")
    idx_ns = script.index("kubectl delete namespace lens-storage-283db094 --ignore-not-found=true")
    # Identity RBAC is removed last so it cannot revoke permissions needed by
    # earlier deletes.
    assert idx_rb > idx_ns
    assert idx_role > idx_ns


def test_render_admin_operations_script_emits_storage_rbac_for_sa_user_group_and_unknown(tmp_path):
    import yaml

    from llm_d_lens.cluster.evaluator import storage_operator_role_name
    from llm_d_lens.cluster.operations import build_operations

    storage_role = storage_operator_role_name(CLUSTER_ID)

    plan = _plan(
        storage={
            "kind": "local-disk",
            "hostPath": "/data/models",
            "capacity": "50Gi",
            "purposes": ["model-cache"],
        },
        handoff={"namespace": "team-inference"},
    )
    storage_ns = LENS_NAMESPACE
    assert plan.storage.namespace == storage_ns
    operations = build_operations(plan, cluster_id=CLUSTER_ID)

    # 1. ServiceAccount subject with storage.namespace in admin_operation_ids
    sa_rendered = render_admin_operations_script(
        cluster_id=CLUSTER_ID,
        plan=plan,
        operations=operations,
        admin_operation_ids=("storage.namespace", "storage.pv", "storage.pvc"),
        storage_rbac_namespace=storage_ns,
        storage_rbac_subject={"kind": "ServiceAccount", "name": "runner-sa", "namespace": "team-inference"},
    )
    assert sa_rendered.warnings == ()
    assert sa_rendered.admin_operations == ("storage.namespace", "storage.pv", "storage.pvc")
    ns_done_idx = sa_rendered.script.index("append_done storage.namespace")
    rbac_idx = sa_rendered.script.index(f"# storage RBAC: {storage_role} in {storage_ns}")
    pvc_idx = sa_rendered.script.index("# operation: storage.pvc")
    assert ns_done_idx < rbac_idx < pvc_idx
    assert "ClusterRole" not in sa_rendered.script
    assert (
        f"if ! kubectl get rolebinding {storage_role} --namespace {storage_ns} >/dev/null 2>&1; then"
        in sa_rendered.script
    )

    # Execute against fake kubectl to verify decoded YAML manifests
    bindir = tmp_path / "bin"
    bindir.mkdir()
    applied_dir = tmp_path / "applied"
    applied_dir.mkdir()
    kubectl = bindir / "kubectl"
    kubectl.write_text(
        "#!/usr/bin/env bash\n"
        "set -e\n"
        'if [[ "$1" == "get" && "$2" == "namespace" ]]; then exit 1; fi\n'
        'if [[ "$1" == "get" && "$2" == "rolebinding" ]]; then exit 1; fi\n'
        'if [[ "$1" == "apply" ]]; then\n'
        '  file=""\n'
        "  while (($#)); do\n"
        '    if [[ "$1" == "-f" ]]; then file="$2"; shift 2; continue; fi\n'
        "    shift\n"
        "  done\n"
        '  if [[ "$file" == "-" ]]; then cat > "$APPLIED_DIR/marker.yaml";\n'
        '  elif [[ -n "$file" ]]; then cp "$file" "$APPLIED_DIR/$(basename "$file")"; fi\n'
        "fi\n"
        "exit 0\n"
    )
    kubectl.chmod(0o755)
    script_path = tmp_path / sa_rendered.filename
    script_path.write_text(sa_rendered.script)
    res = subprocess.run(
        ["bash", str(script_path)],
        env={**os.environ, "PATH": f"{bindir}:{os.environ['PATH']}", "APPLIED_DIR": str(applied_dir)},
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert res.returncode == 0, res.stderr
    docs = []
    for yaml_file in sorted(applied_dir.glob("manifests-*.yaml")):
        docs.extend(doc for doc in yaml.safe_load_all(yaml_file.read_text()) if doc)
    kinds = [(doc["kind"], doc["metadata"]["name"], doc["metadata"].get("namespace")) for doc in docs]
    assert ("Role", storage_role, storage_ns) in kinds
    assert ("RoleBinding", storage_role, storage_ns) in kinds
    generated_name = f"lens-{plan.storage.volume_id}"
    assert ("PersistentVolume", generated_name, None) in kinds
    assert ("PersistentVolumeClaim", generated_name, storage_ns) in kinds
    rb_doc = next(doc for doc in docs if doc["kind"] == "RoleBinding")
    assert rb_doc["subjects"] == [{"kind": "ServiceAccount", "name": "runner-sa", "namespace": "team-inference"}]

    # 2. Existing namespace (no storage.namespace op) + User / Group subjects
    existing_plan = _plan(
        storage={
            "kind": "local-disk",
            "namespace": "team-storage",
            "namespaceMode": "existing",
            "hostPath": "/data/models",
            "capacity": "50Gi",
        },
        handoff={"namespace": "team-inference"},
    )
    existing_ops = build_operations(existing_plan, cluster_id=CLUSTER_ID)
    for subj in (
        {"kind": "User", "name": "alice@example.com"},
        {"kind": "Group", "name": "oidc:ml-platform"},
    ):
        ug_rendered = render_admin_operations_script(
            cluster_id=CLUSTER_ID,
            plan=existing_plan,
            operations=existing_ops,
            admin_operation_ids=("storage.namespace", "storage.pv", "storage.pvc"),
            storage_rbac_namespace="team-storage",
            storage_rbac_subject=subj,
        )
        assert (
            'kubectl get "namespace/team-storage" >/dev/null 2>&1 || kubectl create namespace team-storage'
            in ug_rendered.script
        )
        assert ug_rendered.script.index(f"# storage RBAC: {storage_role} in team-storage") < (
            ug_rendered.script.index("# operation: storage.pvc")
        )

    # 3. Unknown subject emits Role only + commented rolebinding guidance + warning
    unknown_rendered = render_admin_operations_script(
        cluster_id=CLUSTER_ID,
        plan=plan,
        operations=operations,
        admin_operation_ids=("storage.namespace", "storage.pv", "storage.pvc"),
        storage_rbac_namespace=storage_ns,
        storage_rbac_subject={"kind": "unknown", "overrideRequired": True},
    )
    assert any(storage_role in w and "without a RoleBinding" in w for w in unknown_rendered.warnings)
    assert (
        f"# kubectl -n {storage_ns} create rolebinding {storage_role} --role={storage_role}" in unknown_rendered.script
    )

    # 4. Invalid namespace or subject fails closed with AdminScriptValidationError
    with pytest.raises(AdminScriptValidationError):
        render_admin_operations_script(
            cluster_id=CLUSTER_ID,
            plan=plan,
            operations=operations,
            admin_operation_ids=("storage.namespace", "storage.pv", "storage.pvc"),
            storage_rbac_namespace="Bad_NS",
            storage_rbac_subject={"kind": "User", "name": "alice"},
        )
    with pytest.raises(AdminScriptValidationError):
        render_admin_operations_script(
            cluster_id=CLUSTER_ID,
            plan=plan,
            operations=operations,
            admin_operation_ids=("storage.namespace", "storage.pv", "storage.pvc"),
            storage_rbac_namespace=storage_ns,
            storage_rbac_subject={"kind": "User", "name": "bad; $(id)"},
        )


def test_admin_script_omits_legacy_storage_satellites_operation():
    plan = _plan(
        storage={
            "kind": "local-disk",
            "hostPath": "/data/models",
            "namespaceMode": "existing",
            "capacity": "50Gi",
            "accessMode": "ReadWriteMany",
            "purposes": ["model-cache"],
            "readOnly": False,
            "adoptExisting": {
                "pvcName": "prism-storage-storage-old",
                "pvName": "prism-storage-storage-old",
                "ownerId": "storage-old",
                "capacity": "50Gi",
                "accessMode": "ReadWriteMany",
            },
        }
    )
    operations = _operations(plan)
    assert "storage.satellites" not in {operation.id for operation in operations}
    with pytest.raises(AdminScriptValidationError, match="unknown admin operations"):
        _render(plan, ["storage.satellites"])

    script = _render(plan, ["gateway.manifests"]).script
    assert "Pre-creating Model Cache satellites" not in script
    assert "ACCEPTED_STORAGE_VOLUME_IDS" not in script
    syntax = subprocess.run(["bash", "-n"], input=script, text=True, capture_output=True, check=False)
    assert syntax.returncode == 0, syntax.stderr


@pytest.mark.parametrize(
    ("provider", "expected_chart_provider", "admin_ids"),
    [
        (
            "istio",
            "istio",
            ["gateway.namespace", "gateway.crds", "gateway.provider.0", "gateway.manifests", "gateway.ipp"],
        ),
        (
            "gke",
            "gke",
            ["gateway.namespace", "gateway.manifests", "gateway.ipp"],
        ),
    ],
)
def test_gateway_ipp_renders_and_executes_in_admin_remediation_script(
    tmp_path,
    provider,
    expected_chart_provider,
    admin_ids,
):
    import yaml

    from llm_d_lens.cluster.remediation import _heredoc_name
    from llm_d_lens.versions import (
        gateway_provider_version,
        inference_payload_processor_chart,
        inference_payload_processor_version,
    )

    plan = _plan(
        gateway={
            "provider": provider,
            "namespaceMode": "create",
            "name": "lens-gateway",
        }
    )
    generated = _render(plan, admin_ids)

    script = generated.script
    delimiter = _heredoc_name("LENS_SCRIPT", "gateway.ipp")
    assert f"bash -s <<'{delimiter}'" in script
    ipp_section = script.split("# operation: gateway.ipp", 1)[1].split("append_done gateway.ipp", 1)[0]
    assert "--set" not in ipp_section
    assert "--create-namespace" not in ipp_section
    assert f"kubectl rollout status deployment/lens-ipp --namespace {LENS_NAMESPACE} --timeout=180s" in ipp_section
    assert "append_done gateway.ipp" in script
    assert script.index("# operation: gateway.manifests") < script.index("# operation: gateway.ipp")

    syntax = subprocess.run(["bash", "-n"], input=script, capture_output=True, text=True, check=False)
    assert syntax.returncode == 0, syntax.stderr

    bindir = tmp_path / "bin"
    bindir.mkdir()
    record = tmp_path / "record"
    record.mkdir()
    cmd_log = tmp_path / "commands.log"
    marker = tmp_path / "marker.yaml"

    istioctl = bindir / "istioctl"
    istio_ver = gateway_provider_version("istio")
    istioctl.write_text(
        f'#!/usr/bin/env bash\nif [[ "$1" == "version" ]]; then echo "client version: {istio_ver}"; fi\nexit 0\n'
    )
    istioctl.chmod(0o755)

    kubectl = bindir / "kubectl"
    kubectl.write_text(
        "#!/usr/bin/env bash\n"
        "set -e\n"
        'printf "kubectl %s\\n" "$*" >> "$CMD_LOG"\n'
        'if [[ "$1" == "get" && "$2" == "gatewayclass" ]]; then\n'
        '  echo "Error from server (NotFound): gatewayclasses.gateway.networking.k8s.io not found" >&2\n'
        "  exit 1\n"
        "fi\n"
        'if [[ "$1" == "get" && "$2" == "endpoints" ]]; then printf \'10.0.0.1 \'; fi\n'
        'if [[ "$1" == "apply" ]]; then\n'
        '  prev=""\n'
        '  for arg in "$@"; do\n'
        '    if [[ "$prev" == "-f" && "$arg" == "-" ]]; then cat > "$MARKER_OUT"; fi\n'
        '    prev="$arg"\n'
        "  done\n"
        "fi\n"
        "exit 0\n"
    )
    kubectl.chmod(0o755)

    helm = bindir / "helm"
    helm.write_text(
        "#!/usr/bin/env bash\n"
        "set -e\n"
        'printf "helm %s\\n" "$*" >> "$CMD_LOG"\n'
        'prev=""\n'
        'for arg in "$@"; do\n'
        '  if [[ "$prev" == "--values" ]]; then\n'
        '    stat -c "%a" "$arg" > "$RECORD_DIR/mode"\n'
        '    cp "$arg" "$RECORD_DIR/values.yaml"\n'
        '    printf "%s" "$arg" > "$RECORD_DIR/values_path"\n'
        "  fi\n"
        '  prev="$arg"\n'
        "done\n"
        "exit 0\n"
    )
    helm.chmod(0o755)

    script_path = tmp_path / "admin.sh"
    script_path.write_text(script)
    isolated_home = tmp_path / "home"
    isolated_home.mkdir()
    res = subprocess.run(
        ["bash", str(script_path)],
        env={
            **os.environ,
            "PATH": f"{bindir}:{os.environ['PATH']}",
            "HOME": str(isolated_home),
            "XDG_CACHE_HOME": str(isolated_home / ".cache"),
            "LENS_CACHE_DIR": "",
            "CMD_LOG": str(cmd_log),
            "MARKER_OUT": str(marker),
            "RECORD_DIR": str(record),
        },
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert res.returncode == 0, res.stderr
    assert (record / "mode").read_text().strip() == "600"
    assert yaml.safe_load((record / "values.yaml").read_text()) == {
        "payloadProcessor": {"name": "lens-ipp"},
        "provider": {"name": expected_chart_provider},
        "inferenceGateway": {"name": "lens-gateway"},
    }
    assert not Path((record / "values_path").read_text()).exists()

    cmds = cmd_log.read_text()
    assert (
        f"helm upgrade --install lens-ipp {inference_payload_processor_chart()} "
        f"--namespace {LENS_NAMESPACE} "
        "--labels lens.llm-d.ai/managed-by=lens,lens.llm-d.ai/release-owner=lens "
        f"--version {inference_payload_processor_version()} "
        "--values "
    ) in cmds
    assert f"kubectl patch deploy lens-ipp -n {LENS_NAMESPACE} --type=strategic -p " in cmds
    assert f"kubectl rollout status deployment/lens-ipp -n {LENS_NAMESPACE} --timeout=180s" in cmds or (
        f"kubectl rollout status deployment/lens-ipp --namespace {LENS_NAMESPACE} --timeout=180s" in cmds
    )
    assert "gateway.ipp" in marker.read_text()


def _run_nvidia_nfd_remediation_scenario(
    tmp_path: Path,
    *,
    deployments_tsv: str = "",
    daemonsets_tsv: str = "",
    driver_ready: bool = False,
    crd_present: bool = True,
    scan_exit: int = 0,
    crd_exit: int = 0,
):
    import yaml

    plan = _plan(accelerators=[{"vendor": "nvidia", "mode": "plugin", "rbac": ["escalation"]}])
    generated = _render(plan, ["accelerator.nvidia.plugin.0"])
    assert "--set" not in generated.script
    syntax = subprocess.run(["bash", "-n"], input=generated.script, capture_output=True, text=True, check=False)
    assert syntax.returncode == 0, syntax.stderr

    bindir = tmp_path / "bin"
    bindir.mkdir()
    record = tmp_path / "record"
    record.mkdir()
    cmd_log = tmp_path / "commands.log"
    marker = tmp_path / "marker.yaml"

    (tmp_path / "deploy.tsv").write_text(deployments_tsv)
    (tmp_path / "ds.tsv").write_text(daemonsets_tsv)
    ready_tsv = "nvidia-device-plugin\t1\t1\n" if driver_ready else ""
    (tmp_path / "ready.tsv").write_text(ready_tsv)

    kubectl = bindir / "kubectl"
    kubectl.write_text(
        "#!/usr/bin/env bash\n"
        "set -e\n"
        'printf "kubectl %s\\n" "$*" >> "$CMD_LOG"\n'
        'if [[ "$1" == "get" && "$2" == "deployments" ]]; then\n'
        f"  if (( {scan_exit} != 0 )); then echo 'Forbidden' >&2; exit {scan_exit}; fi\n"
        '  cat "$DEPLOY_TSV"\n'
        "  exit 0\n"
        "fi\n"
        'if [[ "$1" == "get" && "$2" == "daemonsets" ]]; then\n'
        '  if [[ "$*" == *"--all-namespaces"* && "$*" == *"spec.replicas"* ]]; then\n'
        f"    if (( {scan_exit} != 0 )); then echo 'Forbidden' >&2; exit {scan_exit}; fi\n"
        '    cat "$DS_TSV"\n'
        "  else\n"
        '    cat "$READY_TSV"\n'
        "  fi\n"
        "  exit 0\n"
        "fi\n"
        'if [[ "$1" == "get" && "$2" == "customresourcedefinitions.apiextensions.k8s.io" ]]; then\n'
        f"  if (( {crd_exit} != 0 )); then echo 'Forbidden' >&2; exit {crd_exit}; fi\n"
        f"  if (( {1 if crd_present else 0} )); then echo 'customresourcedefinition.apiextensions.k8s.io/nodefeaturerules.nfd.k8s-sigs.io'; fi\n"
        "  exit 0\n"
        "fi\n"
        'if [[ "$1" == "apply" ]]; then\n'
        '  file=""\n'
        '  prev=""\n'
        '  for arg in "$@"; do\n'
        '    if [[ "$prev" == "-f" ]]; then file="$arg"; fi\n'
        '    prev="$arg"\n'
        "  done\n"
        '  if [[ "$file" == "-" ]]; then cat >> "$MARKER_OUT"; echo >> "$MARKER_OUT"; exit 0; fi\n'
        '  [[ "$(basename "$file")" == "record.yaml" ]] && exit 0\n'
        '  stat -c "%a" "$file" > "$RECORD_DIR/rule_mode"\n'
        '  cp "$file" "$RECORD_DIR/rule.yaml"\n'
        "  exit 0\n"
        "fi\n"
        "exit 0\n"
    )
    kubectl.chmod(0o755)

    helm = bindir / "helm"
    helm.write_text(
        "#!/usr/bin/env bash\n"
        "set -e\n"
        'printf "helm %s\\n" "$*" >> "$CMD_LOG"\n'
        "idx=0\n"
        'prev=""\n'
        'for arg in "$@"; do\n'
        '  if [[ "$prev" == "--values" ]]; then\n'
        "    idx=$((idx + 1))\n"
        '    stat -c "%a" "$arg" > "$RECORD_DIR/values_${idx}_mode"\n'
        '    cp "$arg" "$RECORD_DIR/values_${idx}.yaml"\n'
        "  fi\n"
        '  prev="$arg"\n'
        "done\n"
        'printf "%s" "$idx" > "$RECORD_DIR/values_count"\n'
        "exit 0\n"
    )
    helm.chmod(0o755)

    script_path = tmp_path / "admin.sh"
    script_path.write_text(generated.script)
    res = subprocess.run(
        ["bash", str(script_path)],
        env={
            **os.environ,
            "PATH": f"{bindir}:{os.environ['PATH']}",
            "CMD_LOG": str(cmd_log),
            "MARKER_OUT": str(marker),
            "RECORD_DIR": str(record),
            "DEPLOY_TSV": str(tmp_path / "deploy.tsv"),
            "DS_TSV": str(tmp_path / "ds.tsv"),
            "READY_TSV": str(tmp_path / "ready.tsv"),
        },
        capture_output=True,
        text=True,
        timeout=15,
    )
    merged_values = {}
    if (record / "values_count").exists():
        count = int((record / "values_count").read_text())
        for idx in range(1, count + 1):
            merged_values.update(yaml.safe_load((record / f"values_{idx}.yaml").read_text()) or {})
    return res, record, marker, merged_values, cmd_log.read_text() if cmd_log.exists() else ""


def test_nvidia_admin_script_nfd_coexistence_bare_and_standalone(tmp_path):
    import yaml

    # (a) Bare cluster
    bare_dir = tmp_path / "bare"
    bare_dir.mkdir()
    res, record, _, merged, _ = _run_nvidia_nfd_remediation_scenario(bare_dir)
    assert res.returncode == 0, res.stderr
    assert (record / "values_count").read_text() == "1"
    assert merged == {
        "tolerations": [{"operator": "Exists", "effect": "NoSchedule"}],
        "nfd": {
            "enabled": True,
            "worker": {"tolerations": [{"operator": "Exists", "effect": "NoSchedule"}]},
        },
        "gfd": {"enabled": True},
        "runtimeClassName": "nvidia",
    }
    assert not (record / "rule.yaml").exists()

    # (b) Standalone NFD (node-feature-discovery/nfd-master with app=nfd) + CRD
    ext_dir = tmp_path / "ext"
    ext_dir.mkdir()
    standalone_row = "node-feature-discovery\tnfd-master\t1\t\t\tnfd\t\t\t\t\t\n"
    res, record, _, merged, _ = _run_nvidia_nfd_remediation_scenario(ext_dir, deployments_tsv=standalone_row)
    assert res.returncode == 0, res.stderr
    assert (record / "rule_mode").read_text().strip() == "600"
    rule_doc = yaml.safe_load((record / "rule.yaml").read_text())
    assert rule_doc["metadata"]["name"] == "lens-nvidia-pci-present"
    assert "0302" in rule_doc["spec"]["rules"][0]["matchFeatures"][0]["matchExpressions"]["class"]["value"]
    assert (record / "values_count").read_text() == "2"
    assert (record / "values_2_mode").read_text().strip() == "600"
    assert merged["nfd"] == {"enabled": False}
    assert merged["gfd"] == {"enabled": True}


def test_nvidia_admin_script_nfd_coexistence_no_crd_dual_bundled_and_fail_closed(tmp_path):
    # (b2) Standalone NFD without CRD: warns, skips apply, still passes disable values.
    no_crd_dir = tmp_path / "nocrd"
    no_crd_dir.mkdir()
    standalone_row = "node-feature-discovery\tnfd-master\t1\t\t\tnfd\t\t\t\t\t\n"
    res, record, _, merged, _ = _run_nvidia_nfd_remediation_scenario(
        no_crd_dir, deployments_tsv=standalone_row, crd_present=False
    )
    assert res.returncode == 0, res.stderr
    assert not (record / "rule.yaml").exists()
    assert "nodefeaturerules.nfd.k8s-sigs.io" in res.stderr
    assert merged["nfd"] == {"enabled": False}

    # (c) Dual-NFD with ready plugin DaemonSet: bypasses skip_if_driver_ready!
    dual_dir = tmp_path / "dual"
    dual_dir.mkdir()
    bundled_row = "lens-system-0123456789abcdef\tnvidia-device-plugin-node-feature-discovery-master\t1\t\t\t\t\t\t\tnvidia-device-plugin\t\n"
    res, record, _, merged, _ = _run_nvidia_nfd_remediation_scenario(
        dual_dir, deployments_tsv=standalone_row + bundled_row, driver_ready=True
    )
    assert res.returncode == 0, res.stderr
    assert (record / "rule.yaml").exists()
    assert merged["nfd"] == {"enabled": False}

    # (d) Bundled-only NFD: skips when ready; keeps nfd.enabled=true when not ready.
    bun_ready_dir = tmp_path / "bun-ready"
    bun_ready_dir.mkdir()
    res, record, _, _, cmds = _run_nvidia_nfd_remediation_scenario(
        bun_ready_dir, deployments_tsv=bundled_row, driver_ready=True
    )
    assert res.returncode == 0, res.stderr
    assert "helm upgrade" not in cmds

    bun_unready_dir = tmp_path / "bun-unready"
    bun_unready_dir.mkdir()
    res, record, _, merged, _ = _run_nvidia_nfd_remediation_scenario(
        bun_unready_dir, deployments_tsv=bundled_row, driver_ready=False
    )
    assert res.returncode == 0, res.stderr
    assert (record / "values_count").read_text() == "1"
    assert merged["nfd"] == {
        "enabled": True,
        "worker": {"tolerations": [{"operator": "Exists", "effect": "NoSchedule"}]},
    }

    # (e) Scaled-to-0 external ignored + explicit Helm marker overrides name prefix
    prec_dir = tmp_path / "prec"
    prec_dir.mkdir()
    scaled_zero = "node-feature-discovery\tnfd-master\t0\t\t\tnfd\t\t\t\t\t\n"
    other_release = (
        "lens-system-0123456789abcdef\tnvidia-device-plugin-extra-nfd-master\t1\t\t\t\t\t\t\tother-release\t\n"
    )
    res, record, _, merged, _ = _run_nvidia_nfd_remediation_scenario(
        prec_dir, deployments_tsv=scaled_zero + other_release
    )
    assert res.returncode == 0, res.stderr
    assert (record / "rule.yaml").exists()
    assert merged["nfd"] == {"enabled": False}

    # (f) Fail-closed on 403 during NFD scan or CRD probe
    err_dir = tmp_path / "err"
    err_dir.mkdir()
    res, _, marker, _, _ = _run_nvidia_nfd_remediation_scenario(err_dir, scan_exit=1)
    assert res.returncode != 0
    assert 'status: "failed"' in marker.read_text()

    crd_err_dir = tmp_path / "crd-err"
    crd_err_dir.mkdir()
    res, _, marker, _, _ = _run_nvidia_nfd_remediation_scenario(crd_err_dir, deployments_tsv=standalone_row, crd_exit=1)
    assert res.returncode != 0
    assert 'status: "failed"' in marker.read_text()


def _render_gateway_manifests_only(plan):
    operations = _operations(plan)
    gw_op = next(op for op in operations if op.id == "gateway.manifests")
    return render_admin_operations_script(
        cluster_id=CLUSTER_ID,
        plan=plan,
        operations=operations,
        admin_operation_ids=["gateway.manifests"],
        completed_operation_ids=gw_op.depends_on,
    )


def test_render_admin_script_discovers_gateway_endpoint_when_gateway_is_reused():
    plan = _plan(gateway={"provider": "envoy-ai-gateway", "name": "lens-gateway"})

    generated = _render(plan, ["gateway.namespace"])

    script = generated.script
    assert "Gateway already exists; record its NodePort for the completion marker." in script
    assert "gateway.envoyproxy.io/owning-gateway-name=lens-gateway" in script
    assert 'lens_marker_line "gatewayPort" "$GATEWAY_PORT"' in script
    assert 'GATEWAY_NODE_ADDRESS=""' in script
    assert script.rindex("GATEWAY_NODE_ADDRESS") < script.rindex("write_marker complete")


def test_render_admin_script_omits_gateway_discovery_for_non_nodeport_provider():
    plan = _plan(gateway={"provider": "gke", "name": "lens-gateway"})

    generated = _render(plan, ["gateway.namespace"])

    assert "Gateway already exists; record its NodePort for the completion marker." not in generated.script


def test_gateway_programmed_wait_supports_all_providers_and_respects_service_type(tmp_path, monkeypatch):
    monkeypatch.delenv("LENS_GATEWAY_SERVICE_TYPE", raising=False)

    # Envoy AI Gateway (default + LoadBalancer with explicit port)
    envoy_default = _render_gateway_manifests_only(
        _plan(gateway={"provider": "envoy-ai-gateway", "name": "lens-gateway"})
    )
    assert "kind: EnvoyProxy" in envoy_default.script
    assert "name: lens-gateway-proxy" in envoy_default.script
    assert '"group":"gateway.envoyproxy.io","kind":"EnvoyProxy","name":"lens-gateway-proxy"' in envoy_default.script
    assert "gateway.envoyproxy.io/owning-gateway-name=lens-gateway" in envoy_default.script
    assert (
        "gateway.envoyproxy.io/owning-gateway-name=lens-gateway,"
        "gateway.envoyproxy.io/owning-gateway-namespace=lens-system-0123456789abcdef"
    ) in envoy_default.script
    assert "kubectl get svc -A -l" in envoy_default.script
    assert 'lens_marker_line "gatewayPort" "$GATEWAY_PORT"' in envoy_default.script
    assert 'GATEWAY_NODE_ADDRESS=""' in envoy_default.script
    assert "--namespace lens-system-0123456789abcdef" in envoy_default.script

    envoy_lb = _render_gateway_manifests_only(
        _plan(
            gateway={
                "provider": "envoy-ai-gateway",
                "name": "lens-gateway",
                "serviceType": "LoadBalancer",
                "port": 30080,
            }
        )
    )
    assert "nodePort: 30080" in envoy_lb.script
    assert "type: NodePort" in envoy_lb.script

    # Agentgateway (default + LoadBalancer with explicit port)
    agw_default = _render_gateway_manifests_only(_plan(gateway={"provider": "agentgateway", "name": "lens-gateway"}))
    assert "apiVersion: agentgateway.dev/v1alpha1" in agw_default.script
    assert "kind: AgentgatewayParameters" in agw_default.script
    assert "name: lens-gateway-params" in agw_default.script
    assert (
        '"group":"agentgateway.dev","kind":"AgentgatewayParameters","name":"lens-gateway-params"' in agw_default.script
    )

    agw_lb = _render_gateway_manifests_only(
        _plan(
            gateway={
                "provider": "agentgateway",
                "name": "lens-gateway",
                "serviceType": "LoadBalancer",
                "port": 30081,
            }
        )
    )
    assert "nodePort: 30081" in agw_lb.script
    assert "type: NodePort" in agw_lb.script

    # GKE never gets NodePort fallback
    gke_script = _render_gateway_manifests_only(_plan(gateway={"provider": "gke", "name": "lens-gateway"})).script
    assert "AddressNotAssigned" not in gke_script
    assert "LENS_GATEWAY_NODEPORT" not in gke_script

    # Explicit NodePort or ClusterIP skips NodePort fallback for all NodePort-capable providers
    for provider in ("istio", "envoy-ai-gateway", "agentgateway"):
        for service_type in ("NodePort", "ClusterIP"):
            generated = _render_gateway_manifests_only(
                _plan(
                    gateway={
                        "provider": provider,
                        "name": "lens-gateway",
                        "serviceType": service_type,
                    }
                )
            )
            assert "AddressNotAssigned" not in generated.script
            assert "LENS_GATEWAY_NODEPORT" not in generated.script
            script_file = tmp_path / f"{provider}-{service_type}.sh"
            script_file.write_text(generated.script)
            syntax = subprocess.run(["bash", "-n", str(script_file)], capture_output=True, text=True, check=False)
            assert syntax.returncode == 0, syntax.stderr

    for idx, text in enumerate((envoy_default.script, envoy_lb.script, agw_default.script, agw_lb.script)):
        script_file = tmp_path / f"gw-{idx}.sh"
        script_file.write_text(text)
        syntax = subprocess.run(["bash", "-n", str(script_file)], capture_output=True, text=True, check=False)
        assert syntax.returncode == 0, syntax.stderr


def test_gateway_programmed_wait_rejects_oversized_fallback_resource_name():
    long_name = "a" * 250
    operation = _custom_operation(
        "gateway.manifests",
        apply=OperationApply(
            kind="manifests",
            manifests=(
                {
                    "apiVersion": "gateway.networking.k8s.io/v1",
                    "kind": "GatewayClass",
                    "metadata": {"name": "istio"},
                    "spec": {"controllerName": "istio.io/gateway-controller"},
                },
            ),
            namespace="lens-gateway",
            wait=(
                OperationWait(
                    kind="gateway-programmed",
                    target=f"gateway/{long_name}",
                    namespace="lens-gateway",
                    timeout_seconds=30,
                ),
            ),
        ),
    )
    with pytest.raises(AdminScriptValidationError, match="DNS-1123 subdomain"):
        render_admin_operations_script(
            cluster_id=CLUSTER_ID,
            plan=_plan(),
            operations=[operation],
            admin_operation_ids=[operation.id],
        )


def test_gateway_fallback_helpers_handle_malformed_metadata_and_invalid_names():
    from llm_d_lens.cluster.remediation import gateway_manifest_service_config, gateway_nodeport_fallback_spec

    for provider, kind in (
        ("istio", "ConfigMap"),
        ("envoy-ai-gateway", "EnvoyProxy"),
        ("agentgateway", "AgentgatewayParameters"),
    ):
        manifests = (
            {
                "kind": "Gateway",
                "spec": {"infrastructure": {"parametersRef": {"kind": kind, "name": "gw-ref"}}},
            },
            {"kind": kind, "metadata": ["not-a-mapping"]},
        )
        assert gateway_manifest_service_config(manifests, provider) == (None, None)

    for bad_name, bad_ns in (
        ("a" * 60, "lens-gateway"),
        ("--flag", "lens-gateway"),
        ("lens-gateway", "--flag"),
    ):
        with pytest.raises(AdminScriptValidationError):
            gateway_nodeport_fallback_spec("istio", bad_name, bad_ns)


def _run_gateway_wait_bash_scenario(
    tmp_path: Path,
    script_text: str,
    *,
    scenario: str,
    gateway_reason: str = "AddressNotAssigned",
    gateway_message: str = "no address",
    gateway_accepted: str = "True",
    svc_type: str = "LoadBalancer",
    svc_ingress: str = "",
    fast_sleep: bool = True,
    gatewayclass_error: bool = False,
) -> tuple[subprocess.CompletedProcess, Path, Path]:
    import sys

    bindir = tmp_path / "bin"
    bindir.mkdir()
    state_dir = tmp_path / "state"
    state_dir.mkdir()
    marker_file = tmp_path / "marker.yaml"
    kubectl = bindir / "kubectl"
    kubectl.write_text(
        f"""#!{sys.executable}
import json, os, sys
from pathlib import Path

args = sys.argv[1:]
state = Path(os.environ["STATE_DIR"])
with (state / "calls.jsonl").open("a") as log:
    log.write(json.dumps(args) + "\\n")

cmd = args[0] if args else ""
if cmd == "apply":
    file_arg = args[args.index("-f") + 1] if "-f" in args else "-"
    content = sys.stdin.read() if file_arg == "-" else Path(file_arg).read_text()
    if "lens-admin-handoff-" in content:
        Path(os.environ["MARKER_FILE"]).write_text(content)
    elif "lens-admin-verification" not in content:
        idx = len(list(state.glob("apply_*.yaml")))
        (state / f"apply_{{idx}}.yaml").write_text(content)
    sys.exit(0)

if cmd == "patch":
    if "configmap" in args:
        sys.exit(0)
    (state / "patched").write_text("1")
    with (state / "patches.jsonl").open("a") as p:
        p.write(json.dumps(args) + "\\n")
    sys.exit(0)

if cmd == "wait":
    if os.environ["SCENARIO"] == "working_lb":
        sys.exit(0)
    if os.environ["SCENARIO"] == "always_fail":
        sys.exit(1)
    if (state / "patched").exists():
        sys.exit(0)
    sys.exit(1)

if cmd == "get":
    res = args[1] if len(args) > 1 else ""
    out = args[args.index("-o") + 1] if "-o" in args else ""
    if res == "gatewayclass":
        if os.environ.get("GW_CLASS_ERROR"):
            print("Error from server (Forbidden): gatewayclasses is forbidden", file=sys.stderr)
        else:
            print("Error from server (NotFound): gatewayclasses.gateway.networking.k8s.io not found", file=sys.stderr)
        sys.exit(1)
    if res.startswith("gateway/"):
        if "Programmed" in out and ".reason" in out:
            print(os.environ["GW_REASON"])
        elif "Programmed" in out and ".message" in out:
            print(os.environ["GW_MESSAGE"])
        elif "Accepted" in out:
            print(os.environ["GW_ACCEPTED"])
        sys.exit(0)
    if res == "svc":
        if ".spec.type" in out:
            print(os.environ["SVC_TYPE"])
        elif ".loadBalancer.ingress" in out:
            print(os.environ["SVC_INGRESS"])
        sys.exit(0)
    sys.exit(0)

sys.exit(0)
"""
    )
    kubectl.chmod(0o755)
    if fast_sleep:
        sleep = bindir / "sleep"
        sleep.write_text("#!/usr/bin/env bash\n/bin/sleep 0.02\n")
        sleep.chmod(0o755)
    script = tmp_path / "admin.sh"
    script.write_text(script_text)
    syntax = subprocess.run(["bash", "-n", str(script)], capture_output=True, text=True, check=False)
    assert syntax.returncode == 0, syntax.stderr
    env = {
        **os.environ,
        "PATH": f"{bindir}:{os.environ['PATH']}",
        "STATE_DIR": str(state_dir),
        "MARKER_FILE": str(marker_file),
        "SCENARIO": scenario,
        "GW_CLASS_ERROR": "1" if gatewayclass_error else "",
        "GW_REASON": gateway_reason,
        "GW_MESSAGE": gateway_message,
        "GW_ACCEPTED": gateway_accepted,
        "SVC_TYPE": svc_type,
        "SVC_INGRESS": svc_ingress,
    }
    res = subprocess.run(["bash", str(script)], env=env, capture_output=True, text=True, timeout=15)
    return res, state_dir, marker_file


def test_gateway_wait_bash_working_loadbalancer(tmp_path):
    generated = _render_gateway_manifests_only(_plan(gateway={"provider": "envoy-ai-gateway", "name": "lens-gateway"}))
    res, state, marker = _run_gateway_wait_bash_scenario(tmp_path, generated.script, scenario="working_lb")
    assert res.returncode == 0, res.stderr
    assert not (state / "patched").exists()
    assert len(list(state.glob("apply_*.yaml"))) == 1
    assert 'status: "complete"' in marker.read_text()


@pytest.mark.parametrize(
    ("provider", "expected_kind", "expected_name"),
    [
        ("istio", "ConfigMap", "lens-gateway-config"),
        ("envoy-ai-gateway", "EnvoyProxy", "lens-gateway-proxy"),
        ("agentgateway", "AgentgatewayParameters", "lens-gateway-params"),
    ],
)
def test_gateway_wait_bash_address_not_assigned_fallback(tmp_path, provider, expected_kind, expected_name):
    import yaml

    generated = _render_gateway_manifests_only(_plan(gateway={"provider": provider, "name": "lens-gateway"}))
    res, state, marker = _run_gateway_wait_bash_scenario(
        tmp_path,
        generated.script,
        scenario="fallback",
        gateway_reason="AddressNotAssigned",
    )
    assert res.returncode == 0, res.stderr
    assert (state / "patched").exists()
    fallback_doc = yaml.safe_load((state / "apply_1.yaml").read_text())
    assert fallback_doc["kind"] == expected_kind
    assert fallback_doc["metadata"]["name"] == expected_name
    assert 'status: "complete"' in marker.read_text()


@pytest.mark.parametrize(
    ("provider", "expected_kind", "expected_svc_ns"),
    [
        ("istio", "ConfigMap", LENS_NAMESPACE),
        ("envoy-ai-gateway", "EnvoyProxy", LENS_NAMESPACE),
        ("agentgateway", "AgentgatewayParameters", LENS_NAMESPACE),
    ],
)
def test_gateway_wait_bash_pending_loadbalancer_service_fallback(tmp_path, provider, expected_kind, expected_svc_ns):
    import json

    import yaml

    generated = _render_gateway_manifests_only(_plan(gateway={"provider": provider, "name": "lens-gateway"}))
    res, state, marker = _run_gateway_wait_bash_scenario(
        tmp_path,
        generated.script,
        scenario="fallback",
        gateway_reason="Pending",
        gateway_accepted="True",
        svc_type="LoadBalancer",
        svc_ingress="[]",
    )
    assert res.returncode == 0, res.stderr
    assert (state / "patched").exists()
    calls = [json.loads(line) for line in (state / "calls.jsonl").read_text().splitlines()]
    svc_gets = [c for c in calls if c[:2] == ["get", "svc"]]
    assert len(svc_gets) == 5  # 2 checks x (type + ingress) + the marker port discovery
    assert expected_svc_ns in svc_gets[0]
    if provider == "envoy-ai-gateway":
        discovery = [call for call in svc_gets if "-A" in call]
        assert len(discovery) == 1
        joined = " ".join(discovery[0])
        assert "gateway.envoyproxy.io/owning-gateway-name=lens-gateway" in joined
        assert "gateway.envoyproxy.io/owning-gateway-namespace=lens-system-0123456789abcdef" in joined
    else:
        assert not any("-A" in call for call in svc_gets)
        assert any(
            "--namespace" in call and "gateway.networking.k8s.io/gateway-name=lens-gateway" in " ".join(call)
            for call in svc_gets
        )
    fallback_doc = yaml.safe_load((state / "apply_1.yaml").read_text())
    assert fallback_doc["kind"] == expected_kind
    assert 'status: "complete"' in marker.read_text()


def test_gateway_wait_bash_non_address_failure_writes_partial_marker(tmp_path):
    operation = _custom_operation(
        "gateway.manifests",
        apply=OperationApply(
            kind="manifests",
            manifests=(
                {
                    "apiVersion": "gateway.networking.k8s.io/v1",
                    "kind": "GatewayClass",
                    "metadata": {"name": "envoy-ai-gateway"},
                    "spec": {"controllerName": "gateway.envoyproxy.io/gatewayclass-controller"},
                },
            ),
            namespace="lens-gateway",
            wait=(
                OperationWait(
                    kind="gateway-programmed",
                    target="gateway/lens-gateway",
                    namespace="lens-gateway",
                    timeout_seconds=2,
                ),
            ),
        ),
    )
    generated = render_admin_operations_script(
        cluster_id=CLUSTER_ID,
        plan=_plan(gateway={"provider": "envoy-ai-gateway", "name": "lens-gateway"}),
        operations=[operation],
        admin_operation_ids=[operation.id],
    )
    res, state, marker = _run_gateway_wait_bash_scenario(
        tmp_path,
        generated.script,
        scenario="always_fail",
        gateway_reason="Invalid",
        gateway_message="invalid listener",
        gateway_accepted="False",
        fast_sleep=False,
    )
    assert res.returncode != 0
    assert not (state / "patched").exists()
    assert len(list(state.glob("apply_*.yaml"))) == 1
    assert (
        "Timed out waiting for gateway/lens-gateway to be Programmed (reason: Invalid: invalid listener)" in res.stderr
    )
    assert 'status: "failed"' in marker.read_text()


def _istioctl_operation(
    operation_id: str = "gateway.provider.0",
    *,
    argv: tuple[str, ...] = (
        "istioctl",
        "install",
        "-y",
        "--set",
        "values.pilot.env.ENABLE_GATEWAY_API_INFERENCE_EXTENSION=true",
    ),
    tool: str | None = "istioctl",
    tool_version: str | None = "1.29.10",
    stdin: str | None = None,
) -> Operation:
    return _custom_operation(
        operation_id,
        apply=OperationApply(
            kind="command",
            argv=argv,
            stdin=stdin,
            tool=tool,
            tool_version=tool_version,
        ),
    )


def _write_fake_istioctl_tarball(
    archive_path: Path,
    *,
    version: str = "1.29.10",
    member_name: str = "istioctl",
    symlink_target: str | None = None,
    extra_traversal_member: str | None = None,
    empty_binary: bool = False,
) -> Path:
    import io

    archive_path.parent.mkdir(parents=True, exist_ok=True)
    script_bytes = (
        b""
        if empty_binary
        else (
            "#!/usr/bin/env bash\n"
            "set -e\n"
            'if [[ "$1" == "version" ]]; then\n'
            f'  echo "client version: {version}"\n'
            "  exit 0\n"
            "fi\n"
            'printf "%s\\t%s\\n" "$0" "$*" >> "$ISTIOCTL_LOG"\n'
            'if [[ -n "${ISTIOCTL_STDIN_LOG:-}" && ! -t 0 ]]; then\n'
            '  cat > "$ISTIOCTL_STDIN_LOG"\n'
            "fi\n"
        ).encode()
    )
    with tarfile.open(archive_path, "w:gz") as tf:
        if extra_traversal_member is not None:
            extra_info = tarfile.TarInfo(name=extra_traversal_member)
            extra_data = b"pwned\n"
            extra_info.size = len(extra_data)
            tf.addfile(extra_info, io.BytesIO(extra_data))
        if symlink_target is not None:
            sym_info = tarfile.TarInfo(name=member_name)
            sym_info.type = tarfile.SYMTYPE
            sym_info.linkname = symlink_target
            tf.addfile(sym_info)
        else:
            info = tarfile.TarInfo(name=member_name)
            info.size = len(script_bytes)
            info.mode = 0o755
            tf.addfile(info, io.BytesIO(script_bytes))
    return archive_path


def _setup_isolated_bin(bindir: Path, *, exclude: set[str] | frozenset[str] = frozenset()) -> Path:
    import shutil

    bindir.mkdir(parents=True, exist_ok=True)
    needed_tools = (
        "awk",
        "base64",
        "bash",
        "cat",
        "chmod",
        "cp",
        "curl",
        "date",
        "gzip",
        "mkdir",
        "mktemp",
        "mv",
        "printf",
        "rm",
        "sleep",
        "tar",
        "uname",
        "wget",
    )
    for tool_name in needed_tools:
        if tool_name in exclude:
            continue
        resolved = shutil.which(tool_name)
        if resolved:
            dest = bindir / tool_name
            if not dest.exists():
                dest.symlink_to(resolved)
    return bindir


def _install_fake_kubectl(bindir: Path) -> None:
    kubectl = bindir / "kubectl"
    kubectl.write_text(
        "#!/usr/bin/env bash\n"
        "set -e\n"
        'if [[ "$1" == "get" && "$2" == "endpoints" ]]; then printf \'10.0.0.1 \'; exit 0; fi\n'
        'if [[ "$1" == "apply" ]]; then\n'
        '  file=""; prev=""\n'
        '  for arg in "$@"; do if [[ "$prev" == "-f" ]]; then file="$arg"; fi; prev="$arg"; done\n'
        '  if [[ -z "$file" || "$file" == "-" ]]; then\n'
        '    cat > "${MARKER_CAPTURE}"\n'
        '    printf "marker\\n" >> "${MARKER_COUNT_FILE}"\n'
        "  fi\n"
        "fi\n"
        "exit 0\n"
    )
    kubectl.chmod(0o755)


def test_istioctl_validation_rejects_invalid_inputs_and_resolves_bare_istioctl(monkeypatch):
    # Invalid tool / version combinations raise AdminScriptValidationError.
    invalid_applies = [
        OperationApply(
            kind="manifests",
            manifests=({"apiVersion": "v1", "kind": "ConfigMap", "metadata": {"name": "a"}},),
            tool="istioctl",
            tool_version="1.29.10",
        ),
        OperationApply(
            kind="helm", argv=("helm", "upgrade", "--install", "x", "chart"), tool="istioctl", tool_version="1.29.10"
        ),
        OperationApply(
            kind="manifests",
            manifests=({"apiVersion": "v1", "kind": "ConfigMap", "metadata": {"name": "a"}},),
            tool_version="1.29.10",
        ),
        OperationApply(kind="command", argv=("true",), tool=None, tool_version="1.29.10"),
        OperationApply(
            kind="command", argv=("helm", "upgrade", "--install", "x", "chart"), tool="helm", tool_version="3.14.0"
        ),
        OperationApply(
            kind="command", argv=("kubectl", "apply", "-f", "x.yaml"), tool="istioctl", tool_version="1.29.10"
        ),
        OperationApply(kind="command", argv=("istioctl", "install", "-y"), tool="istioctl", tool_version=None),
        OperationApply(kind="command", argv=("istioctl", "install", "-y"), tool="istioctl", tool_version=""),
        OperationApply(kind="command", argv=("istioctl", "install", "-y"), tool="istioctl", tool_version="v1.29.10"),
        OperationApply(kind="command", argv=("istioctl", "install", "-y"), tool="istioctl", tool_version="../1.29.10"),
        OperationApply(kind="command", argv=("istioctl", "install", "-y"), tool="istioctl", tool_version="1.29.10;id"),
    ]
    for apply in invalid_applies:
        op = _custom_operation("bad.op", apply=apply)
        with pytest.raises(AdminScriptValidationError):
            render_admin_operations_script(
                cluster_id=CLUSTER_ID,
                plan=_plan(),
                operations=[op],
                admin_operation_ids=[op.id],
            )

    # Bare istioctl without tool resolves pinned gateway_provider_version("istio") and emits ensure_istioctl.
    bare_op = _istioctl_operation(tool=None, tool_version=None)
    rendered = render_admin_operations_script(
        cluster_id=CLUSTER_ID,
        plan=_plan(),
        operations=[bare_op],
        admin_operation_ids=[bare_op.id],
    )
    assert "ensure_istioctl ()" not in rendered.script
    assert rendered.script.count("ensure_istioctl() {") == 1
    assert "ensure_istioctl 1.29.10" in rendered.script
    assert '"$LENS_ISTIOCTL_BIN" install -y' in rendered.script

    # If pinned version is missing/invalid, bare istioctl fails closed.
    monkeypatch.setattr("llm_d_lens.cluster.remediation.gateway_provider_version", lambda _p: None)
    with pytest.raises(AdminScriptValidationError):
        render_admin_operations_script(
            cluster_id=CLUSTER_ID,
            plan=_plan(),
            operations=[bare_op],
            admin_operation_ids=[bare_op.id],
        )


def test_ensure_istioctl_helper_emitted_once_only_when_used_and_preserves_stdin(tmp_path):
    no_istio = _custom_operation("cmd.true", apply=OperationApply(kind="command", argv=("true",)))
    no_istio_script = render_admin_operations_script(
        cluster_id=CLUSTER_ID,
        plan=_plan(),
        operations=[no_istio],
        admin_operation_ids=[no_istio.id],
    ).script
    assert "ensure_istioctl" not in no_istio_script
    assert "command -v kubectl >/dev/null 2>&1 || die" in no_istio_script
    assert "command -v helm >/dev/null 2>&1 || die" not in no_istio_script

    helm_wait_op = _custom_operation(
        "cmd.helm_wait",
        apply=OperationApply(
            kind="command",
            argv=("true",),
            wait=(OperationWait(kind="helm", target="widget", namespace="team-a"),),
        ),
    )
    helm_wait_script = render_admin_operations_script(
        cluster_id=CLUSTER_ID,
        plan=_plan(),
        operations=[helm_wait_op],
        admin_operation_ids=[helm_wait_op.id],
    ).script
    assert "command -v helm >/dev/null 2>&1 || die" in helm_wait_script

    istio_ipp_script = _render(
        _plan(
            gateway={
                "provider": "istio",
                "namespaceMode": "create",
                "name": "lens-gateway",
            }
        ),
        ["gateway.namespace", "gateway.crds", "gateway.provider.0", "gateway.manifests", "gateway.ipp"],
    ).script
    assert "command -v helm >/dev/null 2>&1 || die" in istio_ipp_script

    op1 = _istioctl_operation(
        "istio.first", argv=("istioctl", "install", "-y"), stdin="apiVersion: install.istio.io/v1alpha1\n"
    )
    op2 = _istioctl_operation("istio.second", argv=("istioctl", "verify-install"))
    multi_script = render_admin_operations_script(
        cluster_id=CLUSTER_ID,
        plan=_plan(),
        operations=[op1, op2],
        admin_operation_ids=[op1.id, op2.id],
    ).script
    assert multi_script.count("ensure_istioctl() {") == 1
    assert multi_script.count("ensure_istioctl 1.29.10") == 2
    assert '"$LENS_ISTIOCTL_BIN" install -y < "${LENS_STDIN_' in multi_script
    assert '"$LENS_ISTIOCTL_BIN" verify-install' in multi_script
    assert "$(ensure_istioctl" not in multi_script
    syntax = subprocess.run(["bash", "-n"], input=multi_script, capture_output=True, text=True, check=False)
    assert syntax.returncode == 0, syntax.stderr


@pytest.mark.parametrize("member_name", ["istioctl", "./istioctl"])
def test_istioctl_downloads_persists_to_cache_and_second_run_hits_cache(tmp_path, member_name):
    op = _istioctl_operation(stdin="kind: IstioOperator\n")
    generated = render_admin_operations_script(
        cluster_id=CLUSTER_ID,
        plan=_plan(),
        operations=[op],
        admin_operation_ids=[op.id],
    )
    script_path = tmp_path / "admin.sh"
    script_path.write_text(generated.script)

    archive = _write_fake_istioctl_tarball(
        tmp_path / "dist" / "istioctl.tar.gz", version="1.29.10", member_name=member_name
    )
    bindir = _setup_isolated_bin(tmp_path / "bin", exclude={"istioctl", "curl", "wget", "helm"})
    _install_fake_kubectl(bindir)
    curl_log = tmp_path / "curl.log"
    curl = bindir / "curl"
    curl.write_text(
        "#!/usr/bin/env bash\n"
        "set -e\n"
        'printf "%s\\n" "$*" >> "$CURL_LOG"\n'
        'out=""\n'
        'prev=""\n'
        'for arg in "$@"; do\n'
        '  if [[ "$prev" == "-o" ]]; then out="$arg"; fi\n'
        '  prev="$arg"\n'
        "done\n"
        'cp "$FAKE_ARCHIVE" "$out"\n'
    )
    curl.chmod(0o755)

    xdg_cache = tmp_path / "xdg-cache"
    tmp_work = tmp_path / "tmp-work"
    tmp_work.mkdir()
    marker = tmp_path / "marker.yaml"
    marker_count = tmp_path / "marker-count.txt"
    istioctl_log = tmp_path / "istioctl.log"
    stdin_log = tmp_path / "istioctl-stdin.yaml"
    env = {
        "PATH": str(bindir),
        "HOME": str(tmp_path / "home"),
        "XDG_CACHE_HOME": str(xdg_cache),
        "TMPDIR": str(tmp_work),
        "FAKE_ARCHIVE": str(archive),
        "CURL_LOG": str(curl_log),
        "MARKER_CAPTURE": str(marker),
        "MARKER_COUNT_FILE": str(marker_count),
        "ISTIOCTL_LOG": str(istioctl_log),
        "ISTIOCTL_STDIN_LOG": str(stdin_log),
    }

    first = subprocess.run(["bash", str(script_path)], env=env, capture_output=True, text=True, timeout=15)
    assert first.returncode == 0, first.stderr
    cached_bin = xdg_cache / "lens" / "tools" / "istioctl" / "1.29.10" / "istioctl"
    assert cached_bin.is_file() and not cached_bin.is_symlink()
    assert os.access(cached_bin, os.X_OK)
    assert "https://github.com/istio/istio/releases/download/1.29.10/istioctl-1.29.10-" in curl_log.read_text()
    assert "--proto =https --tlsv1.2" in curl_log.read_text()
    assert (
        f"{cached_bin}\tinstall -y --set values.pilot.env.ENABLE_GATEWAY_API_INFERENCE_EXTENSION=true"
        in istioctl_log.read_text()
    )
    assert stdin_log.read_text() == "kind: IstioOperator\n"
    assert 'status: "complete"' in marker.read_text()
    assert marker_count.read_text().splitlines() == ["marker", "marker"]
    assert list(tmp_work.iterdir()) == []

    # Second run: curl configured to fail, must hit persistent cache without invoking curl.
    curl.write_text("#!/usr/bin/env bash\necho 'curl should not run' >&2\nexit 1\n")
    curl.chmod(0o755)
    istioctl_log.unlink()
    marker.unlink()
    marker_count.unlink()
    second = subprocess.run(["bash", str(script_path)], env=env, capture_output=True, text=True, timeout=15)
    assert second.returncode == 0, second.stderr
    assert (
        f"{cached_bin}\tinstall -y --set values.pilot.env.ENABLE_GATEWAY_API_INFERENCE_EXTENSION=true"
        in istioctl_log.read_text()
    )
    assert 'status: "complete"' in marker.read_text()
    assert list(tmp_work.iterdir()) == []


def test_istioctl_unwritable_cache_and_empty_home_fallback_to_tmp_dir(tmp_path):
    op = _istioctl_operation()
    generated = render_admin_operations_script(
        cluster_id=CLUSTER_ID,
        plan=_plan(),
        operations=[op],
        admin_operation_ids=[op.id],
    )
    script_path = tmp_path / "admin.sh"
    script_path.write_text(generated.script)

    archive = _write_fake_istioctl_tarball(tmp_path / "dist" / "istioctl.tar.gz", version="1.29.10")
    bindir = _setup_isolated_bin(tmp_path / "bin", exclude={"istioctl", "curl", "wget", "helm"})
    _install_fake_kubectl(bindir)
    curl = bindir / "curl"
    curl.write_text(
        "#!/usr/bin/env bash\n"
        "set -e\n"
        'out=""; prev=""\n'
        'for arg in "$@"; do\n'
        '  if [[ "$prev" == "-o" ]]; then out="$arg"; fi\n'
        '  prev="$arg"\n'
        "done\n"
        'cp "$FAKE_ARCHIVE" "$out"\n'
    )
    curl.chmod(0o755)

    # 1. Empty HOME (no LENS_CACHE_DIR, no XDG_CACHE_HOME)
    tmp_work_1 = tmp_path / "tmp-work-1"
    tmp_work_1.mkdir()
    istioctl_log_1 = tmp_path / "istioctl-1.log"
    marker_1 = tmp_path / "marker-1.yaml"
    res1 = subprocess.run(
        ["bash", str(script_path)],
        env={
            "PATH": str(bindir),
            "HOME": "",
            "TMPDIR": str(tmp_work_1),
            "FAKE_ARCHIVE": str(archive),
            "MARKER_CAPTURE": str(marker_1),
            "MARKER_COUNT_FILE": str(tmp_path / "mc1.txt"),
            "ISTIOCTL_LOG": str(istioctl_log_1),
        },
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert res1.returncode == 0, res1.stderr
    assert "/bin/istioctl\tinstall -y" in istioctl_log_1.read_text()
    assert 'status: "complete"' in marker_1.read_text()
    assert list(tmp_work_1.iterdir()) == []

    # 2. Read-only LENS_CACHE_DIR (chmod 0o555) falls back cleanly to $TMP_DIR/bin/istioctl
    ro_cache = tmp_path / "ro-cache"
    ro_cache.mkdir()
    ro_cache.chmod(0o555)
    tmp_work_2 = tmp_path / "tmp-work-2"
    tmp_work_2.mkdir()
    istioctl_log_2 = tmp_path / "istioctl-2.log"
    marker_2 = tmp_path / "marker-2.yaml"
    try:
        res2 = subprocess.run(
            ["bash", str(script_path)],
            env={
                "PATH": str(bindir),
                "HOME": str(tmp_path / "home"),
                "LENS_CACHE_DIR": str(ro_cache),
                "TMPDIR": str(tmp_work_2),
                "FAKE_ARCHIVE": str(archive),
                "MARKER_CAPTURE": str(marker_2),
                "MARKER_COUNT_FILE": str(tmp_path / "mc2.txt"),
                "ISTIOCTL_LOG": str(istioctl_log_2),
            },
            capture_output=True,
            text=True,
            timeout=15,
        )
    finally:
        ro_cache.chmod(0o755)
    assert res2.returncode == 0, res2.stderr
    assert "could not cache istioctl 1.29.10" in res2.stderr
    assert "/bin/istioctl\tinstall -y" in istioctl_log_2.read_text()
    assert 'status: "complete"' in marker_2.read_text()
    assert list(tmp_work_2.iterdir()) == []


def test_istioctl_symlink_cache_defense_never_executes_or_overwrites_target(tmp_path):
    op = _istioctl_operation()
    generated = render_admin_operations_script(
        cluster_id=CLUSTER_ID,
        plan=_plan(),
        operations=[op],
        admin_operation_ids=[op.id],
    )
    script_path = tmp_path / "admin.sh"
    script_path.write_text(generated.script)

    archive = _write_fake_istioctl_tarball(tmp_path / "dist" / "istioctl.tar.gz", version="1.29.10")
    bindir = _setup_isolated_bin(tmp_path / "bin", exclude={"istioctl", "curl", "wget", "helm"})
    _install_fake_kubectl(bindir)
    curl = bindir / "curl"
    curl.write_text(
        "#!/usr/bin/env bash\n"
        "set -e\n"
        'out=""; prev=""\n'
        'for arg in "$@"; do\n'
        '  if [[ "$prev" == "-o" ]]; then out="$arg"; fi\n'
        '  prev="$arg"\n'
        "done\n"
        'cp "$FAKE_ARCHIVE" "$out"\n'
    )
    curl.chmod(0o755)

    # Case A: cached binary itself is a symlink to a victim executable
    cache_a = tmp_path / "cache-a"
    ver_dir_a = cache_a / "tools" / "istioctl" / "1.29.10"
    ver_dir_a.mkdir(parents=True)
    victim = tmp_path / "victim-bin"
    victim.write_text('#!/usr/bin/env bash\necho VICTIM_RAN > "$VICTIM_MARKER"\nexit 0\n')
    victim.chmod(0o755)
    original_victim = victim.read_text()
    (ver_dir_a / "istioctl").symlink_to(victim)
    victim_marker = tmp_path / "victim-ran"
    istioctl_log_a = tmp_path / "istioctl-a.log"
    marker_a = tmp_path / "marker-a.yaml"

    res_a = subprocess.run(
        ["bash", str(script_path)],
        env={
            "PATH": str(bindir),
            "LENS_CACHE_DIR": str(cache_a),
            "FAKE_ARCHIVE": str(archive),
            "MARKER_CAPTURE": str(marker_a),
            "MARKER_COUNT_FILE": str(tmp_path / "mca.txt"),
            "ISTIOCTL_LOG": str(istioctl_log_a),
            "VICTIM_MARKER": str(victim_marker),
        },
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert res_a.returncode == 0, res_a.stderr
    assert not victim_marker.exists()
    assert victim.read_text() == original_victim
    assert (ver_dir_a / "istioctl").is_symlink()
    assert "/bin/istioctl\tinstall -y" in istioctl_log_a.read_text()
    assert "could not cache istioctl 1.29.10" in res_a.stderr

    # Case B: cache version directory is a symlink to another directory
    cache_b = tmp_path / "cache-b"
    (cache_b / "tools" / "istioctl").mkdir(parents=True)
    evil_dir = tmp_path / "evil-dir"
    evil_dir.mkdir()
    (cache_b / "tools" / "istioctl" / "1.29.10").symlink_to(evil_dir)
    istioctl_log_b = tmp_path / "istioctl-b.log"
    res_b = subprocess.run(
        ["bash", str(script_path)],
        env={
            "PATH": str(bindir),
            "LENS_CACHE_DIR": str(cache_b),
            "FAKE_ARCHIVE": str(archive),
            "MARKER_CAPTURE": str(tmp_path / "marker-b.yaml"),
            "MARKER_COUNT_FILE": str(tmp_path / "mcb.txt"),
            "ISTIOCTL_LOG": str(istioctl_log_b),
        },
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert res_b.returncode == 0, res_b.stderr
    assert list(evil_dir.iterdir()) == []
    assert "/bin/istioctl\tinstall -y" in istioctl_log_b.read_text()


def test_istioctl_path_matching_token_boundaries_and_air_gapped_fallback(tmp_path):
    op = _istioctl_operation(tool_version="1.29.2")
    generated = render_admin_operations_script(
        cluster_id=CLUSTER_ID,
        plan=_plan(),
        operations=[op],
        admin_operation_ids=[op.id],
    )
    script_path = tmp_path / "admin.sh"
    script_path.write_text(generated.script)

    # 1. Exact version on PATH is reused without downloading.
    bindir_match = _setup_isolated_bin(tmp_path / "bin-match", exclude={"istioctl", "curl", "wget", "helm"})
    _install_fake_kubectl(bindir_match)
    (bindir_match / "curl").write_text("#!/usr/bin/env bash\necho 'curl should not run' >&2\nexit 1\n")
    (bindir_match / "curl").chmod(0o755)
    path_istioctl = bindir_match / "istioctl"
    path_istioctl.write_text(
        "#!/usr/bin/env bash\n"
        'if [[ "$1" == "version" ]]; then echo "client version: 1.29.2"; exit 0; fi\n'
        'printf "%s\\t%s\\n" "$0" "$*" >> "$ISTIOCTL_LOG"\n'
    )
    path_istioctl.chmod(0o755)
    log_match = tmp_path / "match.log"
    marker_match = tmp_path / "marker-match.yaml"
    res_match = subprocess.run(
        ["bash", str(script_path)],
        env={
            "PATH": str(bindir_match),
            "HOME": str(tmp_path / "home-match"),
            "MARKER_CAPTURE": str(marker_match),
            "MARKER_COUNT_FILE": str(tmp_path / "mc-match.txt"),
            "ISTIOCTL_LOG": str(log_match),
        },
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert res_match.returncode == 0, res_match.stderr
    assert f"{path_istioctl}\tinstall -y" in log_match.read_text()
    assert 'status: "complete"' in marker_match.read_text()

    # 2. Mismatched boundary versions (1.29.20, 1.29.2-rc.1) do NOT count as a match;
    #    when download fails, air-gapped fallback warns and uses PATH istioctl.
    for reported_ver in ("1.29.20", "1.29.2-rc.1"):
        case_dir = tmp_path / f"mismatch-{reported_ver}"
        bindir = _setup_isolated_bin(case_dir / "bin", exclude={"istioctl", "curl", "wget", "helm"})
        _install_fake_kubectl(bindir)
        (bindir / "curl").write_text("#!/usr/bin/env bash\necho 'offline' >&2\nexit 6\n")
        (bindir / "curl").chmod(0o755)
        mismatch_bin = bindir / "istioctl"
        mismatch_bin.write_text(
            "#!/usr/bin/env bash\n"
            f'if [[ "$1" == "version" ]]; then echo "client version: {reported_ver}"; exit 0; fi\n'
            'printf "%s\\t%s\\n" "$0" "$*" >> "$ISTIOCTL_LOG"\n'
        )
        mismatch_bin.chmod(0o755)
        log_file = case_dir / "istioctl.log"
        marker = case_dir / "marker.yaml"
        res = subprocess.run(
            ["bash", str(script_path)],
            env={
                "PATH": str(bindir),
                "HOME": str(case_dir / "home"),
                "MARKER_CAPTURE": str(marker),
                "MARKER_COUNT_FILE": str(case_dir / "mc.txt"),
                "ISTIOCTL_LOG": str(log_file),
            },
            capture_output=True,
            text=True,
            timeout=15,
        )
        assert res.returncode == 0, res.stderr
        assert f"using existing istioctl at {mismatch_bin}" in res.stderr
        assert f"{mismatch_bin}\tinstall -y" in log_file.read_text()
        assert 'status: "complete"' in marker.read_text()


def test_istioctl_download_failure_without_path_istioctl_writes_partial_marker_once(tmp_path):
    op = _istioctl_operation()
    generated = render_admin_operations_script(
        cluster_id=CLUSTER_ID,
        plan=_plan(),
        operations=[op],
        admin_operation_ids=[op.id],
    )
    script_path = tmp_path / "admin.sh"
    script_path.write_text(generated.script)

    bindir = _setup_isolated_bin(tmp_path / "bin", exclude={"istioctl", "curl", "wget", "helm"})
    _install_fake_kubectl(bindir)
    (bindir / "curl").write_text("#!/usr/bin/env bash\necho 'network unreachable' >&2\nexit 7\n")
    (bindir / "curl").chmod(0o755)
    marker = tmp_path / "marker.yaml"
    marker_count = tmp_path / "marker-count.txt"
    res = subprocess.run(
        ["bash", str(script_path)],
        env={
            "PATH": str(bindir),
            "HOME": str(tmp_path / "home"),
            "MARKER_CAPTURE": str(marker),
            "MARKER_COUNT_FILE": str(marker_count),
        },
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert res.returncode != 0
    assert (
        "istioctl 1.29.10 is not installed and could not be downloaded from https://github.com/istio/istio/releases/download/1.29.10/"
        in res.stderr
    )
    assert 'status: "failed"' in marker.read_text()
    assert 'status: "complete"' not in marker.read_text()
    assert marker_count.read_text().splitlines() == ["marker", "marker"]


def test_istioctl_rejects_unsafe_archives_and_requires_upfront_kubectl_and_helm(tmp_path):
    op = _istioctl_operation()
    generated = render_admin_operations_script(
        cluster_id=CLUSTER_ID,
        plan=_plan(),
        operations=[op],
        admin_operation_ids=[op.id],
    )
    script_path = tmp_path / "admin.sh"
    script_path.write_text(generated.script)

    # 1. Unsafe archives (symlink member or traversal entry) fail closed with partial marker
    for idx, archive_kwargs in enumerate(
        [
            {"symlink_target": "/etc/passwd"},
            {"extra_traversal_member": "../escape"},
        ]
    ):
        case_dir = tmp_path / f"unsafe-{idx}"
        archive = _write_fake_istioctl_tarball(case_dir / "bad.tar.gz", **archive_kwargs)
        bindir = _setup_isolated_bin(case_dir / "bin", exclude={"istioctl", "curl", "wget", "helm"})
        _install_fake_kubectl(bindir)
        (bindir / "curl").write_text(
            '#!/usr/bin/env bash\nset -e\nout=""; prev=""\n'
            'for a in "$@"; do [[ "$prev" == "-o" ]] && out="$a"; prev="$a"; done\n'
            'cp "$FAKE_ARCHIVE" "$out"\n'
        )
        (bindir / "curl").chmod(0o755)
        marker = case_dir / "marker.yaml"
        res = subprocess.run(
            ["bash", str(script_path)],
            env={
                "PATH": str(bindir),
                "HOME": str(case_dir / "home"),
                "FAKE_ARCHIVE": str(archive),
                "MARKER_CAPTURE": str(marker),
                "MARKER_COUNT_FILE": str(case_dir / "mc.txt"),
            },
            capture_output=True,
            text=True,
            timeout=15,
        )
        assert res.returncode != 0
        assert 'status: "failed"' in marker.read_text()

    # 2. Missing kubectl fails upfront
    no_kubectl_bin = _setup_isolated_bin(tmp_path / "no-kubectl-bin", exclude={"kubectl", "helm", "istioctl"})
    no_kubectl_res = subprocess.run(
        ["bash", str(script_path)],
        env={"PATH": str(no_kubectl_bin), "HOME": str(tmp_path / "h1")},
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert no_kubectl_res.returncode != 0
    assert "kubectl is required on PATH to run this script." in no_kubectl_res.stderr
    assert "command not found" not in no_kubectl_res.stderr

    # 3. Missing helm fails upfront ONLY when script has a helm operation
    helm_op = _custom_operation(
        "helm.op",
        apply=OperationApply(
            kind="helm",
            argv=("helm", "upgrade", "--install", "x", "oci://example.com/chart", "--values", "-"),
            stdin="key: val\n",
        ),
    )
    helm_script = render_admin_operations_script(
        cluster_id=CLUSTER_ID,
        plan=_plan(),
        operations=[helm_op],
        admin_operation_ids=[helm_op.id],
    ).script
    assert 'command -v helm >/dev/null 2>&1 || die "helm is required on PATH to run this script."' in helm_script
    helm_script_path = tmp_path / "helm-admin.sh"
    helm_script_path.write_text(helm_script)
    no_helm_bin = _setup_isolated_bin(tmp_path / "no-helm-bin", exclude={"helm", "istioctl"})
    _install_fake_kubectl(no_helm_bin)
    helm_marker = tmp_path / "helm-marker.yaml"
    no_helm_res = subprocess.run(
        ["bash", str(helm_script_path)],
        env={
            "PATH": str(no_helm_bin),
            "MARKER_CAPTURE": str(helm_marker),
            "MARKER_COUNT_FILE": str(tmp_path / "helm-mc.txt"),
        },
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert no_helm_res.returncode != 0
    assert "helm is required on PATH to run this script." in no_helm_res.stderr
    assert 'status: "failed"' in helm_marker.read_text()


def test_istioctl_uses_wget_fallback_and_home_cache_when_curl_missing(tmp_path):
    op = _istioctl_operation()
    generated = render_admin_operations_script(
        cluster_id=CLUSTER_ID,
        plan=_plan(),
        operations=[op],
        admin_operation_ids=[op.id],
    )
    script_path = tmp_path / "admin.sh"
    script_path.write_text(generated.script)

    archive = _write_fake_istioctl_tarball(tmp_path / "dist" / "istioctl.tar.gz", version="1.29.10")
    bindir = _setup_isolated_bin(tmp_path / "bin", exclude={"istioctl", "curl", "wget", "helm"})
    _install_fake_kubectl(bindir)
    wget = bindir / "wget"
    wget.write_text(
        "#!/usr/bin/env bash\n"
        "set -e\n"
        'out=""; prev=""\n'
        'for arg in "$@"; do\n'
        '  if [[ "$prev" == "-O" ]]; then out="$arg"; fi\n'
        '  prev="$arg"\n'
        "done\n"
        'cp "$FAKE_ARCHIVE" "$out"\n'
    )
    wget.chmod(0o755)

    home_dir = tmp_path / "home"
    marker = tmp_path / "marker.yaml"
    istioctl_log = tmp_path / "istioctl.log"
    res = subprocess.run(
        ["bash", str(script_path)],
        env={
            "PATH": str(bindir),
            "HOME": str(home_dir),
            "FAKE_ARCHIVE": str(archive),
            "MARKER_CAPTURE": str(marker),
            "MARKER_COUNT_FILE": str(tmp_path / "mc.txt"),
            "ISTIOCTL_LOG": str(istioctl_log),
        },
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert res.returncode == 0, res.stderr
    cached_bin = home_dir / ".cache" / "lens" / "tools" / "istioctl" / "1.29.10" / "istioctl"
    assert cached_bin.is_file() and os.access(cached_bin, os.X_OK)
    assert f"{cached_bin}\tinstall -y" in istioctl_log.read_text()
    assert 'status: "complete"' in marker.read_text()


def test_istioctl_cache_path_hardening_and_backslash_archive_and_wget_https_only(tmp_path):
    op = _istioctl_operation()
    generated = render_admin_operations_script(
        cluster_id=CLUSTER_ID,
        plan=_plan(),
        operations=[op],
        admin_operation_ids=[op.id],
    )
    script_path = tmp_path / "admin.sh"
    script_path.write_text(generated.script)

    archive = _write_fake_istioctl_tarball(tmp_path / "dist" / "istioctl.tar.gz", version="1.29.10")
    bindir = _setup_isolated_bin(tmp_path / "bin", exclude={"istioctl", "curl", "wget", "helm"})
    _install_fake_kubectl(bindir)
    (bindir / "curl").write_text(
        "#!/usr/bin/env bash\n"
        "set -e\n"
        'out=""; prev=""\n'
        'for arg in "$@"; do [[ "$prev" == "-o" ]] && out="$arg"; prev="$arg"; done\n'
        'cp "$FAKE_ARCHIVE" "$out"\n'
    )
    (bindir / "curl").chmod(0o755)

    # 1. Trailing // symlink bypass on LENS_CACHE_DIR
    evil_target = tmp_path / "evil-slash-target"
    evil_target.mkdir()
    sym_cache = tmp_path / "sym-cache"
    sym_cache.symlink_to(evil_target)
    log_slash = tmp_path / "log-slash.txt"
    res_slash = subprocess.run(
        ["bash", str(script_path)],
        env={
            "PATH": str(bindir),
            "LENS_CACHE_DIR": f"{sym_cache}//",
            "FAKE_ARCHIVE": str(archive),
            "MARKER_CAPTURE": str(tmp_path / "m-slash.yaml"),
            "MARKER_COUNT_FILE": str(tmp_path / "mc-slash.txt"),
            "ISTIOCTL_LOG": str(log_slash),
        },
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert res_slash.returncode == 0, res_slash.stderr
    assert list(evil_target.iterdir()) == []
    assert "/bin/istioctl\tinstall -y" in log_slash.read_text()

    # 2. Symlinked HOME/.cache and symlinked XDG_CACHE_HOME
    evil_home_cache = tmp_path / "evil-home-cache"
    evil_home_cache.mkdir()
    fake_home = tmp_path / "home-with-sym"
    fake_home.mkdir()
    (fake_home / ".cache").symlink_to(evil_home_cache)
    log_home_sym = tmp_path / "log-home-sym.txt"
    res_home_sym = subprocess.run(
        ["bash", str(script_path)],
        env={
            "PATH": str(bindir),
            "HOME": str(fake_home),
            "FAKE_ARCHIVE": str(archive),
            "MARKER_CAPTURE": str(tmp_path / "m-hsym.yaml"),
            "MARKER_COUNT_FILE": str(tmp_path / "mc-hsym.txt"),
            "ISTIOCTL_LOG": str(log_home_sym),
        },
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert res_home_sym.returncode == 0, res_home_sym.stderr
    assert list(evil_home_cache.iterdir()) == []
    assert "/bin/istioctl\tinstall -y" in log_home_sym.read_text()

    evil_xdg = tmp_path / "evil-xdg"
    evil_xdg.mkdir()
    xdg_sym = tmp_path / "xdg-sym"
    xdg_sym.symlink_to(evil_xdg)
    log_xdg_sym = tmp_path / "log-xdg-sym.txt"
    res_xdg_sym = subprocess.run(
        ["bash", str(script_path)],
        env={
            "PATH": str(bindir),
            "XDG_CACHE_HOME": f"{xdg_sym}/",
            "FAKE_ARCHIVE": str(archive),
            "MARKER_CAPTURE": str(tmp_path / "m-xsym.yaml"),
            "MARKER_COUNT_FILE": str(tmp_path / "mc-xsym.txt"),
            "ISTIOCTL_LOG": str(log_xdg_sym),
        },
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert res_xdg_sym.returncode == 0, res_xdg_sym.stderr
    assert list(evil_xdg.iterdir()) == []
    assert "/bin/istioctl\tinstall -y" in log_xdg_sym.read_text()

    # 3. Relative, option-like, traversal, and root cache paths fall back to TMP_DIR
    for idx, bad_cache in enumerate((".", "-u", str(tmp_path / "a" / ".." / "b"), "/")):
        cwd_dir = tmp_path / f"cwd-{idx}"
        cwd_dir.mkdir()
        log_bad = tmp_path / f"log-bad-{idx}.txt"
        res_bad = subprocess.run(
            ["bash", str(script_path)],
            cwd=cwd_dir,
            env={
                "PATH": str(bindir),
                "LENS_CACHE_DIR": bad_cache,
                "FAKE_ARCHIVE": str(archive),
                "MARKER_CAPTURE": str(tmp_path / f"m-bad-{idx}.yaml"),
                "MARKER_COUNT_FILE": str(tmp_path / f"mc-bad-{idx}.txt"),
                "ISTIOCTL_LOG": str(log_bad),
            },
            capture_output=True,
            text=True,
            timeout=15,
        )
        assert res_bad.returncode == 0, res_bad.stderr
        assert list(cwd_dir.iterdir()) == []
        assert "/bin/istioctl\tinstall -y" in log_bad.read_text()
        assert "could not cache istioctl 1.29.10" in res_bad.stderr

    # 4. Existing directory at cache_bin prevents mv-into-dir and falls back to TMP_DIR
    dir_cache = tmp_path / "dir-cache"
    cache_bin_as_dir = dir_cache / "tools" / "istioctl" / "1.29.10" / "istioctl"
    cache_bin_as_dir.mkdir(parents=True)
    log_dir_bin = tmp_path / "log-dir-bin.txt"
    res_dir_bin = subprocess.run(
        ["bash", str(script_path)],
        env={
            "PATH": str(bindir),
            "LENS_CACHE_DIR": str(dir_cache),
            "FAKE_ARCHIVE": str(archive),
            "MARKER_CAPTURE": str(tmp_path / "m-dbin.yaml"),
            "MARKER_COUNT_FILE": str(tmp_path / "mc-dbin.txt"),
            "ISTIOCTL_LOG": str(log_dir_bin),
        },
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert res_dir_bin.returncode == 0, res_dir_bin.stderr
    assert cache_bin_as_dir.is_dir()
    assert list(cache_bin_as_dir.iterdir()) == []
    assert "/bin/istioctl\tinstall -y" in log_dir_bin.read_text()

    # 5. Backslash in tarball member name is rejected fail-closed
    backslash_archive = _write_fake_istioctl_tarball(
        tmp_path / "dist" / "backslash.tar.gz",
        extra_traversal_member="foo\\bar",
    )
    marker_bs = tmp_path / "m-bs.yaml"
    res_bs = subprocess.run(
        ["bash", str(script_path)],
        env={
            "PATH": str(bindir),
            "LENS_CACHE_DIR": str(tmp_path / "bs-cache"),
            "FAKE_ARCHIVE": str(backslash_archive),
            "MARKER_CAPTURE": str(marker_bs),
            "MARKER_COUNT_FILE": str(tmp_path / "mc-bs.txt"),
        },
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert res_bs.returncode != 0
    assert 'status: "failed"' in marker_bs.read_text()

    # 6. GNU wget supporting --https-only receives --https-only
    wget_bin = _setup_isolated_bin(tmp_path / "wget-bin", exclude={"istioctl", "curl", "wget", "helm"})
    _install_fake_kubectl(wget_bin)
    wget_log = tmp_path / "wget.log"
    (wget_bin / "wget").write_text(
        "#!/usr/bin/env bash\n"
        "set -e\n"
        'if [[ "$1" == "--help" ]]; then echo "  --https-only  enforce https"; exit 0; fi\n'
        'printf "%s\\n" "$*" >> "$WGET_LOG"\n'
        'out=""; prev=""\n'
        'for arg in "$@"; do [[ "$prev" == "-O" ]] && out="$arg"; prev="$arg"; done\n'
        'cp "$FAKE_ARCHIVE" "$out"\n'
    )
    (wget_bin / "wget").chmod(0o755)
    res_wget = subprocess.run(
        ["bash", str(script_path)],
        env={
            "PATH": str(wget_bin),
            "LENS_CACHE_DIR": str(tmp_path / "wget-cache"),
            "FAKE_ARCHIVE": str(archive),
            "WGET_LOG": str(wget_log),
            "MARKER_CAPTURE": str(tmp_path / "m-wget.yaml"),
            "MARKER_COUNT_FILE": str(tmp_path / "mc-wget.txt"),
            "ISTIOCTL_LOG": str(tmp_path / "log-wget.txt"),
        },
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert res_wget.returncode == 0, res_wget.stderr
    assert "--https-only" in wget_log.read_text()


def test_admin_script_emits_pending_helm_recovery_without_breaking_nfd_or_validation(tmp_path):
    # 1. NFD-coexistence helm op defines recover_pending_helm_release once and calls it once before helm upgrade
    plan = _plan(accelerators=[{"vendor": "nvidia", "mode": "plugin", "rbac": ["escalation"]}])
    generated = _render(plan, ["accelerator.nvidia.plugin.0"])
    syntax = subprocess.run(["bash", "-n"], input=generated.script, text=True, capture_output=True, check=False)
    assert syntax.returncode == 0, syntax.stderr
    assert generated.script.count("recover_pending_helm_release() {") == 1
    assert generated.script.count("recover_pending_helm_release nvidia-device-plugin lens-system-0123456789abcdef") == 1
    assert generated.script.index(
        "recover_pending_helm_release nvidia-device-plugin lens-system-0123456789abcdef"
    ) < generated.script.index("helm upgrade --install nvidia-device-plugin")

    # 2. Execute generated script with stub helm reporting pending-upgrade -> rolls back before upgrade
    bindir = _fake_execution_bin(tmp_path / "bin")
    cmd_log = tmp_path / "helm_cmds.log"
    record = tmp_path / "record"
    record.mkdir()
    marker = tmp_path / "marker.yaml"
    (bindir / "helm").write_text(
        f"""#!/usr/bin/env bash
set -e
printf "helm %s\\n" "$*" >> {str(cmd_log)!r}
if [[ "$1" == "status" ]]; then
  printf 'STATUS: pending-upgrade\\n'
  exit 0
fi
if [[ "$1" == "history" ]]; then
  printf -- '- revision: 4\\n  status: deployed\\n- revision: 5\\n  status: pending-upgrade\\n'
  exit 0
fi
previous=""
for argument in "$@"; do
  if [[ "$previous" == "--values" ]]; then
    [[ -f "$argument" ]] && printf 'yes' >"$RECORD_DIR/exists"
    stat -c '%a' "$argument" >"$RECORD_DIR/mode"
    cp "$argument" "$RECORD_DIR/content"
    printf '%s' "$argument" >"$RECORD_DIR/path"
  fi
  previous="$argument"
done
exit 0
""",
        encoding="utf-8",
    )
    (bindir / "helm").chmod(0o755)
    script_path = tmp_path / "admin.sh"
    script_path.write_text(generated.script, encoding="utf-8")
    res = subprocess.run(
        ["bash", str(script_path)],
        env={
            **os.environ,
            "PATH": f"{bindir}:{os.environ['PATH']}",
            "MARKER_CAPTURE": str(marker),
            "MARKER_STDIN": str(marker),
            "RECORD_DIR": str(record),
        },
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert res.returncode == 0, res.stderr
    cmds = cmd_log.read_text(encoding="utf-8").splitlines()
    rb_idx = next(
        i
        for i, line in enumerate(cmds)
        if line == "helm rollback nvidia-device-plugin 4 --namespace lens-system-0123456789abcdef --cleanup-on-fail"
    )
    up_idx = next(i for i, line in enumerate(cmds) if line.startswith("helm upgrade --install nvidia-device-plugin"))
    assert rb_idx < up_idx

    # 3. Validation errors remain strictly enforced
    bad_subcmd = _custom_operation(
        "helm.bad_subcmd",
        apply=OperationApply(kind="helm", argv=("helm", "install", "rel", "chart", "--values", "-"), stdin="a: 1\n"),
    )
    with pytest.raises(AdminScriptValidationError):
        render_admin_operations_script(
            cluster_id=CLUSTER_ID,
            plan=_plan(),
            operations=[bad_subcmd],
            admin_operation_ids=[bad_subcmd.id],
        )

    bad_stdin = _custom_operation(
        "helm.bad_stdin",
        apply=OperationApply(kind="helm", argv=("helm", "upgrade", "--install", "rel", "chart"), stdin="a: 1\n"),
    )
    with pytest.raises(AdminScriptValidationError):
        render_admin_operations_script(
            cluster_id=CLUSTER_ID,
            plan=_plan(),
            operations=[bad_stdin],
            admin_operation_ids=[bad_stdin.id],
        )

    from llm_d_lens.cluster.operations import NfdCoexistence

    bad_nfd_no_stdin = _custom_operation(
        "helm.bad_nfd_no_stdin",
        apply=OperationApply(
            kind="helm",
            argv=("helm", "upgrade", "--install", "rel", "chart", "--namespace", "ns"),
            stdin=None,
            nfd_coexistence=NfdCoexistence(
                release_name="rel", release_namespace="ns", disable_values={"nfd": {"enabled": False}}
            ),
        ),
    )
    with pytest.raises(AdminScriptValidationError):
        render_admin_operations_script(
            cluster_id=CLUSTER_ID,
            plan=_plan(),
            operations=[bad_nfd_no_stdin],
            admin_operation_ids=[bad_nfd_no_stdin.id],
        )

    for bad_argv in (
        ("helm", "upgrade", "--install", "-n", "", "rel", "chart", "--values", "-"),
        ("helm", "upgrade", "--install", "--", "-bad", "chart", "--values", "-"),
    ):
        bad_target = _custom_operation(
            "helm.bad_target",
            apply=OperationApply(kind="helm", argv=bad_argv, stdin="a: 1\n"),
        )
        with pytest.raises(AdminScriptValidationError):
            render_admin_operations_script(
                cluster_id=CLUSTER_ID,
                plan=_plan(),
                operations=[bad_target],
                admin_operation_ids=[bad_target.id],
            )


def test_admin_script_schedulability_gate_gating_and_disk_pressure_diagnostics(tmp_path):
    import os
    import shlex
    import subprocess

    # 1. Manifest-only operation without rollout/helm/gateway-programmed/driver-status waits omits gate.
    ns_only = _custom_operation(
        "ns.only",
        apply=OperationApply(
            kind="manifests",
            manifests=({"apiVersion": "v1", "kind": "Namespace", "metadata": {"name": "demo-ns"}},),
        ),
    )
    ns_script = render_admin_operations_script(
        cluster_id=CLUSTER_ID,
        plan=_plan(),
        operations=[ns_only],
        admin_operation_ids=[ns_only.id],
    ).script
    assert "check_cluster_schedulability" not in ns_script

    # 2. Helm / istioctl / rollout / gateway-programmed / driver-status operations emit and invoke the gate.
    helm_op = _custom_operation(
        "helm.gated",
        apply=OperationApply(
            kind="helm",
            argv=("helm", "upgrade", "--install", "rel", "chart", "--namespace", "ns", "--values", "-"),
            stdin="replicas: 1\n",
        ),
    )
    rollout_op = _custom_operation(
        "rollout.gated",
        apply=OperationApply(
            kind="manifests",
            manifests=({"apiVersion": "v1", "kind": "Namespace", "metadata": {"name": "demo-ns"}},),
            wait=(OperationWait(kind="rollout", target="deployment/app", namespace="demo-ns", timeout_seconds=30),),
        ),
    )
    for gated_op in (helm_op, rollout_op):
        script = render_admin_operations_script(
            cluster_id=CLUSTER_ID,
            plan=_plan(),
            operations=[gated_op],
            admin_operation_ids=[gated_op.id],
        ).script
        assert "jq" not in script and "python3" not in script and "python " not in script
        assert "check_cluster_schedulability() {" in script
        assert "\ncheck_cluster_schedulability\n" in script
        assert subprocess.run(["bash", "-n", "-"], input=script, text=True, check=False).returncode == 0

    # 3. Runtime fail-fast when 0/1 healthy nodes remain due to DiskPressure (with nodefs/imagefs + evictionHard),
    # and warn-and-continue when 1/2 healthy nodes remain.
    gated_script = render_admin_operations_script(
        cluster_id=CLUSTER_ID,
        plan=_plan(),
        operations=[helm_op],
        admin_operation_ids=[helm_op.id],
    ).script

    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    helm_log = tmp_path / "helm.log"
    (bin_dir / "helm").write_text(
        f"#!/usr/bin/env bash\nprintf '%s\\n' \"$*\" >> {shlex.quote(str(helm_log))}\nexit 0\n",
        encoding="utf-8",
    )
    (bin_dir / "helm").chmod(0o755)
    (bin_dir / "kubectl").write_text(
        "#!/usr/bin/env bash\n"
        'if [[ "$1" == "get" && "$2" == "nodes" ]]; then\n'
        '  if [[ "${MOCK_NODES_MODE:-unhealthy}" == "unhealthy" ]]; then\n'
        '    printf "node-a\\tfalse\\tTrue\\tTrue\\tFalse\\tFalse\\tFalse\\tnode.kubernetes.io/disk-pressure=:NoSchedule;\\n"\n'
        "  else\n"
        '    printf "node-a\\tfalse\\tTrue\\tTrue\\tFalse\\tFalse\\tFalse\\tnode.kubernetes.io/disk-pressure=:NoSchedule;\\n"\n'
        '    printf "node-b\\tfalse\\tTrue\\tFalse\\tFalse\\tFalse\\tFalse\\t\\n"\n'
        "  fi\n"
        "  exit 0\n"
        "fi\n"
        'if [[ "$1" == "get" && "$2" == "--raw" && "$3" == *"/proxy/stats/summary" ]]; then\n'
        '  printf \'%s\\n\' \'{"node":{"fs":{"availableBytes":1073741824,"capacityBytes":10737418240},"runtime":{"imageFs":{"availableBytes":2147483648,"capacityBytes":10737418240}}}}\'\n'
        "  exit 0\n"
        "fi\n"
        'if [[ "$1" == "get" && "$2" == "--raw" && "$3" == *"/proxy/configz" ]]; then\n'
        '  printf \'%s\\n\' \'{"kubeletconfig":{"evictionHard":{"nodefs.available":"10%","imagefs.available":"15%"}}}\'\n'
        "  exit 0\n"
        "fi\n"
        "exit 0\n",
        encoding="utf-8",
    )
    (bin_dir / "kubectl").chmod(0o755)

    env_fail = {**os.environ, "PATH": f"{bin_dir}:{os.environ.get('PATH', '')}", "MOCK_NODES_MODE": "unhealthy"}
    fail_run = subprocess.run(
        ["bash", "-s"], input=gated_script, text=True, capture_output=True, env=env_fail, check=False
    )
    assert fail_run.returncode != 0
    assert "0/1 schedulable healthy nodes" in fail_run.stderr
    assert "DiskPressure=True" in fail_run.stderr
    assert "nodefs: 1.0/10.0 GiB (10.0% free)" in fail_run.stderr
    assert "evictionHard: nodefs.available=10%" in fail_run.stderr
    assert not helm_log.exists()

    env_partial = {**os.environ, "PATH": f"{bin_dir}:{os.environ.get('PATH', '')}", "MOCK_NODES_MODE": "partial"}
    partial_run = subprocess.run(
        ["bash", "-s"], input=gated_script, text=True, capture_output=True, env=env_partial, check=False
    )
    assert partial_run.returncode == 0, partial_run.stderr
    assert "Warning: 1/2 schedulable healthy nodes" in partial_run.stderr
    assert "upgrade --install rel chart" in helm_log.read_text(encoding="utf-8")


def test_namespace_claim_cleanup_guards_the_lease_with_one_microtime_read(tmp_path):
    import os
    import re
    import subprocess

    from llm_d_lens.cluster.remediation import CleanupOperation, render_admin_cleanup_script
    from llm_d_lens.deploy.namespace_pool import claim_holder_prefix

    holder = claim_holder_prefix("c1") + "draft"
    log = tmp_path / "calls.log"
    fake_kubectl = tmp_path / "kubectl"
    fake_kubectl.write_text(
        "#!/usr/bin/env bash\n"
        "set -e\n"
        'if [ "$1" = "get" ]; then\n'
        f'  printf \'GET %s\\n\' "$*" >> "{log}"\n'
        f'  printf \'%s\\t%s\\n\' "{holder}" "7"\n'
        "  exit 0\n"
        "fi\n"
        f'printf \'%s\\n\' "$*" >> "{log}"\n'
        "exit 0\n"
    )
    fake_kubectl.chmod(0o755)

    generated = render_admin_cleanup_script(
        cluster_id="c1",
        operations=[
            CleanupOperation(
                id="pool.namespace-claim.lens-deploy-01",
                title="Release the pool claim",
                kind="namespace-claim",
                name="lens-deploy-01",
                namespace=None,
                required=True,
            )
        ],
        marker_namespace=None,
    )
    env = {**os.environ, "PATH": f"{tmp_path}:{os.environ['PATH']}"}
    result = subprocess.run(["bash", "-c", generated.script], env=env, text=True, capture_output=True, check=False)
    assert result.returncode == 0, result.stderr

    calls = log.read_text().splitlines()
    gets = [line for line in calls if line.startswith("GET ")]
    assert len(gets) == 1, calls
    assert "$CLAIM_INFO" not in gets[0]
    patch_calls = [line for line in calls if " patch lease " in f" {line} "]
    assert patch_calls, calls
    match = re.search(r'"renewTime":"([^"]+)"', patch_calls[0])
    assert match is not None
    assert re.fullmatch(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}\.\d{6}Z", match.group(1))
    assert '"resourceVersion":"7"' in patch_calls[0]
    assert any(" delete lease " in f" {line} " for line in calls)


def test_namespace_creation_rows_dedupe_created_over_existing(tmp_path):
    import subprocess

    generated = _render(_plan(), ["gateway.namespace"])
    script = generated.script
    start = script.index("lens_namespace_created_lines() {")
    end = script.index("cleanup() {", start)
    helper = script[start:end]
    ns_file = tmp_path / "namespaces-created"
    ns_file.write_text("lens-system-a|existing\nlens-system-a|created\nlens-system-a|existing\n")
    probe = (
        f"set -euo pipefail\nNAMESPACE_CREATED_FILE={str(ns_file)!r}\n" + helper + "\nlens_namespace_created_lines\n"
    )
    result = subprocess.run(["bash", "-c", probe], text=True, capture_output=True, check=False)
    assert result.returncode == 0, result.stderr
    assert result.stdout.splitlines() == ["lens-system-a|created"]


def test_envoy_filter_secret_cleanup_only_deletes_unowned_secrets():
    import subprocess

    from llm_d_lens.cluster.remediation import CleanupOperation, render_admin_cleanup_script

    generated = render_admin_cleanup_script(
        cluster_id="c1",
        operations=[
            CleanupOperation(
                id="gateway.namespace",
                title="Delete Gateway namespace lens-system-a",
                kind="namespace",
                name="lens-system-a",
                namespace=None,
                required=True,
            ),
            CleanupOperation(
                id="gateway.envoy_ai_filter_secret",
                title="Delete Envoy AI Gateway filter config Secret",
                kind="secret-if-unowned",
                name="lens-gateway-lens-system-a",
                namespace="envoy-gateway-system",
                required=True,
            ),
        ],
        marker_namespace=None,
    )
    script = generated.script
    assert script.count("kubectl get secret lens-gateway-lens-system-a") == 1
    assert "--ignore-not-found=true" in script
    assert "Cannot read secret" in script
    assert 'if [ -n "$FILTER_SECRET_NAME" ] && [ -z "$FILTER_SECRET_OWNER" ]; then' in script
    assert "kubectl delete secret lens-gateway-lens-system-a --namespace envoy-gateway-system" in script
    assert script.index("kubectl delete namespace lens-system-a") < script.index(
        "kubectl delete secret lens-gateway-lens-system-a --namespace envoy-gateway-system"
    )
    syntax = subprocess.run(["bash", "-n"], input=script, text=True, capture_output=True, check=False)
    assert syntax.returncode == 0, syntax.stderr


def test_admin_namespace_creation_is_recorded_in_the_handoff_marker():
    generated = _render(_plan(), ["gateway.namespace"])
    script = generated.script

    assert "namespaces-created" in script
    assert "|created" in script and "|existing" in script
    assert "component.$safe.controllerNamespace" in script
    assert 'lens_marker_line "namespace.$safe_ns.name"' in script
    assert 'lens_marker_line "namespace.$safe_ns.createdByLens"' in script


def test_marker_component_values_are_escaped_and_single_line(tmp_path):
    generated = _render(_plan(), ["gateway.namespace"])
    script = generated.script
    start = script.index("lens_marker_escape() {")
    end = script.index("write_marker() {", start)
    helpers = script[start:end]
    probe = (
        "set -euo pipefail\n"
        f"TMP_DIR={str(tmp_path)!r}\n"
        + helpers
        + "\nlens_marker_line component.x.detail 'a\"b\\c\nd'\n"
        + 'cat "$TMP_DIR/marker.yaml"\n'
    )
    result = subprocess.run(["bash", "-c", probe], text=True, capture_output=True, check=False)
    assert result.returncode == 0, result.stderr
    assert 'component.x.detail: "a\\"b\\\\cd"' in result.stdout


def test_pool_only_admin_script_is_rendered_without_operations():
    plan = _plan()
    generated = render_admin_operations_script(
        cluster_id=CLUSTER_ID,
        plan=plan,
        operations=_operations(plan),
        admin_operation_ids=(),
        pool_script="#!/usr/bin/env bash\nset -euo pipefail\necho 'pool ready'\n",
    )
    assert "lens-pool.sh" in generated.script
    syntax = subprocess.run(["bash", "-n"], input=generated.script, text=True, capture_output=True, check=False)
    assert syntax.returncode == 0, syntax.stderr


def test_rendered_admin_script_has_no_newline_in_a_sed_replacement():
    import re

    script = _render(_plan(), ["gateway.namespace"]).script
    pattern = re.compile(r"(?<![A-Za-z0-9_])sed\b[^\n]*?'[^']*\\n[^']*'")
    for line in script.splitlines():
        assert not pattern.search(line), line


def test_component_decisions_are_detected_once_and_recorded_after_the_last_operation():
    lws_plan = _plan(stack={"lwsEnabled": True, "crdsEnabled": False, "imagePrepullEnabled": False})
    lws_script = _render(lws_plan, ["lws.namespace", "lws.crds", "lws.controller"]).script
    assert lws_script.count("lens_component_decide lws LENS_COMPONENT_LWS") == 1
    assert lws_script.count("lens_component_decide lws.crds LENS_COMPONENT_LWS_CRDS") == 1
    assert lws_script.count("lens_component_installed lws ") == 1
    assert lws_script.count("lens_component_installed lws.crds ") == 1
    assert lws_script.index("lens_component_decide lws.crds") < lws_script.index("lens_component_installed lws.crds ")
    assert lws_script.index("lens_component_installed lws ") > lws_script.index("# operation: lws.controller")

    envoy_plan = _plan(gateway={"provider": "envoy-ai-gateway", "name": "lens-gateway"})
    envoy_script = _render(
        envoy_plan,
        ["gateway.namespace", "gateway.provider.0", "gateway.provider.1", "gateway.provider.2"],
    ).script
    assert envoy_script.count("lens_component_decide gateway:envoy-ai-gateway") == 1
    assert envoy_script.count("lens_component_installed gateway:envoy-ai-gateway") == 1
    assert envoy_script.index("lens_component_installed gateway:envoy-ai-gateway") > envoy_script.index(
        "# operation: gateway.provider.2"
    )


def test_gateway_manifests_reuses_an_existing_matching_gatewayclass():
    plan = _plan(gateway={"provider": "envoy-ai-gateway", "name": "lens-gateway"})
    generated = _render(
        plan,
        [
            "gateway.namespace",
            "gateway.crds",
            "gateway.provider.0",
            "gateway.provider.1",
            "gateway.provider.2",
            "gateway.manifests",
        ],
    )
    assert 'if GW_CLASS_OUT="$(kubectl get gatewayclass envoy-ai-gateway' in generated.script
    assert "GatewayClass envoy-ai-gateway already exists; reusing it." in generated.script
    assert "GatewayClass envoy-ai-gateway already exists with a different controller" in generated.script
    assert "Could not read GatewayClass envoy-ai-gateway" in generated.script
    syntax = subprocess.run(["bash", "-n"], input=generated.script, text=True, capture_output=True, check=False)
    assert syntax.returncode == 0, syntax.stderr


def test_admin_cleanup_script_deletes_identity_rbac_after_resources_and_namespaces():
    generated = render_admin_cleanup_script(
        cluster_id=CLUSTER_ID,
        operations=[
            CleanupOperation(
                id="lens-namespace.rbac.role",
                title="Delete Lens namespace operator Role",
                kind="role",
                name="lens-namespace-operator-01234567",
                namespace=LENS_NAMESPACE,
                required=False,
            ),
            CleanupOperation(
                id="lens-namespace.rbac.binding",
                title="Delete Lens namespace operator RoleBinding",
                kind="rolebinding",
                name="lens-namespace-operator-01234567",
                namespace=LENS_NAMESPACE,
                required=False,
            ),
            CleanupOperation(
                id="hf-secret.secret",
                title="Delete HF token Secret",
                kind="secret",
                name="hf-token",
                namespace=LENS_NAMESPACE,
                required=False,
            ),
            CleanupOperation(
                id="handoff.marker",
                title="Delete handoff marker",
                kind="configmap",
                name="lens-admin-handoff-01234567",
                namespace=LENS_NAMESPACE,
                required=False,
            ),
            CleanupOperation(
                id="gateway.namespace",
                title="Delete Gateway namespace",
                kind="namespace",
                name=LENS_NAMESPACE,
                namespace=None,
                required=False,
            ),
        ],
    )

    script = generated.script
    assert script.index("kubectl delete role lens-namespace-operator-01234567") > script.index(
        "kubectl delete secret hf-token"
    )
    assert script.index("kubectl delete role lens-namespace-operator-01234567") > script.index(
        "kubectl delete configmap lens-admin-handoff-01234567"
    )
    assert script.index("kubectl delete role lens-namespace-operator-01234567") > script.index(
        "kubectl delete namespace lens-system-0123456789abcdef"
    )


def test_admin_script_grants_the_lens_namespace_operator_role():
    from llm_d_lens.cluster.capabilities import CheckRule

    plan = _plan(gateway={"provider": "envoy-ai-gateway", "name": "lens-gateway"})
    checks = (
        CheckRule(verb="create", api_group="", resource="secrets", scope="namespace", namespace=plan.lens_namespace),
        CheckRule(verb="get", api_group="", resource="pods", scope="namespace", namespace=plan.lens_namespace),
        CheckRule(
            verb="create",
            api_group="",
            resource="pods",
            subresource="portforward",
            scope="namespace",
            namespace=plan.lens_namespace,
        ),
    )
    generated = render_admin_operations_script(
        cluster_id=CLUSTER_ID,
        plan=plan,
        operations=_operations(plan),
        admin_operation_ids=[
            "gateway.namespace",
            "gateway.crds",
            "gateway.provider.0",
            "gateway.provider.1",
            "gateway.provider.2",
            "gateway.manifests",
        ],
        lens_rbac_namespace=plan.lens_namespace,
        lens_rbac_subject={"kind": "ServiceAccount", "name": "lens-edit", "namespace": "lens-edit"},
        lens_rbac_checks=checks,
    )
    assert "lens-namespace-operator" in generated.script
    import base64
    import re

    import yaml

    documents = []
    for block in re.findall(r"LENS_BASE64_[A-Z0-9]+'\n(.+?)\nLENS_BASE64_", generated.script, re.S):
        documents.extend(doc for doc in yaml.safe_load_all(base64.b64decode(block).decode()) if doc)
    role = next(
        doc
        for doc in documents
        if doc.get("kind") == "Role" and doc["metadata"]["name"].startswith("lens-namespace-operator")
    )
    binding = next(
        doc
        for doc in documents
        if doc.get("kind") == "RoleBinding" and doc["metadata"]["name"].startswith("lens-namespace-operator")
    )
    assert role["metadata"]["namespace"] == plan.lens_namespace
    assert any("pods/portforward" in rule["resources"] for rule in role["rules"])
    assert binding["subjects"] == [{"kind": "ServiceAccount", "name": "lens-edit", "namespace": "lens-edit"}]
    syntax = subprocess.run(["bash", "-n"], input=generated.script, text=True, capture_output=True, check=False)
    assert syntax.returncode == 0, syntax.stderr


def test_admin_script_grants_a_gateway_namespace_operator_role():
    import base64
    import re

    import yaml

    from llm_d_lens.cluster.capabilities import CheckRule

    plan = _plan(
        lensNamespace="lens-ops",
        gateway={
            "provider": "envoy-ai-gateway",
            "namespace": "gw-ops",
            "namespaceMode": "create",
            "name": "lens-gateway",
        },
    )
    subject = {"kind": "ServiceAccount", "name": "lens-edit", "namespace": "lens-edit"}
    lens_checks = (CheckRule(verb="create", api_group="", resource="secrets", scope="namespace", namespace="lens-ops"),)
    gateway_checks = (CheckRule(verb="get", api_group="", resource="services", scope="namespace", namespace="gw-ops"),)
    generated = render_admin_operations_script(
        cluster_id=CLUSTER_ID,
        plan=plan,
        operations=_operations(plan),
        admin_operation_ids=[
            "gateway.namespace",
            "gateway.crds",
            "gateway.provider.0",
            "gateway.provider.1",
            "gateway.provider.2",
            "gateway.manifests",
        ],
        lens_rbac_namespace=plan.lens_namespace,
        lens_rbac_subject=subject,
        lens_rbac_checks=lens_checks,
        gateway_rbac_namespace=plan.gateway.namespace,
        gateway_rbac_subject=subject,
        gateway_rbac_checks=gateway_checks,
    )
    expected_gateway_role = gateway_operator_role_name(CLUSTER_ID)
    assert expected_gateway_role.startswith("lens-gateway-operator-")
    assert expected_gateway_role != "lens-namespace-operator"
    assert operator_role_name_for_namespace(CLUSTER_ID, "lens-ops", lens_namespace="lens-ops") == (
        "lens-namespace-operator"
    )
    assert operator_role_name_for_namespace(CLUSTER_ID, "gw-ops", lens_namespace="lens-ops") == (expected_gateway_role)
    assert f"# lens namespace RBAC: {expected_gateway_role} in gw-ops" in generated.script
    assert 'kubectl get "namespace/gw-ops" >/dev/null 2>&1 || kubectl create namespace gw-ops' in generated.script

    documents = []
    for block in re.findall(r"LENS_BASE64_[A-Z0-9]+'\n(.+?)\nLENS_BASE64_", generated.script, re.S):
        documents.extend(doc for doc in yaml.safe_load_all(base64.b64decode(block).decode()) if doc)
    gateway_role = next(
        doc
        for doc in documents
        if doc.get("kind") == "Role"
        and doc["metadata"]["name"] == expected_gateway_role
        and doc["metadata"]["namespace"] == "gw-ops"
    )
    gateway_binding = next(
        doc
        for doc in documents
        if doc.get("kind") == "RoleBinding"
        and doc["metadata"]["name"] == expected_gateway_role
        and doc["metadata"]["namespace"] == "gw-ops"
    )
    assert gateway_role["rules"] == [
        {"apiGroups": [""], "resources": ["services"], "verbs": ["get"]},
    ]
    assert not any(rule["resources"] == ["configmaps"] and rule.get("resourceNames") for rule in gateway_role["rules"])
    assert gateway_binding["subjects"] == [subject]
    lens_role = next(
        doc for doc in documents if doc.get("kind") == "Role" and doc["metadata"]["name"] == "lens-namespace-operator"
    )
    assert lens_role["metadata"]["namespace"] == "lens-ops"
    assert generated.script.index("lens-namespace-operator") < generated.script.index(expected_gateway_role)
    syntax = subprocess.run(["bash", "-n"], input=generated.script, text=True, capture_output=True, check=False)
    assert syntax.returncode == 0, syntax.stderr


def test_admin_script_gateway_rbac_is_optional_and_unchanged_by_default():
    plan = _plan(gateway={"provider": "istio", "name": "lens-gateway"})
    operations = _operations(plan)
    admin_ids = ("gateway.namespace", "gateway.crds", "gateway.provider.0", "gateway.manifests")
    baseline = render_admin_operations_script(
        cluster_id=CLUSTER_ID,
        plan=plan,
        operations=operations,
        admin_operation_ids=admin_ids,
    )
    explicit_defaults = render_admin_operations_script(
        cluster_id=CLUSTER_ID,
        plan=plan,
        operations=operations,
        admin_operation_ids=admin_ids,
        gateway_rbac_namespace=None,
        gateway_rbac_subject=None,
        gateway_rbac_checks=(),
        gateway_rbac_role_name=None,
    )

    assert explicit_defaults.script == baseline.script
    assert "lens-gateway-operator" not in baseline.script

    from llm_d_lens.cluster.capabilities import CheckRule

    custom_role = render_admin_operations_script(
        cluster_id=CLUSTER_ID,
        plan=plan,
        operations=operations,
        admin_operation_ids=admin_ids,
        gateway_rbac_namespace="gw-ops",
        gateway_rbac_subject={"kind": "ServiceAccount", "name": "lens-edit", "namespace": "lens-edit"},
        gateway_rbac_checks=(
            CheckRule(verb="get", api_group="", resource="services", scope="namespace", namespace="gw-ops"),
        ),
        gateway_rbac_role_name="custom-gateway-operator",
    )
    assert "custom-gateway-operator" in custom_role.script


def test_cleanup_script_gateway_if_owned_deletes_only_lens_managed_gateways(tmp_path):
    operation = CleanupOperation(
        id="gateway.resource",
        title="Delete shared Gateway when Lens-managed",
        kind="gateway-if-owned",
        name="lens-inference-gateway",
        namespace="shared-gw",
        required=True,
    )
    rendered = render_admin_cleanup_script(
        cluster_id="1234abcd",
        operations=(operation,),
        marker_namespace=None,
    )
    script = rendered.script
    assert (
        "kubectl get gateway lens-inference-gateway --namespace shared-gw --ignore-not-found=true "
        "-o jsonpath='{.metadata.labels.app\\.kubernetes\\.io/part-of}'"
    ) in script
    assert 'if [ "$GATEWAY_PART_OF" = lens-inference-gateway ]; then' in script
    assert "kubectl delete gateway lens-inference-gateway --namespace shared-gw --ignore-not-found=true" in script
    assert "Skipping gateway %s/%s: not labelled as Lens-managed." in script
    syntax = subprocess.run(["bash", "-n"], input=script, text=True, capture_output=True, check=False)
    assert syntax.returncode == 0, syntax.stderr
    assert rendered.operations[0].kind == "gateway-if-owned"

    bindir = tmp_path / "bin"
    bindir.mkdir()
    log = tmp_path / "kubectl.log"
    kubectl = bindir / "kubectl"
    kubectl.write_text(
        "#!/usr/bin/env bash\n"
        "set -e\n"
        'printf "%s\\n" "$*" >> "$KUBECTL_LOG"\n'
        'if [[ "$1" == "get" && "$2" == "gateway" ]]; then printf "%s" "${GATEWAY_PART_OF:-}"; fi\n'
        "exit 0\n",
        encoding="utf-8",
    )
    kubectl.chmod(0o755)
    script_path = tmp_path / rendered.filename
    script_path.write_text(script, encoding="utf-8")

    owned_env = {
        **os.environ,
        "PATH": f"{bindir}:{os.environ['PATH']}",
        "KUBECTL_LOG": str(log),
        "GATEWAY_PART_OF": "lens-inference-gateway",
    }
    owned = subprocess.run(["bash", str(script_path)], env=owned_env, capture_output=True, text=True, timeout=15)
    assert owned.returncode == 0, owned.stderr
    assert "Skipping gateway" not in owned.stderr
    calls = log.read_text().splitlines()
    assert any(line.startswith("delete gateway lens-inference-gateway --namespace shared-gw") for line in calls)

    log.write_text("", encoding="utf-8")
    foreign_env = {**owned_env, "GATEWAY_PART_OF": "administrator-gateway"}
    foreign = subprocess.run(["bash", str(script_path)], env=foreign_env, capture_output=True, text=True, timeout=15)
    assert foreign.returncode == 0, foreign.stderr
    assert "Skipping gateway shared-gw/lens-inference-gateway: not labelled as Lens-managed." in foreign.stderr
    calls = log.read_text().splitlines()
    assert not any(line.startswith("delete gateway") for line in calls)


def test_cleanup_script_grants_read_on_the_cleanup_marker_when_needed():
    import base64
    import re

    import yaml

    operation = CleanupOperation(
        id="gateway.resource",
        title="Delete shared Gateway",
        kind="gateway.gateway.networking.k8s.io",
        name="lens-inference-gateway",
        namespace="shared-gw",
        required=True,
    )
    rendered = render_admin_cleanup_script(
        cluster_id="1234abcd",
        operations=(operation,),
        marker_namespace=LENS_NAMESPACE,
        grant_marker_read=True,
        marker_rbac_subject={"kind": "ServiceAccount", "name": "lens-edit", "namespace": "lens-edit"},
    )
    documents = []
    for block in re.findall(r"LENS_BASE64_[A-Z0-9]+'\n(.+?)\nLENS_BASE64_", rendered.script, re.S):
        documents.extend(doc for doc in yaml.safe_load_all(base64.b64decode(block).decode()) if doc)
    role = next(
        doc
        for doc in documents
        if doc.get("kind") == "Role"
        and doc["metadata"]["name"] == cleanup_marker_reader_role_name("1234abcd")
        and doc["metadata"]["namespace"] == LENS_NAMESPACE
    )
    marker_rule = next(
        rule for rule in role["rules"] if rule["resources"] == ["configmaps"] and rule.get("resourceNames")
    )
    assert marker_rule["verbs"] == ["get"]
    assert marker_rule["resourceNames"] == [cleanup_marker_name("1234abcd")]
    binding = next(
        doc
        for doc in documents
        if doc.get("kind") == "RoleBinding" and doc["metadata"]["name"] == cleanup_marker_reader_role_name("1234abcd")
    )
    assert binding["subjects"] == [{"kind": "ServiceAccount", "name": "lens-edit", "namespace": "lens-edit"}]
    syntax = subprocess.run(["bash", "-n"], input=rendered.script, text=True, capture_output=True, check=False)
    assert syntax.returncode == 0, syntax.stderr


def test_gateway_manifests_dies_when_gatewayclass_read_fails_for_another_reason(tmp_path):
    generated = _render_gateway_manifests_only(_plan(gateway={"provider": "envoy-ai-gateway", "name": "lens-gateway"}))
    res, state, _marker = _run_gateway_wait_bash_scenario(
        tmp_path,
        generated.script,
        scenario="always_fail",
        gatewayclass_error=True,
    )
    assert res.returncode != 0
    assert "Could not read GatewayClass" in res.stderr
    assert not list(state.glob("apply_*.yaml"))


def test_cleanup_script_only_uninstalls_label_owned_releases_by_default():
    operation = CleanupOperation(
        id="monitoring.release.llmd",
        title="Uninstall llmd",
        kind="helm_release",
        name="llmd",
        namespace="llm-d-monitoring",
    )
    rendered = render_admin_cleanup_script(
        cluster_id="1234abcd",
        operations=[operation],
        marker_namespace="lens-edit",
    )
    script = rendered.script

    assert "helm status llmd --namespace llm-d-monitoring" in script
    assert (
        "kubectl get secret --namespace llm-d-monitoring -l owner=helm,name=llmd,lens.llm-d.ai/managed-by=lens -o name"
    ) in script
    assert "Skipping Helm release %s/%s: not labelled as Lens-managed.\\n" in script
    assert "helm uninstall llmd --namespace llm-d-monitoring" in script


def test_cleanup_script_uninstalls_install_proven_release_without_label_check():
    operation = CleanupOperation(
        id="monitoring.release.llmd",
        title="Uninstall llmd",
        kind="helm_release",
        name="llmd",
        namespace="llm-d-monitoring",
        lens_owned=True,
    )
    rendered = render_admin_cleanup_script(
        cluster_id="1234abcd",
        operations=[operation],
        marker_namespace="lens-edit",
    )

    assert "helm uninstall llmd --namespace llm-d-monitoring" in rendered.script
    assert "not labelled as Lens-managed" not in rendered.script


def test_gateway_marker_prefers_endpoint_node_for_local_traffic_policy(tmp_path):
    generated = _render_gateway_manifests_only(_plan(gateway={"provider": "envoy-ai-gateway", "name": "lens-gateway"}))
    script = generated.script

    assert (
        'gw_etp="$(kubectl get svc "$gw_svc_name" -n "$gw_svc_ns" -o jsonpath=\'{.spec.externalTrafficPolicy}\''
        in script
    )
    assert 'if [[ "$gw_etp" == "Local" ]]; then' in script
    assert 'kubectl get endpoints "$gw_svc_name" -n "$gw_svc_ns"' in script
    assert 'grep -qxF -- "$n_name" <<< "$gw_endpoint_nodes"' in script
    assert "node-role.kubernetes.io/control-plane" in script
    assert '"$n_unsched" == "true"' in script
    assert 'GATEWAY_NODE_ADDRESS="${n_int:-$n_ext}"' in script
    script_file = tmp_path / "marker-node.sh"
    script_file.write_text(script)
    syntax = subprocess.run(["bash", "-n", str(script_file)], capture_output=True, text=True, check=False)
    assert syntax.returncode == 0, syntax.stderr


def test_monitoring_operator_role_name_hashes_the_full_lens_namespace():
    import hashlib

    from llm_d_lens.cluster.remediation import monitoring_operator_role_name_for_lens_namespace

    first = monitoring_operator_role_name_for_lens_namespace("lens-system-aaaa")
    second = monitoring_operator_role_name_for_lens_namespace("lens-system-bbbb")
    assert first != second
    assert first == "lens-monitoring-operator-" + hashlib.sha256(b"lens-system-aaaa").hexdigest()[:8]
    assert second == "lens-monitoring-operator-" + hashlib.sha256(b"lens-system-bbbb").hexdigest()[:8]


def _progress_operation(operation_id: str, text: str) -> Operation:
    return _custom_operation(
        operation_id,
        apply=OperationApply(
            kind="manifests",
            manifests=(
                {
                    "apiVersion": "v1",
                    "kind": "ConfigMap",
                    "metadata": {"name": text, "namespace": "default"},
                },
            ),
        ),
    )


def test_admin_script_records_per_operation_progress_and_recovers_on_rerun(tmp_path):
    operations = [
        _progress_operation("op.one", "one"),
        _progress_operation("op.two", "two"),
        _progress_operation("op.three", "fail-here"),
    ]
    generated = render_admin_operations_script(
        cluster_id=CLUSTER_ID,
        plan=_plan(),
        operations=operations,
        admin_operation_ids=[op.id for op in operations],
    )
    assert "write_marker in-progress || true" in generated.script
    bindir = tmp_path / "bin"
    bindir.mkdir()
    marker = tmp_path / "marker.yaml"
    kubectl = bindir / "kubectl"
    kubectl.write_text(
        """#!/usr/bin/env bash
set -e
if [[ "$1" == "apply" ]]; then
  file=""
  prev=""
  for arg in "$@"; do
    if [[ "$prev" == "-f" ]]; then file="$arg"; fi
    prev="$arg"
  done
  if [[ -n "$file" && "$file" != "-" && -f "$file" ]]; then input="$(cat "$file")"; else input="$(cat)"; fi
  if [[ -n "${FAIL_ON:-}" && "$input" == *"$FAIL_ON"* ]]; then exit 1; fi
  if [[ -n "$file" && "$file" != "-" ]]; then exit 0; fi
  if [[ "$input" == *"lens-admin-handoff"* ]]; then printf '%s' "$input" > "$MARKER_CAPTURE"; fi
  exit 0
fi
exit 0
""",
        encoding="utf-8",
    )
    kubectl.chmod(0o755)
    script = tmp_path / "admin.sh"
    script.write_text(generated.script)
    env = {
        **os.environ,
        "PATH": f"{bindir}:{os.environ['PATH']}",
        "MARKER_CAPTURE": str(marker),
        "FAIL_ON": "fail-here",
    }

    first = subprocess.run(["bash", str(script)], env=env, capture_output=True, text=True, timeout=30)
    assert first.returncode != 0
    failed_marker = marker.read_text()
    assert 'status: "failed"' in failed_marker
    assert 'op.op.one.state: "done"' in failed_marker
    assert 'op.op.two.state: "done"' in failed_marker
    assert 'op.op.three.state: "failed"' in failed_marker
    assert f'op.op.one.clusterId: "{CLUSTER_ID}"' in failed_marker
    assert "op.op.four.state" not in failed_marker

    env["FAIL_ON"] = ""
    second = subprocess.run(["bash", str(script)], env=env, capture_output=True, text=True, timeout=30)
    assert second.returncode == 0, second.stderr
    completed_marker = marker.read_text()
    assert 'status: "complete"' in completed_marker
    assert 'op.op.one.state: "done"' in completed_marker
    assert 'op.op.two.state: "done"' in completed_marker
    assert 'op.op.three.state: "done"' in completed_marker
    assert f'op.op.three.clusterId: "{CLUSTER_ID}"' in completed_marker


def test_admin_script_merges_the_shared_verification_record(tmp_path):
    operations = [_progress_operation("op.one", "one")]
    generated = render_admin_operations_script(
        cluster_id=CLUSTER_ID,
        plan=_plan(),
        operations=operations,
        admin_operation_ids=["op.one"],
    )
    assert 'kubectl patch configmap "$LENS_RECORD_NAME"' in generated.script
    assert 'RECORD_DATA_FILE="$TMP_DIR/record-data"' in generated.script
    bindir = tmp_path / "bin"
    bindir.mkdir()
    kubectl = bindir / "kubectl"
    kubectl.write_text(
        """#!/usr/bin/env bash
set -e
if [[ "$1" == "get" && "$2" == "configmap" && "$3" == "lens-admin-verification" ]]; then exit 0; fi
if [[ "$1" == "patch" && "$2" == "configmap" && "$3" == "lens-admin-verification" ]]; then
  while [[ $# -gt 0 ]]; do
    if [[ "$1" == "-p" ]]; then printf '%s' "$2" >> "$PATCH_CAPTURE"; break; fi
    shift
  done
  exit 0
fi
if [[ "$1" == "apply" ]]; then cat >/dev/null || true; exit 0; fi
exit 0
""",
        encoding="utf-8",
    )
    kubectl.chmod(0o755)
    script = tmp_path / "admin.sh"
    script.write_text(generated.script)
    capture = tmp_path / "patch.yaml"
    env = {**os.environ, "PATH": f"{bindir}:{os.environ['PATH']}", "PATCH_CAPTURE": str(capture)}
    completed = subprocess.run(["bash", str(script)], env=env, capture_output=True, text=True, timeout=30)
    assert completed.returncode == 0, completed.stderr
    payload = capture.read_text()
    assert "data:" in payload
    assert "op.op.one.state" in payload
    assert "planHash" in payload
    assert "component." not in payload


def test_write_marker_bash32_array_safety_and_sanitized_roundtrip(tmp_path):
    import re

    import yaml

    from llm_d_lens.cluster.component_detection import read_marker_components

    plan = _plan(monitoring={"enabled": True, "namespace": "monitoring", "grafanaNamespace": "grafana"})
    generated = _render(plan, ["gateway.namespace"])
    script = generated.script
    array_expansion = re.compile(r"\$\{!?[A-Za-z_][A-Za-z0-9_]*\[[@*]\]\}")
    guarded_expansion = re.compile(r'\$\{([A-Za-z_][A-Za-z0-9_]*)\[@\]\+"\$\{\1\[@\]\}"\}')

    def _uncovered(value: str) -> list[str]:
        guards = [match.span() for match in guarded_expansion.finditer(value)]
        return [
            match.group(0)
            for match in array_expansion.finditer(value)
            if not any(start < match.start() and match.end() <= end for start, end in guards)
        ]

    assert _uncovered(script) == []
    # Negative case: a bare expansion is still caught, the guarded form is accepted.
    assert _uncovered('echo "${values[@]}"') == ["${values[@]}"]
    assert _uncovered('${values[@]+"${values[@]}"}') == []

    detect_start = script.index("# --- component detection (administrator layer) ---")
    detect_end = script.index("# --- end component detection ---")
    detect_helpers = script[detect_start:detect_end]
    marker_start = script.index("MARKER_NAMESPACE=")
    marker_end = script.index("die() {", marker_start)
    marker_helpers = script[marker_start:marker_end]

    bindir = tmp_path / "bin"
    bindir.mkdir()
    kubectl = bindir / "kubectl"
    kubectl.write_text("#!/usr/bin/env bash\nexit 0\n", encoding="utf-8")
    kubectl.chmod(0o755)

    probe_dir_empty = tmp_path / "empty"
    probe_dir_empty.mkdir()
    probe_empty = (
        "#!/usr/bin/env bash\nset -euo pipefail\n"
        f"TMP_DIR={str(probe_dir_empty)!r}\n"
        "PLAN_HASH='test-plan-hash'\n"
        + marker_helpers
        + "\n"
        + detect_helpers
        + "\n"
        + "MARKER_COMPONENT_LINES=()\n"
        + "write_marker complete\n"
    )
    empty_res = subprocess.run(
        ["/bin/bash", "-c", probe_empty],
        text=True,
        capture_output=True,
        check=False,
        env={"PATH": f"{bindir}:{os.environ['PATH']}"},
    )
    assert empty_res.returncode == 0, empty_res.stderr

    probe_dir = tmp_path / "roundtrip"
    probe_dir.mkdir()
    probe = (
        "#!/usr/bin/env bash\nset -euo pipefail\n"
        f"TMP_DIR={str(probe_dir)!r}\n"
        "PLAN_HASH='test-plan-hash'\n"
        + marker_helpers
        + "\n"
        + detect_helpers
        + "\n"
        + "lens_detect_reset\n"
        + "LENS_DETECT_DETAIL=$'line1|pipe\\rCR\\nLF'\n"
        + "LENS_DETECT_LABELS=$'app=v1|v2\\nenv=prod'\n"
        + "LENS_DETECT_META='legacyAuthzClusterIds=old-a,old-b;gatewayUid=gw-uid-123;'\n"
        + "lens_detect_record 'gateway.authz' 'skipped-existing' $'ns|1' $'1.0\\n2' '1.0.0' $'ctrl|ns'\n"
        + "lens_detect_reset\n"
        + "LENS_DETECT_META=';'\n"
        + "lens_detect_record 'empty.meta' 'skipped-existing' 'ns-empty' '2.0.0' '2.0.0'\n"
        + "write_marker complete\n"
    )
    res = subprocess.run(
        ["/bin/bash", "-c", probe],
        text=True,
        capture_output=True,
        check=False,
        env={"PATH": f"{bindir}:{os.environ['PATH']}"},
    )
    assert res.returncode == 0, res.stderr
    marker_doc = yaml.safe_load((probe_dir / "marker.yaml").read_text(encoding="utf-8"))
    components = read_marker_components(marker_doc["data"])
    authz = components["gateway.authz"]
    assert authz["state"] == "skipped-existing"
    assert authz["namespace"] == "ns 1"
    assert authz["version"] == "1.0 2"
    assert authz["requiredVersion"] == "1.0.0"
    assert authz["detail"] == "line1 pipe CR LF"
    assert authz["controllerNamespace"] == "ctrl ns"
    assert authz["metadata"]["monitorLabels"] == {"app": "v1 v2 env=prod"}
    assert authz["legacyAuthzClusterIds"] == "old-a,old-b"
    assert authz["gatewayUid"] == "gw-uid-123"
    assert components["empty.meta"]["namespace"] == "ns-empty"


def test_stale_istio_gatewayclass_fails_closed_and_override_installs(tmp_path):
    from llm_d_lens.versions import gateway_provider_version

    version = gateway_provider_version("istio")
    plan = _plan(gateway={"provider": "istio", "namespace": LENS_NAMESPACE, "name": "lens-inference-gateway"})
    generated = _render(plan, ["gateway.provider.0"])
    bindir = tmp_path / "bin"
    bindir.mkdir()
    istioctl_log = tmp_path / "istioctl.log"

    kubectl = bindir / "kubectl"
    kubectl.write_text(
        """#!/usr/bin/env bash
set -e
case "$1" in
  get)
    case "$2" in
      gatewayclasses) printf 'istio.io/gateway-controller|istio\n' ;;
      gatewayclass)
        case "$*" in
          *Accepted*) printf 'True' ;;
          *controllerName*) printf 'istio.io/gateway-controller' ;;
        esac ;;
      deployments|deployments,statefulsets,daemonsets|services) exit 0 ;;
      endpoints) printf '10.0.0.1 '; exit 0 ;;
      validatingwebhookconfiguration) exit 0 ;;
    esac ;;
esac
exit 0
""",
        encoding="utf-8",
    )
    kubectl.chmod(0o755)
    istioctl = bindir / "istioctl"
    istioctl.write_text(
        "#!/usr/bin/env bash\n"
        'if [[ "$1" == version ]]; then printf \'%s\\n\' "' + str(version) + '"; exit 0; fi\n'
        f"printf '%s\\n' \"$*\" >> {str(istioctl_log)!r}\n"
        "exit 0\n",
        encoding="utf-8",
    )
    istioctl.chmod(0o755)

    script = tmp_path / "admin.sh"
    script.write_text(generated.script, encoding="utf-8")
    base_env = {
        **os.environ,
        "PATH": f"{bindir}:{os.environ['PATH']}",
        "LENS_CACHE_DIR": str(tmp_path / "cache"),
    }

    blocked = subprocess.run(["bash", str(script)], env=base_env, capture_output=True, text=True, timeout=20)

    assert blocked.returncode != 0
    assert "no istiod control plane was found in this cluster" in blocked.stderr
    assert "LENS_COMPONENT_GATEWAY_ISTIO=absent" in blocked.stderr
    assert not istioctl_log.exists() or "install" not in istioctl_log.read_text(encoding="utf-8")

    istioctl_log.write_text("", encoding="utf-8")
    overridden = subprocess.run(
        ["bash", str(script)],
        env={**base_env, "LENS_COMPONENT_GATEWAY_ISTIO": "absent"},
        capture_output=True,
        text=True,
        timeout=20,
    )

    assert overridden.returncode == 0, overridden.stderr
    assert "install" in istioctl_log.read_text(encoding="utf-8")


def test_failed_run_does_not_overwrite_the_admin_verification_record(tmp_path):
    generated = _render(_plan(), ["gateway.namespace"])
    script = generated.script
    start = script.index("lens_marker_escape() {")
    end = script.index("\non_exit() {", start)
    helpers = script[start:end]

    bindir = tmp_path / "bin"
    bindir.mkdir()
    kubectl_log = tmp_path / "kubectl.log"
    kubectl = bindir / "kubectl"
    kubectl.write_text(
        "#!/usr/bin/env bash\n"
        'printf \'%s\\n\' "$*" >> "$KUBECTL_LOG"\n'
        'if [[ "$*" == *"-f -"* ]]; then cat >/dev/null; fi\n'
        "exit 0\n",
        encoding="utf-8",
    )
    kubectl.chmod(0o755)

    for name in ("record-data", "crd-created", "namespace-created", "op-state"):
        (tmp_path / name).write_text("", encoding="utf-8")

    def _run(status: str) -> str:
        kubectl_log.write_text("", encoding="utf-8")
        probe = (
            "set -euo pipefail\n"
            f"TMP_DIR={str(tmp_path)!r}\n"
            "MARKER_NAME=marker\n"
            "MARKER_NAMESPACE=default\n"
            f"PLAN_HASH={'a' * 64}\n"
            f"PLAN_HASH16={'a' * 16}\n"
            f"CLUSTER_ID={CLUSTER_ID}\n"
            "STARTED_AT=2026-01-01T00:00:00Z\n"
            "DONE_OPS=gateway.namespace\n"
            f"RECORD_DATA_FILE={str(tmp_path / 'record-data')!r}\n"
            f"CRD_CREATED_FILE={str(tmp_path / 'crd-created')!r}\n"
            f"NAMESPACE_CREATED_FILE={str(tmp_path / 'namespace-created')!r}\n"
            f"OP_STATE_FILE={str(tmp_path / 'op-state')!r}\n"
            f"LENS_RECORD_NAMESPACE={LENS_NAMESPACE}\n"
            "LENS_RECORD_NAME=lens-admin-verification\n"
            "MARKER_WRITTEN=0\n"
            "MARKER_WRITING=0\n"
            "MARKER_COMPONENT_LINES=()\n"
            "GATEWAY_PORT=''\n"
            "GATEWAY_NODE_ADDRESS=''\n"
            "GATEWAY_ADDRESS=''\n"
            "GATEWAY_UID=''\n"
            "MONITORING_PROMETHEUS_NODE_PORT=''\n"
            "MONITORING_GRAFANA_NODE_PORT=''\n"
            "GRAFANA_NODE_PORT=''\n"
            "MONITORING_PROMETHEUS_SERVICE_NAMESPACE=''\n"
            "MONITORING_PROMETHEUS_SERVICE_PORT=''\n"
            "MONITORING_GRAFANA_SERVICE_NAMESPACE=''\n"
            "MONITORING_GRAFANA_SERVICE_PORT=''\n"
            "MONITORING_HOST=''\n"
            "MONITORING_PROMETHEUS_SERVICE=''\n"
            "MONITORING_GRAFANA_SERVICE=''\n"
            f"{helpers}\n"
            f"write_marker {status}\n"
        )
        result = subprocess.run(
            ["bash", "-c", probe],
            text=True,
            capture_output=True,
            check=False,
            env={
                **os.environ,
                "PATH": f"{bindir}:{os.environ['PATH']}",
                "KUBECTL_LOG": str(kubectl_log),
            },
        )
        assert result.returncode == 0, result.stderr
        return kubectl_log.read_text(encoding="utf-8")

    complete_log = _run("complete")
    failed_log = _run("failed")

    assert "lens-admin-verification" in complete_log
    assert "lens-admin-verification" not in failed_log


def _run_istio_admin_script(tmp_path, monkeypatch, *, webhook_mode: str, ready: bool = True):
    from llm_d_lens.infrastructure.network import hostinfo
    from llm_d_lens.versions import gateway_provider_version

    monkeypatch.setattr(hostinfo, "current_serving_port", lambda: 3003)
    plan = _plan(
        gateway={
            "provider": "istio",
            "namespace": LENS_NAMESPACE,
            "name": "lens-inference-gateway",
            "authzHost": "10.0.0.9",
        }
    )
    generated = _render(
        plan,
        ["gateway.provider.0", "gateway.authz"],
        completed_operation_ids=("gateway.namespace", "gateway.crds", "gateway.manifests"),
    )
    bindir = tmp_path / "bin"
    bindir.mkdir()
    kubectl_log = tmp_path / "kubectl.log"
    istioctl_log = tmp_path / "istioctl.log"

    kubectl = bindir / "kubectl"
    kubectl.write_text(
        """#!/usr/bin/env bash
set -e
printf '%s\n' "$*" >> "$KUBECTL_LOG"
case "$1" in
  get)
    case "$2" in
      validatingwebhookconfigurations|mutatingwebhookconfigurations)
        if [[ "$WEBHOOK_MODE" == "forbidden" ]]; then
          echo "Error from server (Forbidden): forbidden" >&2
          exit 1
        fi
        case "$2:$WEBHOOK_MODE" in
          *:url)
            # A URL-only webhook has no clientConfig.service. The real template
            # emits a row only inside the service guard; an unguarded template
            # would print <no value> here and make the script abort.
            case "$*" in
              *'{{if .clientConfig}}'*) ;;
              *) printf 'istio-url-validator|url.example|<no value>|<no value>\n' ;;
            esac
            exit 0 ;;
          validatingwebhookconfigurations:stale)
            printf 'istiod-default-validator|validation.istio.io|istio-system|istiod\n' ;;
          validatingwebhookconfigurations:live)
            printf 'istiod-default-validator|validation.istio.io|istio-system|istiod\n' ;;
          validatingwebhookconfigurations:namespace-forbidden|validatingwebhookconfigurations:service-forbidden)
            printf 'istiod-default-validator|validation.istio.io|istio-system|istiod\n' ;;
          mutatingwebhookconfigurations:namespace-forbidden|mutatingwebhookconfigurations:service-forbidden)
            printf 'istio-sidecar-injector|rev.namespace.sidecar-injector.istio.io|istio-system|istiod\n' ;;
          validatingwebhookconfigurations:own)
            printf 'istiod-default-validator|validation.istio.io|lens-system-0123456789abcdef|istiod\n' ;;
          mutatingwebhookconfigurations:stale)
            printf 'istio-sidecar-injector|rev.namespace.sidecar-injector.istio.io|istio-system|istiod\n' ;;
          mutatingwebhookconfigurations:live)
            printf 'istio-sidecar-injector|rev.namespace.sidecar-injector.istio.io|istio-system|istiod\n' ;;
        esac
        exit 0 ;;
      namespace)
        if [[ "$WEBHOOK_MODE" == "stale" && "$3" == "istio-system" ]]; then
          echo "Error from server (NotFound): namespaces not found" >&2
          exit 1
        fi
        if [[ "$WEBHOOK_MODE" == "namespace-forbidden" && "$3" == "istio-system" ]]; then
          echo "Error from server (Forbidden): namespaces \"istio-system\" is forbidden" >&2
          exit 1
        fi
        printf 'namespace/%s\n' "$3" ;;
      service)
        if [[ "$WEBHOOK_MODE" == "stale" ]]; then
          echo "Error from server (NotFound): services not found" >&2
          exit 1
        fi
        if [[ "$WEBHOOK_MODE" == "service-forbidden" && "$3" == "istiod" ]]; then
          echo "Error from server (Forbidden): services \"istiod\" is forbidden" >&2
          exit 1
        fi
        exit 0 ;;
      serviceaccount)
        if [[ "$WEBHOOK_MODE" == "stale" ]]; then
          echo "Error from server (NotFound): serviceaccounts not found" >&2
          exit 1
        fi
        printf 'serviceaccount/default\n' ;;
      gatewayclasses) printf 'istio.io/gateway-controller|istio\n' ;;
      gatewayclass)
        case "$*" in
          *Accepted*) printf 'True' ;;
          *controllerName*) printf 'istio.io/gateway-controller' ;;
        esac ;;
      gateway) printf 'gateway-uid' ;;
      endpoints)
        if [[ "$READY" == "1" ]]; then printf '10.0.0.1 '; fi ;;
      validatingwebhookconfiguration)
        if [[ "$READY" != "1" ]]; then
          echo "Error from server (NotFound): validatingwebhookconfigurations not found" >&2
          exit 1
        fi ;;
      *) exit 0 ;;
    esac ;;
  apply)
    if [[ "$*" == *"-f -"* ]]; then
      applied="$(cat)"
      case "$applied" in
        *"kind: EnvoyFilter"*|*"kind: DestinationRule"*) printf 'ISTIO_APPLY\n' >> "$KUBECTL_LOG" ;;
      esac
    fi
    exit 0 ;;
  *) exit 0 ;;
esac
""",
        encoding="utf-8",
    )
    kubectl.chmod(0o755)
    istioctl = bindir / "istioctl"
    istioctl.write_text(
        "#!/usr/bin/env bash\n"
        'if [[ "$1" == version ]]; then printf \'%s\\n\' "' + gateway_provider_version("istio") + '"; exit 0; fi\n'
        f"printf '%s\\n' \"$*\" >> {str(istioctl_log)!r}\n"
        "exit 0\n",
        encoding="utf-8",
    )
    istioctl.chmod(0o755)

    script = tmp_path / "admin.sh"
    script.write_text(generated.script, encoding="utf-8")
    env = {
        **os.environ,
        "PATH": f"{bindir}:{os.environ['PATH']}",
        "KUBECTL_LOG": str(kubectl_log),
        "WEBHOOK_MODE": webhook_mode,
        "READY": "1" if ready else "0",
        "LENS_ISTIOD_READY_TIMEOUT_SECONDS": "1",
        "LENS_CACHE_DIR": str(tmp_path / "cache"),
        "LENS_COMPONENT_GATEWAY_ISTIO": "absent",
    }
    result = subprocess.run(["bash", str(script)], env=env, capture_output=True, text=True, timeout=20)
    return result, kubectl_log, istioctl_log


def test_istio_stale_webhooks_stop_the_admin_script_before_apply(tmp_path, monkeypatch):
    result, kubectl_log, istioctl_log = _run_istio_admin_script(tmp_path, monkeypatch, webhook_mode="stale")

    assert result.returncode != 0
    assert "istiod-default-validator" in result.stderr
    assert "istio-sidecar-injector" in result.stderr
    assert "kubectl delete validatingwebhookconfiguration istiod-default-validator" in result.stderr
    assert "kubectl delete mutatingwebhookconfiguration istio-sidecar-injector" in result.stderr
    assert "LENS_ALLOW_STALE_ISTIO_WEBHOOKS=1" in result.stderr
    assert not istioctl_log.exists() or "install" not in istioctl_log.read_text(encoding="utf-8")
    assert "ISTIO_APPLY" not in kubectl_log.read_text(encoding="utf-8")


def test_istio_stale_webhook_override_proceeds(tmp_path, monkeypatch):
    result, kubectl_log, istioctl_log = _run_istio_admin_script(tmp_path, monkeypatch, webhook_mode="stale")
    assert result.returncode != 0

    # Re-run with the explicit override.
    plan = _plan(
        gateway={
            "provider": "istio",
            "namespace": LENS_NAMESPACE,
            "name": "lens-inference-gateway",
            "authzHost": "10.0.0.9",
        }
    )
    generated = _render(
        plan,
        ["gateway.provider.0", "gateway.authz"],
        completed_operation_ids=("gateway.namespace", "gateway.crds", "gateway.manifests"),
    )
    script = tmp_path / "admin.sh"
    script.write_text(generated.script, encoding="utf-8")
    bindir = tmp_path / "bin"
    env = {
        **os.environ,
        "PATH": f"{bindir}:{os.environ['PATH']}",
        "KUBECTL_LOG": str(kubectl_log),
        "WEBHOOK_MODE": "stale",
        "READY": "1",
        "LENS_ISTIOD_READY_TIMEOUT_SECONDS": "1",
        "LENS_CACHE_DIR": str(tmp_path / "cache"),
        "LENS_COMPONENT_GATEWAY_ISTIO": "absent",
        "LENS_ALLOW_STALE_ISTIO_WEBHOOKS": "1",
    }
    overridden = subprocess.run(["bash", str(script)], env=env, capture_output=True, text=True, timeout=20)

    assert overridden.returncode == 0, overridden.stderr
    assert "install" in istioctl_log.read_text(encoding="utf-8")
    assert "ISTIO_APPLY" in kubectl_log.read_text(encoding="utf-8")


def test_istio_live_webhooks_proceed(tmp_path, monkeypatch):
    result, kubectl_log, istioctl_log = _run_istio_admin_script(tmp_path, monkeypatch, webhook_mode="live")
    assert result.returncode == 0, result.stderr
    assert "Stale Istio webhook" not in result.stderr
    assert "install" in istioctl_log.read_text(encoding="utf-8")
    assert "ISTIO_APPLY" in kubectl_log.read_text(encoding="utf-8")


def test_istio_own_webhook_target_proceeds(tmp_path, monkeypatch):
    result, _kubectl_log, istioctl_log = _run_istio_admin_script(tmp_path, monkeypatch, webhook_mode="own")
    assert result.returncode == 0, result.stderr
    assert "install" in istioctl_log.read_text(encoding="utf-8")


def test_istio_webhook_listing_forbidden_warns_and_proceeds(tmp_path, monkeypatch):
    result, _kubectl_log, istioctl_log = _run_istio_admin_script(tmp_path, monkeypatch, webhook_mode="forbidden")
    assert result.returncode == 0, result.stderr
    assert "warning: could not list ValidatingWebhookConfigurations" in result.stderr
    assert "install" in istioctl_log.read_text(encoding="utf-8")


def test_istio_readiness_timeout_is_a_clear_error(tmp_path, monkeypatch):
    result, kubectl_log, istioctl_log = _run_istio_admin_script(tmp_path, monkeypatch, webhook_mode="live", ready=False)
    assert result.returncode != 0
    assert "Istio did not become ready in namespace" in result.stderr
    assert "install" in istioctl_log.read_text(encoding="utf-8")
    assert "ISTIO_APPLY" not in kubectl_log.read_text(encoding="utf-8")


def test_istio_url_only_webhook_is_skipped_by_the_preflight(tmp_path, monkeypatch):
    result, kubectl_log, istioctl_log = _run_istio_admin_script(tmp_path, monkeypatch, webhook_mode="url")

    assert result.returncode == 0, result.stderr
    assert "Stale Istio webhook" not in result.stderr
    assert "<no value>" not in result.stderr
    assert "install" in istioctl_log.read_text(encoding="utf-8")
    assert "ISTIO_APPLY" in kubectl_log.read_text(encoding="utf-8")


def test_istio_webhook_namespace_forbidden_warns_and_proceeds(tmp_path, monkeypatch):
    result, kubectl_log, istioctl_log = _run_istio_admin_script(
        tmp_path, monkeypatch, webhook_mode="namespace-forbidden"
    )

    assert result.returncode == 0, result.stderr
    assert "could not read namespace istio-system" in result.stderr
    assert "Stale Istio webhook" not in result.stderr
    assert "install" in istioctl_log.read_text(encoding="utf-8")
    assert "ISTIO_APPLY" in kubectl_log.read_text(encoding="utf-8")


def test_istio_webhook_service_forbidden_warns_and_proceeds(tmp_path, monkeypatch):
    result, kubectl_log, istioctl_log = _run_istio_admin_script(tmp_path, monkeypatch, webhook_mode="service-forbidden")

    assert result.returncode == 0, result.stderr
    assert "could not read service istio-system/istiod" in result.stderr
    assert "Stale Istio webhook" not in result.stderr
    assert "install" in istioctl_log.read_text(encoding="utf-8")
    assert "ISTIO_APPLY" in kubectl_log.read_text(encoding="utf-8")


def test_istio_webhook_template_skips_url_only_webhooks_with_kubectl():
    import shutil

    import yaml

    if shutil.which("kubectl") is None:
        pytest.skip("kubectl is not available to evaluate the go-template")
    try:
        reachable = (
            subprocess.run(
                ["kubectl", "version", "--request-timeout=5s"],
                capture_output=True,
                timeout=10,
            ).returncode
            == 0
        )
    except (OSError, subprocess.TimeoutExpired):
        reachable = False
    if not reachable:
        pytest.skip("no reachable cluster to evaluate the go-template")

    from llm_d_lens.infrastructure.kubernetes import ISTIO_WEBHOOK_ROW_TEMPLATE

    template = "{{$c := .metadata.name}}{{range .webhooks}}" + ISTIO_WEBHOOK_ROW_TEMPLATE + "{{end}}"

    def render(webhook: dict) -> subprocess.CompletedProcess:
        document = {
            "apiVersion": "admissionregistration.k8s.io/v1",
            "kind": "ValidatingWebhookConfiguration",
            "metadata": {"name": "istiod-default-validator"},
            "webhooks": [webhook],
        }
        return subprocess.run(
            [
                "kubectl",
                "create",
                "-f",
                "-",
                "--dry-run=client",
                "--validate=false",
                "-o",
                f"go-template={template}",
            ],
            input=yaml.safe_dump(document),
            text=True,
            capture_output=True,
        )

    url_only = render(
        {
            "name": "url.example",
            "clientConfig": {"url": "https://example.com/validate"},
            "sideEffects": "None",
            "admissionReviewVersions": ["v1"],
        }
    )
    assert url_only.returncode == 0, url_only.stderr
    assert url_only.stdout == ""

    service_target = render(
        {
            "name": "validation.istio.io",
            "clientConfig": {"service": {"namespace": "istio-system", "name": "istiod"}},
            "sideEffects": "None",
            "admissionReviewVersions": ["v1"],
        }
    )
    assert service_target.returncode == 0, service_target.stderr
    assert "istiod-default-validator|validation.istio.io|istio-system|istiod" in service_target.stdout


def _crd_plan_with_gateway_crds():
    from llm_d_lens.cluster import component_detection

    plan = _plan(
        gateway={"provider": "istio", "namespace": LENS_NAMESPACE, "name": "lens-inference-gateway"},
    )
    spec = next(
        spec for spec in component_detection.component_specs(plan, cluster_id=CLUSTER_ID) if spec.key == "gateway.crds"
    )
    pinned = {name: str(version) for name, version in spec.crd_versions if version is not None}
    return plan, pinned


def _run_gateway_crds_admin_script(scenario_dir: Path, plan, annotations: dict[str, str]):
    import yaml

    scenario_dir.mkdir(parents=True)
    bindir = scenario_dir / "bin"
    bindir.mkdir()
    annot_file = scenario_dir / "annotations.txt"
    annot_file.write_text(
        "".join(f"{name}|{version}\n" for name, version in annotations.items()),
        encoding="utf-8",
    )
    log_file = scenario_dir / "kubectl.log"
    marker_capture = scenario_dir / "marker.yaml"
    kubectl = bindir / "kubectl"
    kubectl.write_text(
        "#!/usr/bin/env bash\n"
        "set -e\n"
        'args="$*"\n'
        'printf \'%s\\n\' "$args" >> "$KUBECTL_LOG"\n'
        'if [[ "$1" == "get" && "$2" == "crd" ]]; then\n'
        '  if [[ "$3" == "-o" ]]; then exit 0; fi\n'
        '  if [[ "$args" == *"-o name"* ]]; then\n'
        "    printf 'customresourcedefinition.apiextensions.k8s.io/%s\\n' \"$3\"\n"
        "    exit 0\n"
        "  fi\n"
        '  if [[ "$args" == *"status.conditions"* ]]; then printf \'True\'; exit 0; fi\n'
        '  if [[ "$args" == *"spec.versions"* ]]; then printf \'true\'; exit 0; fi\n'
        '  if [[ "$args" == *"metadata.annotations"* ]]; then\n'
        '    awk -F\'|\' -v n="$3" \'$1 == n { printf "%s", $2 }\' "$ANNOT_FILE"\n'
        "    exit 0\n"
        "  fi\n"
        "fi\n"
        'if [[ "$1" == "apply" && "$args" == *"-f -"* ]]; then cat > "$MARKER_CAPTURE"; exit 0; fi\n'
        "exit 0\n",
        encoding="utf-8",
    )
    kubectl.chmod(0o755)
    script = scenario_dir / "admin.sh"
    script.write_text(_render(plan, ["gateway.crds"]).script, encoding="utf-8")
    script.chmod(0o755)
    env = {
        **os.environ,
        "PATH": f"{bindir}:{os.environ['PATH']}",
        "KUBECTL_LOG": str(log_file),
        "MARKER_CAPTURE": str(marker_capture),
        "ANNOT_FILE": str(annot_file),
    }
    result = subprocess.run(["bash", str(script)], env=env, capture_output=True, text=True, timeout=30)
    log = log_file.read_text(encoding="utf-8") if log_file.exists() else ""
    marker = yaml.safe_load(marker_capture.read_text(encoding="utf-8")) if marker_capture.exists() else None
    return result, log, marker


def test_gateway_crds_admin_script_upgrades_outdated_and_blocks_newer_and_skips_unverified(tmp_path):
    from llm_d_lens.cluster import component_detection

    plan, pinned = _crd_plan_with_gateway_crds()
    gateway_name = "gateways.gateway.networking.k8s.io"
    inference_pools = "inferencepools.inference.networking.k8s.io"
    assert gateway_name in pinned
    script = _render(plan, ["gateway.crds"]).script
    assert r"metadata.annotations.gateway\.networking\.k8s\.io/bundle-version" in script
    assert r"metadata.annotations.inference\.networking\.k8s\.io/bundle-version" in script
    assert r"metadata.annotations.llm-d\.ai/bundle-version" in script
    encoded = component_detection._encode_crd_version_map(pinned)
    install_line = next(
        line for line in script.splitlines() if line.startswith("lens_component_installed gateway.crds ")
    )
    assert f"crdVersions={encoded};" in install_line
    assert f"requiredCrdVersions={encoded};" in install_line
    assert "versionVerified=true;versionSource=lens-apply;" in install_line

    older = dict(pinned)
    older[gateway_name] = "v0.0.1"
    result, log, marker = _run_gateway_crds_admin_script(tmp_path / "outdated", plan, older)
    assert result.returncode == 0, result.stderr
    assert "cannot be used" not in result.stderr
    assert "--server-side" in log
    data = marker["data"]
    assert data["component.gateway.crds.state"] == "installed"
    assert data["component.gateway.crds.versionVerified"] == "true"
    assert data["component.gateway.crds.versionSource"] == "lens-apply"
    assert data["component.gateway.crds.crdVersions"] == encoded
    assert data["component.gateway.crds.requiredCrdVersions"] == encoded

    newer = dict(pinned)
    newer[gateway_name] = "v999.0.0"
    result, log, _marker = _run_gateway_crds_admin_script(tmp_path / "newer", plan, newer)
    assert result.returncode != 0
    assert "exists but cannot be used" in result.stderr
    assert "never downgrades" in result.stderr
    assert "--server-side" not in log

    unverified = dict(pinned)
    unverified.pop(inference_pools, None)
    result, log, marker = _run_gateway_crds_admin_script(tmp_path / "unverified", plan, unverified)
    assert result.returncode == 0, result.stderr
    assert "already exists and is healthy; skipping install." not in result.stderr
    assert "--server-side" in log
    data = marker["data"]
    assert data["component.gateway.crds.state"] == "installed"
    assert data["component.gateway.crds.versionVerified"] == "true"
    assert data["component.gateway.crds.versionSource"] == "lens-apply"
    assert data["component.gateway.crds.crdVersions"] == encoded
    assert data["component.gateway.crds.requiredCrdVersions"] == encoded


def test_gateway_repair_handoff_reuses_the_stale_webhook_preflight():
    from llm_d_lens.infrastructure.kubernetes import render_istio_webhook_preflight_function
    from llm_d_lens.model_service.gateway_ops import GatewayOpsService

    preflight = "\n".join(render_istio_webhook_preflight_function())

    def render(mode: str) -> str:
        return GatewayOpsService._build_handoff_script(
            cluster_id=CLUSTER_ID,
            gw_ns=LENS_NAMESPACE,
            mode=mode,
            desired_hash="d" * 64,
            marker_namespace="lens-edit",
            marker_name="lens-ms-handoff-" + "d" * 16,
            apply_docs=[
                {
                    "apiVersion": "networking.istio.io/v1alpha3",
                    "kind": "EnvoyFilter",
                    "metadata": {"name": "lens-authz", "namespace": LENS_NAMESPACE},
                    "spec": {},
                }
            ],
            delete_items=[],
            epp_targets=[],
            ipp_release=None,
            gw_name="lens-gw",
            gw_provider="istio",
            lens_namespace=LENS_NAMESPACE,
        )

    for mode in ("gateway_repair", "all"):
        script = render(mode)
        assert preflight in script
        assert f"LENS_INSTALL_NAMESPACE={LENS_NAMESPACE}" in script
        assert script.index("lens_check_stale_istio_webhooks") < script.index("kubectl apply -f - <<")
        assert subprocess.run(["bash", "-n", "-"], input=script, text=True, capture_output=True).returncode == 0

    routes = render("routes")
    assert "lens_check_stale_istio_webhooks" not in routes
    assert "lens_istio_webhook_targets" not in routes


def test_fresh_component_detection_persist_clears_record_shortcut_when_record_is_missing(monkeypatch):
    import asyncio
    import importlib
    from types import SimpleNamespace

    from llm_d_lens.cluster import component_detection
    from llm_d_lens.cluster.plan import plan_hashes

    cluster_router = importlib.import_module("llm_d_lens.cluster.router")

    plan = _plan(gateway={"provider": "istio", "name": "lens-gateway"})
    hashes = plan_hashes(plan)
    state = SimpleNamespace(plan=plan, plan_hash=hashes.plan_hash)

    class _Dao:
        def __init__(self):
            self.stored = {
                "cache": {"planHash": hashes.plan_hash, "computedAt": "2026-01-01T00:00:00Z", "components": {}},
                "recordOperationStates": {"gateway.manifests": "done"},
                "recordClusterId": CLUSTER_ID,
            }

        def get_component_detections(self, _cluster_id):
            return dict(self.stored)

        def mutate_component_detections(self, _cluster_id, mutator):
            self.stored = dict(mutator(dict(self.stored)))
            return dict(self.stored)

    dao = _Dao()

    async def no_record(*_args, **_kwargs):
        return {}, None

    monkeypatch.setattr("llm_d_lens.db.dao.cluster.ClusterDao", lambda: dao)
    monkeypatch.setattr(component_detection, "detect_components_with_admin_record_and_record", no_record)

    results = asyncio.run(
        cluster_router._fresh_component_detections(
            SimpleNamespace(id=CLUSTER_ID),
            state,
            runner=object(),
            force=True,
        )
    )
    assert results == {}
    assert "recordOperationStates" not in dao.stored
    assert "recordClusterId" not in dao.stored


def test_admin_script_accepts_advisory_only_operations_and_rejects_overlap():
    plan = _plan(
        gateway={"provider": "gke", "name": "lens-gateway"},
        stack={"lwsEnabled": True, "crdsEnabled": False, "imagePrepullEnabled": False},
    )
    operations = _operations(plan)
    generated = render_admin_operations_script(
        cluster_id=CLUSTER_ID,
        plan=plan,
        operations=operations,
        admin_operation_ids=(),
        advisory_operation_ids=("lws.controller",),
        completed_operation_ids=("lws.namespace", "lws.crds"),
    )
    assert generated.admin_operations == ("lws.controller",)
    lines = generated.script.splitlines()
    assert "# operations: lws.controller" in lines
    assert "# adminOperations: " in lines
    assert "# advisoryOperations: lws.controller" in lines
    assert "# operation: lws.controller" in generated.script

    with pytest.raises(AdminScriptValidationError, match="advisory operations must be disjoint"):
        render_admin_operations_script(
            cluster_id=CLUSTER_ID,
            plan=plan,
            operations=operations,
            admin_operation_ids=("lws.controller",),
            advisory_operation_ids=("lws.controller",),
        )


def test_lws_controller_script_records_verified_install_metadata_and_rejects_unverified_skip(tmp_path):
    from llm_d_lens.cluster import component_detection

    plan = _plan(
        gateway={"provider": "gke", "name": "lens-gateway"},
        stack={"lwsEnabled": True, "crdsEnabled": False, "imagePrepullEnabled": False},
    )
    generated = render_admin_operations_script(
        cluster_id=CLUSTER_ID,
        plan=plan,
        operations=_operations(plan),
        admin_operation_ids=("lws.namespace", "lws.crds", "lws.controller"),
        resolver=_fake_resolver,
    )
    install_line = next(
        line for line in generated.script.splitlines() if line.startswith("lens_component_installed lws ")
    )
    assert "versionVerified=true;versionSource=lens-apply;" in install_line
    assert 'printf -v "LENS_COMPONENT_LWS_META" "%s" "${LENS_DETECT_META:-}"' in generated.script
    assert 'if [[ "${LENS_COMPONENT_LWS_META:-}" != *"versionVerified=true"* ]]; then' in generated.script
    assert 'die "Component lws exists but its version could not be verified"' in generated.script
    assert generated.script.index('die "Component lws exists but its version could not be verified"') < (
        generated.script.index("append_done lws.controller")
    )
    assert generated.source_digests["lws.crds"] == "sha256:" + "a" * 64

    scenario = tmp_path / "lws-unverified-skip"
    scenario.mkdir(parents=True)
    bindir = scenario / "bin"
    bindir.mkdir()
    log_file = scenario / "kubectl.log"
    marker_capture = scenario / "marker.yaml"
    kubectl = bindir / "kubectl"
    kubectl.write_text(
        "#!/usr/bin/env bash\n"
        "set -e\n"
        'args="$*"\n'
        'printf \'%s\\n\' "$args" >> "$KUBECTL_LOG"\n'
        'if [[ "$args" == *"get deployments --all-namespaces"* ]]; then exit 1; fi\n'
        'if [[ "$args" == *"get deployments -n"* ]]; then exit 0; fi\n'
        'if [[ "$1" == "apply" && "$args" == *"-f -"* ]]; then cat > "$MARKER_CAPTURE"; exit 0; fi\n'
        "exit 0\n",
        encoding="utf-8",
    )
    kubectl.chmod(0o755)
    script = scenario / "admin.sh"
    script.write_text(
        render_admin_operations_script(
            cluster_id=CLUSTER_ID,
            plan=plan,
            operations=_operations(plan),
            admin_operation_ids=(),
            advisory_operation_ids=("lws.controller",),
            completed_operation_ids=("lws.namespace", "lws.crds"),
        ).script,
        encoding="utf-8",
    )
    script.chmod(0o755)
    env = {
        **os.environ,
        "PATH": f"{bindir}:{os.environ['PATH']}",
        "KUBECTL_LOG": str(log_file),
        "MARKER_CAPTURE": str(marker_capture),
    }
    result = subprocess.run(["bash", str(script)], env=env, capture_output=True, text=True, timeout=30)
    assert result.returncode != 0
    assert "Component lws exists but its version could not be verified" in result.stderr
    log = log_file.read_text(encoding="utf-8")
    assert "helm upgrade" not in log
    import yaml

    marker = yaml.safe_load(marker_capture.read_text(encoding="utf-8"))
    data = marker["data"]
    assert data["operations"] == ""
    assert data["status"] == "failed"
    assert data["component.lws.state"] == "skipped-existing"
    assert data["component.lws.versionVerified"] == "false"
    assert data["op.lws.controller.state"] == "failed"
    assert "component.lws.versionSource" not in data
    assert component_detection.versioned_component_keys() == ("gateway.crds", "stack.crds", "lws.crds", "lws")


def test_lws_controller_admin_script_accepts_external_matching_version_proof(tmp_path):
    from llm_d_lens.cluster import component_detection

    plan = _plan(
        gateway={"provider": "gke", "name": "lens-gateway"},
        stack={"lwsEnabled": True, "crdsEnabled": False, "imagePrepullEnabled": False},
    )
    required = next(spec.required_version for spec in component_detection.component_specs(plan) if spec.key == "lws")
    assert required
    scenario = tmp_path / "lws-external-match"
    scenario.mkdir(parents=True)
    bindir = scenario / "bin"
    bindir.mkdir()
    marker_capture = scenario / "marker.yaml"
    kubectl = bindir / "kubectl"
    kubectl.write_text(
        "#!/usr/bin/env bash\n"
        "set -e\n"
        'args="$*"\n'
        'if [[ "$args" == *"get deployments --all-namespaces"* ]]; then\n'
        "  printf 'other-ns\\x1flws-controller-manager\\n'\n"
        "  exit 0\n"
        "fi\n"
        'if [[ "$args" == *"get deployment lws-controller-manager"*"metadata.labels."* ]]; then\n'
        "  printf '%s' \"$LWS_VERSION\"\n"
        "  exit 0\n"
        "fi\n"
        'if [[ "$args" == *"get deployment lws-controller-manager"*"readyReplicas"* ]]; then\n'
        "  printf '1'\n"
        "  exit 0\n"
        "fi\n"
        'if [[ "$args" == *"get deployment lws-controller-manager"*"spec.replicas"* ]]; then\n'
        "  printf '1'\n"
        "  exit 0\n"
        "fi\n"
        'if [[ "$1" == "apply" && "$args" == *"-f -"* ]]; then cat > "$MARKER_CAPTURE"; exit 0; fi\n'
        "exit 0\n",
        encoding="utf-8",
    )
    kubectl.chmod(0o755)
    script = scenario / "admin.sh"
    script.write_text(
        render_admin_operations_script(
            cluster_id=CLUSTER_ID,
            plan=plan,
            operations=_operations(plan),
            admin_operation_ids=(),
            advisory_operation_ids=("lws.controller",),
            completed_operation_ids=("lws.namespace", "lws.crds"),
        ).script,
        encoding="utf-8",
    )
    script.chmod(0o755)
    env = {
        **os.environ,
        "PATH": f"{bindir}:{os.environ['PATH']}",
        "LWS_VERSION": required,
        "MARKER_CAPTURE": str(marker_capture),
    }
    result = subprocess.run(["bash", str(script)], env=env, capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stderr
    assert "Component lws exists but its version could not be verified" not in result.stderr
    assert "Component lws already exists and is healthy; skipping install." in result.stderr
    import yaml

    marker = yaml.safe_load(marker_capture.read_text(encoding="utf-8"))
    data = marker["data"]
    assert data["component.lws.state"] == "skipped-existing"
    assert data["component.lws.versionVerified"] == "true"
    assert data["component.lws.versionSource"] == "lws-deployment-label"


def _run_lws_legacy_admin_script(
    scenario_dir: Path,
    plan,
    *,
    admin_ids=(),
    advisory_ids=(),
    completed_ids=("lws.namespace", "lws.crds"),
    cluster_items: str,
    label_version: str,
    ready: str = "1",
    helm_status_ok: bool = True,
    helm_status_fail_first: bool = False,
    services: str = "",
    endpoints: str = "",
    api_groups: str = "",
):
    import yaml

    scenario_dir.mkdir(parents=True)
    bindir = scenario_dir / "bin"
    bindir.mkdir()
    kubectl_log = scenario_dir / "kubectl.log"
    helm_log = scenario_dir / "helm.log"
    marker_capture = scenario_dir / "marker.yaml"
    kubectl = bindir / "kubectl"
    kubectl.write_text(
        "#!/usr/bin/env bash\n"
        "set -e\n"
        'args="$*"\n'
        'printf \'kubectl %s\\n\' "$args" >> "$KUBECTL_LOG"\n'
        'if [[ "$1" == "get" && "$2" == "crd" ]]; then\n'
        '  if [[ "$3" == "-o" ]]; then exit 0; fi\n'
        '  echo "Error from server (NotFound): customresourcedefinitions.apiextensions.k8s.io/$3 not found" >&2\n'
        "  exit 1\n"
        "fi\n"
        'if [[ "$1" == "get" && "$2" == "namespace" ]]; then exit 0; fi\n'
        'if [[ "$args" == *"get deployments --all-namespaces"* ]]; then\n'
        "  printf '%s' \"$LWS_CLUSTER_ITEMS\"; exit 0\n"
        "fi\n"
        'if [[ "$args" == *"get deployments -n "* ]]; then\n'
        "  printf '%s' \"${LWS_NAMESPACED_ITEMS:-}\"; exit 0\n"
        "fi\n"
        'if [[ "$args" == *"get deployment lws-controller-manager"*"metadata.labels."* ]]; then\n'
        "  printf '%s' \"$LWS_LABEL_VERSION\"; exit 0\n"
        "fi\n"
        'if [[ "$args" == *"get deployment lws-controller-manager"*"containers[0].image"* ]]; then\n'
        "  exit 0\n"
        "fi\n"
        'if [[ "$args" == *"get deployment lws-controller-manager"*"readyReplicas"* ]]; then\n'
        "  printf '%s' \"${LWS_READY:-1}\"; exit 0\n"
        "fi\n"
        'if [[ "$args" == *"get deployment lws-controller-manager"*"spec.replicas"* ]]; then\n'
        "  printf '1'; exit 0\n"
        "fi\n"
        'if [[ "$args" == *"get services --all-namespaces"* ]]; then\n'
        "  printf '%s' \"${LWS_SERVICES:-}\"; exit 0\n"
        "fi\n"
        'if [[ "$args" == *"get endpoints --all-namespaces"* ]]; then\n'
        "  printf '%s' \"${LWS_ENDPOINTS:-}\"; exit 0\n"
        "fi\n"
        'if [[ "$args" == *"get --raw /apis"* ]]; then\n'
        "  printf '%s' \"${LWS_APIS:-}\"; exit 0\n"
        "fi\n"
        'if [[ "$1" == "get" && "$2" == "configmap" ]]; then exit 0; fi\n'
        'if [[ "$1" == "apply" && "$args" == *"-f -"* ]]; then cat > "$MARKER_CAPTURE"; exit 0; fi\n'
        "exit 0\n",
        encoding="utf-8",
    )
    kubectl.chmod(0o755)
    status_count_file = scenario_dir / "helm-status-count"
    helm = bindir / "helm"
    helm.write_text(
        "#!/usr/bin/env bash\n"
        "set -e\n"
        'args="$*"\n'
        'printf \'helm %s\\n\' "$args" >> "$HELM_LOG"\n'
        'if [[ "$1" == "list" ]]; then printf \'%s\' "${HELM_LIST:-[]}"; exit 0; fi\n'
        'if [[ "$1" == "status" ]]; then\n'
        "  count=0\n"
        '  if [[ -f "$HELM_STATUS_COUNT" ]]; then count="$(cat "$HELM_STATUS_COUNT")"; fi\n'
        "  count=$((count + 1))\n"
        '  printf \'%s\' "$count" > "$HELM_STATUS_COUNT"\n'
        '  if [[ "${HELM_STATUS_FAIL_FIRST:-0}" == "1" && "$count" == "1" ]]; then exit 1; fi\n'
        '  if [[ "${HELM_STATUS_OK:-1}" == "1" ]]; then exit 0; else exit 1; fi\n'
        "fi\n"
        "exit 0\n",
        encoding="utf-8",
    )
    helm.chmod(0o755)
    generated = render_admin_operations_script(
        cluster_id=CLUSTER_ID,
        plan=plan,
        operations=_operations(plan),
        admin_operation_ids=admin_ids,
        advisory_operation_ids=advisory_ids,
        completed_operation_ids=completed_ids,
        resolver=_fake_resolver,
    )
    script = scenario_dir / "admin.sh"
    script.write_text(generated.script, encoding="utf-8")
    script.chmod(0o755)
    env = {
        **os.environ,
        "PATH": f"{bindir}:{os.environ['PATH']}",
        "KUBECTL_LOG": str(kubectl_log),
        "HELM_LOG": str(helm_log),
        "MARKER_CAPTURE": str(marker_capture),
        "LWS_CLUSTER_ITEMS": cluster_items,
        "LWS_LABEL_VERSION": label_version,
        "LWS_READY": ready,
        "HELM_STATUS_OK": "1" if helm_status_ok else "0",
        "HELM_STATUS_FAIL_FIRST": "1" if helm_status_fail_first else "0",
        "HELM_STATUS_COUNT": str(status_count_file),
        "LWS_SERVICES": services,
        "LWS_ENDPOINTS": endpoints,
        "LWS_APIS": api_groups,
    }
    result = subprocess.run(["bash", str(script)], env=env, capture_output=True, text=True, timeout=30)
    marker = yaml.safe_load(marker_capture.read_text(encoding="utf-8")) if marker_capture.exists() else None
    return (
        result,
        kubectl_log.read_text(encoding="utf-8") if kubectl_log.exists() else "",
        helm_log.read_text(encoding="utf-8") if helm_log.exists() else "",
        marker,
        generated,
    )


def test_lws_controller_admin_script_upgrades_legacy_lws_system_in_place(tmp_path):
    from llm_d_lens.cluster import component_detection

    plan = _plan(
        gateway={"provider": "gke", "name": "lens-gateway"},
        stack={"lwsEnabled": True, "crdsEnabled": False, "imagePrepullEnabled": False},
    )
    required = next(spec.required_version for spec in component_detection.component_specs(plan) if spec.key == "lws")
    assert required
    result, kubectl_log, helm_log, marker, generated = _run_lws_legacy_admin_script(
        tmp_path / "lws-legacy",
        plan,
        admin_ids=("lws.crds", "lws.controller"),
        cluster_items="lws-system\x1flws-controller-manager\n",
        label_version="v1.0.0",
    )
    assert result.returncode == 0, result.stderr
    assert generated.script.index("# operation: lws.crds") < generated.script.index("# operation: lws.controller")
    assert "lws.crds" in kubectl_log
    helm_lines = [line for line in helm_log.splitlines() if line.strip()]
    guard_call = "helm status lws --namespace lws-system"
    assert guard_call in helm_lines
    upgrade_lines = [line for line in helm_lines if line.startswith("helm upgrade")]
    assert len(upgrade_lines) == 1
    upgrade = upgrade_lines[0]
    assert upgrade.startswith("helm upgrade --install lws ")
    assert "--namespace lws-system" in upgrade
    assert "--skip-crds" in upgrade
    assert "--wait" in upgrade
    assert plan.lens_namespace not in helm_log
    import re

    script = generated.script
    assert re.search(
        rf'LENS_TARGET_NS_[0-9A-F]{{12}}="\$\{{LENS_COMPONENT_LWS_NS:-{re.escape(plan.lens_namespace)}\}}"',
        script,
    )
    assert re.search(r'case "\$\{LENS_TARGET_NS_[0-9A-F]{12}\}" in', script)
    assert f"  {plan.lens_namespace}) ;;" in script.splitlines()
    assert "  lws-system) ;;" in script.splitlines()
    assert '*) die "Refusing to target namespace' in script
    assert "not a Lens-owned namespace" in script
    assert re.search(
        r'if ! helm status lws --namespace "\$\{LENS_TARGET_NS_[0-9A-F]{12}\}" >/dev/null 2>&1; then',
        script,
    )
    assert "without a Helm release named lws; Lens refuses to create a duplicate" in script
    assert re.search(r'recover_pending_helm_release lws "\$\{LENS_TARGET_NS_[0-9A-F]{12}\}"', script)
    assert re.search(r'--namespace "\$\{LENS_TARGET_NS_[0-9A-F]{12}\}"', script)

    assert marker is not None
    data = marker["data"]
    assert data["status"] == "complete"
    assert "lws.crds" in data["operations"]
    assert "lws.controller" in data["operations"]
    assert data["component.lws.state"] == "installed"
    assert data["component.lws.namespace"] == "lws-system"
    assert data["component.lws.version"] == required
    assert data["component.lws.versionVerified"] == "true"
    assert data["component.lws.versionSource"] == "lens-apply"


def test_lws_controller_advisory_only_script_reuses_completed_ids_and_upgrades_lws_system(tmp_path):
    from llm_d_lens.cluster import component_detection

    plan = _plan(
        gateway={"provider": "gke", "name": "lens-gateway"},
        stack={"lwsEnabled": True, "crdsEnabled": False, "imagePrepullEnabled": False},
    )
    required = next(spec.required_version for spec in component_detection.component_specs(plan) if spec.key == "lws")
    assert required
    result, _kubectl_log, helm_log, marker, _generated = _run_lws_legacy_admin_script(
        tmp_path / "lws-advisory-legacy",
        plan,
        advisory_ids=("lws.controller",),
        completed_ids=("lws.namespace", "lws.crds"),
        cluster_items="lws-system\x1flws-controller-manager\n",
        label_version="v1.0.0",
    )
    assert result.returncode == 0, result.stderr
    assert "helm upgrade --install lws " in helm_log
    assert "--namespace lws-system" in helm_log
    assert plan.lens_namespace not in helm_log
    assert marker is not None
    data = marker["data"]
    assert data["status"] == "complete"
    assert data["component.lws.state"] == "installed"
    assert data["component.lws.namespace"] == "lws-system"
    assert data["component.lws.version"] == required
    assert data["component.lws.versionVerified"] == "true"
    assert data["component.lws.versionSource"] == "lens-apply"


def test_lws_controller_script_refuses_existing_controller_without_helm_release(tmp_path):
    plan = _plan(
        gateway={"provider": "gke", "name": "lens-gateway"},
        stack={"lwsEnabled": True, "crdsEnabled": False, "imagePrepullEnabled": False},
    )

    result, _kubectl_log, helm_log, marker, _generated = _run_lws_legacy_admin_script(
        tmp_path / "lws-missing-release",
        plan,
        advisory_ids=("lws.controller",),
        cluster_items="lws-system\x1flws-controller-manager\n",
        label_version="v1.0.0",
        helm_status_ok=False,
    )
    assert result.returncode != 0
    assert "without a Helm release named lws; Lens refuses to create a duplicate" in result.stderr
    assert "helm status lws --namespace lws-system" in helm_log
    assert "helm upgrade" not in helm_log
    assert marker is not None
    data = marker["data"]
    assert data["status"] == "failed"
    assert data["operations"] == ""
    assert data["op.lws.controller.state"] == "failed"


def test_lws_controller_script_rejects_external_older_lws_and_never_helm_upgrades(tmp_path):
    plan = _plan(
        gateway={"provider": "gke", "name": "lens-gateway"},
        stack={"lwsEnabled": True, "crdsEnabled": False, "imagePrepullEnabled": False},
    )

    result, _kubectl_log, helm_log, marker, _generated = _run_lws_legacy_admin_script(
        tmp_path / "lws-external-older",
        plan,
        advisory_ids=("lws.controller",),
        cluster_items="other-ns\x1flws-controller-manager\n",
        label_version="v1.0.0",
    )
    assert result.returncode != 0
    assert "Component lws exists but cannot be used" in result.stderr
    assert "helm upgrade" not in helm_log
    assert marker is not None
    data = marker["data"]
    assert data["status"] == "failed"
    assert data["op.lws.controller.state"] == "failed"


def test_lws_controller_script_absent_installs_in_plan_namespace_without_release_guard(tmp_path):
    from llm_d_lens.cluster import component_detection

    plan = _plan(
        gateway={"provider": "gke", "name": "lens-gateway"},
        stack={"lwsEnabled": True, "crdsEnabled": False, "imagePrepullEnabled": False},
    )
    required = next(spec.required_version for spec in component_detection.component_specs(plan) if spec.key == "lws")
    assert required
    result, _kubectl_log, helm_log, marker, _generated = _run_lws_legacy_admin_script(
        tmp_path / "lws-absent",
        plan,
        advisory_ids=("lws.controller",),
        cluster_items="",
        label_version="",
        helm_status_fail_first=True,
    )
    assert result.returncode == 0, result.stderr
    assert "Lens refuses to create a duplicate" not in result.stderr
    upgrade_lines = [line for line in helm_log.splitlines() if line.startswith("helm upgrade")]
    assert len(upgrade_lines) == 1
    assert f"--namespace {plan.lens_namespace}" in upgrade_lines[0]
    assert "lws-system" not in helm_log
    assert marker is not None
    data = marker["data"]
    assert data["status"] == "complete"
    assert data["component.lws.state"] == "installed"
    assert data["component.lws.namespace"] == plan.lens_namespace
    assert data["component.lws.version"] == required
    assert data["component.lws.versionVerified"] == "true"
    assert data["component.lws.versionSource"] == "lens-apply"


def test_lws_controller_script_skips_matching_verified_lws_without_helm(tmp_path):
    from llm_d_lens.cluster import component_detection

    plan = _plan(
        gateway={"provider": "gke", "name": "lens-gateway"},
        stack={"lwsEnabled": True, "crdsEnabled": False, "imagePrepullEnabled": False},
    )
    required = next(spec.required_version for spec in component_detection.component_specs(plan) if spec.key == "lws")
    assert required
    result, _kubectl_log, helm_log, marker, _generated = _run_lws_legacy_admin_script(
        tmp_path / "lws-matching-legacy",
        plan,
        advisory_ids=("lws.controller",),
        cluster_items="lws-system\x1flws-controller-manager\n",
        label_version=required,
    )
    assert result.returncode == 0, result.stderr
    assert "Component lws already exists and is healthy; skipping install." in result.stderr
    assert helm_log == ""
    assert marker is not None
    data = marker["data"]
    assert data["status"] == "complete"
    assert data["component.lws.state"] == "skipped-existing"
    assert data["component.lws.namespace"] == "lws-system"
    assert data["component.lws.versionVerified"] == "true"
    assert data["component.lws.versionSource"] == "lws-deployment-label"


def test_lws_controller_script_refuses_unhealthy_unready_webhook_service_before_upgrade(tmp_path):
    from llm_d_lens.cluster import component_detection

    plan = _plan(
        gateway={"provider": "gke", "name": "lens-gateway"},
        stack={"lwsEnabled": True, "crdsEnabled": False, "imagePrepullEnabled": False},
    )
    required = next(spec.required_version for spec in component_detection.component_specs(plan) if spec.key == "lws")
    assert required
    result, _kubectl_log, helm_log, marker, _generated = _run_lws_legacy_admin_script(
        tmp_path / "lws-unready-webhook",
        plan,
        advisory_ids=("lws.controller",),
        cluster_items="lws-system\x1flws-controller-manager\n",
        label_version=required,
        services="lws-system\x1fwebhook-service\n",
        endpoints="",
        api_groups='{"groups":[{"name":"leaderworkerset.x-k8s.io"}]}',
    )
    assert result.returncode != 0
    assert "Component lws exists but cannot be used" in result.stderr
    assert "its Service has no ready endpoints" in result.stderr
    assert "helm upgrade" not in helm_log
    assert marker is not None
    data = marker["data"]
    assert data["status"] == "failed"
    assert data["component.lws.state"] == "unhealthy"
    assert data["component.lws.versionVerified"] == "false"
    assert data["op.lws.controller.state"] == "failed"


def test_lws_controller_script_refuses_missing_api_group_before_upgrade(tmp_path):
    from llm_d_lens.cluster import component_detection

    plan = _plan(
        gateway={"provider": "gke", "name": "lens-gateway"},
        stack={"lwsEnabled": True, "crdsEnabled": False, "imagePrepullEnabled": False},
    )
    required = next(spec.required_version for spec in component_detection.component_specs(plan) if spec.key == "lws")
    assert required
    result, _kubectl_log, helm_log, marker, _generated = _run_lws_legacy_admin_script(
        tmp_path / "lws-missing-api-group",
        plan,
        advisory_ids=("lws.controller",),
        cluster_items="lws-system\x1flws-controller-manager\n",
        label_version=required,
        api_groups='{"groups":[{"name":"other.example"}]}',
    )
    assert result.returncode != 0
    assert "Component lws exists but cannot be used" in result.stderr
    assert "API group is not served" in result.stderr
    assert "helm upgrade" not in helm_log
    assert marker is not None
    data = marker["data"]
    assert data["component.lws.state"] == "unhealthy"
    assert data["component.lws.versionVerified"] == "false"


def test_lws_controller_script_plan_namespace_lws_system_still_guards_helm_release(tmp_path):
    plan = _plan(
        lensNamespace="lws-system",
        gateway={"provider": "gke", "name": "lens-gateway"},
        stack={"lwsEnabled": True, "crdsEnabled": False, "imagePrepullEnabled": False},
    )
    result, _kubectl_log, helm_log, marker, generated = _run_lws_legacy_admin_script(
        tmp_path / "lws-plan-is-lws-system",
        plan,
        advisory_ids=("lws.controller",),
        cluster_items="lws-system\x1flws-controller-manager\n",
        label_version="v1.0.0",
        helm_status_ok=False,
    )
    assert result.returncode != 0
    assert "without a Helm release named lws; Lens refuses to create a duplicate" in result.stderr
    assert "helm status lws --namespace lws-system" in helm_log
    assert "helm upgrade" not in helm_log
    script = generated.script
    assert "  lws-system) ;;" in script.splitlines()
    assert "Refusing to target namespace" in script
    assert "not a Lens-owned namespace" in script
    assert 'helm status lws --namespace "${LENS_TARGET_NS_' in script
    assert marker is not None
    data = marker["data"]
    assert data["status"] == "failed"
    assert data["op.lws.controller.state"] == "failed"


def test_lws_controller_helm_apply_without_namespace_flag_appends_dynamic_namespace():
    from dataclasses import replace

    from llm_d_lens.cluster import remediation

    plan = _plan(
        gateway={"provider": "gke", "name": "lens-gateway"},
        stack={"lwsEnabled": True, "crdsEnabled": False, "imagePrepullEnabled": False},
    )
    assert remediation._helm_namespace_argv(["helm", "upgrade", "--install", "lws", "chart"], "__PLACEHOLDER__") == [
        "helm",
        "upgrade",
        "--install",
        "lws",
        "chart",
        "--namespace",
        "__PLACEHOLDER__",
    ]

    operations = _operations(plan)
    controller = next(operation for operation in operations if operation.id == "lws.controller")
    argv = list(controller.apply.argv)
    namespace_index = argv.index("--namespace")
    assert argv[namespace_index + 1] == plan.lens_namespace
    del argv[namespace_index : namespace_index + 2]
    assert remediation.extract_helm_upgrade_target(argv) == ("lws", "default")
    without_namespace = replace(controller, apply=replace(controller.apply, argv=tuple(argv)))
    updated = [without_namespace if operation.id == "lws.controller" else operation for operation in operations]
    generated = render_admin_operations_script(
        cluster_id=CLUSTER_ID,
        plan=plan,
        operations=updated,
        admin_operation_ids=(),
        advisory_operation_ids=("lws.controller",),
        completed_operation_ids=("lws.namespace", "lws.crds"),
        resolver=_fake_resolver,
    )
    script = generated.script
    assert "Refusing to target namespace" in script
    assert 'if ! helm status lws --namespace "${LENS_TARGET_NS_' in script
    lws_upgrade = next(line for line in script.splitlines() if line.startswith("helm upgrade --install lws "))
    assert '--namespace "${LENS_TARGET_NS_' in lws_upgrade
    assert "--namespace default" not in lws_upgrade
    assert 'recover_pending_helm_release lws "${LENS_TARGET_NS_' in script

    mismatched_argv = list(argv) + ["--namespace", "other-ns"]
    mismatched = replace(controller, apply=replace(controller.apply, argv=tuple(mismatched_argv)))
    with pytest.raises(AdminScriptValidationError, match="does not match apply namespace"):
        render_admin_operations_script(
            cluster_id=CLUSTER_ID,
            plan=plan,
            operations=[mismatched if operation.id == "lws.controller" else operation for operation in operations],
            admin_operation_ids=(),
            advisory_operation_ids=("lws.controller",),
            completed_operation_ids=("lws.namespace", "lws.crds"),
            resolver=_fake_resolver,
        )


# --- stateful fake cluster harness for full administrator-script chains ---

_ADMIN_CHAIN_KUBECTL = r"""#!__PY__
import json
import os
import re
import sys
from pathlib import Path

STATE_FILE = Path(os.environ["STATE_FILE"])
state = json.loads(STATE_FILE.read_text(encoding="utf-8"))
args = sys.argv[1:]
LOG = os.environ.get("KUBECTL_LOG")
if LOG:
    with open(LOG, "a", encoding="utf-8") as handle:
        handle.write("kubectl " + " ".join(args) + "\n")
MUTATION_LOG = os.environ.get("MUTATION_LOG")


def mutation(line: str) -> None:
    if MUTATION_LOG:
        with open(MUTATION_LOG, "a", encoding="utf-8") as handle:
            handle.write(line + "\n")


def save() -> None:
    STATE_FILE.write_text(json.dumps(state), encoding="utf-8")


def fail(message: str) -> None:
    print(message, file=sys.stderr)
    sys.exit(1)


def parse_args(items):
    value_flags = {
        "-o",
        "--output",
        "-n",
        "--namespace",
        "-l",
        "--selector",
        "-f",
        "--filename",
        "--raw",
        "--type",
        "-p",
        "--patch",
        "--field-manager",
        "--timeout",
        "--for",
        "--kubeconfig",
        "--context",
        "-c",
        "--container",
    }
    pos = []
    opts = {}
    i = 0
    while i < len(items):
        item = items[i]
        if item in value_flags:
            if i + 1 < len(items):
                opts[item] = items[i + 1]
                i += 2
                continue
            opts[item] = ""
            i += 1
            continue
        if item.startswith("-") and "=" in item:
            key, value = item.split("=", 1)
            opts[key] = value
            i += 1
            continue
        if item.startswith("-"):
            opts[item] = True
            i += 1
            continue
        pos.append(item)
        i += 1
    return pos, opts


def opt(opts, *names, default=None):
    for name in names:
        if name in opts:
            return opts[name]
    return default


def flag_true(opts, *names) -> bool:
    return any(opts.get(name) in (True, "true", "") for name in names)


def labels_of(obj):
    return ((obj or {}).get("metadata") or {}).get("labels") or {}


def matches_selector(obj, selector) -> bool:
    if not selector:
        return True
    labels = labels_of(obj)
    for clause in str(selector).split(","):
        clause = clause.strip()
        if not clause:
            continue
        if "!=" in clause:
            key, value = clause.split("!=", 1)
            if str(labels.get(key, "")) == value:
                return False
        elif "=" in clause:
            key, value = clause.split("=", 1)
            if str(labels.get(key, "")) != value:
                return False
        elif clause.startswith("!"):
            if clause[1:] in labels:
                return False
        elif clause not in labels:
            return False
    return True


def jsonpath_expr(output):
    if isinstance(output, str) and output.startswith("jsonpath="):
        return output[len("jsonpath=") :]
    return None


def pv_field(obj, path: str) -> str:
    spec = obj.get("spec") or {}
    meta = obj.get("metadata") or {}
    labels = meta.get("labels") or {}
    if "storage-volume-id" in path:
        return str(labels.get("prism.ai/storage-volume-id") or "")
    if "metadata.name" in path:
        return str(meta.get("name") or "")
    if "metadata.uid" in path:
        return str(meta.get("uid") or "")
    if "spec.capacity.storage" in path:
        return str(((spec.get("capacity") or {}).get("storage")) or "")
    if "spec.accessModes" in path:
        modes = spec.get("accessModes") or []
        return str(modes[0]) if modes else ""
    if "spec.storageClassName" in path:
        return str(spec.get("storageClassName") or "")
    if "spec.persistentVolumeReclaimPolicy" in path:
        return str(spec.get("persistentVolumeReclaimPolicy") or "")
    if "spec.hostPath.path" in path:
        return str(((spec.get("hostPath") or {}).get("path")) or "")
    if "spec.nfs.server" in path:
        return str(((spec.get("nfs") or {}).get("server")) or "")
    if "spec.nfs.path" in path:
        return str(((spec.get("nfs") or {}).get("path")) or "")
    if "status.phase" in path:
        return str(((obj.get("status") or {}).get("phase")) or "")
    if "spec.claimRef.uid" in path:
        return str(((spec.get("claimRef") or {}).get("uid")) or "")
    if "spec.claimRef.name" in path:
        return str(((spec.get("claimRef") or {}).get("name")) or "")
    return ""


def pvc_field(obj, path: str) -> str:
    spec = obj.get("spec") or {}
    meta = obj.get("metadata") or {}
    labels = meta.get("labels") or {}
    if "storage-volume-id" in path and "status.phase" in path:
        return str(labels.get("prism.ai/storage-volume-id") or "") + "|" + str(
            ((obj.get("status") or {}).get("phase")) or ""
        )
    if "storage-volume-id" in path:
        return str(labels.get("prism.ai/storage-volume-id") or "")
    if "storage-mount-namespace" in path:
        return str(labels.get("prism.ai/storage-mount-namespace") or "")
    if "metadata.uid" in path:
        return str(meta.get("uid") or "")
    if "metadata.name" in path:
        return str(meta.get("name") or "")
    if "spec.volumeName" in path:
        return str(spec.get("volumeName") or "")
    if "status.phase" in path:
        return str(((obj.get("status") or {}).get("phase")) or "")
    return ""


def items_in(collection, namespace, selector, *, all_namespaces=False):
    result = []
    for key, obj in collection.items():
        meta = obj.get("metadata") or {}
        obj_ns = str(meta.get("namespace") or (key.split("/", 1)[0] if "/" in key else ""))
        if not all_namespaces and namespace and obj_ns != namespace:
            continue
        if not matches_selector(obj, selector):
            continue
        result.append(obj)
    return result


def crd_established(crd) -> bool:
    for condition in ((crd.get("status") or {}).get("conditions") or []):
        if condition.get("type") == "Established" and str(condition.get("status")) == "True":
            return True
    return False


def ensure_crd(name, *, annotation, version, served):
    crds = state.setdefault("crds", {})
    crd = crds.get(name)
    if crd is None:
        crd = {
            "apiVersion": "apiextensions.k8s.io/v1",
            "kind": "CustomResourceDefinition",
            "metadata": {"name": name, "annotations": {}},
            "spec": {"versions": []},
            "status": {"conditions": [{"type": "Established", "status": "True"}]},
        }
    meta = crd.setdefault("metadata", {})
    meta.setdefault("name", name)
    meta.setdefault("annotations", {})[annotation] = version
    spec = crd.setdefault("spec", {})
    versions = spec.setdefault("versions", [])
    found = False
    for entry in versions:
        if entry.get("name") == served:
            entry["served"] = True
            found = True
    if not found:
        versions.append({"name": served, "served": True, "storage": True})
    status = crd.setdefault("status", {})
    conditions = status.setdefault("conditions", [])
    if not any(item.get("type") == "Established" for item in conditions):
        conditions.append({"type": "Established", "status": "True"})
    else:
        for item in conditions:
            if item.get("type") == "Established":
                item["status"] = "True"
    crds[name] = crd
    mutation(f"apply CustomResourceDefinition {name}")


def apply_document(doc, opts) -> None:
    if not isinstance(doc, dict):
        return
    kind = str(doc.get("kind") or "")
    if kind == "List":
        for item in doc.get("items") or []:
            apply_document(item, opts)
        return
    meta = doc.get("metadata") or {}
    name = str(meta.get("name") or "")
    namespace = str(meta.get("namespace") or opt(opts, "-n", "--namespace") or "default")
    if kind == "ConfigMap":
        state.setdefault("configmaps", {})[f"{namespace}/{name}"] = doc
        mutation(f"apply ConfigMap {namespace}/{name}")
    elif kind == "Namespace":
        state.setdefault("namespaces", {})[name] = doc
        mutation(f"apply Namespace {name}")
    elif kind == "PersistentVolume":
        existing = (state.setdefault("pvs", {})).get(name) or {}
        merged = dict(existing)
        new_meta = dict(existing.get("metadata") or {})
        layer = dict(meta)
        labels = dict((existing.get("metadata") or {}).get("labels") or {})
        labels.update(meta.get("labels") or {})
        annotations = dict((existing.get("metadata") or {}).get("annotations") or {})
        annotations.update(meta.get("annotations") or {})
        new_meta.update(layer)
        new_meta["labels"] = labels
        new_meta["annotations"] = annotations
        merged["apiVersion"] = doc.get("apiVersion") or "v1"
        merged["kind"] = "PersistentVolume"
        merged["metadata"] = new_meta
        merged["spec"] = doc.get("spec") or existing.get("spec") or {}
        merged["status"] = existing.get("status") or {"phase": "Available"}
        state["pvs"][name] = merged
        mutation(f"apply PersistentVolume {name}")
    elif kind == "PersistentVolumeClaim":
        key = f"{namespace}/{name}"
        existing = (state.setdefault("pvcs", {})).get(key) or {}
        merged = dict(existing)
        new_meta = dict(existing.get("metadata") or {})
        layer = dict(meta)
        labels = dict((existing.get("metadata") or {}).get("labels") or {})
        labels.update(meta.get("labels") or {})
        annotations = dict((existing.get("metadata") or {}).get("annotations") or {})
        annotations.update(meta.get("annotations") or {})
        new_meta.update(layer)
        new_meta["labels"] = labels
        new_meta["annotations"] = annotations
        if not new_meta.get("uid"):
            new_meta["uid"] = f"uid-{namespace}-{name}"
        merged["apiVersion"] = doc.get("apiVersion") or "v1"
        merged["kind"] = "PersistentVolumeClaim"
        merged["metadata"] = new_meta
        merged["spec"] = doc.get("spec") or existing.get("spec") or {}
        merged["status"] = existing.get("status") or {"phase": "Pending"}
        pv_name = str((merged.get("spec") or {}).get("volumeName") or "")
        if pv_name and pv_name in state.setdefault("pvs", {}):
            merged["status"] = {"phase": "Bound"}
            pv = state["pvs"][pv_name]
            pv_spec = dict(pv.get("spec") or {})
            pv_spec["claimRef"] = {"namespace": namespace, "name": name, "uid": new_meta["uid"]}
            pv["spec"] = pv_spec
            pv["status"] = {"phase": "Bound"}
            state["pvs"][pv_name] = pv
        state["pvcs"][key] = merged
        mutation(f"apply PersistentVolumeClaim {namespace}/{name}")
    elif kind == "CustomResourceDefinition":
        existing = (state.setdefault("crds", {})).get(name)
        crd = dict(doc)
        if existing:
            labels = dict((existing.get("metadata") or {}).get("labels") or {})
            labels.update(meta.get("labels") or {})
            annotations = dict((existing.get("metadata") or {}).get("annotations") or {})
            annotations.update(meta.get("annotations") or {})
            new_meta = dict(meta)
            new_meta["labels"] = labels
            new_meta["annotations"] = annotations
            crd["metadata"] = new_meta
        status = crd.setdefault("status", {})
        conditions = status.setdefault("conditions", [])
        if not any(item.get("type") == "Established" for item in conditions):
            conditions.append({"type": "Established", "status": "True"})
        else:
            for item in conditions:
                if item.get("type") == "Established":
                    item["status"] = "True"
        state["crds"][name] = crd
        mutation(f"apply CustomResourceDefinition {name}")
    else:
        state.setdefault("objects", {})[f"{kind}/{namespace}/{name}"] = doc
        mutation(f"apply {kind} {namespace}/{name}")


def parse_documents(text: str):
    stripped = text.lstrip()
    if stripped.startswith("{") or stripped.startswith("["):
        return [json.loads(text)]
    import yaml

    return [doc for doc in yaml.safe_load_all(text) if isinstance(doc, dict)]


def jsonpath_or_json(obj, output, *, field_fn=None):
    if output in ("json", "=json"):
        print(json.dumps(obj))
        return
    path = jsonpath_expr(output)
    if path is not None:
        print(field_fn(obj, path) if field_fn else "")
        return
    if output in ("name", "=name"):
        kind = str(obj.get("kind") or "")
        name = str((obj.get("metadata") or {}).get("name") or "")
        print(f"{kind.lower()}/{name}")
        return
    print(str((obj.get("metadata") or {}).get("name") or ""))


pos, opts = parse_args(args)
if not pos:
    sys.exit(0)
verb = pos[0]

RESOURCE_ALIASES = {
    "crd": "crds",
    "crds": "crds",
    "customresourcedefinition": "crds",
    "customresourcedefinitions": "crds",
    "namespace": "namespaces",
    "namespaces": "namespaces",
    "deployment": "deployments",
    "deployments": "deployments",
    "deployments.apps": "deployments",
    "service": "services",
    "svc": "services",
    "services": "services",
    "endpoint": "endpoints",
    "endpoints": "endpoints",
    "pvc": "persistentvolumeclaims",
    "persistentvolumeclaim": "persistentvolumeclaims",
    "persistentvolumeclaims": "persistentvolumeclaims",
    "pv": "persistentvolumes",
    "persistentvolume": "persistentvolumes",
    "persistentvolumes": "persistentvolumes",
    "configmap": "configmaps",
    "cm": "configmaps",
    "configmaps": "configmaps",
    "pod": "pods",
    "pods": "pods",
    "node": "nodes",
    "nodes": "nodes",
    "statefulset": "statefulsets",
    "statefulsets": "statefulsets",
    "daemonset": "daemonsets",
    "daemonsets": "daemonsets",
    "job": "jobs",
    "jobs": "jobs",
}


def resource_name(raw: str) -> str:
    return RESOURCE_ALIASES.get(raw, raw.split(".", 1)[0])


if verb == "get":
    raw_path = opt(opts, "--raw")
    if raw_path is not None:
        if raw_path == "/apis":
            print(
                json.dumps(
                    {
                        "groups": [
                            {"name": "leaderworkerset.x-k8s.io"},
                            {"name": "gateway.networking.k8s.io"},
                            {"name": "inference.networking.k8s.io"},
                            {"name": "llm-d.ai"},
                        ]
                    }
                )
            )
        elif str(raw_path).startswith("/api/v1/nodes/"):
            print("")
        else:
            print("{}")
        sys.exit(0)
    if len(pos) < 2:
        fail("error: You must specify the type of resource to get.")
    resource = resource_name(pos[1])
    name = pos[2] if len(pos) > 2 else None
    output = opt(opts, "-o", "--output")
    namespace = str(opt(opts, "-n", "--namespace") or "")
    selector = opt(opts, "-l", "--selector")
    all_namespaces = flag_true(opts, "--all-namespaces", "-A")
    ignore_missing = flag_true(opts, "--ignore-not-found")

    if resource == "namespaces":
        namespaces = state.setdefault("namespaces", {})
        if name:
            obj = namespaces.get(name)
            if obj is None:
                if ignore_missing:
                    sys.exit(0)
                fail(f'Error from server (NotFound): namespaces "{name}" not found')
            path = jsonpath_expr(output)
            if path is not None:
                if "status.phase" in path:
                    print(((obj.get("status") or {}).get("phase")) or "Active")
                elif "metadata.name" in path:
                    print(name)
                else:
                    print("")
            else:
                jsonpath_or_json(obj, output)
        else:
            items = list(namespaces.values())
            if output in ("json", "=json"):
                print(json.dumps({"apiVersion": "v1", "kind": "List", "items": items}))
            elif output in ("name", "=name"):
                for obj in items:
                    print("namespace/" + str((obj.get("metadata") or {}).get("name") or ""))
            else:
                for obj in items:
                    print(str((obj.get("metadata") or {}).get("name") or ""))
        sys.exit(0)

    if resource == "crds":
        crds = state.setdefault("crds", {})
        if name:
            crd = crds.get(name)
            if crd is None:
                fail(f"Error from server (NotFound): customresourcedefinitions.apiextensions.k8s.io/{name} not found")
            path = jsonpath_expr(output)
            if path is not None:
                if "Established" in path:
                    print("True" if crd_established(crd) else "False")
                elif "annotations." in path:
                    key = path.split("annotations.", 1)[1].split("}", 1)[0]
                    key = re.sub(r"\\(.)", r"\1", key)
                    print(str(((crd.get("metadata") or {}).get("annotations") or {}).get(key) or ""))
                elif ".served" in path:
                    match = re.search(r'name=="([^"]+)"', path)
                    wanted = match.group(1) if match else ""
                    served = ""
                    for entry in ((crd.get("spec") or {}).get("versions") or []):
                        if not wanted or entry.get("name") == wanted:
                            served = str(bool(entry.get("served"))).lower()
                            break
                    print(served)
                else:
                    print("")
            else:
                jsonpath_or_json(crd, output)
        else:
            items = list(crds.values())
            if output in ("json", "=json"):
                print(json.dumps({"apiVersion": "v1", "kind": "List", "items": items}))
            elif output in ("name", "=name"):
                for crd_name in sorted(crds):
                    print(f"customresourcedefinition.apiextensions.k8s.io/{crd_name}")
            else:
                for crd_name in sorted(crds):
                    print(crd_name)
        sys.exit(0)

    if resource == "persistentvolumeclaims":
        pvcs = state.setdefault("pvcs", {})
        namespace = namespace or "default"
        if name:
            obj = pvcs.get(f"{namespace}/{name}")
            if obj is None:
                if ignore_missing:
                    sys.exit(0)
                fail(f'Error from server (NotFound): persistentvolumeclaims "{name}" not found')
            path = jsonpath_expr(output)
            if path is not None:
                print(pvc_field(obj, path))
            else:
                jsonpath_or_json(obj, output)
        else:
            items = items_in(pvcs, namespace, selector, all_namespaces=all_namespaces)
            if output in ("json", "=json"):
                print(json.dumps({"apiVersion": "v1", "kind": "List", "items": items}))
            elif output in ("name", "=name"):
                for obj in items:
                    print("persistentvolumeclaim/" + str((obj.get("metadata") or {}).get("name") or ""))
            else:
                for obj in items:
                    print(str((obj.get("metadata") or {}).get("name") or ""))
        sys.exit(0)

    if resource == "persistentvolumes":
        pvs = state.setdefault("pvs", {})
        if name:
            obj = pvs.get(name)
            if obj is None:
                if ignore_missing:
                    sys.exit(0)
                fail(f'Error from server (NotFound): persistentvolumes "{name}" not found')
            path = jsonpath_expr(output)
            if path is not None:
                print(pv_field(obj, path))
            else:
                jsonpath_or_json(obj, output)
        else:
            items = list(pvs.values())
            if output in ("json", "=json"):
                print(json.dumps({"apiVersion": "v1", "kind": "List", "items": items}))
            else:
                for obj in items:
                    print("persistentvolume/" + str((obj.get("metadata") or {}).get("name") or ""))
        sys.exit(0)

    if resource == "configmaps":
        configmaps = state.setdefault("configmaps", {})
        namespace = namespace or "default"
        if name:
            obj = configmaps.get(f"{namespace}/{name}")
            if obj is None:
                if ignore_missing:
                    sys.exit(0)
                fail(f'Error from server (NotFound): configmaps "{name}" not found')
            path = jsonpath_expr(output)
            if path is not None:
                if ".data." in path:
                    key = path.split(".data.", 1)[1].split("}", 1)[0].strip("'\"")
                    print(str((obj.get("data") or {}).get(key) or ""))
                else:
                    print("")
            else:
                jsonpath_or_json(obj, output)
        else:
            items = items_in(configmaps, namespace, selector, all_namespaces=all_namespaces)
            if output in ("json", "=json"):
                print(json.dumps({"apiVersion": "v1", "kind": "List", "items": items}))
            else:
                for obj in items:
                    print(str((obj.get("metadata") or {}).get("name") or ""))
        sys.exit(0)

    if resource == "deployments":
        deployments = state.setdefault("deployments", {})
        namespace = namespace or "default"
        if name:
            obj = deployments.get(f"{namespace}/{name}")
            if obj is None:
                if ignore_missing:
                    sys.exit(0)
                fail(f'Error from server (NotFound): deployments.apps "{name}" not found')
            path = jsonpath_expr(output)
            if path is not None:
                spec = obj.get("spec") or {}
                status = obj.get("status") or {}
                labels = labels_of(obj)
                containers = ((spec.get("template") or {}).get("spec") or {}).get("containers") or [{}]
                if "readyReplicas" in path:
                    print(str(status.get("readyReplicas", 0)))
                elif "spec.replicas" in path:
                    print(str(spec.get("replicas", 1)))
                elif "containers[0].image" in path:
                    print(str(containers[0].get("image") or ""))
                elif "metadata.labels" in path and "version" in path:
                    print(str(labels.get("app.kubernetes.io/version") or ""))
                else:
                    print("")
            else:
                jsonpath_or_json(obj, output)
        else:
            items = items_in(deployments, namespace, selector, all_namespaces=all_namespaces)
            if output in ("json", "=json"):
                print(json.dumps({"apiVersion": "apps/v1", "kind": "List", "items": items}))
            elif output in ("name", "=name"):
                for obj in items:
                    print("deployment.apps/" + str((obj.get("metadata") or {}).get("name") or ""))
            else:
                path = jsonpath_expr(output)
                if path is not None and "range .items" in path:
                    for obj in items:
                        meta = obj.get("metadata") or {}
                        if "metadata.namespace" in path and "metadata.name" in path:
                            print(str(meta.get("namespace") or "") + chr(31) + str(meta.get("name") or ""))
                        elif "metadata.name" in path:
                            print(str(meta.get("name") or ""))
                elif path is not None:
                    print("")
                else:
                    for obj in items:
                        print(str((obj.get("metadata") or {}).get("name") or ""))
        sys.exit(0)

    if resource == "services":
        services = state.setdefault("services", {})
        namespace = namespace or "default"
        if name:
            obj = services.get(f"{namespace}/{name}")
            if obj is None:
                if ignore_missing:
                    sys.exit(0)
                fail(f'Error from server (NotFound): services "{name}" not found')
            path = jsonpath_expr(output)
            if path is not None:
                spec = obj.get("spec") or {}
                if "spec.ports" in path:
                    for port in spec.get("ports") or []:
                        print(f"{port.get('port')}:{port.get('nodePort')}")
                elif "externalTrafficPolicy" in path:
                    print(str(spec.get("externalTrafficPolicy") or ""))
                else:
                    print(str((obj.get("metadata") or {}).get("name") or ""))
            else:
                jsonpath_or_json(obj, output)
        else:
            items = items_in(services, namespace, selector, all_namespaces=all_namespaces)
            path = jsonpath_expr(output)
            if output in ("json", "=json"):
                print(json.dumps({"apiVersion": "v1", "kind": "List", "items": items}))
            elif path is not None:
                if "range .items" in path:
                    for obj in items:
                        meta = obj.get("metadata") or {}
                        if "metadata.namespace" in path and "metadata.name" in path:
                            print(str(meta.get("namespace") or "") + chr(31) + str(meta.get("name") or ""))
                        elif "metadata.name" in path:
                            print(str(meta.get("name") or ""))
                elif items:
                    meta = items[0].get("metadata") or {}
                    if '"/"' in path or ".metadata.namespace" in path:
                        print(str(meta.get("namespace") or "") + "/" + str(meta.get("name") or ""))
                    else:
                        print(str(meta.get("name") or ""))
            else:
                for obj in items:
                    print(str((obj.get("metadata") or {}).get("name") or ""))
        sys.exit(0)

    if resource == "endpoints":
        endpoints = state.setdefault("endpoints", {})
        namespace = namespace or "default"
        if name:
            obj = endpoints.get(f"{namespace}/{name}")
            if obj is None:
                if ignore_missing:
                    sys.exit(0)
                fail(f'Error from server (NotFound): endpoints "{name}" not found')
            path = jsonpath_expr(output)
            if path is not None and "nodeName" in path:
                for subset in obj.get("subsets") or []:
                    for address in subset.get("addresses") or []:
                        if address.get("nodeName"):
                            print(str(address["nodeName"]))
            else:
                jsonpath_or_json(obj, output)
        else:
            items = items_in(endpoints, namespace, selector, all_namespaces=all_namespaces)
            path = jsonpath_expr(output)
            if output in ("json", "=json"):
                print(json.dumps({"apiVersion": "v1", "kind": "List", "items": items}))
            elif path is not None and "range .items" in path:
                for obj in items:
                    meta = obj.get("metadata") or {}
                    has_address = any((subset.get("addresses") or []) for subset in (obj.get("subsets") or []))
                    print(
                        str(meta.get("namespace") or "")
                        + chr(31)
                        + str(meta.get("name") or "")
                        + chr(31)
                        + ("1" if has_address else "")
                    )
            else:
                for obj in items:
                    print(str((obj.get("metadata") or {}).get("name") or ""))
        sys.exit(0)

    if resource == "pods":
        if output in ("json", "=json"):
            print(json.dumps({"apiVersion": "v1", "kind": "List", "items": []}))
        else:
            print("")
        sys.exit(0)

    if resource == "nodes":
        if output in ("json", "=json"):
            print(json.dumps({"apiVersion": "v1", "kind": "List", "items": []}))
        else:
            print("")
        sys.exit(0)

    if output in ("json", "=json"):
        print(json.dumps({"apiVersion": "v1", "kind": "List", "items": []}))
    else:
        print("")
    sys.exit(0)

if verb == "wait":
    for token in pos[1:]:
        if str(token).startswith("crd/"):
            name = str(token)[4:]
            crd = (state.get("crds") or {}).get(name)
            if crd is None or not crd_established(crd):
                fail(f"error: timed out waiting for the condition on {token}")
    sys.exit(0)

if verb == "apply":
    files = []
    i = 0
    while i < len(args):
        item = args[i]
        if item in ("-f", "--filename"):
            if i + 1 < len(args):
                files.append(args[i + 1])
            i += 2
            continue
        if item.startswith("--filename="):
            files.append(item.split("=", 1)[1])
            i += 1
            continue
        if item.startswith("-f="):
            files.append(item.split("=", 1)[1])
            i += 1
            continue
        i += 1
    if not files:
        files = ["-"]
    url_map = json.loads(os.environ.get("URL_CRDS") or "{}")
    for file_name in files:
        if str(file_name) in url_map:
            for spec in url_map[str(file_name)]:
                ensure_crd(
                    spec["name"],
                    annotation=spec["annotation"],
                    version=spec["version"],
                    served=spec["served"],
                )
            continue
        if file_name == "-":
            text = sys.stdin.read()
        else:
            text = Path(file_name).read_text(encoding="utf-8")
        if not text.strip():
            continue
        for document in parse_documents(text):
            apply_document(document, opts)
    save()
    print("applied")
    sys.exit(0)

if verb == "patch":
    resource = resource_name(pos[1]) if len(pos) > 1 else ""
    name = pos[2] if len(pos) > 2 else ""
    namespace = str(opt(opts, "-n", "--namespace") or "default")
    raw_patch = opt(opts, "-p", "--patch") or "{}"
    try:
        body = json.loads(raw_patch)
    except ValueError:
        import yaml

        body = yaml.safe_load(raw_patch) or {}
    if not isinstance(body, dict):
        body = {}
    if resource == "configmaps":
        key = f"{namespace}/{name}"
        obj = (state.setdefault("configmaps", {})).get(key)
        if obj is None:
            obj = {
                "apiVersion": "v1",
                "kind": "ConfigMap",
                "metadata": {"name": name, "namespace": namespace},
                "data": {},
            }
        if isinstance(body.get("data"), dict):
            data = obj.setdefault("data", {})
            for key_name, value in body["data"].items():
                data[str(key_name)] = "" if value is None else (value if isinstance(value, str) else str(value))
        if isinstance(body.get("metadata"), dict):
            metadata = obj.setdefault("metadata", {})
            for key_name, value in body["metadata"].items():
                if key_name in {"labels", "annotations"} and isinstance(value, dict):
                    metadata.setdefault(key_name, {}).update(value)
                else:
                    metadata[key_name] = value
        state["configmaps"][key] = obj
        mutation(f"patch ConfigMap {namespace}/{name}")
    elif resource == "persistentvolumes":
        obj = (state.setdefault("pvs", {})).get(name)
        if obj is None:
            fail(f'Error from server (NotFound): persistentvolumes "{name}" not found')
        spec_patch = body.get("spec")
        if isinstance(spec_patch, dict):
            spec = obj.setdefault("spec", {})
            for key_name, value in spec_patch.items():
                if value is None:
                    spec.pop(key_name, None)
                else:
                    spec[key_name] = value
        mutation(f"patch PersistentVolume {name}")
    elif resource == "persistentvolumeclaims":
        key = f"{namespace}/{name}"
        obj = (state.setdefault("pvcs", {})).get(key)
        if obj is None:
            fail(f'Error from server (NotFound): persistentvolumeclaims "{name}" not found')
        spec_patch = body.get("spec")
        if isinstance(spec_patch, dict):
            obj.setdefault("spec", {}).update(spec_patch)
        mutation(f"patch PersistentVolumeClaim {namespace}/{name}")
    else:
        mutation(f"patch {resource} {name}")
    save()
    sys.exit(0)

if verb == "annotate":
    resource = resource_name(pos[1]) if len(pos) > 1 else ""
    name = pos[2] if len(pos) > 2 else ""
    namespace = str(opt(opts, "-n", "--namespace") or "default")
    if resource == "persistentvolumeclaims":
        key = f"{namespace}/{name}"
        obj = (state.setdefault("pvcs", {})).get(key)
        if obj is None:
            fail(f'Error from server (NotFound): persistentvolumeclaims "{name}" not found')
        annotations = obj.setdefault("metadata", {}).setdefault("annotations", {})
        for token in pos[3:]:
            if "=" in token:
                key_name, value = token.split("=", 1)
                annotations[key_name] = value
        mutation(f"annotate PersistentVolumeClaim {namespace}/{name}")
        save()
    sys.exit(0)

if verb == "delete":
    raw_resource = pos[1] if len(pos) > 1 else ""
    if "/" in raw_resource:
        kind, first_name = raw_resource.split("/", 1)
        names = [first_name]
    else:
        kind = raw_resource
        names = pos[2:]
    resource = resource_name(kind)
    namespace = str(opt(opts, "-n", "--namespace") or "default")
    all_namespaces = flag_true(opts, "--all-namespaces", "-A")
    if resource == "persistentvolumeclaims":
        pvcs = state.setdefault("pvcs", {})
        for key_name in list(pvcs):
            obj_ns, obj_name = key_name.split("/", 1)
            if not all_namespaces and obj_ns != namespace:
                continue
            if names and obj_name not in names:
                continue
            pvcs.pop(key_name, None)
            mutation(f"delete PersistentVolumeClaim {key_name}")
    elif resource == "persistentvolumes":
        pvs = state.setdefault("pvs", {})
        for pv_name in list(pvs):
            if names and pv_name not in names:
                continue
            pvs.pop(pv_name, None)
            mutation(f"delete PersistentVolume {pv_name}")
    else:
        mutation(f"delete {resource} {' '.join(str(item) for item in names)}")
    save()
    sys.exit(0)

if verb == "create":
    resource = resource_name(pos[1]) if len(pos) > 1 else ""
    if resource == "namespaces" and len(pos) > 2:
        name = pos[2]
        state.setdefault("namespaces", {})[name] = {
            "apiVersion": "v1",
            "kind": "Namespace",
            "metadata": {"name": name},
            "status": {"phase": "Active"},
        }
        mutation(f"create Namespace {name}")
        save()
        print(f"namespace/{name} created")
        sys.exit(0)
    if "-f" in args or any(item.startswith("--filename") for item in args):
        files = []
        i = 0
        while i < len(args):
            item = args[i]
            if item in ("-f", "--filename") and i + 1 < len(args):
                files.append(args[i + 1])
                i += 2
                continue
            i += 1
        for file_name in files or ["-"]:
            text = sys.stdin.read() if file_name == "-" else Path(file_name).read_text(encoding="utf-8")
            for document in parse_documents(text):
                apply_document(document, opts)
        save()
        sys.exit(0)
    sys.exit(0)

sys.exit(0)
"""

_ADMIN_CHAIN_HELM = r"""#!__PY__
import json
import os
import sys
from pathlib import Path

STATE_FILE = Path(os.environ["STATE_FILE"])
state = json.loads(STATE_FILE.read_text(encoding="utf-8"))
args = sys.argv[1:]
LOG = os.environ.get("HELM_LOG")
if LOG:
    with open(LOG, "a", encoding="utf-8") as handle:
        handle.write("helm " + " ".join(args) + "\n")


def save() -> None:
    STATE_FILE.write_text(json.dumps(state), encoding="utf-8")


def parse_args(items):
    value_flags = {
        "--namespace",
        "-n",
        "--version",
        "--values",
        "-f",
        "--timeout",
        "--labels",
        "--set",
        "--set-string",
        "--set-file",
        "--set-literal",
        "--max",
        "-o",
        "--output",
        "--repo",
        "--kubeconfig",
        "--kube-context",
        "--description",
        "--post-renderer",
    }
    pos = []
    opts = {}
    i = 0
    while i < len(items):
        item = items[i]
        if item in value_flags:
            if i + 1 < len(items):
                opts[item] = items[i + 1]
                i += 2
                continue
            opts[item] = ""
            i += 1
            continue
        if item.startswith("-") and "=" in item:
            key, value = item.split("=", 1)
            opts[key] = value
            i += 1
            continue
        if item.startswith("-"):
            opts[item] = True
            i += 1
            continue
        pos.append(item)
        i += 1
    return pos, opts


def opt(opts, *names, default=None):
    for name in names:
        if name in opts:
            return opts[name]
    return default


if not args:
    sys.exit(0)
command = args[0]
pos, opts = parse_args(args[1:])
releases = state.setdefault("helm", {})

if command == "list":
    values = []
    for release in releases.values():
        values.append(
            {
                "name": release.get("name"),
                "namespace": release.get("namespace"),
                "chart": release.get("chart"),
                "app_version": release.get("app_version"),
                "status": release.get("status", "deployed"),
            }
        )
    print(json.dumps(values))
    sys.exit(0)

if command in ("status", "history", "get"):
    name = pos[0] if pos else ""
    namespace = str(opt(opts, "--namespace", "-n") or "default")
    release = releases.get(f"{namespace}/{name}")
    if command == "status":
        if release is None:
            print("Error: release: not found", file=sys.stderr)
            sys.exit(1)
        status = str(release.get("status") or "deployed")
        print(f"NAME: {name}")
        print(f"STATUS: {status}")
        print(f"VERSION: {release.get('app_version') or ''}")
        sys.exit(0)
    if command == "history":
        print("REVISION\tSTATUS\n1\tdeployed")
        sys.exit(0)
    print(json.dumps(release or {}))
    sys.exit(0)

if command in ("upgrade", "install"):
    name = pos[0] if pos else ""
    chart = pos[1] if len(pos) > 1 else ""
    namespace = str(opt(opts, "--namespace", "-n") or "default")
    version = str(opt(opts, "--version") or "")
    releases[f"{namespace}/{name}"] = {
        "name": name,
        "namespace": namespace,
        "chart": chart,
        "app_version": version,
        "status": "deployed",
    }
    if name == "lws":
        deployments = state.setdefault("deployments", {})
        key = f"{namespace}/lws-controller-manager"
        deployment = deployments.get(key)
        if deployment is None:
            deployment = {
                "apiVersion": "apps/v1",
                "kind": "Deployment",
                "metadata": {
                    "name": "lws-controller-manager",
                    "namespace": namespace,
                    "labels": {"app.kubernetes.io/name": "lws"},
                },
                "spec": {"replicas": 1},
                "status": {"readyReplicas": 1},
            }
        deployment.setdefault("metadata", {}).setdefault("labels", {})["app.kubernetes.io/version"] = version
        deployment.setdefault("spec", {})["replicas"] = 1
        deployment.setdefault("status", {})["readyReplicas"] = 1
        deployments[key] = deployment
        services = state.setdefault("services", {})
        services.setdefault(
            f"{namespace}/webhook-service",
            {
                "apiVersion": "v1",
                "kind": "Service",
                "metadata": {"name": "webhook-service", "namespace": namespace},
            },
        )
        endpoints = state.setdefault("endpoints", {})
        endpoints.setdefault(
            f"{namespace}/webhook-service",
            {
                "apiVersion": "v1",
                "kind": "Endpoints",
                "metadata": {"name": "webhook-service", "namespace": namespace},
                "subsets": [{"addresses": [{"ip": "10.0.0.10"}]}],
            },
        )
    save()
    print(f"Release {name} has been upgraded.")
    sys.exit(0)

if command in ("uninstall", "rollback"):
    save()
    sys.exit(0)

sys.exit(0)
"""


def _admin_chain_plan():
    return _plan(
        gateway={"provider": "istio", "name": "lens-gateway"},
        accelerators=[],
        storage={
            "kind": "local-disk",
            "hostPath": "/data/models",
            "namespaceMode": "existing",
            "namespace": LENS_NAMESPACE,
            "capacity": "50Gi",
            "accessMode": "ReadWriteMany",
            "purposes": ["model-cache"],
            "readOnly": False,
            "volumeId": "storage-80b3b205",
            "adoptExisting": {
                "pvcName": "prism-storage-storage-c37cec8b",
                "pvName": "prism-storage-storage-c37cec8b",
                "ownerId": "storage-c37cec8b",
                "capacity": "50Gi",
                "accessMode": "ReadWriteMany",
            },
        },
        hfTokenSecret={
            "tokenSource": "existing-secret:hf-token",
            "secretName": "hf-token",
            "secretNamespace": LENS_NAMESPACE,
            "secretNamespaceMode": "existing",
        },
        modelCache={"enabled": False},
        stack={"lwsEnabled": True, "lwsVersion": "v1.1.0", "crdsEnabled": True, "imagePrepullEnabled": False},
        runtime={"inotifyEnabled": False},
    )


def _admin_chain_pool_namespaces():
    return [f"lens-deploy-{number:02d}" for number in range(1, 21)]


def _admin_chain_state(plan, *, pool_namespaces):
    from llm_d_lens.cluster import component_detection
    from llm_d_lens.cluster.gateway_crds import REQUIRED_CRDS, manifest_urls

    specs = {spec.key: spec for spec in component_detection.component_specs(plan, cluster_id=CLUSTER_ID)}
    gateway_versions = dict(specs["gateway.crds"].crd_versions)
    lws_versions = dict(specs["lws.crds"].crd_versions)
    old_gateway_crds = {
        "gateways.gateway.networking.k8s.io": "v1.6.0",
        "httproutes.gateway.networking.k8s.io": "v1.6.0",
        "inferencepools.inference.networking.k8s.io": "v1.5.0",
        "inferencemodelrewrites.llm-d.ai": "v1.0.0",
    }
    crds = {}
    for name, version in old_gateway_crds.items():
        if name.startswith("gateways") or name.startswith("httproutes"):
            annotation = "gateway.networking.k8s.io/bundle-version"
            served = "v1"
        elif name.startswith("inferencepools"):
            annotation = "inference.networking.k8s.io/bundle-version"
            served = "v1"
        else:
            annotation = "llm-d.ai/bundle-version"
            served = "v1alpha2"
        crds[name] = {
            "apiVersion": "apiextensions.k8s.io/v1",
            "kind": "CustomResourceDefinition",
            "metadata": {"name": name, "annotations": {annotation: version}},
            "spec": {"versions": [{"name": served, "served": True, "storage": True}]},
            "status": {"conditions": [{"type": "Established", "status": "True"}]},
        }
    namespaces = {"default": {"apiVersion": "v1", "kind": "Namespace", "metadata": {"name": "default"}}}
    for name in [plan.lens_namespace, "lws-system", *pool_namespaces]:
        namespaces[name] = {
            "apiVersion": "v1",
            "kind": "Namespace",
            "metadata": {"name": name},
            "status": {"phase": "Active"},
        }
    deployments = {
        "lws-system/lws-controller-manager": {
            "apiVersion": "apps/v1",
            "kind": "Deployment",
            "metadata": {
                "name": "lws-controller-manager",
                "namespace": "lws-system",
                "labels": {"app.kubernetes.io/name": "lws", "app.kubernetes.io/version": "v1.0.0"},
            },
            "spec": {"replicas": 1},
            "status": {"readyReplicas": 1},
        }
    }
    services = {
        "lws-system/webhook-service": {
            "apiVersion": "v1",
            "kind": "Service",
            "metadata": {"name": "webhook-service", "namespace": "lws-system"},
        }
    }
    endpoints = {
        "lws-system/webhook-service": {
            "apiVersion": "v1",
            "kind": "Endpoints",
            "metadata": {"name": "webhook-service", "namespace": "lws-system"},
            "subsets": [{"addresses": [{"ip": "10.0.0.10"}]}],
        }
    }
    old_owner = "storage-c37cec8b"
    pvc_name = "prism-storage-storage-c37cec8b"
    pvs = {
        pvc_name: {
            "apiVersion": "v1",
            "kind": "PersistentVolume",
            "metadata": {
                "name": pvc_name,
                "uid": "home-pv-uid",
                "labels": {"prism.ai/storage-volume-id": old_owner},
            },
            "spec": {
                "hostPath": {"path": "/data/models", "type": "DirectoryOrCreate"},
                "capacity": {"storage": "50Gi"},
                "accessModes": ["ReadWriteMany"],
                "persistentVolumeReclaimPolicy": "Retain",
                "storageClassName": "",
                "claimRef": {"namespace": plan.lens_namespace, "name": pvc_name, "uid": "home-pvc-uid"},
            },
            "status": {"phase": "Bound"},
        }
    }
    pvcs = {
        f"{plan.lens_namespace}/{pvc_name}": {
            "apiVersion": "v1",
            "kind": "PersistentVolumeClaim",
            "metadata": {
                "name": pvc_name,
                "namespace": plan.lens_namespace,
                "uid": "home-pvc-uid",
                "labels": {"prism.ai/storage-volume-id": old_owner},
            },
            "spec": {
                "accessModes": ["ReadWriteMany"],
                "resources": {"requests": {"storage": "50Gi"}},
                "storageClassName": "",
                "volumeName": pvc_name,
            },
            "status": {"phase": "Bound"},
        }
    }
    for pool_namespace in pool_namespaces:
        pv_name = f"{pvc_name}-mnt-{pool_namespace}"
        if pool_namespace == "lens-deploy-02":
            pvs[pv_name] = {
                "apiVersion": "v1",
                "kind": "PersistentVolume",
                "metadata": {
                    "name": pv_name,
                    "labels": {
                        "prism.ai/storage-volume-id": old_owner,
                        "prism.ai/storage-mount-namespace": pool_namespace,
                    },
                },
                "spec": {
                    "hostPath": {"path": "/data/models", "type": "DirectoryOrCreate"},
                    "capacity": {"storage": "50Gi"},
                    "accessModes": ["ReadWriteMany"],
                    "persistentVolumeReclaimPolicy": "Retain",
                    "storageClassName": "",
                    "claimRef": {
                        "namespace": pool_namespace,
                        "name": pvc_name,
                        "uid": "stale-uid-lens-deploy-02",
                    },
                },
                "status": {"phase": "Released"},
            }
            continue
        uid = f"uid-{pool_namespace}"
        pvs[pv_name] = {
            "apiVersion": "v1",
            "kind": "PersistentVolume",
            "metadata": {
                "name": pv_name,
                "uid": f"pv-{pool_namespace}",
                "labels": {
                    "prism.ai/storage-volume-id": old_owner,
                    "prism.ai/storage-mount-namespace": pool_namespace,
                },
            },
            "spec": {
                "hostPath": {"path": "/data/models", "type": "DirectoryOrCreate"},
                "capacity": {"storage": "50Gi"},
                "accessModes": ["ReadWriteMany"],
                "persistentVolumeReclaimPolicy": "Retain",
                "storageClassName": "",
                "claimRef": {"namespace": pool_namespace, "name": pvc_name, "uid": uid},
            },
            "status": {"phase": "Bound"},
        }
        pvcs[f"{pool_namespace}/{pvc_name}"] = {
            "apiVersion": "v1",
            "kind": "PersistentVolumeClaim",
            "metadata": {
                "name": pvc_name,
                "namespace": pool_namespace,
                "uid": uid,
                "labels": {
                    "prism.ai/storage-volume-id": old_owner,
                    "prism.ai/storage-mount-namespace": pool_namespace,
                },
            },
            "spec": {
                "accessModes": ["ReadWriteMany"],
                "resources": {"requests": {"storage": "50Gi"}},
                "storageClassName": "",
                "volumeName": pv_name,
            },
            "status": {"phase": "Bound"},
        }
    urls = manifest_urls()
    crd_specs = {
        "gateways.gateway.networking.k8s.io": ("gateway.networking.k8s.io/bundle-version", "v1"),
        "httproutes.gateway.networking.k8s.io": ("gateway.networking.k8s.io/bundle-version", "v1"),
        "inferencepools.inference.networking.k8s.io": ("inference.networking.k8s.io/bundle-version", "v1"),
        "inferencemodelrewrites.llm-d.ai": ("llm-d.ai/bundle-version", "v1alpha2"),
    }
    url_crds = {}
    for bundle, url in urls.items():
        entries = []
        for name in REQUIRED_CRDS[bundle]:
            annotation, served = crd_specs[name]
            entries.append(
                {
                    "name": name,
                    "version": gateway_versions[name],
                    "annotation": annotation,
                    "served": served,
                }
            )
        url_crds[url] = entries
    lws_crd_yaml = "\n---\n".join(
        "apiVersion: apiextensions.k8s.io/v1\n"
        "kind: CustomResourceDefinition\n"
        "metadata:\n"
        f"  name: {name}\n"
        "  annotations:\n"
        f'    leaderworkerset.x-k8s.io/bundle-version: "{version}"\n'
        "spec:\n"
        "  versions:\n"
        "  - name: v1\n"
        "    served: true\n"
        "    storage: true\n"
        for name, version in lws_versions.items()
    )
    state = {
        "namespaces": namespaces,
        "deployments": deployments,
        "services": services,
        "endpoints": endpoints,
        "crds": crds,
        "pvcs": pvcs,
        "pvs": pvs,
        "configmaps": {},
        "helm": {
            "lws-system/lws": {
                "name": "lws",
                "namespace": "lws-system",
                "chart": "lws",
                "app_version": "v1.0.0",
                "status": "deployed",
            }
        },
    }
    return state, url_crds, lws_crd_yaml


def _run_stateful_admin_chain(tmp_path, plan, state, url_crds, lws_crd_yaml):
    import json
    import sys

    scenario = tmp_path / "stateful-admin-chain"
    scenario.mkdir(parents=True)
    bindir = scenario / "bin"
    bindir.mkdir()
    state_file = scenario / "state.json"
    state_file.write_text(json.dumps(state), encoding="utf-8")
    kubectl_log = scenario / "kubectl.log"
    helm_log = scenario / "helm.log"
    mutation_log = scenario / "mutations.log"
    kubectl = bindir / "kubectl"
    kubectl.write_text(_ADMIN_CHAIN_KUBECTL.replace("__PY__", sys.executable), encoding="utf-8")
    kubectl.chmod(0o755)
    helm = bindir / "helm"
    helm.write_text(_ADMIN_CHAIN_HELM.replace("__PY__", sys.executable), encoding="utf-8")
    helm.chmod(0o755)
    generated = render_admin_operations_script(
        cluster_id=CLUSTER_ID,
        plan=plan,
        operations=_operations(plan),
        admin_operation_ids=(
            "gateway.crds",
            "stack.crds",
            "lws.crds",
            "lws.controller",
        ),
        completed_operation_ids=("lws.namespace",),
        resolver=lambda _source: ResolvedChartCRDs(
            yaml=lws_crd_yaml,
            digest="sha256:" + "a" * 64,
        ),
    )
    script = scenario / "admin.sh"
    script.write_text(generated.script, encoding="utf-8")
    script.chmod(0o755)
    env = {
        **os.environ,
        "PATH": f"{bindir}:{os.environ['PATH']}",
        "STATE_FILE": str(state_file),
        "KUBECTL_LOG": str(kubectl_log),
        "HELM_LOG": str(helm_log),
        "MUTATION_LOG": str(mutation_log),
        "URL_CRDS": json.dumps(url_crds),
    }
    result = subprocess.run(["bash", str(script)], env=env, capture_output=True, text=True, timeout=180)
    final_state = json.loads(state_file.read_text(encoding="utf-8"))
    return {
        "result": result,
        "script": generated.script,
        "state": final_state,
        "generated": generated,
        "kubectl_log": kubectl_log.read_text(encoding="utf-8") if kubectl_log.exists() else "",
        "helm_log": helm_log.read_text(encoding="utf-8") if helm_log.exists() else "",
        "mutation_log": mutation_log.read_text(encoding="utf-8") if mutation_log.exists() else "",
    }


def test_full_admin_chain_upgrades_lws_without_satellite_operations_in_real_bash(tmp_path, monkeypatch):
    from llm_d_lens.cluster import component_detection

    pool_namespaces = _admin_chain_pool_namespaces()
    monkeypatch.setattr(
        "llm_d_lens.deploy.namespace_pool.standard_pool_namespaces",
        lambda _cluster_id: list(pool_namespaces),
    )
    plan = _admin_chain_plan()
    state, url_crds, lws_crd_yaml = _admin_chain_state(plan, pool_namespaces=pool_namespaces)
    chain = _run_stateful_admin_chain(tmp_path, plan, state, url_crds, lws_crd_yaml)
    result = chain["result"]
    script = chain["script"]

    assert result.returncode == 0, result.stderr
    combined = result.stdout + result.stderr
    assert "Refusing to delete" not in combined
    assert "cannot be used" not in combined
    assert "ACCEPTED_STORAGE_VOLUME_IDS" not in script
    assert "storage.satellites" not in script

    helm_log = chain["helm_log"]
    guard_calls = [line for line in helm_log.splitlines() if line == "helm status lws --namespace lws-system"]
    assert guard_calls
    upgrade_lines = [line for line in helm_log.splitlines() if line.startswith("helm upgrade")]
    assert len(upgrade_lines) == 1
    upgrade = upgrade_lines[0]
    assert upgrade.startswith("helm upgrade --install lws ")
    assert "--namespace lws-system" in upgrade
    assert "--version v1.1.0" in upgrade
    assert "--skip-crds" in upgrade
    assert "--wait" in upgrade
    assert plan.lens_namespace not in helm_log

    final_state = chain["state"]
    assert (
        final_state["deployments"]["lws-system/lws-controller-manager"]["metadata"]["labels"][
            "app.kubernetes.io/version"
        ]
        == "v1.1.0"
    )
    assert final_state["helm"]["lws-system/lws"]["app_version"] == "v1.1.0"
    for name in (
        "leaderworkersets.leaderworkerset.x-k8s.io",
        "disaggregatedsets.disaggregatedset.x-k8s.io",
        "disaggregatedsetrolescalers.disaggregatedset.x-k8s.io",
    ):
        crd = final_state["crds"][name]
        conditions = crd["status"]["conditions"]
        assert any(item.get("type") == "Established" and item.get("status") == "True" for item in conditions)
    gateway_spec = next(
        spec for spec in component_detection.component_specs(plan, cluster_id=CLUSTER_ID) if spec.key == "gateway.crds"
    )
    for name, version in gateway_spec.crd_versions:
        crd = final_state["crds"][name]
        annotations = crd["metadata"].get("annotations") or {}
        assert version in annotations.values()

    # Legacy satellite PVC/PV resources are left untouched as baseline.
    pvc_name = "prism-storage-storage-c37cec8b"
    mutations = chain["mutation_log"]
    for verb_kind in (
        "apply PersistentVolume ",
        "apply PersistentVolumeClaim ",
        "patch PersistentVolume ",
        "delete PersistentVolume ",
        "delete PersistentVolumeClaim ",
    ):
        assert verb_kind not in mutations
    for namespace in pool_namespaces:
        pvc_key = f"{namespace}/{pvc_name}"
        if pvc_key in state["pvcs"]:
            pvc = final_state["pvcs"][pvc_key]
            assert pvc["metadata"]["labels"]["prism.ai/storage-volume-id"] == "storage-c37cec8b"
        else:
            assert pvc_key not in final_state["pvcs"]
        pv = final_state["pvs"][f"{pvc_name}-mnt-{namespace}"]
        assert pv["metadata"]["labels"]["prism.ai/storage-volume-id"] == "storage-c37cec8b"

    marker_name = chain["generated"].marker["name"]
    marker = final_state["configmaps"][f"default/{marker_name}"]
    data = marker["data"]
    assert data["status"] == "complete"
    assert "storage.satellites" not in data["operations"]
    assert "op.storage.satellites.state" not in data
    assert "component.storage-satellites-storage-80b3b205.state" not in data
    assert data["component.lws.state"] == "installed"
    assert data["component.lws.namespace"] == "lws-system"
    assert data["component.lws.version"] == "v1.1.0"
    assert data["component.lws.versionVerified"] == "true"
    assert data["component.lws.versionSource"] == "lens-apply"
    assert data["component.lws.crds.state"] == "installed"
    assert data["component.lws.crds.versionVerified"] == "true"
    assert data["component.gateway.crds.state"] == "installed"
    assert data["component.gateway.crds.versionVerified"] == "true"
    assert data[f"storage.{pvc_name}.sourceKind"] == "local-disk"
    assert data[f"storage.{pvc_name}.ownerId"] == "storage-c37cec8b"
    assert data[f"storage.{pvc_name}.hostPath"] == "/data/models"

    record = final_state["configmaps"][f"{plan.lens_namespace}/lens-admin-verification"]
    record_data = record["data"]
    assert record_data["status"] == "complete"
    assert "op.storage.satellites.state" not in record_data
    assert "component.storage-satellites-storage-80b3b205.state" not in record_data
    assert record_data["component.lws.state"] == "installed"
    assert record_data["component.lws.namespace"] == "lws-system"
    assert record_data["component.lws.versionVerified"] == "true"
    assert record_data["component.lws.versionSource"] == "lens-apply"


def test_full_admin_chain_tolerates_foreign_legacy_satellite_without_mutation(tmp_path, monkeypatch):
    pool_namespaces = _admin_chain_pool_namespaces()
    monkeypatch.setattr(
        "llm_d_lens.deploy.namespace_pool.standard_pool_namespaces",
        lambda _cluster_id: list(pool_namespaces),
    )
    plan = _admin_chain_plan()
    state, url_crds, lws_crd_yaml = _admin_chain_state(plan, pool_namespaces=pool_namespaces)
    pvc_name = "prism-storage-storage-c37cec8b"
    foreign = "storage-someone-else"
    state["pvcs"][f"lens-deploy-01/{pvc_name}"]["metadata"]["labels"]["prism.ai/storage-volume-id"] = foreign
    chain = _run_stateful_admin_chain(tmp_path, plan, state, url_crds, lws_crd_yaml)
    result = chain["result"]

    assert result.returncode == 0, result.stderr
    final_state = chain["state"]
    assert (
        final_state["pvcs"][f"lens-deploy-01/{pvc_name}"]["metadata"]["labels"]["prism.ai/storage-volume-id"] == foreign
    )
    assert (
        final_state["pvs"][f"{pvc_name}-mnt-lens-deploy-01"]["metadata"]["labels"]["prism.ai/storage-volume-id"]
        == "storage-c37cec8b"
    )
    assert "lens-deploy-01" not in chain["mutation_log"]
    for verb_kind in (
        "apply PersistentVolume ",
        "apply PersistentVolumeClaim ",
        "patch PersistentVolume ",
        "delete PersistentVolume ",
        "delete PersistentVolumeClaim ",
    ):
        assert verb_kind not in chain["mutation_log"]
    marker = final_state["configmaps"][f"default/{chain['generated'].marker['name']}"]
    assert marker["data"]["status"] == "complete"
    assert "op.storage.satellites.state" not in marker["data"]


def test_full_admin_chain_refuses_an_external_namespace_old_lws(tmp_path, monkeypatch):
    pool_namespaces = _admin_chain_pool_namespaces()
    monkeypatch.setattr(
        "llm_d_lens.deploy.namespace_pool.standard_pool_namespaces",
        lambda _cluster_id: list(pool_namespaces),
    )
    plan = _admin_chain_plan()
    state, url_crds, lws_crd_yaml = _admin_chain_state(plan, pool_namespaces=pool_namespaces)
    external = state["deployments"].pop("lws-system/lws-controller-manager")
    external["metadata"]["namespace"] = "other-ns"
    state["deployments"]["other-ns/lws-controller-manager"] = external
    chain = _run_stateful_admin_chain(tmp_path, plan, state, url_crds, lws_crd_yaml)
    result = chain["result"]

    assert result.returncode != 0
    assert "Component lws exists but cannot be used" in result.stderr
    assert "found 1.0.0 in other-ns, Lens requires 1.1.0" in result.stderr
    assert "helm upgrade" not in chain["helm_log"]
    marker = chain["state"]["configmaps"][f"default/{chain['generated'].marker['name']}"]
    assert marker["data"]["status"] == "failed"
    assert marker["data"]["op.lws.controller.state"] == "failed"


def test_full_admin_chain_refuses_legacy_lws_without_a_helm_release(tmp_path, monkeypatch):
    pool_namespaces = _admin_chain_pool_namespaces()
    monkeypatch.setattr(
        "llm_d_lens.deploy.namespace_pool.standard_pool_namespaces",
        lambda _cluster_id: list(pool_namespaces),
    )
    plan = _admin_chain_plan()
    state, url_crds, lws_crd_yaml = _admin_chain_state(plan, pool_namespaces=pool_namespaces)
    state["helm"] = {}
    chain = _run_stateful_admin_chain(tmp_path, plan, state, url_crds, lws_crd_yaml)
    result = chain["result"]

    assert result.returncode != 0
    assert (
        "Existing LWS controller was found in namespace lws-system without a Helm release named lws; "
        "Lens refuses to create a duplicate"
    ) in result.stderr
    assert "helm status lws --namespace lws-system" in chain["helm_log"]
    assert "helm upgrade" not in chain["helm_log"]
    marker = chain["state"]["configmaps"][f"default/{chain['generated'].marker['name']}"]
    assert marker["data"]["status"] == "failed"
    assert marker["data"]["op.lws.controller.state"] == "failed"
