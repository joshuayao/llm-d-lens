"""Tests for the cluster image pre-pull helper."""

import asyncio
import json
from unittest.mock import AsyncMock

import pytest

from llm_d_lens import versions
from llm_d_lens.cluster import images as images_module
from llm_d_lens.cluster.images import (
    IMAGE_PREPULL_TIMEOUT_SECONDS,
    image_prepull_progress_items,
    image_prepull_progress_message,
    image_prepull_status,
    prepull_images,
    prepull_timeout_seconds,
    render_image_puller_daemonset,
    start_image_prepull,
)
from llm_d_lens.hardware.resolver import resolve_by_accelerator_key
from llm_d_lens.infrastructure.process import CommandResult


def test_prepull_images_covers_router_and_selected_model_servers():
    images = prepull_images(["nvidia", "intel"])

    assert versions.router_epp_image() in images
    assert versions.router_pd_sidecar_image() in images
    assert versions.inference_payload_processor_image() in images
    assert resolve_by_accelerator_key("nvidia").deployment.runtime_image in images
    assert resolve_by_accelerator_key("xpu").deployment.runtime_image in images


def test_prepull_images_includes_the_selected_gateway_provider():
    version = versions.gateway_provider_version("istio")
    images = prepull_images([], provider="istio")

    assert f"docker.io/istio/pilot:{version}" in images
    assert f"docker.io/istio/proxyv2:{version}" in images


def test_prepull_images_uses_the_pinned_versions_and_deduplicates():
    images = prepull_images(["nvidia", "nvidia", "cuda"])

    assert images.count(resolve_by_accelerator_key("nvidia").deployment.runtime_image) == 1


def test_render_puller_daemonset_pulls_every_image_privileged():
    manifest = render_image_puller_daemonset(
        ["ghcr.io/llm-d/llm-d-cuda:v0.9.0", "ghcr.io/llm-d/llm-d-xpu:v0.9.0"],
        namespace="lens-images",
        name="lens-image-puller",
        image="busybox:1.36",
    )

    # One container per image, each with its own readiness probe.
    assert manifest.count("crictl pull") == 2
    assert "name: pull-0" in manifest
    assert "name: pull-1" in manifest
    assert "lens-image-pull-done-0" in manifest
    assert "lens-image-pull-done-1" in manifest
    assert "privileged: true" in manifest
    assert "hostPID: true" in manifest

    import yaml

    parsed = yaml.safe_load(manifest)
    tolerations = parsed["spec"]["template"]["spec"]["tolerations"]
    assert tolerations == [{"operator": "Exists", "effect": "NoSchedule"}]


def test_prepull_images_uses_custom_vllm_image_instead_of_profile_defaults():
    custom = "registry.internal:5000/org/vllm:v0.8.5"
    images = prepull_images(["nvidia", "intel"], provider="istio", vllm_image=custom)

    assert versions.router_epp_image() in images
    assert versions.router_pd_sidecar_image() in images
    assert versions.inference_payload_processor_image() in images
    assert f"docker.io/istio/pilot:{versions.gateway_provider_version('istio')}" in images
    assert custom in images
    nvidia_default = resolve_by_accelerator_key("nvidia").deployment.runtime_image
    xpu_default = resolve_by_accelerator_key("xpu").deployment.runtime_image
    assert nvidia_default not in images
    assert xpu_default not in images

    # Blank vllm_image falls back to hardware profile defaults.
    fallback = prepull_images(["nvidia"], vllm_image="   ")
    assert nvidia_default in fallback

    with pytest.raises(ValueError):
        prepull_images(["nvidia"], vllm_image="untagged/repo")


def test_render_puller_daemonset_rejects_unsafe_image_refs_and_accepts_ports_and_digests():
    digest_ref = "registry.internal:5000/org/vllm:v0.8.5@" + "sha256:" + ("a" * 64)
    manifest = render_image_puller_daemonset(
        [digest_ref],
        namespace="lens-images",
        name="lens-image-puller",
        image="busybox:1.36",
    )
    assert digest_ref in manifest

    for bad_image in ("-privileged", "vllm:v1; id", "untagged/repo", "   "):
        with pytest.raises(ValueError):
            render_image_puller_daemonset(
                [bad_image],
                namespace="lens-images",
                name="lens-image-puller",
                image="busybox:1.36",
            )


def test_start_image_prepull_and_status_use_cluster_and_plan_vllm_image(monkeypatch):
    from types import SimpleNamespace

    from llm_d_lens.cluster import guard, registry
    from llm_d_lens.cluster.plan import normalize_plan

    applied: list[str] = []

    class FakeRunner:
        async def run(self, argv, *, input=None, timeout=None, **_kwargs):  # noqa: A002
            if argv[:2] == ["kubectl", "apply"] and input:
                applied.append(input)
                return CommandResult(tuple(argv), 0, "", "")
            if argv[:3] == ["kubectl", "get", "daemonset"]:
                return CommandResult(tuple(argv), 0, json.dumps({"status": {"desiredNumberScheduled": 1}}), "")
            if argv[:3] == ["kubectl", "get", "pods"]:
                return CommandResult(tuple(argv), 0, json.dumps({"items": []}), "")
            return CommandResult(tuple(argv), 1, "", "")

    cluster_id = "cid-prepull-custom"
    custom = "registry.internal:5000/org/vllm:v0.8.5"
    monkeypatch.setattr(images_module, "scoped_runner", lambda _cid: FakeRunner())
    monkeypatch.setattr(
        registry,
        "get_cluster",
        lambda cid: SimpleNamespace(id=cid, vllm_image=custom, gateway_provider="istio"),
    )
    images_module._LAST_IMAGES.pop(cluster_id, None)

    result = asyncio.run(start_image_prepull(cluster_id, ["nvidia"], provider="istio"))
    assert any(custom in payload for payload in applied)
    assert any(item["name"] == custom for item in result["images"])

    # Simulate process restart / admin script handoff where _LAST_IMAGES is empty.
    images_module._LAST_IMAGES.pop(cluster_id, None)
    plan = normalize_plan(
        {
            "gateway": {"provider": "istio", "namespace": "lens-gateway", "name": "lens-gateway"},
            "accelerators": [{"vendor": "nvidia", "mode": "plugin", "profile": "nvidia"}],
            "storage": {"kind": "none"},
            "hfTokenSecret": {"tokenSource": "existing-secret:hf", "secretNamespace": "lens-gateway"},
            "modelCache": {"enabled": False},
            "stack": {"imagePrepullEnabled": True, "vllmImage": custom},
            "runtime": {"inotifyEnabled": False},
            "spec": {"replicas": 1},
        },
        cluster_id=cluster_id,
    )
    monkeypatch.setattr(guard, "load_plan", lambda _cid: SimpleNamespace(plan=plan))
    status = asyncio.run(image_prepull_status(cluster_id))
    names = [item["name"] for item in status["images"]]
    assert custom in names
    assert resolve_by_accelerator_key("nvidia").deployment.runtime_image not in names


def test_image_prepull_timeout_defaults_and_env_override(monkeypatch):
    monkeypatch.delenv("LENS_IMAGE_PREPULL_TIMEOUT_SECONDS", raising=False)
    assert prepull_timeout_seconds() == IMAGE_PREPULL_TIMEOUT_SECONDS

    monkeypatch.setenv("LENS_IMAGE_PREPULL_TIMEOUT_SECONDS", "600")
    assert prepull_timeout_seconds() == 600

    # A blank, malformed or non-positive override keeps the safer default.
    for raw in ("", "   ", "soon", "0", "-30"):
        monkeypatch.setenv("LENS_IMAGE_PREPULL_TIMEOUT_SECONDS", raw)
        assert prepull_timeout_seconds() == IMAGE_PREPULL_TIMEOUT_SECONDS


def test_image_prepull_progress_message_stays_short_and_counts_ready_images():
    status = {
        "state": "pulling",
        "images": [
            {"name": "ghcr.io/llm-d/router:v1", "state": "ready"},
            {"name": "vllm/vllm-openai:v0.30.0", "state": "pulling"},
            {"name": "docker.io/istio/pilot:1.29.10", "state": "ready"},
        ],
    }
    message = image_prepull_progress_message(status)
    assert message == "Pulling images · 2 of 3 ready"
    assert "vllm" not in message
    assert "waiting" not in message

    status["images"][1]["state"] = "ready"
    assert image_prepull_progress_message(status) == "Pulling images · 3 of 3 ready"

    assert image_prepull_progress_message({"state": "idle", "images": []}) == (
        "Pulling images · waiting for the puller DaemonSet"
    )


def test_image_prepull_progress_items_map_each_image_state():
    status = {
        "state": "pulling",
        "desired": 2,
        "images": [
            {"name": "ghcr.io/llm-d/router:v1", "ready": 2, "desired": 2, "state": "ready"},
            {"name": "vllm/vllm-openai:v0.30.0", "ready": 1, "desired": 2, "state": "pulling"},
            {
                "name": "docker.io/istio/pilot:1.29.10",
                "ready": 0,
                "desired": 2,
                "state": "pulling",
                "message": "ContainerCreating",
            },
            {"name": "registry.internal:5000/org/vllm:v0.8.5", "ready": 0, "desired": 2, "state": "failed"},
        ],
    }

    assert image_prepull_progress_items(status) == [
        {"label": "llm-d/router:v1", "state": "ready"},
        {"label": "vllm/vllm-openai:v0.30.0", "state": "pulling"},
        {"label": "istio/pilot:1.29.10", "state": "waiting"},
        {"label": "org/vllm:v0.8.5", "state": "failed"},
    ]


def test_image_prepull_progress_items_keep_repository_and_short_digest():
    ref = "ghcr.io/llm-d/llm-d-cuda@sha256:" + "a" * 64
    items = image_prepull_progress_items({"images": [{"name": ref, "ready": 0, "desired": 1, "state": "pulling"}]})

    label = items[0]["label"]
    assert "llm-d/llm-d-cuda" in label
    assert "sha256:aaaaaaaaaaaa" in label
    assert "a" * 13 not in label
    assert len(label) <= images_module._IMAGE_LABEL_MAX_LENGTH

    long_ref = "registry.example.com/very/long/path/to/model@sha256:" + "b" * 64
    long_label = image_prepull_progress_items(
        {"images": [{"name": long_ref, "ready": 0, "desired": 1, "state": "pulling"}]}
    )[0]["label"]
    assert "model@sha256:bbbbbbbbbbbb" in long_label
    assert len(long_label) <= images_module._IMAGE_LABEL_MAX_LENGTH


def test_image_prepull_progress_items_disambiguate_colliding_labels():
    status = {
        "images": [
            {"name": "ghcr.io/org/model:v1", "ready": 0, "desired": 1, "state": "pulling"},
            {"name": "docker.io/org/model:v1", "ready": 0, "desired": 1, "state": "pulling"},
        ]
    }

    labels = [item["label"] for item in image_prepull_progress_items(status)]
    assert len(set(labels)) == 2
    assert "ghcr.io/org/model:v1" in labels
    assert "docker.io/org/model:v1" in labels


def test_image_prepull_progress_items_carry_a_bounded_failure_message():
    long_message = "ImagePullBackOff " + "x" * 300
    failed = image_prepull_progress_items(
        {
            "images": [
                {
                    "name": "vllm/vllm-openai:v0.30.0",
                    "ready": 0,
                    "desired": 1,
                    "state": "failed",
                    "message": long_message,
                }
            ]
        }
    )[0]
    assert failed["state"] == "failed"
    assert failed["message"] == long_message[:160]
    assert len(failed["message"]) == 160

    ready = image_prepull_progress_items(
        {"images": [{"name": "ghcr.io/org/ready:v1", "ready": 1, "desired": 1, "state": "ready", "message": "ignored"}]}
    )[0]
    assert "message" not in ready


def test_image_prepull_progress_items_shorten_long_references_but_keep_the_tag():
    long_ref = "registry.example.com/some/deeply/nested/repository/vllm-openai:v0.30.0"
    items = image_prepull_progress_items({"images": [{"name": long_ref, "ready": 0, "desired": 1, "state": "pulling"}]})

    label = items[0]["label"]
    assert len(label) <= images_module._IMAGE_LABEL_MAX_LENGTH
    assert "vllm-openai:v0.30.0" in label
    assert "registry.example.com" not in label


def test_render_puller_readiness_probe_reports_the_pending_image_safely():
    import shlex

    import yaml

    image = "registry.internal:5000/org/vllm:v0.8.5"
    manifest = render_image_puller_daemonset(
        [image],
        namespace="lens-images",
        name="lens-image-puller",
        image="busybox:1.36",
    )

    parsed = yaml.safe_load(manifest)
    probe = parsed["spec"]["template"]["spec"]["containers"][0]["readinessProbe"]["exec"]["command"]
    assert probe[:2] == ["sh", "-c"]
    command = probe[2]
    message = f"image not pulled yet: {image}"
    # The probe prints an actionable line and fails while the marker is absent.
    assert command == f"test -f /tmp/lens-image-pull-done-0 || {{ echo {shlex.quote(message)}; exit 1; }}"
    assert message in command


def _prepull_wait(timeout_seconds: int = 1):
    from types import SimpleNamespace

    from llm_d_lens.cluster.operations import OperationWait

    operation = SimpleNamespace(id="images.prepull")
    wait = OperationWait(kind="rollout", target="lens-image-puller", timeout_seconds=timeout_seconds)
    return operation, wait


def test_image_prepull_wait_publishes_before_the_first_slice(monkeypatch):
    from llm_d_lens.cluster import execution as execution_module

    events: list[str] = []

    async def fake_status(_cluster_id, *, runner=None):
        events.append("status")
        return {"state": "pulling", "images": [{"name": "model", "state": "pulling"}]}

    async def fake_wait(*_args, **_kwargs):
        events.append("wait")
        return CommandResult(("kubectl",), 0, "", "")

    monkeypatch.setattr(images_module, "image_prepull_status", fake_status)
    monkeypatch.setattr(execution_module, "_run_wait_command", fake_wait)
    operation, wait = _prepull_wait()

    asyncio.run(execution_module._wait_for_image_prepull("c1", operation, wait, runner=None, on_progress=None))

    assert events[:2] == ["status", "wait"]


def test_image_prepull_wait_empty_images_has_a_clean_timeout_message(monkeypatch):
    from llm_d_lens.cluster import execution as execution_module

    async def fake_status(_cluster_id, *, runner=None):
        return {"state": "pulling", "images": []}

    async def fake_wait(*_args, **_kwargs):
        return CommandResult(("kubectl",), 1, "", "")

    ticks = iter([0.0, 0.0, 2.0])

    monkeypatch.setattr(images_module, "image_prepull_status", fake_status)
    monkeypatch.setattr(execution_module, "_run_wait_command", fake_wait)
    from types import SimpleNamespace

    monkeypatch.setattr(execution_module, "time", SimpleNamespace(monotonic=lambda: next(ticks)))
    monkeypatch.setattr(execution_module.asyncio, "sleep", AsyncMock())
    operation, wait = _prepull_wait()

    with pytest.raises(execution_module.OperationWaitFailedError) as failed:
        asyncio.run(execution_module._wait_for_image_prepull("c1", operation, wait, runner=None, on_progress=None))

    assert "Image pre-pull DaemonSet did not become ready" in str(failed.value)
    assert "Retry; images already pulled are cached." in str(failed.value)


def test_image_prepull_wait_includes_the_failed_image_message(monkeypatch):
    from llm_d_lens.cluster import execution as execution_module

    async def fake_status(_cluster_id, *, runner=None):
        return {
            "state": "failed",
            "images": [{"name": "vllm", "state": "failed", "message": "ImagePullBackOff"}],
        }

    async def fake_wait(*_args, **_kwargs):
        raise AssertionError("a failed status must not wait")

    monkeypatch.setattr(images_module, "image_prepull_status", fake_status)
    monkeypatch.setattr(execution_module, "_run_wait_command", fake_wait)
    operation, wait = _prepull_wait()

    with pytest.raises(execution_module.OperationWaitFailedError) as failed:
        asyncio.run(execution_module._wait_for_image_prepull("c1", operation, wait, runner=None, on_progress=None))

    assert "pull failed for: vllm: ImagePullBackOff" in str(failed.value)
