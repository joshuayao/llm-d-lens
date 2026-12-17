"""Tests for the cache-backed serving Pod Hugging Face environment."""

import pytest

from llm_d_lens.deploy.providers.model_cache_environment import (
    model_cache_environment,
    patch_precise_tokenizer,
    tokenizer_binding_from_pod,
)


def test_auto_cache_points_hf_home_at_the_mount_and_goes_offline():
    assert model_cache_environment("auto-cache") == {
        "HF_HOME": "/model-cache",
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
    }


def test_shared_path_without_a_mount_cannot_download():
    assert model_cache_environment("shared-path") == {
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
    }


def test_any_cache_mounted_source_goes_offline_without_hf_home():
    # shared-path and ad-hoc mountPath providers serve the mounted directory as a
    # local path, so only the offline flags apply.
    assert model_cache_environment("shared-path", cache_mounted=True) == {
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
    }
    assert model_cache_environment("huggingface", cache_mounted=True) == {
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
    }


def test_huggingface_source_cannot_download():
    assert model_cache_environment("huggingface") == {
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
    }


def test_legacy_online_override_cannot_enable_downloads():
    assert model_cache_environment("auto-cache", offline=False) == {
        "HF_HOME": "/model-cache",
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
    }


def test_custom_mount_path_is_honored():
    assert model_cache_environment("auto-cache", mount_path="/data/hf")["HF_HOME"] == "/data/hf"


def _modelserver_pod(*, command=None, args=None):
    container = {
        "name": "modelserver",
        "args": args if args is not None else ["Qwen/Qwen3-30B-A3B", "--port=8000"],
    }
    if command is not None:
        container["command"] = command
    return {"containers": [container]}


def test_tokenizer_binding_extracts_allowlisted_render_arguments():
    args = [
        "Qwen/Qwen3-30B-A3B",
        "--port",
        "8000",
        "--tensor-parallel-size=4",
        "--enable-auto-tool-choice",
        "--tool-call-parser=qwen3_coder",
        "--tool-parser-plugin",
        "/plugins/tool_parser.py",
        "--reasoning-parser",
        "deepseek_r1",
        "--chat-template=/templates/chat.jinja",
        "--max-model-len",
        "32768",
        "--revision=abc123",
        "--tokenizer",
        "some/tokenizer",
        "--tokenizer-revision",
        "def456",
        "--tokenizer-mode=auto",
        "--trust-remote-code",
        "--gpu-memory-utilization=0.9",
    ]
    binding = tokenizer_binding_from_pod(_modelserver_pod(args=args), model="Qwen/Qwen3-30B-A3B")
    assert binding is not None
    assert binding["render_arguments"] == [
        "--enable-auto-tool-choice",
        "--tool-call-parser=qwen3_coder",
        "--tool-parser-plugin",
        "/plugins/tool_parser.py",
        "--reasoning-parser",
        "deepseek_r1",
        "--chat-template=/templates/chat.jinja",
        "--max-model-len",
        "32768",
        "--revision=abc123",
        "--tokenizer",
        "some/tokenizer",
        "--tokenizer-revision",
        "def456",
        "--tokenizer-mode=auto",
        "--trust-remote-code",
    ]
    assert "--port" not in binding["render_arguments"]
    assert "8000" not in binding["render_arguments"]
    assert "--tensor-parallel-size=4" not in binding["render_arguments"]
    assert "--gpu-memory-utilization=0.9" not in binding["render_arguments"]


def test_tokenizer_binding_reads_render_arguments_from_vllm_serve_command():
    pod = _modelserver_pod(
        command=["vllm", "serve"],
        args=["Qwen/Qwen3-30B-A3B", "--port=8000", "--tool-call-parser=qwen3_coder", "--revision", "abc"],
    )

    binding = tokenizer_binding_from_pod(pod, model="Qwen/Qwen3-30B-A3B")

    assert binding["render_arguments"] == ["--tool-call-parser=qwen3_coder", "--revision", "abc"]


@pytest.mark.parametrize(
    ("args", "expected"),
    [
        (["--enable-auto-tool-choice"], ["--enable-auto-tool-choice"]),
        (["--enable-auto-tool-choice", "true"], ["--enable-auto-tool-choice", "true"]),
        (["--enable-auto-tool-choice=false"], ["--enable-auto-tool-choice=false"]),
        (["--no-enable-auto-tool-choice"], ["--no-enable-auto-tool-choice"]),
        (["--trust-remote-code", "false"], ["--trust-remote-code", "false"]),
        (["--no-trust-remote-code"], ["--no-trust-remote-code"]),
    ],
)
def test_tokenizer_binding_preserves_boolean_render_options(args, expected):
    binding = tokenizer_binding_from_pod(_modelserver_pod(args=args), model="Qwen/Qwen3-30B-A3B")

    assert binding["render_arguments"] == expected


def test_tokenizer_binding_extracts_render_arguments_from_shell_invocation():
    pod = _modelserver_pod(
        command=["/bin/bash", "-c"],
        args=[
            "vllm serve Qwen/Qwen3-30B-A3B --port 8000 \\\n"
            "  --tool-call-parser qwen3_coder \\\n"
            "  --max-model-len=32768 \\\n"
            "  --no-enable-auto-tool-choice"
        ],
    )

    binding = tokenizer_binding_from_pod(pod, model="Qwen/Qwen3-30B-A3B")

    assert binding["render_arguments"] == [
        "--tool-call-parser",
        "qwen3_coder",
        "--max-model-len=32768",
        "--no-enable-auto-tool-choice",
    ]


def test_patch_precise_tokenizer_replaces_guide_defaults_and_keeps_tokenizer_flags():
    binding = tokenizer_binding_from_pod(
        _modelserver_pod(
            args=[
                "Qwen/Qwen3-30B-A3B",
                "--enable-auto-tool-choice",
                "--tool-call-parser=qwen3_coder",
                "--max-model-len",
                "32768",
                "--revision=model-revision",
                "--tensor-parallel-size=4",
            ]
        ),
        model="Qwen/Qwen3-30B-A3B",
    )
    documents = [
        {
            "kind": "Deployment",
            "metadata": {"name": "tokenizer"},
            "spec": {
                "template": {
                    "spec": {
                        "containers": [
                            {
                                "name": "tokenizer",
                                "command": ["vllm", "launch", "render"],
                                "args": [
                                    "Qwen/Qwen3-32B",
                                    "--port=8000",
                                    "--tool-call-parser=guide_default",
                                    "--max-model-len",
                                    "4096",
                                    "--revision=guide-revision",
                                    "--tokenizer-mode=guide-mode",
                                    "--disable-log-requests",
                                ],
                            }
                        ]
                    }
                }
            },
        }
    ]

    assert patch_precise_tokenizer(documents, binding) == 1

    args = documents[0]["spec"]["template"]["spec"]["containers"][0]["args"]
    assert args[0] == "Qwen/Qwen3-30B-A3B"
    assert "--port=8000" in args
    assert "--disable-log-requests" in args
    assert "--enable-auto-tool-choice" in args
    assert "--tool-call-parser=qwen3_coder" in args
    assert args[args.index("--max-model-len") + 1] == "32768"
    assert "--revision=model-revision" in args
    assert "guide_default" not in " ".join(args)
    assert "--max-model-len=4096" not in args
    assert "--revision=guide-revision" not in args
    assert "--tokenizer-mode=guide-mode" not in args
    assert "--tensor-parallel-size=4" not in args
