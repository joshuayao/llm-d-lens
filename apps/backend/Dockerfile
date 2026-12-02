FROM python:3.12-slim

WORKDIR /app

ARG PIP_INDEX_URL
ARG PIP_EXTRA_INDEX_URL
ARG NVIDIA_PIP_INDEX_URL

COPY pyproject.toml ./
COPY src ./src
RUN --mount=type=secret,id=pip_index_url \
    --mount=type=secret,id=pip_extra_index_url \
    --mount=type=secret,id=nvidia_pip_index_url \
    set -eu; \
    if [ -s /run/secrets/pip_index_url ]; then \
        PIP_INDEX_URL="$(tr -d '\r\n' < /run/secrets/pip_index_url)"; \
        export PIP_INDEX_URL; \
    elif [ -n "${PIP_INDEX_URL:-}" ] && printf '%s' "${PIP_INDEX_URL}" | grep -Eq '://[^/@]*@'; then \
        echo "ERROR: PIP_INDEX_URL build-arg must not contain URL credentials; use BuildKit secret 'pip_index_url'." >&2; \
        exit 1; \
    fi; \
    if [ -z "${PIP_INDEX_URL:-}" ]; then unset PIP_INDEX_URL; fi; \
    if [ -s /run/secrets/pip_extra_index_url ]; then \
        PIP_EXTRA_INDEX_URL="$(tr -d '\r\n' < /run/secrets/pip_extra_index_url)"; \
        export PIP_EXTRA_INDEX_URL; \
    elif [ -n "${PIP_EXTRA_INDEX_URL:-}" ] && printf '%s' "${PIP_EXTRA_INDEX_URL}" | grep -Eq '://[^/@]*@'; then \
        echo "ERROR: PIP_EXTRA_INDEX_URL build-arg must not contain URL credentials; use BuildKit secret 'pip_extra_index_url'." >&2; \
        exit 1; \
    fi; \
    if [ -z "${PIP_EXTRA_INDEX_URL:-}" ]; then unset PIP_EXTRA_INDEX_URL; fi; \
    if [ -s /run/secrets/nvidia_pip_index_url ]; then \
        NVIDIA_PIP_INDEX_URL="$(tr -d '\r\n' < /run/secrets/nvidia_pip_index_url)"; \
        export NVIDIA_PIP_INDEX_URL; \
    elif [ -n "${NVIDIA_PIP_INDEX_URL:-}" ] && printf '%s' "${NVIDIA_PIP_INDEX_URL}" | grep -Eq '://[^/@]*@'; then \
        echo "ERROR: NVIDIA_PIP_INDEX_URL build-arg must not contain URL credentials; use BuildKit secret 'nvidia_pip_index_url'." >&2; \
        exit 1; \
    fi; \
    if [ -z "${NVIDIA_PIP_INDEX_URL:-}" ]; then unset NVIDIA_PIP_INDEX_URL; fi; \
    python -m pip install --no-cache-dir --retries 10 --timeout 120 --upgrade pip; \
    wheel_dir="$(mktemp -d /tmp/nvidia-wheels.XXXXXX)"; \
    trap 'rm -rf "${wheel_dir}"' EXIT; \
    aisimulate_req="$(python -c 'import pathlib, re, sys, tomllib; deps = tomllib.loads(pathlib.Path("pyproject.toml").read_text(encoding="utf-8")).get("project", {}).get("dependencies", []); m = [d.strip() for d in deps if isinstance(d, str) and re.match(r"^\s*aisimulate(?=$|[\s\[<>=!~;@])", d, re.IGNORECASE)]; sys.exit(f"Expected <=1 aisimulate dep, got {len(m)}") if len(m) > 1 else None; req = m[0] if m else ""; sys.exit("Invalid aisimulate dep") if req.startswith("-") or any(c in req for c in ("\n", "\r", "\0")) else print(req)')"; \
    if [ -n "${aisimulate_req}" ]; then \
        nvidia_index="${NVIDIA_PIP_INDEX_URL:-https://pypi.nvidia.com}"; \
        ( \
            unset PIP_EXTRA_INDEX_URL; \
            export PIP_INDEX_URL="${nvidia_index}"; \
            exec python -m pip download \
                --no-cache-dir \
                --retries 10 \
                --timeout 120 \
                --no-deps \
                --only-binary=aisimulate \
                --dest "${wheel_dir}" \
                -- "${aisimulate_req}"; \
        ); \
        python -m pip install --no-cache-dir --retries 10 --timeout 120 \
            --find-links "${wheel_dir}" --only-binary=aisimulate ".[embedded-db,ldap]"; \
    else \
        python -m pip install --no-cache-dir --retries 10 --timeout 120 ".[embedded-db,ldap]"; \
    fi; \
    python -m pip check

ENV LENS_DATA_DIR=/var/lib/lens
ENV LENS_CACHE_DIR=/var/cache/lens
ENV LENS_LOG_DIR=/var/log/lens
VOLUME ["/var/lib/lens", "/var/cache/lens", "/var/log/lens"]
EXPOSE 8081

CMD ["python", "-m", "uvicorn", "llm_d_lens.api:app", "--host", "0.0.0.0", "--port", "8081", "--timeout-keep-alive", "120"]