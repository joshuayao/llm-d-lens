# Global build image override (shared across frontend stages).
ARG NODE_IMAGE=node:22-alpine

# ------------------------------------------------------------------------------
# Stage 1: frontend-deps — Node 22 workspace dependencies (cached on manifests)
# ------------------------------------------------------------------------------
FROM ${NODE_IMAGE} AS frontend-deps

WORKDIR /app

COPY package.json package-lock.json ./
COPY docs/site/package.json ./docs/site/package.json
COPY apps/frontend/package.json ./apps/frontend/package.json
COPY packages/shared/package.json ./packages/shared/package.json

RUN npm ci --ignore-scripts \
    && sha256sum /app/package-lock.json > /opt/lens-frontend-deps.sha256

# ------------------------------------------------------------------------------
# Stage 2: frontend-build — Production SPA bundle for the prod image
# ------------------------------------------------------------------------------
FROM frontend-deps AS frontend-build

WORKDIR /app

COPY tsconfig.base.json ./
COPY packages/shared ./packages/shared
COPY apps/frontend ./apps/frontend
COPY apps/backend/src/llm_d_lens/configuration/optimization_catalog.json ./apps/backend/src/llm_d_lens/configuration/optimization_catalog.json

RUN npm run build

# ------------------------------------------------------------------------------
# Stage 3: frontend-dev — Live-mounted Vite HMR dev server (non-root)
# ------------------------------------------------------------------------------
FROM frontend-deps AS frontend-dev

WORKDIR /app

ARG LENS_UID=1000
ARG LENS_GID=1000

RUN set -eu; \
    if id -u node >/dev/null 2>&1; then deluser --remove-home node; fi; \
    if getent group node >/dev/null 2>&1; then delgroup node; fi; \
    if ! getent group "${LENS_GID}" >/dev/null 2>&1; then \
        addgroup -g "${LENS_GID}" lens; \
    fi; \
    lens_group="$(getent group "${LENS_GID}" | cut -d: -f1)"; \
    adduser -D -h /home/lens -u "${LENS_UID}" -G "${lens_group}" lens; \
    mkdir -p /etc/lens/certs /home/lens /app/node_modules/.vite /app/apps/frontend/node_modules/.vite; \
    chown "${LENS_UID}:${LENS_GID}" /app/apps/frontend; \
    chown -R "${LENS_UID}:${LENS_GID}" /etc/lens/certs /home/lens /app/node_modules/.vite /app/apps/frontend/node_modules

USER lens

EXPOSE 5173

CMD ["sh", "-c", "if [ -f /opt/lens-frontend-deps.sha256 ] && ! sha256sum -c /opt/lens-frontend-deps.sha256 >/dev/null 2>&1; then echo '[lens] WARNING: Manifest changed (package-lock.json) -- run \"lensctl rebuild frontend\" to refresh container dependencies.' >&2; fi; scheme=http; if [ \"${ENABLE_HTTPS:-}\" = \"0\" ]; then unset TLS_CERT_FILE TLS_KEY_FILE; elif [ \"${ENABLE_HTTPS:-}\" = \"1\" ]; then export TLS_CERT_FILE=/etc/lens/certs/prism.crt TLS_KEY_FILE=/etc/lens/certs/prism.key; scheme=https; elif [ -s /etc/lens/certs/prism.crt ] && [ -s /etc/lens/certs/prism.key ]; then export TLS_CERT_FILE=/etc/lens/certs/prism.crt TLS_KEY_FILE=/etc/lens/certs/prism.key; scheme=https; fi; if [ \"${ENABLE_HTTPS:-}\" = \"1\" ] && { [ ! -r \"$TLS_CERT_FILE\" ] || [ ! -r \"$TLS_KEY_FILE\" ]; }; then echo \"[lens] ERROR: ENABLE_HTTPS=1 but TLS certificate/key are missing or unreadable ($TLS_CERT_FILE, $TLS_KEY_FILE).\" >&2; exit 1; fi; port=\"${BACKEND_PORT:-3000}\"; if [ -z \"${VITE_API_PROXY_TARGET:-}\" ]; then export VITE_API_PROXY_TARGET=\"${scheme}://backend:${port}\"; fi; if [ -z \"${VITE_AUTH_PROXY_TARGET:-}\" ]; then export VITE_AUTH_PROXY_TARGET=\"${scheme}://backend:${port}\"; fi; exec ./node_modules/.bin/vite apps/frontend"]

# ------------------------------------------------------------------------------
# Stage 4: runtime-base — Shared Python 3.12 runtime + CLI tools + prod deps
# ------------------------------------------------------------------------------
FROM python:3.12-slim AS runtime-base

SHELL ["/bin/bash", "-o", "pipefail", "-c"]

WORKDIR /app

ARG TARGETARCH
ARG KUBECTL_VERSION=v1.36.0
ARG HELM_VERSION=v3.17.3
ARG INCLUDE_EMBEDDED_DB=auto

RUN set -eux; \
    arch="${TARGETARCH:-$(dpkg --print-architecture)}"; \
    apt-get update; \
    apt-get install -y --no-install-recommends \
        ca-certificates \
        curl \
        git \
        jq \
        openssh-client \
        openssl; \
    rm -rf /var/lib/apt/lists/*; \
    curl -fsSLo /tmp/kubectl "https://dl.k8s.io/release/${KUBECTL_VERSION}/bin/linux/${arch}/kubectl"; \
    curl -fsSLo /tmp/kubectl.sha256 "https://dl.k8s.io/release/${KUBECTL_VERSION}/bin/linux/${arch}/kubectl.sha256"; \
    printf '%s  /tmp/kubectl\n' "$(tr -d '[:space:]' < /tmp/kubectl.sha256)" | sha256sum --check; \
    install -m 0755 /tmp/kubectl /usr/local/bin/kubectl; \
    rm -f /tmp/kubectl /tmp/kubectl.sha256; \
    curl -fsSLo /tmp/helm.tar.gz "https://get.helm.sh/helm-${HELM_VERSION}-linux-${arch}.tar.gz"; \
    curl -fsSLo /tmp/helm.tar.gz.sha256 "https://get.helm.sh/helm-${HELM_VERSION}-linux-${arch}.tar.gz.sha256"; \
    printf '%s  /tmp/helm.tar.gz\n' "$(tr -d '[:space:]' < /tmp/helm.tar.gz.sha256)" | sha256sum --check; \
    tar -xzf /tmp/helm.tar.gz -C /tmp "linux-${arch}/helm"; \
    install -m 0755 "/tmp/linux-${arch}/helm" /usr/local/bin/helm; \
    rm -rf /tmp/helm.tar.gz /tmp/helm.tar.gz.sha256 "/tmp/linux-${arch}"

RUN python -m venv /opt/lens-venv \
    && /opt/lens-venv/bin/python -m pip install --no-cache-dir --upgrade \
        "pip>=24" \
        "setuptools>=69" \
        "wheel>=0.43"

ENV PATH="/opt/lens-venv/bin:$PATH" \
    PYTHON_BIN="/opt/lens-venv/bin/python" \
    LENS_DATA_DIR=/var/lib/lens \
    LENS_CACHE_DIR=/var/cache/lens \
    LENS_LOG_DIR=/var/log/lens \
    LLM_D_BENCH_DB_BOOTSTRAP_FILE=/var/lib/lens/db-bootstrap.json \
    LLM_D_BENCH_EMBEDDED_DB_DIR=/var/lib/lens/db/data

COPY apps/backend/pyproject.toml ./apps/backend/pyproject.toml
COPY apps/lens/pyproject.toml apps/lens/README.md ./apps/lens/

RUN set -eux; \
    arch="${TARGETARCH:-$(dpkg --print-architecture)}"; \
    mkdir -p /app/apps/backend/src/llm_d_lens /app/apps/lens/lens; \
    touch /app/apps/backend/src/llm_d_lens/__init__.py /app/apps/lens/lens/__init__.py; \
    case "${INCLUDE_EMBEDDED_DB}" in \
        auto) \
            if [[ "${arch}" == "amd64" ]]; then \
                backend_spec="/app/apps/backend[embedded-db,ldap]"; \
            else \
                backend_spec="/app/apps/backend[ldap]"; \
            fi \
            ;; \
        1|true|yes) backend_spec="/app/apps/backend[embedded-db,ldap]" ;; \
        0|false|no) backend_spec="/app/apps/backend[ldap]" ;; \
        *) echo "Unsupported INCLUDE_EMBEDDED_DB=${INCLUDE_EMBEDDED_DB}" >&2; exit 1 ;; \
    esac; \
    /opt/lens-venv/bin/python -m pip install --no-cache-dir \
        -e "${backend_spec}" \
        -e /app/apps/lens; \
    sha256sum /app/apps/backend/pyproject.toml /app/apps/lens/pyproject.toml > /opt/lens-python-deps.sha256

# ------------------------------------------------------------------------------
# Stage 5: backend-dev — Live-mounted FastAPI + reload dev runtime (non-root)
# ------------------------------------------------------------------------------
FROM runtime-base AS backend-dev

WORKDIR /app

ARG LENS_UID=1000
ARG LENS_GID=1000

RUN /opt/lens-venv/bin/python -m pip install --no-cache-dir \
        "watchfiles>=0.24,<2" \
        -e "/app/apps/backend[dev]" \
        -e "/app/apps/lens[dev]"

COPY deploy/docker-entrypoint.sh ./deploy/docker-entrypoint.sh

RUN set -eux; \
    chmod 0755 /app/deploy/docker-entrypoint.sh; \
    if ! getent group "${LENS_GID}" >/dev/null 2>&1; then \
        groupadd -g "${LENS_GID}" lens; \
    fi; \
    lens_group="$(getent group "${LENS_GID}" | cut -d: -f1)"; \
    useradd -m -d /home/lens -s /bin/bash -u "${LENS_UID}" -g "${lens_group}" lens; \
    mkdir -p /var/lib/lens /var/cache/lens /var/log/lens /etc/lens/certs /home/lens; \
    chown -R "${LENS_UID}:${LENS_GID}" /var/lib/lens /var/cache/lens /var/log/lens /etc/lens/certs /home/lens

ENV BACKEND_RELOAD=1 \
    BACKEND_RELOAD_DIRS=/app/apps/backend/src,/app/apps/lens/lens

USER lens

EXPOSE 3000

HEALTHCHECK --interval=15s --timeout=5s --start-period=25s --retries=5 \
    CMD bash -c 'port="${BACKEND_PORT:-${SERVER_PORT:-${PORT:-3000}}}"; cert="${TLS_CERT_FILE:-/etc/lens/certs/prism.crt}"; ca="${TLS_CA_FILE:-$cert}"; if [[ "${ENABLE_HTTPS:-}" == "0" ]]; then curl -fsS --max-time 3 "http://127.0.0.1:${port}/api/health"; elif [[ "${ENABLE_HTTPS:-}" == "1" || ( -s "${cert}" && -r "${cert}" ) ]]; then curl -fsS --max-time 3 --cacert "${ca}" "https://127.0.0.1:${port}/api/health"; else curl -fsS --max-time 3 "http://127.0.0.1:${port}/api/health"; fi'

ENTRYPOINT ["bash", "/app/deploy/docker-entrypoint.sh"]

# ------------------------------------------------------------------------------
# Stage 6: prod — Final production image (default build target)
# ------------------------------------------------------------------------------
FROM runtime-base AS prod

WORKDIR /app

COPY apps/backend ./apps/backend
COPY apps/lens ./apps/lens
COPY packages/shared ./packages/shared
COPY --from=frontend-build /app/apps/frontend/dist ./apps/frontend/dist
COPY hack/run-backend.sh hack/storage-env.sh hack/generate-self-signed-cert.sh ./hack/
COPY deploy/docker-entrypoint.sh ./deploy/docker-entrypoint.sh

RUN set -eux; \
    /opt/lens-venv/bin/python -m pip install --no-cache-dir --no-deps --no-build-isolation \
        -e /app/apps/backend \
        -e /app/apps/lens; \
    chmod 0755 \
        /app/deploy/docker-entrypoint.sh \
        /app/hack/run-backend.sh \
        /app/hack/generate-self-signed-cert.sh; \
    groupadd -g 1000 lens; \
    useradd -m -d /home/lens -s /bin/bash -u 1000 -g 1000 lens; \
    mkdir -p /var/lib/lens /var/cache/lens /var/log/lens /etc/lens/certs /home/lens; \
    chown -R 1000:1000 /var/lib/lens /var/cache/lens /var/log/lens /etc/lens/certs /home/lens

ENV LENS_DATA_DIR=/var/lib/lens \
    LENS_CACHE_DIR=/var/cache/lens \
    LENS_LOG_DIR=/var/log/lens \
    LLM_D_BENCH_DB_BOOTSTRAP_FILE=/var/lib/lens/db-bootstrap.json \
    LLM_D_BENCH_EMBEDDED_DB_DIR=/var/lib/lens/db/data \
    PORT=8080 \
    NODE_ENV=production

VOLUME ["/var/lib/lens", "/var/cache/lens", "/var/log/lens"]

EXPOSE 8080

USER lens

HEALTHCHECK --interval=15s --timeout=5s --start-period=25s --retries=5 \
    CMD bash -c 'port="${BACKEND_PORT:-${SERVER_PORT:-${PORT:-3000}}}"; cert="${TLS_CERT_FILE:-/etc/lens/certs/prism.crt}"; ca="${TLS_CA_FILE:-$cert}"; if [[ "${ENABLE_HTTPS:-}" == "0" ]]; then curl -fsS --max-time 3 "http://127.0.0.1:${port}/api/health"; elif [[ "${ENABLE_HTTPS:-}" == "1" || ( -s "${cert}" && -r "${cert}" ) ]]; then curl -fsS --max-time 3 --cacert "${ca}" "https://127.0.0.1:${port}/api/health"; else curl -fsS --max-time 3 "http://127.0.0.1:${port}/api/health"; fi'

ENTRYPOINT ["bash", "/app/deploy/docker-entrypoint.sh"]
