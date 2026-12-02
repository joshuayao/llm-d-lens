# Docker-Based Cross-OS Installer Design

Status: proposed. Owner: Lens maintainers.

## 1. Goals, Non-Goals, and Scope

### 1.1 Background

`scripts/LensInstaller-Ubuntu-x86_64-online.sh` provides a single-command bare-metal online installer for Lens, but it is tightly bound to Ubuntu 22.04+ on `x86_64` (apt packages, private Node 22 and Python 3.12 provisioning, `hostos` checks, and in-process `pgserver`). Expanding bare-metal installers across every Linux distribution, macOS (`x86_64` and Apple Silicon), and Windows (WSL2) multiplies host-package, toolchain, and `pgserver` wheel maintenance.

A Docker-based installer decouples Lens from host OS package managers and runtimes while preserving the operator ergonomics, storage contract, security posture, and lifecycle model of the existing installer.

### 1.2 Goals

1. **Cross-OS, multi-architecture support**:
   - **Linux** (`linux/amd64`, `linux/arm64`) on any distribution with Docker Engine and Docker Compose v2 (including rootless Docker).
   - **macOS** (`x86_64` and Apple Silicon `arm64`) via Docker Desktop, OrbStack, or Colima.
   - **Windows** via WSL2 (Docker Desktop with WSL2 integration or Docker Engine inside WSL2).
2. **Two first-class installation modes**:
   - **`default` mode (pre-built image)**: Deploys Lens by pulling pre-published container image(s). Requires no `git clone`, no host Node.js or Python toolchain, and no local image build.
   - **`dev` mode (live-mounted source)**: Clones/updates the Lens repository (or reuses an existing local checkout), builds dev-targeted images locally with cached dependency layers, and bind-mounts host source directories (`apps/frontend`, `packages/shared`, `apps/backend`, `apps/lens`, `hack`) into containers for live editing with Vite HMR, FastAPI `uvicorn --reload`, and editable Python packages.
3. **Contract parity and continuity**:
   - Preserve CLI flags, environment variables, port defaults (`3000` app/API, `5173` dev frontend), HTTPS-by-default behavior, and `--db-mode embedded|external` semantics from `scripts/LensInstaller-Ubuntu-x86_64-online.sh`.
   - Align persistent storage, cache, log, and credential paths strictly with [storage-layout.md](storage-layout.md) and `hack/storage-env.sh`.
   - Preserve `apps/lens` engine isolation ([repository-layout.md](repository-layout.md)) and hardware profile neutrality (`AGENTS.md`).
4. **Full local lifecycle management**:
   - Provide an installer entrypoint (`scripts/LensInstaller-Docker.sh`) and an installed controller (`$INSTALL_DIR/lensctl`) covering `install`, `start`, `stop`, `restart`, `status`, `logs`, `upgrade`, `uninstall`, `doctor`, and `admin-credentials` (plus `rebuild` and `kubeconfig sync` helpers).

### 1.3 Non-Goals (Phase 1)

- **No CI/CD image build or publishing pipeline**: Automated CI workflows that build, sign, and push multi-arch Lens images to a public registry are explicitly **out of scope for Phase 1**. Section 4.1.1 defines a concrete manual local build, `docker buildx`, and registry push workflow so maintainers can test `default` mode end-to-end before CI publishing exists.
- **No removal or replacement of existing bare-metal tooling**: `scripts/LensInstaller-Ubuntu-x86_64-online.sh` and `hack/lens-local.sh` remain supported and untouched at their current paths.
- **No Kubernetes Helm chart for Lens itself**: Deploying the Lens control plane inside a Kubernetes cluster is a separate track.
- **No native Windows PowerShell / CMD installer**: Windows users run the installer inside WSL2.
- **No Podman Compose parity in Phase 1**: The installer targets Docker Engine + Compose v2 (`docker compose`). `Makefile` retains its existing Podman branch for manual image builds.

---

## 2. Entrypoint UX, CLI Contract, and OS Compatibility

### 2.1 Distribution and Invocation

Users invoke a single portable Bash script (`scripts/LensInstaller-Docker.sh`), either from a local checkout or streamed over HTTPS (mirroring the Ubuntu installer's curl-pipe UX):

```bash
# Default mode (pre-built image, interactive)
curl -fsSL "https://raw.githubusercontent.com/llm-d-incubation/llm-d-lens/main/scripts/LensInstaller-Docker.sh" | bash

# Default mode (silent automation, custom image before CI publishing)
curl -fsSL ".../scripts/LensInstaller-Docker.sh" | bash -s -- \
  --mode default --silent --image localhost:5000/llm-d-lens:local

# Dev mode (clone fresh repo into $INSTALL_DIR/src and start hot-reload stack)
bash scripts/LensInstaller-Docker.sh --mode dev

# Dev mode (reuse an existing local checkout)
bash scripts/LensInstaller-Docker.sh --mode dev --source-dir "$PWD"
```

As in `scripts/LensInstaller-Ubuntu-x86_64-online.sh`, the entire script is wrapped in `{ ... }` so a truncated pipe cannot partially execute, and interactive prompts read from `/dev/tty` when stdin is a pipe. It also embeds `LENS_SOURCE_VERSION="main"` and maintainer subcommands `release stamp VERSION` / `release check VERSION` (matching `LensInstaller-Ubuntu-x86_64-online.sh:8,56-57`): `main` defaults `LENS_IMAGE_TAG=latest` and `LENS_REPO_REF=main`, while a stamped tag `vX.Y.Z` defaults both `LENS_IMAGE_TAG` and `LENS_REPO_REF` to `vX.Y.Z` (still overridable via `--tag`, `--image`, or `--ref`). Unlike the Ubuntu installer, the Docker installer does **not** require host `python3`, Node.js, or `openssl` in `default` mode.

### 2.2 Installed Controller CLI (`$INSTALL_DIR/lensctl`)

Installation writes an executable `$INSTALL_DIR/lensctl` script that wraps `docker compose --project-directory "$INSTALL_DIR" --env-file "$INSTALL_DIR/.env"` with the configured Compose file list and profiles.

| Command | Behavior (`default` mode) | Behavior (`dev` mode) |
| --- | --- | --- |
| `lensctl start` | Ensures TLS cert in `lens_certs` (if enabled), runs DB bootstrap/migration check, `docker compose up -d`, waits for `/api/health` and `/api/config`, prints URLs and initial admin file hint. | Same, plus verifies bind-mounted source paths, checks manifest checksums (`package-lock.json`, `pyproject.toml`) for dependency drift, starts `backend` + `frontend` (+ `postgres` if embedded), waits for backend `/api/health` and Vite `/`. |
| `lensctl stop` | `docker compose stop` (graceful `SIGTERM`, `stop_grace_period: 30s`). | Same across `frontend`, `backend`, and `postgres` (if enabled). |
| `lensctl restart [svc]` | Restarts `app` (or all services if omitted) and re-checks readiness. | Restarts targeted service (`frontend`, `backend`, `postgres`) or all services. |
| `lensctl status` | Shows Compose service health, published URLs, active image tag/digest, DB mode, and kubeconfig mount state. | Shows service health, published Vite/API URLs, mounted `LENS_SOURCE_DIR`, git branch/SHA, and any dependency drift warnings. |
| `lensctl logs [-f] [--tail N] [svc]` | Streams `docker compose logs` for `app` or `postgres`. | Streams logs for `frontend`, `backend`, or `postgres`. |
| `lensctl upgrade [options]` | Pulls new image (`--image` / `--tag`), runs pre-upgrade Alembic migration, recreates `app` preserving all volumes, records new digest, prints rollback digest on failure. | For installer-cloned repos: verifies clean git tree, runs `git pull --ff-only`, rebuilds changed dev layers, runs Alembic migration, recreates containers. For `--source-dir` checkouts: skips `git pull` unless `--pull-source` is passed; rebuilds and migrates. |
| `lensctl rebuild [svc]` | Not applicable (exits cleanly with guidance to use `upgrade`). | Rebuilds `backend` and/or `frontend` dev images with cached layers and recreates containers. |
| `lensctl uninstall [flags]` | Stops/removes containers and network. Supports `--keep-data` (default), `--purge`, `--keep-db` (default), `--purge-db`, `--remove-images`, `-y`/`--yes`. `--purge` with a kept bundled DB also keeps `lens_data` and the DB password (Section 4.5). | Same; never deletes a user-supplied `--source-dir`. For an installer-cloned `$INSTALL_DIR/src`, asks before removing on `--purge` (refuses if uncommitted git changes exist unless `--force`). |
| `lensctl doctor` | Runs Docker daemon, Compose v2, architecture, port, volume, TLS, DB, and kubeconfig connectivity diagnostics. | Same, plus host-mount path checks (e.g., WSL2 `/mnt/` warning), UID/GID alignment check, and dependency-drift check. |
| `lensctl admin-credentials` | Prints `/var/lib/lens/credentials/initial_admin.txt` directly from the `app` container if present (mode `0600`; informs user if already removed after password change). | Same, reading from the `backend` container. |
| `lensctl kubeconfig sync` | Flattens host `$KUBECONFIG` and streams it into `/var/lib/lens/kube/config` (mode `0600`, owned by `lens:lens` inside `lens_data`) with optional `127.0.0.1` -> `host.docker.internal` + `tls-server-name` rewrite (Section 6). | Same. |
| `lensctl kubeconfig export [--rewrite-localhost]` | Prints a flattened (and optionally rewritten) kubeconfig to stdout so operators can paste or upload local `kind`/`k3d`/`minikube` configs directly into the Lens Web UI (Section 6.1). | Same. |

### 2.3 CLI Flags and Environment Variable Contract

Every relevant flag from `scripts/LensInstaller-Ubuntu-x86_64-online.sh` maps directly to the Docker installer:

| Flag | Environment variable | Default | Mode | Notes / Parity with Ubuntu installer |
| --- | --- | --- | --- | --- |
| `--mode MODE` | `LENS_INSTALL_MODE` | `default` | Both | `default` or `dev`. |
| `--silent`, `-y` | `SILENT=1` | Interactive | Both | Parity. Fails if required external DB params are missing. |
| `--install-dir DIR` | `INSTALL_DIR` | `$HOME/llm-d-lens` | Both | Parity. Must be new or empty on fresh install (non-symlink). |
| `--app-port PORT` | `APP_PORT` | `3000` | Both | Parity. `--backend-port` accepted as alias. Published `APP_PORT:APP_PORT`. |
| `--frontend-port PORT` | `FRONTEND_PORT` | `5173` | `dev` | Matches `hack/lens-local.sh` Vite port. Published `FRONTEND_PORT:FRONTEND_PORT`. |
| `--no-https` | `ENABLE_HTTPS=0` | `1` (HTTPS on) | Both | Parity. |
| `--tls-host HOST` | `TLS_HOST` | Auto-detected LAN IP or `localhost` | Both | Parity. Added to self-signed cert SANs. |
| `--tls-cert FILE` / `--tls-key FILE` | `TLS_CERT_FILE` / `TLS_KEY_FILE` | Auto-generated | Both | Optional BYO certificate imported via stdin into `lens_certs` (`/etc/lens/certs/`, mode `0600` owned by `lens:lens`). |
| `--tls-ca-file FILE` | `TLS_CA_FILE` | Unset | Both | Optional custom CA; when provided, disables `AUTHZ_TLS_INSECURE` default. |
| `--no-start` | `START_AFTER_INSTALL=0` | `1` | Both | Parity. |
| `--db-mode MODE` | `DB_MODE` | `embedded` | Both | Parity. `embedded` provisions Compose-managed `postgres:16-alpine`; `external` skips it. |
| `--db-engine ENGINE` | `DB_ENGINE` | `postgresql` | Both | Parity (`postgresql`, `mysql`, `oracle`, `mssql` for external mode). |
| `--db-host HOST` | `DB_HOST` | Unset | Both | Parity (external mode). Warns/offers `host.docker.internal` if `127.0.0.1`/`localhost`. |
| `--db-port PORT` | `DB_PORT` | Unset | Both | Parity (external mode; explicit port required by `db/settings.py:161`). |
| `--db-name NAME` | `DB_NAME` | `lens` | Both | Parity. |
| `--db-user USER` | `DB_USER` | `lens` (embedded) | Both | Parity. |
| `--db-password VALUE` | `DB_PASSWORD` | Unset | Both | Parity (external mode; prefer env var over CLI arg). |
| `--db-embedded-password VALUE` | `DB_EMBEDDED_PASSWORD` | Auto-generated 24-byte hex (`48` hex chars) | Both | Parity. Used for Compose-managed `postgres` user password. When `<project>_lens_pgdata` or `<project>_lens_data` already exists, the installer reuses the password kept by `lensctl uninstall --purge` (see Section 4.5) instead of generating one, and never guesses when no password is known (Section 4.5). |
| `--image REF` | `LENS_IMAGE` | `${LENS_IMAGE_REGISTRY}/${LENS_IMAGE_REPO}:${LENS_IMAGE_TAG}` | `default` | Full image override (e.g. `localhost:5000/llm-d-lens:test`). |
| `--registry REG` | `LENS_IMAGE_REGISTRY` | `ghcr.io/llm-d-incubation` | `default` | Registry/org prefix override. |
| `--tag TAG` | `LENS_IMAGE_TAG` | `latest` | `default` | Image tag override. |
| `--pull POLICY` | `LENS_PULL_POLICY` | `missing` | `default` | `always`, `missing`, or `never` (enables local-build testing without a registry). |
| `--platform PLAT` | `LENS_PLATFORM` | Auto-detected (`linux/amd64` or `linux/arm64`) | Both | Optional override (e.g. `linux/amd64` under Rosetta/QEMU). |
| `--source-dir DIR` | `LENS_SOURCE_DIR` | `$INSTALL_DIR/src` | `dev` | Reuse an existing local checkout instead of cloning. |
| `--repo URL` | `LENS_REPO_URL` | `https://github.com/llm-d-incubation/llm-d-lens.git` | `dev` | Git clone URL when `--source-dir` is not supplied. |
| `--ref REF` | `LENS_REPO_REF` | `main` | `dev` | Branch, tag, or commit to check out on fresh clone. |
| `--no-build` | `LENS_DEV_BUILD=0` | `1` | `dev` | Skip `docker compose build` if dev images already exist locally. |
| `--mount-kube` / `--no-mount-kube` | `LENS_MOUNT_KUBE` | Prompt (interactive) / `0` (silent) | Both | Opt-in mounting of host kubeconfig into container (Section 6). |
| `--kubeconfig FILE` | `KUBECONFIG` | `~/.kube/config` | Both | Host kubeconfig file to mount/sync when `--mount-kube` is enabled. |
| `--kube-rewrite-localhost` | `LENS_KUBE_REWRITE_LOCALHOST` | `0` | Both | Rewrite `127.0.0.1`/`localhost` API servers in staged kubeconfig copy (Section 6.2). |
| `--docker-network NET` | `LENS_EXTRA_DOCKER_NETWORK` | Unset | Both | Attach `app`/`backend` to an existing Docker network (e.g. `kind`). |
| `--public-host HOST` | `LENS_PUBLIC_HOST` | Auto-detected host LAN IP | Both | Sets `LENS_PUBLIC_HOST` for `infrastructure/network/hostinfo.py:37`. |
| `--no-apt` | (accepted no-op) | N/A | Both | Prints a notice and ignores, preserving script compatibility with Ubuntu automation. |

### 2.4 Prerequisite Checks and OS/Shell Portability

#### Bash 3.2 and BSD Tooling Portability

macOS ships GNU Bash 3.2 by default alongside BSD `date`, `sed`, `stat`, and `hostname`. Both `scripts/LensInstaller-Docker.sh` and generated `$INSTALL_DIR/lensctl` MUST obey strict Bash 3.2 + POSIX utility portability:

- **Forbidden Bash 4+ constructs**: `declare -A`, `mapfile`/`readarray`, `${var,,}`, `${var^^}`, `|&`, `coproc`.
- **No GNU-only flags**:
  - Avoid `hostname -I` (used in `hack/generate-self-signed-cert.sh:49`, fails on macOS). Detect host LAN IP portably: `ip route get 1.1.1.1` on Linux, `ipconfig getifaddr en0`/`route get default` on macOS, falling back to `localhost`.
  - Avoid `date +%N` (BSD `date` prints literal `N`). Use UTC ISO timestamps `date -u +%Y%m%dT%H%M%SZ`.
  - Avoid `sed -i` in-place differences; write to `mktemp` + atomic `mv` (already used in `LensInstaller-Ubuntu-x86_64-online.sh:1109-1115`).
  - Avoid `readlink -f` (fails on older macOS); resolve absolute paths with `cd "$dir" && pwd -P`.
- **Zero host Python/Node/OpenSSL requirement**: Do not call `python3` or `hostos` on the host in `default` mode; self-signed TLS cert generation and DB connection probing run inside the Lens container via one-shot `docker compose run --rm`.

#### Preflight Checks (`install` and `lensctl doctor`)

1. **Docker CLI & daemon**: Verify `command -v docker` and `docker info >/dev/null 2>&1`. Never hardcode `/var/run/docker.sock` so Docker Desktop, OrbStack, Colima, `DOCKER_HOST`, and rootless Linux Docker all work seamlessly.
2. **Docker Compose v2**: Verify `docker compose version --short` succeeds and version is `>= 2.20.0` (needed for stable `profiles`, `pull_policy`, and `extra_hosts: host-gateway`). Reject legacy Python `docker-compose` v1 with an upgrade hint.
3. **Platform / architecture detection**: Map `uname -m` (`x86_64`/`amd64` -> `linux/amd64`; `aarch64`/`arm64` -> `linux/arm64`) and cross-check `docker info --format '{{.Architecture}}'`. Warn if emulating across architectures.
4. **WSL2 detection & filesystem guard**: Detect WSL2 via `WSL_DISTRO_NAME` or `/proc/version` containing `microsoft` (case-insensitive). In `dev` mode, if `--source-dir` resolves under `/mnt/[a-z]/`, emit a strong warning explaining that Windows 9p mounts degrade I/O performance and break `inotify` (auto-enabling polling fallback `VITE_USE_POLLING=1` / `WATCHFILES_FORCE_POLLING=true` and recommending a checkout inside WSL2's Linux filesystem such as `$HOME/src/llm-d-lens`).
5. **Host port availability**: Probe `APP_PORT` (and `FRONTEND_PORT` in `dev` mode) portably using `ss` (Linux), `lsof` (macOS/Linux), or `nc -z` / Bash `/dev/tcp` fallback. On interactive install, prompt for an alternate port if occupied; in `--silent` mode, fail fast with a clear message rather than letting Docker fail mid-startup.
6. **Git prerequisite (`dev` mode clone only)**: Require `command -v git` only when `--mode dev` needs to clone or pull; not required when `--source-dir` is already present and `--no-pull` is used, and never required in `default` mode.

---

## 3. Container Topology and Image Architecture

### 3.1 Codebase Findings Driving the Topology

Inspecting the repository surfaced five concrete runtime constraints that shape container design:

1. **`pgserver` lacks `linux/arm64` PyPI wheels**: `apps/backend/pyproject.toml:41` pins `pgserver>=0.1`. Upstream `pgserver` (0.1.4) publishes `manylinux_x86_64`, `macosx_arm64`, `macosx_x86_64`, and `win_amd64` wheels, but **no `manylinux_aarch64` (`linux/arm64`) wheels**. Installing `apps/backend[embedded-db,ldap]` inside a `linux/arm64` container fails, breaking Apple Silicon Macs and ARM64 Linux hosts.
2. **`uvicorn --reload` vs in-process `pgserver`**: `apps/backend/src/llm_d_lens/db/settings.py:327` defines `shutdown_embedded_postgres()`, but `apps/backend/src/llm_d_lens/api/main.py` never invokes it during `@app.on_event("shutdown")`. Under `uvicorn --reload`, every `.py` save kills and respawns the worker; running `pgserver` inside the worker causes PostgreSQL restart storms, 2-5 second reload stalls, and `postmaster.pid` lock races.
3. **Current `deploy/Dockerfile` gaps**:
   - Runs as `root` (no `USER`), lacks `helm` (required by `apps/backend/src/llm_d_lens/cluster/operations.py`, `execution.py`, and `apps/lens/lens/render.py`), lacks `openssl` (required by `hack/generate-self-signed-cert.sh`), omits `apps/lens`, and omits `apps/backend/alembic.ini`.
   - Defaults `LLM_D_BENCH_EMBEDDED_DB_DIR` (`~/.llm-d-lens/db/data`) and `LLM_D_BENCH_DB_BOOTSTRAP_FILE` (`~/.llm-d-lens/db-bootstrap.json`) to `$HOME` outside `VOLUME ["/var/lib/lens", ...]` (`db/settings.py:38`, `db/bootstrap_config.py:49`), losing DB state on container recreation.
4. **Editable path-depth assumptions**: `apps/backend/src/llm_d_lens/api/web.py:43`, `model_catalog/service.py:18`, and `playground/chat.py:284` locate `/app/apps/frontend/dist` and `/app/packages/shared/src/catalog` via `Path(__file__).resolve().parents[5]`. Keeping `apps/backend` installed editably (`-e /app/apps/backend`) at `/app/apps/backend/src/llm_d_lens/...` preserves this 5-level hierarchy without rewriting backend modules.
5. **Serving-port symmetry and `LENS_PUBLIC_HOST`**: `api/main.py:88-104` and `infrastructure/network/hostinfo.py:63-98` record `uvicorn`'s own `--port` as the cluster-reachable Gateway `ext_authz` port, and `hostinfo.py:37` prioritizes `LENS_PUBLIC_HOST` over the container's bridge IP. Therefore the container MUST listen on `BACKEND_PORT=${APP_PORT}` (publishing `${APP_PORT}:${APP_PORT}` 1:1) and receive `LENS_PUBLIC_HOST`.

### 3.2 Topology Comparison

| Criterion | Option A: Single all-in-one container (`pgserver` in-process) | Option B (Recommended): Compose stack (`app` + profile-gated `postgres:16-alpine`; + `frontend` Vite in `dev`) |
| --- | --- | --- |
| Multi-arch (`linux/amd64` + `linux/arm64`) | Broken on `linux/arm64` (`pgserver` has no `aarch64` wheel) unless migrated to `pixeltable-pgserver` or system `postgresql` | Native `amd64` and `arm64` out of the box via official `postgres:16-alpine` |
| `dev` mode `uvicorn --reload` stability | Poor: worker reloads clash with in-process PostgreSQL and `postmaster.pid` | Clean: `uvicorn --reload` restarts only stateless Python (<0.5s); PostgreSQL stays continuously up |
| Production image footprint | Node-free (`deployment/SKILL.md:71`), but carries embedded PG binaries + root/initdb friction | Node-free `prod` image, smaller Python image (no `pgserver` binary wheel), clean non-root `USER lens` |
| DB backup & volume isolation (`--keep-db` / `--purge-db`) | Coupled with app container lifecycle; requires manual `postmaster.pid` shutdown handling | Clean independent `lens_pgdata` volume, native `pg_isready` healthcheck, standard `pg_dump` via `docker compose exec postgres` |
| External DB parity (`--db-mode external`) | Switches code paths between `pgserver` and TCP `psycopg` | Same TCP `psycopg` path for both modes; disabling bundled DB simply omits Compose profile `bundled-db` |
| Operational complexity | 1 container | 1-2 containers in `default` mode (`app` + optional `postgres`), 2-3 containers in `dev` mode (`frontend` + `backend` + optional `postgres`), all hidden behind `lensctl` |

**Decision**: Adopt **Option B (Multi-service Docker Compose topology)** for both `default` and `dev` modes.

```mermaid
flowchart LR
    subgraph DefaultMode["default mode (compose.yaml)"]
        BrowserD["Browser / MCP Client"] -->|":APP_PORT (HTTPS/HTTP)"| App["app (prod target: FastAPI + built dist + MCP + llmd)"]
        App -.->|"bundled-db profile (DB_MODE=embedded)"| PgD["postgres (postgres:16-alpine)"]
        App -.->|"DB_MODE=external"| ExtDbD["External Database"]
    end

    subgraph DevMode["dev mode (compose.yaml + compose.dev.yaml)"]
        BrowserV["Browser"] -->|":FRONTEND_PORT (Vite HMR)"| Fe["frontend (frontend-dev target: Node 22)"]
        Fe -->|"/api proxy -> backend:APP_PORT"| Be["backend (backend-dev target: uvicorn --reload)"]
        Be -.->|"bundled-db profile (DB_MODE=embedded)"| PgV["postgres (postgres:16-alpine)"]
        Be -.->|"DB_MODE=external"| ExtDbV["External Database"]
        HostSrc["Host Checkout (apps/*, packages/shared, hack)"] -.->|"bind mount"| Fe
        HostSrc -.->|"bind mount"| Be
    end
```

### 3.3 Compose File Composition and Profiles

Two tracked Compose files under `deploy/` compose cleanly without duplicating shared settings:

1. **`deploy/compose.yaml` (base / `default` mode)**:
   - Service `postgres` (`image: postgres:16-alpine`, `profiles: ["bundled-db"]`):
     - Persists to named volume `lens_pgdata:/var/lib/postgresql/data`.
     - Internal network only (not bound to host ports by default).
     - `healthcheck: ["CMD-SHELL", "pg_isready -U ${DB_USER:-lens} -d ${DB_NAME:-lens}"]`.
     - `stop_grace_period: 30s`, `restart: unless-stopped`.
   - Service `app` (`image: ${LENS_IMAGE}`, `pull_policy: ${LENS_PULL_POLICY:-missing}`, `profiles: ["default"]`):
     - `init: true`, `stop_grace_period: 30s`, `restart: unless-stopped`.
     - `ports: ["${APP_BIND_HOST:-0.0.0.0}:${APP_PORT:-3000}:${APP_PORT:-3000}"]`.
     - `extra_hosts: ["host.docker.internal:host-gateway"]`.
     - Volumes: `lens_data:/var/lib/lens`, `lens_cache:/var/cache/lens`, `lens_logs:/var/log/lens`, `lens_certs:/etc/lens/certs:ro` (named volume owned by `lens:lens`, preventing Linux non-`1000` UID bind-mount `EACCES` errors; see Section 4.2).
2. **`deploy/compose.dev.yaml` (override for `dev` mode)**:
   - Uses `profiles: ["dev"]` (so `app` from `default` profile is not started).
   - Service `backend`: builds `deploy/Dockerfile` (`target: backend-dev`, context `${LENS_SOURCE_DIR}`), runs `uvicorn --reload`, publishes `${APP_PORT}:${APP_PORT}`, mounts host source subdirectories (Section 5.3) and named volumes (`lens_data`, `lens_cache`, `lens_logs`, `lens_certs:/etc/lens/certs:ro`).
   - Service `frontend`: builds `deploy/Dockerfile` (`target: frontend-dev`, context `${LENS_SOURCE_DIR}`), runs Vite dev server (`./node_modules/.bin/vite apps/frontend` from `WORKDIR /app`) on `0.0.0.0:${FRONTEND_PORT}`, publishes `${FRONTEND_PORT}:${FRONTEND_PORT}`, proxies `/api` and `/api/cluster-overview` to `${SCHEME}://backend:${APP_PORT}`, mounts `apps/frontend`'s tracked children, `packages/shared`, and `lens_certs:/etc/lens/certs:ro` (never mounting `lens_data`).
3. **Optional `deploy/compose.kube.yaml` (only for `--kube-mount-mode direct`)**:
   - Default `--mount-kube` stages the flattened kubeconfig inside `lens_data` at `/var/lib/lens/kube/config` (mode `0600`, owned by `lens:lens`) and only sets `KUBECONFIG=/var/lib/lens/kube/config` in `.env` — requiring no extra host bind-mount file and avoiding Linux non-`1000` UID `EACCES` errors.
   - `deploy/compose.kube.yaml` is applied only when an operator explicitly opts into `--kube-mount-mode direct` to bind-mount `${HOST_KUBECONFIG}:/etc/lens/kube/config:ro` directly.
4. **Materializing Compose files in `curl | bash` / offline `default` mode**:
   - `scripts/LensInstaller-Docker.sh` embeds the canonical `compose.yaml` (and optional `compose.kube.yaml`) as self-contained heredocs, writing them into `$INSTALL_DIR/` during install without needing a git checkout or extra network downloads. `deploy/compose.yaml` stays the canonical tracked file in git, and a contract test in `hack/tests/docker-installer.test.mjs` verifies that the embedded heredoc in `scripts/LensInstaller-Docker.sh` stays byte-identical to `deploy/compose.yaml`.
   - In `dev` mode, Compose reads `${LENS_SOURCE_DIR}/deploy/compose.yaml` and `${LENS_SOURCE_DIR}/deploy/compose.dev.yaml` directly from the checked-out repository so Compose edits are immediately testable.
5. **Profile selection via `COMPOSE_PROFILES` in `$INSTALL_DIR/.env`**:
   - `default` + `embedded` DB: `COMPOSE_PROFILES=default,bundled-db`
   - `default` + `external` DB: `COMPOSE_PROFILES=default`
   - `dev` + `embedded` DB: `COMPOSE_PROFILES=dev,bundled-db`
   - `dev` + `external` DB: `COMPOSE_PROFILES=dev`

Note on `depends_on`: Because `postgres` is profile-gated, `app`/`backend` uses `depends_on: { postgres: { condition: service_healthy, required: false } }` (supported in Docker Compose v2.20+), so `external` DB mode starts cleanly when `postgres` is excluded from `COMPOSE_PROFILES`.

### 3.4 Multi-Stage `deploy/Dockerfile` Architecture

`deploy/Dockerfile` remains built with the **repository root as build context** (`docker buildx build -f deploy/Dockerfile .`), keeping `Makefile` `image-build` and `.github/workflows/ci-pr-checks.yaml:203-207` fully compatible by placing `prod` as the final (default) stage.

| Stage | Base Image | Purpose | Target Audience |
| --- | --- | --- | --- |
| `frontend-deps` | `node:22-alpine` | `WORKDIR /app`. Copies workspace manifests (`package.json`, `package-lock.json`, `docs/site/package.json`, `apps/frontend/package.json`, `packages/shared/package.json`) and runs `npm ci --ignore-scripts`. Writes manifest SHA-256 to `/opt/lens-frontend-deps.sha256`. | Shared build cache |
| `frontend-build` | `FROM frontend-deps` | Copies `apps/frontend`, `packages/shared`, `tsconfig.base.json`, runs `npm run build` -> `/app/apps/frontend/dist`. | Feeds `prod` |
| `frontend-dev` | `FROM frontend-deps` | `WORKDIR /app`. Configures non-root user `lens` (`LENS_UID`/`LENS_GID`, default `1000:1000`, home `/home/lens`), pre-creates `/etc/lens/certs` owned by `lens:lens`, keeps `/app/node_modules` intact, exposes Vite dev port, sets `CMD ["./node_modules/.bin/vite", "apps/frontend"]` (matching `hack/lens-local.sh:1299`). | `dev` mode `frontend` |
| `runtime-base` | `python:3.12-slim` | `WORKDIR /app`. Installs OS packages (`ca-certificates curl git jq openssh-client openssl`), multi-arch `kubectl` and `helm` (`ARG TARGETARCH`, SHA-256 verified), creates `/opt/lens-venv`, copies `apps/backend/pyproject.toml`, `apps/lens/pyproject.toml`, and **`apps/lens/README.md`** (required by `apps/lens/pyproject.toml:11`) plus stub `__init__.py` files, installs **production-only** Python deps (`[embedded-db,ldap]` when `INCLUDE_EMBEDDED_DB=1` or `auto` on `amd64`; `[ldap]` on `arm64`; plus `apps/lens`), records manifest SHA-256 in `/opt/lens-python-deps.sha256`. | Shared Python base |
| `backend-dev` | `FROM runtime-base` | Installs dev/reload tools (`watchfiles`, `apps/backend[dev]`, `apps/lens[dev]`) into `/opt/lens-venv` (never included in `prod`), creates non-root user `lens` (`useradd -m -d /home/lens`, `LENS_UID`/`LENS_GID`, default `1000:1000`), pre-creates and `chown`s `/var/lib/lens`, `/var/cache/lens`, `/var/log/lens`, `/etc/lens/certs`, and `/home/lens`, sets `BACKEND_RELOAD=1`, switches to `USER lens`, runs `ENTRYPOINT ["bash", "/app/deploy/docker-entrypoint.sh"]`. | `dev` mode `backend` |
| `prod` (default final stage) | `FROM runtime-base` | Copies `apps/backend` (including `alembic.ini`), `apps/lens`, `packages/shared`, `apps/frontend/dist` (from `frontend-build`), `hack/run-backend.sh`, `hack/storage-env.sh`, `hack/generate-self-signed-cert.sh`, `deploy/docker-entrypoint.sh`. Re-links editable packages (`--no-deps --no-build-isolation`), creates non-root `lens` (`useradd -m -d /home/lens -u 1000 -g 1000 lens`), pre-creates and `chown`s `/var/lib/lens`, `/var/cache/lens`, `/var/log/lens`, `/etc/lens/certs`, and `/home/lens`, sets `ENV LENS_DATA_DIR=/var/lib/lens`, `LENS_CACHE_DIR=/var/cache/lens`, `LENS_LOG_DIR=/var/log/lens`, `LLM_D_BENCH_DB_BOOTSTRAP_FILE=/var/lib/lens/db-bootstrap.json`, `LLM_D_BENCH_EMBEDDED_DB_DIR=/var/lib/lens/db/data`, switches to `USER lens`, declares `HEALTHCHECK`, sets `ENTRYPOINT ["bash", "/app/deploy/docker-entrypoint.sh"]`. | `default` mode `app`, `make image-build`, CI `container-build` |

#### Node Base Image Note

Current `deploy/Dockerfile:2` uses `node:26-alpine`, whereas `.github/workflows/ci-pr-checks.yaml:219`, `scripts/LensInstaller-Ubuntu-x86_64-online.sh`, and `.agents/skills/deployment/SKILL.md:73` standardize on Node 22 LTS. Standardizing `deploy/Dockerfile` on `node:22-alpine` aligns all environments on the LTS release (and remains overridable via `ARG NODE_IMAGE=node:22-alpine`).

#### Multi-Arch Kubernetes Tooling Assessment

| Tool | Included in `runtime-base`? | Rationale (verified against codebase) |
| --- | --- | --- |
| `kubectl` | **Yes** (`TARGETARCH` + SHA-256) | Core CLI fallback (`PRISM_KUBERNETES_BACKEND=cli`), `exec`, `port-forward`, `kubectl kustomize` (`deploy/guide_sources.py:263`, `apps/lens/lens/render.py:35`). Pinned via `ARG KUBECTL_VERSION=v1.36.0`. |
| `helm` | **Yes** (`TARGETARCH` + SHA-256) | Directly invoked by `apps/backend/src/llm_d_lens/cluster/operations.py`, `execution.py`, and `apps/lens/lens/render.py` / `guides.py`. Missing from current `deploy/Dockerfile`. Pinned via `ARG HELM_VERSION=v3.17.3` with per-arch SHA-256 checksum verification (`linux-amd64` / `linux-arm64`). |
| `istioctl` | **No** (downloaded on demand) | `apps/backend/src/llm_d_lens/model_service/gateway_providers.py:893` (`ensure_istioctl`) dynamically fetches the exact stack-pinned `istioctl` for `linux-${arch}` and caches it under `$LENS_CACHE_DIR/tools/istioctl/<version>/istioctl` (`/var/cache/lens`, persisted in `lens_cache`). Baking one static version adds bloat and is bypassed whenever the stack version changes. |
| `kustomize` | **No** (optional) | `apps/lens/lens/render.py:32-35` automatically falls back to `kubectl kustomize`, and `deploy/guide_sources.py:263` calls `kubectl kustomize` directly. |
| `openssl` | **Yes** (apt package) | Required for in-container self-signed certificate generation (`hack/generate-self-signed-cert.sh`) without depending on host `openssl`. |
| Cloud exec CLIs (`aws`, `gcloud`, `az`, `kubelogin`) | **No** | Large vendor-specific toolchains; supported via user-extended image pattern (Section 6.4). |

#### Preserving `apps/lens` Engine Isolation

Per `AGENTS.md` and [repository-layout.md](repository-layout.md), `apps/lens` (`llm-d-lens-engine`, `lens`/`llmd` CLI) must never import `llm_d_lens`, FastAPI, SQLAlchemy, or auth:

- `apps/lens` keeps its own `apps/lens/pyproject.toml` (`dependencies = ["PyYAML>=6,<7"]`) and is installed as a separate editable distribution (`pip install -e /app/apps/lens`) alongside `apps/backend`.
- No code in `apps/lens` is merged into `apps/backend`, and `apps/backend/pyproject.toml` is not altered to break standalone `apps/lens` installation.
- Verification continues running `pytest apps/lens/tests/test_boundary.py` inside the container image to guarantee zero reverse imports.

#### Non-Root Execution, Standalone `docker run`, and `pgserver` Compatibility

- All Lens containers run as non-root `USER lens` (`UID 1000`, `GID 1000` in `prod`; `LENS_UID:LENS_GID` in `dev`) with a real `/home/lens` directory (`useradd -m -d /home/lens`) required by `helm`, `kubectl`, `git`, and `openssh-client` (`ssh`).
- PostgreSQL's `initdb` and `postgres` refuse to execute as UID 0 (`root`). While `pgserver` attempts internal root handling, running as non-root `lens` eliminates root-ownership corruption on mounted volumes.
- To preserve the [repository-layout.md](repository-layout.md) standalone container contract (`docker run -p 8080:8080 <image>` serving the dashboard and API on `amd64`) while still enabling native `linux/arm64` multi-arch builds, `deploy/Dockerfile` defines `ARG INCLUDE_EMBEDDED_DB=auto`:
  - `auto` installs `apps/backend[embedded-db,ldap]` when `TARGETARCH=amd64`, and `apps/backend[ldap]` when `TARGETARCH=arm64` (because `pgserver>=0.1` has no `linux/aarch64` wheel on PyPI). Explicit `INCLUDE_EMBEDDED_DB=0` or `1` overrides auto-detection.
  - Docker Compose deployments (`default` and `dev` modes) **always** use the multi-arch `postgres:16-alpine` service (`LENS_DB_HOST=postgres`) for `--db-mode embedded` on **both** `amd64` and `arm64`, never invoking `pgserver` in Compose stacks.
  - For standalone `docker run` (when neither `LENS_DB_HOST` nor `LLM_D_BENCH_DATABASE_URL` is set), `deploy/docker-entrypoint.sh` falls back to `bootstrap_cli --mode embedded` using `LLM_D_BENCH_EMBEDDED_DB_DIR=/var/lib/lens/db/data`: this succeeds out of the box on `amd64` and prints a clear actionable error on `arm64` directing the operator to Compose (`bundled-db`) or `LLM_D_BENCH_DATABASE_URL`.
- Wiring existing `shutdown_embedded_postgres()` (`db/settings.py:327`) into `api/main.py`'s `@app.on_event("shutdown")` ensures clean `postmaster` teardown on `SIGTERM` for standalone `amd64` containers, `hack/lens-local.sh`, and bare-metal Ubuntu installs.
- As a future follow-up (outside Phase 1), migrating `apps/backend/pyproject.toml`'s `[embedded-db]` extra from unmaintained `pgserver>=0.1` to `pixeltable-pgserver` (which publishes `manylinux_aarch64` wheels) would enable standalone single-container `arm64` execution as well.

---

## 4. Detailed `default` Mode Design

### 4.1 Image Naming, Tagging, and Registry Convention

Default image reference template:

```text
${LENS_IMAGE_REGISTRY}/${LENS_IMAGE_REPO}:${LENS_IMAGE_TAG}
Default: ghcr.io/llm-d-incubation/llm-d-lens:latest
```

- Release installs pin `LENS_IMAGE_TAG=vX.Y.Z`; development snapshots use `latest` or commit-tagged images (e.g. `sha-<short>`).
- Operators override the complete reference with `--image <ref>` (`LENS_IMAGE`) or individual components with `--registry` and `--tag`.
- Pull policy defaults to `missing` on `install`/`start` (pull if not cached locally) and `always` on `lensctl upgrade`. Passing `--pull never` lets maintainers test locally built images without pushing to any registry.

#### 4.1.1 Phase 1 Manual Build and Registry Push Workflow (No CI)

Because CI image publishing is explicitly deferred past Phase 1, maintainers build and test `default` mode end-to-end using either of two manual workflows:

**Workflow A — Local single-arch test without a registry (fastest)**:

```bash
# 1. Build the production image locally for the host architecture
docker buildx build \
  --load \
  --target prod \
  --tag llm-d-lens:local \
  -f deploy/Dockerfile \
  .

# 2. Run the Docker installer in default mode against the local image
bash scripts/LensInstaller-Docker.sh \
  --mode default \
  --image llm-d-lens:local \
  --pull never \
  --install-dir "$HOME/lens-default-test"
```

**Workflow B — Full pull-path test via local registry or personal container registry**:

```bash
# Option B1: Ephemeral local loopback registry (exercises real docker compose pull)
docker run -d --name lens-local-registry -p 127.0.0.1:5000:5000 registry:2
docker buildx build \
  --push \
  --target prod \
  --tag localhost:5000/llm-d-lens:test \
  -f deploy/Dockerfile \
  .
bash scripts/LensInstaller-Docker.sh \
  --mode default \
  --image localhost:5000/llm-d-lens:test \
  --pull always \
  --install-dir "$HOME/lens-reg-test"

# Option B2: Multi-arch push to a personal or staging registry (amd64 + arm64)
docker buildx create --name lens-builder --use 2>/dev/null || docker buildx use lens-builder
docker buildx build \
  --platform linux/amd64,linux/arm64 \
  --push \
  --target prod \
  --tag ghcr.io/<org-or-user>/llm-d-lens:v0.1.0-rc1 \
  -f deploy/Dockerfile \
  .
```

### 4.2 `$INSTALL_DIR` File Layout and Persistent Volumes

Default `$INSTALL_DIR` is `$HOME/llm-d-lens` (overridable via `--install-dir`).

```text
$INSTALL_DIR/
├── .env                  # Mode 0600: Compose variables, ports, image ref, DB password/DSN, TLS settings
├── .lens-install.json    # Install metadata: mode, installer version, image ref & digest, timestamps
├── compose.yaml          # Materialized from installer heredoc (default mode) or repo deploy/compose.yaml
├── compose.kube.yaml     # Present only when --kube-mount-mode direct is requested
├── .lens-db-credentials.env # Only file left by `lensctl uninstall --purge` when the bundled DB is kept (mode 0600)
└── lensctl               # Mode 0755 executable lifecycle CLI
```

#### Named Volume Mapping Aligned with [storage-layout.md](storage-layout.md)

Compose project name (`COMPOSE_PROJECT_NAME`) defaults to `lens` for `$HOME/llm-d-lens`, or `lens-<slug>-<short-hash>` for custom `--install-dir` paths so multiple installations on the same host never collide on volumes or networks. Storing container-read TLS keys and staged kubeconfigs inside named volumes owned by `lens:lens` avoids Linux multi-user `EACCES` failures when the host user's UID differs from the pre-built image's UID `1000` (without weakening `0600` permissions or breaking `openssh-client` `/etc/passwd` lookups).

| Named Volume | Container Mount | Env Variable | Contents & Permissions |
| --- | --- | --- | --- |
| `<project>_lens_data` | `/var/lib/lens` (`app`/`backend` only) | `LENS_DATA_DIR=/var/lib/lens` | `artifacts/`, `metadata/`, `datasets/`, `credentials/` (`initial_admin.txt` mode `0600`, `master_key.json` mode `0600`, cluster kubeconfigs, `draft_hf_tokens/`), `kube/config` (optional staged kubeconfig, mode `0600`), plus `db-bootstrap.json` (`LLM_D_BENCH_DB_BOOTSTRAP_FILE=/var/lib/lens/db-bootstrap.json`, mode `0600`). |
| `<project>_lens_certs` | `/etc/lens/certs:ro` (`app`, `backend`, `frontend`) | `TLS_CERT_FILE`, `TLS_KEY_FILE` | `prism.crt` (`0644`), `prism.key` (`0600`), optional `ca.crt` (`0644`), owned by `lens:lens`. Kept separate from `lens_data` so `frontend` in `dev` mode can serve HTTPS without ever mounting `lens_data` credentials. |
| `<project>_lens_cache` | `/var/cache/lens` | `LENS_CACHE_DIR=/var/cache/lens` | `tmp/` (`LENS_SCRATCH_DIR`), `tmp/runtime/` (`LENS_RUNTIME_DIR`), `tools/istioctl/`, `helm-charts/`, `guide-sources/`, `repos/`, `backends/`, `tokenizers/`. Safe to prune. |
| `<project>_lens_logs` | `/var/log/lens` | `LENS_LOG_DIR=/var/log/lens` | File-backed service logs (`service/`). Container stdout/stderr is also captured by Docker and exposed via `lensctl logs`. |
| `<project>_lens_pgdata` | `/var/lib/postgresql/data` (on `postgres`) | `PGDATA` | Bundled PostgreSQL cluster files (`DB_MODE=embedded` only). Separate volume guarantees `--keep-db` / `--purge-db` independence from `--keep-data` / `--purge`. PostgreSQL applies `POSTGRES_PASSWORD` only on first initialization, so the volume stays bound to its original password. |

#### `credentials/initial_admin.txt` Access Model

`apps/backend/src/llm_d_lens/auth/bootstrap.py:58-70` writes the generated first-run admin password to `<LENS_DATA_DIR>/credentials/initial_admin.txt` with mode `0600` (and deletes it once the password is changed). The startup banner logs only the file path, never the password. Because `/var/lib/lens` lives in a Docker named volume, `lensctl start` prints:

```text
[lensctl] Initial administrator credentials are stored inside container lens-app-1 (service 'app') at /var/lib/lens/credentials/initial_admin.txt (mode 0600).
[lensctl] View once with: /path/to/lensctl admin-credentials
```

In `dev` mode, it prints the `backend` container instead (e.g., `lens-backend-1 (service 'backend')`). `lensctl admin-credentials` executes `docker compose exec -T app cat /var/lib/lens/credentials/initial_admin.txt` (or `backend` in `dev` mode) directly to the operator's terminal without copying secrets to world-readable host files or container logs.

### 4.3 Database Bootstrap and Schema Migration Contract (Critical Boot Path)

Inspecting `apps/backend/src/llm_d_lens/db/bootstrap_cli.py:104` and `system_router.py:110-126` revealed a critical interaction:

- If `LLM_D_BENCH_DATABASE_URL` or `LLM_D_BENCH_DB_MODE` is present in the process environment, `get_database_status().configured` returns `True` immediately, causing `python -m llm_d_lens.db.bootstrap_cli` (called by `hack/run-backend.sh:17`) to skip `_create_tables()`. On a brand-new empty PostgreSQL container, `uvicorn` would immediately crash in `_auth_startup()` with missing tables.
- Furthermore, the baseline auth migration (`9c1f0a7b4d22_create_auth_tables.py:12`) is stamp-only because fresh schemas are created via `Base.metadata.create_all()`, while subsequent schema changes apply via `alembic upgrade head`.

**Container entrypoint (`deploy/docker-entrypoint.sh`) contract**:

1. Set `LLM_D_BENCH_DB_BOOTSTRAP_FILE=/var/lib/lens/db-bootstrap.json`. Do **not** set `LLM_D_BENCH_DATABASE_URL` or `LLM_D_BENCH_DB_MODE` in the runtime environment when using bootstrap-managed configuration (mirroring `LensInstaller-Ubuntu-x86_64-online.sh`).
2. **First-time initialization** (when `/var/lib/lens/db-bootstrap.json` does not exist and no external override `LLM_D_BENCH_DATABASE_URL` was explicitly injected by an operator):
   - **Compose-managed or external DB (`LENS_DB_HOST` set)**:
     - Wait for DB TCP readiness (up to 30s; `postgres` is already healthchecked by Compose).
     - Run `python -m llm_d_lens.db.bootstrap_cli --mode external --engine "$LENS_DB_ENGINE" --host "$LENS_DB_HOST" --port "$LENS_DB_PORT" --dbname "$LENS_DB_NAME" --username "$LENS_DB_USER" --password "$LENS_DB_PASSWORD"` (where `LENS_DB_HOST=postgres`, `LENS_DB_PORT=5432` for `--db-mode embedded`, or user-supplied values for `--db-mode external`). Note: `bootstrap_cli.py:38-41` must pass `safe=""` to `urllib.parse.quote` so passwords containing `/` do not corrupt the generated DSN (included in Section 8.3).
     - This probes connectivity, creates all tables via `_create_tables()`, and atomically writes `/var/lib/lens/db-bootstrap.json` (tightened to mode `0600`).
     - Stamp Alembic from `/app/apps/backend`: `(cd /app/apps/backend && alembic -c alembic.ini stamp head)` (and update `apps/backend/alembic.ini:8,21` to use `%(here)s/src/...` in Section 8.3 so `alembic -c /app/apps/backend/alembic.ini` also succeeds from any working directory).
   - **Standalone `docker run` fallback (`LENS_DB_HOST` and `LLM_D_BENCH_DATABASE_URL` both unset)**:
     - Run `python -m llm_d_lens.db.bootstrap_cli --mode embedded` against `LLM_D_BENCH_EMBEDDED_DB_DIR=/var/lib/lens/db/data` (works out of the box on `amd64`; on `arm64`, prints an actionable error directing the operator to Compose or `LLM_D_BENCH_DATABASE_URL`), then stamp Alembic head.
3. **Existing database on restart or `upgrade`** (when `/var/lib/lens/db-bootstrap.json` already exists):
   - On `lensctl upgrade` (or when `LENS_AUTO_MIGRATE=1`), run `(cd /app/apps/backend && alembic -c alembic.ini upgrade head)` before starting `uvicorn`.
   - On normal `start`/`restart`, skip destructive mutations; `hack/run-backend.sh:17` calls `bootstrap_cli`, which sees `db-bootstrap.json` and returns `0` immediately.
4. **Power-user direct DSN override**: If an operator intentionally sets `LLM_D_BENCH_DATABASE_URL` directly (bypassing the installer wizard), the entrypoint checks whether `alembic_version` or core tables exist via a small SQLAlchemy inspection snippet before deciding between initial table creation + stamp vs `alembic upgrade head`.
5. **External non-PostgreSQL drivers**: For `--db-mode external` with `mysql`, `oracle`, or `mssql`, remind the operator that PostgreSQL is the fully verified dialect (`db/settings.py:9-15`) and experimental non-PostgreSQL drivers (`apps/backend[mysql|oracle|mssql]`) require a custom image build or `dev` mode extra.

### 4.4 HTTPS/TLS, `PRISM_MCP_URL`, and Healthchecks

- **Certificate generation and BYO import**:
  - When `ENABLE_HTTPS=1` (default) and no `--tls-cert`/`--tls-key` was provided, the installer generates a self-signed certificate directly into the `lens_certs` named volume (`/etc/lens/certs/prism.crt`, `/etc/lens/certs/prism.key` mode `0600`, owned by `lens:lens`) via a one-shot container running `hack/generate-self-signed-cert.sh` (using the image's `openssl`, so host `openssl` is not needed and Linux non-`1000` UID mismatches never occur). SANs always include `DNS:localhost`, `IP:127.0.0.1`, the detected host LAN IP / `--tls-host`, and (in `dev` mode) `DNS:backend`.
  - When `--tls-cert` and `--tls-key` (and optional `--tls-ca-file`) are provided on the host, the installer streams their contents via stdin into a one-shot container (`docker compose run --rm -T --no-deps --volume <project>_lens_certs:/etc/lens/certs:rw ...`) under `umask 077`, writing `prism.crt` (`0644`) and `prism.key` (`0600`) owned by `lens:lens`.
- **Self-call MCP wiring**: `deploy/docker-entrypoint.sh` sets `TLS_CERT_FILE=/etc/lens/certs/prism.crt` and `TLS_KEY_FILE=/etc/lens/certs/prism.key` when HTTPS is enabled. `hack/run-backend.sh:21-29` automatically exports:
  - `PRISM_MCP_CA_FILE=/etc/lens/certs/prism.crt`
  - `PRISM_MCP_URL=https://127.0.0.1:${BACKEND_PORT}/api/assistant/mcp`
  Because `127.0.0.1` is included in the certificate SAN and `PRISM_MCP_CA_FILE` points to the self-signed cert, internal MCP self-calls validate TLS cleanly without disabling verification.
- **Gateway `ext_authz` TLS setting**: Mirrors `LensInstaller-Ubuntu-x86_64-online.sh:1196-1199`: defaults `LENS_MODEL_GATEWAY_AUTHZ_TLS_INSECURE=1` only when using auto-generated self-signed TLS (with the security warning from `installation.mdx:96`), `0` for plain HTTP or custom CA-signed certificates, and always overridable in `.env`.
- **Container `HEALTHCHECK`**:
  - Inside `app`/`backend`, healthcheck probes `${SCHEME}://127.0.0.1:${BACKEND_PORT}/api/health` using `curl -fsS --max-time 3` with `--cacert "$TLS_CERT_FILE"` when HTTPS is active (interval `15s`, timeout `5s`, start_period `25s`, retries `5`).
  - `lensctl start` additionally waits until both `/api/health` and `/api/config` return HTTP 200 before declaring readiness.

### 4.5 Lifecycle Behavior: `upgrade` and `uninstall`

#### `lensctl upgrade` (`default` mode)

1. Capture current running image reference and repo digest from `docker inspect` (saved as rollback target).
2. Update `LENS_IMAGE` / `LENS_IMAGE_TAG` in `.env` if `--image` or `--tag` was supplied.
3. Pull target image (`docker compose pull app`).
4. Ensure `postgres` is healthy (if `bundled-db` profile is active) and run `docker compose run --rm --no-deps --workdir /app/apps/backend --entrypoint alembic app -c alembic.ini upgrade head`. If migration fails, abort without touching the running `app` container (and print backup/restore guidance).
5. Recreate `app` (`docker compose up -d --no-deps --force-recreate app`). All named volumes (`lens_data`, `lens_certs`, `lens_cache`, `lens_logs`, `lens_pgdata`) remain intact.
6. Wait for `/api/health` and `/api/config`. On success, update `.lens-install.json`. On readiness failure, print container logs and the exact rollback command referencing the previous image digest.

#### `lensctl uninstall`

Mirrors `scripts/LensInstaller-Ubuntu-x86_64-online.sh:1298-1350` safe-by-default semantics:

1. Interactive mode prompts separately for:
   - App data & config (`--keep-data` default `[Y/n]` vs `--purge`).
   - Bundled database volume (only prompted when `DB_MODE=embedded`; external DBs are never modified). After keeping app data, the prompt is "delete?" with default `[y/N]` (`--keep-db`). After choosing purge, it defaults to `[Y/n]` (`--purge-db`), because purging deletes the `.env` password and the `lens_data` master key that the database depends on.
2. Non-interactive (`-y`/`--yes` or no TTY) defaults to keeping both data and DB unless `--purge` and/or `--purge-db` are explicitly passed.
3. Runs `docker compose down` (stops and removes containers and the Compose network, preserving volumes).
4. Conditionally removes:
   - On `--purge`: `docker volume rm <project>_lens_data <project>_lens_certs <project>_lens_cache <project>_lens_logs` and removes `$INSTALL_DIR` (after safety check refusing `/`, `$HOME`, or active git working tree).
   - On `--purge-db` (embedded only): `docker volume rm <project>_lens_pgdata`.
   - On `--purge` while the bundled database is kept (embedded mode without `--purge-db`, including `--purge -y`): keeps `<project>_lens_data` as well, because its `credentials/master_key.json` decrypts provider secrets stored in the database and its `db-bootstrap.json` holds the database DSN. Removes `lens_certs`, `lens_cache`, and `lens_logs`, first writes `$INSTALL_DIR/.lens-db-credentials.env` (mode `0600`: `COMPOSE_PROJECT_NAME`, `DB_NAME`, `DB_USER`, `DB_EMBEDDED_PASSWORD`), then deletes everything else in `$INSTALL_DIR`. It prints the `docker volume rm` and `rm -rf` commands that remove the kept state.
   - On `--remove-images`: removes the Lens image(s) referenced by `.env` (leaves base `postgres:16-alpine` unless unused).

#### Reinstalling over existing embedded database volumes

Before cloning, pulling, building, or writing any file, the installer checks (embedded mode only) whether `<project>_lens_pgdata` or `<project>_lens_data` already exists for the target directory (same directory means same project name):

1. An explicitly supplied `--db-embedded-password` / `DB_EMBEDDED_PASSWORD` always wins; it must be the original password (a warning notes any difference from the kept file).
2. Otherwise the password from `$INSTALL_DIR/.lens-db-credentials.env` is reused, and `DB_USER` is restored from it. `validate_install_dir` treats a directory holding only that file as empty. The file is removed once `.env` is written. The final summary reports a reused password and never shows the "generated a random password" message for it.
3. Otherwise the password is unknown. Silent installs fail with the exact `docker volume rm -- <volumes>` command and a hint to pass the original password. Interactive installs offer: enter the original password (hidden), delete the listed volumes after a second `[y/N]` confirmation, or abort (default). Passwords are never printed.

When `lens_pgdata` exists without `lens_data`, the installer warns that provider secrets stored in that database can no longer be decrypted (a new master key is generated) and must be entered again. A complete earlier `$INSTALL_DIR/.env` is never read for the password: `validate_install_dir` refuses any other non-empty directory, so `lensctl start` remains the way to restart a kept installation.

---

## 5. Detailed `dev` Mode Design

### 5.1 Source Acquisition: Fresh Clone vs Existing Checkout

`dev` mode supports two workflows:

1. **Managed clone (`--mode dev [--repo URL] [--ref REF]`)**:
   - Clones `LENS_REPO_URL` (default `https://github.com/llm-d-incubation/llm-d-lens.git`) at `LENS_REPO_REF` (default `main`) into `$INSTALL_DIR/src`.
   - Records `"sourceManaged": true` and `LENS_SOURCE_DIR=$INSTALL_DIR/src` in `.lens-install.json` and `.env`.
   - `lensctl upgrade` checks `git status --porcelain` (aborting if dirty) before running `git pull --ff-only`, rebuilding changed layers, and migrating.
2. **Existing local checkout (`--mode dev --source-dir /path/to/repo`)**:
   - If the user runs `scripts/LensInstaller-Docker.sh --mode dev` from inside an existing Lens repository (detected by presence of `package.json`, `apps/backend/pyproject.toml`, and `apps/lens/pyproject.toml`) without `--source-dir`, interactive mode offers to reuse `$PWD` as `LENS_SOURCE_DIR` (default Y) while keeping Compose state/env in `$INSTALL_DIR` (default `$HOME/llm-d-lens-dev` when `$INSTALL_DIR` would collide with `$PWD`, or `$INSTALL_DIR` if separate).
   - Records `"sourceManaged": false`. `lensctl upgrade` never runs `git pull` on an unmanaged checkout unless `--pull-source` is explicitly passed, and `lensctl uninstall --purge` **never deletes** an unmanaged `LENS_SOURCE_DIR`.

### 5.2 Dev Image Build Caching

Rebuilding dev images must stay fast (seconds, not minutes) by separating dependency installation from source code:

- **`frontend-deps` -> `frontend-dev`**:
  - Copies only `package.json`, `package-lock.json`, `docs/site/package.json`, `apps/frontend/package.json`, and `packages/shared/package.json`, then runs `npm ci --ignore-scripts`.
  - Any edit to React/TypeScript/JS/CSS source never invalidates `npm ci`.
- **`runtime-base` -> `backend-dev`**:
  - `runtime-base` copies only `apps/backend/pyproject.toml`, `apps/lens/pyproject.toml`, and `apps/lens/README.md` plus minimal placeholder package stubs (`__init__.py`) into `/app/apps/backend/src/llm_d_lens/` and `/app/apps/lens/lens/`, then installs production dependencies into `/opt/lens-venv` (`-e "/app/apps/backend[ldap]"` — or `[embedded-db,ldap]` on `amd64` when `INCLUDE_EMBEDDED_DB=auto` — and `-e "/app/apps/lens"`).
  - `backend-dev` (`FROM runtime-base`) adds `watchfiles` and `[dev]` extras (`pip install --no-cache-dir watchfiles -e "/app/apps/backend[dev]" -e "/app/apps/lens[dev]"`), so `prod` never ships `pytest`, `ruff`, or `watchfiles`.
  - Because setuptools uses PEP 660 editable installs (`__editable__.*.pth` and `*.dist-info` written inside `/opt/lens-venv/lib/python3.12/site-packages/`), all third-party wheels and console scripts (`lens`, `llmd`) are cached strictly on `pyproject.toml` changes.
  - Editing Python source files never busts the `pip install` layer.

### 5.3 Bind-Mount Isolation (Preventing `node_modules` and `.venv` Shadowing)

Mounting the entire host repository onto `/app` breaks cross-OS Docker development because host `node_modules/` (e.g., macOS Mach-O binaries or missing Linux Rollup/Tailwind native bindings) and host `.venv/` (host Python symlinks) would overwrite the container's Linux dependencies.

**Concrete isolation mechanism — Targeted Subdirectory Mounts + Out-of-Tree Virtualenv**:

1. **Python virtualenv lives outside `/app` at `/opt/lens-venv`**:
   - `ENV PATH="/opt/lens-venv/bin:$PATH"` and `ENV PYTHON_BIN="/opt/lens-venv/bin/python"`.
   - `hack/run-backend.sh:5-6` checks `if [[ -x "${PYTHON_BIN:-}" ]]` before checking `$ROOT_DIR/.venv/bin/python`, guaranteeing `/opt/lens-venv/bin/python` is always selected.
   - Because PEP 660 `.dist-info` and editable `.pth` files reside in `/opt/lens-venv/lib/python3.12/site-packages/`, bind-mounting host source over `/app/apps/backend` and `/app/apps/lens` never clobbers editable metadata and never writes `.egg-info` clutter into the host checkout at runtime.
2. **Targeted bind mounts on `backend` (`deploy/compose.dev.yaml`)**:
   ```yaml
   volumes:
     - "${LENS_SOURCE_DIR}/apps/backend:/app/apps/backend"
     - "${LENS_SOURCE_DIR}/apps/lens:/app/apps/lens"
     - "${LENS_SOURCE_DIR}/packages/shared:/app/packages/shared"
     - "${LENS_SOURCE_DIR}/hack:/app/hack:ro"
     - lens_data:/var/lib/lens
     - lens_certs:/etc/lens/certs:ro
     - lens_cache:/var/cache/lens
     - lens_logs:/var/log/lens
   ```
   - Host `.venv/` and host `node_modules/` are never mounted into `backend`.
   - `Path(__file__).resolve().parents[5]` in `api/web.py:43`, `model_catalog/service.py:18`, and `playground/chat.py:284` continues resolving `/app/packages/shared/src/catalog/...` to the live host-mounted `packages/shared`.
3. **Targeted bind mounts on `frontend` (`deploy/compose.dev.yaml`)**:
   ```yaml
   volumes:
     - "${LENS_SOURCE_DIR}/apps/frontend/src:/app/apps/frontend/src"
     - "${LENS_SOURCE_DIR}/apps/frontend/public:/app/apps/frontend/public"
     - "${LENS_SOURCE_DIR}/apps/frontend/index.html:/app/apps/frontend/index.html"
     - "${LENS_SOURCE_DIR}/apps/frontend/vite.config.js:/app/apps/frontend/vite.config.js"
     - "${LENS_SOURCE_DIR}/apps/frontend/tailwind.config.js:/app/apps/frontend/tailwind.config.js"
     - "${LENS_SOURCE_DIR}/apps/frontend/tsconfig.json:/app/apps/frontend/tsconfig.json"
     - "${LENS_SOURCE_DIR}/apps/frontend/package.json:/app/apps/frontend/package.json:ro"
     - "${LENS_SOURCE_DIR}/packages/shared:/app/packages/shared"
     - "${LENS_SOURCE_DIR}/package.json:/app/package.json:ro"
     - "${LENS_SOURCE_DIR}/package-lock.json:/app/package-lock.json:ro"
     - "${LENS_SOURCE_DIR}/tsconfig.base.json:/app/tsconfig.base.json:ro"
     - "${LENS_SOURCE_DIR}/eslint.config.js:/app/eslint.config.js:ro"
     - lens_certs:/etc/lens/certs:ro
   ```
   - Container `/app/node_modules` (built by `npm ci --ignore-scripts` in `frontend-deps`) is **never mounted over** and requires no stale anonymous-volume workaround at `/app/node_modules`.
   - Mounting `apps/frontend`'s tracked children directly instead of mounting `apps/frontend` + a nested sub-volume avoids creating a `root:root`-owned `apps/frontend/node_modules` directory on Linux hosts (which would break host `npm install` and `hack/lens-local.sh clean --hard`) while guaranteeing any host-local `apps/frontend/node_modules` can never enter the container.
   - Workspace symlinks created by `npm ci` (`/app/node_modules/@repo/shared -> ../../packages/shared` and `/app/node_modules/@repo/frontend -> ../../apps/frontend`) resolve directly into the live bind-mounted host files. Edits to `apps/frontend/src/*` and `packages/shared/src/*.js` trigger Vite HMR immediately.
   - `frontend` mounts only `lens_certs:/etc/lens/certs:ro` (never `lens_data`), keeping backend credentials isolated from the Node dev server.
4. **Detecting dependency manifest changes (`package-lock.json` / `pyproject.toml`)**:
   - On container start and during `lensctl status` / `lensctl doctor`, the entrypoint compares SHA-256 hashes of the mounted `package-lock.json`, `apps/backend/pyproject.toml`, and `apps/lens/pyproject.toml` against `/opt/lens-frontend-deps.sha256` and `/opt/lens-python-deps.sha256` baked at build time.
   - If a manifest has drifted, the container logs a clear banner (`Manifest changed — run 'lensctl rebuild backend|frontend' to refresh container dependencies`) without silently failing or running slow network installs on every restart. Running `lensctl rebuild` executes a cached `docker compose build` that only re-runs the changed dependency layer.

### 5.4 Live Reload Wiring (Frontend HMR, Backend Reload, and DB Isolation)

#### Frontend (Vite HMR)

`apps/frontend/vite.config.js` already supports `VITE_HOST`, `VITE_PORT`, `TLS_CERT_FILE`, `TLS_KEY_FILE`, `VITE_API_PROXY_TARGET`, and `VITE_AUTH_PROXY_TARGET`. In `dev` mode Compose runs `frontend-dev` from `WORKDIR /app` via `./node_modules/.bin/vite apps/frontend` (matching `hack/lens-local.sh:1299`) with:

- `VITE_HOST=0.0.0.0`
- `VITE_PORT=${FRONTEND_PORT}` (default `5173`, published `${FRONTEND_PORT}:${FRONTEND_PORT}`)
- `VITE_API_PROXY_TARGET=${SCHEME}://backend:${APP_PORT}`
- `VITE_AUTH_PROXY_TARGET=${SCHEME}://backend:${APP_PORT}`
- `TLS_CERT_FILE=/etc/lens/certs/prism.crt` and `TLS_KEY_FILE=/etc/lens/certs/prism.key` from the shared read-only `lens_certs` volume when `ENABLE_HTTPS=1` (matching `hack/lens-local.sh:1298`).

Minimal backward-compatible additions to `apps/frontend/vite.config.js` (4-6 lines, no behavior change when unset):

- **Cross-OS file watching**: Support `VITE_USE_POLLING=1` (`watch.usePolling = true`, `interval: Number(process.env.VITE_POLL_INTERVAL) || 300`). Default `0` (fast native `inotify` / VirtioFS FSEvents on Linux, Docker Desktop macOS VirtioFS, OrbStack, and WSL2 ext4). Auto-set to `1` only when the installer detects non-inotify mounts (WSL2 `/mnt/*` or Colima sshfs).
- **HMR WebSocket port/host**: Because `${FRONTEND_PORT}` is published 1:1 (`5173:5173`), browser HMR WebSockets (`ws://` or `wss://`) connect directly without custom configuration. Optional `VITE_HMR_HOST` and `VITE_HMR_CLIENT_PORT` env hooks cover SSH port-forwarding or reverse-proxy setups.

#### Backend (`uvicorn --reload` + Editable `apps/backend` and `apps/lens`)

- `backend-dev` runs `hack/run-backend.sh` with `BACKEND_RELOAD=1` and `BACKEND_RELOAD_DIRS="/app/apps/backend/src,/app/apps/lens/lens"`, translating to:
  ```bash
  uvicorn llm_d_lens.api:app \
    --host 0.0.0.0 --port "$BACKEND_PORT" \
    --timeout-keep-alive 120 \
    --reload \
    --reload-dir /app/apps/backend/src \
    --reload-dir /app/apps/lens/lens
  ```
- Scoping `--reload-dir` strictly to `/app/apps/backend/src` and `/app/apps/lens/lens` prevents watching unrelated directories or cache files and ensures edits to either `llm_d_lens` or the `lens` engine trigger immediate reload.
- `watchfiles` (installed in `backend-dev`) provides low-CPU Rust-backed watching and honors `WATCHFILES_FORCE_POLLING=true` when `VITE_USE_POLLING=1` is active on non-inotify mounts.
- **No embedded PostgreSQL restart storms**: Because `dev` mode runs PostgreSQL in the dedicated `postgres` container (`bundled-db` profile) or an external DB, `uvicorn --reload` recycles only the stateless Python ASGI worker (~0.5s) while PostgreSQL maintains continuous uptime and persistent connection handling with zero `postmaster.pid` lock races.

### 5.5 Host UID/GID File Ownership Handling

| Host Environment | Bind-Mount Ownership Behavior | Installer Handling |
| --- | --- | --- |
| **macOS** (Docker Desktop / OrbStack / Colima) | VM file-sharing layer (VirtioFS / gRPC-FUSE) transparently translates container UID `1000` <-> host macOS user. | Use default `LENS_UID=1000`, `LENS_GID=1000`. Zero extra steps. |
| **Windows WSL2** (Docker Desktop) | WSL2 Linux user is typically UID `1000`; Docker Desktop maps ownership transparently. | Pass `LENS_UID=$(id -u)`, `LENS_GID=$(id -g)` (typically `1000:1000`). |
| **Linux** (native Docker Engine) | Bind mounts expose raw numeric UID/GID; mismatch causes root/1000-owned `__pycache__` files on host or `EACCES` reading host files. | In `dev` mode, installer passes `--build-arg LENS_UID=$(id -u) --build-arg LENS_GID=$(id -g)` (guarded against UID 0) so container user `lens` owns files with the exact host developer UID/GID. |
| **Linux Rootless Docker** | Container UID `0` maps to host user; non-zero UIDs map to subordinate UIDs (`/etc/subuid`). | Detect rootless mode via `docker info --format '{{.SecurityOptions}}' \| grep -q rootless`. Document subuid behavior and keep `LENS_UID=1000` with `userns_mode: keep-id` note or container-owned volumes. |

---

## 6. Host and Kubernetes Connectivity from Containers

### 6.1 How Lens Uses Kubeconfigs

Lens connects to Kubernetes clusters through two distinct paths:

1. **Cluster Registry (UI-uploaded kubeconfigs)**: Operators register clusters through the Lens Web UI; Lens stores kubeconfigs inside `$LENS_DATA_DIR/credentials/clusters/` (`lens_data` volume). For **remote/LAN clusters**, this works automatically in Docker with **no host `~/.kube` mount required**. For **local `kind`/`k3d`/`minikube` clusters** whose host kubeconfig points to `https://127.0.0.1:<port>`, uploading the raw host kubeconfig in the UI hits container loopback isolation and `apps/backend/src/llm_d_lens/cluster/egress.py:236` (`loopback` block); operators instead either (a) attach Lens with `--docker-network kind` and upload `kind get kubeconfig --internal`, or (b) run `lensctl kubeconfig export --rewrite-localhost` and paste/upload the output into the Web UI.
2. **Host kubeconfig sync (opt-in, for `lens`/`llmd` CLI and pre-configured local contexts)**: Enabled via `--mount-kube` (or interactive prompt). Streams the flattened kubeconfig into `/var/lib/lens/kube/config` (mode `0600`, owned by `lens:lens` inside `lens_data`) and sets `KUBECONFIG=/var/lib/lens/kube/config`.

#### Staged Volume Sync vs Direct Read-Only Mount

Host kubeconfigs frequently break inside containers for three reasons:
1. External file references (`certificate-authority: /Users/alice/.minikube/ca.crt`, `client-certificate`, `client-key`, or relative paths) do not exist at those paths inside the Linux container.
2. On Linux in `default` mode (pre-built image with UID `1000`), a host `~/.kube/config` with mode `0600` owned by UID `1001` raises `EACCES` when bind-mounted directly.
3. Local clusters (`kind`, `k3d`, `minikube`) specify `server: https://127.0.0.1:<port>`, which resolves to the container's own loopback rather than the host.

**Default strategy (`lensctl kubeconfig sync`)**:
- When `--mount-kube` is enabled, the installer (and `lensctl kubeconfig sync`) flattens host `$KUBECONFIG` via `kubectl config view --flatten --raw` (using host `kubectl` when present, or a lightweight container-side stdin flattener when all files are already inline) and streams the result over stdin into `docker compose run --rm -T --no-deps` under `umask 077`, writing `/var/lib/lens/kube/config` (mode `0600`, owned by `lens:lens` inside `lens_data`).
- Flattening embeds referenced CA/client certs inline as `*-data` base64 fields, solves Linux non-`1000` UID `EACCES` errors without weakening file permissions, and never mutates the user's real `~/.kube/config`.
- Advanced users whose host UID matches `1000` (or who run Docker Desktop/OrbStack) and rely on live-updating kubeconfigs with self-contained inline certs can select `--kube-mount-mode direct` to bind-mount `${HOST_KUBECONFIG}:/etc/lens/kube/config:ro` via `compose.kube.yaml`.

### 6.2 Local Clusters (`kind`, `k3d`, `minikube`): Networking, TLS SAN, and Egress Policy

Every `app` and `backend` container includes:

```yaml
extra_hosts:
  - "host.docker.internal:host-gateway"
```

This makes `host.docker.internal` resolve across **macOS**, **Windows WSL2**, and **Linux** (Docker 20.10+). However, connecting to local clusters involves **three distinct traps** that the design addresses explicitly:

| Trap | Root Cause | Solution in This Design |
| --- | --- | --- |
| **1. Linux loopback binding** | On macOS/WSL2 Docker Desktop, `host.docker.internal` forwards to host `127.0.0.1`. On native Linux, `host.docker.internal` resolves to the Docker bridge gateway IP (`172.17.0.1`), which cannot reach a `kind`/`k3d` API server bound solely to `127.0.0.1:<port>`. | **Preferred for `kind`/`k3d` on Linux**: Attach Lens to the cluster's Docker network (`--docker-network kind` / `k3d-<name>`) and import the internal kubeconfig (`kind get kubeconfig --internal`, dialing `https://<cluster>-control-plane:6443`). **Alternative**: Opt-in Linux host-networking override (`deploy/compose.hostnet.yaml`) or bind the cluster API server to `0.0.0.0`. |
| **2. TLS certificate SAN mismatch** | Rewriting `https://127.0.0.1:<port>` to `https://host.docker.internal:<port>` causes x509 hostname verification failure because `kind`/`k3d`/`minikube` API server certs list `127.0.0.1`, `localhost`, and container/node names in SANs — not `host.docker.internal`. | When `--kube-rewrite-localhost` rewrites `127.0.0.1`/`localhost` -> `host.docker.internal` in the staged copy, it also sets `tls-server-name: localhost` on that cluster entry (preserving full CA verification, never setting `insecure-skip-tls-verify: true`). Note: `kubectl` honors `tls-server-name` natively; for Python `kubernetes.aio` 36.0.3 (`infrastructure/kubernetes/auth.py`), Phase 2 verification tests `tls-server-name` SNI/SAN behavior and documents `--docker-network kind` (where the control-plane hostname is already in the SAN) as the zero-caveat path for `kind`/`k3d`. |
| **3. Lens kubeconfig egress policy** | `apps/backend/src/llm_d_lens/cluster/egress.py:224-240` blocks `loopback` (`127.0.0.1`, `::1`, `localhost`) and `link-local` API servers by default unless allowlisted via `LENS_KUBECONFIG_EGRESS_ALLOWLIST` (cloud metadata IPs are always blocked). | `host.docker.internal` resolves to a private RFC1918 IP (e.g. `192.168.65.254` or `172.17.0.1`), which passes `egress.py` automatically. When using Linux `network_mode: host` with `127.0.0.1`, operators must explicitly set `LENS_KUBECONFIG_EGRESS_ALLOWLIST=127.0.0.1,localhost` in `.env` (never set by default). |

### 6.3 External Host-Local Databases, Callbacks, and Port-Forward Tunnels

- **Host-local external database**: If an operator specifies `--db-mode external --db-host 127.0.0.1` (or `localhost`), the installer detects that loopback inside the container points to the container itself and offers to substitute `host.docker.internal` (reminding Linux operators that the host PostgreSQL `listen_addresses` and `pg_hba.conf` must permit the Docker bridge subnet).
- **Cluster-to-Lens callbacks (`LENS_PUBLIC_HOST`)**: `apps/backend/src/llm_d_lens/infrastructure/network/hostinfo.py:30-45` uses `local_outbound_ip()` to suggest the Lens address for cluster Gateway `ext_authz` callbacks. Inside a bridged container, `local_outbound_ip()` returns the container's unreachable private bridge IP (`172.x.x.x`). The installer detects the host's LAN IP (or accepts `--public-host`) and writes `LENS_PUBLIC_HOST=<host-ip>` to `.env`, which `hostinfo.py:37` already prioritizes first.
- **Background `kubectl port-forward` tunnels**: `apps/backend/src/llm_d_lens/infrastructure/kubernetes/__init__.py:58` allocates dynamic local ports in `18000-18999` for background `kubectl port-forward` tunnels (e.g., Model Service Gateway exposure when no `LoadBalancer`/`NodePort` is configured). Inside a bridged container, those ports bind inside the container network namespace and are not automatically published to the host; operators who rely on direct external clients reaching Gateway tunnels should prefer cluster `NodePort`/`LoadBalancer` exposure, publish a small range via `compose.override.yaml`, or use Linux `network_mode: host`.

### 6.4 Cloud Auth Exec Plugins and Corporate CA Bundles

- **Exec credential plugins**: `apps/backend/src/llm_d_lens/infrastructure/kubernetes/auth.py:50-127` (`_SafeExecLoader`) executes kubeconfig `user.exec.command` directly inside the backend container with `stdin=DEVNULL` and a 15-second timeout (`interactiveMode: Always` is rejected). Host binaries (and macOS binaries) cannot be executed inside the Linux container.
  - **Supported path**: Static service-account tokens, client certificates, and OIDC refresh configs work directly. For cloud exec plugins (`gke-gcloud-auth-plugin`, `aws eks get-token`, `kubelogin`), operators extend the base image via a thin local `Dockerfile` (`FROM ghcr.io/llm-d-incubation/llm-d-lens:<tag>` installing the cloud CLI) and mount cloud credentials read-only (`~/.config/gcloud:/home/lens/.config/gcloud:ro` or `~/.aws:/home/lens/.aws:ro`) through `$INSTALL_DIR/compose.override.yaml`.
- **Custom/corporate CA bundles**: Operators behind TLS-inspecting proxies can bind-mount a corporate CA bundle and set `SSL_CERT_FILE` / `REQUESTS_CA_BUNDLE` / `NODE_EXTRA_CA_CERTS` in `.env` (alongside standard `HTTP_PROXY`, `HTTPS_PROXY`, `NO_PROXY`, which Compose forwards into build args and runtime containers).

---

## 7. Security, Hardware Neutrality, and Compatibility

### 7.1 Container and Secret Hardening

- **Non-root execution**: All Lens containers run as non-root `USER lens`. Compose sets `security_opt: ["no-new-privileges:true"]` and `cap_drop: ["ALL"]` on `app`, `backend`, and `frontend` (`uvicorn`, `vite`, `kubectl`, `helm`, and `ssh` require zero Linux capabilities).
- **No privileged host mounts**: Never mount `/var/run/docker.sock`, `/`, or `$HOME`. Host mounts are strictly opt-in and minimal (targeted source paths in `dev` mode only, and optional direct kubeconfig `:ro` when `--kube-mount-mode direct` is selected; TLS certs and default staged kubeconfigs stay inside container-owned named volumes).
- **Secret file permissions**:
  - `$INSTALL_DIR/.env`: mode `0600` (contains DB credentials and config; never echoed to stdout or install logs).
  - Inside `lens_certs`: `/etc/lens/certs/prism.key` mode `0600` owned by `lens:lens`.
  - Inside `lens_data`: `/var/lib/lens/credentials/initial_admin.txt`, `/var/lib/lens/credentials/master_key.json`, `/var/lib/lens/db-bootstrap.json`, and optional `/var/lib/lens/kube/config` remain mode `0600` owned by `lens:lens`.
- **Random bundled DB passwords**: When `--db-mode embedded` runs without `--db-embedded-password` / `DB_EMBEDDED_PASSWORD`, the installer generates a 24-byte hex random password (`openssl rand -hex 24` or `/dev/urandom` hex fallback — 48 URL-safe hex characters), never using a hardcoded static password. Existing database volumes never receive a generated password; see Section 4.5.
- **Process-list safety**: Container DB setup passes credentials via environment variables (`LENS_DB_PASSWORD`, `POSTGRES_PASSWORD`) rather than shell-visible CLI arguments wherever supported, and `bootstrap_cli` receives credentials only inside the isolated container namespace during one-shot bootstrap.
- **Self-signed TLS warning parity**: Preserves the explicit warning when `LENS_MODEL_GATEWAY_AUTHZ_TLS_INSECURE=1` is enabled for auto-HTTPS (`docs/site/.../installation.mdx:96`).

### 7.2 Hardware Profile Neutrality

Per `AGENTS.md` and `.agents/skills/deployment/SKILL.md`:

- Neither `deploy/Dockerfile`, `deploy/compose*.yaml`, nor `scripts/LensInstaller-Docker.sh` contains vendor-specific GPU branches, hardcoded accelerator resource names, NVIDIA/Intel runtime images, or `nvidia-container-toolkit` requirements.
- Lens is a cluster management control plane; all target-cluster accelerator profiles, drivers, runtime images, and telemetry rules continue to be loaded dynamically from `apps/backend/src/llm_d_lens/hardware/` profiles and providers.

### 7.3 Backward Compatibility

- `scripts/LensInstaller-Ubuntu-x86_64-online.sh` remains unchanged. Note that `.github/workflows/installer-checks.yaml:7` triggers on `scripts/*Installer*`, so Phase 2 can optionally add `bash -n`, `shellcheck`, and `release check` steps for `scripts/LensInstaller-Docker.sh` there (shell validation only — no Docker image build or publish in CI).
- `hack/lens-local.sh` continues to operate identically for native local development.
- `docker buildx build -f deploy/Dockerfile .` (used by `Makefile` `image-build` and `.github/workflows/ci-pr-checks.yaml:203-207`) builds the `prod` target by default with no caller breaking changes, and standalone `docker run` on `amd64` continues serving the dashboard and API per [repository-layout.md](repository-layout.md).
- `apps/backend/Dockerfile` is left untouched (candidate for later retirement per [repository-layout.md](repository-layout.md)).

---

## 8. File-by-File Implementation Plan (Requires Human Approval)

> **Human Approval Gate (`AGENTS.md`)**: In Phase 1 (this design phase), **no code, script, Dockerfile, Compose, test, or `.gitignore` files are created or modified**. Every code/script/config file addition below requires explicit human confirmation before Phase 2 implementation begins.

### 8.1 Phase 1 (Current Design Deliverable)

| Path | Action | Notes |
| --- | --- | --- |
| `docs/design/docker-installer-design.md` | Create (Done in Phase 1) | Canonical English technical design document. |
| `.gitignore` | **Deferred — requires explicit human confirmation** | `docs/design/*` is ignored in `.gitignore:56` with an explicit allow-list (`!docs/design/<file>.md`). Adding `!docs/design/docker-installer-design.md` un-ignores **only** this single design markdown file; no tracked files, secrets, generated outputs, or runtime data become ignored or exposed, and no cleanup or migration is required. Must be confirmed separately before modifying `.gitignore`. |

### 8.2 Phase 2 Proposed New Files (Require Explicit Human Approval)

| Proposed Path | Purpose |
| --- | --- |
| `scripts/LensInstaller-Docker.sh` | Cross-OS Bash 3.2-compatible Docker installer (`default` and `dev` modes), embedded `compose.yaml` heredoc, `release stamp`/`check`, and `$INSTALL_DIR/lensctl` generator. |
| `deploy/docker-entrypoint.sh` | Container entrypoint handling DB bootstrap/migration check (Compose, external, and standalone `docker run` fallback), `storage-env.sh`, TLS/MCP env, manifest drift check (`dev`), and `exec` of `hack/run-backend.sh`. |
| `deploy/compose.yaml` | Canonical Compose stack for `default` mode (`app` + `bundled-db` `postgres:16-alpine` profile, named volumes including `lens_certs`, healthchecks, `host-gateway`). |
| `deploy/compose.dev.yaml` | Compose override for `dev` mode (`backend` with `uvicorn --reload`, `frontend` Vite HMR, targeted host bind mounts without nested volumes). |
| `deploy/compose.kube.yaml` | Optional Compose overlay applied only when `--kube-mount-mode direct` is explicitly requested (read-only direct host kubeconfig mount + `KUBECONFIG`). |
| `hack/tests/docker-installer.test.mjs` | Automated unit/contract tests for flag parsing, `.env` generation, embedded-vs-tracked `compose.yaml` drift check, Compose rendering, Bash 3.2 lint, and kubeconfig flattening/rewriting (matching `hack/reuse/dev-start.test.mjs` conventions). |

### 8.3 Phase 2 Proposed Modifications to Existing Files

| Existing Path | Minimal Compatible Change |
| --- | --- |
| `deploy/Dockerfile` | Convert to multi-stage (`frontend-deps`, `frontend-build`, `frontend-dev`, `runtime-base`, `backend-dev`, `prod` default final stage); add non-root `lens` user with `/home/lens`, pre-created owned volumes in both `prod` and `backend-dev`, multi-arch `helm` + `kubectl`, `openssl`, `apps/lens` (including `README.md`), `alembic.ini`, `/opt/lens-venv`, `INCLUDE_EMBEDDED_DB=auto`, `deploy/docker-entrypoint.sh`, and `HEALTHCHECK`. |
| `.dockerignore` | Add `.venv`, `.dev-pids`, `.dev-logs`, `.dev-tls`, `.prism-pids`, `.pytest_cache`, `certs`, `__pycache__`, and `*.pyc` so local `dev` builds never send multi-GB host virtualenvs into the BuildKit context. |
| `apps/backend/alembic.ini` | Prefix `script_location` (`%(here)s/src/llm_d_lens/db/migrations`) and `prepend_sys_path` (`%(here)s/src`) with `%(here)s/` so `alembic -c /app/apps/backend/alembic.ini` succeeds from any working directory (including `WORKDIR /app`). |
| `apps/backend/src/llm_d_lens/db/bootstrap_cli.py` | Pass `safe=""` to `urllib.parse.quote` in `_build_external_database_url` (`lines 38-41`) so DB usernames/passwords containing `/` do not corrupt generated DSNs. |
| `apps/frontend/vite.config.js` | Add backward-compatible env hooks for `VITE_USE_POLLING`, `VITE_POLL_INTERVAL`, `VITE_HMR_HOST`, and `VITE_HMR_CLIENT_PORT` (no-op when unset). |
| `apps/backend/src/llm_d_lens/api/main.py` | Call existing `shutdown_embedded_postgres()` in `@app.on_event("shutdown")` (3-line fix for graceful embedded PG teardown). |
| `hack/run-backend.sh` | Add optional `BACKEND_RELOAD=1` and `BACKEND_RELOAD_DIRS` support for `uvicorn --reload` (off by default; preserves prod and `hack/lens-local.sh` behavior). |
| `hack/generate-self-signed-cert.sh` | Add optional `TLS_EXTRA_SANS` support (e.g. `DNS:backend`) and portable fallback when `hostname -I` is unavailable. |
| `.github/workflows/installer-checks.yaml` | Optional shell-only checks (`release check`, `bash -n`, `shellcheck`) for `scripts/LensInstaller-Docker.sh` (explicitly no Docker image build/publish). |
| `Makefile` | Keep `image-build` targeting `prod` (`deploy/Dockerfile`), add optional `PUSH=1` / `TARGET` variables to document manual Phase 1 multi-arch builds. |
| `docs/site/i18n/en/docusaurus-plugin-content-docs/current/{installation,cli-reference,upgrade}.mdx` and matching `zh-CN` translations | Document Docker installation (`default` and `dev` modes), `lensctl` commands, manual local-build workflow, and kubeconfig connectivity in both English and Simplified Chinese in the same change (`AGENTS.md`). |
| `README.md` | Add brief Docker quickstart link pointing to the updated installation guide. |

---

## 9. Phased Verification Plan

CI image building and publishing workflows are **explicitly excluded** from Phase 1 and Phase 2 (tracked as a future Phase 3 follow-up once registry credentials and release-tagging policies are approved).

### Phase 1 — Design Verification (Current Phase)

| Check | Command | Pass Criterion |
| --- | --- | --- |
| English-only check | `npm run check:english` | Exit 0 on `docs/design/docker-installer-design.md`. |
| Docs link check | `npm run docs:check` | No broken local links. |
| Peer design review | Swarm review (`t1-design-reviewer`) | All `[BLOCKER]` and `[MAJOR]` findings resolved (`[DESIGN_APPROVED]`). |

### Phase 2A — Static, Lint, and Contract Checks (After Human Approval & Implementation)

| Check | Command | Pass Criterion |
| --- | --- | --- |
| Shell syntax & lint | `bash -n scripts/LensInstaller-Docker.sh deploy/docker-entrypoint.sh hack/run-backend.sh hack/generate-self-signed-cert.sh` and `shellcheck -x --severity=warning` (plus generated `$INSTALL_DIR/lensctl`) | Zero warnings/errors; no Bash 4+ syntax regressions. |
| Dockerfile lint | `hadolint deploy/Dockerfile` (using `.hadolint.yaml`) | Zero warnings/errors. |
| Compose config matrix | `docker compose -f deploy/compose.yaml ... config` across all 5 combinations (`default+embedded`, `default+external`, `dev+embedded`, `dev+external`, `+compose.kube.yaml`) | All combinations render valid Compose specs with expected profiles, ports, and volumes. |
| Unit / contract tests | `node --test hack/tests/docker-installer.test.mjs`, `pytest apps/lens/tests/test_boundary.py`, `node hack/generate-mcp-tools.mjs --check` | All pass; `apps/lens` boundary strictly intact. |

### Phase 2B — `default` Mode End-to-End Verification (Without CI)

1. Build `prod` target locally (`docker buildx build --load --target prod -t llm-d-lens:local -f deploy/Dockerfile .`) and push to an ephemeral `localhost:5000` `registry:2`.
2. Run `scripts/LensInstaller-Docker.sh --mode default --silent --image localhost:5000/llm-d-lens:test --pull always --install-dir /tmp/lens-default-test`.
3. Verify:
   - `lensctl status` reports healthy `app` and `postgres`.
   - `curl -k https://127.0.0.1:3000/api/health` and `/api/config` return `200`, and `/` serves the built React SPA.
   - `PRISM_MCP_URL` self-call succeeds with `PRISM_MCP_CA_FILE` verification (check MCP tool invocation).
   - `lensctl admin-credentials` displays the generated credentials; file mode inside container is `0600`; password is not printed in `docker compose logs`.
   - Create a configuration/record, run `lensctl restart` and `lensctl upgrade --image localhost:5000/llm-d-lens:test`, confirm data and DB persist and `alembic current` matches `head`.
   - Verify `lensctl uninstall --keep-data --keep-db -y` preserves `lens_data` and `lens_pgdata`; then verify `lensctl uninstall --purge --purge-db -y` cleans up `lens_data`, `lens_certs`, `lens_cache`, `lens_logs`, `lens_pgdata`, and `$INSTALL_DIR`.
   - Verify `lensctl uninstall --purge -y` keeps `lens_pgdata`, `lens_data`, and only `$INSTALL_DIR/.lens-db-credentials.env`; a reinstall into the same directory reuses the password, the backend connects, and stored provider secrets still decrypt. With that file removed, a silent reinstall fails before pulling.
4. Repeat smoke test with `--db-mode external` against a separate standalone PostgreSQL container (including a password containing `/` to verify `bootstrap_cli.py` URL encoding) and with `--no-https`.
5. Verify standalone `docker run --rm -p 8080:8080 llm-d-lens:local` on `linux/amd64` boots cleanly via embedded DB fallback and serves `/` and `/api/health` (preserving the [repository-layout.md](repository-layout.md) contract).

### Phase 2C — `dev` Mode End-to-End Verification

1. Run `scripts/LensInstaller-Docker.sh --mode dev --silent --source-dir "$PWD" --install-dir /tmp/lens-dev-test`.
2. Verify:
   - Container `/app/node_modules` and `/opt/lens-venv` are intact and isolated from host directories, and no `root:root` `apps/frontend/node_modules` directory is created on the host.
   - Open `https://localhost:5173`, confirm UI loads and `/api/config` proxies cleanly to `backend:3000`.
   - Edit a React component in `apps/frontend/src/` on host -> Vite HMR updates the browser without container restart.
   - Edit a module in `packages/shared/src/` on host -> Vite HMR picks up the change via the `@repo/shared` workspace symlink.
   - Edit a route/log line in `apps/backend/src/llm_d_lens/` on host -> `uvicorn --reload` reloads in <2s while `postgres` container uptime/PID remains unchanged (zero DB restart storm).
   - Edit a file in `apps/lens/lens/` -> `docker compose exec backend lens --version` and backend imports reflect the edit immediately.
   - On Linux (including non-`1000` UID accounts), verify `default` mode cert/kubeconfig volume operations succeed without `EACCES` and `dev` mode container-created files match host UID/GID.
   - Modify a comment or dependency in `apps/backend/pyproject.toml` -> verify `lensctl status` reports dependency drift and `lensctl rebuild backend` completes cleanly via build cache.

### Phase 2D — Cross-OS, Multi-Arch, K8s Connectivity, and Docs Verification

| Matrix Dimension | Verification Target |
| --- | --- |
| **Linux `x86_64`** | Native Docker Engine: `default` + `dev`, UID/GID matching, `kind` cluster via `--docker-network kind` and via `host.docker.internal` + `tls-server-name`. |
| **macOS Apple Silicon (`arm64`)** | Docker Desktop / OrbStack: multi-arch `linux/arm64` build succeeds with zero emulation, `default` + `dev` HMR, `host.docker.internal` to local `kind` / `minikube`. |
| **Windows WSL2** | Checkout in WSL2 ext4 (`default` + `dev`) + verify `/mnt/c/...` detection triggers warning and polling fallback. |
| **Kubeconfig edge cases** | External CA/cert paths flattened via `lensctl kubeconfig sync`; `egress.py` allowlist check; `LENS_PUBLIC_HOST` populated in `hostinfo.local_host_addresses()`. |
| **Published Docs (Phase 2)** | `npm run check:english`, `npm run docs:check`, and `npm run docs:build` verifying English and Simplified Chinese pages stay in sync. |

### Future Follow-Up (Phase 3 — Out of Scope Here)

- GitHub Actions workflow to build, sign, and publish multi-arch (`linux/amd64`, `linux/arm64`) Lens images on release tags (`vX.Y.Z`) and `main` snapshots to `ghcr.io/llm-d-incubation/llm-d-lens`.
- Evaluate migrating `apps/backend/pyproject.toml` `[embedded-db]` from `pgserver>=0.1` to `pixeltable-pgserver` if standalone `arm64` single-container execution without Compose becomes a requirement.
