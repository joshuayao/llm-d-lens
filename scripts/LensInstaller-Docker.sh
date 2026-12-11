#!/usr/bin/env bash
# Cross-OS Docker installer for llm-d Lens (Linux amd64/arm64, macOS, Windows WSL2).
# Parse the complete body before execution, including when streamed into Bash.
{
set -euo pipefail

# Maintained by the "release stamp" command before tagging a release.
LENS_SOURCE_VERSION="main"
REPOSITORY="llm-d-incubation/llm-d-lens"
PIPE_ENTRY=0
[[ -n "${BASH_SOURCE[0]:-}" ]] || PIPE_ENTRY=1
# Written by `lensctl uninstall --purge` when the bundled database volume is
# kept, so a reinstall into the same directory can reuse its password.
DB_CREDENTIALS_FILE_NAME=".lens-db-credentials.env"

# ---- Colors & styling --------------------------------------------------------
if [[ -t 1 ]]; then
    BOLD=$'\033[1m'; DIM=$'\033[2m'; RESET=$'\033[0m'
    RED=$'\033[31m'; GREEN=$'\033[32m'; YELLOW=$'\033[33m'
    MAGENTA=$'\033[35m'; CYAN=$'\033[36m'; WHITE=$'\033[37m'
    LOGO_GRAY=$'\033[38;5;245m'; LOGO_PLUM=$'\033[38;5;97m'
else
    BOLD=""; DIM=""; RESET=""; RED=""; GREEN=""; YELLOW=""; MAGENTA=""; CYAN=""; WHITE=""
    LOGO_GRAY=""; LOGO_PLUM=""
fi

info() { printf '%s[lens-docker]%s %s\n' "$CYAN$BOLD" "$RESET" "$*"; }
ok()   { printf '%s[lens-docker]%s %s✔%s %s\n' "$CYAN$BOLD" "$RESET" "$GREEN" "$RESET" "$*"; }
warn() { printf '%s[lens-docker]%s %s⚠%s %s\n' "$YELLOW$BOLD" "$RESET" "$YELLOW" "$RESET" "$*" >&2; }
fail() { printf '%s[lens-docker]%s %s✖%s %s\n' "$RED$BOLD" "$RESET" "$RED" "$RESET" "$*" >&2; }
step() { printf '\n%s➜ %s%s\n' "$MAGENTA$BOLD" "$*" "$RESET"; }

print_logo() {
    [[ "${QUIET_LOGO:-0}" == "1" ]] && return 0
    local line
    local logo=(
        ' _ _                     _       _                '
        '| | |_ __ ___         __| |     | | ___ _ __  ___ '
        "| | | '_ \` _ \\ _____ / _\` |_____| |/ _ \\ '_ \\/ __|"
        '| | | | | | | |_____| (_| |_____| |  __/ | | \__ \'
        '|_|_|_| |_| |_|      \__,_|     |_|\___|_| |_|___/'
    )
    echo
    for line in "${logo[@]}"; do
        printf '  %s%s%s%s%s%s\n' \
            "$LOGO_GRAY$BOLD" "${line:0:21}" "$RESET" \
            "$LOGO_PLUM$BOLD" "${line:21}" "$RESET"
    done
    printf '  %s▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇%s%s▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇%s\n' \
        "$LOGO_GRAY" "$RESET" "$LOGO_PLUM" "$RESET"
    printf '  %sLLM-D-LENS%s %sDocker Installer (%s)%s\n\n' \
        "$BOLD$WHITE" "$RESET" "$DIM" "$LENS_SOURCE_VERSION" "$RESET"
}

# ---- Version & defaults ------------------------------------------------------
default_tag_for_source_version() {
    if [[ "$LENS_SOURCE_VERSION" == "main" ]]; then
        printf 'latest\n'
    else
        printf '%s\n' "$LENS_SOURCE_VERSION"
    fi
}

default_ref_for_source_version() {
    printf '%s\n' "$LENS_SOURCE_VERSION"
}

init_defaults() {
    local default_tag default_ref
    default_tag="$(default_tag_for_source_version)"
    default_ref="$(default_ref_for_source_version)"

    LENS_INSTALL_MODE="${LENS_INSTALL_MODE:-default}"
    SILENT="${SILENT:-0}"
    INSTALL_DIR="${INSTALL_DIR:-$HOME/llm-d-lens}"
    EXPLICIT_INSTALL_DIR=0

    APP_PORT="${APP_PORT:-${BACKEND_PORT:-${SERVER_PORT:-3000}}}"
    BACKEND_PORT="$APP_PORT"
    FRONTEND_PORT="${FRONTEND_PORT:-5173}"
    ENABLE_HTTPS="${ENABLE_HTTPS:-1}"
    TLS_HOST="${TLS_HOST:-}"
    TLS_CERT_FILE="${TLS_CERT_FILE:-}"
    TLS_KEY_FILE="${TLS_KEY_FILE:-}"
    TLS_CA_FILE="${TLS_CA_FILE:-}"
    START_AFTER_INSTALL="${START_AFTER_INSTALL:-1}"

    DB_MODE="${DB_MODE:-embedded}"
    DB_ENGINE="${DB_ENGINE:-postgresql}"
    DB_HOST="${DB_HOST:-}"
    DB_PORT="${DB_PORT:-}"
    DB_NAME="${DB_NAME:-lens}"
    DB_USER="${DB_USER:-}"
    DB_PASSWORD="${DB_PASSWORD:-}"
    DB_EMBEDDED_PASSWORD="${DB_EMBEDDED_PASSWORD:-}"
    DB_EMBEDDED_PASSWORD_AUTOGEN=0
    DB_EMBEDDED_PASSWORD_REUSED=0

    LENS_IMAGE_REGISTRY="${LENS_IMAGE_REGISTRY:-ghcr.io/llm-d-incubation}"
    LENS_IMAGE_REPO="${LENS_IMAGE_REPO:-llm-d-lens}"
    LENS_IMAGE_TAG="${LENS_IMAGE_TAG:-$default_tag}"
    LENS_IMAGE_EXPLICIT=0
    if [[ -n "${LENS_IMAGE:-}" ]]; then
        LENS_IMAGE_EXPLICIT=1
    else
        LENS_IMAGE=""
    fi
    LENS_PULL_POLICY="${LENS_PULL_POLICY:-missing}"
    LENS_PLATFORM="${LENS_PLATFORM:-}"

    LENS_SOURCE_DIR="${LENS_SOURCE_DIR:-}"
    EXPLICIT_SOURCE_DIR=0
    if [[ -n "$LENS_SOURCE_DIR" ]]; then
        EXPLICIT_SOURCE_DIR=1
    fi
    LENS_REPO_URL="${LENS_REPO_URL:-https://github.com/$REPOSITORY.git}"
    LENS_REPO_REF="${LENS_REPO_REF:-$default_ref}"
    LENS_DEV_BUILD="${LENS_DEV_BUILD:-1}"

    # Empty means prompt in interactive mode or 0 in silent mode.
    LENS_MOUNT_KUBE="${LENS_MOUNT_KUBE:-}"
    HOST_KUBECONFIG="${KUBECONFIG:-$HOME/.kube/config}"
    LENS_KUBE_MOUNT_MODE="${LENS_KUBE_MOUNT_MODE:-staged}"
    LENS_KUBE_REWRITE_LOCALHOST="${LENS_KUBE_REWRITE_LOCALHOST:-0}"
    LENS_EXTRA_DOCKER_NETWORK="${LENS_EXTRA_DOCKER_NETWORK:-}"
    LENS_PUBLIC_HOST="${LENS_PUBLIC_HOST:-}"
    LENS_MODEL_GATEWAY_AUTHZ_TLS_INSECURE="${LENS_MODEL_GATEWAY_AUTHZ_TLS_INSECURE:-}"

    VITE_USE_POLLING="${VITE_USE_POLLING:-}"
    WATCHFILES_FORCE_POLLING="${WATCHFILES_FORCE_POLLING:-}"
    INSTALL_BLIS="${INSTALL_BLIS:-1}"
    BLIS_REF="${BLIS_REF:-main}"
    CLEAN_EXISTING="${CLEAN_EXISTING:-0}"
    INSTALL_COMPLETED=0
    INSTALL_DIR_EXISTED_BEFORE=0
    LENS_SOURCE_MANAGED=0
    COMPOSE_PROJECT_NAME="${COMPOSE_PROJECT_NAME:-}"
    LENS_SOURCE_MANAGED=0
    WSL2_DETECTED=0
    ROOTLESS_DOCKER=0
    HOST_PLATFORM=""
}

init_defaults

# ---- Help --------------------------------------------------------------------
print_help() {
    cat <<EOF
Lens Docker Installer (Linux amd64/arm64, macOS, Windows WSL2)
Source: $LENS_SOURCE_VERSION

Usage: bash scripts/LensInstaller-Docker.sh [options]

Modes & general:
  --mode MODE                   default (pre-built image, default) or dev (live-mounted source)
  --silent, -y                  Install without prompts (fails if required external DB params are missing)
  --install-dir DIR             Install directory (default: \$HOME/llm-d-lens)
  --app-port PORT               Web app/API port (default: 3000; alias: --backend-port)
  --frontend-port PORT          Vite HMR port in dev mode (default: 5173)
  --no-start                    Install and configure without starting containers
  --no-apt                      Accepted no-op for Ubuntu installer CLI compatibility
  --no-blis, --skip-blis        Skip installing the managed BLIS simulation runtime
  --blis-ref REF                BLIS source ref (default: main; branch or 40-char SHA)
  --clean                       Remove a previous or failed Lens installation in --install-dir before installing
  -h, --help                    Show this help message and exit

HTTPS & networking:
  --no-https                    Use plain HTTP instead of self-signed HTTPS
  --tls-host HOST               Host/IP SAN added to the self-signed certificate
  --tls-cert FILE               Path to custom TLS certificate (must pair with --tls-key)
  --tls-key FILE                Path to custom TLS private key (must pair with --tls-cert)
  --tls-ca-file FILE            Path to custom CA bundle (disables AUTHZ_TLS_INSECURE default)
  --public-host HOST            Host IP/name advertised via LENS_PUBLIC_HOST for cluster callbacks
  --docker-network NET          Attach app/backend to an existing Docker network (e.g. kind)

Database:
  --db-mode MODE                embedded (Compose postgres:16-alpine, default) or external
  --db-engine ENGINE            postgresql (default), mysql, oracle, or mssql (external mode)
  --db-host HOST                External database host
  --db-port PORT                External database port (required in external mode)
  --db-name NAME                Database name (default: lens)
  --db-user USER                Database username (default: lens in embedded mode)
  --db-password VALUE           External database password (prefer DB_PASSWORD env var)
  --db-embedded-password VALUE  Embedded PostgreSQL password (prefer DB_EMBEDDED_PASSWORD env var).
                                Reusing an existing <project>_lens_pgdata volume requires its
                                original password; the installer stops instead of guessing.

Images (default mode) & source (dev mode):
  --image REF                   Full container image reference (overrides registry/tag)
  --registry REG                Image registry/org (default: ghcr.io/llm-d-incubation)
  --tag TAG                     Image tag (default: latest on main, vX.Y.Z on release tags)
  --pull POLICY                 always, missing (default), or never
  --platform PLAT               Target platform override (e.g. linux/amd64, linux/arm64)
  --source-dir DIR              Existing local Lens checkout to mount in dev mode
  --repo URL                    Git repository URL for dev clone
  --ref REF                     Git branch, tag, or commit for dev clone
  --no-build                    Skip docker compose build in dev mode

Kubernetes kubeconfig:
  --mount-kube                  Enable host kubeconfig sync/mount into containers
  --no-mount-kube               Disable host kubeconfig sync/mount
  --kubeconfig FILE             Host kubeconfig path (default: \$KUBECONFIG or ~/.kube/config)
  --kube-mount-mode MODE        staged (copy into lens_data, default) or direct (bind mount :ro)
  --kube-rewrite-localhost      Rewrite 127.0.0.1/localhost API servers to host.docker.internal

Maintainers only (edit/check this script without installing):
  release stamp VERSION         Embed main or a vMAJOR.MINOR.PATCH release tag
  release check VERSION         Verify embedded version matches VERSION
EOF
}

# ---- Portable helpers (strict Bash 3.2 & BSD/POSIX) -------------------------
to_lower() {
    printf '%s' "$1" | tr '[:upper:]' '[:lower:]'
}

expand_tilde() {
    local p="$1" tilde='~' rest
    case "$p" in
        "$tilde") printf '%s\n' "$HOME" ;;
        "$tilde/"*)
            rest=${p#"$tilde/"}
            printf '%s/%s\n' "${HOME%/}" "$rest"
            ;;
        *) printf '%s\n' "$p" ;;
    esac
}

abs_path() {
    local p
    p="$(expand_tilde "$1")"
    case "$p" in
        /*) ;;
        *) p="$PWD/$p" ;;
    esac
    if [[ -d "$p" ]]; then
        (cd "$p" 2>/dev/null && pwd -P) || printf '%s\n' "${p%/}"
        return 0
    fi
    local cur="$p" tail="" base parent
    while [[ "$cur" != "/" && ! -d "$cur" ]]; do
        base="$(basename "$cur")"
        parent="$(dirname "$cur")"
        if [[ "$base" == "." ]]; then
            :
        elif [[ -n "$tail" ]]; then
            tail="$base/$tail"
        else
            tail="$base"
        fi
        if [[ "$parent" == "$cur" ]]; then
            break
        fi
        cur="$parent"
    done
    if [[ -d "$cur" ]]; then
        cur="$(cd "$cur" 2>/dev/null && pwd -P || printf '%s' "$cur")"
    fi
    if [[ -z "$tail" ]]; then
        printf '%s\n' "$cur"
    elif [[ "$cur" == "/" ]]; then
        printf '/%s\n' "$tail"
    else
        printf '%s/%s\n' "$cur" "$tail"
    fi
}

is_valid_port() {
    local val="$1"
    case "$val" in
        ''|*[!0-9]*) return 1 ;;
    esac
    (( 10#$val >= 1 && 10#$val <= 65535 ))
}

require_valid_port() {
    local value="$1" label="$2"
    if ! is_valid_port "$value"; then
        fail "$label must be a port between 1 and 65535 (got '$value')."
        exit 1
    fi
}

generate_random_hex_24() {
    local hex="" hex_re='^[0-9a-fA-F]{48}$'
    if command -v openssl >/dev/null 2>&1; then
        hex="$(openssl rand -hex 24 2>/dev/null || true)"
    else
        hex="$(dd if=/dev/urandom bs=24 count=1 2>/dev/null | od -An -tx1 | tr -d ' \t\n\r' | head -c 48 || true)"
    fi
    if ! [[ "$hex" =~ $hex_re ]]; then
        fail "Failed to generate a 48-character random hex password."
        return 1
    fi
    printf '%s\n' "$hex"
}

short_hash_string() {
    local input="$1" digest=""
    if command -v sha256sum >/dev/null 2>&1; then
        digest="$(printf '%s' "$input" | sha256sum | awk '{print $1}')"
    elif command -v shasum >/dev/null 2>&1; then
        digest="$(printf '%s' "$input" | shasum -a 256 | awk '{print $1}')"
    elif command -v openssl >/dev/null 2>&1; then
        digest="$(printf '%s' "$input" | openssl dgst -sha256 | awk '{print $NF}')"
    else
        digest="$(printf '%s' "$input" | cksum | awk '{printf "%08x", $1}')"
    fi
    printf '%s\n' "${digest:0:8}"
}

compute_project_name() {
    local dir="$1" default_dir
    default_dir="$(abs_path "$HOME/llm-d-lens")"
    if [[ "$dir" == "$default_dir" ]]; then
        printf 'lens\n'
        return 0
    fi
    local base slug hash
    base="$(basename "$dir")"
    slug="$(printf '%s' "$base" | tr '[:upper:]' '[:lower:]' | tr -cs 'a-z0-9' '-' | sed 's/^-*//;s/-*$//')"
    slug="${slug:0:24}"
    slug="${slug%-}"
    [[ -n "$slug" ]] || slug="app"
    hash="$(short_hash_string "$dir")"
    printf 'lens-%s-%s\n' "$slug" "$hash"
}

detect_lan_ip() {
    local ip=""
    if command -v ip >/dev/null 2>&1; then
        ip="$(ip route get 1.1.1.1 2>/dev/null | awk '/src/ {for (i=1; i<=NF; i++) if ($i=="src") {print $(i+1); exit}}' || true)"
        if [[ -n "$ip" ]]; then
            printf '%s\n' "$ip"
            return 0
        fi
    fi
    if command -v ipconfig >/dev/null 2>&1; then
        ip="$(ipconfig getifaddr en0 2>/dev/null || ipconfig getifaddr en1 2>/dev/null || true)"
        if [[ -n "$ip" ]]; then
            printf '%s\n' "$ip"
            return 0
        fi
    fi
    if command -v route >/dev/null 2>&1 && command -v ifconfig >/dev/null 2>&1; then
        local iface=""
        iface="$(route -n get default 2>/dev/null | awk '/interface:/ {print $2; exit}' || true)"
        if [[ -n "$iface" ]]; then
            ip="$(ifconfig "$iface" 2>/dev/null | awk '/inet / {print $2; exit}' || true)"
            if [[ -n "$ip" ]]; then
                printf '%s\n' "$ip"
                return 0
            fi
        fi
    fi
    printf 'localhost\n'
}

port_in_use() {
    local port="$1"
    if command -v ss >/dev/null 2>&1; then
        ss -ltn 2>/dev/null | awk -v p=":$port" 'NR>1 && ($4 ~ p"$") {found=1; exit} END {exit !found}'
        return $?
    fi
    if command -v lsof >/dev/null 2>&1; then
        lsof -nP -iTCP:"$port" -sTCP:LISTEN >/dev/null 2>&1
        return $?
    fi
    if command -v nc >/dev/null 2>&1; then
        nc -z 127.0.0.1 "$port" >/dev/null 2>&1
        return $?
    fi
    (exec 3<>"/dev/tcp/127.0.0.1/$port") >/dev/null 2>&1
}

find_free_port() {
    local port="$1" limit=$(( $1 + 200 ))
    while [[ "$port" -le "$limit" && "$port" -le 65535 ]]; do
        if ! port_in_use "$port"; then
            printf '%s\n' "$port"
            return 0
        fi
        port=$((port + 1))
    done
    return 1
}

has_newline_or_cr() {
    local nl cr
    nl=$'\n'
    cr=$'\r'
    case "$1" in
        *"$nl"*|*"$cr"*) return 0 ;;
    esac
    return 1
}

reject_control_chars() {
    local val="$1" label="$2"
    if has_newline_or_cr "$val"; then
        fail "$label must not contain newline or carriage return characters."
        exit 1
    fi
    if printf '%s' "$val" | LC_ALL=C grep -q '[[:cntrl:]]' 2>/dev/null; then
        fail "$label must not contain control characters."
        exit 1
    fi
}

json_escape() {
    if has_newline_or_cr "$1"; then
        fail "JSON string value must not contain newlines."
        return 1
    fi
    printf '%s' "$1" | sed 's/\\/\\\\/g; s/"/\\"/g'
}

env_format_value() {
    local val="$1"
    if has_newline_or_cr "$val"; then
        fail ".env value must not contain newline or carriage return characters."
        return 1
    fi
    case "$val" in
        *" "*|*"	"*|*"'"*|*'"'*|*"#"*|*'$'*|*\\*)
            # Escape backslashes, dollars, and double quotes for .env double-quoted syntax.
            local esc
            esc="$(printf '%s' "$val" | sed 's/\\/\\\\/g; s/"/\\"/g; s/\$/\\$/g')"
            printf '"%s"' "$esc"
            ;;
        *)
            printf '%s' "$val"
            ;;
    esac
}

is_lens_repo_dir() {
    local dir="$1"
    [[ -f "$dir/package.json" && -f "$dir/apps/backend/pyproject.toml" && -f "$dir/apps/lens/pyproject.toml" ]]
}

# ---- Interactive prompts (reading from /dev/tty if piped) --------------------
setup_tty_if_piped() {
    if [[ ! -t 0 && "$PIPE_ENTRY" == 1 ]]; then
        if { exec 3</dev/tty; } 2>/dev/null; then
            exec 0<&3 3<&-
        else
            fail "No controlling terminal for interactive prompts. Re-run with --silent."
            exit 1
        fi
    fi
    if [[ ! -t 0 ]]; then
        fail "Interactive installation requires a terminal; pass --silent."
        exit 1
    fi
}

ask() {
    local prompt="$1" default="$2" reply=""
    read -r -p "$(printf '%s?%s %s %s[%s]%s ' "$CYAN$BOLD" "$RESET" "$prompt" "$DIM" "$default" "$RESET")" reply || true
    printf '%s\n' "${reply:-$default}"
}

confirm() {
    local prompt="$1" default="${2:-Y}" reply="" y_hint n_hint
    if [[ "$default" == "Y" ]]; then
        y_hint="Y"; n_hint="n"
    else
        y_hint="y"; n_hint="N"
    fi
    read -r -p "$(printf '%s?%s %s %s[%s/%s]%s ' "$CYAN$BOLD" "$RESET" "$prompt" "$DIM" "$y_hint" "$n_hint" "$RESET")" reply || true
    reply="${reply:-$default}"
    case "$reply" in
        [Yy]*) return 0 ;;
        *) return 1 ;;
    esac
}

ask_port() {
    local prompt="$1" default="$2" port suggestion
    while true; do
        port="$(ask "$prompt" "$default")"
        if ! is_valid_port "$port"; then
            warn "port '$port' is not valid; enter a port between 1 and 65535."
            continue
        fi
        if port_in_use "$port"; then
            suggestion="$(find_free_port $((port + 1)) || true)"
            if [[ -n "$suggestion" ]]; then
                warn "port $port is already in use — try $suggestion or another free port."
                default="$suggestion"
            else
                warn "port $port is already in use — choose another free port."
            fi
            continue
        fi
        printf '%s\n' "$port"
        return 0
    done
}

# ---- Argument parsing & validation -------------------------------------------
parse_args() {
    local option value
    while [[ $# -gt 0 ]]; do
        case "$1" in
            -h|--help)
                print_help
                exit 0
                ;;
            --silent|-y)
                SILENT=1; shift ;;
            --no-https)
                ENABLE_HTTPS=0; shift ;;
            --no-start)
                START_AFTER_INSTALL=0; shift ;;
            --no-build)
                LENS_DEV_BUILD=0; shift ;;
            --mount-kube)
                LENS_MOUNT_KUBE=1; shift ;;
            --no-mount-kube)
                LENS_MOUNT_KUBE=0; shift ;;
            --kube-rewrite-localhost)
                LENS_KUBE_REWRITE_LOCALHOST=1; shift ;;
            --no-apt)
                info "Ignoring --no-apt (Docker installer does not install host apt packages)."
                shift ;;
            --no-blis|--skip-blis)
                INSTALL_BLIS=0; shift ;;
            --clean)
                CLEAN_EXISTING=1; shift ;;
            --mode|--mode=*|\
            --install-dir|--install-dir=*|\
            --app-port|--app-port=*|\
            --backend-port|--backend-port=*|\
            --frontend-port|--frontend-port=*|\
            --tls-host|--tls-host=*|\
            --tls-cert|--tls-cert=*|\
            --tls-key|--tls-key=*|\
            --tls-ca-file|--tls-ca-file=*|\
            --db-mode|--db-mode=*|\
            --db-engine|--db-engine=*|\
            --db-host|--db-host=*|\
            --db-port|--db-port=*|\
            --db-name|--db-name=*|\
            --db-user|--db-user=*|\
            --db-password|--db-password=*|\
            --db-embedded-password|--db-embedded-password=*|\
            --image|--image=*|\
            --registry|--registry=*|\
            --tag|--tag=*|\
            --pull|--pull=*|\
            --platform|--platform=*|\
            --source-dir|--source-dir=*|\
            --repo|--repo=*|\
            --ref|--ref=*|\
            --kubeconfig|--kubeconfig=*|\
            --kube-mount-mode|--kube-mount-mode=*|\
            --docker-network|--docker-network=*|\
            --public-host|--public-host=*|\
            --blis-ref|--blis-ref=*)
                option="${1%%=*}"
                if [[ "$1" == *=* ]]; then
                    value="${1#*=}"
                    shift
                else
                    if [[ $# -lt 2 || "$2" == --* ]]; then
                        fail "Missing value for $option."
                        exit 1
                    fi
                    value="$2"
                    shift 2
                fi
                case "$option" in
                    --mode)                 LENS_INSTALL_MODE="$value" ;;
                    --install-dir)          INSTALL_DIR="$value"; EXPLICIT_INSTALL_DIR=1 ;;
                    --app-port|--backend-port)
                        require_valid_port "$value" "$option"
                        APP_PORT="$value"
                        BACKEND_PORT="$APP_PORT"
                        ;;
                    --frontend-port)
                        require_valid_port "$value" "$option"
                        FRONTEND_PORT="$value"
                        ;;
                    --tls-host)             TLS_HOST="$value" ;;
                    --tls-cert)             TLS_CERT_FILE="$value" ;;
                    --tls-key)              TLS_KEY_FILE="$value" ;;
                    --tls-ca-file)          TLS_CA_FILE="$value" ;;
                    --db-mode)              DB_MODE="$value" ;;
                    --db-engine)            DB_ENGINE="$value" ;;
                    --db-host)              DB_HOST="$value" ;;
                    --db-port)
                        require_valid_port "$value" "--db-port"
                        DB_PORT="$value"
                        ;;
                    --db-name)              DB_NAME="$value" ;;
                    --db-user)              DB_USER="$value" ;;
                    --db-password)          DB_PASSWORD="$value" ;;
                    --db-embedded-password) DB_EMBEDDED_PASSWORD="$value" ;;
                    --image)                LENS_IMAGE="$value"; LENS_IMAGE_EXPLICIT=1 ;;
                    --registry)             LENS_IMAGE_REGISTRY="$value" ;;
                    --tag)                  LENS_IMAGE_TAG="$value" ;;
                    --pull)                 LENS_PULL_POLICY="$value" ;;
                    --platform)             LENS_PLATFORM="$value" ;;
                    --source-dir)           LENS_SOURCE_DIR="$value"; EXPLICIT_SOURCE_DIR=1 ;;
                    --repo)                 LENS_REPO_URL="$value" ;;
                    --ref)                  LENS_REPO_REF="$value" ;;
                    --kubeconfig)           HOST_KUBECONFIG="$value" ;;
                    --kube-mount-mode)      LENS_KUBE_MOUNT_MODE="$value" ;;
                    --docker-network)       LENS_EXTRA_DOCKER_NETWORK="$value" ;;
                    --public-host)          LENS_PUBLIC_HOST="$value" ;;
                    --blis-ref)             BLIS_REF="$value" ;;
                esac
                ;;
            *)
                fail "Unknown option: $1 (see --help)"
                exit 1
                ;;
        esac
    done
}

validate_safe_token() {
    local val="$1" label="$2"
    reject_control_chars "$val" "$label"
    case "$val" in
        -*) fail "$label must not start with '-' (got '$val')."; exit 1 ;;
        *" "*|*"	"*) fail "$label must not contain whitespace (got '$val')."; exit 1 ;;
    esac
}

validate_repo_url() {
    local url="$1" lower_url
    validate_safe_token "$url" "repository URL"
    lower_url="$(to_lower "$url")"
    case "$lower_url" in
        ext::*)
            fail "Unsupported git remote helper scheme in repository URL: $url"
            exit 1
            ;;
        https://*|http://*|ssh://*|git@*:*)
            return 0
            ;;
        *)
            if [[ -d "$url" ]]; then
                return 0
            fi
            fail "Invalid repository URL '$url' (expected https://, http://, ssh://, git@..., or an existing local directory)."
            exit 1
            ;;
    esac
}

validate_inputs() {
    case "$LENS_INSTALL_MODE" in
        default|dev) ;;
        *) fail "Invalid --mode '$LENS_INSTALL_MODE' (expected 'default' or 'dev')."; exit 1 ;;
    esac
    case "$DB_MODE" in
        embedded|external) ;;
        *) fail "Invalid --db-mode '$DB_MODE' (expected 'embedded' or 'external')."; exit 1 ;;
    esac
    case "$DB_ENGINE" in
        postgresql|mysql|oracle|mssql) ;;
        *) fail "Invalid --db-engine '$DB_ENGINE' (expected postgresql, mysql, oracle, or mssql)."; exit 1 ;;
    esac
    case "$LENS_PULL_POLICY" in
        always|missing|never) ;;
        *) fail "Invalid --pull '$LENS_PULL_POLICY' (expected always, missing, or never)."; exit 1 ;;
    esac
    case "$LENS_KUBE_MOUNT_MODE" in
        staged|direct) ;;
        *) fail "Invalid --kube-mount-mode '$LENS_KUBE_MOUNT_MODE' (expected 'staged' or 'direct')."; exit 1 ;;
    esac

    require_valid_port "$APP_PORT" "app port"
    BACKEND_PORT="$APP_PORT"
    require_valid_port "$FRONTEND_PORT" "frontend port"
    if [[ -n "$DB_PORT" ]]; then
        require_valid_port "$DB_PORT" "db port"
    fi

    [[ -n "$DB_NAME" ]] && validate_safe_token "$DB_NAME" "--db-name"
    [[ -n "$DB_USER" ]] && validate_safe_token "$DB_USER" "--db-user"
    [[ -n "$DB_HOST" ]] && validate_safe_token "$DB_HOST" "--db-host"
    if has_newline_or_cr "$DB_PASSWORD"; then
        fail "--db-password must not contain newline or carriage return characters."
        exit 1
    fi
    if has_newline_or_cr "$DB_EMBEDDED_PASSWORD"; then
        fail "--db-embedded-password must not contain newline or carriage return characters."
        exit 1
    fi

    [[ -n "$LENS_IMAGE_REGISTRY" ]] && validate_safe_token "$LENS_IMAGE_REGISTRY" "--registry"
    [[ -n "$LENS_IMAGE_REPO" ]] && validate_safe_token "$LENS_IMAGE_REPO" "image repo"
    [[ -n "$LENS_IMAGE_TAG" ]] && validate_safe_token "$LENS_IMAGE_TAG" "--tag"
    if [[ "$LENS_IMAGE_EXPLICIT" == 1 ]]; then
        validate_safe_token "$LENS_IMAGE" "--image"
    fi
    [[ -n "$LENS_PLATFORM" ]] && validate_safe_token "$LENS_PLATFORM" "--platform"
    [[ -n "$LENS_REPO_REF" ]] && validate_safe_token "$LENS_REPO_REF" "--ref"
    if [[ "$INSTALL_BLIS" == 1 ]]; then
        [[ -n "$BLIS_REF" ]] || { fail "--blis-ref must not be empty."; exit 1; }
        validate_safe_token "$BLIS_REF" "--blis-ref"
        if [[ ! "$BLIS_REF" =~ ^[A-Za-z0-9][A-Za-z0-9._/-]{0,199}$ ]]; then
            fail "Invalid --blis-ref '$BLIS_REF': expected branch name or 40-char commit SHA."
            exit 1
        fi
    fi
    if [[ "$LENS_INSTALL_MODE" == "dev" && "$EXPLICIT_SOURCE_DIR" == 0 ]]; then
        validate_repo_url "$LENS_REPO_URL"
    fi

    if [[ -n "$LENS_EXTRA_DOCKER_NETWORK" ]]; then
        local net_re='^[a-zA-Z0-9][a-zA-Z0-9_.-]*$'
        if has_newline_or_cr "$LENS_EXTRA_DOCKER_NETWORK" || ! [[ "$LENS_EXTRA_DOCKER_NETWORK" =~ $net_re ]]; then
            fail "Invalid --docker-network '$LENS_EXTRA_DOCKER_NETWORK' (must match ^[a-zA-Z0-9][a-zA-Z0-9_.-]*$)."
            exit 1
        fi
    fi

    if [[ -n "$TLS_HOST" ]]; then
        validate_safe_token "$TLS_HOST" "--tls-host"
        case "$TLS_HOST" in
            */*|*,*|*=*) fail "--tls-host must not contain '/', ',', or '='."; exit 1 ;;
        esac
    fi
    if [[ -n "$LENS_PUBLIC_HOST" ]]; then
        validate_safe_token "$LENS_PUBLIC_HOST" "--public-host"
        case "$LENS_PUBLIC_HOST" in
            */*|*,*|*=*) fail "--public-host must not contain '/', ',', or '='."; exit 1 ;;
        esac
    fi
    if [[ -n "$LENS_MODEL_GATEWAY_AUTHZ_TLS_INSECURE" && "$LENS_MODEL_GATEWAY_AUTHZ_TLS_INSECURE" != "0" && "$LENS_MODEL_GATEWAY_AUTHZ_TLS_INSECURE" != "1" ]]; then
        fail "LENS_MODEL_GATEWAY_AUTHZ_TLS_INSECURE must be '0' or '1' (got '$LENS_MODEL_GATEWAY_AUTHZ_TLS_INSECURE')."
        exit 1
    fi

    if [[ -n "$TLS_CERT_FILE" && -z "$TLS_KEY_FILE" ]] || [[ -z "$TLS_CERT_FILE" && -n "$TLS_KEY_FILE" ]]; then
        fail "--tls-cert and --tls-key must be provided together."
        exit 1
    fi
    if [[ -n "$TLS_CERT_FILE" ]]; then
        TLS_CERT_FILE="$(abs_path "$TLS_CERT_FILE")"
        TLS_KEY_FILE="$(abs_path "$TLS_KEY_FILE")"
        [[ -r "$TLS_CERT_FILE" ]] || { fail "TLS certificate not readable: $TLS_CERT_FILE"; exit 1; }
        [[ -r "$TLS_KEY_FILE" ]] || { fail "TLS key not readable: $TLS_KEY_FILE"; exit 1; }
    fi
    if [[ -n "$TLS_CA_FILE" ]]; then
        TLS_CA_FILE="$(abs_path "$TLS_CA_FILE")"
        [[ -r "$TLS_CA_FILE" ]] || { fail "TLS CA file not readable: $TLS_CA_FILE"; exit 1; }
    fi

    if [[ "$LENS_IMAGE_EXPLICIT" == 0 ]]; then
        LENS_IMAGE="${LENS_IMAGE_REGISTRY}/${LENS_IMAGE_REPO}:${LENS_IMAGE_TAG}"
        validate_safe_token "$LENS_IMAGE" "image reference"
    fi

    if [[ "$SILENT" == 1 && "$DB_MODE" == "external" ]]; then
        if [[ -z "$DB_HOST" || -z "$DB_PORT" || -z "$DB_NAME" || -z "$DB_USER" ]]; then
            fail "--silent with --db-mode external requires --db-host, --db-port, --db-name, and --db-user."
            exit 1
        fi
        if [[ "$DB_HOST" == "127.0.0.1" || "$DB_HOST" == "localhost" ]]; then
            warn "DB_HOST='$DB_HOST' points to the container loopback inside Docker; consider host.docker.internal."
        fi
    fi

    if [[ "$LENS_INSTALL_MODE" == "dev" && "$EXPLICIT_SOURCE_DIR" == 1 ]]; then
        LENS_SOURCE_DIR="$(abs_path "$LENS_SOURCE_DIR")"
        if ! is_lens_repo_dir "$LENS_SOURCE_DIR"; then
            fail "--source-dir does not look like a Lens repository checkout: $LENS_SOURCE_DIR"
            exit 1
        fi
    fi

    if [[ -n "${HTTP_PROXY:-}" ]]; then reject_control_chars "$HTTP_PROXY" "HTTP_PROXY"; fi
    if [[ -n "${HTTPS_PROXY:-}" ]]; then reject_control_chars "$HTTPS_PROXY" "HTTPS_PROXY"; fi
    if [[ -n "${NO_PROXY:-}" ]]; then reject_control_chars "$NO_PROXY" "NO_PROXY"; fi
    if [[ -n "${http_proxy:-}" ]]; then reject_control_chars "$http_proxy" "http_proxy"; fi
    if [[ -n "${https_proxy:-}" ]]; then reject_control_chars "$https_proxy" "https_proxy"; fi
    if [[ -n "${no_proxy:-}" ]]; then reject_control_chars "$no_proxy" "no_proxy"; fi
}

validate_install_dir() {
    INSTALL_DIR="$(abs_path "$INSTALL_DIR")"
    if [[ -L "$INSTALL_DIR" ]]; then
        fail "The install directory must not be a symbolic link: $INSTALL_DIR"
        exit 1
    fi
    if [[ -e "$INSTALL_DIR" ]]; then
        local entries=""
        [[ -d "$INSTALL_DIR" ]] && entries="$(ls -A "$INSTALL_DIR" 2>/dev/null || true)"
        # A directory holding only the credentials kept by a previous
        # `lensctl uninstall --purge` (database kept) counts as empty.
        if [[ ! -d "$INSTALL_DIR" ]] || [[ -n "$entries" && "$entries" != "$DB_CREDENTIALS_FILE_NAME" ]]; then
            fail "Install directory already exists and is not empty: $INSTALL_DIR"
            if [[ -f "$INSTALL_DIR/.lens-install.json" || -f "$INSTALL_DIR/lensctl" ]]; then
                info "Re-run with --clean to remove a previous or failed Lens installation in $INSTALL_DIR."
            fi
            exit 1
        fi
    fi
}

clean_existing_install_dir() {
    [[ "$CLEAN_EXISTING" == 1 ]] || return 0
    INSTALL_DIR="$(abs_path "$INSTALL_DIR")"
    [[ -d "$INSTALL_DIR" && ! -L "$INSTALL_DIR" ]] || return 0
    step "Cleaning existing installation in $INSTALL_DIR"
    if [[ -x "$INSTALL_DIR/lensctl" && -f "$INSTALL_DIR/.lens-install.json" ]]; then
        "$INSTALL_DIR/lensctl" uninstall --purge -y >/dev/null 2>&1 || true
    fi
    rm -f -- \
        "$INSTALL_DIR/.env" \
        "$INSTALL_DIR/lensctl" \
        "$INSTALL_DIR/.lens-install.json" \
        "$INSTALL_DIR/compose.yaml" \
        "$INSTALL_DIR/compose.kube.yaml" \
        "$INSTALL_DIR/compose.network.yaml"
    if [[ -d "$INSTALL_DIR/src" && ! -L "$INSTALL_DIR/src" ]]; then
        rm -rf -- "$INSTALL_DIR/src"
    fi
    rmdir "$INSTALL_DIR" 2>/dev/null || true
    ok "Cleaned Lens installation artifacts in $INSTALL_DIR"
}

cleanup_failed_install() {
    local rc=$?
    [[ "$rc" -ne 0 && "${INSTALL_COMPLETED:-0}" == 0 ]] || return 0
    [[ -n "${INSTALL_DIR:-}" && -d "$INSTALL_DIR" && ! -L "$INSTALL_DIR" ]] || return 0
    rm -f -- \
        "$INSTALL_DIR/.env" \
        "$INSTALL_DIR/lensctl" \
        "$INSTALL_DIR/.lens-install.json" \
        "$INSTALL_DIR/compose.yaml" \
        "$INSTALL_DIR/compose.kube.yaml" \
        "$INSTALL_DIR/compose.network.yaml"
    if [[ "${LENS_SOURCE_MANAGED:-0}" == 1 && -d "$INSTALL_DIR/src" && ! -L "$INSTALL_DIR/src" ]]; then
        rm -rf -- "$INSTALL_DIR/src"
    fi
    if [[ "${INSTALL_DIR_EXISTED_BEFORE:-0}" == 0 ]]; then
        rmdir "$INSTALL_DIR" 2>/dev/null || true
    fi
    warn "Cleaned up partial installation in $INSTALL_DIR after failure."
}

# read_env_value FILE KEY -> prints the value of KEY written by env_format_value.
read_env_value() {
    local file="$1" key="$2" line val
    line="$(grep -E "^${key}=" "$file" 2>/dev/null | tail -n 1 || true)"
    [[ -n "$line" ]] || return 1
    val="${line#*=}"
    case "$val" in
        \"*\")
            val="${val#\"}"
            val="${val%\"}"
            val="$(_LENS_DQ="$val" awk '
            BEGIN {
                s = ENVIRON["_LENS_DQ"]; out = ""
                for (i = 1; i <= length(s); i++) {
                    c = substr(s, i, 1)
                    if (c == "\\" && i < length(s)) {
                        n = substr(s, i + 1, 1)
                        if (n == "\\" || n == "\"" || n == "$") { out = out n; i++; continue }
                    }
                    out = out c
                }
                printf "%s", out
            }')"
            ;;
        \'*\')
            val="${val#\'}"
            val="${val%\'}"
            ;;
    esac
    printf '%s' "$val"
}

# Volumes from an earlier install of this directory that are bound to the
# embedded database password: lens_pgdata (PostgreSQL only applies
# POSTGRES_PASSWORD on first initdb) and lens_data (db-bootstrap.json stores the
# DSN, and master_key.json decrypts provider secrets kept in the database).
check_existing_embedded_db() {
    [[ "$DB_MODE" == "embedded" ]] || return 0
    local project pg_vol data_vol have_pg=0 have_data=0 stale=""
    local creds_file="$INSTALL_DIR/$DB_CREDENTIALS_FILE_NAME" kept_pw="" kept_user="" kept_name=""
    project="$(compute_project_name "$INSTALL_DIR")"
    pg_vol="${project}_lens_pgdata"
    data_vol="${project}_lens_data"

    if [[ -f "$creds_file" ]]; then
        kept_pw="$(read_env_value "$creds_file" DB_EMBEDDED_PASSWORD || true)"
        kept_user="$(read_env_value "$creds_file" DB_USER || true)"
        kept_name="$(read_env_value "$creds_file" DB_NAME || true)"
    fi

    docker volume inspect -- "$pg_vol" >/dev/null 2>&1 && have_pg=1
    docker volume inspect -- "$data_vol" >/dev/null 2>&1 && have_data=1
    [[ "$have_pg" == 1 ]] && stale="$pg_vol"
    [[ "$have_data" == 1 ]] && stale="${stale:+$stale }$data_vol"
    [[ -n "$stale" ]] || return 0

    step "Existing database volumes"
    info "Found volume(s) from a previous installation in $INSTALL_DIR: $stale"
    if [[ -n "$kept_user" && -z "$DB_USER" ]]; then
        DB_USER="$kept_user"
    fi
    if [[ -n "$kept_user" && "$DB_USER" != "$kept_user" ]] || [[ -n "$kept_name" && "$DB_NAME" != "$kept_name" ]]; then
        warn "The existing database was created as user '$kept_user', database '$kept_name'; other --db-user/--db-name values will not match it."
    fi
    if [[ "$have_pg" == 1 && "$have_data" == 0 ]]; then
        warn "$pg_vol exists but $data_vol (with the master key) does not: provider secrets stored in that database (for example LDAP bind passwords) can no longer be decrypted and must be entered again."
    fi

    if [[ -n "$DB_EMBEDDED_PASSWORD" ]]; then
        if [[ -n "$kept_pw" && "$kept_pw" != "$DB_EMBEDDED_PASSWORD" ]]; then
            warn "The supplied embedded database password differs from the one saved in $creds_file; the existing database still requires its original password."
        fi
        info "Using the supplied embedded database password; it must match the password the existing volume(s) were created with."
        return 0
    fi
    if [[ -n "$kept_pw" ]]; then
        DB_EMBEDDED_PASSWORD="$kept_pw"
        DB_EMBEDDED_PASSWORD_REUSED=1
        ok "Reusing the embedded database password saved by the previous uninstall ($creds_file)."
        return 0
    fi

    local rm_cmd="docker volume rm -- $stale"
    if [[ "$SILENT" == 1 ]]; then
        fail "Existing volume(s) $stale are bound to the original embedded database password, which is unknown."
        fail "A newly generated password would not match them (PostgreSQL keeps the password set at first initialization)."
        fail "Either re-run with the original password (DB_EMBEDDED_PASSWORD=... or --db-embedded-password ...),"
        fail "or delete the old data and start with an empty database: $rm_cmd"
        exit 1
    fi

    warn "These volume(s) are bound to the original embedded database password; a newly generated password would not match them."
    printf '    1) Enter the original embedded database password\n'
    printf '    2) Delete %s and start with an empty database (all data in them is lost)\n' "$stale"
    printf '    3) Abort\n'
    local choice
    while true; do
        choice="$(ask "Choose" "3")"
        case "$choice" in
            1)
                while [[ -z "$DB_EMBEDDED_PASSWORD" ]]; do
                    read -r -s -p "$(printf '%s?%s Original embedded database password %s(hidden)%s ' "$CYAN$BOLD" "$RESET" "$DIM" "$RESET")" DB_EMBEDDED_PASSWORD || true
                    echo
                done
                if has_newline_or_cr "$DB_EMBEDDED_PASSWORD"; then
                    fail "The embedded database password must not contain newline or carriage return characters."
                    exit 1
                fi
                return 0
                ;;
            2)
                if ! confirm "Permanently delete $stale" "N"; then
                    continue
                fi
                # shellcheck disable=SC2086 # $stale is a space-separated list of validated volume names.
                if ! docker volume rm -- $stale >/dev/null; then
                    fail "Could not delete $stale (still used by a container?). Remove it manually: $rm_cmd"
                    exit 1
                fi
                rm -f -- "$creds_file"
                ok "Deleted $stale"
                return 0
                ;;
            3)
                warn "Aborted by user."
                exit 1
                ;;
            *) warn "Enter 1, 2, or 3." ;;
        esac
    done
}

# ---- Preflight checks (Section 2.4) ------------------------------------------
check_docker_compose_version() {
    local raw ver major minor
    if ! raw="$(docker compose version --short 2>/dev/null)"; then
        if command -v docker-compose >/dev/null 2>&1; then
            fail "Docker Compose v2 plugin is required (>= 2.20.0); legacy docker-compose v1 is not supported."
        else
            fail "Docker Compose v2 (>= 2.20.0) is not available via 'docker compose'."
        fi
        exit 1
    fi
    ver="${raw#v}"
    ver="${ver%%-*}"
    major="${ver%%.*}"
    minor="${ver#*.}"
    minor="${minor%%.*}"
    case "$major:$minor" in
        *[!0-9:]*)
            warn "Could not parse Docker Compose version '$raw'; proceeding."
            return 0
            ;;
    esac
    if (( 10#$major < 2 || (10#$major == 2 && 10#$minor < 20) )); then
        fail "Docker Compose >= 2.20.0 is required (found '$raw'). Please upgrade Docker."
        exit 1
    fi
    ok "Docker Compose v$ver"
}

detect_wsl2_and_mounts() {
    local proc_ver=""
    if [[ -n "${WSL_DISTRO_NAME:-}" ]]; then
        WSL2_DETECTED=1
    elif [[ -r /proc/version ]]; then
        proc_ver="$(to_lower "$(cat /proc/version 2>/dev/null || true)")"
        case "$proc_ver" in
            *microsoft*) WSL2_DETECTED=1 ;;
        esac
    fi
    if [[ "$WSL2_DETECTED" == 1 && "$LENS_INSTALL_MODE" == "dev" && -n "$LENS_SOURCE_DIR" ]]; then
        local lower_src
        lower_src="$(to_lower "$LENS_SOURCE_DIR")"
        case "$lower_src" in
            /mnt/[a-z]/*)
                warn "WSL2 source directory '$LENS_SOURCE_DIR' is under a Windows /mnt/ drive."
                warn "Windows 9p mounts degrade file I/O and break inotify; enabling polling fallback (VITE_USE_POLLING=1, WATCHFILES_FORCE_POLLING=true)."
                warn "For best performance, place your checkout inside the WSL2 Linux filesystem (e.g. \$HOME/src/llm-d-lens)."
                VITE_USE_POLLING="${VITE_USE_POLLING:-1}"
                WATCHFILES_FORCE_POLLING="${WATCHFILES_FORCE_POLLING:-true}"
                ;;
        esac
    fi
}

preflight_checks() {
    step "Preflight checks"
    if ! command -v docker >/dev/null 2>&1; then
        fail "Docker CLI not found in PATH. Install Docker Engine or Docker Desktop first."
        exit 1
    fi
    if ! docker info >/dev/null 2>&1; then
        fail "Docker daemon is not reachable. Start Docker (or check DOCKER_HOST / permissions) and retry."
        exit 1
    fi
    ok "Docker daemon reachable"

    check_docker_compose_version

    local uname_m docker_arch
    uname_m="$(uname -m)"
    case "$uname_m" in
        x86_64|amd64) HOST_PLATFORM="linux/amd64" ;;
        aarch64|arm64) HOST_PLATFORM="linux/arm64" ;;
        *)
            fail "Unsupported host CPU architecture: $uname_m (supported: x86_64/amd64, arm64/aarch64)."
            exit 1
            ;;
    esac
    docker_arch="$(docker info --format '{{.Architecture}}' 2>/dev/null || true)"
    if [[ -n "$LENS_PLATFORM" && "$LENS_PLATFORM" != "$HOST_PLATFORM" ]]; then
        warn "Target platform '$LENS_PLATFORM' differs from host '$HOST_PLATFORM' (emulation may be slower)."
    elif [[ -n "$docker_arch" ]]; then
        local norm_docker_arch
        case "$docker_arch" in
            x86_64|amd64) norm_docker_arch="linux/amd64" ;;
            aarch64|arm64) norm_docker_arch="linux/arm64" ;;
            *) norm_docker_arch="$docker_arch" ;;
        esac
        if [[ "$norm_docker_arch" != "$HOST_PLATFORM" ]]; then
            warn "Docker daemon architecture ($docker_arch) differs from host ($uname_m)."
        fi
    fi
    ok "Host platform: $HOST_PLATFORM"

    local sec_opts
    sec_opts="$(docker info --format '{{.SecurityOptions}}' 2>/dev/null || true)"
    if printf '%s' "$sec_opts" | grep -qi rootless; then
        ROOTLESS_DOCKER=1
        info "Rootless Docker detected; container UID mappings follow subordinate UID ranges (/etc/subuid)."
    fi

    if [[ "$LENS_INSTALL_MODE" == "dev" && "$EXPLICIT_SOURCE_DIR" == 0 ]]; then
        if ! command -v git >/dev/null 2>&1; then
            fail "'git' is required in dev mode to clone $LENS_REPO_URL (or pass --source-dir)."
            exit 1
        fi
    fi

    detect_wsl2_and_mounts

    if [[ -n "$LENS_EXTRA_DOCKER_NETWORK" ]]; then
        if ! docker network inspect -- "$LENS_EXTRA_DOCKER_NETWORK" >/dev/null 2>&1; then
            fail "Docker network '$LENS_EXTRA_DOCKER_NETWORK' does not exist."
            exit 1
        fi
        ok "External Docker network verified: $LENS_EXTRA_DOCKER_NETWORK"
    fi
}

check_ports_preflight() {
    if [[ "$SILENT" == 1 ]]; then
        if port_in_use "$APP_PORT"; then
            fail "Port $APP_PORT is already in use. Re-run with --app-port <free-port>."
            exit 1
        fi
        if [[ "$LENS_INSTALL_MODE" == "dev" ]] && port_in_use "$FRONTEND_PORT"; then
            fail "Frontend port $FRONTEND_PORT is already in use. Re-run with --frontend-port <free-port>."
            exit 1
        fi
    fi
}

# ---- Interactive configuration ----------------------------------------------
interactive_db_configure() {
    echo
    info "Database (used for Lens's own structured data -- clusters, deployments, etc.)"
    if confirm "Use built-in Compose PostgreSQL (postgres:16-alpine)" "Y"; then
        DB_MODE="embedded"
        DB_USER="${DB_USER:-lens}"
        if [[ -z "$DB_EMBEDDED_PASSWORD" ]]; then
            read -r -s -p "$(printf '%s?%s Embedded database password %s(leave blank to auto-generate)%s ' "$CYAN$BOLD" "$RESET" "$DIM" "$RESET")" DB_EMBEDDED_PASSWORD || true
            echo
        fi
        return 0
    fi

    DB_MODE="external"
    echo "    engines: postgresql, mysql, oracle, mssql"
    while true; do
        DB_ENGINE="$(ask "Database engine" "$DB_ENGINE")"
        case "$DB_ENGINE" in
            postgresql|mysql|oracle|mssql) break ;;
            *) warn "Unsupported engine '$DB_ENGINE'; choose postgresql, mysql, oracle, or mssql." ;;
        esac
    done
    local default_port="5432"
    case "$DB_ENGINE" in
        mysql)  default_port="3306" ;;
        oracle) default_port="1521" ;;
        mssql)  default_port="1433" ;;
    esac
    while [[ -z "$DB_HOST" ]]; do
        DB_HOST="$(ask "Database host" "")"
    done
    if [[ "$DB_HOST" == "127.0.0.1" || "$DB_HOST" == "localhost" ]]; then
        if confirm "Database host '$DB_HOST' points inside the container; rewrite to 'host.docker.internal'" "Y"; then
            DB_HOST="host.docker.internal"
        fi
    fi
    DB_PORT="$(ask "Database port" "${DB_PORT:-$default_port}")"
    require_valid_port "$DB_PORT" "database port"
    DB_NAME="$(ask "Database name" "${DB_NAME:-lens}")"
    while [[ -z "$DB_USER" ]]; do
        DB_USER="$(ask "Database username" "")"
    done
    if [[ -z "$DB_PASSWORD" ]]; then
        read -r -s -p "$(printf '%s?%s Database password %s(hidden)%s ' "$CYAN$BOLD" "$RESET" "$DIM" "$RESET")" DB_PASSWORD || true
        echo
    fi
}

interactive_configure() {
    step "Configuration"
    info "Press Enter to accept the default shown in brackets."

    if [[ "$LENS_INSTALL_MODE" == "dev" && "$EXPLICIT_SOURCE_DIR" == 0 ]]; then
        local pwd_real
        pwd_real="$(pwd -P)"
        if is_lens_repo_dir "$pwd_real"; then
            if confirm "Detected Lens checkout at $pwd_real — mount this checkout in dev mode" "Y"; then
                LENS_SOURCE_DIR="$pwd_real"
                EXPLICIT_SOURCE_DIR=1
                if [[ "$EXPLICIT_INSTALL_DIR" == 0 && "$(abs_path "$INSTALL_DIR")" == "$pwd_real" ]]; then
                    INSTALL_DIR="$HOME/llm-d-lens-dev"
                elif [[ "$EXPLICIT_INSTALL_DIR" == 0 && -e "$(abs_path "$INSTALL_DIR")" && -n "$(ls -A "$(abs_path "$INSTALL_DIR")" 2>/dev/null || true)" ]]; then
                    INSTALL_DIR="$HOME/llm-d-lens-dev"
                fi
            fi
        fi
    fi

    if [[ "$EXPLICIT_INSTALL_DIR" == 0 ]]; then
        INSTALL_DIR="$(ask "Install directory" "$INSTALL_DIR")"
    fi

    APP_PORT="$(ask_port "Web app / API port" "$APP_PORT")"
    BACKEND_PORT="$APP_PORT"
    if [[ "$LENS_INSTALL_MODE" == "dev" ]]; then
        FRONTEND_PORT="$(ask_port "Vite frontend dev port" "$FRONTEND_PORT")"
    fi

    if confirm "Enable HTTPS (self-signed cert; needed for browser mic access off localhost)" "Y"; then
        ENABLE_HTTPS=1
    else
        ENABLE_HTTPS=0
    fi

    interactive_db_configure

    if [[ -z "$LENS_MOUNT_KUBE" ]]; then
        local resolved_kube
        resolved_kube="$(expand_tilde "$HOST_KUBECONFIG")"
        if [[ -f "$resolved_kube" ]]; then
            if confirm "Stage host kubeconfig ($resolved_kube) into Lens container" "N"; then
                LENS_MOUNT_KUBE=1
                if confirm "Rewrite 127.0.0.1/localhost API servers to host.docker.internal (for local kind/k3d/minikube)" "N"; then
                    LENS_KUBE_REWRITE_LOCALHOST=1
                fi
            else
                LENS_MOUNT_KUBE=0
            fi
        else
            LENS_MOUNT_KUBE=0
        fi
    fi

    if confirm "Install BLIS simulation runtime inside the Lens cache volume" "Y"; then
        INSTALL_BLIS=1
        BLIS_REF="$(ask "BLIS source ref (main, branch, or 40-char commit SHA)" "$BLIS_REF")"
    else
        INSTALL_BLIS=0
    fi

    echo
    info "Summary:"
    printf '    mode            %s%s%s\n' "$BOLD" "$LENS_INSTALL_MODE" "$RESET"
    printf '    install dir     %s%s%s\n' "$BOLD" "$INSTALL_DIR" "$RESET"
    printf '    app port        %s%s%s\n' "$BOLD" "$APP_PORT" "$RESET"
    if [[ "$LENS_INSTALL_MODE" == "dev" ]]; then
        printf '    frontend port   %s%s%s\n' "$BOLD" "$FRONTEND_PORT" "$RESET"
        printf '    source dir      %s%s%s\n' "$BOLD" "${LENS_SOURCE_DIR:-$INSTALL_DIR/src (clone $LENS_REPO_REF)}" "$RESET"
    else
        printf '    image           %s%s%s (pull: %s)\n' "$BOLD" "$LENS_IMAGE" "$RESET" "$LENS_PULL_POLICY"
    fi
    printf '    https           %s%s%s\n' "$BOLD" "$([[ "$ENABLE_HTTPS" == 1 ]] && echo enabled || echo disabled)" "$RESET"
    printf '    database        %s%s%s\n' "$BOLD" "$([[ "$DB_MODE" == "embedded" ]] && echo "Compose postgres:16-alpine" || echo "$DB_ENGINE at $DB_HOST:$DB_PORT/$DB_NAME")" "$RESET"
    printf '    kubeconfig      %s%s%s\n' "$BOLD" "$([[ "${LENS_MOUNT_KUBE:-0}" == 1 ]] && echo "$LENS_KUBE_MOUNT_MODE ($HOST_KUBECONFIG)" || echo "not mounted (UI cluster upload remains available)")" "$RESET"
    printf '    blis            %s%s%s\n' "$BOLD" "$([[ "$INSTALL_BLIS" == 1 ]] && echo "enabled ($BLIS_REF)" || echo disabled)" "$RESET"
    echo

    if ! confirm "Proceed with installation" "Y"; then
        warn "Aborted by user."
        exit 1
    fi
    if confirm "Start Lens after installing" "Y"; then
        START_AFTER_INSTALL=1
    else
        START_AFTER_INSTALL=0
    fi
}

# ---- Embedded Compose files (must match deploy/compose*.yaml byte-for-byte) --
write_embedded_compose_yaml() {
    # BEGIN EMBEDDED compose.yaml
    cat <<'__LENS_COMPOSE_YAML_EOF__' > "$1"
services:
  postgres:
    image: postgres:16-alpine
    profiles: ["bundled-db"]
    restart: unless-stopped
    stop_grace_period: 30s
    security_opt:
      - no-new-privileges:true
    environment:
      POSTGRES_DB: ${DB_NAME:-lens}
      POSTGRES_USER: ${DB_USER:-lens}
      POSTGRES_PASSWORD: ${DB_EMBEDDED_PASSWORD:-}
    volumes:
      - lens_pgdata:/var/lib/postgresql/data
    healthcheck:
      test: ["CMD-SHELL", 'pg_isready -U "$$POSTGRES_USER" -d "$$POSTGRES_DB"']
      interval: 5s
      timeout: 5s
      retries: 10
      start_period: 10s

  app:
    profiles: ["default"]
    image: ${LENS_IMAGE:-ghcr.io/llm-d-incubation/llm-d-lens:latest}
    pull_policy: ${LENS_PULL_POLICY:-missing}
    init: true
    stop_grace_period: 30s
    restart: unless-stopped
    security_opt:
      - no-new-privileges:true
    cap_drop:
      - ALL
    ports:
      - "${APP_BIND_HOST:-0.0.0.0}:${APP_PORT:-3000}:${APP_PORT:-3000}"
    extra_hosts:
      - "host.docker.internal:host-gateway"
    depends_on:
      postgres:
        condition: service_healthy
        required: false
    environment:
      BACKEND_PORT: ${APP_PORT:-3000}
      ENABLE_HTTPS: ${ENABLE_HTTPS:-1}
      LENS_DATA_DIR: /var/lib/lens
      LENS_CACHE_DIR: /var/cache/lens
      LENS_LOG_DIR: /var/log/lens
      LLM_D_BENCH_DB_BOOTSTRAP_FILE: /var/lib/lens/db-bootstrap.json
      LLM_D_BENCH_EMBEDDED_DB_DIR: /var/lib/lens/db/data
      LENS_DB_ENGINE: ${LENS_DB_ENGINE:-postgresql}
      LENS_DB_HOST: ${LENS_DB_HOST:-}
      LENS_DB_PORT: ${LENS_DB_PORT:-}
      LENS_DB_NAME: ${LENS_DB_NAME:-${DB_NAME:-lens}}
      LENS_DB_USER: ${LENS_DB_USER:-${DB_USER:-lens}}
      LENS_DB_PASSWORD: ${LENS_DB_PASSWORD:-}
      LENS_AUTO_MIGRATE: ${LENS_AUTO_MIGRATE:-0}
      LENS_PUBLIC_HOST: ${LENS_PUBLIC_HOST:-}
      LENS_MODEL_GATEWAY_AUTHZ_TLS_INSECURE: ${LENS_MODEL_GATEWAY_AUTHZ_TLS_INSECURE:-}
      KUBECONFIG: ${KUBECONFIG:-}
      LENS_KUBECONFIG_EGRESS_ALLOWLIST: ${LENS_KUBECONFIG_EGRESS_ALLOWLIST:-}
      LLM_D_BENCH_DATABASE_URL: ${LLM_D_BENCH_DATABASE_URL:-}
      HTTP_PROXY: ${HTTP_PROXY:-}
      HTTPS_PROXY: ${HTTPS_PROXY:-}
      NO_PROXY: ${NO_PROXY:-}
      http_proxy: ${http_proxy:-}
      https_proxy: ${https_proxy:-}
      no_proxy: ${no_proxy:-}
      SSL_CERT_FILE: ${SSL_CERT_FILE:-}
      REQUESTS_CA_BUNDLE: ${REQUESTS_CA_BUNDLE:-}
      NODE_EXTRA_CA_CERTS: ${NODE_EXTRA_CA_CERTS:-}
      TLS_CA_FILE: ${TLS_CA_FILE:-}
    volumes:
      - lens_data:/var/lib/lens
      - lens_cache:/var/cache/lens
      - lens_logs:/var/log/lens
      - lens_certs:/etc/lens/certs:ro

volumes:
  lens_data:
  lens_cache:
  lens_logs:
  lens_certs:
  lens_pgdata:
__LENS_COMPOSE_YAML_EOF__
    # END EMBEDDED compose.yaml
}

write_embedded_compose_kube_yaml() {
    # BEGIN EMBEDDED compose.kube.yaml
    cat <<'__LENS_COMPOSE_KUBE_YAML_EOF__' > "$1"
services:
  app:
    environment:
      KUBECONFIG: /etc/lens/kube/config
    volumes:
      - "${HOST_KUBECONFIG:-${HOME}/.kube/config}:/etc/lens/kube/config:ro"

  backend:
    profiles: ["dev"]
    image: ${LENS_DEV_BACKEND_IMAGE:-${COMPOSE_PROJECT_NAME:-lens}-backend:dev}
    environment:
      KUBECONFIG: /etc/lens/kube/config
    volumes:
      - "${HOST_KUBECONFIG:-${HOME}/.kube/config}:/etc/lens/kube/config:ro"
__LENS_COMPOSE_KUBE_YAML_EOF__
    # END EMBEDDED compose.kube.yaml
}

write_compose_network_overlay() {
    local target="$1" net="$2" mode="$3"
    if [[ "$mode" == "dev" ]]; then
        cat <<EOF > "$target"
services:
  backend:
    networks:
      - default
      - lens_extra_net
networks:
  lens_extra_net:
    name: "${net}"
    external: true
EOF
    else
        cat <<EOF > "$target"
services:
  app:
    networks:
      - default
      - lens_extra_net
networks:
  lens_extra_net:
    name: "${net}"
    external: true
EOF
    fi
}

# ---- Kubeconfig flattening & localhost rewrite (no host Python required) ----
kubeconfig_flatten_raw() {
    local src="$1"
    if [[ ! -r "$src" ]]; then
        fail "Kubeconfig file is not readable: $src"
        return 1
    fi
    if command -v kubectl >/dev/null 2>&1; then
        KUBECONFIG="$src" kubectl config view --flatten --raw
        return $?
    fi
    if grep -Eq '^[[:space:]]*(certificate-authority|client-certificate|client-key):[[:space:]]*[^[:space:]]+' "$src" 2>/dev/null; then
        warn "Host 'kubectl' not found; kubeconfig references external cert/key files that may not exist inside the container."
    fi
    cat "$src"
}

kubeconfig_rewrite_localhost_stream() {
    # POSIX/BSD-safe awk filter: rewrites 127.0.0.1 / localhost cluster servers
    # to host.docker.internal and adds tls-server-name: localhost on those clusters
    # without setting insecure-skip-tls-verify.
    awk '
    function flush_item(    i, line, trimmed) {
        if (item_len == 0) return
        for (i = 1; i <= item_len; i++) {
            line = item[i]
            print line
            if (rewritten && !has_tls_name && i == server_idx) {
                print server_indent "tls-server-name: localhost"
            }
        }
        item_len = 0
        rewritten = 0
        has_tls_name = 0
        server_idx = 0
        server_indent = ""
    }
    BEGIN {
        in_clusters = 0
        item_len = 0
        rewritten = 0
        has_tls_name = 0
        server_idx = 0
        server_indent = ""
    }
    {
        if ($0 ~ /^clusters:[[:space:]]*$/) {
            flush_item()
            in_clusters = 1
            print $0
            next
        }
        if (in_clusters && $0 ~ /^[a-zA-Z0-9_-]+:/) {
            flush_item()
            in_clusters = 0
            print $0
            next
        }
        if (!in_clusters) {
            print $0
            next
        }
        if ($0 ~ /^[[:space:]]*-[[:space:]]/) {
            flush_item()
        }
        item_len++
        if ($0 ~ /^[[:space:]]*tls-server-name:[[:space:]]*/) {
            has_tls_name = 1
        }
        if ($0 ~ /^[[:space:]]*server:[[:space:]]*['"'"'"]?https?:\/\/(127\.0\.0\.1|localhost)(:[0-9]+)?(\/.*)?['"'"'"]?[[:space:]]*$/) {
            match($0, /^[[:space:]]*/)
            server_indent = substr($0, 1, RLENGTH)
            sub(/https:\/\/127\.0\.0\.1/, "https://host.docker.internal")
            sub(/https:\/\/localhost/, "https://host.docker.internal")
            sub(/http:\/\/127\.0\.0\.1/, "http://host.docker.internal")
            sub(/http:\/\/localhost/, "http://host.docker.internal")
            rewritten = 1
            server_idx = item_len
        }
        item[item_len] = $0
    }
    END {
        flush_item()
    }
    '
}

# ---- Configuration writers (.env, .lens-install.json, lensctl) ---------------
acquire_dev_source() {
    [[ "$LENS_INSTALL_MODE" == "dev" ]] || return 0
    step "Preparing dev mode source tree"
    if [[ "$EXPLICIT_SOURCE_DIR" == 1 ]]; then
        LENS_SOURCE_MANAGED=0
        ok "Using existing checkout: $LENS_SOURCE_DIR"
    else
        LENS_SOURCE_DIR="$INSTALL_DIR/src"
        LENS_SOURCE_MANAGED=1
        info "Cloning $LENS_REPO_URL ($LENS_REPO_REF) into $LENS_SOURCE_DIR ..."
        if ! git clone --branch "$LENS_REPO_REF" --depth 1 -- "$LENS_REPO_URL" "$LENS_SOURCE_DIR" 2>/dev/null; then
            rm -rf -- "$LENS_SOURCE_DIR"
            git clone -- "$LENS_REPO_URL" "$LENS_SOURCE_DIR"
            git -C "$LENS_SOURCE_DIR" checkout -- "$LENS_REPO_REF"
        fi
        ok "Cloned repository to $LENS_SOURCE_DIR"
    fi
    detect_wsl2_and_mounts
}

prepare_install_files() {
    step "Writing installation configuration"
    mkdir -p "$INSTALL_DIR"
    COMPOSE_PROJECT_NAME="$(compute_project_name "$INSTALL_DIR")"

    if [[ -z "$LENS_PUBLIC_HOST" ]]; then
        LENS_PUBLIC_HOST="$(detect_lan_ip)"
    fi
    if [[ -z "$TLS_HOST" ]]; then
        TLS_HOST="$LENS_PUBLIC_HOST"
    fi

    local db_host_eff="$DB_HOST" db_port_eff="$DB_PORT" db_user_eff="$DB_USER" db_pass_eff="$DB_PASSWORD"
    if [[ "$DB_MODE" == "embedded" ]]; then
        db_host_eff="postgres"
        db_port_eff="5432"
        db_user_eff="${DB_USER:-lens}"
        if [[ -z "$DB_EMBEDDED_PASSWORD" ]]; then
            DB_EMBEDDED_PASSWORD="$(generate_random_hex_24)"
            DB_EMBEDDED_PASSWORD_AUTOGEN=1
        fi
        db_pass_eff="$DB_EMBEDDED_PASSWORD"
    fi

    local profiles="${LENS_INSTALL_MODE}"
    if [[ "$DB_MODE" == "embedded" ]]; then
        profiles="${profiles},bundled-db"
    fi

    local authz_tls_insecure="$LENS_MODEL_GATEWAY_AUTHZ_TLS_INSECURE"
    if [[ -z "$authz_tls_insecure" ]]; then
        if [[ "$ENABLE_HTTPS" == 1 && -z "$TLS_CA_FILE" && -z "$TLS_CERT_FILE" ]]; then
            authz_tls_insecure="1"
        else
            authz_tls_insecure="0"
        fi
    fi
    LENS_MODEL_GATEWAY_AUTHZ_TLS_INSECURE="$authz_tls_insecure"

    local tls_byo="0"
    [[ -n "$TLS_CERT_FILE" ]] && tls_byo="1"

    local lens_uid="1000" lens_gid="1000"
    if [[ "$LENS_INSTALL_MODE" == "dev" && "$(uname -s)" == "Linux" && "$ROOTLESS_DOCKER" != 1 ]]; then
        local uid_now gid_now
        uid_now="$(id -u)"
        gid_now="$(id -g)"
        if [[ "$uid_now" != "0" ]]; then
            lens_uid="$uid_now"
            lens_gid="$gid_now"
        fi
    fi

    local kube_mount_effective="none" container_kubeconfig="" resolved_host_kube=""
    if [[ "${LENS_MOUNT_KUBE:-0}" == 1 ]]; then
        resolved_host_kube="$(abs_path "$HOST_KUBECONFIG")"
        kube_mount_effective="$LENS_KUBE_MOUNT_MODE"
        if [[ "$LENS_KUBE_MOUNT_MODE" == "direct" ]]; then
            container_kubeconfig="/etc/lens/kube/config"
        else
            container_kubeconfig="/var/lib/lens/kube/config"
        fi
    fi

    if [[ "$LENS_INSTALL_MODE" == "dev" ]]; then
        if [[ ! -f "$LENS_SOURCE_DIR/deploy/compose.yaml" || ! -f "$LENS_SOURCE_DIR/deploy/compose.dev.yaml" ]]; then
            fail "Missing deploy/compose.yaml or deploy/compose.dev.yaml in $LENS_SOURCE_DIR"
            exit 1
        fi
    else
        write_embedded_compose_yaml "$INSTALL_DIR/compose.yaml"
    fi

    if [[ "$kube_mount_effective" == "direct" ]]; then
        if [[ "$LENS_INSTALL_MODE" == "dev" && -f "$LENS_SOURCE_DIR/deploy/compose.kube.yaml" ]]; then
            cp "$LENS_SOURCE_DIR/deploy/compose.kube.yaml" "$INSTALL_DIR/compose.kube.yaml"
        else
            write_embedded_compose_kube_yaml "$INSTALL_DIR/compose.kube.yaml"
        fi
    fi

    if [[ -n "$LENS_EXTRA_DOCKER_NETWORK" ]]; then
        write_compose_network_overlay "$INSTALL_DIR/compose.network.yaml" "$LENS_EXTRA_DOCKER_NETWORK" "$LENS_INSTALL_MODE"
    fi

    local old_umask env_file="$INSTALL_DIR/.env"
    old_umask="$(umask)"
    umask 077
    : > "$env_file"
    chmod 600 "$env_file"
    {
        printf '# Generated by scripts/LensInstaller-Docker.sh\n'
        printf 'COMPOSE_PROJECT_NAME=%s\n' "$(env_format_value "$COMPOSE_PROJECT_NAME")"
        printf 'COMPOSE_PROFILES=%s\n' "$(env_format_value "$profiles")"
        printf 'LENS_INSTALL_MODE=%s\n' "$(env_format_value "$LENS_INSTALL_MODE")"
        printf 'APP_PORT=%s\n' "$APP_PORT"
        printf 'BACKEND_PORT=%s\n' "$BACKEND_PORT"
        printf 'FRONTEND_PORT=%s\n' "$FRONTEND_PORT"
        printf 'APP_BIND_HOST=0.0.0.0\n'
        printf 'ENABLE_HTTPS=%s\n' "$ENABLE_HTTPS"
        printf 'TLS_HOST=%s\n' "$(env_format_value "$TLS_HOST")"
        printf 'LENS_TLS_BYO=%s\n' "$tls_byo"
        printf 'LENS_MODEL_GATEWAY_AUTHZ_TLS_INSECURE=%s\n' "$authz_tls_insecure"
        printf 'LENS_IMAGE=%s\n' "$(env_format_value "$LENS_IMAGE")"
        printf 'LENS_IMAGE_REGISTRY=%s\n' "$(env_format_value "$LENS_IMAGE_REGISTRY")"
        printf 'LENS_IMAGE_REPO=%s\n' "$(env_format_value "$LENS_IMAGE_REPO")"
        printf 'LENS_IMAGE_TAG=%s\n' "$(env_format_value "$LENS_IMAGE_TAG")"
        printf 'LENS_PULL_POLICY=%s\n' "$(env_format_value "$LENS_PULL_POLICY")"
        [[ -n "$LENS_PLATFORM" ]] && printf 'LENS_PLATFORM=%s\n' "$(env_format_value "$LENS_PLATFORM")"
        printf 'LENS_PUBLIC_HOST=%s\n' "$(env_format_value "$LENS_PUBLIC_HOST")"
        printf 'DB_MODE=%s\n' "$(env_format_value "$DB_MODE")"
        printf 'DB_NAME=%s\n' "$(env_format_value "$DB_NAME")"
        printf 'DB_USER=%s\n' "$(env_format_value "$db_user_eff")"
        printf 'LENS_DB_ENGINE=%s\n' "$(env_format_value "$DB_ENGINE")"
        printf 'LENS_DB_HOST=%s\n' "$(env_format_value "$db_host_eff")"
        printf 'LENS_DB_PORT=%s\n' "$db_port_eff"
        printf 'LENS_DB_NAME=%s\n' "$(env_format_value "$DB_NAME")"
        printf 'LENS_DB_USER=%s\n' "$(env_format_value "$db_user_eff")"
        printf 'LENS_DB_PASSWORD=%s\n' "$(env_format_value "$db_pass_eff")"
        if [[ "$DB_MODE" == "embedded" ]]; then
            printf 'DB_EMBEDDED_PASSWORD=%s\n' "$(env_format_value "$db_pass_eff")"
        fi
        if [[ "$ENABLE_HTTPS" == 1 && -n "$TLS_CA_FILE" ]]; then
            printf 'TLS_CA_FILE=/etc/lens/certs/ca.crt\n'
        fi
        if [[ "$LENS_INSTALL_MODE" == "dev" ]]; then
            printf 'LENS_SOURCE_DIR=%s\n' "$(env_format_value "$LENS_SOURCE_DIR")"
            printf 'LENS_UID=%s\n' "$lens_uid"
            printf 'LENS_GID=%s\n' "$lens_gid"
            if [[ "$ENABLE_HTTPS" == 1 ]]; then
                printf 'TLS_CERT_FILE=/etc/lens/certs/prism.crt\n'
                printf 'TLS_KEY_FILE=/etc/lens/certs/prism.key\n'
                printf 'VITE_API_PROXY_TARGET=https://backend:%s\n' "$APP_PORT"
                printf 'VITE_AUTH_PROXY_TARGET=https://backend:%s\n' "$APP_PORT"
            else
                printf 'VITE_API_PROXY_TARGET=http://backend:%s\n' "$APP_PORT"
                printf 'VITE_AUTH_PROXY_TARGET=http://backend:%s\n' "$APP_PORT"
            fi
            [[ -n "$VITE_USE_POLLING" ]] && printf 'VITE_USE_POLLING=%s\n' "$(env_format_value "$VITE_USE_POLLING")"
            [[ -n "$WATCHFILES_FORCE_POLLING" ]] && printf 'WATCHFILES_FORCE_POLLING=%s\n' "$(env_format_value "$WATCHFILES_FORCE_POLLING")"
        fi
        printf 'LENS_KUBE_MOUNT_MODE=%s\n' "$(env_format_value "$kube_mount_effective")"
        printf 'LENS_KUBE_REWRITE_LOCALHOST=%s\n' "$LENS_KUBE_REWRITE_LOCALHOST"
        [[ -n "$resolved_host_kube" ]] && printf 'HOST_KUBECONFIG=%s\n' "$(env_format_value "$resolved_host_kube")"
        [[ -n "$container_kubeconfig" ]] && printf 'KUBECONFIG=%s\n' "$(env_format_value "$container_kubeconfig")"
        [[ -n "$LENS_EXTRA_DOCKER_NETWORK" ]] && printf 'LENS_EXTRA_DOCKER_NETWORK=%s\n' "$(env_format_value "$LENS_EXTRA_DOCKER_NETWORK")"
        if [[ -n "${HTTP_PROXY:-}" ]]; then printf 'HTTP_PROXY=%s\n' "$(env_format_value "$HTTP_PROXY")"; fi
        if [[ -n "${HTTPS_PROXY:-}" ]]; then printf 'HTTPS_PROXY=%s\n' "$(env_format_value "$HTTPS_PROXY")"; fi
        if [[ -n "${NO_PROXY:-}" ]]; then printf 'NO_PROXY=%s\n' "$(env_format_value "$NO_PROXY")"; fi
        if [[ -n "${http_proxy:-}" ]]; then printf 'http_proxy=%s\n' "$(env_format_value "$http_proxy")"; fi
        if [[ -n "${https_proxy:-}" ]]; then printf 'https_proxy=%s\n' "$(env_format_value "$https_proxy")"; fi
        if [[ -n "${no_proxy:-}" ]]; then printf 'no_proxy=%s\n' "$(env_format_value "$no_proxy")"; fi
    } > "$env_file"
    umask "$old_umask"
    ok "Wrote $env_file (mode 0600)"
    if [[ "$DB_MODE" == "embedded" ]]; then
        # .env now carries the embedded password; drop the uninstall copy.
        rm -f -- "$INSTALL_DIR/$DB_CREDENTIALS_FILE_NAME"
    fi

    local now_ts src_managed_json="false" https_json="false"
    now_ts="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
    [[ "$LENS_SOURCE_MANAGED" == 1 ]] && src_managed_json="true"
    [[ "$ENABLE_HTTPS" == 1 ]] && https_json="true"

    cat <<EOF > "$INSTALL_DIR/.lens-install.json"
{
  "mode": "$(json_escape "$LENS_INSTALL_MODE")",
  "installerVersion": "$(json_escape "$LENS_SOURCE_VERSION")",
  "projectName": "$(json_escape "$COMPOSE_PROJECT_NAME")",
  "installDir": "$(json_escape "$INSTALL_DIR")",
  "image": "$(json_escape "$LENS_IMAGE")",
  "sourceDir": "$(json_escape "$LENS_SOURCE_DIR")",
  "sourceManaged": ${src_managed_json},
  "dbMode": "$(json_escape "$DB_MODE")",
  "enableHttps": ${https_json},
  "kubeMountMode": "$(json_escape "$kube_mount_effective")",
  "installedAt": "${now_ts}",
  "updatedAt": "${now_ts}"
}
EOF
    chmod 600 "$INSTALL_DIR/.lens-install.json"
    ok "Wrote $INSTALL_DIR/.lens-install.json"

    write_lensctl "$INSTALL_DIR/lensctl"
}

write_lensctl() {
    local target="$1"
    cat <<'__LENS_CTL_EOF__' > "$target"
#!/usr/bin/env bash
# lensctl — lifecycle controller for Docker-based llm-d Lens installations.
# Strictly Bash 3.2 + BSD/POSIX compatible.
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
ENV_FILE="$ROOT_DIR/.env"
META_FILE="$ROOT_DIR/.lens-install.json"
CALLER_KUBECONFIG="${KUBECONFIG:-}"
CALLER_HTTP_PROXY="${HTTP_PROXY:-}"
CALLER_HTTPS_PROXY="${HTTPS_PROXY:-}"
CALLER_NO_PROXY="${NO_PROXY:-}"
CALLER_http_proxy="${http_proxy:-}"
CALLER_https_proxy="${https_proxy:-}"
CALLER_no_proxy="${no_proxy:-}"

log()  { printf '\033[1;36m[lensctl]\033[0m %s\n' "$*"; }
ok()   { printf '\033[1;36m[lensctl]\033[0m \033[32m✔\033[0m %s\n' "$*"; }
warn() { printf '\033[1;33m[lensctl]\033[0m \033[33m⚠\033[0m %s\n' "$*" >&2; }
fail() { printf '\033[1;31m[lensctl]\033[0m \033[31m✖\033[0m %s\n' "$*" >&2; }

to_lower() {
    printf '%s' "$1" | tr '[:upper:]' '[:lower:]'
}

has_newline_or_cr() {
    local nl cr
    nl=$'\n'
    cr=$'\r'
    case "$1" in
        *"$nl"*|*"$cr"*) return 0 ;;
    esac
    return 1
}

validate_safe_token() {
    local val="$1" label="$2"
    if has_newline_or_cr "$val"; then
        fail "$label must not contain newline or carriage return characters."
        exit 1
    fi
    if printf '%s' "$val" | LC_ALL=C grep -q '[[:cntrl:]]' 2>/dev/null; then
        fail "$label must not contain control characters."
        exit 1
    fi
    case "$val" in
        -*) fail "$label must not start with '-' (got '$val')."; exit 1 ;;
        *" "*|*"	"*) fail "$label must not contain whitespace (got '$val')."; exit 1 ;;
    esac
}

abs_path() {
    local p="$1" tilde='~' rest
    case "$p" in
        "$tilde") p="$HOME" ;;
        "$tilde/"*)
            rest=${p#"$tilde/"}
            p="${HOME%/}/$rest"
            ;;
    esac
    case "$p" in
        /*) ;;
        *) p="$PWD/$p" ;;
    esac
    if [[ -d "$p" ]]; then
        (cd "$p" 2>/dev/null && pwd -P) || printf '%s\n' "${p%/}"
        return 0
    fi
    local cur="$p" tail="" base parent
    while [[ "$cur" != "/" && ! -d "$cur" ]]; do
        base="$(basename "$cur")"
        parent="$(dirname "$cur")"
        if [[ "$base" == "." ]]; then
            :
        elif [[ -n "$tail" ]]; then
            tail="$base/$tail"
        else
            tail="$base"
        fi
        if [[ "$parent" == "$cur" ]]; then
            break
        fi
        cur="$parent"
    done
    if [[ -d "$cur" ]]; then
        cur="$(cd "$cur" 2>/dev/null && pwd -P || printf '%s' "$cur")"
    fi
    if [[ -z "$tail" ]]; then
        printf '%s\n' "$cur"
    elif [[ "$cur" == "/" ]]; then
        printf '/%s\n' "$tail"
    else
        printf '%s/%s\n' "$cur" "$tail"
    fi
}

unescape_dq_value() {
    awk '
    BEGIN {
        s = ENVIRON["_LENS_DQ"]
        out = ""
        for (i = 1; i <= length(s); i++) {
            c = substr(s, i, 1)
            if (c == "\\" && i < length(s)) {
                n = substr(s, i + 1, 1)
                if (n == "\\" || n == "\"" || n == "$") {
                    out = out n
                    i++
                    continue
                }
            }
            out = out c
        }
        printf "%s", out
    }'
}

load_env_file() {
    [[ -f "$ENV_FILE" ]] || { fail "Missing $ENV_FILE"; exit 1; }
    local line key val key_re='^[A-Za-z_][A-Za-z0-9_]*$'
    while IFS= read -r line || [[ -n "$line" ]]; do
        line="${line%$'\r'}"
        case "$line" in
            ''|'#'*) continue ;;
            *=*) ;;
            *) continue ;;
        esac
        key="${line%%=*}"
        if ! [[ "$key" =~ $key_re ]]; then
            fail "Invalid variable name in $ENV_FILE: $key"
            exit 1
        fi
        val="${line#*=}"
        case "$val" in
            \"*\")
                val="${val#\"}"
                val="${val%\"}"
                val="$(_LENS_DQ="$val" unescape_dq_value)"
                ;;
            \'*\')
                val="${val#\'}"
                val="${val%\'}"
                ;;
        esac
        export "$key=$val"
    done < "$ENV_FILE"
}

load_env_file

if [[ -n "$CALLER_HTTP_PROXY" ]]; then export HTTP_PROXY="$CALLER_HTTP_PROXY"; fi
if [[ -n "$CALLER_HTTPS_PROXY" ]]; then export HTTPS_PROXY="$CALLER_HTTPS_PROXY"; fi
if [[ -n "$CALLER_NO_PROXY" ]]; then export NO_PROXY="$CALLER_NO_PROXY"; fi
if [[ -n "$CALLER_http_proxy" ]]; then export http_proxy="$CALLER_http_proxy"; fi
if [[ -n "$CALLER_https_proxy" ]]; then export https_proxy="$CALLER_https_proxy"; fi
if [[ -n "$CALLER_no_proxy" ]]; then export no_proxy="$CALLER_no_proxy"; fi

COMPOSE_PROJECT_NAME="${COMPOSE_PROJECT_NAME:-lens}"
LENS_INSTALL_MODE="${LENS_INSTALL_MODE:-default}"
APP_PORT="${APP_PORT:-3000}"
FRONTEND_PORT="${FRONTEND_PORT:-5173}"
ENABLE_HTTPS="${ENABLE_HTTPS:-1}"
TLS_HOST="${TLS_HOST:-localhost}"
LENS_TLS_BYO="${LENS_TLS_BYO:-0}"
LENS_MODEL_GATEWAY_AUTHZ_TLS_INSECURE="${LENS_MODEL_GATEWAY_AUTHZ_TLS_INSECURE:-0}"
DB_MODE="${DB_MODE:-embedded}"
LENS_IMAGE="${LENS_IMAGE:-ghcr.io/llm-d-incubation/llm-d-lens:latest}"
LENS_SOURCE_DIR="${LENS_SOURCE_DIR:-}"
LENS_KUBE_MOUNT_MODE="${LENS_KUBE_MOUNT_MODE:-none}"
LENS_KUBE_REWRITE_LOCALHOST="${LENS_KUBE_REWRITE_LOCALHOST:-0}"
HOST_KUBECONFIG="${CALLER_KUBECONFIG:-${HOST_KUBECONFIG:-$HOME/.kube/config}}"

APP_SVC="app"
if [[ "$LENS_INSTALL_MODE" == "dev" ]]; then
    APP_SVC="backend"
fi

COMPOSE_FILE_ARGS=()
build_compose_args() {
    COMPOSE_FILE_ARGS=()
    if [[ "$LENS_INSTALL_MODE" == "dev" ]]; then
        COMPOSE_FILE_ARGS+=(-f "$LENS_SOURCE_DIR/deploy/compose.yaml" -f "$LENS_SOURCE_DIR/deploy/compose.dev.yaml")
    else
        COMPOSE_FILE_ARGS+=(-f "$ROOT_DIR/compose.yaml")
    fi
    if [[ -f "$ROOT_DIR/compose.kube.yaml" && "$LENS_KUBE_MOUNT_MODE" == "direct" ]]; then
        COMPOSE_FILE_ARGS+=(-f "$ROOT_DIR/compose.kube.yaml")
    fi
    if [[ -f "$ROOT_DIR/compose.network.yaml" ]]; then
        COMPOSE_FILE_ARGS+=(-f "$ROOT_DIR/compose.network.yaml")
    fi
    if [[ -f "$ROOT_DIR/compose.override.yaml" ]]; then
        COMPOSE_FILE_ARGS+=(-f "$ROOT_DIR/compose.override.yaml")
    fi
}

dc() {
    build_compose_args
    if [[ -n "${LENS_PLATFORM:-}" ]]; then
        export DOCKER_DEFAULT_PLATFORM="$LENS_PLATFORM"
    fi
    docker compose --project-directory "$ROOT_DIR" --env-file "$ENV_FILE" \
        "${COMPOSE_FILE_ARGS[@]}" "$@"
}

read_meta_bool() {
    local field="$1"
    [[ -f "$META_FILE" ]] || { printf 'false\n'; return 0; }
    if grep -Eq "\"${field}\"[[:space:]]*:[[:space:]]*true" "$META_FILE"; then
        printf 'true\n'
    else
        printf 'false\n'
    fi
}

read_meta_string() {
    local field="$1"
    [[ -f "$META_FILE" ]] || return 1
    _LENS_FIELD="$field" awk '
    BEGIN { f = "\"" ENVIRON["_LENS_FIELD"] "\":" }
    index($0, f) > 0 {
        rest = substr($0, index($0, f) + length(f))
        sub(/^[[:space:]]*"/, "", rest)
        sub(/"[[:space:]]*,?[[:space:]]*$/, "", rest)
        gsub(/\\"/, "\"", rest)
        gsub(/\\\\/, "\\", rest)
        print rest
        found = 1
        exit
    }
    END { exit !found }
    ' "$META_FILE"
}

json_escape() {
    if has_newline_or_cr "$1"; then
        fail "JSON string value must not contain newlines."
        return 1
    fi
    printf '%s' "$1" | sed 's/\\/\\\\/g; s/"/\\"/g'
}

update_meta_field() {
    local field="$1" val="$2" esc_val tmp
    [[ -f "$META_FILE" ]] || return 0
    esc_val="$(json_escape "$val")"
    tmp="$(mktemp "$META_FILE.XXXXXX")"
    chmod 600 "$tmp"
    _LENS_FIELD="$field" _LENS_VAL="$esc_val" awk '
    BEGIN { f = "\"" ENVIRON["_LENS_FIELD"] "\":"; v = ENVIRON["_LENS_VAL"] }
    {
        idx = index($0, f)
        if (idx > 0) {
            prefix = substr($0, 1, idx + length(f) - 1)
            comma = ($0 ~ /,[[:space:]]*$/) ? "," : ""
            print prefix " \"" v "\"" comma
        } else {
            print $0
        }
    }' "$META_FILE" > "$tmp"
    mv "$tmp" "$META_FILE"
}

env_format_value() {
    local val="$1"
    if has_newline_or_cr "$val"; then
        fail ".env value must not contain newline or carriage return characters."
        return 1
    fi
    case "$val" in
        *" "*|*"	"*|*"'"*|*'"'*|*"#"*|*'$'*|*\\*)
            local esc
            esc="$(printf '%s' "$val" | sed 's/\\/\\\\/g; s/"/\\"/g; s/\$/\\$/g')"
            printf '"%s"' "$esc"
            ;;
        *)
            printf '%s' "$val"
            ;;
    esac
}

update_env_var() {
    local key="$1" val="$2" formatted tmp
    formatted="$(env_format_value "$val")"
    tmp="$(mktemp "$ENV_FILE.XXXXXX")"
    chmod 600 "$tmp"
    _LENS_KEY="$key" _LENS_LINE="${key}=${formatted}" awk '
    BEGIN { k = ENVIRON["_LENS_KEY"] "="; line = ENVIRON["_LENS_LINE"]; replaced = 0 }
    index($0, k) == 1 { print line; replaced = 1; next }
    { print }
    END { if (!replaced) print line }
    ' "$ENV_FILE" > "$tmp"
    mv "$tmp" "$ENV_FILE"
}

port_in_use() {
    local port="$1"
    if command -v ss >/dev/null 2>&1; then
        ss -ltn 2>/dev/null | awk -v p=":$port" 'NR>1 && ($4 ~ p"$") {found=1; exit} END {exit !found}'
        return $?
    fi
    if command -v lsof >/dev/null 2>&1; then
        lsof -nP -iTCP:"$port" -sTCP:LISTEN >/dev/null 2>&1
        return $?
    fi
    if command -v nc >/dev/null 2>&1; then
        nc -z 127.0.0.1 "$port" >/dev/null 2>&1
        return $?
    fi
    (exec 3<>"/dev/tcp/127.0.0.1/$port") >/dev/null 2>&1
}

detect_lan_ip() {
    local ip=""
    if command -v ip >/dev/null 2>&1; then
        ip="$(ip route get 1.1.1.1 2>/dev/null | awk '/src/ {for (i=1; i<=NF; i++) if ($i=="src") {print $(i+1); exit}}' || true)"
        [[ -n "$ip" ]] && { printf '%s\n' "$ip"; return 0; }
    fi
    if command -v ipconfig >/dev/null 2>&1; then
        ip="$(ipconfig getifaddr en0 2>/dev/null || ipconfig getifaddr en1 2>/dev/null || true)"
        [[ -n "$ip" ]] && { printf '%s\n' "$ip"; return 0; }
    fi
    if command -v route >/dev/null 2>&1 && command -v ifconfig >/dev/null 2>&1; then
        local iface=""
        iface="$(route -n get default 2>/dev/null | awk '/interface:/ {print $2; exit}' || true)"
        if [[ -n "$iface" ]]; then
            ip="$(ifconfig "$iface" 2>/dev/null | awk '/inet / {print $2; exit}' || true)"
            [[ -n "$ip" ]] && { printf '%s\n' "$ip"; return 0; }
        fi
    fi
    printf 'localhost\n'
}

wait_for_http() {
    local name="$1" url="$2" attempts="${3:-45}" i=0
    while [[ "$i" -lt "$attempts" ]]; do
        if command -v curl >/dev/null 2>&1; then
            if curl -fsS -k -m 2 "$url" >/dev/null 2>&1; then
                return 0
            fi
        else
            if dc exec -T "$APP_SVC" curl -fsS -k -m 2 "$url" >/dev/null 2>&1; then
                return 0
            fi
        fi
        sleep 1
        i=$((i + 1))
    done
    warn "$name did not become ready at $url — check logs with: $ROOT_DIR/lensctl logs"
    return 1
}

ensure_tls_certs() {
    [[ "$ENABLE_HTTPS" == "1" ]] || return 0
    local extra_sans=""
    [[ "$LENS_INSTALL_MODE" == "dev" ]] && extra_sans="DNS:backend"
    dc up --no-start "$APP_SVC" >/dev/null 2>&1 || true
    local has_cert=0
    if dc run --rm -T --no-deps --entrypoint bash "$APP_SVC" \
        -c 'test -s /etc/lens/certs/prism.crt && test -s /etc/lens/certs/prism.key' >/dev/null 2>&1; then
        has_cert=1
    fi
    if [[ "$has_cert" == 0 ]]; then
        log "Generating self-signed TLS certificate in ${COMPOSE_PROJECT_NAME}_lens_certs ..."
        if ! dc run --rm -T --no-deps \
            -v "${COMPOSE_PROJECT_NAME}_lens_certs:/tmp/lens-certs-rw:rw" \
            -e TLS_EXTRA_SANS="$extra_sans" \
            --entrypoint bash "$APP_SVC" \
            /app/hack/generate-self-signed-cert.sh "${TLS_HOST:-localhost}" /tmp/lens-certs-rw >/dev/null; then
            fail "Failed to generate self-signed TLS certificate in ${COMPOSE_PROJECT_NAME}_lens_certs"
            exit 1
        fi
    fi
}

check_dev_manifest_drift() {
    [[ "$LENS_INSTALL_MODE" == "dev" ]] || return 0
    if [[ ! -d "$LENS_SOURCE_DIR" ]]; then
        fail "Dev source directory not found: $LENS_SOURCE_DIR"
        exit 1
    fi
    local cid_be cid_fe
    cid_be="$(dc ps -q backend 2>/dev/null || true)"
    cid_fe="$(dc ps -q frontend 2>/dev/null || true)"
    if [[ -n "$cid_be" ]]; then
        if ! dc exec -T backend sha256sum -c /opt/lens-python-deps.sha256 >/dev/null 2>&1; then
            warn "Python manifest changed since backend-dev image build — run: $ROOT_DIR/lensctl rebuild backend"
        fi
    fi
    if [[ -n "$cid_fe" ]]; then
        if ! dc exec -T frontend sha256sum -c /opt/lens-frontend-deps.sha256 >/dev/null 2>&1; then
            warn "package-lock.json changed since frontend-dev image build — run: $ROOT_DIR/lensctl rebuild frontend"
        fi
    fi
}

resolve_app_container_name() {
    local cid="${1:-}" cname="" name_re='^[a-zA-Z0-9][a-zA-Z0-9_.-]*$'
    if [[ -z "$cid" ]]; then
        cid="$(dc ps -q "$APP_SVC" 2>/dev/null | head -n1 || true)"
    fi
    [[ -n "$cid" ]] || return 0
    cname="$(docker inspect --format '{{.Name}}' "$cid" 2>/dev/null | head -n1 || true)"
    cname="${cname#/}"
    if [[ "$cname" =~ $name_re ]]; then
        printf '%s\n' "$cname"
    fi
    return 0
}

print_urls_and_creds() {
    local scheme="http" lan_ip
    [[ "$ENABLE_HTTPS" == "1" ]] && scheme="https"
    lan_ip="$(detect_lan_ip)"
    log "llm-d Lens is running:"
    if [[ "$LENS_INSTALL_MODE" == "dev" ]]; then
        log "  frontend  ${scheme}://localhost:${FRONTEND_PORT}  (Vite HMR)"
        [[ "$lan_ip" != "localhost" ]] && log "            ${scheme}://${lan_ip}:${FRONTEND_PORT}  (LAN)"
        log "  backend   ${scheme}://localhost:${APP_PORT}  (API)"
    else
        log "  app       ${scheme}://localhost:${APP_PORT}"
        [[ "$lan_ip" != "localhost" ]] && log "            ${scheme}://${lan_ip}:${APP_PORT}  (LAN)"
    fi
    if [[ "$ENABLE_HTTPS" == "1" ]]; then
        if [[ "$LENS_TLS_BYO" == "1" ]]; then
            log "  HTTPS is enabled using the custom certificate in lens_certs."
        else
            log "  HTTPS uses a self-signed certificate; accept the one-time browser warning to proceed."
        fi
    fi
    if [[ "$LENS_MODEL_GATEWAY_AUTHZ_TLS_INSECURE" == "1" ]]; then
        warn "LENS_MODEL_GATEWAY_AUTHZ_TLS_INSECURE=1 is active: Gateway ext_authz TLS verification is disabled for self-signed HTTPS. Set 0 with a trusted CA for production."
    fi
    if dc exec -T "$APP_SVC" test -f /var/lib/lens/credentials/initial_admin.txt >/dev/null 2>&1; then
        local cname=""
        cname="$(resolve_app_container_name)"
        if [[ -n "$cname" ]]; then
            log "Initial administrator credentials are stored inside container $cname (service '$APP_SVC') at /var/lib/lens/credentials/initial_admin.txt (mode 0600)."
        else
            log "Initial administrator credentials are stored inside the '$APP_SVC' container at /var/lib/lens/credentials/initial_admin.txt (mode 0600)."
        fi
        log "View once with: $ROOT_DIR/lensctl admin-credentials"
    fi
}

cmd_start() {
    if [[ "$LENS_INSTALL_MODE" == "dev" && ! -d "$LENS_SOURCE_DIR" ]]; then
        fail "Dev source directory missing: $LENS_SOURCE_DIR"
        exit 1
    fi
    ensure_tls_certs
    log "Starting Lens stack ($LENS_INSTALL_MODE mode)..."
    dc up -d
    local scheme="http"
    [[ "$ENABLE_HTTPS" == "1" ]] && scheme="https"
    log "Waiting for readiness..."
    wait_for_http "$APP_SVC" "${scheme}://127.0.0.1:${APP_PORT}/api/health" 60
    wait_for_http "$APP_SVC" "${scheme}://127.0.0.1:${APP_PORT}/api/config" 30
    if [[ "$LENS_INSTALL_MODE" == "dev" ]]; then
        wait_for_http "frontend" "${scheme}://127.0.0.1:${FRONTEND_PORT}/" 45
    fi
    check_dev_manifest_drift
    print_urls_and_creds
}

cmd_stop() {
    log "Stopping Lens services..."
    dc stop
    ok "Stopped."
}

cmd_restart() {
    log "Restarting Lens services..."
    dc restart "$@"
    local scheme="http"
    [[ "$ENABLE_HTTPS" == "1" ]] && scheme="https"
    wait_for_http "$APP_SVC" "${scheme}://127.0.0.1:${APP_PORT}/api/health" 45
    ok "Restarted."
}

cmd_status() {
    dc ps
    echo
    local scheme="http"
    [[ "$ENABLE_HTTPS" == "1" ]] && scheme="https"
    log "Mode:       $LENS_INSTALL_MODE"
    log "Project:    $COMPOSE_PROJECT_NAME"
    log "DB mode:    $DB_MODE"
    log "Kubeconfig: $LENS_KUBE_MOUNT_MODE"
    if [[ "$LENS_INSTALL_MODE" == "dev" ]]; then
        log "Frontend:   ${scheme}://localhost:${FRONTEND_PORT}"
        log "Backend:    ${scheme}://localhost:${APP_PORT}"
        log "Source dir: $LENS_SOURCE_DIR"
        if [[ -e "$LENS_SOURCE_DIR/.git" ]] && command -v git >/dev/null 2>&1; then
            local branch sha
            branch="$(git -C "$LENS_SOURCE_DIR" rev-parse --abbrev-ref HEAD 2>/dev/null || echo '?')"
            sha="$(git -C "$LENS_SOURCE_DIR" rev-parse --short HEAD 2>/dev/null || echo '?')"
            log "Git HEAD:   $branch ($sha)"
        fi
        check_dev_manifest_drift
    else
        log "URL:        ${scheme}://localhost:${APP_PORT}"
        log "Image:      $LENS_IMAGE"
        local cid digest
        cid="$(dc ps -q app 2>/dev/null || true)"
        if [[ -n "$cid" ]]; then
            digest="$(docker inspect --format '{{index .RepoDigests 0}}' "$LENS_IMAGE" 2>/dev/null || true)"
            if [[ -n "$digest" ]]; then
                log "Digest:     $digest"
            fi
        fi
    fi
}

cmd_logs() {
    dc logs "$@"
}

cmd_rebuild() {
    if [[ "$LENS_INSTALL_MODE" != "dev" ]]; then
        log "lensctl rebuild applies only to dev mode; use '$ROOT_DIR/lensctl upgrade' in default mode."
        return 0
    fi
    if [[ $# -gt 0 ]]; then
        dc build "$@"
        dc up -d --no-deps --force-recreate "$@"
    else
        dc build backend frontend
        dc up -d --no-deps --force-recreate backend frontend
    fi
    ok "Rebuilt dev container(s)."
}

cmd_upgrade() {
    local new_image="" new_tag="" pull_source=0
    while [[ $# -gt 0 ]]; do
        case "$1" in
            --image)
                [[ $# -ge 2 ]] || { fail "Missing value for --image"; exit 1; }
                new_image="$2"; shift 2 ;;
            --image=*)     new_image="${1#*=}"; shift ;;
            --tag)
                [[ $# -ge 2 ]] || { fail "Missing value for --tag"; exit 1; }
                new_tag="$2"; shift 2 ;;
            --tag=*)       new_tag="${1#*=}"; shift ;;
            --pull-source) pull_source=1; shift ;;
            *) fail "Unknown upgrade option: $1"; exit 1 ;;
        esac
    done

    [[ -n "$new_image" ]] && validate_safe_token "$new_image" "--image"
    [[ -n "$new_tag" ]] && validate_safe_token "$new_tag" "--tag"

    if [[ "$LENS_INSTALL_MODE" == "dev" ]]; then
        local src_managed
        src_managed="$(read_meta_bool sourceManaged)"
        if [[ "$src_managed" == "true" || "$pull_source" == 1 ]]; then
            if [[ -n "$(git -C "$LENS_SOURCE_DIR" status --porcelain 2>/dev/null || true)" ]]; then
                fail "Working tree in $LENS_SOURCE_DIR has uncommitted changes; commit/stash before upgrading."
                exit 1
            fi
            log "Pulling latest source in $LENS_SOURCE_DIR ..."
            git -C "$LENS_SOURCE_DIR" pull --ff-only
        else
            log "Skipping git pull on unmanaged --source-dir (pass --pull-source to update)."
        fi
        dc build backend frontend
        if [[ "$DB_MODE" == "embedded" ]]; then
            dc up -d --wait postgres
        fi
        log "Running Alembic migrations..."
        if ! dc run --rm -T --no-deps --workdir /app/apps/backend --entrypoint alembic backend -c alembic.ini upgrade head; then
            fail "Database migration failed! Running containers were left untouched."
            exit 1
        fi
        dc up -d --no-deps --force-recreate backend frontend
        local scheme="http"
        [[ "$ENABLE_HTTPS" == "1" ]] && scheme="https"
        wait_for_http "backend" "${scheme}://127.0.0.1:${APP_PORT}/api/health" 60
        wait_for_http "backend" "${scheme}://127.0.0.1:${APP_PORT}/api/config" 30
        update_meta_field updatedAt "$(date -u +%Y-%m-%dT%H:%M:%SZ)"
        ok "Dev stack upgraded."
        return 0
    fi

    # default mode upgrade
    local prev_image="$LENS_IMAGE" prev_digest="" target_image="$LENS_IMAGE" env_backup=""
    prev_digest="$(docker inspect --format '{{index .RepoDigests 0}}' -- "$LENS_IMAGE" 2>/dev/null || true)"

    if [[ -n "$new_tag" && -z "$new_image" ]]; then
        target_image="${LENS_IMAGE_REGISTRY:-ghcr.io/llm-d-incubation}/${LENS_IMAGE_REPO:-llm-d-lens}:${new_tag}"
    elif [[ -n "$new_image" ]]; then
        target_image="$new_image"
    fi

    env_backup="$(mktemp "$ENV_FILE.backup.XXXXXX")"
    chmod 600 "$env_backup"
    cp "$ENV_FILE" "$env_backup"
    restore_env_on_upgrade_failure() {
        if [[ -n "${env_backup:-}" && -f "$env_backup" ]]; then
            mv "$env_backup" "$ENV_FILE"
        fi
    }

    if [[ -n "$new_tag" ]]; then
        update_env_var LENS_IMAGE_TAG "$new_tag"
    fi
    update_env_var LENS_IMAGE "$target_image"
    LENS_IMAGE="$target_image"

    log "Pulling image $LENS_IMAGE ..."
    if ! LENS_PULL_POLICY=always dc pull app; then
        restore_env_on_upgrade_failure
        fail "Failed to pull $LENS_IMAGE; .env was restored."
        exit 1
    fi

    if [[ "$DB_MODE" == "embedded" ]]; then
        if ! dc up -d --wait postgres; then
            restore_env_on_upgrade_failure
            fail "PostgreSQL failed to become healthy; .env was restored."
            exit 1
        fi
    fi

    log "Running pre-upgrade Alembic database migration..."
    if ! dc run --rm -T --no-deps --workdir /app/apps/backend --entrypoint alembic app -c alembic.ini upgrade head; then
        restore_env_on_upgrade_failure
        fail "Pre-upgrade database migration failed; running 'app' container was NOT replaced and .env was restored."
        fail "Check database backup/status before retrying."
        exit 1
    fi
    rm -f "$env_backup"

    dc up -d --no-deps --force-recreate app

    local scheme="http"
    [[ "$ENABLE_HTTPS" == "1" ]] && scheme="https"
    if ! wait_for_http "app" "${scheme}://127.0.0.1:${APP_PORT}/api/health" 60 || \
       ! wait_for_http "app" "${scheme}://127.0.0.1:${APP_PORT}/api/config" 30; then
        fail "New app container failed readiness check!"
        dc logs --tail 50 app >&2 || true
        if [[ -n "$prev_digest" ]]; then
            fail "Rollback with: $ROOT_DIR/lensctl upgrade --image $prev_digest"
        else
            fail "Rollback with: $ROOT_DIR/lensctl upgrade --image $prev_image"
        fi
        exit 1
    fi

    update_meta_field image "$LENS_IMAGE"
    update_meta_field updatedAt "$(date -u +%Y-%m-%dT%H:%M:%SZ)"
    ok "Upgraded to $LENS_IMAGE."
}

is_unsafe_purge_dir() {
    local dir="$1" home_real
    home_real="$(cd "$HOME" 2>/dev/null && pwd -P || printf '%s' "$HOME")"
    case "$dir" in
        ""|"/"|"$home_real"|"/bin"|"/boot"|"/dev"|"/etc"|"/home"|"/lib"|"/lib64"|"/opt"|"/proc"|"/root"|"/run"|"/sbin"|"/sys"|"/tmp"|"/usr"|"/var"|"/Users"|"/Applications"|"/Library"|"/System"|"/Volumes")
            return 0
            ;;
    esac
    return 1
}

cmd_uninstall() {
    local mode="ask" db_mode="ask" remove_images=0 force=0
    while [[ $# -gt 0 ]]; do
        case "$1" in
            --keep-data)     mode="keep"; shift ;;
            --purge)         mode="purge"; shift ;;
            --keep-db)       db_mode="keep"; shift ;;
            --purge-db)      db_mode="purge"; shift ;;
            --remove-images) remove_images=1; shift ;;
            --force)         force=1; shift ;;
            -y|--yes)
                [[ "$mode" == "ask" ]] && mode="keep"
                [[ "$db_mode" == "ask" ]] && db_mode="keep"
                shift
                ;;
            *) fail "Unknown uninstall option: $1"; exit 1 ;;
        esac
    done

    if [[ "$mode" == "ask" ]]; then
        if [[ -t 0 ]]; then
            local reply=""
            read -r -p "Keep Lens data volumes (lens_data, lens_certs, lens_cache, lens_logs) and config? [Y/n] " reply || true
            reply="${reply:-Y}"
            case "$reply" in
                [Yy]*) mode="keep" ;;
                *) mode="purge" ;;
            esac
        else
            warn "Non-interactive uninstall: keeping data volumes (pass --purge to delete)."
            mode="keep"
        fi
    fi

    if [[ "$DB_MODE" == "embedded" && "$db_mode" == "ask" ]]; then
        if [[ -t 0 ]]; then
            local db_reply=""
            if [[ "$mode" == "purge" ]]; then
                # Purging the install deletes the .env password and the lens_data
                # master key, so purging the database too is the coherent default.
                read -r -p "Also delete the bundled PostgreSQL volume (${COMPOSE_PROJECT_NAME}_lens_pgdata)? Keeping it also keeps ${COMPOSE_PROJECT_NAME}_lens_data and the database password for a reinstall. [Y/n] " db_reply || true
                db_reply="${db_reply:-Y}"
            else
                read -r -p "Delete the bundled PostgreSQL volume (${COMPOSE_PROJECT_NAME}_lens_pgdata)? [y/N] " db_reply || true
                db_reply="${db_reply:-N}"
            fi
            case "$db_reply" in
                [Yy]*) db_mode="purge" ;;
                *) db_mode="keep" ;;
            esac
        else
            warn "Non-interactive uninstall: keeping PostgreSQL volume (pass --purge-db to delete)."
            db_mode="keep"
        fi
    fi

    local src_managed="false"
    if [[ "$mode" == "purge" ]]; then
        if is_unsafe_purge_dir "$ROOT_DIR"; then
            fail "Refusing to purge unsafe directory: $ROOT_DIR"
            exit 1
        fi
        if [[ ! -f "$META_FILE" ]]; then
            fail "Refusing to purge $ROOT_DIR: missing $META_FILE marker."
            exit 1
        fi
        local meta_dir=""
        meta_dir="$(read_meta_string installDir 2>/dev/null || true)"
        if [[ -z "$meta_dir" || "$(abs_path "$meta_dir")" != "$ROOT_DIR" ]]; then
            fail "Refusing to purge $ROOT_DIR: $META_FILE installDir ('$meta_dir') does not match."
            exit 1
        fi
        if [[ -e "$ROOT_DIR/.git" ]]; then
            fail "Refusing to purge $ROOT_DIR because it is a git repository."
            exit 1
        fi
        src_managed="$(read_meta_bool sourceManaged)"
        if [[ "$src_managed" == "true" && -e "$ROOT_DIR/src/.git" && "$force" != 1 ]]; then
            if [[ -n "$(git -C "$ROOT_DIR/src" status --porcelain 2>/dev/null || true)" ]]; then
                fail "$ROOT_DIR/src has uncommitted git changes; commit/stash or pass --force to purge."
                exit 1
            fi
        fi
        if [[ "$src_managed" != "true" && -n "$LENS_SOURCE_DIR" ]]; then
            local src_real
            src_real="$(abs_path "$LENS_SOURCE_DIR")"
            if [[ "$ROOT_DIR" == "$src_real" || "$src_real" == "$ROOT_DIR"/* ]]; then
                fail "Refusing to purge $ROOT_DIR because it contains or matches unmanaged --source-dir ($src_real)."
                exit 1
            fi
        fi
    fi

    log "Stopping and removing containers and Compose network..."
    dc down --remove-orphans || true

    if [[ "$db_mode" == "purge" && "$DB_MODE" == "embedded" ]]; then
        log "Removing database volume ${COMPOSE_PROJECT_NAME}_lens_pgdata..."
        docker volume rm -- "${COMPOSE_PROJECT_NAME}_lens_pgdata" >/dev/null 2>&1 || true
    fi

    if [[ "$remove_images" == 1 ]]; then
        log "Removing Lens image(s)..."
        if [[ "$LENS_INSTALL_MODE" == "dev" ]]; then
            docker image rm -- "${COMPOSE_PROJECT_NAME}-backend" "${COMPOSE_PROJECT_NAME}-frontend" >/dev/null 2>&1 || true
        else
            docker image rm -- "$LENS_IMAGE" >/dev/null 2>&1 || true
        fi
    fi

    if [[ "$mode" == "purge" ]]; then
        # A kept bundled database stays usable only with its password (from
        # .env) and the master key in lens_data that decrypts provider secrets
        # stored in it, so keep both alongside it.
        local keep_db_state=0
        [[ "$DB_MODE" == "embedded" && "$db_mode" != "purge" ]] && keep_db_state=1

        log "Removing Lens data volumes..."
        if [[ "$keep_db_state" == 1 ]]; then
            docker volume rm -- \
                "${COMPOSE_PROJECT_NAME}_lens_certs" \
                "${COMPOSE_PROJECT_NAME}_lens_cache" \
                "${COMPOSE_PROJECT_NAME}_lens_logs" >/dev/null 2>&1 || true
        else
            docker volume rm -- \
                "${COMPOSE_PROJECT_NAME}_lens_data" \
                "${COMPOSE_PROJECT_NAME}_lens_certs" \
                "${COMPOSE_PROJECT_NAME}_lens_cache" \
                "${COMPOSE_PROJECT_NAME}_lens_logs" >/dev/null 2>&1 || true
        fi

        cd / || exit 1
        if [[ "$keep_db_state" == 1 ]]; then
            # Write the credentials before deleting anything else so a failure
            # cannot lose the only copy of the password.
            local creds_name=".lens-db-credentials.env" creds_file old_umask
            local db_pw="${DB_EMBEDDED_PASSWORD:-${LENS_DB_PASSWORD:-}}"
            creds_file="$ROOT_DIR/$creds_name"
            if [[ -z "$db_pw" ]]; then
                warn "No embedded database password found in $ENV_FILE; a reinstall will need the original password."
            fi
            old_umask="$(umask)"
            umask 077
            rm -f -- "$creds_file"
            {
                printf '# Kept by lensctl uninstall --purge with the bundled database; reused by a reinstall into this directory.\n'
                printf 'COMPOSE_PROJECT_NAME=%s\n' "$(env_format_value "$COMPOSE_PROJECT_NAME")"
                printf 'DB_NAME=%s\n' "$(env_format_value "${DB_NAME:-lens}")"
                printf 'DB_USER=%s\n' "$(env_format_value "${DB_USER:-lens}")"
                printf 'DB_EMBEDDED_PASSWORD=%s\n' "$(env_format_value "$db_pw")"
            } > "$creds_file"
            chmod 600 "$creds_file"
            umask "$old_umask"
            find "$ROOT_DIR" -mindepth 1 -maxdepth 1 ! -name "$creds_name" -exec rm -rf -- {} +
            ok "Purged installation at $ROOT_DIR; kept the bundled database."
            warn "Kept ${COMPOSE_PROJECT_NAME}_lens_pgdata (database) and ${COMPOSE_PROJECT_NAME}_lens_data (master key that decrypts provider secrets stored in the database)."
            warn "Saved the database password to $creds_file (mode 0600); reinstalling into $ROOT_DIR reuses it."
            warn "To delete everything instead: docker volume rm -- ${COMPOSE_PROJECT_NAME}_lens_pgdata ${COMPOSE_PROJECT_NAME}_lens_data && rm -rf -- $ROOT_DIR"
        else
            rm -rf -- "$ROOT_DIR"
            ok "Purged installation at $ROOT_DIR."
        fi
    else
        ok "Containers removed; data volumes and $ROOT_DIR preserved."
    fi
}

cmd_admin_credentials() {
    local cid cname=""
    cid="$(dc ps -q "$APP_SVC" 2>/dev/null | head -n1 || true)"
    if [[ -z "$cid" ]]; then
        fail "$APP_SVC container is not running. Start Lens first with: $ROOT_DIR/lensctl start"
        exit 1
    fi
    if ! dc exec -T "$APP_SVC" test -f /var/lib/lens/credentials/initial_admin.txt >/dev/null 2>&1; then
        cname="$(resolve_app_container_name "$cid")"
        if [[ -n "$cname" ]]; then
            log "Initial admin credentials file is not present inside container $cname (service '$APP_SVC') at /var/lib/lens/credentials/initial_admin.txt (it is automatically removed after the first password change)."
        else
            log "Initial admin credentials file is not present inside the '$APP_SVC' container at /var/lib/lens/credentials/initial_admin.txt (it is automatically removed after the first password change)."
        fi
        return 0
    fi
    dc exec -T "$APP_SVC" cat /var/lib/lens/credentials/initial_admin.txt
}

kubeconfig_flatten_raw() {
    local src="$1"
    if [[ ! -r "$src" ]]; then
        fail "Kubeconfig file not readable: $src"
        return 1
    fi
    if command -v kubectl >/dev/null 2>&1; then
        KUBECONFIG="$src" kubectl config view --flatten --raw
        return $?
    fi
    cat "$src"
}

kubeconfig_rewrite_localhost_stream() {
    awk '
    function flush_item(    i, line) {
        if (item_len == 0) return
        for (i = 1; i <= item_len; i++) {
            line = item[i]
            print line
            if (rewritten && !has_tls_name && i == server_idx) {
                print server_indent "tls-server-name: localhost"
            }
        }
        item_len = 0; rewritten = 0; has_tls_name = 0; server_idx = 0; server_indent = ""
    }
    BEGIN { in_clusters = 0; item_len = 0; rewritten = 0; has_tls_name = 0; server_idx = 0; server_indent = "" }
    {
        if ($0 ~ /^clusters:[[:space:]]*$/) { flush_item(); in_clusters = 1; print $0; next }
        if (in_clusters && $0 ~ /^[a-zA-Z0-9_-]+:/) { flush_item(); in_clusters = 0; print $0; next }
        if (!in_clusters) { print $0; next }
        if ($0 ~ /^[[:space:]]*-[[:space:]]/) { flush_item() }
        item_len++
        if ($0 ~ /^[[:space:]]*tls-server-name:[[:space:]]*/) { has_tls_name = 1 }
        if ($0 ~ /^[[:space:]]*server:[[:space:]]*['"'"'"]?https?:\/\/(127\.0\.0\.1|localhost)(:[0-9]+)?(\/.*)?['"'"'"]?[[:space:]]*$/) {
            match($0, /^[[:space:]]*/)
            server_indent = substr($0, 1, RLENGTH)
            sub(/https:\/\/127\.0\.0\.1/, "https://host.docker.internal")
            sub(/https:\/\/localhost/, "https://host.docker.internal")
            sub(/http:\/\/127\.0\.0\.1/, "http://host.docker.internal")
            sub(/http:\/\/localhost/, "http://host.docker.internal")
            rewritten = 1
            server_idx = item_len
        }
        item[item_len] = $0
    }
    END { flush_item() }
    '
}

cmd_kubeconfig() {
    local sub="${1:-}"
    shift || true
    case "$sub" in
        export)
            local rewrite=0 src="$HOST_KUBECONFIG"
            while [[ $# -gt 0 ]]; do
                case "$1" in
                    --rewrite-localhost) rewrite=1; shift ;;
                    --kubeconfig)
                        [[ $# -ge 2 ]] || { fail "Missing value for --kubeconfig"; exit 1; }
                        src="$2"; shift 2 ;;
                    --kubeconfig=*)      src="${1#*=}"; shift ;;
                    *) fail "Unknown kubeconfig export option: $1"; exit 1 ;;
                esac
            done
            src="$(abs_path "$src")"
            if [[ "$rewrite" == 1 ]]; then
                kubeconfig_flatten_raw "$src" | kubeconfig_rewrite_localhost_stream
            else
                kubeconfig_flatten_raw "$src"
            fi
            ;;
        sync)
            local rewrite="$LENS_KUBE_REWRITE_LOCALHOST" src="$HOST_KUBECONFIG"
            while [[ $# -gt 0 ]]; do
                case "$1" in
                    --rewrite-localhost) rewrite=1; shift ;;
                    --kubeconfig)
                        [[ $# -ge 2 ]] || { fail "Missing value for --kubeconfig"; exit 1; }
                        src="$2"; shift 2 ;;
                    --kubeconfig=*)      src="${1#*=}"; shift ;;
                    *) fail "Unknown kubeconfig sync option: $1"; exit 1 ;;
                esac
            done
            src="$(abs_path "$src")"
            log "Syncing flattened kubeconfig ($src) into ${COMPOSE_PROJECT_NAME}_lens_data ..."
            if [[ "$rewrite" == 1 ]]; then
                kubeconfig_flatten_raw "$src" | kubeconfig_rewrite_localhost_stream | \
                    dc run --rm -T --no-deps \
                    --entrypoint bash "$APP_SVC" \
                    -c 'umask 077 && mkdir -p /var/lib/lens/kube && cat > /var/lib/lens/kube/config && chmod 600 /var/lib/lens/kube/config'
            else
                kubeconfig_flatten_raw "$src" | \
                    dc run --rm -T --no-deps \
                    --entrypoint bash "$APP_SVC" \
                    -c 'umask 077 && mkdir -p /var/lib/lens/kube && cat > /var/lib/lens/kube/config && chmod 600 /var/lib/lens/kube/config'
            fi
            local prev_mode="$LENS_KUBE_MOUNT_MODE"
            update_env_var HOST_KUBECONFIG "$src"
            update_env_var KUBECONFIG "/var/lib/lens/kube/config"
            update_env_var LENS_KUBE_MOUNT_MODE "staged"
            ok "Kubeconfig staged in Docker volume ${COMPOSE_PROJECT_NAME}_lens_data (container path /var/lib/lens/kube/config, mode 0600)."
            if [[ "$prev_mode" != "staged" ]] && [[ -n "$(dc ps -q "$APP_SVC" 2>/dev/null || true)" ]]; then
                log "Run '$ROOT_DIR/lensctl start' to recreate running containers with KUBECONFIG=/var/lib/lens/kube/config."
            fi
            ;;
        *)
            fail "Usage: $0 kubeconfig {sync|export [--rewrite-localhost] [--kubeconfig FILE]}"
            exit 1
            ;;
    esac
}

cmd_doctor() {
    log "Running diagnostics for $ROOT_DIR ($LENS_INSTALL_MODE mode)..."
    local issues=0
    if command -v docker >/dev/null 2>&1 && docker info >/dev/null 2>&1; then
        ok "Docker daemon reachable ($(docker info --format '{{.Architecture}}' 2>/dev/null || echo 'unknown'))"
    else
        fail "Docker daemon not reachable"; issues=$((issues + 1))
    fi
    local cver
    cver="$(docker compose version --short 2>/dev/null || true)"
    if [[ -n "$cver" ]]; then
        ok "Docker Compose v$cver"
    else
        fail "Docker Compose v2 missing"; issues=$((issues + 1))
    fi
    local vol
    for vol in lens_data lens_certs lens_cache lens_logs; do
        if docker volume inspect "${COMPOSE_PROJECT_NAME}_${vol}" >/dev/null 2>&1; then
            ok "Volume ${COMPOSE_PROJECT_NAME}_${vol} present"
        else
            warn "Volume ${COMPOSE_PROJECT_NAME}_${vol} not yet created (created on first start)"
        fi
    done
    if [[ "$DB_MODE" == "embedded" ]]; then
        if docker volume inspect "${COMPOSE_PROJECT_NAME}_lens_pgdata" >/dev/null 2>&1; then
            ok "Volume ${COMPOSE_PROJECT_NAME}_lens_pgdata present"
        else
            warn "Volume ${COMPOSE_PROJECT_NAME}_lens_pgdata not yet created"
        fi
    fi
    if dc ps -q "$APP_SVC" >/dev/null 2>&1 && [[ -n "$(dc ps -q "$APP_SVC" 2>/dev/null)" ]]; then
        ok "Service $APP_SVC running"
        if [[ "$ENABLE_HTTPS" == "1" ]]; then
            if dc exec -T "$APP_SVC" test -s /etc/lens/certs/prism.crt >/dev/null 2>&1; then
                ok "TLS certificate present in lens_certs"
            else
                warn "TLS certificate missing in lens_certs"
            fi
        fi
        if [[ "$LENS_KUBE_MOUNT_MODE" != "none" ]]; then
            if dc exec -T "$APP_SVC" kubectl config view --minify >/dev/null 2>&1; then
                ok "Container kubeconfig readable"
            else
                warn "Container kubeconfig not readable or empty"
            fi
        fi
    else
        warn "Service $APP_SVC is not running (ports: app=$APP_PORT)"
        if port_in_use "$APP_PORT"; then
            warn "Host port $APP_PORT is currently bound by another process"
        fi
    fi
    if [[ "$LENS_INSTALL_MODE" == "dev" ]]; then
        if [[ -d "$LENS_SOURCE_DIR" ]]; then
            ok "Dev source directory present: $LENS_SOURCE_DIR"
            local lower_src
            lower_src="$(to_lower "$LENS_SOURCE_DIR")"
            case "$lower_src" in
                /mnt/[a-z]/*)
                    warn "Dev source is on Windows /mnt/ mount (slow I/O; polling required)"
                    ;;
            esac
            check_dev_manifest_drift
        else
            fail "Dev source directory missing: $LENS_SOURCE_DIR"; issues=$((issues + 1))
        fi
    fi
    if [[ "$issues" -gt 0 ]]; then
        fail "Doctor found $issues blocking issue(s)."
        exit 1
    fi
    ok "Doctor checks completed."
}

case "${1:-}" in
    start)             shift; cmd_start "$@" ;;
    stop)              shift; cmd_stop "$@" ;;
    restart)           shift; cmd_restart "$@" ;;
    status)            shift; cmd_status "$@" ;;
    logs)              shift; cmd_logs "$@" ;;
    upgrade)           shift; cmd_upgrade "$@" ;;
    rebuild)           shift; cmd_rebuild "$@" ;;
    uninstall)         shift; cmd_uninstall "$@" ;;
    doctor)            shift; cmd_doctor "$@" ;;
    admin-credentials) shift; cmd_admin_credentials "$@" ;;
    kubeconfig)        shift; cmd_kubeconfig "$@" ;;
    *)
        cat <<USAGE
Usage: $0 <command> [args]
Commands:
  start | stop | restart [svc] | status | logs [-f] [--tail N] [svc]
  upgrade [--image REF | --tag TAG | --pull-source]
  rebuild [svc]
  uninstall [--keep-data|--purge] [--keep-db|--purge-db] [--remove-images] [-y] [--force]
  doctor | admin-credentials
  kubeconfig {sync|export} [--rewrite-localhost] [--kubeconfig FILE]
USAGE
        exit 1
        ;;
esac
__LENS_CTL_EOF__
    chmod 755 "$target"
    ok "Wrote executable $target"
}

# ---- Initial TLS & kubeconfig staging via one-shot containers ----------------
dc_installer() {
    local args=(-f "$INSTALL_DIR/compose.yaml")
    if [[ "$LENS_INSTALL_MODE" == "dev" ]]; then
        args=(-f "$LENS_SOURCE_DIR/deploy/compose.yaml" -f "$LENS_SOURCE_DIR/deploy/compose.dev.yaml")
    fi
    if [[ -f "$INSTALL_DIR/compose.kube.yaml" && "${LENS_MOUNT_KUBE:-0}" == 1 && "$LENS_KUBE_MOUNT_MODE" == "direct" ]]; then
        args+=(-f "$INSTALL_DIR/compose.kube.yaml")
    fi
    if [[ -f "$INSTALL_DIR/compose.network.yaml" ]]; then
        args+=(-f "$INSTALL_DIR/compose.network.yaml")
    fi
    if [[ -f "$INSTALL_DIR/compose.override.yaml" ]]; then
        args+=(-f "$INSTALL_DIR/compose.override.yaml")
    fi
    if [[ -n "${LENS_PLATFORM:-}" ]]; then
        export DOCKER_DEFAULT_PLATFORM="$LENS_PLATFORM"
    fi
    docker compose --project-directory "$INSTALL_DIR" --env-file "$INSTALL_DIR/.env" "${args[@]}" "$@"
}

prepare_images() {
    if [[ "$LENS_INSTALL_MODE" == "dev" ]]; then
        if [[ "$LENS_DEV_BUILD" == 1 ]]; then
            step "Building dev container images"
            dc_installer build backend frontend
            ok "Dev images built"
        fi
    else
        case "$LENS_PULL_POLICY" in
            always)
                step "Pulling Lens image ($LENS_IMAGE)"
                dc_installer pull app
                ;;
            missing)
                if ! docker image inspect -- "$LENS_IMAGE" >/dev/null 2>&1; then
                    step "Pulling Lens image ($LENS_IMAGE)"
                    dc_installer pull app
                else
                    ok "Image cached locally: $LENS_IMAGE"
                fi
                ;;
            never)
                if ! docker image inspect -- "$LENS_IMAGE" >/dev/null 2>&1; then
                    fail "Image '$LENS_IMAGE' not found locally and --pull never was specified."
                    exit 1
                fi
                ok "Using local image (--pull never): $LENS_IMAGE"
                ;;
        esac
    fi
}

setup_tls_volume() {
    [[ "$ENABLE_HTTPS" == 1 ]] || return 0
    step "Configuring TLS certificate in ${COMPOSE_PROJECT_NAME}_lens_certs"
    local app_svc="app" extra_sans=""
    if [[ "$LENS_INSTALL_MODE" == "dev" ]]; then
        app_svc="backend"
        extra_sans="DNS:backend"
    fi

    dc_installer up --no-start "$app_svc" >/dev/null 2>&1 || true

    # Mount lens_certs at a distinct rw path because compose defines /etc/lens/certs:ro
    # and Docker Compose v5+ does not let `run -v` override a service's :ro mount.
    if [[ -n "$TLS_CERT_FILE" && -n "$TLS_KEY_FILE" ]]; then
        dc_installer run --rm -T --no-deps \
            -v "${COMPOSE_PROJECT_NAME}_lens_certs:/tmp/lens-certs-rw:rw" \
            --entrypoint bash "$app_svc" \
            -c 'umask 077 && mkdir -p /tmp/lens-certs-rw && cat > /tmp/lens-certs-rw/prism.crt && chmod 644 /tmp/lens-certs-rw/prism.crt' \
            < "$TLS_CERT_FILE"
        dc_installer run --rm -T --no-deps \
            -v "${COMPOSE_PROJECT_NAME}_lens_certs:/tmp/lens-certs-rw:rw" \
            --entrypoint bash "$app_svc" \
            -c 'umask 077 && mkdir -p /tmp/lens-certs-rw && cat > /tmp/lens-certs-rw/prism.key && chmod 600 /tmp/lens-certs-rw/prism.key' \
            < "$TLS_KEY_FILE"
        ok "Imported custom TLS certificate into ${COMPOSE_PROJECT_NAME}_lens_certs"
    else
        if ! dc_installer run --rm -T --no-deps \
            -v "${COMPOSE_PROJECT_NAME}_lens_certs:/tmp/lens-certs-rw:rw" \
            -e TLS_EXTRA_SANS="$extra_sans" \
            --entrypoint bash "$app_svc" \
            /app/hack/generate-self-signed-cert.sh "$TLS_HOST" /tmp/lens-certs-rw >/dev/null; then
            fail "Failed to generate self-signed TLS certificate in ${COMPOSE_PROJECT_NAME}_lens_certs"
            exit 1
        fi
        ok "Generated self-signed TLS certificate for $TLS_HOST in ${COMPOSE_PROJECT_NAME}_lens_certs"
    fi

    if [[ -n "$TLS_CA_FILE" ]]; then
        dc_installer run --rm -T --no-deps \
            -v "${COMPOSE_PROJECT_NAME}_lens_certs:/tmp/lens-certs-rw:rw" \
            --entrypoint bash "$app_svc" \
            -c 'umask 022 && mkdir -p /tmp/lens-certs-rw && cat > /tmp/lens-certs-rw/ca.crt && chmod 644 /tmp/lens-certs-rw/ca.crt' \
            < "$TLS_CA_FILE"
        ok "Imported TLS CA certificate into ${COMPOSE_PROJECT_NAME}_lens_certs"
    fi
}

setup_kubeconfig_volume() {
    [[ "${LENS_MOUNT_KUBE:-0}" == 1 ]] || return 0
    local src
    src="$(abs_path "$HOST_KUBECONFIG")"
    if [[ ! -r "$src" ]]; then
        fail "Cannot mount kubeconfig — file not readable: $src"
        exit 1
    fi
    if [[ "$LENS_KUBE_MOUNT_MODE" == "direct" ]]; then
        ok "Direct kubeconfig mount configured ($src -> container path /etc/lens/kube/config:ro)"
        return 0
    fi
    step "Staging flattened kubeconfig into ${COMPOSE_PROJECT_NAME}_lens_data"
    local app_svc="app"
    [[ "$LENS_INSTALL_MODE" == "dev" ]] && app_svc="backend"
    if [[ "$LENS_KUBE_REWRITE_LOCALHOST" == 1 ]]; then
        kubeconfig_flatten_raw "$src" | kubeconfig_rewrite_localhost_stream | \
            dc_installer run --rm -T --no-deps \
            --entrypoint bash "$app_svc" \
            -c 'umask 077 && mkdir -p /var/lib/lens/kube && cat > /var/lib/lens/kube/config && chmod 600 /var/lib/lens/kube/config'
    else
        kubeconfig_flatten_raw "$src" | \
            dc_installer run --rm -T --no-deps \
            --entrypoint bash "$app_svc" \
            -c 'umask 077 && mkdir -p /var/lib/lens/kube && cat > /var/lib/lens/kube/config && chmod 600 /var/lib/lens/kube/config'
    fi
    ok "Staged kubeconfig in Docker volume ${COMPOSE_PROJECT_NAME}_lens_data (container path /var/lib/lens/kube/config, mode 0600)"
}

setup_blis_cache() {
    [[ "$INSTALL_BLIS" == 1 ]] || return 0
    step "Installing BLIS simulation runtime ($BLIS_REF) in ${COMPOSE_PROJECT_NAME}_lens_cache"
    local app_svc="app"
    [[ "$LENS_INSTALL_MODE" == "dev" ]] && app_svc="backend"

    if dc_installer run --rm -T --no-deps --entrypoint python "$app_svc" \
        -m llm_d_lens.estimate_tools.blis.install check >/dev/null 2>&1; then
        ok "BLIS simulation runtime is already installed in ${COMPOSE_PROJECT_NAME}_lens_cache"
        return 0
    fi
    if ! dc_installer run --rm -T --no-deps --entrypoint python "$app_svc" \
        -m llm_d_lens.estimate_tools.blis.install download --ref "$BLIS_REF"; then
        fail "BLIS installation failed (re-run with --no-blis to skip)"
        exit 1
    fi
    ok "Installed BLIS simulation runtime ($BLIS_REF) in ${COMPOSE_PROJECT_NAME}_lens_cache"
}

# ---- Release stamp / check ---------------------------------------------------
release_version() {
    if [[ $# -ne 2 ]]; then
        fail "Usage: release stamp|check main|vMAJOR.MINOR.PATCH"
        exit 1
    fi
    if [[ "$PIPE_ENTRY" != 0 ]]; then
        fail "Release maintenance requires a local script file."
        exit 1
    fi
    local action="$1" version="$2" script="${BASH_SOURCE[0]}" embedded
    if [[ "$action" != "stamp" && "$action" != "check" ]]; then
        fail "Expected 'release stamp' or 'release check'."
        exit 1
    fi
    local ver_re='^v[0-9]+\.[0-9]+\.[0-9]+(-[A-Za-z0-9.-]+)?$'
    if [[ "$version" != "main" ]] && ! [[ "$version" =~ $ver_re ]]; then
        fail "Expected 'main' or a vMAJOR.MINOR.PATCH tag (optional prerelease)."
        exit 1
    fi
    if [[ -L "$script" || ! -f "$script" ]]; then
        fail "Expected a regular script file."
        exit 1
    fi
    if [[ "$(grep -c '^LENS_SOURCE_VERSION="[^"]*"$' "$script")" != "1" ]]; then
        fail "Expected exactly one LENS_SOURCE_VERSION assignment in $script."
        exit 1
    fi
    embedded="$(sed -n 's/^LENS_SOURCE_VERSION="\([^"]*\)"$/\1/p' "$script")"
    if [[ "$action" == "stamp" ]]; then
        local dir tmp mode="755"
        dir="$(dirname "$script")"
        [[ -x "$script" ]] || mode="644"
        tmp="$(mktemp "$dir/.LensInstaller-Docker.XXXXXX")"
        awk -v ver="$version" '
            /^LENS_SOURCE_VERSION="[^"]*"$/ { print "LENS_SOURCE_VERSION=\"" ver "\""; next }
            { print }
        ' "$script" > "$tmp"
        chmod "$mode" "$tmp"
        mv "$tmp" "$script"
        printf '[lens-docker] Stamped source version: %s\n' "$version"
    else
        if [[ "$embedded" != "$version" ]]; then
            fail "Embedded version '$embedded' does not match '$version'."
            exit 1
        fi
        printf '[lens-docker] Source version verified: %s\n' "$version"
    fi
}

# ---- Main installer entrypoint -----------------------------------------------
install_main() {
    parse_args "$@"
    print_logo
    validate_inputs

    if [[ "$SILENT" != 1 ]]; then
        setup_tty_if_piped
        interactive_configure
        validate_inputs
    else
        LENS_MOUNT_KUBE="${LENS_MOUNT_KUBE:-0}"
    fi

    clean_existing_install_dir
    validate_install_dir
    preflight_checks
    check_ports_preflight
    check_existing_embedded_db
    [[ -d "$INSTALL_DIR" ]] && INSTALL_DIR_EXISTED_BEFORE=1
    trap cleanup_failed_install EXIT
    acquire_dev_source
    prepare_install_files
    prepare_images
    setup_blis_cache
    setup_tls_volume
    setup_kubeconfig_volume
    INSTALL_COMPLETED=1

    step "Done"
    ok "llm-d Lens installed at $INSTALL_DIR"
    if [[ "$LENS_MODEL_GATEWAY_AUTHZ_TLS_INSECURE" == "1" ]]; then
        warn "LENS_MODEL_GATEWAY_AUTHZ_TLS_INSECURE=1 is active (self-signed HTTPS without trusted CA): Gateway ext_authz TLS verification is disabled. Set 0 with a trusted CA for production."
    fi
    if [[ "$DB_MODE" == "embedded" && "$DB_EMBEDDED_PASSWORD_AUTOGEN" == 1 ]]; then
        info "Generated a random 48-char embedded database password (stored in $INSTALL_DIR/.env with mode 0600)."
    elif [[ "$DB_MODE" == "embedded" && "$DB_EMBEDDED_PASSWORD_REUSED" == 1 ]]; then
        info "Reused the embedded database password of the existing database volume (stored in $INSTALL_DIR/.env with mode 0600)."
    fi
    info "Manage with: $INSTALL_DIR/lensctl {start|stop|restart|status|logs|upgrade|rebuild|uninstall|doctor|admin-credentials|kubeconfig}"

    if [[ "$START_AFTER_INSTALL" == 1 ]]; then
        step "Starting llm-d Lens"
        "$INSTALL_DIR/lensctl" start
    else
        info "Not starting automatically (--no-start) — run '$INSTALL_DIR/lensctl start' when ready."
    fi
}

if [[ "$PIPE_ENTRY" == 1 || "${BASH_SOURCE[0]:-}" == "$0" ]]; then
    case "${1:-}" in
        release)
            shift
            release_version "$@"
            ;;
        *)
            install_main "$@"
            ;;
    esac
fi
}
