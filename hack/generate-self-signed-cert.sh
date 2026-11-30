#!/usr/bin/env bash
# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# Ensures a self-signed TLS certificate exists for running Prism over HTTPS on
# a bare-metal box that only has an internal IP (no public DNS name, so a real
# Let's Encrypt certificate isn't an option). Browsers still treat HTTPS with
# a self-signed cert as a "secure context" (once the one-time warning is
# accepted), which is enough to unlock features like microphone access that
# require a secure context.
#
# Idempotent: if a cert already exists for the requested host, it's reused
# as-is (so hack/lens-local.sh and the installer can call this on every start
# without regenerating/rotating certs each time). Pass --force to regenerate.
#
# Usage:
#   ./hack/generate-self-signed-cert.sh [host_or_ip] [output_dir] [--force]
#
# Examples:
#   ./hack/generate-self-signed-cert.sh 10.0.5.23
#   ./hack/generate-self-signed-cert.sh prism.internal.example.com ./certs
#
# On success, prints two lines to stdout (and nothing else) so callers can
# eval them directly:
#   TLS_CERT_FILE=/abs/path/prism.crt
#   TLS_KEY_FILE=/abs/path/prism.key
set -euo pipefail

FORCE=0
POSITIONAL=()
for arg in "$@"; do
    case "$arg" in
        --force) FORCE=1 ;;
        *) POSITIONAL+=("$arg") ;;
    esac
done

detect_host_ip() {
    local ip=""
    if ip="$(hostname -I 2>/dev/null | awk '{print $1}')" && [[ -n "$ip" ]]; then
        printf '%s\n' "$ip"
        return 0
    fi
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
    if command -v hostname >/dev/null 2>&1; then
        ip="$(hostname -i 2>/dev/null | awk '{print $1}' || true)"
        if [[ -n "$ip" && "$ip" != "127.0.0.1" && "$ip" != "::1" ]]; then
            printf '%s\n' "$ip"
            return 0
        fi
    fi
    return 1
}

HOST="${POSITIONAL[0]:-$(detect_host_ip || true)}"
OUT_DIR="${POSITIONAL[1]:-./certs}"
DAYS="${TLS_CERT_DAYS:-825}"

if [[ -z "$HOST" ]]; then
    echo "Could not auto-detect this machine's IP. Pass it explicitly:" >&2
    echo "  $0 <host_or_ip> [output_dir]" >&2
    exit 1
fi

_ipv4_re='^[0-9]+\.[0-9]+\.[0-9]+\.[0-9]+$'
_ipv6_re='^[0-9A-Fa-f:]+$'
_dns_re='^[A-Za-z0-9*]([A-Za-z0-9.-]*[A-Za-z0-9])?$'
_san_re='^(DNS|IP):[A-Za-z0-9.*:-]+$'

if [[ "$HOST" =~ $_ipv4_re ]] || { [[ "$HOST" == *:* ]] && [[ "$HOST" =~ $_ipv6_re ]]; }; then
    HOST_SAN="IP:$HOST"
elif [[ "$HOST" =~ $_dns_re ]]; then
    HOST_SAN="DNS:$HOST"
else
    echo "Invalid host or IP for TLS certificate: '$HOST'" >&2
    exit 1
fi

VALIDATED_EXTRA_SANS=()
if [[ -n "${TLS_EXTRA_SANS:-}" ]]; then
    IFS=',' read -r -a _extra_sans <<< "$TLS_EXTRA_SANS"
    for entry in "${_extra_sans[@]}"; do
        entry="${entry#"${entry%%[![:space:]]*}"}"
        entry="${entry%"${entry##*[![:space:]]}"}"
        [[ -n "$entry" ]] || continue
        _val="${entry#*:}"
        if ! [[ "$entry" =~ $_san_re ]] || [[ "$_val" == -* ]]; then
            echo "Invalid TLS_EXTRA_SANS entry: '$entry' (expected DNS:<host> or IP:<addr>)" >&2
            exit 1
        fi
        VALIDATED_EXTRA_SANS+=("$entry")
    done
fi

mkdir -p "$OUT_DIR"
KEY_FILE="$OUT_DIR/prism.key"
CERT_FILE="$OUT_DIR/prism.crt"

cert_has_requested_sans() {
    local cert_text
    cert_text="$(openssl x509 -in "$CERT_FILE" -noout -text 2>/dev/null || true)"
    [[ -n "$cert_text" ]] || return 1
    printf '%s\n' "$cert_text" | grep -qF -- "$HOST" || return 1
    local entry val
    for entry in ${VALIDATED_EXTRA_SANS[@]+"${VALIDATED_EXTRA_SANS[@]}"}; do
        val="${entry#*:}"
        printf '%s\n' "$cert_text" | grep -qF -- "$val" || return 1
    done
    return 0
}

# Reuse an existing cert if it's already valid for this host and not expired,
# unless the caller explicitly asked to regenerate.
if [[ "$FORCE" != "1" && -s "$CERT_FILE" && -s "$KEY_FILE" ]] \
    && openssl x509 -in "$CERT_FILE" -noout -checkend 86400 >/dev/null 2>&1 \
    && cert_has_requested_sans; then
    echo "TLS_CERT_FILE=$(cd "$OUT_DIR" && pwd -P)/prism.crt"
    echo "TLS_KEY_FILE=$(cd "$OUT_DIR" && pwd -P)/prism.key"
    exit 0
fi

# Build the subjectAltName list. Modern browsers ignore the CN and require a
# matching SAN entry, so add the target as an IP SAN if it looks like one,
# otherwise as a DNS SAN; always include localhost/127.0.0.1 too so the same
# cert also works over an SSH port-forward.
SAN="${HOST_SAN},DNS:localhost,IP:127.0.0.1"

for entry in ${VALIDATED_EXTRA_SANS[@]+"${VALIDATED_EXTRA_SANS[@]}"}; do
    case ",$SAN," in
        *,"$entry",*) ;;
        *) SAN="$SAN,$entry" ;;
    esac
done

(
    umask 077
    openssl req -x509 -nodes -newkey rsa:2048 \
        -keyout "$KEY_FILE" \
        -out "$CERT_FILE" \
        -days "$DAYS" \
        -subj "/CN=$HOST" \
        -addext "subjectAltName=$SAN" >/dev/null 2>&1
)

chmod 600 "$KEY_FILE"
chmod 644 "$CERT_FILE"

echo "TLS_CERT_FILE=$(cd "$OUT_DIR" && pwd -P)/prism.crt"
echo "TLS_KEY_FILE=$(cd "$OUT_DIR" && pwd -P)/prism.key"
