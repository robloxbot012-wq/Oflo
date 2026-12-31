#!/usr/bin/env bash
# Offload (Oflo) Cross-OS Container & Native Training Launcher (Linux & macOS)
#
# Features:
#   - Auto-detects hardware vendor: cuda | rocm | mps | cpu (macOS arm64 runs native MPS).
#   - Ranks physical NICs: direct_ethernet > lan_ethernet > wifi (strips virtual/VPN/docker NICs).
#   - Uses --network host by default on Linux (for zero-overhead & gated NCCL/RCCL), with
#     --bridge-nat override for fixed published NAT ports (29500/29510/29520).
#   - Passes cluster tokens strictly via chmod-600 --env-file (never raw CLI argv).
#   - Forwards --host-pid $$ and guarantees cleanup + --oflo-bridge restore via trap EXIT.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CLUSTER_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
OS_NAME="$(uname -s)"
ARCH_NAME="$(uname -m)"

DEFAULT_CONTROL_PORT=29500
DEFAULT_TENSOR_PORT=29510
DEFAULT_TELEMETRY_PORT=29520

SUBCOMMAND=""
BACKEND="auto"
IMAGE_OVERRIDE=""
BRIDGE_NAT=0
NATIVE_MODE=0
OFLO_BRIDGE=0
SETUP_FIREWALL=0
LIST_NICS=0
DRY_RUN=0

TOKEN_FILE=""
ADVERTISE_IP=""
EXPECTED_NODES=2
PARALLELISM="auto"
CONTROL_PORT="${DEFAULT_CONTROL_PORT}"
TENSOR_PORT="${DEFAULT_TENSOR_PORT}"
TELEMETRY_PORT="${DEFAULT_TELEMETRY_PORT}"

OFLO_STATE_DIR="${OFLO_TRAINING_DIR:-${HOME}/oflo/training}/state"
OFLO_CONTROL_URL="${OFLO_CONTROL_URL:-http://127.0.0.1:11435}"
OFLO_WORKER_URL="${OFLO_WORKER_URL:-http://127.0.0.1:11438}"
OFLO_OLLAMA_URL="${OFLO_OLLAMA_URL:-http://127.0.0.1:11434}"
HF_CACHE_DIR="${HF_HOME:-${HOME}/.cache/huggingface}"
OUTPUT_DIR="${PWD}/oflo-train-output"
DATA_DIR=""

TEMP_ENV_FILE=""
OFLO_DRAINED=0
UNLOADED_OLLAMA_MODELS=()
FORWARD_ARGS=()

usage() {
    cat <<'EOF'
Offload (Oflo) Containerized Training Launcher (Linux & macOS)

Usage:
  ./scripts/oflo-train.sh <subcommand> [launcher options] [oflo-train options]

Subcommands:
  up                Launch Coordinator node (29500/29510/29520)
  join              Launch Worker node (outbound-only on N=2 or weighted_diloco)
  status            Query Coordinator :29520 telemetry status
  stop              Request graceful stop on Coordinator :29520
  export            Export PEFT / merged BF16 / GGUF / Ollama model
  doctor            Inspect hardware backend, ranked physical NICs, and firewall
  verify-cluster    Run preflight verification across nodes

Launcher Options:
  --backend <auto|cuda|rocm|mps|cpu>   Hardware backend (default: auto)
  --image <repo:tag>                   Override Docker image tag
  --bridge-nat                         Use Docker bridge NAT + fixed published ports on Linux
                                       (Linux defaults to --network host)
  --native                             Force native Python execution (automatic for macOS mps)
  --oflo-bridge                        Drain Oflo/Ollama pre-run, mount state, restore on EXIT
  --setup-firewall                     Allow TCP 29500/29510/29520 on ufw/firewalld (Linux)
  --list-nics                          List ranked physical NICs and exit
  --token-file <path>                  Read cluster token from file (never raw argv)
  --advertise-ip <ip>                  Override auto-selected physical LAN IPv4 address
  --expected-nodes <int>               Expected cluster size (default: 2)
  --parallelism <mode>                 auto|solo|pipeline_1f1b|weighted_diloco
  --control-port <int>                 Control plane port (default: 29500)
  --tensor-port <int>                  Binary tensor plane port (default: 29510)
  --telemetry-port <int>               Telemetry HTTP/SSE port (default: 29520)
  --oflo-state-dir <dir>               Host Oflo state dir (default: ~/oflo/training/state)
  --oflo-control-url <url>             Oflo LAN server URL (default: http://127.0.0.1:11435)
  --oflo-ollama-url <url>              Ollama API URL (default: http://127.0.0.1:11434)
  --hf-cache <dir>                     Host HuggingFace cache directory
  --output-dir <dir>                   Host output/checkpoints directory
  --data-dir <dir>                     Host dataset directory mounted read-only at /data
  --dry-run                            Print resolved command without executing
  --help                               Show this help text
EOF
}

is_virtual_iface() {
    local iface="$1"
    case "${iface}" in
        lo|lo0|docker*|br-*|veth*|virbr*|cni*|flannel*|cali*|tailscale*|zt*|wg*|tun*|tap*|utun*|awdl*|llw*|bridge*|gif*|stf*|anpi*|vmnet*|vboxnet*|wsl*|hyperv*|vEthernet*)
            return 0
            ;;
        *)
            return 1
            ;;
    esac
}

is_private_or_link_local_ipv4() {
    local ip="$1"
    case "${ip}" in
        10.*|192.168.*|169.254.*)
            return 0
            ;;
        172.*)
            local second="${ip#172.}"
            second="${second%%.*}"
            if [[ "${second}" =~ ^[0-9]+$ ]] && [ "${second}" -ge 16 ] && [ "${second}" -le 31 ]; then
                return 0
            fi
            return 1
            ;;
        *)
            return 1
            ;;
    esac
}

detect_backend() {
    if [ "${BACKEND}" != "auto" ]; then
        printf '%s\n' "${BACKEND}"
        return 0
    fi

    if [ "${OS_NAME}" = "Darwin" ]; then
        if [ "${ARCH_NAME}" = "arm64" ]; then
            printf 'mps\n'
        else
            printf 'cpu\n'
        fi
        return 0
    fi

    if command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi -L >/dev/null 2>&1; then
        printf 'cuda\n'
        return 0
    fi

    if [ -e /dev/kfd ] && (command -v rocminfo >/dev/null 2>&1 || command -v rocm-smi >/dev/null 2>&1 || ls /dev/dri/renderD* >/dev/null 2>&1); then
        printf 'rocm\n'
        return 0
    fi

    printf 'cpu\n'
}

# Emits ranked lines: "<rank> <speed_pad> <link_class> <ip> <iface> <speed_mbps>"
discover_ranked_nics() {
    local rows=()

    if [ "${OS_NAME}" = "Linux" ] && command -v ip >/dev/null 2>&1; then
        while read -r _ iface _ cidr _; do
            local ip="${cidr%%/*}"
            if is_virtual_iface "${iface}"; then
                continue
            fi
            if ! is_private_or_link_local_ipv4 "${ip}"; then
                continue
            fi

            local is_wifi=0
            if [ -d "/sys/class/net/${iface}/wireless" ] || [[ "${iface}" == wl* ]]; then
                is_wifi=1
            fi

            local speed_mbps=0
            if [ -r "/sys/class/net/${iface}/speed" ]; then
                local raw_speed
                raw_speed="$(cat "/sys/class/net/${iface}/speed" 2>/dev/null || echo 0)"
                if [[ "${raw_speed}" =~ ^[0-9]+$ ]] && [ "${raw_speed}" -gt 0 ]; then
                    speed_mbps="${raw_speed}"
                fi
            fi

            local has_gw=0
            if ip -4 route show default dev "${iface}" 2>/dev/null | grep -q '^default'; then
                has_gw=1
            fi

            local rank=2
            local link_class="lan_ethernet"
            if [ "${is_wifi}" -eq 1 ]; then
                rank=3
                link_class="wifi"
            else
                if [[ "${ip}" == 169.254.* ]] || [[ "${ip}" == 192.168.137.* ]] || [ "${has_gw}" -eq 0 ]; then
                    rank=1
                    link_class="direct_ethernet"
                fi
            fi

            local inv_speed=$((999999 - speed_mbps))
            rows+=("$(printf '%d %06d %s %s %s %d' "${rank}" "${inv_speed}" "${link_class}" "${ip}" "${iface}" "${speed_mbps}")")
        done < <(ip -o -4 addr show up scope global 2>/dev/null; ip -o -4 addr show up scope link 2>/dev/null)
    elif [ "${OS_NAME}" = "Darwin" ]; then
        local default_iface=""
        default_iface="$(route -n get default 2>/dev/null | awk '/interface:/{print $2; exit}' || true)"

        local cur_port=""
        while IFS= read -r line; do
            case "${line}" in
                "Hardware Port:"*)
                    cur_port="${line#Hardware Port: }"
                    ;;
                "Device:"*)
                    local dev="${line#Device: }"
                    if is_virtual_iface "${dev}"; then
                        continue
                    fi
                    local ip
                    ip="$(ipconfig getifaddr "${dev}" 2>/dev/null || true)"
                    if [ -z "${ip}" ] || ! is_private_or_link_local_ipv4 "${ip}"; then
                        continue
                    fi

                    local rank=2
                    local link_class="lan_ethernet"
                    local speed_mbps=1000
                    if [[ "${cur_port}" == *"Wi-Fi"* ]] || [[ "${cur_port}" == *"AirPort"* ]]; then
                        rank=3
                        link_class="wifi"
                        speed_mbps=500
                    elif [[ "${ip}" == 169.254.* ]] || [[ "${ip}" == 192.168.137.* ]] || [ "${dev}" != "${default_iface}" ]; then
                        rank=1
                        link_class="direct_ethernet"
                        speed_mbps=2500
                    fi

                    local inv_speed=$((999999 - speed_mbps))
                    rows+=("$(printf '%d %06d %s %s %s %d' "${rank}" "${inv_speed}" "${link_class}" "${ip}" "${dev}" "${speed_mbps}")")
                    ;;
            esac
        done < <(networksetup -listallhardwareports 2>/dev/null || true)
    fi

    if [ "${#rows[@]}" -gt 0 ]; then
        printf '%s\n' "${rows[@]}" | sort -k1,1n -k2,2n -k4,4 | uniq
    fi
}

setup_linux_firewall() {
    if [ "${OS_NAME}" != "Linux" ]; then
        echo "[oflo-train] --setup-firewall is only applicable on Linux (ufw/firewalld); macOS uses Application Firewall prompts."
        return 0
    fi
    local ports=("${CONTROL_PORT}" "${TENSOR_PORT}" "${TELEMETRY_PORT}")
    if command -v ufw >/dev/null 2>&1; then
        for p in "${ports[@]}"; do
            ufw allow proto tcp from 10.0.0.0/8 to any port "${p}" comment "oflo-train"
            ufw allow proto tcp from 172.16.0.0/12 to any port "${p}" comment "oflo-train"
            ufw allow proto tcp from 192.168.0.0/16 to any port "${p}" comment "oflo-train"
            ufw allow proto tcp from 169.254.0.0/16 to any port "${p}" comment "oflo-train"
        done
        echo "[oflo-train] Configured ufw private/link-local TCP rules for ports ${ports[*]}"
    elif command -v firewall-cmd >/dev/null 2>&1; then
        for p in "${ports[@]}"; do
            firewall-cmd --permanent --add-port="${p}/tcp"
        done
        firewall-cmd --reload
        echo "[oflo-train] Configured firewalld TCP rules for ports ${ports[*]}"
    else
        echo "[oflo-train] Neither ufw nor firewalld detected; ensure TCP ${ports[*]} are allowed on private LAN interfaces."
    fi
}

read_token_file() {
    local file_path="$1"
    local line=""
    local val=""
    while IFS= read -r line || [ -n "${line}" ]; do
        # Strip trailing CR and leading/trailing whitespace.
        line="${line%$'\r'}"
        line="${line#"${line%%[![:space:]]*}"}"
        line="${line%"${line##*[![:space:]]}"}"
        [ -z "${line}" ] && continue
        case "${line}" in
            \#*) continue ;;
        esac
        # Strip optional leading "export ".
        line="${line#export }"
        line="${line#"${line%%[![:space:]]*}"}"
        case "${line}" in
            OFLO_CLUSTER_TOKEN=*|OFLO_TRAIN_TOKEN=*)
                val="${line#*=}"
                ;;
            *)
                val="${line}"
                ;;
        esac
        val="${val#"${val%%[![:space:]]*}"}"
        val="${val%"${val##*[![:space:]]}"}"
        # Strip matching single or double quotes.
        if [ "${#val}" -ge 2 ]; then
            if [ "${val#\"}" != "${val}" ] && [ "${val%\"}" != "${val}" ]; then
                val="${val#\"}"
                val="${val%\"}"
            elif [ "${val#\'}" != "${val}" ] && [ "${val%\'}" != "${val}" ]; then
                val="${val#\'}"
                val="${val%\'}"
            fi
        fi
        if [ -n "${val}" ]; then
            printf '%s' "${val}"
            return 0
        fi
    done < "${file_path}"
    return 1
}

generate_token() {
    if command -v openssl >/dev/null 2>&1; then
        openssl rand -hex 32
    elif command -v python3 >/dev/null 2>&1; then
        python3 -c 'import secrets; print(secrets.token_hex(32))'
    else
        od -An -tx1 -N32 /dev/urandom | tr -d ' \n'
        printf '\n'
    fi
}

oflo_bridge_drain() {
    if ! command -v curl >/dev/null 2>&1; then
        return 0
    fi
    local base_ctrl="${OFLO_CONTROL_URL%/}"
    local base_worker="${OFLO_WORKER_URL%/}"
    local base_ollama="${OFLO_OLLAMA_URL%/}"

    if curl -fsS --max-time 4 -X POST -H "Content-Type: application/json" \
        -d '{"reason":"oflo-train-container"}' \
        "${base_worker}/oflo/cluster/worker/drain-inference" >/dev/null 2>&1 \
        || curl -fsS --max-time 4 -X POST -H "Content-Type: application/json" \
        -d '{"reason":"oflo-train-container"}' \
        "${base_ctrl}/oflo/cluster/worker/drain-inference" >/dev/null 2>&1 \
        || curl -fsS --max-time 4 -X POST -H "Content-Type: application/json" \
        -d '{"reason":"oflo-train-container"}' \
        "${base_ctrl}/oflo/cluster/inference/drain" >/dev/null 2>&1 \
        || curl -fsS --max-time 4 -X POST -H "Content-Type: application/json" \
        -d '{"reason":"oflo-train-container"}' \
        "${base_ctrl}/oflo/inference/drain" >/dev/null 2>&1; then
        OFLO_DRAINED=1
        echo "[oflo-train] Drained Oflo inference"
    fi

    local ps_json=""
    ps_json="$(curl -fsS --max-time 3 "${base_ollama}/api/ps" 2>/dev/null || true)"
    if [ -n "${ps_json}" ] && command -v python3 >/dev/null 2>&1; then
        while IFS= read -r model_name; do
            [ -z "${model_name}" ] && continue
            echo "[oflo-train] Unloading Ollama model '${model_name}' to free VRAM..."
            if curl -fsS --max-time 10 -X POST -H "Content-Type: application/json" \
                -d "{\"model\":\"${model_name}\",\"keep_alive\":0}" \
                "${base_ollama}/api/generate" >/dev/null 2>&1; then
                UNLOADED_OLLAMA_MODELS+=("${model_name}")
            fi
        done < <(printf '%s' "${ps_json}" | python3 -c 'import json,sys; d=json.load(sys.stdin); print("\n".join(m.get("name","") for m in d.get("models",[]) if m.get("name")))' 2>/dev/null || true)
    fi

    if [ "${OFLO_DRAINED}" -eq 1 ] || [ "${#UNLOADED_OLLAMA_MODELS[@]}" -gt 0 ]; then
        sleep 1
    fi
}

oflo_bridge_restore() {
    if ! command -v curl >/dev/null 2>&1; then
        return 0
    fi
    local base_ctrl="${OFLO_CONTROL_URL%/}"
    local base_worker="${OFLO_WORKER_URL%/}"
    local base_ollama="${OFLO_OLLAMA_URL%/}"

    if [ "${OFLO_DRAINED}" -eq 1 ]; then
        if curl -fsS --max-time 4 -X POST -H "Content-Type: application/json" \
            -d '{"reason":"oflo-train-finished"}' \
            "${base_worker}/oflo/cluster/worker/restore-inference" >/dev/null 2>&1 \
            || curl -fsS --max-time 4 -X POST -H "Content-Type: application/json" \
            -d '{"reason":"oflo-train-finished"}' \
            "${base_ctrl}/oflo/cluster/worker/restore-inference" >/dev/null 2>&1 \
            || curl -fsS --max-time 4 -X POST -H "Content-Type: application/json" \
            -d '{"reason":"oflo-train-finished"}' \
            "${base_ctrl}/oflo/cluster/inference/resume" >/dev/null 2>&1 \
            || curl -fsS --max-time 4 -X POST -H "Content-Type: application/json" \
            -d '{"reason":"oflo-train-finished"}' \
            "${base_ctrl}/oflo/inference/resume" >/dev/null 2>&1; then
            echo "[oflo-train] Restored Oflo inference"
        fi
    fi

    if [ "${#UNLOADED_OLLAMA_MODELS[@]}" -gt 0 ]; then
        for model_name in "${UNLOADED_OLLAMA_MODELS[@]}"; do
            echo "[oflo-train] Restoring Ollama model '${model_name}'..."
            curl -fsS --max-time 15 -X POST -H "Content-Type: application/json" \
                -d "{\"model\":\"${model_name}\",\"keep_alive\":\"5m\"}" \
                "${base_ollama}/api/generate" >/dev/null 2>&1 || true
        done
    fi
}

cleanup() {
    if [ -n "${TEMP_ENV_FILE}" ] && [ -f "${TEMP_ENV_FILE}" ]; then
        dd if=/dev/zero of="${TEMP_ENV_FILE}" bs=128 count=1 2>/dev/null || true
        rm -f "${TEMP_ENV_FILE}" || true
    fi
    if [ "${OFLO_BRIDGE}" -eq 1 ] && [ "${DRY_RUN}" -eq 0 ]; then
        oflo_bridge_restore || true
    fi
}
trap cleanup EXIT INT TERM

# ---------------------------------------------------------------------------
# Parse CLI Arguments
# ---------------------------------------------------------------------------
while [ "$#" -gt 0 ]; do
    case "$1" in
        -h|--help)
            usage
            exit 0
            ;;
        --token)
            echo "SECURITY ERROR: Never pass raw cluster tokens via --token on argv. Use --token-file <path> or OFLO_CLUSTER_TOKEN." >&2
            exit 2
            ;;
        --backend)
            BACKEND="$2"; shift 2
            ;;
        --image)
            IMAGE_OVERRIDE="$2"; shift 2
            ;;
        --bridge-nat)
            BRIDGE_NAT=1; shift
            ;;
        --native)
            NATIVE_MODE=1; shift
            ;;
        --oflo-bridge)
            OFLO_BRIDGE=1; shift
            ;;
        --setup-firewall)
            SETUP_FIREWALL=1; shift
            ;;
        --list-nics)
            LIST_NICS=1; shift
            ;;
        --dry-run)
            DRY_RUN=1; shift
            ;;
        --token-file)
            TOKEN_FILE="$2"; shift 2
            ;;
        --advertise-ip)
            ADVERTISE_IP="$2"; shift 2
            ;;
        --expected-nodes)
            EXPECTED_NODES="$2"; shift 2
            ;;
        --parallelism)
            PARALLELISM="$2"; shift 2
            ;;
        --control-port)
            CONTROL_PORT="$2"; shift 2
            ;;
        --tensor-port)
            TENSOR_PORT="$2"; shift 2
            ;;
        --telemetry-port)
            TELEMETRY_PORT="$2"; shift 2
            ;;
        --oflo-state-dir)
            OFLO_STATE_DIR="$2"; shift 2
            ;;
        --oflo-control-url)
            OFLO_CONTROL_URL="$2"; shift 2
            ;;
        --oflo-ollama-url)
            OFLO_OLLAMA_URL="$2"; shift 2
            ;;
        --hf-cache)
            HF_CACHE_DIR="$2"; shift 2
            ;;
        --output-dir)
            OUTPUT_DIR="$2"; shift 2
            ;;
        --data-dir)
            DATA_DIR="$2"; shift 2
            ;;
        *)
            if [ -z "${SUBCOMMAND}" ] && [[ "$1" != -* ]]; then
                SUBCOMMAND="$1"
            else
                FORWARD_ARGS+=("$1")
            fi
            shift
            ;;
    esac
done

if [ "${SETUP_FIREWALL}" -eq 1 ]; then
    setup_linux_firewall
    if [ -z "${SUBCOMMAND}" ]; then
        exit 0
    fi
fi

RANKED_NICS=()
while IFS= read -r row; do
    [ -n "${row}" ] && RANKED_NICS+=("${row}")
done < <(discover_ranked_nics)

if [ "${LIST_NICS}" -eq 1 ]; then
    if [ "${#RANKED_NICS[@]}" -eq 0 ]; then
        echo "[oflo-train] No physical private/link-local IPv4 NICs detected."
    else
        printf '%-4s %-16s %-16s %-10s %s\n' "RANK" "LINK_CLASS" "IP" "SPEED" "IFACE"
        for row in "${RANKED_NICS[@]}"; do
            read -r r _ lclass ip iface spd <<< "${row}"
            printf '%-4s %-16s %-16s %6s Mbps %s\n' "${r}" "${lclass}" "${ip}" "${spd}" "${iface}"
        done
    fi
    exit 0
fi

if [ -z "${SUBCOMMAND}" ]; then
    usage
    exit 0
fi

RESOLVED_BACKEND="$(detect_backend)"
if [ "${RESOLVED_BACKEND}" = "mps" ]; then
    # Docker Desktop on macOS cannot passthrough Apple Metal MPS; run native package directly.
    NATIVE_MODE=1
fi
RESOLVED_IMAGE="${IMAGE_OVERRIDE:-oflo-train:${RESOLVED_BACKEND}}"

SELECTED_NIC_INFO=""
if [ -z "${ADVERTISE_IP}" ]; then
    if [ "${#RANKED_NICS[@]}" -gt 0 ]; then
        read -r _ _ sel_class sel_ip sel_iface sel_spd <<< "${RANKED_NICS[0]}"
        ADVERTISE_IP="${sel_ip}"
        SELECTED_NIC_INFO="${sel_iface} (${sel_class}, ${sel_spd} Mbps) -> ${sel_ip}"
    else
        ADVERTISE_IP="127.0.0.1"
    fi
fi

if [ "${SUBCOMMAND}" = "doctor" ]; then
    echo "[oflo-train] OS=${OS_NAME}/${ARCH_NAME} Backend=${RESOLVED_BACKEND} Mode=$([ "${NATIVE_MODE}" -eq 1 ] && echo native || echo docker) Image=${RESOLVED_IMAGE}"
    echo "[oflo-train] Ranked Physical NICs (direct_ethernet > lan_ethernet > wifi):"
    if [ "${#RANKED_NICS[@]}" -eq 0 ]; then
        echo "  (none detected)"
    else
        for row in "${RANKED_NICS[@]}"; do
            read -r r _ lclass ip iface spd <<< "${row}"
            printf '  [%s] %-16s %-16s %5s Mbps  %s\n' "${r}" "${lclass}" "${ip}" "${spd}" "${iface}"
        done
    fi
fi

# Resolve cluster auth token strictly via file or environment (never CLI argv).
CLUSTER_TOKEN=""
if [ "${SUBCOMMAND}" = "up" ] || [ "${SUBCOMMAND}" = "join" ] || [ "${SUBCOMMAND}" = "stop" ] || [ "${SUBCOMMAND}" = "verify-cluster" ]; then
    if [ -n "${TOKEN_FILE}" ]; then
        if [ ! -f "${TOKEN_FILE}" ]; then
            echo "ERROR: Token file not found: ${TOKEN_FILE}" >&2
            exit 1
        fi
        if ! CLUSTER_TOKEN="$(read_token_file "${TOKEN_FILE}")" || [ -z "${CLUSTER_TOKEN}" ]; then
            echo "ERROR: Token file is empty or contains no valid token: ${TOKEN_FILE}" >&2
            exit 1
        fi
    elif [ -n "${OFLO_CLUSTER_TOKEN:-}" ]; then
        CLUSTER_TOKEN="$(printf '%s' "${OFLO_CLUSTER_TOKEN}" | tr -d '\r\n')"
    elif [ "${SUBCOMMAND}" = "up" ]; then
        CLUSTER_TOKEN="$(generate_token)"
        if [ "${DRY_RUN}" -eq 0 ]; then
            mkdir -p "${OUTPUT_DIR}"
            umask 077
            printf '%s\n' "${CLUSTER_TOKEN}" > "${OUTPUT_DIR}/cluster.token"
            chmod 600 "${OUTPUT_DIR}/cluster.token"
        fi
        echo "[oflo-train] Generated 256-bit cluster token at ${OUTPUT_DIR}/cluster.token (pass --token-file to Workers)"
    else
        echo "ERROR: Cluster token required for '${SUBCOMMAND}'. Supply --token-file <path> or OFLO_CLUSTER_TOKEN." >&2
        exit 1
    fi
fi

if [ "${DRY_RUN}" -eq 0 ]; then
    mkdir -p "${HF_CACHE_DIR}" "${OUTPUT_DIR}"
    if [ "${OFLO_BRIDGE}" -eq 1 ]; then
        mkdir -p "${OFLO_STATE_DIR}"
    fi
fi

if [ "${OFLO_BRIDGE}" -eq 1 ] && [ "${DRY_RUN}" -eq 0 ]; then
    if [ "${SUBCOMMAND}" = "up" ] || [ "${SUBCOMMAND}" = "join" ]; then
        oflo_bridge_drain
    fi
fi

INNER_ARGS=("${SUBCOMMAND}")
if [ "${SUBCOMMAND}" = "up" ]; then
    INNER_ARGS+=(
        --bind-host 0.0.0.0
        --advertise-ip "${ADVERTISE_IP}"
        --control-port "${CONTROL_PORT}"
        --tensor-port "${TENSOR_PORT}"
        --telemetry-port "${TELEMETRY_PORT}"
        --expected-nodes "${EXPECTED_NODES}"
        --parallelism "${PARALLELISM}"
        --host-pid "$$"
        --output-dir "$([ "${NATIVE_MODE}" -eq 1 ] && printf '%s' "${OUTPUT_DIR}" || printf '/output')"
    )
    if [ "${OFLO_BRIDGE}" -eq 1 ]; then
        STATE_ARG="$( [ "${NATIVE_MODE}" -eq 1 ] && printf '%s' "${OFLO_STATE_DIR}" || printf '/state' )"
        INNER_ARGS+=(--oflo-state-dir "${STATE_ARG}")
        if [ -f "${OFLO_STATE_DIR}/training-inbox.jsonl" ]; then
            INBOX_ARG="$( [ "${NATIVE_MODE}" -eq 1 ] && printf '%s' "${OFLO_STATE_DIR}/training-inbox.jsonl" || printf '/state/training-inbox.jsonl' )"
            INNER_ARGS+=(--oflo-inbox "${INBOX_ARG}")
        fi
    fi
elif [ "${SUBCOMMAND}" = "join" ]; then
    INNER_ARGS+=(
        --advertise-ip "${ADVERTISE_IP}"
        --tensor-port "${TENSOR_PORT}"
        --host-pid "$$"
        --output-dir "$([ "${NATIVE_MODE}" -eq 1 ] && printf '%s' "${OUTPUT_DIR}" || printf '/output')"
    )
fi

if [ "${#FORWARD_ARGS[@]}" -gt 0 ]; then
    INNER_ARGS+=("${FORWARD_ARGS[@]}")
fi

if [ -n "${SELECTED_NIC_INFO}" ]; then
    echo "[oflo-train] Selected NIC: ${SELECTED_NIC_INFO}"
fi

# ---------------------------------------------------------------------------
# Native Execution Path (macOS Apple Silicon MPS or --native)
# ---------------------------------------------------------------------------
if [ "${NATIVE_MODE}" -eq 1 ]; then
    PY_BIN="python3"
    if [ -x "${CLUSTER_ROOT}/.venv/bin/python" ]; then
        PY_BIN="${CLUSTER_ROOT}/.venv/bin/python"
    fi
    if [ "${DRY_RUN}" -eq 1 ]; then
        echo "[dry-run] PYTHONPATH=${CLUSTER_ROOT}/src ${PY_BIN} -m oflo_train.cli ${INNER_ARGS[*]}"
        exit 0
    fi
    export PYTHONPATH="${CLUSTER_ROOT}/src${PYTHONPATH:+:${PYTHONPATH}}"
    if [ -n "${CLUSTER_TOKEN}" ]; then
        export OFLO_CLUSTER_TOKEN="${CLUSTER_TOKEN}"
    fi
    "${PY_BIN}" -m oflo_train.cli "${INNER_ARGS[@]}"
    exit $?
fi

# ---------------------------------------------------------------------------
# Docker Container Execution Path (Linux default --network host; --bridge-nat override)
# ---------------------------------------------------------------------------
if ! command -v docker >/dev/null 2>&1; then
    echo "ERROR: docker not found in PATH. Install Docker or re-run with --native." >&2
    exit 1
fi

DOCKER_ARGS=(
    run --rm
    --shm-size=4g
    --name "oflo-train-${SUBCOMMAND}-$$"
)

if [ "${RESOLVED_BACKEND}" = "cuda" ]; then
    DOCKER_ARGS+=(--gpus all)
elif [ "${RESOLVED_BACKEND}" = "rocm" ]; then
    DOCKER_ARGS+=(
        --device=/dev/kfd
        --device=/dev/dri
        --group-add video
        --security-opt seccomp=unconfined
    )
    if getent group render >/dev/null 2>&1; then
        DOCKER_ARGS+=(--group-add render)
    fi
fi

# Linux defaults to --network host unless --bridge-nat is requested; macOS Docker uses bridge NAT.
USE_BRIDGE_NAT="${BRIDGE_NAT}"
if [ "${OS_NAME}" = "Darwin" ]; then
    USE_BRIDGE_NAT=1
fi

if [ "${USE_BRIDGE_NAT}" -eq 0 ]; then
    DOCKER_ARGS+=(--network host --ipc host)
else
    if [ "${SUBCOMMAND}" = "up" ]; then
        DOCKER_ARGS+=(
            -p "${CONTROL_PORT}:29500"
            -p "${TENSOR_PORT}:29510"
            -p "${TELEMETRY_PORT}:29520"
        )
    elif [ "${SUBCOMMAND}" = "join" ]; then
        # Outbound-only Worker on N=2 and weighted_diloco clusters (zero published ports).
        if [ "${EXPECTED_NODES}" -ge 3 ] && [ "${PARALLELISM}" != "weighted_diloco" ]; then
            DOCKER_ARGS+=(-p "${TENSOR_PORT}:29510")
        fi
    fi
fi

if [ -n "${CLUSTER_TOKEN}" ]; then
    if [ "${DRY_RUN}" -eq 1 ]; then
        DOCKER_ARGS+=(--env-file "<chmod-600-temp-token-env-file>")
    else
        umask 077
        TEMP_ENV_FILE="$(mktemp "${TMPDIR:-/tmp}/oflo-train-token.XXXXXX")"
        chmod 600 "${TEMP_ENV_FILE}"
        printf 'OFLO_CLUSTER_TOKEN=%s\n' "${CLUSTER_TOKEN}" > "${TEMP_ENV_FILE}"
        DOCKER_ARGS+=(--env-file "${TEMP_ENV_FILE}")
    fi
fi

DOCKER_ARGS+=(
    -v "${HF_CACHE_DIR}:/cache/huggingface"
    -v "${OUTPUT_DIR}:/output"
)

if [ "${OFLO_BRIDGE}" -eq 1 ]; then
    DOCKER_ARGS+=(-v "${OFLO_STATE_DIR}:/state")
fi
if [ -n "${DATA_DIR}" ]; then
    DOCKER_ARGS+=(-v "${DATA_DIR}:/data:ro")
fi

DOCKER_ARGS+=("${RESOLVED_IMAGE}")
DOCKER_ARGS+=("${INNER_ARGS[@]}")

if [ "${DRY_RUN}" -eq 1 ]; then
    echo "[dry-run] docker ${DOCKER_ARGS[*]}"
    exit 0
fi

docker "${DOCKER_ARGS[@]}"
