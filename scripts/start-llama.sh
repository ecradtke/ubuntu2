#!/usr/bin/env bash
# ==============================================================================
# Stop all K13 services, free port 8080, and run llama-server with Qwen3 8B (Q4_K_M) for OpenClaw.
#
# Usage: ./scripts/start-llama.sh [--host 127.0.0.1] [--port 8080] [--context 16384] [--model REPO:QUANT] [--alias local-llm]
#   --host 0.0.0.0   let other computers on your network connect. The API has no password, so do this only on a
#                    network you trust.
# Runs in the foreground (Ctrl+C stops it). OpenAI-compatible API: http://127.0.0.1:<port>/v1, model "local-llm".
# Bring the K13 services back with: ./scripts/k13ctl.sh start all
# ==============================================================================
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/_lib.sh"
HOST=127.0.0.1; PORT=8080; CONTEXT=16384; MODEL="Qwen/Qwen3-8B-GGUF:Q4_K_M"; ALIAS=local-llm
while [[ $# -gt 0 ]]; do
  case "$1" in
    --host)    HOST="${2:?--host needs an address}"; shift 2 ;;
    --port)    PORT="${2:?--port needs a number}"; shift 2 ;;
    --context) CONTEXT="${2:?--context needs a number}"; shift 2 ;;
    --model)   MODEL="${2:?--model needs repo:quant}"; shift 2 ;;
    --alias)   ALIAS="${2:?--alias needs a name}"; shift 2 ;;
    -h|--help) sed -n 2,11p "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'; exit 0 ;;
    *) die "Unknown option: $1" ;;
  esac
done
[[ "$PORT" =~ ^[0-9]+$ && "$CONTEXT" =~ ^[0-9]+$ ]] || die "--port and --context must be numbers"
command -v ss >/dev/null || die "ss not found (sudo apt install iproute2)"

# 1. Find llama-server and the oneAPI environment that SYCL builds need, before stopping anything
BIN="$(env_get LLAMA_SERVER_BIN /opt/k13/llama.cpp/build/bin/llama-server)"
[[ -x "$BIN" ]] || die "llama-server not found at $BIN. Install it with ./scripts/install-llama.sh"
LSETUP="$(env_get LLAMA_SETUPVARS)"
if [[ -n "$LSETUP" ]]; then [[ -f "$LSETUP" ]] || die "LLAMA_SETUPVARS not found: $LSETUP"; set +u; source "$LSETUP" --force >/dev/null; set -u; fi

# 2. Stop every K13 service (the AI server and its llama-server child, the portal, the RSS timer)
log "Stopping all K13 services..."
"$BASE_DIR/scripts/k13ctl.sh" stop all || warn "k13ctl.sh stop all reported errors (continuing)"

# 3. Free the port: stop a leftover llama-server, but never some other program
listeners() { ss -Hltnp "sport = :$PORT" 2>/dev/null; }
for pid in $(listeners | grep -oP 'pid=\K[0-9]+' | sort -u); do
  name="$(cat "/proc/$pid/comm" 2>/dev/null || true)"
  [[ "$name" == llama-server ]] || die "Port $PORT is used by $name (pid $pid). Stop it, or pick another port with --port."
  log "Stopping the llama-server that holds port $PORT (pid $pid)"
  kill "$pid" 2>/dev/null || true
done
for _ in $(seq 1 20); do [[ -z "$(listeners)" ]] && break; sleep 0.5; done
[[ -z "$(listeners)" ]] || die "Port $PORT is still in use. Check: sudo ss -ltnp 'sport = :$PORT'"

# 4. Run it. The first run downloads the model (~5 GB).
HF="$(env_get HF_TOKEN)"; [[ -z "$HF" ]] || export HF_TOKEN="$HF"
SHOW="$HOST"
if [[ "$HOST" == 0.0.0.0 ]]; then
  SHOW="$(hostname -I 2>/dev/null | awk '{print $1}')"; SHOW="${SHOW:-127.0.0.1}"
  warn "Listening on every network interface, without a password. If ufw is on: sudo ufw allow from <your subnet> to any port $PORT proto tcp"
fi
ok "Starting $BIN with $MODEL"
echo "    API: http://$SHOW:$PORT/v1  model: $ALIAS   (Ctrl+C to stop)"
exec "$BIN" -hf "$MODEL" --host "$HOST" --port "$PORT" --jinja -c "$CONTEXT" -ngl 99 --alias "$ALIAS"
