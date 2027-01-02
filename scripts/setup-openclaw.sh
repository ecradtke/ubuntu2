#!/usr/bin/env bash
# ==============================================================================
# Let OpenClaw on another computer in your home use this server's chat model.
#
# Usage: ./scripts/setup-openclaw.sh [--subnet 192.168.4.0/24] [--new-key] [--show] [--remove]
#   (no flags)   create an API key, allow your home network, restart the AI server, print the laptop's settings
#   --subnet     network (or single address, x.x.x.x/32) that may connect; default: the network this computer is on
#   --new-key    replace the API key (the old one stops working)
#   --show       print the laptop's settings again, change nothing
#   --remove     delete the key and close the port (for OpenClaw and VS Code)
#   --vscode     print the settings for VS Code instead (./scripts/setup-vscode.sh does this)
# Then choose who gets the GPU: ./scripts/k13ctl.sh mode openclaw | code | analysis
# The connection is plain http, so use it on your home network only. Never forward this port on your router.
# ==============================================================================
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/_lib.sh"
SUBNET=""; NEW_KEY=false; SHOW=false; REMOVE=false; VSCODE=false
while [[ $# -gt 0 ]]; do
  case "$1" in
    --subnet)  SUBNET="${2:?--subnet needs a network such as 192.168.4.0/24}"; shift 2 ;;
    --new-key) NEW_KEY=true; shift ;;
    --show)    SHOW=true; shift ;;
    --remove)  REMOVE=true; shift ;;
    --vscode)  VSCODE=true; shift ;;
    -h|--help) sed -n 3,13p "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'; exit 0 ;;
    *) die "Unknown option: $1" ;;
  esac
done
[[ $EUID -ne 0 ]] || die "Run this as your normal user, not root (it calls sudo when needed)."
[[ -f "$ENV_FILE" ]] || die "No .env yet: run ./scripts/install.sh first."
PORT="$(env_get OPENCLAW_PORT 8082)"
ufw_active() { command -v ufw >/dev/null && sudo ufw status 2>/dev/null | grep -q "Status: active"; }

if $REMOVE; then
  OLD="$(env_get OPENCLAW_ALLOW)"
  curl -fs --max-time 5 "http://127.0.0.1:$(env_get OV_PORT 11434)/api/mode" 2>/dev/null | grep -qE '"mode":"(openclaw|code)"' \
    && warn "OpenClaw or Code mode was on; the server returns to analysis mode."
  env_set OPENCLAW_API_KEY ""; env_set OPENCLAW_ALLOW ""
  if [[ -n "$OLD" ]] && ufw_active; then sudo ufw delete allow from "$OLD" to any port "$PORT" proto tcp >/dev/null || true; fi
  sudo systemctl restart k13-openvino.service
  ok "OpenClaw and VS Code access removed: the key is deleted and port $PORT is closed."
  exit 0
fi

KEY="$(env_get OPENCLAW_API_KEY)"
if $SHOW; then
  [[ -n "$KEY" ]] || die "Not set up yet: run ./scripts/setup-openclaw.sh"
else
  OLD="$(env_get OPENCLAW_ALLOW)"
  SUBNET="${SUBNET:-${OLD:-$(lan_subnet)}}"
  [[ -n "$SUBNET" ]] || die "Could not detect your network. Pass it yourself, for example: --subnet 192.168.4.0/24"
  python3 -c 'import ipaddress, sys; n = ipaddress.ip_network(sys.argv[1], strict=False); sys.exit(not (n.version == 4 and n.is_private))' "$SUBNET" 2>/dev/null \
    || die "--subnet must be a private network such as 192.168.4.0/24 (got: $SUBNET)"
  if [[ -z "$KEY" ]] || $NEW_KEY; then
    KEY="$(python3 -c 'import secrets; print("k13-" + secrets.token_urlsafe(32))')"
    env_set OPENCLAW_API_KEY "$KEY"; ok "Created an API key (OPENCLAW_API_KEY in .env)."
  fi
  env_set OPENCLAW_ALLOW "$SUBNET"; ok "Allowed network: $SUBNET"
  if ufw_active; then
    [[ -z "$OLD" || "$OLD" == "$SUBNET" ]] || sudo ufw delete allow from "$OLD" to any port "$PORT" proto tcp >/dev/null || true
    sudo ufw allow from "$SUBNET" to any port "$PORT" proto tcp >/dev/null; ok "Firewall: allowed port $PORT from $SUBNET"
  fi
  log "Restarting the AI server (chat is back in a minute)..."
  sudo systemctl restart k13-openvino.service
fi

IP="$(ip -4 route get 1.1.1.1 2>/dev/null | grep -oP 'src \K\S+' || true)"; IP="${IP:-SERVER-IP}"
if $VSCODE; then
  cat <<TXT

=== On the computer with VS Code ===
1. Install the extension "Kilo Code" (kilocode.Kilo-Code). Skip its sign-in: this setup needs no account.
2. Save this as ~/.config/kilo/kilo.jsonc (Windows: C:\\Users\\<you>\\.config\\kilo\\kilo.jsonc), then restart VS Code.
   If the file already exists, merge the settings instead of replacing it.
{
  "\$schema": "https://app.kilo.ai/config.json",
  "model": "k13/local-code",
  "small_model": "k13/local-code",
  "enabled_providers": ["k13"],
  "permission": { "edit": "ask", "bash": "ask" },
  "provider": {
    "k13": {
      "name": "K13",
      "npm": "@ai-sdk/openai-compatible",
      "options": { "baseURL": "http://$IP:$PORT/v1", "apiKey": "$KEY", "timeout": 1800000 },
      "models": {
        "local-code": {
          "name": "K13 Code",
          "tool_call": true,
          "limit": { "context": $(env_get CODE_CONTEXT 65536), "output": 8192 }
        }
      }
    }
  }
}
If VS Code runs on this server, use http://127.0.0.1:$PORT/v1 as baseURL.

The key is a password: keep that file out of git. Next, on this computer: ./scripts/k13ctl.sh mode code
TXT
  exit 0
fi
cat <<TXT

=== On the laptop: save this as k13.patch.json5 ===
{
  agents: { defaults: {
    model: { primary: "k13/local-llm" },
    experimental: { localModelLean: true },   // fewer built-in tools: shorter prompts, so faster answers
  } },
  models: {
    mode: "merge",
    providers: {
      k13: {
        baseUrl: "http://$IP:$PORT/v1",
        apiKey: "$KEY",
        api: "openai-completions",
        timeoutSeconds: 900,
        models: [{
          id: "local-llm", name: "K13 (llama.cpp)", reasoning: false, input: ["text"],
          cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
          contextWindow: $(env_get OPENCLAW_CONTEXT 65536), maxTokens: 8192,
        }],
      },
    },
  },
}
=== then run ===
openclaw config patch --file k13.patch.json5
openclaw models status

The key is a password: delete k13.patch.json5 afterwards. Next, on this computer: ./scripts/k13ctl.sh mode openclaw
TXT
