#!/usr/bin/env bash
# ==============================================================================
# Let a coding agent in VS Code use this server's model (Code mode), and print the VS Code settings.
#
# Usage: ./scripts/setup-vscode.sh [--subnet 192.168.4.0/24] [--new-key] [--show] [--remove]
# VS Code uses the same port and API key as OpenClaw. If those exist already, this only prints the settings.
# Then give VS Code the GPU: ./scripts/k13ctl.sh mode code   (back to summaries: mode analysis)
# ==============================================================================
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/_lib.sh"
case "${1:-}" in -h|--help) sed -n 3,8p "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'; exit 0 ;; esac
[[ $# -gt 0 || -z "$(env_get OPENCLAW_API_KEY)" ]] || set -- --show
exec "$BASE_DIR/scripts/setup-openclaw.sh" --vscode "$@"
