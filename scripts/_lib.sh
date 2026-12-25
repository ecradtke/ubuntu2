# shellcheck shell=bash
# Shared helpers, sourced by the other scripts:  source "$(dirname "$0")/_lib.sh"
# The .env file is PARSED, never sourced, so values with spaces or $ cannot run code.
_LIB_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BASE_DIR="${BASE_DIR:-$(dirname "$_LIB_DIR")}"
ENV_FILE="${ENV_FILE:-${BASE_DIR}/.env}"

env_get() {                 # env_get KEY [default]  -> value from the real environment, then .env, then default
  local v="${!1:-}"
  if [[ -z "$v" && -f "$ENV_FILE" ]]; then
    v="$(grep -E "^[[:space:]]*$1=" "$ENV_FILE" | tail -n1 | cut -d= -f2- || true)"
    v="${v%"${v##*[![:space:]]}"}"; v="${v#"${v%%[![:space:]]*}"}"       # trim whitespace
    v="${v%\"}"; v="${v#\"}"; v="${v%\'}"; v="${v#\'}"                    # strip quotes
    v="${v%$'\r'}"
  fi
  printf '%s' "${v:-${2:-}}"
}

# Load the variables the run-* wrappers need, with defaults, into the environment
load_k13_env() {
  K13_DATA_DIR="$(env_get K13_DATA_DIR /var/lib/k13)"
  OV_MODELS_DIR="$(env_get OV_MODELS_DIR "$K13_DATA_DIR/openvino")"
  OV_HOST="$(env_get OV_HOST 127.0.0.1)"; OV_PORT="$(env_get OV_PORT 11434)"
  QDRANT_PORT="$(env_get QDRANT_PORT 6333)"
  export K13_DATA_DIR OV_MODELS_DIR OV_HOST OV_PORT QDRANT_PORT
}

env_set() {                 # env_set KEY VALUE  -> replace or add the line in .env
  python3 - "$ENV_FILE" "$1" "$2" <<'PY'
import re, sys
path, key, value = sys.argv[1:]
with open(path, encoding="utf-8") as f:
    lines = f.read().splitlines()
hits = [i for i, l in enumerate(lines) if re.match(rf"\s*{re.escape(key)}=", l)]
if hits:
    lines[hits[-1]] = f"{key}={value}"      # env_get uses the last one
else:
    lines.append(f"{key}={value}")
with open(path, "w", encoding="utf-8") as f:   # same file, so its 600 permissions stay
    f.write("\n".join(lines) + "\n")
PY
}

# The home network this computer is on, e.g. 192.168.4.0/24 (empty if it cannot be found)
lan_subnet() {
  python3 - <<'PY' 2>/dev/null || true
import ipaddress, re, subprocess
dev = re.search(r"dev (\S+)", subprocess.check_output(["ip", "-4", "route", "get", "1.1.1.1"], text=True)).group(1)
line = subprocess.check_output(["ip", "-4", "-o", "addr", "show", "dev", dev], text=True)
print(ipaddress.ip_interface(re.search(r"inet (\S+)", line).group(1)).network)
PY
}

# Time zone of the nightly reports. Only a zone systemd knows is safe to put in the timer unit.
report_tz() {
  local tz; tz="$(env_get REPORT_TZ America/Chicago)"
  [[ "$tz" =~ ^[A-Za-z0-9_+/-]+$ && -f "/usr/share/zoneinfo/$tz" ]] || die "REPORT_TZ in .env is not a known time zone: $tz (list: timedatectl list-timezones)"
  printf '%s' "$tz"
}

log()  { printf '[*] %s\n' "$*"; }
ok()   { printf '[+] %s\n' "$*"; }
warn() { printf '[!] %s\n' "$*" >&2; }
die()  { printf '[!] ERROR: %s\n' "$*" >&2; exit 1; }
