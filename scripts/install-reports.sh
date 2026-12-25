#!/usr/bin/env bash
# ==============================================================================
# K13 AI Stack - schedule the nightly batch reports (reports/reports.json) with a systemd timer
#
# Usage:  ./scripts/install-reports.sh [--time HH:MM] [--remove]
#   --time HH:MM  Daily start time in REPORT_TZ from .env (default 00:00, so "yesterday" is the day that just ended)
#   --remove      Turn the nightly run off
#
# If the computer is off at that time, the reports run as soon as it is back. Reports are saved in
# K13_DATA_DIR/reports/<date>/ and in Firestore. Test first: ./scripts/k13ctl.sh reports --dry-run
# ==============================================================================
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/_lib.sh"
TIME="00:00"; REMOVE=false
while [[ $# -gt 0 ]]; do
  case "$1" in
    --time)   TIME="${2:?--time needs HH:MM}"; shift 2 ;;
    --remove) REMOVE=true; shift ;;
    -h|--help) sed -n 2,12p "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'; exit 0 ;;
    *) die "Unknown option: $1" ;;
  esac
done
[[ $EUID -ne 0 ]] || die "Run this as your normal user, not root (it calls sudo when needed)."
[[ "$TIME" =~ ^([01][0-9]|2[0-3]):[0-5][0-9]$ ]] || die "--time must be HH:MM (24h)"
DROPIN=/etc/systemd/system/k13-reports.timer.d

if $REMOVE; then
  sudo systemctl disable --now k13-reports.timer 2>/dev/null || true
  sudo rm -rf "$DROPIN"; sudo systemctl daemon-reload
  ok "Nightly reports turned off."
  exit 0
fi

PY="$BASE_DIR/.venv/bin/python"
[[ -x "$PY" ]] || die "Project venv missing: run ./scripts/install.sh first."
log "Installing the report packages into .venv (google-cloud-firestore, jinja2, pydantic)..."
"$PY" -m pip install -q -r "$BASE_DIR/web/requirements.txt"

"$BASE_DIR/scripts/install.sh" --units-only
if [[ "$TIME" == "00:00" ]]; then
  sudo rm -rf "$DROPIN"
else
  sudo mkdir -p "$DROPIN"
  # the empty OnCalendar= clears the 00:00 from the unit file
  printf '[Timer]\nOnCalendar=\nOnCalendar=*-*-* %s:00 %s\n' "$TIME" "$(report_tz)" | sudo tee "$DROPIN/time.conf" >/dev/null
fi
sudo systemctl daemon-reload
sudo systemctl enable k13-reports.timer >/dev/null 2>&1
sudo systemctl restart k13-reports.timer
ok "Nightly reports scheduled daily at $TIME ($(report_tz))."
systemctl list-timers k13-reports.timer --no-pager 2>/dev/null | head -n 2 || true
echo "Log: ./scripts/k13ctl.sh logs reports  |  Test now: ./scripts/k13ctl.sh reports --dry-run"

fs="$(env_get FIRESTORE_ENABLED on)"
if [[ "${fs,,}" != off && "$fs" != 0 && "${fs,,}" != false ]] \
   && [[ ! -f "${GOOGLE_APPLICATION_CREDENTIALS:-$HOME/.config/gcloud/application_default_credentials.json}" ]]; then
  warn "No Google credentials yet, so reports will only be saved locally. Fix: gcloud auth application-default login"
  warn "(install gcloud with: sudo snap install google-cloud-cli --classic; over SSH add --no-launch-browser)"
fi
