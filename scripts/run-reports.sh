#!/usr/bin/env bash
# systemd ExecStart for k13-reports: the nightly batch reports in reports/reports.json. run_reports.py reads .env itself.
#   Usage: scripts/run-reports.sh [run_reports.py args]
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/_lib.sh"
load_k13_env
PY="$BASE_DIR/.venv/bin/python"
[[ -x "$PY" ]] || die "Project venv missing (run scripts/install.sh)"
export PYTHONUNBUFFERED=1 PYTHONUTF8=1
exec "$PY" "$BASE_DIR/reports/run_reports.py" "$@"
