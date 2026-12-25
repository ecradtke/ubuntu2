#!/usr/bin/env bash
# Control the K13 services.
#   k13ctl.sh status
#   k13ctl.sh {start|stop|restart} {qdrant|openvino|web|rss|all}
#   k13ctl.sh logs {qdrant|openvino|web|rss|reports} [lines]
#   k13ctl.sh sync          run one RSS sync now and wait for it
#   k13ctl.sh timer {on|off}  turn the 5-minute RSS sync on or off
#   k13ctl.sh test          wait for the models, then embedding + chat smoke tests
#   k13ctl.sh mode [analysis|openclaw] [--force]  who gets the GPU: your summaries, or OpenClaw on your laptop
#   k13ctl.sh mem           memory per process (RAM + GPU buffers), leftover llama-servers, page cache
#   k13ctl.sh probe         chat answers at several prompt sizes (scripts/chat-probe.sh)
#   k13ctl.sh brief [args]  daily news brief (dry run unless --post)
#   k13ctl.sh reports [args]  nightly batch reports (reports/reports.json): --dry-run, --groups, --report ID, --date
#   k13ctl.sh backup {k13|postgres} [--keep N] [--dest DIR]
set -uo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/_lib.sh"
load_k13_env

unit_of() {
  case "$1" in
    qdrant) echo k13-qdrant.service ;; openvino) echo k13-openvino.service ;;
    web) echo k13-web.service ;; rss) echo k13-rss-sync.timer ;;
    *) die "unknown service '$1' (qdrant|openvino|web|rss|all)" ;;
  esac
}
ALL=(qdrant openvino web rss)

case "${1:-status}" in
  status)
    for s in "${ALL[@]}"; do
      u="$(unit_of "$s")"; printf '%-8s %-10s' "$s" "$(systemctl is-active "$u" 2>/dev/null)"
      printf ' (%s)\n' "$(systemctl is-enabled "$u" 2>/dev/null)"
      # why it failed (the timer itself never fails, its sync run does)
      [[ "$s" == rss ]] && u=k13-rss-sync.service
      if systemctl is-failed --quiet "$u" 2>/dev/null; then
        printf '         last run failed: %s   (more: ./scripts/k13ctl.sh logs %s)\n' \
          "$(journalctl -u "$u" -n 40 --no-pager -o cat 2>/dev/null | grep -iE 'error|failed|traceback|exception' | grep -v 'systemd\|k13-.*service' | tail -n 1 | cut -c1-200)" "$s"
      fi
    done
    if systemctl is-enabled --quiet k13-reports.timer 2>/dev/null; then
      printf '%-8s %-10s next %s\n' reports "$(systemctl is-active k13-reports.timer)" "$(systemctl show k13-reports.timer -p NextElapseUSecRealtime --value)"
    else
      echo "reports  not scheduled (./scripts/install-reports.sh)"
    fi
    echo
    echo "--- health ---"
    printf 'qdrant : '; curl -fs --max-time 3 "http://127.0.0.1:${QDRANT_PORT}/healthz" || echo "not responding"; echo
    printf 'openvino: '; curl -fs --max-time 20 "http://127.0.0.1:${OV_PORT}/healthz" | python3 -c 'import sys,json; d=json.load(sys.stdin); print(d["status"], "| chat:", d.get("llm_pipeline"), "on", d.get("llm_hardware"), d.get("current_model"), "ctx", d.get("llm_max_context"), "| embeddings: OpenVINO on", d.get("embed_hardware")); print("          mode:", (d.get("mode") or {}).get("mode")); sw=d.get("model_switch") or {}; print("          chat model", sw.get("state"), sw.get("error") or ""); e=d.get("embed_hardware"); e=="NPU" or print("[!] embeddings are not on the NPU (%s): %s" % (e, d.get("embed_error") or d.get("embed_fallback_reason") or "see ./scripts/k13ctl.sh logs openvino"))' 2>/dev/null || echo "not responding yet (starting or loading models: ./scripts/k13ctl.sh logs openvino)"
    ;;
  start|stop|restart)
    act="$1"; target="${2:-}"; [[ -n "$target" ]] || die "usage: $0 $act {qdrant|openvino|web|rss|all}"
    if [[ "$target" == all ]]; then for s in "${ALL[@]}"; do sudo systemctl "$act" "$(unit_of "$s")"; done
    else sudo systemctl "$act" "$(unit_of "$target")"; fi
    ;;
  logs)
    [[ -n "${2:-}" ]] || die "usage: $0 logs {qdrant|openvino|web|rss|reports}"
    case "$2" in rss) u=k13-rss-sync.service ;; reports) u=k13-reports.service ;; *) u="$(unit_of "$2")" || exit 1 ;; esac
    # follow live only in a terminal; piped (| tail, | grep) it prints the last lines and exits
    if [[ -t 1 ]]; then journalctl -fu "$u" -n "${3:-100}"; else journalctl -u "$u" -n "${3:-200}" --no-pager; fi
    ;;
  test)
    # waits for the models (first start downloads them), then one embedding + one chat answer
    python3 "$BASE_DIR/openvino/smoke_test.py" --url "http://127.0.0.1:${OV_PORT}" "${@:2}"
    ;;
  mode)
    shift; exec python3 "$BASE_DIR/openvino/mode_ctl.py" --url "http://127.0.0.1:${OV_PORT}" "$@"
    ;;
  mem)
    python3 "$BASE_DIR/openvino/mem_report.py" "$OV_PORT"
    ;;
  probe)
    shift; exec "$BASE_DIR/scripts/chat-probe.sh" "$@"
    ;;
  sync)
    # a oneshot unit: "start" waits until the run ends, and a run already in progress is joined, not doubled
    sudo systemctl start k13-rss-sync.service; rc=$?
    journalctl -u k13-rss-sync.service -n 15 --no-pager -o cat
    exit "$rc"
    ;;
  timer)
    case "${2:-}" in
      on)  sudo systemctl enable --now k13-rss-sync.timer ;;
      off) sudo systemctl disable --now k13-rss-sync.timer ;;
      *) die "usage: $0 timer {on|off}" ;;
    esac
    ;;
  brief)   shift; exec "$BASE_DIR/scripts/run-brief.sh" "$@" ;;
  reports) shift; exec "$BASE_DIR/scripts/run-reports.sh" "$@" ;;
  backup)
    case "${2:-}" in k13|postgres) exec "$BASE_DIR/scripts/backup_$2.sh" "${@:3}" ;; *) die "usage: $0 backup {k13|postgres} [--keep N] [--dest DIR]" ;; esac
    ;;
  *) sed -n 2,14p "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'; exit 1 ;;
esac
