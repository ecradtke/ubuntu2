"""Show or change the AI server's mode (k13ctl.sh mode). Only the standard library, so any python3 runs it."""
import argparse
import json
import sys
import time
import urllib.error
import urllib.request


def call(url, payload=None):
    """(HTTP status, JSON body). Raises OSError when the server does not answer."""
    data = None if payload is None else json.dumps(payload).encode()
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=20) as r:
            return r.status, json.load(r)
    except urllib.error.HTTPError as e:
        try:
            return e.code, json.load(e)
        except ValueError:
            return e.code, {}


def describe(m):
    oc = m["openclaw"]
    print(f"mode    : {m['mode']} ({m['state']})")
    print(f"model   : {m['model']}")
    door = f"port {oc['port']} open for {oc['allow'] or 'this computer only'}" if oc["listening"] else (
        "port not open: see ./scripts/k13ctl.sh logs openvino" if oc["configured"] else "not set up: ./scripts/setup-openclaw.sh or ./scripts/setup-vscode.sh")
    print(f"access  : {door}")
    if m["state"] == "error":
        print(f"[!] {m['error']}")


def main():
    ap = argparse.ArgumentParser(prog="k13ctl.sh mode")
    ap.add_argument("mode", nargs="?", choices=["analysis", "openclaw", "code"])
    ap.add_argument("--force", action="store_true", help="switch even if an answer is being written (it is cut off)")
    ap.add_argument("--url", default="http://127.0.0.1:11434")
    ap.add_argument("--wait", type=int, default=3600, help="seconds to wait (the first switch downloads the model)")
    a = ap.parse_args()
    api = a.url.rstrip("/") + "/api/mode"
    if a.mode:
        status, j = call(api, {"mode": a.mode, "force": a.force})
        if status != 200:
            print(f"[!] {j.get('message') or j.get('detail') or f'HTTP {status}'}"
                  + (" (--force)" if j.get("status") == "in_use" else ""))
            return 1
        print(f"[*] {j['message'].split(' Poll')[0]}")
        deadline = time.time() + a.wait
        while j["status"] == "loading":
            time.sleep(2)
            m = call(api)[1]
            if m["state"] != "loading":
                break
            if time.time() > deadline:
                print("[!] Still loading. Look at: ./scripts/k13ctl.sh logs openvino")
                return 1
    status, m = call(api)
    if status != 200:
        print("[!] The AI server is older than this script: ./scripts/k13ctl.sh restart openvino")
        return 1
    describe(m)
    return 0 if m["state"] != "error" and (not a.mode or m["mode"] == a.mode) else 1


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        sys.exit(130)
    except OSError as e:
        sys.exit(f"[!] The AI server does not answer ({e}). Start it: ./scripts/k13ctl.sh start openvino")
