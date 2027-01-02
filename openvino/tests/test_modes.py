"""Offline tests for analysis / OpenClaw / Code mode: the real AI server with a fake llama-server, no GPU, NPU or downloads.

    .venv-openvino/bin/python -m pip install pytest && .venv-openvino/bin/python -m pytest openvino/tests -q
"""
import json
import os
import socket
import subprocess
import sys
import time
from pathlib import Path

import pytest
import requests

HERE = Path(__file__).resolve().parent
KEY = "k13-test-key"
AUTH = {"Authorization": f"Bearer {KEY}"}


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class Server:
    def __init__(self, tmp: Path, **env):
        self.log = tmp / "llama.log"
        self.log.touch()
        self.mode_file = tmp / "ai_mode"
        for name in ("analysis.gguf", "agent.gguf", "coder.gguf", "other.gguf"):
            (tmp / name).write_bytes(b"GGUF")
        self.models = {n: str(tmp / f"{n}.gguf") for n in ("analysis", "agent", "coder", "other")}
        port, self.gw_port = free_port(), free_port()
        self.url, self.gw = f"http://127.0.0.1:{port}", f"http://127.0.0.1:{self.gw_port}"
        self.env = {**os.environ, "SERVER_PORT": str(port), "OPENCLAW_PORT": str(self.gw_port), "OPENCLAW_HOST": "0.0.0.0",
                    "LLAMA_PORT": str(free_port()), "LLAMA_SERVER_BIN": str(HERE / "fake_llama_server.py"),
                    "LLAMA_MODELS_DIR": str(tmp), "MODELS_DIR": str(tmp), "AI_MODE_FILE": str(self.mode_file),
                    "LLAMA_LOG_FILE": "", "FAKE_LLAMA_LOG": str(self.log), "HF_HUB_OFFLINE": "1",
                    "CHAT_MODEL": self.models["analysis"], "OPENCLAW_MODEL": self.models["agent"], "CODE_MODEL": self.models["coder"],
                    "OPENCLAW_API_KEY": KEY, "OPENCLAW_ALLOW": "", **env}
        self.start()

    def start(self):
        self.proc = subprocess.Popen([sys.executable, str(HERE.parent / "server.py")], env=self.env,
                                     stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        self.settle(60)

    def stop(self):
        self.proc.terminate()
        self.proc.wait(20)

    def settle(self, timeout=20):
        end = time.time() + timeout
        while time.time() < end:
            try:
                m = requests.get(f"{self.url}/api/mode", timeout=5).json()
                if m["state"] in ("ready", "error"):
                    return m
            except requests.ConnectionError:
                pass
            time.sleep(0.2)
        raise AssertionError("server did not settle")

    def switch(self, mode, **kw):
        return requests.post(f"{self.url}/api/mode", json={"mode": mode, **kw}, timeout=10)

    def ask(self, text="hello there", **kw):
        return requests.post(f"{self.url}/api/chat", json={"messages": [{"role": "user", "content": text}], **kw}, timeout=30)

    def agent(self, text="ping", headers=AUTH, model="x", **kw):
        return requests.post(f"{self.gw}/v1/chat/completions", headers=headers, timeout=30, **{k: kw.pop(k) for k in ("stream",) if k in kw},
                             json={"model": model, "messages": [{"role": "user", "content": text}], **kw.pop("body", {})})


def llama_pid(server):
    return subprocess.run(["pgrep", "-P", str(server.proc.pid), "-f", "fake_llama_server"], capture_output=True, text=True).stdout.strip()


@pytest.fixture
def server(tmp_path, request):
    s = Server(tmp_path, **getattr(request, "param", {}))
    yield s
    s.stop()


def test_modes_take_turns_and_survive_a_restart(server):
    assert server.ask().json()["message"]["content"] == "summary "
    r = server.agent()
    assert r.status_code == 503 and "analysis mode" in r.json()["error"]["message"]

    assert server.switch("openclaw").json()["status"] == "loading"
    m = server.settle()
    assert (m["mode"], m["model"], m["openclaw"]["listening"]) == ("openclaw", server.models["agent"], True)
    assert requests.get(f"{server.url}/healthz").json()["llm_max_context"] == 65536
    r = server.ask()
    assert r.status_code == 503 and r.headers["X-K13-Mode"] == "openclaw"
    assert server.agent().json()["choices"][0]["message"]["content"] == "pong"
    assert requests.post(f"{server.url}/api/switch-model", json={"model": server.models["other"]}).status_code == 409

    server.stop()
    server.start()
    assert server.settle()["mode"] == "openclaw"
    assert server.switch("analysis").status_code == 200
    m = server.settle()
    assert (m["mode"], m["model"]) == ("analysis", server.models["analysis"])
    assert server.ask().status_code == 200


def test_code_mode_serves_vs_code_only(server):
    assert server.switch("code").json()["model"] == server.models["coder"]
    m = server.settle()
    assert (m["mode"], m["model"], m["code"]["listening"]) == ("code", server.models["coder"], True)
    assert server.ask().headers["X-K13-Mode"] == "code"
    assert server.agent(model="local-code").status_code == 200
    assert json.loads(server.log.read_text().splitlines()[-1])["model"] == "local-code"
    r = server.agent(model="local-llm")
    assert r.status_code == 503 and "is in Code mode" in r.json()["error"]["message"]
    server.stop()
    server.start()
    assert server.settle()["mode"] == "code"
    server.switch("openclaw")
    assert server.settle()["model"] == server.models["agent"]
    assert server.agent(model="local-code").status_code == 503


@pytest.mark.parametrize("server", [{"OPENCLAW_MODEL": "", "CODE_MODEL": ""}], indirect=True)
def test_same_model_is_not_reloaded_between_openclaw_and_code(server):
    same = Path(server.env["LLAMA_MODELS_DIR"]) / "qwen3.5-9b-gguf"   # both default to this model
    same.mkdir()
    (same / "Qwen3.5-9B-Q4_K_M.gguf").write_bytes(b"GGUF")
    server.switch("openclaw")
    server.settle()
    pid = llama_pid(server)
    server.switch("code")
    assert server.settle()["mode"] == "code" and llama_pid(server) == pid
    assert server.agent(model="local-code").status_code == 200
    server.switch("analysis")
    server.settle()
    assert llama_pid(server) != pid


def test_answers_keep_non_ascii_characters(server):
    assert server.ask("accents").json()["message"]["content"] == "“Ångström” – 5 €"


def test_analysis_returns_to_the_model_picked_in_the_switcher(server):
    requests.post(f"{server.url}/api/switch-model", json={"model": server.models["other"]})
    assert server.settle()["model"] == server.models["other"]
    server.switch("openclaw")
    server.settle()
    server.switch("analysis")
    assert server.settle()["model"] == server.models["other"]


def test_key_and_request_rewriting(server):
    server.switch("openclaw")
    server.settle()
    for headers in ({}, {"Authorization": "Bearer wrong"}, {"Authorization": f"Basic {KEY}"}):
        assert server.agent(headers=headers).status_code == 401
        assert requests.get(f"{server.gw}/v1/models", headers=headers).status_code == 401
    assert requests.get(f"{server.gw}/v1/models", headers=AUTH).json()["data"][0]["id"] == "local-llm"
    assert requests.get(f"{server.gw}/v1/models", headers=AUTH).json()["data"][1]["id"] == "local-code"
    assert requests.get(f"{server.gw}/api/mode", headers=AUTH).status_code == 404   # nothing else is exposed

    tools = [{"type": "function", "function": {"name": "f", "parameters": {}}}]
    r = server.agent(stream=True, body={"stream": True, "tools": tools})
    assert "pong" in r.text and r.text.rstrip().endswith("data: [DONE]")
    sent = json.loads(server.log.read_text().splitlines()[-1])
    assert sent["tools"] == tools and sent["model"] == "local-llm"
    assert sent["chat_template_kwargs"] == {"enable_thinking": False}


def test_other_networks_are_refused(server):
    ip = subprocess.run(["hostname", "-I"], capture_output=True, text=True).stdout.split()
    if not ip:
        pytest.skip("no network address")
    r = requests.get(f"http://{ip[0]}:{server.gw_port}/v1/models", headers={**AUTH, "X-Forwarded-For": "127.0.0.1"})
    assert r.status_code == 403


@pytest.mark.parametrize("server", [{"OPENCLAW_API_KEY": ""}], indirect=True)
def test_closed_without_a_key(server):
    for mode, script in (("openclaw", "setup-openclaw.sh"), ("code", "setup-vscode.sh")):
        r = server.switch(mode)
        assert r.status_code == 409 and script in r.json()["message"]
    with pytest.raises(requests.ConnectionError):
        requests.get(f"{server.gw}/v1/models", headers=AUTH)


@pytest.mark.parametrize("server", [{"FAKE_LLAMA_FAIL_CTX": "65536"}], indirect=True)
def test_model_that_does_not_fit_is_rolled_back(server):
    server.switch("openclaw")
    m = server.settle()
    assert (m["mode"], m["state"], m["model"]) == ("analysis", "error", server.models["analysis"])
    assert "OutOfDeviceMemory" in m["error"]
    assert server.ask().status_code == 200


def test_running_answer_blocks_a_switch_and_leaving_frees_it(server):
    with requests.post(f"{server.url}/api/chat", stream=True, timeout=30,
                       json={"stream": True, "messages": [{"role": "user", "content": "slow"}]}) as r:
        lines = r.iter_lines()   # keep the iterator: dropping it closes the connection
        next(lines)
        assert server.switch("openclaw").json()["status"] == "in_use"
        assert server.switch("openclaw", force=True).status_code == 200
    assert server.settle()["mode"] == "openclaw"

    r = server.agent("slow", stream=True, body={"stream": True})
    lines = r.iter_lines()
    next(lines)
    assert server.switch("analysis").json()["status"] == "in_use"
    r.close()   # the laptop goes away: llama-server must be told, and the GPU is free again
    end = time.time() + 5
    while time.time() < end and "client left" not in server.log.read_text():
        time.sleep(0.2)
    assert "client left" in server.log.read_text()
    assert requests.get(f"{server.url}/api/mode").json()["active_requests"] == 0
