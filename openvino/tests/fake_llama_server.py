#!/usr/bin/env python3
"""Stands in for llama-server in the tests: same flags, same endpoints, canned answers. FAKE_LLAMA_FAIL_CTX makes it
refuse to load at that context size, as llama-server does when the model does not fit."""
import json
import os
import sys
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

argv = sys.argv[1:]
if "--help" in argv:
    print("--device DEV\n--alias STRING\n--ctx-checkpoints N\n--cache-ram N")
    sys.exit()
if "--list-devices" in argv:
    print("  Vulkan0: Fake Arc GPU (12000 MiB, 11000 MiB free)")
    sys.exit()
ctx = argv[argv.index("--ctx-size") + 1]
if ctx == os.getenv("FAKE_LLAMA_FAIL_CTX"):
    print("error: ErrorOutOfDeviceMemory")
    sys.exit(1)
print("offloaded 33/33 layers to GPU", flush=True)


class H(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def send(self, obj):
        data = json.dumps(obj).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def events(self, chunks, delay=0.0):
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        try:
            for c in chunks:
                self.wfile.write(f"data: {c if isinstance(c, str) else json.dumps(c, ensure_ascii=False)}\n\n".encode())
                self.wfile.flush()
                time.sleep(delay)
        except OSError:
            with open(os.environ["FAKE_LLAMA_LOG"], "a") as f:
                f.write("client left\n")

    def do_GET(self):
        self.send({"status": "ok"})

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if self.path == "/apply-template":
            self.send({"prompt": body["messages"][-1]["content"]})
        elif self.path == "/tokenize":
            self.send({"tokens": body["content"].split()})
        elif self.path == "/completion":
            slow = "slow" in body["prompt"]
            if "accents" in body["prompt"]:   # llama-server sends UTF-8 without naming a charset
                return self.events([{"content": "“Ångström” – 5 €"}, {"content": "", "stop": True}])
            self.events([{"content": "summary "}] * (30 if slow else 1) + [{"content": "", "stop": True}], 0.1 if slow else 0)
        elif self.path == "/v1/chat/completions":
            with open(os.environ["FAKE_LLAMA_LOG"], "a") as f:
                f.write(json.dumps(body) + "\n")
            slow = "slow" in json.dumps(body["messages"])
            if body.get("stream"):
                delta = {"id": "x", "object": "chat.completion.chunk", "created": 1, "model": body["model"]}
                self.events([{**delta, "choices": [{"index": 0, "delta": {"role": "assistant", "content": "pong "}, "finish_reason": None}]}]
                            * (50 if slow else 1)
                            + [{**delta, "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]},
                               {**delta, "choices": [], "usage": {"prompt_tokens": 9, "completion_tokens": 1, "total_tokens": 10}},
                               "[DONE]"], 0.1 if slow else 0)
            else:
                self.send({"model": body["model"], "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "pong"}}]})


ThreadingHTTPServer(("127.0.0.1", int(argv[argv.index("--port") + 1])), H).serve_forever()
