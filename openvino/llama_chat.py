"""Chat backend: llama.cpp's llama-server, run as a child process of the K13 server.

OpenVINO keeps the Intel NPU for embeddings (server.py); the chat LLM is a GGUF model served by llama-server on the
Intel Arc iGPU (Vulkan or SYCL build, see scripts/install-llama.sh). The K13 server keeps its Ollama-style API on
port 11434 and forwards chat to llama-server on 127.0.0.1:LLAMA_PORT, so the portal, the RSS sync and the brief
script talk to one address as before.

Model ids are "<hf-repo>:<quant>" (e.g. "Qwen/Qwen3-8B-GGUF:Q4_K_M"), "<hf-repo>:<file>.gguf", or a local .gguf path.
"""
from __future__ import annotations

import collections
import json
import logging
import os
import re
import atexit
import signal
import subprocess
import threading
import time
from typing import Callable, Dict, Iterator, List, NamedTuple, Optional

import requests

logger = logging.getLogger("openvino-server.llama")

# ------------------------------------------------------------------------------
# Settings (from .env via scripts/run-openvino.sh)
# ------------------------------------------------------------------------------
LLAMA_SERVER_BIN = os.getenv("LLAMA_SERVER_BIN") or "/opt/k13/llama.cpp/build/bin/llama-server"
LLAMA_HOST = "127.0.0.1"
LLAMA_PORT = int(os.getenv("LLAMA_PORT") or "8081")
LLAMA_MODELS_DIR = os.getenv("LLAMA_MODELS_DIR") or "/var/lib/k13/gguf"
# Extra llama-server flags, split on spaces (e.g. "-t 8"). Empty = none.
LLAMA_EXTRA_ARGS = (os.getenv("LLAMA_EXTRA_ARGS") or "").split()
LLAMA_THINKING = os.getenv("LLM_THINKING", "off").strip().lower() in ("on", "1", "true", "yes")
HF_TOKEN = (os.getenv("HF_TOKEN") or "").strip() or None
BASE_URL = f"http://{LLAMA_HOST}:{LLAMA_PORT}"

DEFAULT_CHAT_MODEL = "Qwen/Qwen3-8B-GGUF:Q4_K_M"
# llama-server's own log file (logs/llama-server.log in the project); blank LLAMA_LOG_FILE in the environment = off
LLAMA_LOG_FILE = os.getenv("LLAMA_LOG_FILE", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                                          "logs", "llama-server.log"))

def explain_exit(code: Optional[int]) -> str:
    """'-11' -> '-11 = killed by SIGSEGV (llama-server crashed)'. Popen reports death by a signal as -<signal>."""
    if code is None:
        return "?"
    if code >= 0:
        return str(code)
    try:
        name = signal.Signals(-code).name
    except ValueError:
        name = f"signal {-code}"
    why = {"SIGKILL": "often the kernel running out of memory: journalctl -k | grep -i oom",
           "SIGILL": "built for another CPU: rebuild with ./scripts/install-llama.sh",
           "SIGTERM": "stopped from outside"}.get(name, "llama-server crashed")
    return f"{code} = killed by {name} ({why})"


# Context window llama-server is started with for each model (prompt + answer, in tokens). This is the per-model
# cap the portal fits the Prompt Token Allowance to (reported as llm_max_context in /healthz).
# llama-server allocates the whole KV cache when it starts, so a size that does not fit in memory fails at load
# time (the switch is then rolled back) instead of giving garbage half-way through a long answer, as OpenVINO did.
# The KV cache is stored as q8_0 (half the memory of f16). Check a model with: ./scripts/chat-probe.sh
CHAT_MODELS: Dict[str, int] = {
    "Qwen/Qwen3-8B-GGUF:Q4_K_M": 32_768,
    # hybrid model: only a quarter of its layers keep a KV cache, so long contexts cost little memory
    "unsloth/Qwen3.5-9B-GGUF:Q4_K_M": 32_768,
    "Qwen/Qwen3-4B-GGUF:Q4_K_M": 32_768,
    "unsloth/gemma-4-E4B-it-GGUF:Q4_K_M": 32_768,
    "ggml-org/gemma-3-4b-it-GGUF:Q4_K_M": 32_768,
    # llama.cpp implements Phi's LongRoPE, so Phi-4 Mini is not stuck at 4K as it was on OpenVINO
    "unsloth/Phi-4-mini-instruct-GGUF:Q4_K_M": 32_768,
    "bartowski/Meta-Llama-3.1-8B-Instruct-GGUF:Q4_K_M": 32_768,
}
UNLISTED_MODEL_CTX = 16_384


class AgentMode(NamedTuple):
    """A mode that gives the GPU to an agent on another computer (server.py, openclaw_gateway.py)."""
    title: str
    model: str
    context: int     # longer than for summaries, because agents send long system prompts and tool lists
    alias: str       # the model id the client asks for, whatever model is loaded; it also tells the clients apart
    setup: str       # the script that prints the client's settings


def _agent_mode(title: str, prefix: str, alias: str, setup: str) -> AgentMode:
    return AgentMode(title, (os.getenv(f"{prefix}_MODEL") or "").strip() or "unsloth/Qwen3.5-9B-GGUF:Q4_K_M",
                     int(os.getenv(f"{prefix}_CONTEXT") or "65536"), alias, setup)


AGENT_MODES: Dict[str, AgentMode] = {
    "openclaw": _agent_mode("OpenClaw", "OPENCLAW", "local-llm", "./scripts/setup-openclaw.sh"),
    "code": _agent_mode("Code", "CODE", "local-code", "./scripts/setup-vscode.sh"),
}


def context_for(model_id: str) -> int:
    """Listed models use CHAT_MODELS; others get UNLISTED_MODEL_CTX, or less when a local .gguf was trained shorter."""
    if model_id in CHAT_MODELS:
        return CHAT_MODELS[model_id]
    if model_id.lower().endswith(".gguf") and os.path.isfile(model_id):
        try:
            from local_models import read_gguf_meta
            meta = read_gguf_meta(model_id)
            trained = meta.get(f"{meta.get('general.architecture')}.context_length")
            if isinstance(trained, int) and 0 < trained < UNLISTED_MODEL_CTX:
                return trained
        except Exception:
            pass
    return UNLISTED_MODEL_CTX


# ------------------------------------------------------------------------------
# GGUF download
# ------------------------------------------------------------------------------
def _split_id(model_id: str):
    """'repo:quant' -> (repo, quant); a bare repo -> (repo, 'Q4_K_M')."""
    repo, _, quant = model_id.partition(":")
    return repo.strip(), (quant.strip() or "Q4_K_M")


def _pick_files(files: List[str], quant: str) -> List[str]:
    """The .gguf file(s) of one quantization (all parts of a split model), skipping vision projectors."""
    ggufs = [f for f in files if f.lower().endswith(".gguf") and "mmproj" not in f.lower()]
    if quant.lower().endswith(".gguf"):
        hit = [f for f in ggufs if os.path.basename(f).lower() == os.path.basename(quant).lower()]
    else:
        pat = re.compile(rf"(^|[-_.]){re.escape(quant)}([-_.])", re.IGNORECASE)
        hit = [f for f in ggufs if pat.search(os.path.basename(f))]
        # prefer the plain quant over variants such as "UD-Q4_K_M" when both exist
        plain = [f for f in hit if not re.search(r"(^|[-_.])UD[-_]", os.path.basename(f), re.IGNORECASE)]
        hit = plain or hit
    if not hit:
        raise FileNotFoundError(f"no {quant} .gguf file in this repo (found: {', '.join(os.path.basename(f) for f in ggufs[:12]) or 'none'})")
    split = [f for f in hit if re.search(r"-\d{5}-of-\d{5}\.gguf$", f)]
    if split:
        first = sorted(split)[0]
        stem = re.sub(r"-\d{5}-of-\d{5}\.gguf$", "", first)
        return sorted(f for f in split if f.startswith(stem))
    return [sorted(hit, key=len)[0]]


def local_dir_for(model_id: str) -> str:
    repo, _ = _split_id(model_id)
    return os.path.join(LLAMA_MODELS_DIR, repo.split("/")[-1].lower())


def ensure_gguf(model_id: str) -> str:
    """Path of the model's .gguf (first part when split), downloading it from Hugging Face if needed."""
    if model_id.lower().endswith(".gguf") and os.path.isabs(model_id):
        if not os.path.isfile(model_id):
            raise FileNotFoundError(f"model file not found: {model_id}")
        return model_id
    repo, quant = _split_id(model_id)
    if "/" not in repo:
        raise ValueError(f"'{model_id}' is not a Hugging Face repo id like 'Qwen/Qwen3-8B-GGUF:Q4_K_M'")
    local = local_dir_for(model_id)
    os.makedirs(local, exist_ok=True)
    # Already downloaded? (works offline)
    have = []
    for root, _, names in os.walk(local):
        have += [os.path.relpath(os.path.join(root, n), local) for n in names]
    try:
        files = _pick_files(have, quant)
        if all(os.path.getsize(os.path.join(local, f)) > 0 for f in files):
            return os.path.join(local, files[0])
    except FileNotFoundError:
        pass
    from huggingface_hub import HfApi, hf_hub_download
    files = _pick_files(HfApi().list_repo_files(repo, token=HF_TOKEN), quant)
    for f in files:
        logger.info(f"[llama] Downloading {repo}/{f} to {local} ...")
        hf_hub_download(repo_id=repo, filename=f, local_dir=local, token=HF_TOKEN)
    return os.path.join(local, files[0])


# ------------------------------------------------------------------------------
# Memory helpers (all from /proc, no extra packages)
# ------------------------------------------------------------------------------
def rss_mb(pid: Optional[int]) -> Optional[float]:
    """Resident memory of a process in MB (what 'top' shows as RES)."""
    try:
        with open(f"/proc/{pid}/status") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    return round(int(line.split()[1]) / 1024, 1)
    except Exception:
        pass
    return None


def gpu_mb(pid: Optional[int]) -> Optional[float]:
    """GPU buffer memory a process holds, from the DRM fdinfo the xe/i915 drivers publish (drm-total-<region> keys,
    e.g. drm-total-gtt / -system / -stolen / -vram0). On the Arc iGPU this is shared system RAM that 'top' does not
    count in RES. xe also publishes drm-total-cycles-<engine> (GPU busy counters, not memory): those are skipped."""
    if not pid:
        return None
    seen, total = set(), 0.0
    units = {"B": 1 / 2**20, "KiB": 1 / 1024, "MiB": 1, "GiB": 1024}
    try:
        fds = os.listdir(f"/proc/{pid}/fdinfo")
    except Exception:
        return None
    for fd in fds:
        try:
            with open(f"/proc/{pid}/fdinfo/{fd}") as f:
                text = f.read()
        except Exception:
            continue
        cid = re.search(r"^drm-client-id:\s*(\d+)", text, re.M)
        if not cid or cid.group(1) in seen:
            continue
        seen.add(cid.group(1))
        for m in re.finditer(r"^drm-total-([\w-]+):\s*(\d+)\s*(B|KiB|MiB|GiB)?\s*$", text, re.M):
            if "cycles" in m.group(1):
                continue
            total += int(m.group(2)) * units.get(m.group(3) or "B", 1 / 2**20)
    return round(total, 1) if seen else None


def system_memory() -> Dict[str, float]:
    """MemTotal / MemAvailable / page cache in MB."""
    out = {}
    try:
        with open("/proc/meminfo") as f:
            info = {l.split(":")[0]: int(l.split()[1]) for l in f if ":" in l}
        out = {"total_mb": info["MemTotal"] // 1024, "available_mb": info["MemAvailable"] // 1024,
               "page_cache_mb": (info.get("Cached", 0) + info.get("Buffers", 0)) // 1024}
    except Exception:
        pass
    return out


def drop_file_cache(path: Optional[str]) -> None:
    """Ask the kernel to drop a model file from the page cache. Its weights already live in GPU buffers, so the
    cached copy is ~5 GB of RAM that only looks free-able; pages still mapped by llama-server are kept."""
    if not path:
        return
    try:
        fd = os.open(path, os.O_RDONLY)
        try:
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
        finally:
            os.close(fd)
    except Exception:
        pass


def stray_llama_pids(own_pid: Optional[int]) -> List[int]:
    """llama-server processes on our port that are not our current child (left over from a crash or a manual run)."""
    found = []
    for d in os.listdir("/proc"):
        if not d.isdigit() or int(d) == own_pid:
            continue
        try:
            with open(f"/proc/{d}/cmdline", "rb") as f:
                argv = f.read().split(b"\0")
        except Exception:
            continue
        if argv and argv[0].endswith(b"llama-server") and b"--port" in argv:
            try:
                if argv[argv.index(b"--port") + 1] == str(LLAMA_PORT).encode():
                    found.append(int(d))
            except IndexError:
                pass
    return found


# ------------------------------------------------------------------------------
# llama-server process
# ------------------------------------------------------------------------------
class LlamaServer:
    """One llama-server child process serving one GGUF model. It lives in the k13-openvino systemd unit's cgroup,
    so stopping or restarting the unit always stops it too (no PR_SET_PDEATHSIG: that fires when the *thread* that
    started the child ends, which here is a short-lived loader thread)."""

    def __init__(self):
        self.proc: Optional[subprocess.Popen] = None
        self.model_id: Optional[str] = None
        self.model_path: Optional[str] = None
        self.ctx: Optional[int] = None
        self.device = "Unknown"          # GPU, GPU+CPU (partly offloaded) or CPU
        self.device_name: Optional[str] = None
        self.backend: Optional[str] = None  # Vulkan, SYCL, ...
        self.offload: Optional[str] = None  # e.g. "37/37"
        self.tail = collections.deque(maxlen=40)
        self.device_log = collections.deque(maxlen=30)   # llama-server's device / offload lines, shown in /healthz
        self.gpu_buffers: Dict[str, float] = {}          # e.g. {"Vulkan0 model": 4455.0, "Vulkan0 KV": 2448.0} (MiB)
        self._help: Optional[str] = None
        self.gpu_devices: List[str] = []   # from `llama-server --list-devices`, e.g. ["Vulkan0: Intel(R) Graphics (LNL) ..."]
        atexit.register(self.stop)

    def _probe_binary(self) -> None:
        """Read the binary's --help (which flags this build has) and --list-devices (which GPUs it can use)."""
        if self._help is not None:
            return
        try:
            self._help = subprocess.run([LLAMA_SERVER_BIN, "--help"], capture_output=True, text=True, timeout=30).stdout
        except Exception:
            self._help = ""
        try:
            out = subprocess.run([LLAMA_SERVER_BIN, "--list-devices"], capture_output=True, text=True, timeout=60)
            self.gpu_devices = [l.strip() for l in (out.stdout + out.stderr).splitlines()
                                if re.match(r"\s*(Vulkan|SYCL|CUDA|ROCm)\d+:", l)]
        except Exception:
            self.gpu_devices = []
        logger.info(f"[llama] GPUs llama.cpp can use: {self.gpu_devices or 'none'}")

    def has_flag(self, flag: str) -> bool:
        return bool(self._help) and re.search(rf"(^|[\s,]){re.escape(flag)}([\s,=]|$)", self._help, re.M) is not None

    # --- lifecycle -----------------------------------------------------------
    def args(self, model_path: str, ctx: int, alias: Optional[str] = None) -> List[str]:
        a = [LLAMA_SERVER_BIN, "--model", model_path, "--host", LLAMA_HOST, "--port", str(LLAMA_PORT),
             "--ctx-size", str(ctx), "--n-gpu-layers", "999", "--parallel", "1",
             "--flash-attn", "on", "--cache-type-k", "q8_0", "--cache-type-v", "q8_0",
             "--jinja", "--no-webui"]
        if not LLAMA_THINKING:
            a += ["--reasoning-budget", "0"]   # Qwen3 & co. answer directly instead of hidden <think> reasoning
        # Pin the GPU explicitly (first GPU from --list-devices, e.g. Vulkan0) so llama.cpp never picks the CPU
        if self.gpu_devices and self.has_flag("--device"):
            a += ["--device", self.gpu_devices[0].split(":")[0].strip()]
        # Newer builds try to "fit" layers to the *free* device memory. On the Arc iGPU that memory is shared system
        # RAM and Vulkan's free figure is low (~5 GB of 11 GB), so fitting is wrong here; we offload every layer.
        if self._help and re.search(r"--fit[ =]\[?on\|off", self._help):
            a += ["--fit", "off"]
        # Newer builds keep old prompts' KV state in a host-RAM cache (--cache-ram, default up to 8 GB) so a repeated
        # prompt starts faster. Every RAG question has a different prompt, so it only grows RAM after each chat.
        if self.has_flag("--cache-ram"):
            a += ["--cache-ram", "0"]
        # Hybrid models (Qwen3.5) save snapshots of their state in host RAM while reading a prompt, 32 by default,
        # which can add up to gigabytes. A few are enough to continue a conversation without rereading all of it.
        if self.has_flag("--ctx-checkpoints"):
            a += ["--ctx-checkpoints", "8"]
        if alias:
            a += ["--alias", alias]
        # Newer builds hide info lines by default; we need "offloaded N/M layers" and the buffer sizes in the log
        if self.has_flag("--log-verbosity"):
            a += ["--log-verbosity", "3"]
        # A copy of llama-server's own log in a file: piped output can be lost when the process crashes
        if LLAMA_LOG_FILE and self.has_flag("--log-file"):
            a += ["--log-file", LLAMA_LOG_FILE]
        return a + LLAMA_EXTRA_ARGS

    def start(self, model_id: str, model_path: str, ctx: int, timeout: float = 900,
              alias: Optional[str] = None) -> None:
        """Start llama-server and wait until the model is loaded. Raises RuntimeError on failure."""
        if not (os.path.isfile(LLAMA_SERVER_BIN) and os.access(LLAMA_SERVER_BIN, os.X_OK)):
            raise RuntimeError(f"llama-server not found at {LLAMA_SERVER_BIN}. Run ./scripts/install-llama.sh "
                               "(or set LLAMA_SERVER_BIN in .env).")
        self.stop()
        self._probe_binary()
        self.device, self.device_name, self.backend, self.offload = "Unknown", None, None, None
        self.tail.clear()
        self.device_log.clear()
        self.gpu_buffers.clear()
        for pid in stray_llama_pids(None):
            logger.warning(f"[llama] Stopping a leftover llama-server (pid {pid}) that holds port {LLAMA_PORT}")
            try:
                os.kill(pid, signal.SIGTERM)
            except Exception:
                pass
        time.sleep(0.5)
        if LLAMA_LOG_FILE:
            os.makedirs(os.path.dirname(LLAMA_LOG_FILE), exist_ok=True)
        cmd = self.args(model_path, ctx, alias)
        logger.info("[llama] Starting: " + " ".join(cmd))
        self.proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1,
                                     errors="replace")
        threading.Thread(target=self._pump, args=(self.proc,), daemon=True).start()
        self.model_id, self.model_path, self.ctx = model_id, model_path, ctx
        deadline = time.time() + timeout
        while time.time() < deadline:
            if self.proc.poll() is not None:
                time.sleep(0.3)  # let the reader thread catch the last lines
                raise RuntimeError(f"llama-server exited (code {explain_exit(self.proc.returncode)}) while loading "
                                   f"{os.path.basename(model_path)}: {self.last_error()}")
            try:
                if requests.get(f"{BASE_URL}/health", timeout=2).status_code == 200:
                    if self.device == "Unknown":
                        # No "offloaded N/M layers" line: a Vulkan/SYCL model buffer still proves the weights are on the GPU
                        # Otherwise: every layer was requested on the GPU, so it is there if llama.cpp lists a GPU.
                        on_gpu = any(k.endswith(" model") for k in self.gpu_buffers) or bool(self.gpu_devices)
                        self.device = "GPU" if on_gpu else "CPU"
                    if self.gpu_devices and not self.device_name:
                        m = re.match(r"\s*([A-Za-z]+)\d+:\s*(.+?)(\s+\(\d+ MiB.*)?$", self.gpu_devices[0])
                        if m:
                            self.backend = self.backend or m.group(1)
                            self.device_name = m.group(2)
                    if self.device == "GPU":
                        drop_file_cache(model_path)   # weights are in GPU buffers now
                    logger.info(f"[llama] Ready: {model_id} on {self.device} ({self.device_name or self.backend or '?'}), "
                                f"context {ctx:,} tokens, layers on GPU {self.offload or '?'}, "
                                f"RSS {rss_mb(self.proc.pid)} MB, GPU buffers {gpu_mb(self.proc.pid)} MB")
                    return
            except requests.RequestException:
                pass
            time.sleep(1)
        self.stop()
        raise RuntimeError(f"llama-server did not finish loading {model_id} within {int(timeout)}s")

    def stop(self) -> None:
        p, self.proc = self.proc, None
        old_path = self.model_path
        if p is not None and p.poll() is None:
            logger.info(f"[llama] Stopping llama-server (pid {p.pid})...")
            p.terminate()
            try:
                p.wait(timeout=20)
            except subprocess.TimeoutExpired:
                logger.warning("[llama] llama-server did not stop in 20 s; killing it")
                p.kill()
                p.wait(timeout=10)
        if p is not None and p.stdout:
            try:
                p.stdout.close()
            except Exception:
                pass
        drop_file_cache(old_path)   # the old model's file pages are no longer needed

    def alive(self) -> bool:
        return self.proc is not None and self.proc.poll() is None

    def ready(self) -> bool:
        if not self.alive():
            return False
        try:
            return requests.get(f"{BASE_URL}/health", timeout=2).status_code == 200
        except requests.RequestException:
            return False

    def last_error(self) -> str:
        tail = list(self.tail)
        if not tail and LLAMA_LOG_FILE and os.path.exists(LLAMA_LOG_FILE):   # piped output lost in a crash
            try:
                with open(LLAMA_LOG_FILE, encoding="utf-8", errors="replace") as f:
                    tail = [l.rstrip() for l in f.readlines()[-40:] if l.strip()]
            except OSError:
                pass
        lines = [l for l in tail if re.search(r"error|failed|out of memory|unable|cannot|ErrorOutOf", l, re.I)]
        if lines or tail:
            return (lines[-1] if lines else tail[-1]).strip()[:400]
        return ("no output (it stopped before printing anything: run ./scripts/diagnose-gpu.sh to see whether "
                "llama-server can start and which GPU it finds)")

    def _pump(self, proc: subprocess.Popen):
        """Copy llama-server's output to our log (the journal) and pick out the device it runs on."""
        for line in proc.stdout:
            line = line.rstrip()
            if not line:
                continue
            self.tail.append(line)
            # Skip the per-request chatter; keep load, error and warning lines
            if not re.search(r"slot |update_slots|log_server_r|srv  +params_from|que +start_loop", line):
                logger.info(f"[llama] {line}")
            m = re.search(r"using device ([A-Za-z]+)\d* \((.*)\)( - |$)", line)
            if m:
                self.backend, self.device_name = m.group(1), m.group(2)
            m = re.search(r"ggml_(vulkan|sycl): (?:Device )?0\s*[:=]\s*(.+)", line, re.I)
            if m and not self.device_name:
                self.backend = self.backend or m.group(1).capitalize()
                self.device_name = m.group(2).split("|")[0].strip()
            if re.search(r"vulkan|sycl|device|offload|buffer size|gpu|ggml_|fit", line, re.I) and len(self.device_log) < 30:
                self.device_log.append(line.strip()[:200])
            m = re.search(r"\b((?:Vulkan|SYCL|CUDA|ROCm)\d+)(?:_Host)? (model|KV|compute) buffer size\s*=\s*([\d.]+) MiB", line)
            if m and "_Host" not in line:
                self.gpu_buffers[f"{m.group(1)} {m.group(2)}"] = float(m.group(3))
                self.backend = self.backend or re.sub(r"\d+$", "", m.group(1))
            m = re.search(r"offloaded (\d+)/(\d+) layers to GPU", line)
            if m:
                n, total = int(m.group(1)), int(m.group(2))
                self.offload = f"{n}/{total}"
                self.device = "GPU" if n == total and total > 0 else ("GPU+CPU" if n > 0 else "CPU")

    # --- API helpers ---------------------------------------------------------
    def format_prompt(self, messages: List[Dict[str, str]]) -> str:
        """The model's own chat template (from the GGUF), applied by llama-server."""
        r = requests.post(f"{BASE_URL}/apply-template", json={"messages": messages, "chat_template_kwargs": {"enable_thinking": LLAMA_THINKING}}, timeout=30)
        r.raise_for_status()
        return r.json()["prompt"]

    def count_tokens(self, prompt: str) -> int:
        """Exact number of tokens /completion will evaluate for this prompt (BOS included)."""
        r = requests.post(f"{BASE_URL}/tokenize", json={"content": prompt, "add_special": True, "parse_special": True},
                          timeout=60)
        r.raise_for_status()
        return len(r.json()["tokens"])

    def completion_stream(self, prompt: str, n_predict: int, cancelled: Callable[[], bool]) -> Iterator[dict]:
        """Yield llama-server /completion chunks ({"content": ..., "stop": bool, ...}). Closing the connection
        when `cancelled()` turns true makes llama-server stop generating."""
        body = {"prompt": prompt, "n_predict": n_predict, "stream": True, "cache_prompt": True,
                "temperature": 0.6, "top_p": 0.9}
        with requests.post(f"{BASE_URL}/completion", json=body, stream=True, timeout=(10, 1800)) as r:
            if r.status_code != 200:
                raise RuntimeError(f"llama-server HTTP {r.status_code}: {r.text[:300]}")
            # bytes, not decode_unicode: requests would read this stream as Latin-1, which garbles characters such as
            # curly quotes and breaks the JSON when a character contains the byte 0x85 (e.g. "Å")
            for raw in r.iter_lines():
                if cancelled():
                    return
                if not raw or not raw.startswith(b"data:"):
                    continue
                data = raw[5:].strip()
                if data == b"[DONE]":
                    return
                chunk = json.loads(data)
                if "error" in chunk:
                    raise RuntimeError(str(chunk["error"])[:300])
                yield chunk
                if chunk.get("stop"):
                    return


class ThinkFilter:
    """Drops <think>...</think> blocks from a token stream (when LLM_THINKING is off, in case a model thinks anyway)."""

    def __init__(self, enabled: bool):
        self.enabled = enabled
        self.buf = ""
        self.inside = False

    def feed(self, text: str) -> str:
        if not self.enabled:
            return text
        self.buf += text
        out = ""
        while True:
            if self.inside:
                end = self.buf.find("</think>")
                if end < 0:
                    self.buf = self.buf[-8:]
                    return out
                self.buf = self.buf[end + 8:].lstrip("\n")
                self.inside = False
            start = self.buf.find("<think>")
            if start >= 0:
                out += self.buf[:start]
                self.buf = self.buf[start + 7:]
                self.inside = True
                continue
            # keep a possible partial "<think" at the end for the next chunk
            keep = next((k for k in range(min(7, len(self.buf)), 0, -1) if "<think>".startswith(self.buf[-k:])), 0)
            out += self.buf[:len(self.buf) - keep]
            self.buf = self.buf[len(self.buf) - keep:]
            return out

    def flush(self) -> str:
        rest, self.buf = ("" if self.inside else self.buf), ""
        return rest
