# K13 AI Stack - Install Guide (Ubuntu Desktop: llama.cpp chat + OpenVINO NPU embeddings)

No containers. The work is split by device:
- **Chat:** llama.cpp's `llama-server` (Vulkan build, GGUF models) on the Intel Arc GPU. `scripts/install-llama.sh` builds it.
- **Embeddings:** OpenVINO (`bge-base-en-v1.5`) on the Intel NPU.

Both sit behind one API on port 11434 (`k13-openvino.service`, `openvino/server.py`), which starts and supervises `llama-server` on
127.0.0.1:8081. The portal, the RSS sync and the brief script only talk to port 11434.

## 0. Check what you have
```bash
ls -l /dev/accel /dev/dri                                  # NPU (accel0) and GPU (renderD128)
python3 -c "import openvino as ov; print(ov.Core().available_devices)"      # expect ['CPU','GPU','NPU']
vulkaninfo --summary | grep deviceName                     # after install: an Intel Arc GPU (from mesa-vulkan-drivers)
```
- If OpenVINO lives in a venv, note that Python's path (for example `/home/e/ov/bin/python`): it goes in `.env` as `OPENVINO_PYTHON`.
  That Python also needs `fastapi`, `uvicorn`, `transformers`, `optimum-intel`, `torch`, `huggingface-hub` (the installer tells you what is missing).
- If OpenVINO came from an archive that needs `source .../setupvars.sh`, put that script's path in `OPENVINO_SETUPVARS`.
- Your user must be in the `render` and `video` groups (the installer adds them; the services get them automatically).

## 1. Get the project
```bash
sudo mkdir -p /opt/fetch42 && sudo chown $USER:$USER /opt/fetch42
git clone https://github.com/ecradtke/ubuntu2 /opt/fetch42
cd /opt/fetch42
```
A private repo asks for a username and a **personal access token** (fine-grained, `Contents: Read-only`) as the password.

## 2. Configure and install
```bash
./scripts/install.sh        # first run creates .env and stops
nano .env
./scripts/install.sh        # second run installs everything
```
Set at least:

| Setting | Meaning |
|---|---|
| `OPENVINO_PYTHON` / `OPENVINO_SETUPVARS` | only if OpenVINO is not in this project's own venv (blank = the installer creates `.venv-openvino`) |
| `CHAT_MODEL` | GGUF chat model as `<hf-repo>:<quant>` (default `Qwen/Qwen3-8B-GGUF:Q4_K_M`). Others on the Model Switcher tab |
| `LLAMA_SERVER_BIN` | set by `install-llama.sh` (default `/opt/k13/llama.cpp/build/bin/llama-server`) |
| `EMBED_MODEL` | `BAAI/bge-base-en-v1.5` (768 dims) is the default and `install.sh` resets it on every run (`--keep-embed-model` to opt out). If the dimension changes, the RSS sync recreates the Qdrant collection and re-embeds everything from Postgres automatically |
| `FRESHRSS_*`, `PG_*` | your NAS FreshRSS and PostgreSQL logins |
| `HF_TOKEN` | Hugging Face token (model downloads) |
| `DROPIT_DIR` | backup folder (default `/srv/dropit`) |

What the installer does: installs OS packages and Intel's NPU driver (`scripts/install-npu.sh`), creates `/var/lib/k13/{openvino,gguf,qdrant}` and `/opt/k13/qdrant`, builds `.venv` (portal + RSS sync) and,
if needed, `.venv-openvino`, builds **llama.cpp** (Vulkan) into `/opt/k13/llama.cpp` with `scripts/install-llama.sh`, downloads the latest native **Qdrant**
and its dashboard, installs the systemd units and starts everything.

**llama.cpp on its own:** `./scripts/install-llama.sh` (re)builds the newest release; `--ref b1234` picks a release, `--backend sycl` builds
for Intel oneAPI instead of Vulkan (needs the oneAPI Base Toolkit). Run it again any time to upgrade.
It is safe to run again at any time.

**Python version note (Ubuntu 26.04):** the stock Python may be newer than what the OpenVINO/torch wheels support. If pip prints "no matching
distribution", set `OPENVINO_PYTHON` to the interpreter where OpenVINO already works and run
`$OPENVINO_PYTHON -m pip install -r openvino/requirements.txt` for whatever is missing.

**Reboot once after the first install** (`sudo reboot`) so the NPU loads its firmware. Until then the embeddings may run on the CPU.

## 3. First start and models
The first start of `k13-openvino` exports and compiles the embedding model for the NPU and downloads the chat model (about 5 GB for Qwen3 8B Q4_K_M)
into `/var/lib/k13/gguf`. It can take 10 to 20 minutes:
```bash
./scripts/k13ctl.sh logs openvino        # Ctrl+C to leave; the service keeps running
./scripts/k13ctl.sh status               # chat: llama.cpp Vulkan on GPU, embeddings on NPU
./scripts/k13ctl.sh test                 # one embedding + one chat reply (with tokens/s)
./scripts/k13ctl.sh probe                # chat answers at 2K-30K token prompts (checks the model's context cap)
```
- **Portal:** `http://localhost:8501` on this computer (`http://<this-computer-ip>:8501` from others on your LAN) - **Qdrant dashboard:** `http://localhost:6333/dashboard`
- **Switch the chat model** on the portal's **Model Switcher** tab (it downloads the GGUF if needed). Switching restarts `llama-server` with the new
  model and its context size. llama-server reserves the whole KV cache when it starts, so a model that does not fit in memory fails at load time and
  the previous model is restored (no garbage answers half-way through a long prompt). Per-model context caps live in `CHAT_MODELS` in
  `openvino/llama_chat.py`; `/healthz` reports the active one as `llm_max_context` and the portal fits the Prompt Token Allowance to it.
- **Downloaded models** (Model Switcher tab, `GET /api/local-models`): lists every model on disk with type, size, quantization, context
  and path: the GGUF folder (`LLAMA_MODELS_DIR`), your own folders in `EXTRA_MODEL_DIRS` (`;`-separated), the Hugging Face cache, the
  llama.cpp cache and the OpenVINO IR folder. Drop a `.gguf` into `/var/lib/k13/gguf`, press *Rescan folders*, and switch to it
  (unlisted models run with up to a 16K context).
- The RSS sync first runs 2 minutes after boot, then every 5 minutes: `./scripts/k13ctl.sh logs rss`.

## 4. Backups and the network share
`install.sh` installs the backup scripts but does **not** schedule them or create a share unless you ask. One command does both:
```bash
./scripts/install.sh --with-share --with-backups
```
Or step by step:
```bash
./scripts/setup-share.sh                   # creates /srv/dropit and shares it over SMB (asks for a share password once)
./scripts/backup_k13.sh --keep 14          # test: project + Qdrant snapshot -> DROPIT_DIR
./scripts/backup_postgres.sh --keep 14     # test: fetch42 + freshrss databases
./scripts/install-cron.sh                  # daily 04:00 and 04:15; --time / --keep / --remove
```
- **The share:** only your user can sign in, only from your own LAN (auto-detected; override with `--subnet 192.168.4.0/24`), SMB2+ only, no guests.
  Open `\\<server-ip>\dropit` on Windows or `smb://<server-ip>/dropit` on a Mac. The password is separate from your Linux login: `sudo smbpasswd e` changes it.
  Remove the share any time with `./scripts/setup-share.sh --remove` (files are kept).
- **If `/srv/dropit` is a mounted NAS share** the script stops: unmount it and remove its `/etc/fstab` line first.
- **Backups live on this computer's disk**, so also copy them elsewhere now and then.
- Downloaded models and the vector data folder are not in the project backup (models re-download; Qdrant is covered by its snapshot).

## 4a. Nightly reports
`reports/reports.json` lists the reports (AI headlines, Minnesota headlines, gas prices). To schedule them at 00:00 in `REPORT_TZ`:
```bash
sudo snap install google-cloud-cli --classic        # once, for Firestore
gcloud auth application-default login               # as the user that ran install.sh; add --no-launch-browser over SSH
./scripts/k13ctl.sh reports --groups                # categories in Qdrant
./scripts/k13ctl.sh reports --dry-run               # articles each report would use; nothing saved
./scripts/install-reports.sh                        # --time HH:MM / --remove
```
Reports are saved in `/var/lib/k13/reports/<date>/` and in Firestore (`eve42`, collection `k13_reports`). For local files only, set
`FIRESTORE_ENABLED=off`. How to add a report or edit the template: [reports/README.md](../reports/README.md).

## 4b. Ubuntu Desktop notes
- **Sleep stops everything.** By default Ubuntu Desktop suspends after a while on battery or when idle, and the services (and the 5-minute RSS sync) pause with it.
  If this computer should act like an always-on server, turn off automatic suspend in **Settings > Power**, or block sleep entirely:
  ```bash
  sudo systemctl mask sleep.target suspend.target hibernate.target hybrid-sleep.target     # undo with: sudo systemctl unmask ...
  ```
- **App menu icon:** `./scripts/desktop-launcher.sh` (or `./scripts/install.sh --with-launcher`) adds a "K13 AI Hub" entry to the app grid that opens
  `http://localhost:8501` in your browser. Remove it with `./scripts/desktop-launcher.sh --remove`.
- **Who can reach the portal:** `WEB_HOST=0.0.0.0` (the default) lets other devices on your LAN open it. Set `WEB_HOST=127.0.0.1` in `.env` to keep it on this computer only,
  then `./scripts/k13ctl.sh restart web`.
- The services start at boot, before anyone logs in, exactly as on a server. You do not need to stay logged in for them to keep running.

## 4c. OpenClaw on your laptop
On this server, once:
```bash
./scripts/setup-openclaw.sh            # API key + home network only; prints the laptop's settings (again with --show)
./scripts/k13ctl.sh mode openclaw      # the first time, this downloads Qwen3.5 9B (about 6 GB)
```
On the laptop (Windows, Mac or Linux), save the printed block as `k13.patch.json5`, then:
```bash
openclaw config patch --file k13.patch.json5
openclaw infer model run --local --model k13/local-llm --prompt "Reply with exactly: pong"
```
Go back to summaries with `./scripts/k13ctl.sh mode analysis` or the Model Switcher tab.
- **Security:** port 8082 needs the key and accepts only `OPENCLAW_ALLOW`. Traffic is plain http, so keep it on your home network and never
  forward the port on your router. To allow only the laptop: `--subnet <laptop-ip>/32`.
- **Slow first answer:** OpenClaw sends a long prompt (about 12K tokens even with `localModelLean`, about 33K without it).
  Later answers in the same conversation reuse most of it.
- **The model does not fit:** the server returns to analysis mode and shows the error. Lower `OPENCLAW_CONTEXT` in `.env` (32768; not below
  16384), restart with `./scripts/k13ctl.sh restart openvino`, and set the same `contextWindow` on the laptop.
- **The server's address changed:** reserve it in your router, or use `<server-name>.local` in `baseUrl`.

## 4d. VS Code (Code mode)
Code mode gives the GPU to a coding agent in VS Code, on your laptop or on this computer. It uses the same port and key as OpenClaw (4c).
```bash
./scripts/setup-vscode.sh              # creates the key if there is none yet, and prints the VS Code settings
./scripts/k13ctl.sh mode code          # or the Code mode button on the Model Switcher tab
```
In VS Code, install the **Kilo Code** extension, save the printed block as `~/.config/kilo/kilo.jsonc` and restart VS Code. It needs no account.
Go back to summaries with `./scripts/k13ctl.sh mode analysis`.
- **Model:** `CODE_MODEL` (Qwen3.5 9B by default, the same file as OpenClaw mode, so switching between those two does not reload it). A bigger one to
  try is `unsloth/gemma-4-12b-it-GGUF:Q4_K_M` (7.1 GB): set it in `.env`, then `./scripts/k13ctl.sh restart openvino`.
- **Slow first answer:** Kilo Code starts every task with a prompt of about 16K tokens. Later steps of the same task reuse most of it.
- **No autocomplete while typing:** this setup is for the chat/agent panel only.
- **Permissions:** the printed settings make Kilo Code ask before it edits a file or runs a command. Keep that on with a small model.
- **Privacy:** prompts and code go to this server only (`enabled_providers` turns off the cloud models). Kilo Code sends usage statistics unless
  VS Code's `telemetry.telemetryLevel` is `off`.
- **The model does not fit:** lower `CODE_CONTEXT` in `.env` (32768), restart as above, and change `context` in `kilo.jsonc` to match.
- **Why this extension:** Continue is no longer maintained, Cline went into maintenance mode in December 2026, and VS Code's own way to use local
  models without a GitHub account is due to be removed in February 2027.

## 5. Everyday commands
| Task | Command |
|---|---|
| Status / test | `./scripts/k13ctl.sh status` / `test` |
| Restart one service | `./scripts/k13ctl.sh restart openvino` (`qdrant`, `openvino`, `web`, `rss`, `all`) |
| Logs | `./scripts/k13ctl.sh logs openvino` (or `journalctl -fu k13-openvino`) |
| Sync RSS now | `./scripts/k13ctl.sh sync` (skipped if a sync is already running on this or another computer) |
| Pause / resume the 5-minute sync | `./scripts/k13ctl.sh timer off` / `on` |
| Nightly reports | `./scripts/k13ctl.sh reports --dry-run` / `reports` / `logs reports` |
| Give the GPU to OpenClaw / VS Code / back to summaries | `./scripts/k13ctl.sh mode openclaw` / `mode code` / `mode analysis` |
| Run llama-server alone, with everything else stopped | `./scripts/start-llama.sh` |
| After editing `.env` | `./scripts/k13ctl.sh restart all` |
| Update code | `./scripts/update.sh` |
| Upgrade Qdrant | `./scripts/install.sh --upgrade-qdrant` |
| Upgrade llama.cpp | `./scripts/install-llama.sh` |
| Check a model at long prompts | `./scripts/k13ctl.sh probe` (or `--sizes 8000,24000`) |
| Remove services (data kept) | `./scripts/uninstall.sh` |

## 6. Troubleshooting
- **"llama-server not found":** run `./scripts/install-llama.sh`, then `./scripts/k13ctl.sh restart openvino`.
- **A model fails to load (`unknown model architecture`):** the llama.cpp build is older than the model. Upgrade with `./scripts/install-llama.sh`,
  or pick another model (Gemma 3 4B is the proven Gemma fallback).
- **Chat runs on the CPU (`llm_hardware: CPU` or `GPU+CPU`):** `vulkaninfo --summary` must list the Intel Arc GPU. Check the `render`/`video` groups,
  `mesa-vulkan-drivers`, and `./scripts/diagnose-gpu.sh` (it shows llama.cpp's device list and the `offloaded N/M layers` log line).
- **`k13-openvino` keeps restarting:** read `./scripts/k13ctl.sh logs openvino`. Missing Python packages -> `$OPENVINO_PYTHON -m pip install -r openvino/requirements.txt`.
- **LLM on CPU instead of GPU / NPU embeddings on CPU:** run `./scripts/diagnose-gpu.sh` first: it shows the drivers, groups, what OpenVINO can see and the exact GPU/NPU compile error (`llm_fallback_reason` / `embed_fallback_reason`). Otherwise check `ls -l /dev/dri /dev/accel` (group `render`), that the Intel GPU/NPU drivers are installed, and the compile error in the logs.
- **"Switch failed ... exited while loading" (`ErrorOutOfDeviceMemory`, `failed to allocate`):** the model plus its KV cache did not fit; the
  previous model was restored. Pick a smaller model, or lower that model's entry in `CHAT_MODELS` (`openvino/llama_chat.py`).
- **Wrong or garbled answers at long prompts:** `./scripts/k13ctl.sh probe` asks the model for a planted fact at 2K-30K tokens. Lower the model's
  cap in `CHAT_MODELS` to the largest size that answers correctly.
- **Portal says inference server unreachable:** the server may still be loading models; check `k13ctl.sh status`.
- **RSS sync fails to connect to PostgreSQL:** wrong `PG_HOST`/`PG_PORT` in `.env`, or the NAS firewall. Test: `nc -zv $PG_HOST $PG_PORT`.
- **`.env` edits ignored:** services read `.env` at start: `./scripts/k13ctl.sh restart all`.
- **Time wrong / apt "not valid yet":** `sudo timedatectl set-ntp true`.
- **`apt update` fails on a third-party repo:** disable that source in `/etc/apt/sources.list.d/`; the installer continues anyway.
- **Memory keeps growing after using the portal:** the bottom of the Intelligence RAG sidebar shows how much the portal, the AI server and llama-server use.
  *Clear Chat History* drops this tab's answers and excerpts; *Reload models* (Model Switcher tab) restarts llama-server.
  Measure from a terminal (run it before and after using the portal):
  ```bash
  ps -eo rss,args | awk '/streamlit run|openvino\/server.py|llama-server/ && !/awk/ {printf "%7.0f MB  %s\n", $1/1024, ($0 ~ /streamlit/ ? "portal" : ($0 ~ /llama-server/ ? "llama-server" : "ai-server"))}'
  ```
