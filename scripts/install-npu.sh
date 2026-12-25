#!/usr/bin/env bash
# ==============================================================================
# Install Intel's user-space NPU driver (embeddings). A fresh Ubuntu has the kernel driver but not this part,
# and without it OpenVINO only sees the CPU.
#
# Usage: ./scripts/install-npu.sh [--force]
#   --force   install even if no Intel NPU is found or this version is already installed
# Installs libze1 from Ubuntu and the release below from github.com/intel/linux-npu-driver (checksum verified).
# Reboot afterwards so the NPU loads the matching firmware. Safe to run again.
# ==============================================================================
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/_lib.sh"

# To upgrade: change the version, build and both checksums (sha256sum of the .tar.gz files)
NPU_VERSION=1.38.0
NPU_BUILD=20260910-34487311128
declare -A NPU_SHA256=(
  [2404]=1efcd4b60c22abee751d8f2705962cbcc2a569de45c7e0e670cf08afbfcdc1d2
  [2604]=83685e6d92f4db1ca65e442846d487c7feb1335634b33994292ceb38f933bcc7
)

FORCE=false
for a in "$@"; do
  case "$a" in
    --force) FORCE=true ;;
    -h|--help) sed -n 2,11p "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'; exit 0 ;;
    *) die "Unknown option: $a" ;;
  esac
done
[[ $EUID -ne 0 ]] || die "Run this as your normal user, not root (it calls sudo when needed)."

if ! $FORCE && ! compgen -G '/dev/accel/accel*' >/dev/null; then
  warn "No NPU found (/dev/accel is empty): skipping its driver. Embeddings will run on the CPU."
  exit 0
fi
installed="$(dpkg-query -W -f='${Status} ${Version}' intel-level-zero-npu 2>/dev/null || true)"
if ! $FORCE && [[ "$installed" == "install ok installed ${NPU_VERSION}."* ]] && dpkg -s libze1 >/dev/null 2>&1; then
  ok "Intel NPU driver $NPU_VERSION is already installed."
  exit 0
fi

UBV="$(. /etc/os-release; [[ "${ID:-}" == ubuntu ]] && printf '%s' "${VERSION_ID//./}" || true)"
SUM="${NPU_SHA256[${UBV:-none}]:-}"
[[ -n "$SUM" ]] || die "No NPU driver package for this system (Ubuntu 24.04 and 26.04 are supported). See https://github.com/intel/linux-npu-driver/releases"

FILE="linux-npu-driver-v${NPU_VERSION}.${NPU_BUILD}-ubuntu${UBV}.tar.gz"
TMP="$(mktemp -d)"; trap 'rm -rf "$TMP"' EXIT
chmod 755 "$TMP"                                       # apt reads the packages as its own user
log "Downloading the Intel NPU driver $NPU_VERSION..."
curl -fsSL --retry 3 -o "$TMP/$FILE" "https://github.com/intel/linux-npu-driver/releases/download/v${NPU_VERSION}/$FILE"
echo "$SUM  $TMP/$FILE" | sha256sum -c --quiet - || die "The NPU driver download does not match its checksum; not installing it."
tar -xzf "$TMP/$FILE" -C "$TMP"
log "Installing the Intel NPU driver..."
sudo DEBIAN_FRONTEND=noninteractive apt-get install -y -qq --allow-downgrades libze1 "$TMP"/*.deb >/dev/null
ok "Intel NPU driver $NPU_VERSION installed. Reboot once so the NPU loads its firmware: sudo reboot"
