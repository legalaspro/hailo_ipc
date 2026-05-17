#!/usr/bin/env bash
# Copyright 2026 Dmitri Manajev
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
set -euo pipefail

# Bootstrap the hailo_ipc venv on a Pi 5 running Ubuntu 24.04 noble.
#
# Prereq (NOT done by this script — see INSTALL.md):
#   1. PCIe enabled in /boot/firmware/config.txt + reboot
#   2. Raspberry Pi apt archive added + pinned for hailo* packages
#   3. h10-hailort-pcie-driver + h10-hailort installed via apt + reboot
# After all that, `hailortcli fw-control identify` should report HAILO10H.
#
# What this does:
#   1. Install `uv` to ~/.local/bin if missing (https://astral.sh/uv)
#   2. Create .venv with Python 3.13 (uv downloads it if missing)
#   3. Extract hailo_platform from the python3-h10-hailort .deb into the venv
#      (because the .deb depends on python3 >= 3.13 which Noble's apt won't accept)
#   4. `pip install -e .` so hailo_ipc + pyzmq/msgpack/numpy land in the venv
#   5. Verify imports

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$SCRIPT_DIR"

VENV="$SCRIPT_DIR/.venv"
PKG="python3-h10-hailort"
VERSION="5.1.1-1"

command -v dpkg-deb >/dev/null || {
    echo "ERROR: dpkg-deb not found. This script targets Ubuntu/Debian only."
    exit 1
}

# 0. uv (auto-install to ~/.local/bin if missing)
if ! command -v uv >/dev/null; then
    echo "uv not found — installing to ~/.local/bin ..."
    curl -LsSf https://astral.sh/uv/install.sh | sh
    # The installer drops uv in ~/.local/bin and writes ~/.local/bin/env;
    # source it so this shell sees `uv` without requiring a re-login.
    # shellcheck disable=SC1091
    [[ -f "$HOME/.local/bin/env" ]] && . "$HOME/.local/bin/env"
    export PATH="$HOME/.local/bin:$PATH"
    command -v uv >/dev/null || {
        echo "ERROR: uv install ran but uv is still not on PATH."
        echo "       Re-open the shell or add ~/.local/bin to PATH manually."
        exit 1
    }
fi
echo "uv: $(uv --version)"

# 1. venv
if [[ ! -x "$VENV/bin/python" ]]; then
    uv venv --python 3.13 "$VENV"
fi

SITE="$("$VENV/bin/python" -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')"
echo "Using venv: $VENV  (site-packages: $SITE)"

# 2. hailo_platform from .deb
WORK="$(mktemp -d)"
trap 'rm -rf "$WORK"' EXIT
(
    cd "$WORK"
    apt download "${PKG}=${VERSION}"
    dpkg-deb -x "${PKG}"_*.deb extract
)
SRC="$WORK/extract/usr/lib/python3/dist-packages"
if [[ ! -d "$SRC/hailo_platform" ]]; then
    echo "ERROR: hailo_platform not found in extracted .deb"
    exit 1
fi
rm -rf "$SITE/hailo_platform" "$SITE"/hailort-*.egg-info "$SITE/hailo_tutorials"
cp -r "$SRC/hailo_platform" "$SITE/"
cp -r "$SRC"/hailort-*.egg-info "$SITE/"
[[ -d "$SRC/hailo_tutorials" ]] && cp -r "$SRC/hailo_tutorials" "$SITE/"

# 3. Install hailo_ipc + PyPI deps
uv pip install --python "$VENV/bin/python" --quiet -e .

# 4. Verify
"$VENV/bin/python" - <<'PY'
import hailo_platform, zmq, msgpack, numpy
import hailo_ipc
print("hailo_platform:", hailo_platform.__file__)
print("hailo_ipc     :", hailo_ipc.__file__)
print("zmq           :", zmq.__version__)
print("OK — venv ready. Activate with:  source .venv/bin/activate")
PY
