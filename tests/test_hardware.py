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
"""Real-HEF end-to-end test for hailo_ipc.

Auto-skips if `hailo_platform` isn't importable or `models/hand_landmark_lite.hef`
is missing, so this file is safe to ship in CI without a Hailo NPU. When the
NPU is present, it exercises the full stack:

    HailoClient -> ipc:// -> serve() -> HailoModel.infer(HEF) -> reply

`hand_landmark_lite.hef` is the smallest HEF in the Model Zoo (~1.2 MB,
4 outputs, 224x224x3 input) — fast to load, fast to run, and the same model
used by examples/hand_landmark_server.py.

Run from the package root (src/hailo_ipc):
    env -u PYTHONPATH .venv/bin/python -m pytest tests/test_hardware.py -v
"""

from __future__ import annotations

import os
import threading
import time
from pathlib import Path

import numpy as np
import pytest

from hailo_ipc import HailoClient, serve

HEF = Path(__file__).resolve().parent.parent / "models" / "hand_landmark_lite.hef"
SOCKET = f"/tmp/hailo_ipc_hw_test_{os.getpid()}.sock"

hailo_platform = pytest.importorskip(
    "hailo_platform", reason="hailo_platform not installed (no Hailo NPU)"
)
if not HEF.exists():
    pytest.skip(
        f"HEF not found at {HEF}; see models/README.md to fetch it",
        allow_module_level=True,
    )

from hailo_ipc import HailoModel  # noqa: E402  (after importorskip)


HEF_INPUT_SHAPE = (224, 224, 3)
OUT_KEYPOINTS = "hand_landmark_lite/fc1"
OUT_CONFIDENCE = "hand_landmark_lite/fc2"
OUT_WORLD = "hand_landmark_lite/fc3"
OUT_HANDEDNESS = "hand_landmark_lite/fc4"


@pytest.fixture(scope="module")
def server():
    try:
        model = HailoModel(HEF, output_format=hailo_platform.FormatType.FLOAT32)
    except Exception as e:
        pytest.skip(f"could not open NPU / load HEF: {e}")

    def handle(payload):
        img = payload["image"]
        if img.shape != HEF_INPUT_SHAPE or img.dtype != np.uint8:
            raise ValueError(f"bad image: shape={img.shape} dtype={img.dtype}")
        out = model.infer(img)
        return {
            "keypoints": out[OUT_KEYPOINTS].reshape(21, 3),
            "confidence": float(out[OUT_CONFIDENCE][0]),
            "world": out[OUT_WORLD].reshape(21, 3),
            "handedness": float(out[OUT_HANDEDNESS][0]),
        }

    if os.path.exists(SOCKET):
        os.remove(SOCKET)
    t = threading.Thread(
        target=serve, args=(SOCKET, {"hand_landmark": handle}), daemon=True
    )
    t.start()
    for _ in range(50):
        if os.path.exists(SOCKET):
            break
        time.sleep(0.05)
    else:
        model.close()
        raise RuntimeError("server did not bind in 2.5s")

    yield
    model.close()
    if os.path.exists(SOCKET):
        os.remove(SOCKET)


def test_hand_landmark_roundtrip(server):
    img = np.zeros(HEF_INPUT_SHAPE, dtype=np.uint8)
    with HailoClient(SOCKET, timeout_ms=5000) as c:
        r = c.call("hand_landmark", image=img)
    assert r["status"] == "ok"
    assert r["keypoints"].shape == (21, 3)
    assert r["keypoints"].dtype == np.float32
    assert r["world"].shape == (21, 3)
    assert 0.0 <= r["confidence"] <= 1.0
    assert 0.0 <= r["handedness"] <= 1.0


def test_handler_validation_error_propagates(server):
    bad = np.zeros((100, 100, 3), dtype=np.uint8)
    with HailoClient(SOCKET, timeout_ms=5000) as c:
        with pytest.raises(RuntimeError, match="bad image"):
            c.call("hand_landmark", image=bad)
