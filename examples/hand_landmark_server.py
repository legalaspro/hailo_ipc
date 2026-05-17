#!/usr/bin/env python3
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
"""Hand-landmark server example for hailo_ipc.

Loads `hand_landmark_lite.hef` (MediaPipe-style 21-keypoint hand pose) on a
Hailo-10H and serves one handler over a Unix socket:

    request type = "hand_landmark"
    payload      = {"image": uint8 ndarray HWC, 224x224x3}
    reply        = {
        "keypoints":  float32 [21, 3]   # x, y in 224-pixel space; z = relative depth
        "confidence": float              # [0, 1] hand presence
        "world":      float32 [21, 3]   # world-space (x, y, z)
        "handedness": float              # [0, 1]
    }

Run (in the hailo_ipc venv, Python 3.13):
    python examples/hand_landmark_server.py \\
        --hef models/hand_landmark_lite.hef \\
        --socket /tmp/hailo_ipc.sock

See ../models/README.md for how to download the HEF.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from hailo_platform import FormatType

from hailo_ipc import HailoModel, serve


# HEF metadata (from `hailortcli parse-hef hand_landmark_lite.hef`). Hardcoded
# here so a typo in the HEF name fails loudly at startup instead of silently
# returning empty results.
HEF_INPUT_SHAPE = (224, 224, 3)
OUT_KEYPOINTS = "hand_landmark_lite/fc1"   # (63,) — 21 x (x, y, z) pixel-space
OUT_CONFIDENCE = "hand_landmark_lite/fc2"  # (1,)  — hand presence
OUT_WORLD = "hand_landmark_lite/fc3"       # (63,) — 21 x (x, y, z) world-space
OUT_HANDEDNESS = "hand_landmark_lite/fc4"  # (1,)


def make_handler(model: HailoModel):
    """Build the per-request handler closed over the loaded model.

    Validates the incoming image shape/dtype and reshapes the 63-long output
    vectors into (21, 3) so the client doesn't have to know the layout.
    """

    def handle_hand_landmark(payload: dict) -> dict:
        image = payload["image"]
        if image.shape != HEF_INPUT_SHAPE:
            raise ValueError(
                f"image shape must be {HEF_INPUT_SHAPE}, got {image.shape}"
            )
        if image.dtype != np.uint8:
            raise TypeError(f"image dtype must be uint8, got {image.dtype}")

        out = model.infer(image)
        return {
            "keypoints": out[OUT_KEYPOINTS].reshape(21, 3),
            "confidence": float(out[OUT_CONFIDENCE][0]),
            "world": out[OUT_WORLD].reshape(21, 3),
            "handedness": float(out[OUT_HANDEDNESS][0]),
        }

    return handle_hand_landmark


def main():
    p = argparse.ArgumentParser(description="hailo_ipc hand-landmark server")
    p.add_argument(
        "--hef",
        type=Path,
        default=Path(__file__).resolve().parent.parent / "models" / "hand_landmark_lite.hef",
        help="Path to hand_landmark_lite.hef (default: ../models/hand_landmark_lite.hef)",
    )
    p.add_argument(
        "--socket",
        default="/tmp/hailo_ipc.sock",
        help="Unix socket path for ipc:// transport (default: /tmp/hailo_ipc.sock)",
    )
    args = p.parse_args()

    if not args.hef.exists():
        raise SystemExit(
            f"HEF not found: {args.hef}\n"
            f"Download it with:\n"
            f"  curl -o {args.hef} \\\n"
            f"    https://hailo-model-zoo.s3.eu-west-2.amazonaws.com/"
            f"ModelZoo/Compiled/v5.1.0/hailo10h/hand_landmark_lite.hef"
        )

    print(f"[hand_landmark_server] loading {args.hef}", flush=True)
    # FLOAT32 output so postproc gets dequantized keypoints directly.
    model = HailoModel(args.hef, output_format=FormatType.FLOAT32)
    print(f"[hand_landmark_server] inputs={model.input_names}  outputs={model.output_names}",
          flush=True)

    try:
        serve(args.socket, handlers={"hand_landmark": make_handler(model)})
    finally:
        model.close()


if __name__ == "__main__":
    main()
