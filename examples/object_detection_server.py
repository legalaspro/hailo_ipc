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
"""Object-detection server example for hailo_ipc.

Loads `yolov11s.hef` on a Hailo-10H and serves one handler over a Unix
socket. The handler validates the input image, runs inference, and returns
the raw output tensor(s). YOLOv11 output decoding (anchor-based or
NMS-on-HEF) is left to the client so this example stays tightly focused on
the IPC contract rather than detection postprocessing.

    request type = "object_detection"
    payload      = {"image": uint8 ndarray HWC, 640x640x3, RGB}
    reply        = {
        "outputs": {<hef_output_name>: <ndarray>, ...}  # raw, dequantized
    }

Run (in the hailo_ipc venv, Python 3.13):
    python examples/object_detection_server.py \\
        --hef models/yolov11s.hef \\
        --socket /tmp/hailo_ipc.sock

See ../models/README.md for how to download the HEF.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from hailo_platform import FormatType

from hailo_ipc import HailoModel, serve


# Standard YOLOv11s input — confirm with `hailortcli parse-hef yolov11s.hef`.
HEF_INPUT_HW = (640, 640)


def make_handler(model: HailoModel):
    """Build the per-request handler closed over the loaded model."""
    expected_shape = (HEF_INPUT_HW[0], HEF_INPUT_HW[1], 3)

    def handle_object_detection(payload: dict) -> dict:
        image = payload["image"]
        if image.shape != expected_shape:
            raise ValueError(
                f"image shape must be {expected_shape}, got {image.shape}"
            )
        if image.dtype != np.uint8:
            raise TypeError(f"image dtype must be uint8, got {image.dtype}")

        out = model.infer(image)
        # Pass raw HEF outputs through unchanged — keeps the server agnostic
        # to whether NMS is baked into this particular HEF variant.
        return {"outputs": out}

    return handle_object_detection


def main():
    p = argparse.ArgumentParser(description="hailo_ipc object-detection server")
    p.add_argument(
        "--hef",
        type=Path,
        default=Path(__file__).resolve().parent.parent / "models" / "yolov11s.hef",
        help="Path to yolov11s.hef (default: ../models/yolov11s.hef)",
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
            f"  hailo-download-resources --arch hailo10h \\\n"
            f"      --group object_detection \\\n"
            f"      --resource-type model --resource-name yolov11s\n"
            f"then symlink /usr/local/hailo/resources/models/hailo10h/yolov11s.hef "
            f"into {args.hef.parent}/."
        )

    print(f"[object_detection_server] loading {args.hef}", flush=True)
    # FLOAT32 output so postproc receives dequantized tensors.
    model = HailoModel(args.hef, output_format=FormatType.FLOAT32)
    print(f"[object_detection_server] inputs={model.input_names}  "
          f"outputs={model.output_names}", flush=True)

    try:
        serve(args.socket, handlers={"object_detection": make_handler(model)})
    finally:
        model.close()


if __name__ == "__main__":
    main()
