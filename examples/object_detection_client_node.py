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
"""ROS 2 node that subscribes to a camera image, calls the object_detection
server over hailo_ipc, and logs the raw YOLOv11s outputs.

This example deliberately stops at "got the raw HEF outputs back" — it
does not draw bounding boxes. YOLO decoding (anchors, NMS post-process)
is HEF-variant-specific and lives outside the scope of hailo_ipc. Wire it
to your own decoder once you've confirmed the round-trip works.

Run three terminals:
    # Terminal A — start a camera (any standard USB webcam)
    ros2 run usb_cam usb_cam_node_exe --ros-args \\
        -p video_device:=/dev/video0 \\
        -p image_width:=640 \\
        -p image_height:=480 \\
        -p pixel_format:=mjpeg2rgb

    # Terminal B (Python 3.13 venv)
    cd src/hailo_ipc && source .venv/bin/activate
    python examples/object_detection_server.py

    # Terminal C (ROS 2 Jazzy / Python 3.12, no venv).
    # One-time:  pip install --user --break-system-packages -e .
    source /opt/ros/jazzy/setup.bash
    python3 examples/object_detection_client_node.py

Subscribed:
    /image_raw  (sensor_msgs/Image)  — matches usb_cam_node_exe default;
                                       remap with -r /image_raw:=<your topic>
"""

from __future__ import annotations

import cv2
import numpy as np
import rclpy
from cv_bridge import CvBridge
from rclpy.node import Node
from sensor_msgs.msg import Image

from hailo_ipc import HailoClient


INFER_HW = (640, 640)


def letterbox(frame_rgb: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    """Resize-and-pad to `size` keeping aspect ratio. Pad with gray (114)
    — matches the standard YOLO preprocessing pipeline."""
    h, w = frame_rgb.shape[:2]
    target_h, target_w = size
    scale = min(target_w / w, target_h / h)
    new_w, new_h = int(round(w * scale)), int(round(h * scale))
    resized = cv2.resize(frame_rgb, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    canvas = np.full((target_h, target_w, 3), 114, dtype=np.uint8)
    y0 = (target_h - new_h) // 2
    x0 = (target_w - new_w) // 2
    canvas[y0:y0 + new_h, x0:x0 + new_w] = resized
    return canvas


class ObjectDetectionClientNode(Node):
    def __init__(self):
        super().__init__("object_detection_client")

        self.declare_parameter("socket", "/tmp/hailo_ipc.sock")
        self.declare_parameter("timeout_ms", 2000)
        self.declare_parameter("log_every_n", 30)  # ~once per second @ 30 fps
        sock = self.get_parameter("socket").value
        timeout_ms = int(self.get_parameter("timeout_ms").value)
        self._log_every = int(self.get_parameter("log_every_n").value)

        self._bridge = CvBridge()
        self._client = HailoClient(sock, timeout_ms=timeout_ms)
        self._frame_idx = 0
        self.get_logger().info(f"connected to hailo_ipc server at {sock}")

        self._sub = self.create_subscription(
            Image, "/image_raw", self._on_image, 10
        )

    def _on_image(self, msg: Image) -> None:
        if msg.encoding in ("rgb8", "rgb"):
            frame_rgb = self._bridge.imgmsg_to_cv2(msg, desired_encoding="rgb8")
        else:
            frame_bgr = self._bridge.imgmsg_to_cv2(msg, desired_encoding="bgr8")
            frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)

        infer_in = letterbox(frame_rgb, INFER_HW)

        try:
            reply = self._client.call("object_detection", image=infer_in)
        except RuntimeError as e:
            self.get_logger().warn(f"hailo_ipc call failed: {e}")
            return

        self._frame_idx += 1
        if self._frame_idx % self._log_every == 0:
            self._log_outputs(reply["outputs"])

    def _log_outputs(self, outputs: dict) -> None:
        lines = ["YOLOv11s outputs:"]
        for name, arr in outputs.items():
            lines.append(
                f"  {name:<40s} shape={list(arr.shape)} dtype={arr.dtype} "
                f"min={float(arr.min()):+.3f} max={float(arr.max()):+.3f}"
            )
        self.get_logger().info("\n".join(lines))

    def destroy_node(self):
        try:
            self._client.close()
        except Exception:
            pass
        super().destroy_node()


def main(args=None):
    rclpy.init(args=args)
    node = ObjectDetectionClientNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
