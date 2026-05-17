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
"""ROS 2 node that subscribes to a camera image, calls the hand_landmark
server over hailo_ipc, and republishes the annotated frame. A tiny MJPEG
HTTP server (port 8080 by default) also exposes the same annotated stream
so you can preview it in a browser without rqt.

Run three terminals:
    # Terminal A — start a camera (any standard USB webcam)
    ros2 run usb_cam usb_cam_node_exe --ros-args \\
        -p video_device:=/dev/video0 \\
        -p image_width:=640 \\
        -p image_height:=480 \\
        -p pixel_format:=mjpeg2rgb

    # Terminal B — start the Hailo server (Python 3.13 venv)
    cd src/hailo_ipc && source .venv/bin/activate
    python examples/hand_landmark_server.py

    # Terminal C — start this node (ROS 2 Jazzy / Python 3.12, no venv).
    # One-time:  pip install --user --break-system-packages -e .
    source /opt/ros/jazzy/setup.bash
    python3 examples/hand_landmark_client_node.py

Then open http://localhost:8080/ in a browser to watch the annotated stream.

Subscribed:
    /image_raw  (sensor_msgs/Image)  — matches usb_cam_node_exe default;
                                       remap with -r /image_raw:=<your topic>

Published:
    ~/landmarks/image  (sensor_msgs/Image)   — annotated 480x480 RGB frame
    http://localhost:8080/                   — MJPEG preview (disable with -p web_port:=0)
"""

from __future__ import annotations

import cv2
import numpy as np
import rclpy
from cv_bridge import CvBridge
from rclpy.node import Node
from sensor_msgs.msg import Image

from hailo_ipc import HailoClient

from _web_view import MjpegStream


INFER_SIZE = 224
DISPLAY_SIZE = 480

# MediaPipe hand topology — 21 keypoints (0 = wrist, 4/8/12/16/20 = fingertips).
HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),         # thumb
    (0, 5), (5, 6), (6, 7), (7, 8),         # index
    (5, 9), (9, 10), (10, 11), (11, 12),    # middle
    (9, 13), (13, 14), (14, 15), (15, 16),  # ring
    (13, 17), (17, 18), (18, 19), (19, 20), # pinky
    (0, 17),                                # palm base
]
FINGERTIPS = {4, 8, 12, 16, 20}


def center_square_crop(frame: np.ndarray) -> np.ndarray:
    h, w = frame.shape[:2]
    side = min(h, w)
    y0, x0 = (h - side) // 2, (w - side) // 2
    return frame[y0:y0 + side, x0:x0 + side]


def draw_text(canvas: np.ndarray, text: str, org: tuple[int, int],
              color: tuple[int, int, int], scale: float = 0.8) -> None:
    """Outlined putText — black stroke + colored fill so the label stays
    readable on any background (light, dark, or busy)."""
    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(canvas, text, org, font, scale, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(canvas, text, org, font, scale, color, 2, cv2.LINE_AA)


def draw_hand(canvas: np.ndarray, kpts_xy: np.ndarray, conf: float) -> None:
    for a, b in HAND_CONNECTIONS:
        pa = tuple(kpts_xy[a].astype(int))
        pb = tuple(kpts_xy[b].astype(int))
        cv2.line(canvas, pa, pb, (255, 255, 0), 2, cv2.LINE_AA)
    for i, (x, y) in enumerate(kpts_xy):
        color = (0, 0, 255) if i in FINGERTIPS else (0, 255, 0)
        cv2.circle(canvas, (int(x), int(y)), 5, color, -1, cv2.LINE_AA)
    draw_text(canvas, f"conf={conf:.2f}", (10, 30), (255, 255, 255))


class HandLandmarkClientNode(Node):
    def __init__(self):
        super().__init__("hand_landmark_client")

        self.declare_parameter("socket", "/tmp/hailo_ipc.sock")
        self.declare_parameter("conf_threshold", 0.5)
        self.declare_parameter("timeout_ms", 2000)
        self.declare_parameter("web_port", 8080)  # 0 disables the browser preview
        sock = self.get_parameter("socket").value
        self._conf_min = float(self.get_parameter("conf_threshold").value)
        timeout_ms = int(self.get_parameter("timeout_ms").value)
        web_port = int(self.get_parameter("web_port").value)

        self._bridge = CvBridge()
        self._client = HailoClient(sock, timeout_ms=timeout_ms)
        self.get_logger().info(f"connected to hailo_ipc server at {sock}")

        self._stream = MjpegStream(port=web_port) if web_port > 0 else None
        if self._stream is not None:
            self.get_logger().info(f"browser preview: http://localhost:{web_port}/")

        # Subscribe to the standard usb_cam output; remap at launch if needed.
        self._sub = self.create_subscription(
            Image, "/image_raw", self._on_image, 10
        )
        # Republish the annotated frame so rqt_image_view can display it.
        self._pub = self.create_publisher(Image, "~/landmarks/image", 10)

    def _on_image(self, msg: Image) -> None:
        if msg.encoding in ("rgb8", "rgb"):
            frame_rgb = self._bridge.imgmsg_to_cv2(msg, desired_encoding="rgb8")
        else:
            frame_bgr = self._bridge.imgmsg_to_cv2(msg, desired_encoding="bgr8")
            frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)

        square = center_square_crop(frame_rgb)
        infer_in = cv2.resize(
            square, (INFER_SIZE, INFER_SIZE), interpolation=cv2.INTER_LINEAR
        )
        display = cv2.resize(
            square, (DISPLAY_SIZE, DISPLAY_SIZE), interpolation=cv2.INTER_LINEAR
        )

        try:
            reply = self._client.call("hand_landmark", image=infer_in)
        except RuntimeError as e:
            self.get_logger().warn(f"hailo_ipc call failed: {e}")
            return

        conf = float(reply["confidence"])
        if conf >= self._conf_min:
            kpts_xy = reply["keypoints"][:, :2] * (DISPLAY_SIZE / INFER_SIZE)
            draw_hand(display, kpts_xy, conf)
        else:
            # Amber = no detection / below threshold.
            draw_text(display, f"no hand (conf={conf:.2f})", (10, 30),
                      (60, 200, 255))

        out_msg = self._bridge.cv2_to_imgmsg(display, encoding="rgb8")
        out_msg.header = msg.header
        self._pub.publish(out_msg)

        if self._stream is not None:
            self._stream.update(display)

    def destroy_node(self):
        try:
            self._client.close()
        except Exception:
            pass
        if self._stream is not None:
            try:
                self._stream.close()
            except Exception:
                pass
        super().destroy_node()


def main(args=None):
    rclpy.init(args=args)
    node = HandLandmarkClientNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
