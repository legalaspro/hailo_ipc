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
"""Tiny MJPEG-over-HTTP helper for the example ROS 2 client nodes.

    stream = MjpegStream(port=8080)
    stream.update(rgb_frame)             # call from any thread

Then browse to http://localhost:8080/ to watch the annotated stream.
"""

from __future__ import annotations

import http.server
import socketserver
import threading
import time
from typing import Optional

import cv2
import numpy as np


_PAGE = (
    b'<!doctype html><body style="margin:0;background:#000">'
    b'<img src="/stream.mjpg" style="display:block;margin:auto;max-height:100vh"/>'
    b'</body>'
)


class _Server(socketserver.ThreadingTCPServer):
    # Subclass instead of mutating ThreadingTCPServer globally.
    allow_reuse_address = True
    daemon_threads = True


class MjpegStream:
    """One MJPEG endpoint serving the latest update()'d frame.
    """

    def __init__(
        self,
        port: int = 8080,
        jpeg_quality: int = 80,
        host: str = "0.0.0.0",
    ):
        self._latest: Optional[bytes] = None
        self._lock = threading.Lock()
        self._jpeg_quality = int(jpeg_quality)
        outer = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, *_a, **_kw):
                pass  # silence access logs

            def do_GET(self):
                if self.path in ("/", "/index.html"):
                    self.send_response(200)
                    self.send_header("Content-Type", "text/html")
                    self.send_header("Content-Length", str(len(_PAGE)))
                    self.end_headers()
                    self.wfile.write(_PAGE)
                    return
                if self.path != "/stream.mjpg":
                    self.send_error(404)
                    return
                self.send_response(200)
                self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
                self.send_header("Cache-Control", "no-cache")
                self.end_headers()
                last = None
                try:
                    while True:
                        with outer._lock:
                            frame = outer._latest
                        if frame is None or frame is last:
                            time.sleep(0.02)
                            continue
                        self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: ")
                        self.wfile.write(str(len(frame)).encode())
                        self.wfile.write(b"\r\n\r\n")
                        self.wfile.write(frame)
                        self.wfile.write(b"\r\n")
                        last = frame
                except (BrokenPipeError, ConnectionResetError):
                    pass  # client closed the tab

        self._server = _Server((host, int(port)), Handler)
        self._thread = threading.Thread(
            target=self._server.serve_forever, daemon=True
        )
        self._thread.start()

    def update(self, frame_rgb: np.ndarray) -> None:
        """Encode and stash the latest frame. Non-blocking; safe from any thread."""
        bgr = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)
        ok, buf = cv2.imencode(
            ".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), self._jpeg_quality]
        )
        if ok:
            with self._lock:
                self._latest = buf.tobytes()

    def close(self) -> None:
        """Stop the HTTP server and release the bound port."""
        try:
            self._server.shutdown()
        finally:
            self._server.server_close()
