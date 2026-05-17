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
"""hailo_ipc client — minimal ZMQ REQ wrapper.

The only knowledge it carries is the wire format. No queue, no model logic,
no domain-specific state. Higher-level orchestration (action queues, ROS
publishers, etc.) belongs in the calling code.

Pure dependencies: pyzmq, msgpack, numpy. Works on Python 3.12 (ROS 2
Jazzy) without hailo_platform.

Typical use:
    with HailoClient("/tmp/hailo_ipc.sock") as c:
        reply = c.call("hand_landmark", image=frame_uint8_hwc)
        kpts = reply["keypoints"]
"""

from __future__ import annotations

from typing import Any

import zmq

from hailo_ipc.protocol import pack_request, unpack_reply


class HailoClient:
    """ZMQ REQ wrapper around hailo_ipc.protocol.

    REQ sockets get stuck after a timeout (strict send/recv alternation),
    so :meth:`call` rebuilds the socket on any ZMQ error.
    """

    def __init__(self, socket_path: str, timeout_ms: int = 10_000):
        self._ctx = zmq.Context.instance()
        self._socket_path = socket_path
        self._timeout_ms = timeout_ms
        self._sock: zmq.Socket | None = None
        self._connect()

    def _connect(self) -> None:
        self._sock = self._ctx.socket(zmq.REQ)
        # Without these, a dead server can make REQ hang forever.
        self._sock.setsockopt(zmq.RCVTIMEO, self._timeout_ms)
        self._sock.setsockopt(zmq.SNDTIMEO, self._timeout_ms)
        self._sock.setsockopt(zmq.LINGER, 0)
        self._sock.connect(f"ipc://{self._socket_path}")

    def _reset(self) -> None:
        if self._sock is not None:
            self._sock.close(linger=0)
        self._connect()

    def call(self, req_type: str, **payload: Any) -> dict:
        """Send one request, return the decoded reply dict.

        Raises ``TimeoutError`` if the request/reply did not complete in time.
        Raises ``RuntimeError`` if the server replied with status='error'.
        """
        try:
            self._sock.send(pack_request(req_type, **payload))
            reply = unpack_reply(self._sock.recv())
        except zmq.Again as e:
            self._reset()
            raise TimeoutError(
                f"hailo_ipc call timed out after {self._timeout_ms}ms"
            ) from e
        except zmq.ZMQError:
            self._reset()
            raise

        if reply.get("status") != "ok":
            raise RuntimeError(
                f"hailo_ipc server error: {reply.get('msg', 'unknown')}"
            )
        return reply

    def close(self) -> None:
        if self._sock is not None:
            self._sock.close(linger=0)
            self._sock = None
        # Don't ctx.term() — Context.instance() is process-shared.

    def __enter__(self):
        return self

    def __exit__(self, *_exc):
        self.close()
