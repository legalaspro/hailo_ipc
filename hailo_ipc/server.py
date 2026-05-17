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
"""hailo_ipc ZMQ REP server with handler dispatch.

A single function, ``serve(socket_path, handlers)``, runs a REP loop on a
Unix domain socket and dispatches each request to a user-provided handler keyed
on ``request['type']``. Handlers take a payload dict, return a reply dict.
Numpy arrays in both directions are auto-packed by ``protocol``.

The server never owns a model; the caller does. This keeps it generic: one
process can serve hand_landmark, another can serve ACT, with the same loop.

Example:
    from hailo_ipc import HailoModel, serve

    model = HailoModel("/usr/local/hailo/.../hand_landmark_lite.hef")

    def handle(payload):
        out = model.infer(payload["image"])
        return {
            "keypoints":  out["hand_landmark_lite/fc1"],
            "confidence": float(out["hand_landmark_lite/fc2"][0]),
        }

    serve(socket_path="/tmp/hailo_ipc.sock", handlers={"hand_landmark": handle})
"""

from __future__ import annotations

import signal
import sys
from typing import Callable, Mapping

import zmq

from hailo_ipc.protocol import pack_error_reply, pack_reply, unpack_request


Handler = Callable[[dict], dict]


def serve(
    socket_path: str,
    handlers: Mapping[str, Handler],
    *,
    poll_timeout_ms: int = 200,
) -> None:
    """Run the REP loop until SIGINT/SIGTERM. Blocking.

    Parameters
    ----------
    socket_path
        Unix socket path. Bound as ``ipc://{socket_path}``.
    handlers
        Mapping {request_type: handler_fn}. Handlers receive a payload dict
        and return a reply dict. Either dict can contain numpy arrays.
    poll_timeout_ms
        How often to check the stop flag while idle. Keeps Ctrl-C snappy.
    """
    if not handlers:
        raise ValueError("serve() requires at least one handler")

    ctx = zmq.Context.instance()
    sock = ctx.socket(zmq.REP)
    url = f"ipc://{socket_path}"
    sock.bind(url)
    print(f"[hailo_ipc] ready on {url}  handlers={list(handlers)}", flush=True)

    stop = {"flag": False}
    # signal.signal() only works in the main thread; embedders that run serve()
    # in a worker thread are expected to handle shutdown themselves.
    try:
        signal.signal(signal.SIGINT, lambda *_: stop.__setitem__("flag", True))
        signal.signal(signal.SIGTERM, lambda *_: stop.__setitem__("flag", True))
    except ValueError:
        pass

    poller = zmq.Poller()
    poller.register(sock, zmq.POLLIN)

    try:
        while not stop["flag"]:
            events = dict(poller.poll(timeout=poll_timeout_ms))
            if sock not in events:
                continue

            data = sock.recv()
            try:
                req_type, payload = unpack_request(data)
                handler = handlers.get(req_type)
                if handler is None:
                    sock.send(pack_error_reply(
                        f"unknown request type: {req_type!r} "
                        f"(known: {list(handlers)})"
                    ))
                    continue
                reply = handler(payload)
                if not isinstance(reply, dict):
                    raise TypeError(
                        f"handler for {req_type!r} returned {type(reply).__name__}, "
                        "expected dict"
                    )
                sock.send(pack_reply(**reply))
            except Exception as e:
                # REQ/REP requires a reply for every recv — never break the contract.
                sock.send(pack_error_reply(f"{type(e).__name__}: {e}"))
                print(
                    f"[hailo_ipc] handler error: {type(e).__name__}: {e}",
                    file=sys.stderr, flush=True,
                )
    finally:
        print("[hailo_ipc] shutting down", flush=True)
        sock.close(linger=0)
