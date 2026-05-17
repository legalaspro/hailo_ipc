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
"""End-to-end server + client tests for hailo_ipc using stub handlers.

No HEF, no NPU, no ROS. Spawns `serve()` in a daemon thread, talks to it
through a real ipc:// socket via `HailoClient`. Covers:

  - bind -> recv -> dispatch -> handler -> send -> recv (echo)
  - handler-raised exception  -> RuntimeError on client (always-reply)
  - unknown request type      -> RuntimeError on client

Run from the package root (src/hailo_ipc):
    uv pip install --python .venv/bin/python -e ".[dev]"
    env -u PYTHONPATH .venv/bin/python -m pytest tests/test_server_client.py -v

The `env -u PYTHONPATH` strips any ROS 2 site-packages that a prior
`source /opt/ros/jazzy/setup.bash` left on PYTHONPATH; without it,
pytest's entrypoint scan tries to load ROS's launch_testing plugin
from Python 3.12 into this Python 3.13 venv and crashes.
"""

from __future__ import annotations

import os
import threading
import time

import numpy as np
import pytest

from hailo_ipc import HailoClient, serve


SOCKET = f"/tmp/hailo_ipc_test_{os.getpid()}.sock"


def _echo(payload):
    img = payload["image"]
    return {"out": img * 2, "n_pixels": int(img.size), "tag": "echoed"}


def _fail(payload):
    raise ValueError("synthetic failure")


@pytest.fixture(scope="module")
def server():
    if os.path.exists(SOCKET):
        os.remove(SOCKET)
    t = threading.Thread(
        target=serve,
        args=(SOCKET, {"echo": _echo, "fail": _fail}),
        daemon=True,
    )
    t.start()
    # serve() binds before printing "ready"; wait for the socket file.
    for _ in range(50):
        if os.path.exists(SOCKET):
            break
        time.sleep(0.05)
    else:
        raise RuntimeError("server did not bind in 2.5s")
    yield
    if os.path.exists(SOCKET):
        os.remove(SOCKET)


def test_echo_roundtrip(server):
    img = np.arange(48, dtype=np.uint8).reshape(4, 4, 3)
    with HailoClient(SOCKET, timeout_ms=2000) as c:
        r = c.call("echo", image=img)
    assert r["status"] == "ok"
    assert np.array_equal(r["out"], img * 2)
    assert r["n_pixels"] == 48
    assert r["tag"] == "echoed"


def test_handler_exception_becomes_runtimeerror(server):
    with HailoClient(SOCKET, timeout_ms=2000) as c:
        with pytest.raises(RuntimeError, match="synthetic failure"):
            c.call("fail")


def test_unknown_request_type(server):
    with HailoClient(SOCKET, timeout_ms=2000) as c:
        with pytest.raises(RuntimeError, match="unknown request type"):
            c.call("nonexistent")
