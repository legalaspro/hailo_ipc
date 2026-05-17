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
"""Wire-format tests for hailo_ipc.protocol.

No socket, no threads. Covers:

  - pack/unpack round-trip with nested numpy arrays and mixed dtypes
  - unpacked arrays are writeable (the .copy() regression in protocol.py)
  - reply envelope carries status="ok" alongside payload fields

Run from the package root (src/hailo_ipc):
    env -u PYTHONPATH .venv/bin/python -m pytest tests/test_protocol.py -v
"""

from __future__ import annotations

import numpy as np

from hailo_ipc.protocol import pack_reply, pack_request, unpack_reply, unpack_request


def test_protocol_roundtrip_nested_numpy():
    img = np.arange(48, dtype=np.uint8).reshape(4, 4, 3)
    state = np.array([1.0, 2.0, 3.0], dtype=np.float32)
    data = pack_request("t", image=img, state=state,
                        meta={"inner": img}, n=42)
    req_type, payload = unpack_request(data)
    assert req_type == "t"
    assert np.array_equal(payload["image"], img)
    assert payload["image"].dtype == np.uint8
    assert np.array_equal(payload["state"], state)
    assert payload["state"].dtype == np.float32
    assert np.array_equal(payload["meta"]["inner"], img)
    assert payload["n"] == 42


def test_protocol_unpacked_arrays_are_writeable():
    """Regression: np.frombuffer on msgpack bytes returns a read-only view;
    Hailo and ORT bindings reject those, so protocol.py copies once. Don't
    regress."""
    img = np.arange(12, dtype=np.uint8).reshape(2, 2, 3)
    _, payload = unpack_request(pack_request("t", image=img))
    assert payload["image"].flags.writeable


def test_protocol_reply_ok_status():
    out = pack_reply(keypoints=np.arange(6, dtype=np.float32), confidence=0.93)
    r = unpack_reply(out)
    assert r["status"] == "ok"
    assert abs(r["confidence"] - 0.93) < 1e-9
    assert np.array_equal(r["keypoints"], np.arange(6, dtype=np.float32))
