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
"""Wire protocol for hailo_ipc — msgpack with auto numpy packing.

## Message shapes

Request (client -> server):

    {
        "v": 1,
        "type": <str>,             # which handler to dispatch to
        "payload": <dict>,         # handler-specific kwargs
    }

Reply on success (server -> client):

    {
        "v": 1,
        "status": "ok",
        ...                        # handler-defined fields, merged in flat
    }

Reply on error (server -> client):

    {
        "v": 1,
        "status": "error",
        "msg": <str>,
    }

## Payload semantics

Payload values can be any msgpack-serializable type *plus* numpy arrays
at any nesting depth. The packers handle the recursion automatically:

- `_walk_pack` descends through dicts, lists, and tuples; each numpy
  array becomes a marker dict:

      {"__np__": True, "shape": [...], "dtype": "<f4", "raw": <bytes>}

- `_walk_unpack` reverses it on the other end, so handlers and callers
  see plain `np.ndarray` objects again — no marker handling at the
  call site.
"""

from __future__ import annotations

from typing import Any

import msgpack
import numpy as np


_WIRE_VERSION = 1
_NP_MARKER = "__np__"
_RESERVED_KEYS = {"v", "status", "type", "payload", "msg"}


# ---------------------------------------------------------------------------
# NumPy <-> tuple packing
# ---------------------------------------------------------------------------


def _walk_pack(obj: Any) -> Any:
    """Recursively encode numpy arrays inside dicts/lists/tuples."""
    if isinstance(obj, np.ndarray):
        if obj.dtype.hasobject:
            raise TypeError("object-dtype numpy arrays are not supported (unsafe to serialize)")
        a = np.ascontiguousarray(obj)
        return {
            _NP_MARKER: True,
            "shape": list(a.shape),
            # dtype.str preserves byte order ("<f4") — round-trip is unambiguous.
            "dtype": a.dtype.str,
            "raw": a.tobytes(),
        }
    if isinstance(obj, dict):
        return {k: _walk_pack(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_walk_pack(x) for x in obj]
    if isinstance(obj, (np.floating, np.integer, np.bool_)):
        return obj.item()
    return obj


def _walk_unpack(obj: Any) -> Any:
    """Reverse _walk_pack: decode numpy markers back to ndarrays."""
    if isinstance(obj, dict):
        if obj.get(_NP_MARKER) is True:
            try:
                shape = tuple(obj["shape"])
                dtype = np.dtype(obj["dtype"])
                raw = obj["raw"]
            except KeyError as e:
                raise ValueError(f"bad numpy payload: missing {e.args[0]!r}") from e
            expected = int(np.prod(shape)) * dtype.itemsize
            if len(raw) != expected:
                raise ValueError(
                    f"bad numpy payload: expected {expected} bytes, got {len(raw)}"
                )
            # np.frombuffer aliases the (immutable) msgpack bytes, so the result
            # is read-only. Hailo/ORT bindings require a writeable buffer, so
            # copy once here.
            return np.frombuffer(raw, dtype=dtype).reshape(shape).copy()
        return {k: _walk_unpack(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_walk_unpack(x) for x in obj]
    return obj


def _check_version(raw: dict) -> None:
    v = raw.get("v")
    if v != _WIRE_VERSION:
        raise ValueError(f"unsupported hailo_ipc wire version: {v!r} (expected {_WIRE_VERSION})")


# ---------------------------------------------------------------------------
# Request — client -> server
# ---------------------------------------------------------------------------


def pack_request(req_type: str, **payload: Any) -> bytes:
    """Pack a request. Numpy arrays in payload are auto-encoded.

    >>> data = pack_request("hand_landmark", image=np.zeros((224,224,3), np.uint8))
    """
    return msgpack.packb(
        {
            "v": _WIRE_VERSION,
            "type": str(req_type),
            "payload": _walk_pack(payload),
        },
        use_bin_type=True,
    )


def unpack_request(data: bytes) -> tuple[str, dict]:
    """Unpack a request -> (req_type, payload_dict). Numpy arrays restored."""
    raw = msgpack.unpackb(data, raw=False)
    _check_version(raw)
    return str(raw["type"]), _walk_unpack(raw.get("payload", {}))


# ---------------------------------------------------------------------------
# Reply — server -> client
# ---------------------------------------------------------------------------


def pack_reply(**payload: Any) -> bytes:
    """Pack a success reply. Numpy arrays auto-encoded.

    Keys "v", "status", "type", "payload", "msg" are reserved and may not
    appear in `payload`.
    """
    bad = _RESERVED_KEYS & payload.keys()
    if bad:
        raise ValueError(f"reserved reply keys: {sorted(bad)}")
    body = {"v": _WIRE_VERSION, "status": "ok"}
    body.update(_walk_pack(payload))
    return msgpack.packb(body, use_bin_type=True)


def pack_error_reply(msg: str) -> bytes:
    return msgpack.packb(
        {"v": _WIRE_VERSION, "status": "error", "msg": str(msg)},
        use_bin_type=True,
    )


def unpack_reply(data: bytes) -> dict:
    """Unpack a reply dict. Caller checks `reply['status']`."""
    raw = msgpack.unpackb(data, raw=False)
    _check_version(raw)
    return _walk_unpack(raw)
