# hailo_ipc

Generic ZMQ IPC bridge for **Hailo NPU** inference.

One Python 3.13 process owns the Hailo `VDevice` and one or more compiled
`.hef` models. Other processes (ROS 2 nodes on Python 3.12, demos, downstream
apps) call inference over a Unix domain socket — no `hailo_platform` binding
needed on the client side.

Built and tested on a **Raspberry Pi 5 + Hailo-10H**, Ubuntu 24.04 noble,
HailoRT 5.1.1. Should work on any Hailo target supported by `hailo_platform`.

```
┌──────────────────────────────────┐           ┌──────────────────────────────────┐
│  Client                          │           │  Server                          │
│  any Python ≥ 3.10               │    REQ    │  Python 3.13 (hailo_platform)    │
│                                  │ ────────▶ │                                  │
│  HailoClient(sock).call(         │  msgpack  │  serve(sock, handlers)           │
│      "hand_landmark",            │           │       │                          │
│      image=frame,                │           │       ▼  dispatch on "type"      │
│  )                               │    REP    │  handler(payload) → dict         │
│       │                          │ ◀──────── │       │                          │
│       ▼                          │  msgpack  │       ▼                          │
│  reply["keypoints"]              │           │  HailoModel.infer()              │
│  reply["confidence"]             │           │       │                          │
│                                  │           │       ▼                          │
└──────────────────────────────────┘           │  Hailo NPU (PCIe)                │
                                               └──────────────────────────────────┘
                  ipc:///tmp/hailo_ipc.sock  (Unix domain socket)
```

## Why two processes?

`hailo_platform` ships only as a `.deb` built for Python 3.13 on Noble. ROS 2
Jazzy ships only on Python 3.12. Calling Hailo from inside `rclpy` therefore
needs an IPC bridge. `hailo_ipc` is that bridge: a ~200-line REQ/REP loop with
auto numpy packing.

## Layout

```
hailo_ipc/
  __init__.py        public API: HailoClient, HailoModel, serve
  protocol.py        msgpack wire format, recursive numpy pack/unpack
  hailo_model.py     generic single-HEF wrapper (multi-in / multi-out)
  server.py          REP loop with handler dispatch by request "type"
  client.py          minimal REQ wrapper (no queue logic, no model knowledge)
examples/
  README.md
  hand_landmark_server.py            (HailoModel + serve)
  hand_landmark_client_node.py       (rclpy + MJPEG browser preview)
  object_detection_server.py         (yolov11s, HailoModel + serve)
  object_detection_client_node.py    (rclpy, raw-output logger)
  _web_view.py                       (tiny MJPEG-over-HTTP helper for previews)
models/
  README.md          how to download HEFs (hailo-download-resources / S3 curl)
  .gitignore         *.hef
```

## Install (Pi 5 / Hailo-10H)

System-level setup (PCIe, kernel driver, runtime) is a one-time apt dance —
see [INSTALL.md](INSTALL.md). Once `hailortcli fw-control identify` reports
`HAILO10H`, the venv side is a single script:

```bash
cd src/hailo_ipc
./bootstrap.sh
source .venv/bin/activate
```

`bootstrap.sh` creates a Python 3.13 venv, extracts `hailo_platform` from
`python3-h10-hailort_5.1.1-1` (the .deb's apt dependency on `python3 ≥ 3.13`
breaks plain `apt install` on Noble — hence the manual extract), and
`pip install -e .` for the rest.

## Quick start — write your own server

Server side (runs in the hailo_ipc venv, Python 3.13):

```python
# my_server.py
from hailo_ipc import HailoModel, serve

model = HailoModel("models/hand_landmark_lite.hef")

def hand_landmark(payload):
    out = model.infer(payload["image"])       # uint8 HWC ndarray in
    return {
        "keypoints":  out["hand_landmark_lite/fc1"].reshape(21, 3),
        "confidence": float(out["hand_landmark_lite/fc2"][0]),
    }

serve("/tmp/hailo_ipc.sock", handlers={"hand_landmark": hand_landmark})
```

Client side (any Python ≥ 3.10 with `pyzmq` + `msgpack` + `numpy` — including
ROS 2 Jazzy on Python 3.12):

```python
# my_client.py
from hailo_ipc import HailoClient

with HailoClient("/tmp/hailo_ipc.sock") as c:
    reply = c.call("hand_landmark", image=frame_uint8_hwc)
    print(reply["keypoints"].shape, reply["confidence"])
```

Handlers receive a dict (numpy arrays already decoded) and return a dict
(numpy arrays auto-encoded). Register as many handlers as you like — one
server process can host hand landmarks, pose, and object detection
side-by-side, dispatched by the `type` string.

## Wire format

Request:

    {"v": 1, "type": <str>, "payload": <dict>}

Reply:

    {"v": 1, "status": "ok"|"error", ...}

Numpy arrays at any depth are encoded as
`{"__np__": true, "shape": [...], "dtype": "...", "raw": <bytes>}`. The
encoder/decoder live in [`protocol.py`](hailo_ipc/protocol.py) — no Hailo
dependency, imports anywhere `msgpack` + `numpy` do.

## Client-only install

`protocol.py` and `client.py` are pure Python and depend only on `pyzmq`,
`msgpack`, and `numpy`. On the ROS 2 Python 3.12 side (system Python — no
venv, because `rclpy` only lives there), install the package into the user
site:

```bash
pip install --user --break-system-packages -e .
```

`--break-system-packages` is required by PEP 668 on Ubuntu 24.04 noble; it
only suppresses the `externally-managed-environment` guard for this `pip`
call and doesn't actually touch any apt-managed package.

The `hailo_platform` binding is only pulled in by `bootstrap.sh` for the
server-side Python 3.13 venv — a normal `pip install` skips it cleanly.

## Tests

```bash
source .venv/bin/activate
uv pip install -e ".[dev]"   # one-time
uv run pytest
```

## License

Apache-2.0. See [LICENSE](LICENSE).
