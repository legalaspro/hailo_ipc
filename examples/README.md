# Examples

Two paired server/client examples that show the two halves of `hailo_ipc`:

| Example          | Server (Python 3.13, Hailo venv)    | Client (ROS 2 Jazzy, Python 3.12)        |
| ---------------- | ----------------------------------- | ---------------------------------------- |
| Hand landmarks   | `hand_landmark_server.py`           | `hand_landmark_client_node.py`           |
| Object detection | `object_detection_server.py`        | `object_detection_client_node.py`        |

Both clients subscribe to `/image_raw` (the `usb_cam_node_exe` default)
and call the matching handler over `ipc:///tmp/hailo_ipc.sock`. Remap with
`-r /image_raw:=<your topic>` if your camera publishes elsewhere.

## Prerequisites

1. **Bootstrap the hailo_ipc venv** — see the top-level `../README.md`.
2. **Download the HEFs** — see `../models/README.md`. You'll need:
   - `hand_landmark_lite.hef` (~3 MB, direct `curl` from S3)
   - `yolov11s.hef` (~16 MB, via `hailo-download-resources`)
3. **A running camera node** publishing a `sensor_msgs/Image` topic. Any
   ROS 2 camera driver works — see the two camera options below.

## Running

Three terminals per example. Replace `hand_landmark` with `object_detection`
for the YOLO example — same socket, same wiring.

### A) Camera

`usb_cam` works with any standard USB webcam:

```bash
ros2 run usb_cam usb_cam_node_exe --ros-args \
    -p video_device:=/dev/video0 \
    -p image_width:=640 \
    -p image_height:=480 \
    -p framerate:=30.0 \
    -p pixel_format:=mjpeg2rgb
# publishes /image_raw  (rgb8)
```

Use `/dev/video2` instead if the integrated webcam is `/dev/video0` and
your USB cam shows up as `video2` (typical on a Pi with one external cam).

### B) Hailo server (Python 3.13 venv)

```bash
cd src/hailo_ipc && source .venv/bin/activate
python examples/hand_landmark_server.py
```

### C) ROS 2 client (system Python 3.12 / ROS 2 Jazzy — no venv)

One-time, install the client side into the user site so `rclpy` can
`import hailo_ipc` (pulls in `pyzmq` + `msgpack` automatically; skips
`hailo_platform`):

```bash
pip install --user --break-system-packages -e .
```

Then in any shell with ROS 2 sourced:

```bash
source /opt/ros/jazzy/setup.bash
python3 examples/hand_landmark_client_node.py
```

If your camera publishes on a different topic, remap with
`-r /image_raw:=<your topic>`.

### Watch the annotated stream

Easiest: open `http://<pi-host>:8080/` in any browser (the client node
runs a tiny MJPEG server on port 8080 by default; pass
`-p web_port:=0` to disable, or another port to relocate).

Or via rqt:

```bash
ros2 run rqt_image_view rqt_image_view /hand_landmark_client/landmarks/image
```

## What each example demonstrates

### `hand_landmark_*`

![hand landmark live demo](assets/hand_detection.gif)

- Single-input, four-output HEF (MediaPipe hand_landmark_lite).
- Server preprocesses nothing — accepts the 224×224 UINT8 RGB tensor the
  HEF expects and lets the client deal with letterboxing/cropping. This
  matches the way `hailortcli parse-hef` describes the input.
- The handler reshapes the flat 63-long keypoint vector into `(21, 3)`
  before replying — a small post-processing step that's cheaper on the
  same machine than sending it over the wire flat.

### `object_detection_*`

- Single-input, multi-output HEF (YOLOv11s).
- Handler returns the raw HEF outputs as a `dict[name, ndarray]`. YOLO
  output decoding (anchor math, NMS) is HEF-variant-dependent and out of
  scope for `hailo_ipc` — wire it to a decoder of your choice on the
  client side.
- The client logs tensor shapes once per second so you can confirm the
  end-to-end pipe is live. It does **not** draw boxes.

## Writing your own example

A handler is just a function `(payload: dict) -> dict`. Numpy arrays in
either direction are auto-packed. The minimum viable server is six lines:

```python
from hailo_ipc import HailoModel, serve

model = HailoModel("models/your_model.hef")

def handle(payload):
    return {"out": model.infer(payload["image"])}

serve("/tmp/hailo_ipc.sock", handlers={"your_request": handle})
```

Register multiple handlers in the same `serve()` call to host more than
one model in one process — they share the VDevice and the REP loop.
