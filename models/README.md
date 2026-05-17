# models/

Local HEF cache for the `hailo_ipc` examples. `.hef` files are gitignored —
this directory ships empty; you populate it yourself, one model at a time.

> The HEFs themselves are large (5–50 MB each) and version-tied to your
> runtime — checking them in would couple the repo to a HailoRT release we
> can't update from the user's side. So we keep the downloads out of git
> and pin the *versions* and *URLs* here instead.

## Versions

Hailo Model Zoo paths are tagged per HailoRT release. The examples in this
repo are tested on **HailoRT 5.1.1 → Model Zoo v5.1.0** on the Hailo-10H.
If you run a newer runtime, switch the `v5.1.0` segment in the URLs below
accordingly.

```text
HailoRT 5.1.1  ↔  https://hailo-model-zoo.s3.eu-west-2.amazonaws.com/ModelZoo/Compiled/v5.1.0/hailo10h/
HailoRT 5.2.0  ↔  …/v5.2.0/hailo10h/
HailoRT 5.3.0  ↔  …/v5.3.0/hailo10h/
```

## Two ways to fetch a HEF

### A) `hailo-download-resources` — for models registered in `hailo-apps`

If you already installed the upstream `hailo-apps` package (separate venv —
not required by `hailo_ipc` itself), the CLI can pull catalogued models by
name. `--resource-name` grabs **only** the HEF you ask for (without it you
get the whole group, ~500 MB):

```bash
hailo-download-resources --arch hailo10h \
    --group object_detection \
    --resource-type model \
    --resource-name yolov11s
```

It writes to `/usr/local/hailo/resources/models/hailo10h/<name>.hef`. Either
symlink that into this directory or pass `--hef-path` to the example script.

```bash
ln -s /usr/local/hailo/resources/models/hailo10h/yolov11s.hef \
      src/hailo_ipc/models/yolov11s.hef
```

To discover what the CLI knows about:

```bash
hailo-download-resources --arch hailo10h --list-models
```

### B) Direct `curl` from the model-zoo S3 bucket

Many HEFs live in Hailo's S3 bucket but aren't registered in `hailo-apps`
(notably `hand_landmark_lite`, which the model-zoo docs cover but the CLI
doesn't). For those, download directly into this folder:

```bash
curl -o src/hailo_ipc/models/hand_landmark_lite.hef \
    https://hailo-model-zoo.s3.eu-west-2.amazonaws.com/ModelZoo/Compiled/v5.1.0/hailo10h/hand_landmark_lite.hef
```

Before downloading something you've only seen mentioned in the GitHub docs,
HEAD-probe to confirm it exists at your runtime's version:

```bash
for ver in v5.1.0 v5.2.0 v5.3.0; do
  code=$(curl -s -o /dev/null -w "%{http_code}" -I \
    "https://hailo-model-zoo.s3.eu-west-2.amazonaws.com/ModelZoo/Compiled/$ver/hailo10h/<name>.hef")
  echo "$ver → HTTP $code"
done
```

`200` = exists; `403` = not at that version path.

### Discovery

There is no public S3 listing for either Hailo bucket. The browsable model
catalog is the GitHub model-zoo docs:

```text
https://github.com/hailo-ai/hailo_model_zoo/tree/master/docs/public_models/HAILO10H
```

For the v5.1.0-pinned snapshot:
`tree/v5.1.0/docs/public_models/HAILO10H`.

## Models used by the bundled examples

| Example                       | HEF                            | Source                                |
| ----------------------------- | ------------------------------ | ------------------------------------- |
| `hand_landmark_server.py`     | `hand_landmark_lite.hef`       | direct S3 `curl` (Option B above)     |
| `object_detection_server.py`  | `yolov11s.hef`                 | `hailo-download-resources` (Option A) |

## Inspecting a HEF

Always run this before writing a handler — it tells you the input shape,
output tensor names, and quantization parameters that the handler needs:

```bash
hailortcli parse-hef src/hailo_ipc/models/<name>.hef
```

Example output for `hand_landmark_lite.hef`:

```text
Input  hand_landmark_lite/input_layer1  UINT8  NHWC(224x224x3)
Output hand_landmark_lite/fc1  UINT8  NC(63)   # 21 keypoints × (x,y,z), pixel-space
Output hand_landmark_lite/fc2  UINT8  NC(1)    # confidence
Output hand_landmark_lite/fc3  UINT8  NC(63)   # 21 keypoints × (x,y,z), world-space
Output hand_landmark_lite/fc4  UINT8  NC(1)    # handedness
```

`HailoModel(..., output_format=FormatType.FLOAT32)` (the default) auto-
dequantizes UINT8 outputs to FLOAT32 in user-space so you don't have to
multiply by the scale + offset yourself.
