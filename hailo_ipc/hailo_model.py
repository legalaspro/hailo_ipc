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
"""Generic single-HEF wrapper around hailo_platform's modern infer API.

Use HailoRT 5.x's create_infer_model() / ConfiguredInferModel path (the legacy
VDevice.configure() + InferVStreams returns HAILO_NOT_IMPLEMENTED on the
Hailo-10H). Resources are configured once and held open for the session.

Supports any HEF: single-input single-output, single-input multi-output (e.g.
hand_landmark_lite has 4 outputs), and multi-input multi-output. Bindings and
output buffers are reused across calls.

HailoRT 5.x reports tensor shapes WITHOUT the batch dim (always 1):
    infer_model.input(name).shape  -> e.g. (224, 224, 3)
    infer_model.output(name).shape -> e.g. (63,) or (15, 20, 512)
"""

from __future__ import annotations

from pathlib import Path
from typing import Mapping

import numpy as np

from hailo_platform import FormatType, HailoSchedulingAlgorithm, VDevice


_FORMAT_TO_NUMPY = {
    FormatType.UINT8: np.uint8,
    FormatType.UINT16: np.uint16,
    FormatType.FLOAT32: np.float32,
}

_SHARED_GROUP_ID = "SHARED"


class HailoModel:
    """One HEF, one VDevice, reusable bindings + output buffers.

    Parameters
    ----------
    hef_path
        Path to the compiled .hef file.
    input_format, output_format
        Either a single ``FormatType``, a dict ``{stream_name: FormatType}``,
        or ``None``. ``None`` falls back to the format the HEF was compiled
        with — useful when you want exactly what the HEF emits (typically
        UINT8 for quantized features) and will dequantize yourself.

        **Most callers want explicit ``FormatType.FLOAT32`` on the output**,
        which makes HailoRT auto-dequantize the on-NPU INT8/UINT8 activations
        on the way out. Cheap and avoids handling scale/zero-point downstream.
    timeout_ms
        Per-inference timeout passed to ``ConfiguredInferModel.run()``.
    shared
        When True, configure the VDevice with the round-robin scheduler and a
        shared group_id. This lets multiple HailoModel instances (in this or
        other processes) coexist on the same physical NPU. When False (the
        default), the VDevice is opened exclusively — second opener gets a
        device-busy error. Use ``shared=True`` if you ever plan to run more
        than one HEF on the Pi at the same time (e.g. ACT inference + a
        perception model side by side).
    """

    def __init__(
        self,
        hef_path: str | Path,
        input_format: FormatType | Mapping[str, FormatType] | None = None,
        output_format: FormatType | Mapping[str, FormatType] | None = None,
        timeout_ms: int = 1000,
        shared: bool = False,
    ):
        self._timeout_ms = int(timeout_ms)
        self._vdevice = self._open_vdevice(shared=shared)
        self._infer_model = self._vdevice.create_infer_model(str(hef_path))

        self.input_names: list[str] = list(self._infer_model.input_names)
        self.output_names: list[str] = list(self._infer_model.output_names)

        self._input_formats = self._resolve_formats(
            input_format, self.input_names, side="input"
        )
        self._output_formats = self._resolve_formats(
            output_format, self.output_names, side="output"
        )
        for name, fmt in self._input_formats.items():
            self._infer_model.input(name).set_format_type(fmt)
        for name, fmt in self._output_formats.items():
            self._infer_model.output(name).set_format_type(fmt)

        # Configure once, keep the context open. Reconfiguring per call is ~100 ms.
        self._cm = self._infer_model.configure()
        self._configured = self._cm.__enter__()

        self._bindings = self._configured.create_bindings()
        # Preallocate output buffers; bind them once — reused across calls.
        self._output_buffers: dict[str, np.ndarray] = {}
        for name in self.output_names:
            shape = self._infer_model.output(name).shape
            dtype = _FORMAT_TO_NUMPY[self._output_formats[name]]
            buf = np.empty(shape, dtype=dtype)
            self._output_buffers[name] = buf
            self._bindings.output(name).set_buffer(buf)

        self._closed = False

    # -- inference --

    def infer(self, inputs: np.ndarray | Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
        """Run one inference. Returns {output_name: ndarray} (copies, caller-owned).

        ``inputs`` may be a bare ndarray for single-input HEFs, or a dict
        {input_name: ndarray} for multi-input HEFs.
        """
        if isinstance(inputs, np.ndarray):
            if len(self.input_names) != 1:
                raise ValueError(
                    f"HEF has {len(self.input_names)} inputs ({self.input_names}); "
                    "pass a dict {name: ndarray}"
                )
            inputs = {self.input_names[0]: inputs}

        for name in self.input_names:
            if name not in inputs:
                raise KeyError(f"missing input {name!r} (have {list(inputs)})")
            arr = inputs[name]
            expected = _FORMAT_TO_NUMPY[self._input_formats[name]]
            if arr.dtype != expected:
                raise TypeError(
                    f"input {name!r} expects {expected.__name__}, got {arr.dtype}"
                )
            self._bindings.input(name).set_buffer(np.ascontiguousarray(arr))

        self._configured.run([self._bindings], self._timeout_ms)
        # Copy: next call overwrites the preallocated buffers in-place.
        return {n: self._output_buffers[n].copy() for n in self.output_names}

    # -- lifecycle --

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            self._cm.__exit__(None, None, None)
        except Exception:
            pass
        try:
            self._vdevice.release()
        except Exception:
            pass

    def __enter__(self):
        return self

    def __exit__(self, *_exc):
        self.close()

    # -- helpers --

    @staticmethod
    def _open_vdevice(*, shared: bool) -> VDevice:
        if not shared:
            return VDevice()
        params = VDevice.create_params()
        params.scheduling_algorithm = HailoSchedulingAlgorithm.ROUND_ROBIN
        params.group_id = _SHARED_GROUP_ID
        return VDevice(params)

    def _resolve_formats(
        self,
        fmt: FormatType | Mapping[str, FormatType] | None,
        names: list[str],
        *,
        side: str,
    ) -> dict[str, FormatType]:
        """Resolve user-supplied format spec to {stream_name: FormatType}.

        - ``None`` -> peek HEF metadata per-stream (the on-NPU native format).
        - Single ``FormatType`` -> apply to every stream.
        - ``Mapping`` -> per-stream control; every stream must be present.
        """
        if fmt is None:
            return {n: self._hef_format(n, side=side) for n in names}
        if isinstance(fmt, FormatType):
            return {n: fmt for n in names}
        missing = [n for n in names if n not in fmt]
        if missing:
            raise KeyError(f"missing {side} format for streams: {missing}")
        return {n: fmt[n] for n in names}

    def _hef_format(self, name: str, *, side: str) -> FormatType:
        """Read the HEF-declared FormatType for the named input or output stream."""
        stream = self._infer_model.input(name) if side == "input" else self._infer_model.output(name)
        # `stream.format.type` is already a FormatType enum value.
        return stream.format.type
