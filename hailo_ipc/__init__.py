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
"""hailo_ipc — generic ZMQ IPC for Hailo NPU inference.

A thin server/client pair that lets one Python 3.13 process own a Hailo VDevice
+ HEF model(s) and expose them over a Unix socket so other processes (ROS 2
nodes on Python 3.12, demos, downstream apps) can call inference without
needing the hailo_platform binding themselves.

Public API:
    HailoModel(hef_path)              — generic single-HEF wrapper
    serve(socket, handlers)           — REP-loop server with handler dispatch
    HailoClient(socket).call(type, …) — REQ-side wire helper
"""

from hailo_ipc.client import HailoClient
from hailo_ipc.server import serve

__version__ = "0.1.0"

__all__ = ["HailoClient", "HailoModel", "serve", "__version__"]


def __getattr__(name):
    # Lazy-import HailoModel so client-only installs (system Python 3.12 for
    # ROS 2, no hailo_platform) can `from hailo_ipc import HailoClient` without
    # pulling in the NPU binding. HailoModel itself still raises ImportError
    # at first access if hailo_platform isn't available.
    if name == "HailoModel":
        from hailo_ipc.hailo_model import HailoModel
        return HailoModel
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
