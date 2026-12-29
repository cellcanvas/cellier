"""Whether this GPU can blend 32-bit float textures, as splats do.

They blend the sums behind their colours and depth weights.

Blending into ``rgba32float`` is not in the WebGPU standard's defaults.  In
wgpu it takes a device feature, and a GPU that supports it for that format.
Without either, splats add those with atomics instead: the same picture,
up to 7 times slower.

Verified against wgpu 0.31.0 (wgpu-native 27.0.4).
"""

from __future__ import annotations

import logging
import weakref

import wgpu
from pygfx.renderers.wgpu.engine.shared import get_shared

_LOGGER = logging.getLogger(__name__)

#: The feature: each texture format may do what the adapter supports.
FEATURE: str = "texture-adapter-specific-format-features"

#: The format of a layer: a weighted colour, and its weight.
FORMAT: str = wgpu.TextureFormat.rgba32float

#: Bytes of a layer per pixel.
BYTES_PER_LAYER: int = 16

_ADD = {"operation": "add", "src_factor": "one", "dst_factor": "one"}

_PROBE_WGSL = """
@vertex fn vs_main() -> @builtin(position) vec4f { return vec4f(0.0); }
@fragment fn fs_main() -> @location(0) vec4f { return vec4f(1.0); }
"""

#: What each device can do, found once.
_LAYERS: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()


def request_feature() -> None:
    """Ask for the feature on the device that is about to be made.

    Does nothing when the shared device exists already, or when its adapter
    has no such feature.  Called where Cellier first needs a device, not on
    import, so that a program can still choose its adapter after importing.
    """
    # Private: the public ``preconfigure_default_device`` takes the names of
    # the WebGPU standard alone, and this feature is wgpu-native's own.
    try:
        helper = wgpu.utils.device.helper
        if helper._the_device is not None:
            return
        wanted = helper._device_kwargs.setdefault("required_features", set())
        if FEATURE in wanted:
            return
        settings = dict(helper._adapter_kwargs)
        adapter = settings.pop("adapter", None)
        if adapter is None:
            adapter = wgpu.gpu.request_adapter_sync(**settings)
        if FEATURE in adapter.features:
            wanted.add(FEATURE)
    except Exception as error:
        # Only a faster way is lost.  A missing GPU is reported by whoever
        # makes the device.
        _LOGGER.debug("float blending is not requested: %s", error)


def blend_layers() -> int:
    """How many `FORMAT` layers one pass can blend into; 0 for not at all."""
    device = get_shared().device
    if device not in _LAYERS:
        _LAYERS[device] = _find_layers(device)
    return _LAYERS[device]


def _find_layers(device: wgpu.GPUDevice) -> int:
    if FEATURE not in device.features:
        return 0
    # The feature allows what the adapter supports, which need not be this.
    module = device.create_shader_module(code=_PROBE_WGSL)
    try:
        device.create_render_pipeline(
            layout="auto",
            vertex={"module": module, "entry_point": "vs_main"},
            primitive={"topology": "triangle-list"},
            fragment={
                "module": module,
                "entry_point": "fs_main",
                "targets": [
                    {"format": FORMAT, "blend": {"color": _ADD, "alpha": _ADD}}
                ],
            },
        )
    except wgpu.GPUError as error:
        _LOGGER.debug("this GPU does not blend %s: %s", FORMAT, error)
        return 0
    limits = device.limits
    return min(
        limits["max-color-attachments"],
        limits["max-color-attachment-bytes-per-sample"] // BYTES_PER_LAYER,
    )
