"""Optional fused FP32 score conversion and first-class argmax for CUDA exports."""
import logging
import subprocess

import triton
import triton.language as tl
from triton.runtime.errors import TritonError


_disabled_devices = set()


@triton.jit
def _update_scores(scores, best, labels, voxels, first, count: tl.constexpr, initial: tl.constexpr, block: tl.constexpr):
    voxel = tl.program_id(0) * block + tl.arange(0, block)
    valid = voxel < voxels
    if initial:
        value = tl.full((block,), -float("inf"), tl.float32)
        index = tl.full((block,), 0, tl.int32)
    else:
        value = tl.load(best + voxel, mask=valid, other=0.)
        index = tl.load(labels + voxel, mask=valid, other=0).to(tl.int32)
    for channel in tl.static_range(count):
        candidate = tl.load(scores + channel * voxels + voxel, mask=valid, other=0.).to(tl.float32)
        larger = candidate > value
        index = tl.where(larger, first + channel, index)
        value = tl.where(larger, candidate, value)
    tl.store(best + voxel, value, mask=valid)
    tl.store(labels + voxel, index.to(tl.int16), mask=valid)


def reduce_scores(scores, first, best, labels):
    if (scores.device in _disabled_devices or not scores.is_contiguous()
            or scores.numel() > 2**31 - 256):
        return False
    size = best.numel()
    try:
        _update_scores[(triton.cdiv(size, 256),)](scores, best, labels, size, first,
                                                  scores.shape[0], first == 0, 256)
    except (TritonError, ImportError, OSError, subprocess.SubprocessError) as exc:
        _disable_device(scores.device, exc)
        return False
    except RuntimeError as exc:
        # Missing build tools are common in binary-only installs. Unexpected
        # CUDA execution errors must still reach the existing error handler.
        if "C compiler" not in str(exc) and "active drivers" not in str(exc):
            raise
        _disable_device(scores.device, exc)
        return False
    return True


def _disable_device(device, error):
    if device not in _disabled_devices:
        logging.getLogger(__name__).info("Using PyTorch score reduction on %s: %s", device, error)
        _disabled_devices.add(device)
