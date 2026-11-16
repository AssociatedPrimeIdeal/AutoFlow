"""Resample native FP32 maps into a sequential-consumer CUDA input window."""
from __future__ import annotations

import numpy as np

from ...task_control import check_cancelled


class CudaResampledWindow:
    """Keep the native maps on CPU and only the current model-grid window on GPU.

    The returned tensor is valid until the next call to assemble(). Callers must
    consume it synchronously and must not retain an independent sample tensor.
    All resampling arithmetic is delegated to the selected nnUNet resampler.
    """

    def __init__(self, sources, output_shape, original_spacing, target_spacing,
                 device, resample, *, batch_size=None, global_channels=12,
                 temporal_features=5):
        self.sources = sources
        self.output_shape = tuple(int(x) for x in output_shape)
        self.original_spacing = original_spacing
        self.target_spacing = target_spacing
        self.device = device
        self.resample = resample
        self.batch_size = max(1, int(batch_size or len(sources)))
        self._oom_batch_limit = self.batch_size
        self.max_actual_batch = 0
        self.global_channels = int(global_channels)
        self.temporal_features = int(temporal_features)
        self._data = None
        self._keys = None
        self.native_maps_uploaded = 0
        self.maps_resampled = 0
        self.batches = 0
        self.oom_retries = 0
        self.last_maps_resampled = 0

    def assemble(self, indices):
        import torch

        keys = tuple(int(i) for i in indices)
        if not keys or min(keys) < 0 or max(keys) >= len(self.sources):
            raise ValueError('CUDA temporal window received invalid source indices')
        shape = (len(keys),) + self.output_shape
        initial_count = self.maps_resampled
        with torch.cuda.device(self.device), torch.inference_mode():
            selected = torch.device('cuda', torch.cuda.current_device())
            if (self._data is None or tuple(self._data.shape) != shape
                    or self._data.device != selected):
                self._data = torch.empty(shape, dtype=torch.float32, device=selected)
                self._keys = None
            previous = self._keys
            base, step = self.global_channels, self.temporal_features
            shifted = (previous is not None and len(keys) >= base + step
                       and keys[:base] == previous[:base]
                       and keys[base:-step] == previous[base + step:])
            if shifted:
                # Each source/destination pair is disjoint; update left to right.
                for first in range(base, len(keys) - step, step):
                    self._data[first:first + step].copy_(
                        self._data[first + step:first + 2 * step])
                position = len(keys) - step
            else:
                position = 0
            while position < len(keys):
                check_cancelled()
                from .cuda_budget import available_cuda_memory
                from .ram_budget import ensure_ram_available
                native_bytes = int(self.sources[0].nbytes)
                output_bytes = int(np.prod(self.output_shape)) * 4
                # Exports from the previous phase may still be live. Recompute
                # scratch headroom rather than treating the initial batch as a
                # per-thread memory allowance. Keep 256 MiB for allocator noise.
                available = available_cuda_memory(torch, selected) - 256 * 1024 ** 2
                cuda_count = max(1, available // (native_bytes + 2 * output_bytes))
                ram = ensure_ram_available(operation='native CUDA window')
                host_count = ram['available_bytes'] // max(1, 2 * native_bytes)
                if host_count < 1:
                    ensure_ram_available(2 * native_bytes, 'native CUDA window')
                count = min(self.batch_size, self._oom_batch_limit, int(cuda_count),
                            max(1, int(host_count)), len(keys) - position)
                prepared = part = host = None
                try:
                    host = np.ascontiguousarray(np.stack(
                        [self.sources[k] for k in keys[position:position + count]],
                        axis=0), dtype=np.float32)
                    prepared = torch.from_numpy(host).to(device=selected)
                    self.native_maps_uploaded += count
                    part = self.resample(prepared, self.output_shape,
                                         self.original_spacing, self.target_spacing)
                    if (not torch.is_tensor(part) or part.device != selected
                            or part.dtype != torch.float32
                            or tuple(part.shape) != (count,) + self.output_shape):
                        raise RuntimeError('Native-window resampling must retain FP32 CUDA output')
                    self._data[position:position + count].copy_(part)
                except torch.cuda.OutOfMemoryError:
                    prepared = part = host = None
                    self.oom_retries += 1
                    if count == 1:
                        raise
                    self._oom_batch_limit = max(1, count // 2)
                    torch.cuda.empty_cache()
                    continue
                self.maps_resampled += count
                self.batches += 1
                self.max_actual_batch = max(self.max_actual_batch, count)
                position += count
                del prepared, part, host
            self._keys = keys
            self.last_maps_resampled = self.maps_resampled - initial_count
            return self._data

    def summary(self):
        source_voxels = int(np.prod(self.sources[0].shape))
        return dict(
            sample_assembly='cuda_resampled_window',
            native_source_shape=list(self.sources[0].shape),
            model_shape=list(self.output_shape),
            input_dtype='float32',
            native_maps_uploaded=self.native_maps_uploaded,
            native_upload_bytes=self.native_maps_uploaded * source_voxels * 4,
            resampled_maps=self.maps_resampled,
            resampled_maps_this_sample=self.last_maps_resampled,
            resampling_batches=self.batches,
            resample_batch=self.batch_size,
            max_actual_resample_batch=self.max_actual_batch,
            resample_oom_retries=self.oom_retries,
            avoided_host_pool_bytes=len(self.sources) * int(np.prod(self.output_shape)) * 4,
        )

    def close(self):
        self._data = None
        self._keys = None
