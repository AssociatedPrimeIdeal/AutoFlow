"""CUDA trilinear classification for the exact 1-mm model-geometry lattice."""
import threading
import numpy as np

_streams = threading.local()


def classify_model_logits_cuda(logits, output_shape, scale, offset, *, device=None, score_dtype=None, ready_event=None):
    """Return int16 class labels, or None when CUDA cannot hold this operation.

    The caller supplies the same diagonal affine map used by SciPy. Coordinates
    and interpolation use float64, then scores round to float32 before strict
    first-label argmax, matching the CPU geometry writer's score precision.
    """
    if device is None or str(device).split(":", 1)[0] != "cuda":
        return None
    import torch
    if not torch.cuda.is_available():
        return None
    tensor_input = torch.is_tensor(logits)
    if not tensor_input and not np.isfinite(logits).all():
        return None
    with torch.cuda.device(torch.device(device)):
        selected = torch.device("cuda", torch.cuda.current_device())
        if tensor_input and logits.is_cuda and logits.device != selected:
            return None
        shape = tuple(int(x) for x in output_shape)
        from .cuda_budget import available_cuda_memory
        free = available_cuda_memory(torch, selected)
        required = (int(np.prod(logits.shape[1:])) * 4 * 8
                    + int(np.prod(shape)) * (4 * 8 + 3 * 8 + 4 + 8)
                    + 256 * 1024 ** 2)
        if free < required:
            return None
        try:
            return _classify(logits, shape, scale, offset, torch, selected, score_dtype=score_dtype, ready_event=ready_event)
        except torch.cuda.OutOfMemoryError:
            pass
        torch.cuda.empty_cache()
        return None


def _classify(logits, shape, scale, offset, torch, device, *, score_dtype=None, ready_event=None):
    from torch.nn.functional import grid_sample
    stream = getattr(_streams, 'stream', None)
    if stream is None or stream.device != device:
        stream = torch.cuda.Stream(device=device)
        _streams.stream = stream
    # Each export thread owns a stream, so it cannot interleave its events or
    # operators into the predictor's default-stream network measurement.
    origin_stream = torch.cuda.current_stream(device)
    with torch.inference_mode(), torch.cuda.stream(stream):
        if ready_event is not None:
            stream.wait_event(ready_event)
        elif torch.is_tensor(logits) and logits.is_cuda:
            stream.wait_stream(origin_stream)
        if torch.is_tensor(logits):
            if logits.is_cuda:
                logits.record_stream(stream)
            # aminmax propagates NaNs and retains either infinity, without a
            # full classes-by-volume boolean tensor.
            low, high = torch.aminmax(logits)
            if not bool(torch.isfinite(low) & torch.isfinite(high)):
                return None
        score_dtype = torch.float32 if score_dtype is None else score_dtype
        axes = []
        for axis, size in enumerate(shape):
            coordinates = torch.arange(size, device=device, dtype=torch.float64)
            coordinates = coordinates * float(scale[axis]) + float(offset[axis])
            axes.append((coordinates + .5) * (2. / logits.shape[axis + 1]) - 1.)
        grid = torch.stack(torch.meshgrid(*axes, indexing='ij')[::-1], dim=-1)[None]
        best = labels = None
        use_fused = (score_dtype == torch.float32 and torch.is_tensor(logits)
                     and logits.is_cuda and logits.dtype in (torch.float16, torch.float32)
                     and logits.shape[0] <= 32767 and not torch.version.hip
                     and torch.cuda.get_device_capability(device)[0] >= 8)
        if use_fused:
            try:
                from .score_reduce_cuda import reduce_scores
            except ImportError:
                use_fused = False
        for first in range(0, logits.shape[0], 4):
            if torch.is_tensor(logits):
                source = logits[first:first + 4].to(device=device, dtype=torch.float64)
            else:
                source = torch.as_tensor(np.ascontiguousarray(
                    logits[first:first + 4], dtype=np.float32), device=device, dtype=torch.float64)
            scores = grid_sample(source[None], grid, mode='bilinear',
                                 padding_mode='border', align_corners=False)[0]
            if use_fused:
                if first == 0:
                    best = torch.empty(shape, device=device, dtype=torch.float32)
                    labels = torch.empty(shape, device=device, dtype=torch.int16)
                if reduce_scores(scores, first, best, labels):
                    continue
                # Prior chunks remain valid when compilation of a later
                # specialization is unavailable.
                use_fused = False
                if first == 0:
                    best = labels = None
            scores = scores.to(score_dtype)
            values, choices = scores.max(dim=0)
            choices = choices + first
            if best is None:
                best, labels = values, choices
            else:
                larger = values > best
                labels = torch.where(larger, choices, labels)
                best = torch.maximum(best, values)
        return labels.to(torch.int16).cpu().numpy()
