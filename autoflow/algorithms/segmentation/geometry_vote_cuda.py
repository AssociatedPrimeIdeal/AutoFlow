"""Bounded selected-device temporal mode using the installed Torch runtime."""
from __future__ import annotations

import numpy as np

from ...task_control import check_cancelled


def vote_geometry_cuda(labels, device, *, chunk_bytes=64 * 1024 ** 2):
    if device is None or str(device).split(':', 1)[0] != 'cuda':
        return None
    import torch
    from .cuda_budget import available_cuda_memory
    from .ram_budget import ensure_ram_available
    labels = np.asarray(labels, np.int16)
    if labels.ndim != 4 or labels.shape[-1] < 1:
        raise ValueError('Geometry voting requires nonempty XYZT labels')
    if not labels.flags.c_contiguous:
        ensure_ram_available(labels.nbytes, 'temporal geometry staging')
    flat = np.ascontiguousarray(labels).reshape(-1, labels.shape[-1])
    result = np.empty(labels.shape[:3], np.int16)
    target = result.reshape(-1)
    with torch.cuda.device(device), torch.inference_mode():
        selected = torch.device('cuda', torch.cuda.current_device())
        available = available_cuda_memory(torch, selected)
        budget = min(int(chunk_bytes), max(0, available - 256 * 1024 ** 2) // 8)
        frames = flat.shape[1]
        row_bytes = frames * frames + 16 * frames + 64
        if budget < row_bytes:
            return None
        rows = max(1, budget // row_bytes)
        try:
            for first in range(0, flat.shape[0], rows):
                check_cancelled()
                last = min(flat.shape[0], first + rows)
                source = torch.from_numpy(flat[first:last]).to(selected)
                # Integer counts and explicit minimum resolve every tie,
                # including background and negative labels. CUDA torch.mode
                # does not consistently choose the lowest tied label.
                counts = (source[:, :, None] == source[:, None, :]).sum(dim=-1, dtype=torch.int32)
                maximum = counts.max(dim=1, keepdim=True).values
                candidates = torch.where(counts == maximum, source,
                                         torch.full_like(source, 32767))
                values = candidates.min(dim=1).values
                target[first:last] = values.cpu().numpy()
                del source, counts, maximum, candidates, values
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            return None
    return result
