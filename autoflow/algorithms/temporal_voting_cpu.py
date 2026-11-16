"""Bounded-memory exact temporal mode for compact integer label spaces."""

import numpy as np


def vote_labels_histogram_cpu(labels, *, chunk_bytes=32 * 1024 ** 2):
    """Return int16 temporal modes, or None for unusually wide label ranges.

    Background participates and argmax keeps the lowest label on a tie. A
    separate histogram per voxel avoids scanning the full 4-D array once per
    class. Wide label ranges retain the caller's original streaming fallback.
    Both contiguous arrays and spatially strided views use bounded chunks.
    """
    labels = np.asarray(labels, dtype=np.int16)
    if labels.ndim != 4 or not labels.size:
        raise ValueError("Temporal histogram voting requires nonempty XYZT labels")
    low, high = int(labels.min()), int(labels.max())
    label_count = high - low + 1
    if label_count > 256:
        return None
    frames = int(labels.shape[3])
    # Include the encoded input, int64 histogram, and small index/output arrays.
    bytes_per_voxel = 8 * (frames + label_count + 6)
    chunk = max(1, min(65_536, int(chunk_bytes) // bytes_per_voxel))
    spatial_shape = labels.shape[:3]
    voxels = int(np.prod(spatial_shape))
    result = np.empty(spatial_shape, dtype=np.int16)
    output = result.reshape(-1)
    flat = labels.reshape(voxels, frames) if labels.flags.c_contiguous else None
    for first in range(0, voxels, chunk):
        last = min(first + chunk, voxels)
        if flat is None:
            coordinates = np.unravel_index(np.arange(first, last), spatial_shape)
            encoded = labels[coordinates].astype(np.int64)
        else:
            encoded = flat[first:last].astype(np.int64)
        encoded -= low
        encoded += np.arange(last - first, dtype=np.int64)[:, None] * label_count
        counts = np.bincount(encoded.reshape(-1), minlength=(last - first) * label_count)
        output[first:last] = counts.reshape(last - first, label_count).argmax(axis=1) + low
    return result
