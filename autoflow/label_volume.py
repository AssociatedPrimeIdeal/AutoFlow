"""Lossless conversion and compact storage for segmentation labels."""

import numpy as np


def checked_labels(values):
    labels = np.asarray(values)
    if labels.ndim not in (3, 4) or not labels.size:
        raise ValueError(f'Segmentation must be a nonempty XYZ or XYZT label volume, got {labels.shape}')
    if labels.dtype.kind not in 'buif':
        raise ValueError('Segmentation labels must be real integers')
    static = static_label_frame(labels)
    inspected = static if static is not None else labels
    if labels.dtype == np.int16 and inspected.min() >= 0:
        return labels
    # Validate before casting. Other stages use 0 as background and int16 IDs.
    if labels.dtype.kind == 'f':
        for frame in range(inspected.shape[3] if inspected.ndim == 4 else 1):
            values = inspected[..., frame] if inspected.ndim == 4 else inspected
            if not np.isfinite(values).all() or not np.equal(values, np.trunc(values)).all():
                raise ValueError('Segmentation labels must be finite integers')
    if inspected.min() < 0 or inspected.max() > np.iinfo(np.int16).max:
        raise ValueError('Segmentation label IDs must be in 0–32767. Remap labels explicitly before import.')
    if static is not None and labels.ndim == 4:
        return label_time_view(static.astype(np.int16, copy=False), labels.shape[3], copy=False)
    return labels.astype(np.int16, copy=False)


def static_label_frame(labels):
    if labels.ndim == 3:
        return labels
    if labels.ndim == 4 and labels.shape[3] and (labels.shape[3] == 1 or labels.strides[3] == 0):
        return labels[..., 0]
    return None


def label_time_view(labels, time_count, *, copy=True):
    """Share a static frame across time; keep real 4D labels independently editable."""
    frame = static_label_frame(labels)
    if frame is None:
        return labels.copy() if copy else labels
    if copy:
        frame = frame.copy()
    return np.broadcast_to(frame[..., None], frame.shape + (int(time_count),))
