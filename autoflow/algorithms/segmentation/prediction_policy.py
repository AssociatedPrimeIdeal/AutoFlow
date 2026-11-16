"""Select temporal inference samples while retaining full-cycle model context."""
from __future__ import annotations

import numpy as np


def parse_prediction_mode(mode='all'):
    mode = str(mode or 'all').strip().lower()
    if mode not in {'all', 'peak_pcmra'}:
        raise ValueError('Prediction mode must be all or peak_pcmra')
    return mode


def prediction_frames(pcmra, mode='all'):
    mode = parse_prediction_mode(mode)
    if pcmra.ndim != 4 or pcmra.shape[-1] < 1:
        raise ValueError('PC-MRA frame selection requires a nonempty XYZ-time array')
    if mode == 'all':
        return list(range(pcmra.shape[-1])), {}
    scores = []
    for frame in range(pcmra.shape[-1]):
        values = pcmra[..., frame]
        finite = np.isfinite(values)
        scores.append(float(np.mean(values, where=finite, dtype=np.float64))
                      if np.any(finite) else -np.inf)
    if not np.any(np.isfinite(scores)):
        raise ValueError('No finite PC-MRA signal is available for frame selection')
    selected = int(np.argmax(scores))
    return [selected], dict(selected_frame=selected,
                           pcmra_frame_mean=[None if not np.isfinite(x) else x for x in scores],
                           selection='maximum finite whole-volume mean of magnitude * speed; first tie')
