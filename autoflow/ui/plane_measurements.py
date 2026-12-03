"""Plane measurements and explicit reasons for unavailable samples."""

import numpy as np
from ..core.plane_state import metric_family, metric_validity, selected_metric

_FLOW_CURVES = [
    ("flowrate_signed_mL_s", "Flowrate (mL/s)"),
    ("effective_area_mm2", "Effective Area (mm²)"),
    ("meanv_signed_cm_s_t", "Mean Velocity (cm/s)"),
    ("peakv_cm_s_t", "Peak Velocity (cm/s)"),
]
_DERIVED_CURVES = [
    ("wss_wall_mean_Pa_t", "WSS Mean (Pa)"),
    ("tke_mean_J_m3_t", "TKE Mean (J/m³)"),
    ("pressure_gradient_mag_mean_Pa_m_t", "Pressure Gradient Mean (kPa/m)"),
    ("relative_pressure_mean_Pa_t", "Relative Pressure Mean (Pa)"),
]


PLANE_CYCLE_OPTIONS = [
    ('netflow_mL_beat', 'Net Flow Magnitude (mL/beat)'),
    ('netflow_forward_mL_beat', 'Forward Volume (mL/beat)'),
    ('netflow_reverse_mL_beat', 'Reverse Volume (mL/beat)'),
    ('net_netflow_signed_mL_beat', 'Signed Net Volume (mL/beat)'),
    ('reflux_fraction', 'Reflux Fraction'),
]


def remember_unsampled_curves(workspace, index, updated, reason):
    """Keep only missing display series outside committed measurements and exports."""
    plane = workspace.planes[index]
    previous = selected_metric(workspace, index, current_only=False) or {}
    history = dict(getattr(plane, "_previous_display_curves", {}))
    for key, _label in _DERIVED_CURVES:
        if updated.get(key) is not None:
            history.pop(key, None)
        elif previous.get(key) is not None:
            history[key] = {
                key: previous[key],
                "stale_reason": previous.get("stale_reason") or reason,
                "velocity_revision": previous.get("velocity_revision", 0),
                "sample_valid_t": previous.get("sample_valid_t", []),
                "wss_wall_valid_sample_count_t": previous.get("wss_wall_valid_sample_count_t"),
            }
    plane._previous_display_curves = history


def previous_curve_metric(workspace, index, key=None):
    previous = selected_metric(workspace, index, current_only=False) or {}
    if not 0 <= index < len(workspace.planes):
        return previous
    history = getattr(workspace.planes[index], "_previous_display_curves", {})
    if key is not None:
        if previous.get(key) is None and key in history:
            return dict(history[key], _historical_curve=True)
        return previous
    return {**{k: record[k] for k, record in history.items()},
            **{k: value for k, value in previous.items() if value is not None}}


def measurement_options(metric):
    metric = metric or {}
    return _FLOW_CURVES + [(key, label) for key, label in _DERIVED_CURVES if metric.get(key) is not None]


def measurement_unavailable_reason(workspace, plane_index, metric, key):
    if not 0 <= int(plane_index) < len(workspace.planes):
        return 'Select a plane in the Browser or 3D View.'
    plane = workspace.planes[int(plane_index)]
    preview = bool(metric and metric.get('_preview'))
    original = metric if preview else plane.metrics or metric or {}
    if not metric or (not preview and original and metric_validity(plane, original) != 'current'):
        return 'Flow preview is updating. Apply fixes the plane and updates its measurements.'
    family = metric_family(key)
    if preview and family:
        return 'Derived plane measurements update after applying the draft.'
    stale = workspace.input_state.metadata.get('stale_metric_families', [])
    if family and (family in stale or original.get('field_validity', {}).get(family) == 'stale'):
        return f'{family.upper()} results are stale. Run Hemodynamics → Advanced Metrics, then update plane metrics.'
    value = metric.get(key)
    if key in dict(PLANE_CYCLE_OPTIONS) and not metric.get('cycle_integral_assessable', True):
        return 'Some cardiac phases have no retained samples. Review the ROI and measurement noise settings.'
    if value is None:
        fields = {'pressure': workspace.derived.pressure_gradient_array if key.startswith('pressure_gradient_')
                  else workspace.derived.relative_pressure_array,
                  'wss': workspace.derived.wss_surfaces, 'tke': workspace.derived.tke_array}
        field = fields.get(family)
        exists = bool(len(field)) if isinstance(field, (list, tuple)) else field is not None
        if family and not exists:
            return f'{family.upper()} is unavailable. Run Hemodynamics → Advanced Metrics for this family if supported by the input.'
        if family:
            return f'Volume {family.upper()} exists; Apply ROI or run plane metrics to sample it on this plane.'
        return 'Calculate plane metrics for this plane.'
    values = np.asarray(value, dtype=float).reshape(-1)
    if values.size and np.any(np.isfinite(values)):
        return ''
    if family == 'wss' and 'wss_wall_valid_sample_count_t' in metric:
        return 'No valid wall samples on this plane in any phase. Check the contour and WSS surface coverage.'
    if family == 'pressure':
        counts = metric.get('relative_pressure_valid_cell_count_t' if key.startswith('relative_pressure_')
                            else 'pressure_gradient_valid_cell_count_t', [])
        if len(counts) and not np.any(np.asarray(counts) > 0):
            return 'The plane ROI has no valid pressure support. Check the contour and the pressure support region.'
    return 'This plane has no finite samples for this measurement. Check the ROI in each phase.'
