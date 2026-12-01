"""Presentation of integrated trajectories without altering scientific caches."""

import numpy as np
import pyvista as pv
from functools import lru_cache
from vtkmodules.vtkFiltersCore import vtkAppendPolyData


def pathline_fixed_color(workspace, plane_index):
    """Resolve a plane colour only when quantitative scalar colours are off."""
    if int(plane_index) in workspace.pathline_colors or workspace.streamline_params.pathline_color_mode not in {'velocity', 'age', 'lifetime', 'direction'}:
        return workspace.pathline_color_for_plane(plane_index)
    return None


def pathline_render_kwargs(mesh, *, point_size=3., line_width=1.):
    """Shared lightweight particle/head/trail material for GUI and QC movies."""
    result = dict(render_points_as_spheres=True, point_size=max(1., float(point_size)),
                  render_lines_as_tubes=True, line_width=max(.25, float(line_width)), lighting=False)
    if 'PathlineRGBA' in mesh.point_data:
        result.update(scalars='PathlineRGBA', rgba=True, clim=(0, 255), show_scalar_bar=False)
    return result


def pathline_color_style(workspace, plane_index):
    """One consistent style for engine-created and interactively-created paths."""
    params = workspace.streamline_params
    mode = params.pathline_color_mode
    result = {"color": workspace.pathline_color_for_plane(plane_index),
              "scalars": None, "show_scalar_bar": False}
    if int(plane_index) in workspace.pathline_colors or mode not in {"velocity", "age", "lifetime"}:
        return result
    if mode == "lifetime":
        clim, scalar, title = (0., max(float(workspace.rr), 1.)), "TrackedLifetime_ms", "Tracked duration (ms)"
    elif mode == "age":
        clim, scalar, title = (0., max(float(workspace.rr), 1e-6)), "ParticleAge_ms", "Particle age (ms)"
    else:
        from .streamlines import automatic_streamline_clim
        mask = workspace.segmask_binary if params.pathline_seed_region == "segmentation" else None
        key = (id(workspace.flow_raw), id(mask), params.pathline_seed_region)
        cache = getattr(workspace, "_pathline_velocity_limits", {})
        if key not in cache:
            cache = {key: automatic_streamline_clim(workspace.flow_raw, mask)}
            workspace._pathline_velocity_limits = cache
        clim = workspace.render_settings.get("streamline_clim") or cache[key]
        scalar, title = "Velocity", "Velocity (m/s)"
    cmaps = workspace.render_settings.get('pathline_cmaps', {})
    plane = workspace.planes[plane_index] if 0 <= plane_index < len(workspace.planes) else None
    result.update(scalars=scalar, cmap=cmaps.get(getattr(plane, 'plane_id', ''), 'turbo'), clim=clim, show_scalar_bar=True,
                  scalar_bar_title=title, scalar_bar_cfg=dict(workspace.render_settings.get("streamline_bar_cfg", {})))
    return result


def _point_subset(mesh, indices):
    if not len(indices):
        return pv.PolyData()
    result = pv.PolyData(np.asarray(mesh.points)[indices])
    for name, values in mesh.point_data.items():
        result.point_data[name] = np.asarray(values)[indices]
    for name, values in mesh.field_data.items():
        result.field_data[name] = np.asarray(values)
    result._flow_display_source = mesh
    return result


def clip_flow_lines(mesh, minimum_cm_s=0., *, phase_min=None, phase_max=None, max_trail_length_mm=None):
    """Interpolate cut endpoints and preserve disjoint visible line pieces."""
    minimum = float(minimum_cm_s)
    if not np.isfinite(minimum) or minimum < 0:
        raise ValueError("Minimum display speed must be finite and nonnegative")
    if mesh is None or mesh.n_points == 0:
        return mesh
    tests = []
    if minimum > 0 and "Velocity" in mesh.point_data:
        tests.append((np.asarray(mesh["Velocity"], float), 1., minimum / 100.))
    if "PathlinePhase" in mesh.point_data:
        values = np.asarray(mesh["PathlinePhase"], float)
        if phase_min is not None:
            tests.append((values, 1., float(phase_min)))
        if phase_max is not None:
            tests.append((values, -1., -float(phase_max)))
    if max_trail_length_mm is not None and float(max_trail_length_mm) > 0:
        distance = np.zeros(mesh.n_points, float)
        packed = np.asarray(mesh.lines, np.int64)
        mesh_points = np.asarray(mesh.points)
        cursor = 0
        while cursor < len(packed):
            count = int(packed[cursor]); ids = packed[cursor+1:cursor+count+1]
            cursor += count+1
            if count >= 2:
                steps = np.linalg.norm(np.diff(mesh_points[ids], axis=0), axis=1)
                distance[ids] = np.r_[np.cumsum(steps[::-1])[::-1], 0.]
        tests.append((distance, -1., -float(max_trail_length_mm)))
    if not tests:
        return mesh
    point_keep = np.ones(mesh.n_points, bool)
    for values, sign, boundary in tests:
        point_keep &= np.isfinite(values) & (values * sign >= boundary - 1e-12)
    if np.all(point_keep):
        return mesh
    points = np.asarray(mesh.points, float)
    if not mesh.n_lines:
        return _point_subset(mesh, np.flatnonzero(point_keep))
    cells = mesh.GetLines()
    offsets = np.asarray(pv.convert_array(cells.GetOffsetsArray()))
    connectivity = np.asarray(pv.convert_array(cells.GetConnectivityArray()))
    lengths = np.diff(offsets)
    line_offsets = offsets[:-1][lengths >= 2]
    if not line_offsets.size:
        return _point_subset(mesh, np.flatnonzero(point_keep))
    segment_mask = np.ones(connectivity.size, dtype=bool)
    segment_mask[offsets[1:][lengths > 0] - 1] = False
    # Reject segments outside the time window before allocating interpolation
    # buffers. Keep crossings even when neither endpoint lies inside the window.
    if phase_min is not None and phase_max is not None and "PathlinePhase" in mesh.point_data:
        clock = np.asarray(mesh["PathlinePhase"], dtype=float)[connectivity]
        segment_mask[:-1] &= (clock[:-1] >= phase_min) | (clock[1:] >= phase_min)
        segment_mask[:-1] &= (clock[:-1] <= phase_max) | (clock[1:] <= phase_max)
    segment_indices = np.flatnonzero(segment_mask)
    starts = connectivity[segment_indices]
    ends = connectivity[segment_indices + 1]
    lo, hi = np.zeros(len(starts)), np.ones(len(starts))
    keep = np.all(np.isfinite(points[starts]), axis=1) & np.all(np.isfinite(points[ends]), axis=1)
    for values, sign, boundary in tests:
        first, second = values[starts]*sign, values[ends]*sign
        finite = np.isfinite(first) & np.isfinite(second)
        keep &= finite & ((first >= boundary) | (second >= boundary))
        delta = second - first
        fraction = np.divide(boundary-first, delta, out=np.zeros_like(delta), where=finite & (delta != 0))
        lo = np.maximum(lo, np.where(first < boundary, fraction, 0.))
        hi = np.minimum(hi, np.where(second < boundary, fraction, 1.))
    keep &= hi - lo > 1e-12
    selected = np.flatnonzero(keep)
    if not len(selected):
        return _point_subset(mesh, np.flatnonzero(point_keep))
    # Gaps also separate adjacent VTK polylines, whose last point has no outgoing segment.
    split = np.diff(segment_indices[selected]) != 1
    split |= (hi[selected[:-1]] < 1.) | (lo[selected[1:]] > 0.)
    group_ends = np.r_[np.flatnonzero(split), len(selected) - 1]
    lengths = np.diff(np.r_[-1, group_ends]) + 1
    group_offsets = np.r_[0, np.cumsum(lengths)]
    terminal_points = group_offsets[1:] - 1
    starts_group = np.r_[True, split]
    segment_points = np.arange(len(selected)) + np.cumsum(starts_group) - 1
    segments = np.empty(group_offsets[-1], dtype=np.intp)
    weights = np.empty(group_offsets[-1])
    segments[segment_points] = selected
    weights[segment_points] = lo[selected]
    segments[terminal_points] = selected[group_ends]
    weights[terminal_points] = hi[selected[group_ends]]
    left, right = starts[segments], ends[segments]
    lines = pv.CellArray.from_arrays(group_offsets, np.arange(len(segments)))
    result = pv.PolyData(points[left] + weights[:, None]*(points[right]-points[left]), lines=lines)
    for name, values in mesh.point_data.items():
        values = np.asarray(values)
        if np.issubdtype(values.dtype, np.floating):
            fraction = weights.reshape((-1,) + (1,)*(values.ndim-1))
            result.point_data[name] = values[left] + fraction*(values[right]-values[left])
        else:
            result.point_data[name] = values[np.where(weights < .5, left, right)]
    # A cohort born exactly at phase_max has a visible point but no positive
    # length segment yet. Retain it even when other particles have tails.
    used = np.zeros(mesh.n_points, bool)
    used[starts[selected[lo[selected] <= 1e-12]]] = True
    used[ends[selected[hi[selected] >= 1.-1e-12]]] = True
    isolated = np.flatnonzero(point_keep & ~used)
    if len(isolated):
        offset = result.n_points
        arrays = {name: np.asarray(values) for name, values in result.point_data.items()}
        result.points = np.vstack((result.points, points[isolated]))
        for name, values in mesh.point_data.items():
            result.point_data[name] = np.concatenate((arrays[name], np.asarray(values)[isolated]))
        result.verts = np.column_stack((np.ones(len(isolated), np.int64),
                                       np.arange(offset, offset+len(isolated)))).reshape(-1)
    for name, values in mesh.field_data.items():
        result.field_data[name] = np.asarray(values)
    if mesh.active_scalars_name in result.point_data:
        result.set_active_scalars(mesh.active_scalars_name)
    if mesh.active_vectors_name in result.point_data:
        result.set_active_vectors(mesh.active_vectors_name)
    result._flow_display_source = mesh
    return result


def _pathline_seed_subset(mesh, fraction):
    """Keep the same launch sites in every cohort without changing raw paths."""
    fraction = float(fraction)
    if not np.isfinite(fraction) or not 0 < fraction <= 1:
        raise ValueError('Visible seed fraction must be greater than 0 and at most 1')
    if fraction >= 1 or 'SeedId' not in mesh.point_data:
        return mesh
    cached = getattr(mesh, '_flow_seed_subset', None)
    if cached is not None and cached[0] == fraction:
        return cached[1]
    seeds = np.asarray(mesh['SeedId'])
    sites = np.unique(seeds)
    count = max(1, int(np.ceil(len(sites)*fraction)))
    chosen = np.random.default_rng(0).choice(sites, min(count, len(sites)), replace=False)
    keep = np.isin(seeds, chosen)
    ids = np.flatnonzero(keep)
    remap = np.full(mesh.n_points, -1, np.int64); remap[ids] = np.arange(len(ids))
    lines = mesh.GetLines()
    offsets = np.asarray(pv.convert_array(lines.GetOffsetsArray()))
    connectivity = np.asarray(pv.convert_array(lines.GetConnectivityArray()))
    lengths = np.diff(offsets)
    retain = lengths > 0
    retain[retain] = keep[connectivity[offsets[:-1][retain]]]
    selected_offsets = np.r_[0, np.cumsum(lengths[retain], dtype=np.int64)]
    selected_points = remap[connectivity[np.repeat(retain, lengths)]]
    cells = pv.CellArray.from_arrays(selected_offsets, selected_points)
    result = pv.PolyData(np.asarray(mesh.points)[ids], lines=cells)
    for name, values in mesh.point_data.items():
        result.point_data[name] = np.asarray(values)[ids]
    for name, values in mesh.field_data.items():
        result.field_data[name] = np.asarray(values).copy()
    mesh._flow_seed_subset = (fraction, result)
    return result


@lru_cache(maxsize=1)
def _particle_arrow():
    # The tip marks the measured current position, with the shaft behind it.
    return pv.Arrow(start=(-1., 0., 0.), direction=(1., 0., 0.), tip_length=.4,
                    tip_radius=.14, shaft_radius=.025, tip_resolution=6, shaft_resolution=6)


def _arrow_particle_heads(mesh, heads, length_mm):
    vectors = mesh.point_data.get('VelocityVector_m_s')
    if vectors is None:
        return mesh  # Old caches need regeneration before velocity arrows.
    vectors = np.asarray(vectors)
    moving = np.all(np.isfinite(vectors[heads]), axis=1) & (np.linalg.norm(vectors[heads], axis=1) > 1e-9)
    if not np.any(moving):
        return mesh
    points = _point_subset(mesh, heads[moving])
    arrows = points.glyph(orient='VelocityVector_m_s', scale=False,
                          factor=max(.01, float(length_mm)), geom=_particle_arrow())
    base = mesh.copy(deep=False)
    stationary = heads[~moving]
    base.verts = np.column_stack((np.ones(len(stationary), np.int64), stationary)).reshape(-1)
    append = vtkAppendPolyData()
    if base.n_cells:
        append.AddInputData(base)
    append.AddInputData(arrows)
    append.Update()
    result = pv.wrap(append.GetOutput()).copy(deep=False)
    for name, values in mesh.field_data.items():
        result.field_data[name] = np.asarray(values)
    if mesh.active_scalars_name in result.point_data:
        result.set_active_scalars(mesh.active_scalars_name)
    result._flow_display_source = (mesh, arrows)
    return result


def _with_tracked_lifetime(mesh, rr_ms):
    """Duration of each complete stored polyline before clipping to playback time."""
    cached = getattr(mesh, "_tracked_duration_cache", None)
    if cached is not None and cached[0] == rr_ms:
        return cached[1]
    lines = mesh.GetLines()
    offsets = np.asarray(pv.wrap(lines.GetOffsetsArray()))
    ids = np.asarray(pv.wrap(lines.GetConnectivityArray()))
    if not len(ids):
        return mesh
    times = mesh.point_data.get("ParticleAge_ms")
    if times is None:
        times = np.asarray(mesh["PathlinePhase"]) * rr_ms
    times = np.asarray(times)[ids]
    spans = np.maximum.reduceat(times, offsets[:-1]) - np.minimum.reduceat(times, offsets[:-1])
    duration = np.full(mesh.n_points, np.nan, dtype=np.float32)
    duration[ids] = np.repeat(spans, np.diff(offsets))
    result = mesh.copy(deep=False)
    result.point_data["TrackedLifetime_ms"] = duration
    mesh._tracked_duration_cache = rr_ms, result
    return result


def pathline_display(mesh, phase, *, style="history", trail_duration_ms=100., rr_ms=1000., minimum_cm_s=0., color=None,
                     seed_fraction=1., trail_length_mm=0., head_style='dot', arrow_length_mm=3., direction_color=False, lifetime_color=False):
    """Reveal full history, particle heads, or heads with finite-age tails."""
    if mesh is None or "PathlinePhase" not in mesh.point_data:
        return clip_flow_lines(mesh, minimum_cm_s)
    mesh = _pathline_seed_subset(mesh, seed_fraction)
    if lifetime_color:
        mesh = _with_tracked_lifetime(mesh, rr_ms)
    target = float(np.clip(phase, 0., 1.))
    lower = None
    if style == "trails":
        lower = target - max(float(trail_duration_ms), 0.) / max(float(rr_ms), 1e-6)
        if not bool(np.asarray(mesh.field_data.get('PeriodicRelease', [False])).reshape(-1)[0]):
            lower = max(0., lower)
    elif style == 'history' and bool(np.asarray(mesh.field_data.get('PeriodicRelease', [False])).reshape(-1)[0]):
        lower = 0.
    visible = clip_flow_lines(mesh, minimum_cm_s, phase_min=lower, phase_max=target)
    if visible is not None and visible.n_points and style == 'trails' and float(trail_length_mm) > 0:
        visible = clip_flow_lines(visible, max_trail_length_mm=trail_length_mm)
    if visible is None or not visible.n_points:
        return visible
    visible = visible.copy(deep=False)
    phases = np.asarray(visible["PathlinePhase"], float)
    heads = np.flatnonzero(np.isclose(phases, target, atol=1e-7, rtol=0))
    if bool(np.asarray(mesh.field_data.get('PeriodicRelease', [False])).reshape(-1)[0]) and 'ParticleAge_ms' in visible.point_data:
        heads = heads[np.asarray(visible['ParticleAge_ms'])[heads] < float(rr_ms)-max(1e-3, float(rr_ms)*1e-6)]
    if style == "particles":
        visible = _point_subset(visible, heads)
    elif style == "trails":
        visible.verts = np.column_stack((np.ones(len(heads), np.int64), heads)).reshape(-1)
    elif style != "history":
        raise ValueError(f"Unknown pathline display style: {style}")
    if 'ParticleAge_ms' not in visible.point_data:
        visible.point_data["ParticleAge_ms"] = np.asarray(visible["PathlinePhase"], float) * float(rr_ms)
    use_direction = direction_color and color is None and 'VelocityVector_m_s' in visible.point_data
    if use_direction or (color is not None and style in {'particles', 'trails'}):
        rgba = np.empty((visible.n_points, 4), np.uint8)
        if use_direction:
            direction = np.abs(np.nan_to_num(np.asarray(visible['VelocityVector_m_s'], dtype=float)))
            direction /= np.maximum(direction.max(axis=1, keepdims=True), 1e-12)
            rgba[:, :3] = np.rint(255 * direction).astype(np.uint8)
        else:
            rgba[:, :3] = pv.Color(color).int_rgb
        elapsed = (target-np.asarray(visible['PathlinePhase'], float))*float(rr_ms)
        fade = np.clip(1.-elapsed/max(float(trail_duration_ms), 1e-6), 0., 1.) if style == 'trails' else np.ones(visible.n_points)
        rgba[:, 3] = np.rint(255*fade).astype(np.uint8)
        visible.point_data['PathlineRGBA'] = rgba
        visible.set_active_scalars('PathlineRGBA')
    if head_style not in {'dot', 'arrow'}:
        raise ValueError(f'Unknown particle head style: {head_style}')
    if head_style == 'arrow' and style in {'particles', 'trails'}:
        current = np.flatnonzero(np.isclose(np.asarray(visible['PathlinePhase']), target, atol=1e-7, rtol=0))
        if bool(np.asarray(mesh.field_data.get('PeriodicRelease', [False])).reshape(-1)[0]):
            current = current[np.asarray(visible['ParticleAge_ms'])[current] < float(rr_ms)-max(1e-3, float(rr_ms)*1e-6)]
        visible = _arrow_particle_heads(visible, current, arrow_length_mm)
    visible._flow_display_source = mesh
    return visible
