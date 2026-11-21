"""Metric display datasets shared by the GUI and movie renderers."""

import numpy as np
import pyvista as pv

from ..algorithms import create_uniform_grid
from ..algorithms.surfaces import _extract_surface


def tke_display_mesh(workspace, t):
    if workspace.derived.tke_array is None:
        legacy = workspace.derived.tke_volume
        if legacy is not None and not isinstance(legacy, pv.ImageData):
            legacy = legacy.cast_to_unstructured_grid().triangulate()
        return legacy
    array = np.asarray(workspace.derived.tke_array, dtype=np.float32)
    phase = min(max(0, int(t)), array.shape[3] - 1) if array.ndim == 4 else 0
    volume = array[..., phase] if array.ndim == 4 else array
    mask = workspace.segmask_binary
    if mask is not None and mask.ndim == 4:
        mask = mask[..., min(max(0, int(t)), mask.shape[3] - 1)]
    if mask is None:
        mask = workspace.segmask_3d
    if mask is None:
        mask = np.ones(volume.shape, dtype=bool)
    mask = np.asarray(mask, dtype=bool)
    # Place the measured energy at voxel centres, with a transparent padded
    # background. Volume rendering reveals interior energy instead of only
    # painting the vessel's outermost cells.
    spacing = np.asarray(workspace.resolution, dtype=float)
    grid = pv.ImageData(dimensions=np.array(volume.shape) + 2, spacing=spacing,
                        origin=np.asarray(workspace.origin) - spacing)
    grid.point_data['TKE'] = np.pad(np.where(mask & np.isfinite(volume), volume, 0.0), 1).ravel(order='F')
    return grid


def display_support_surface(mask, spacing, origin, smooth_iter=80):
    """Closed display geometry; scientific volume arrays remain unchanged."""
    mask = np.asarray(mask, dtype=bool)
    if not np.any(mask):
        return None
    spacing = np.asarray(spacing, dtype=float)
    grid = pv.ImageData(dimensions=np.array(mask.shape) + 2, spacing=spacing,
                        origin=np.asarray(origin) - 0.5 * spacing)
    grid.point_data['support'] = np.pad(mask.astype(np.float32), 1).ravel(order='F')
    surface = grid.contour([0.5], scalars='support')
    surface.clear_data()
    if smooth_iter > 0:
        surface = surface.smooth_taubin(n_iter=int(smooth_iter), pass_band=0.1)
    return surface


def sample_display_field(volume, mask, surface, spacing, origin, name):
    """Interpolate using finite supported values, without zero-background dilution."""
    if surface is None or not surface.n_points:
        return None
    volume = np.asarray(volume, dtype=np.float32)
    valid = np.asarray(mask, dtype=bool) & np.isfinite(volume)
    grid = create_uniform_grid(np.where(valid, volume, 0.0), spacing, origin=origin, name='numerator')
    grid.cell_data['weight'] = valid.astype(np.float32).ravel(order='F')
    sampled = surface.sample(grid.cell_data_to_point_data(pass_cell_data=False))
    weights = np.asarray(sampled['weight'])
    available = np.asarray(sampled['vtkValidPointMask'], dtype=bool) & (weights > 1e-6)
    values = np.full(sampled.n_points, np.nan, dtype=np.float32)
    np.divide(sampled['numerator'], weights, out=values, where=available)
    sampled.clear_data()
    sampled.point_data[name] = values
    return sampled


def active_wrap_mesh(result, t, spacing, origin, *, counts=False):
    field = result.get('wrap_count' if counts else 'wrap_mask')
    if field is None:
        return None
    arr = np.asarray(field)
    if arr.ndim == 5:
        arr = arr[..., min(max(0, int(t)), arr.shape[3] - 1), :]
    if arr.ndim == 4:
        if counts:
            # Show the signed count of the component with largest |k|. This
            # includes unwrap in any velocity direction, with x/y/z tie order.
            index = np.argmax(np.abs(arr), axis=-1)
            arr = np.take_along_axis(arr, index[..., None], axis=-1)[..., 0]
        else:
            arr = np.any(arr, axis=-1)
    name = 'wrap_count' if counts else 'wrap_mask'
    active = np.isfinite(arr) & (arr != 0)
    if not np.any(active):
        return None
    grid = create_uniform_grid(np.asarray(arr, dtype=np.float32), spacing, origin=origin, name=name)
    grid.cell_data['active'] = active.astype(np.uint8).ravel(order='F')
    return _extract_surface(grid.threshold(0.5, scalars='active', preference='cell'))


def noise_display_points(workspace, max_points=40000, *, phase=None):
    """Sparse rejected-voxel centres; zero-signal padding is omitted in 3D."""
    if workspace.pcmra_render_mask is None:
        return None
    mask = np.asarray(workspace.pcmra_render_mask, dtype=bool)
    t = int(getattr(workspace, "current_t", 0) if phase is None else phase)
    rejected = ~mask if mask.ndim == 3 else ~mask[..., min(max(t, 0), mask.shape[3] - 1)]
    values = rejected.astype(np.float32)
    if workspace.mag_raw is not None:
        magnitude = np.asarray(workspace.mag_raw)
        if mask.ndim == 4 and magnitude.ndim == 4:
            mean = np.nan_to_num(magnitude[..., min(max(t, 0), magnitude.shape[3] - 1)], nan=0.0, posinf=0.0, neginf=0.0)
        else:
            mean = np.mean(np.nan_to_num(magnitude, nan=0.0, posinf=0.0, neginf=0.0), axis=3, dtype=np.float64) if magnitude.ndim == 4 else magnitude
        if mean.shape == rejected.shape:
            threshold = float((workspace.noise_removal_result or {}).get('magnitude_threshold', 0.0))
            if threshold <= 0:
                threshold = 0.05 * float(np.max(mean))
            if threshold > 0:
                values *= np.clip(mean / threshold, 0.0, 1.0).astype(np.float32) ** 2
            else:
                values *= mean > 0
    indices = np.flatnonzero(values > 0)
    if not indices.size:
        return None
    if indices.size > max_points:
        indices = np.sort(np.random.default_rng(0).choice(indices, max_points, replace=False))
    voxels = np.column_stack(np.unravel_index(indices, rejected.shape))
    points = np.asarray(workspace.origin) + voxels * np.asarray(workspace.resolution)
    cloud = pv.PolyData(points)
    cloud.point_data['Noise mask'] = values.reshape(-1)[indices]
    return cloud


_METRIC_FIELDS = {
    "tke_volume": ("tke_array", "TKE", None),
    "pressure_gradient_volume": ("pressure_gradient_magnitude", "PressureGradient", "pressure_gradient_support_mask"),
    "relative_pressure_volume": ("relative_pressure_array", "RelativePressure", "pressure_gradient_support_mask"),
    "vorticity_magnitude_volume": ("vorticity_magnitude", "Vorticity Magnitude", "vortex_support_mask"),
    "q_criterion_volume": ("q_criterion_array", "Q-Criterion", "vortex_support_mask"),
    "swirling_strength_volume": ("swirling_strength_array", "Swirling Strength", "vortex_support_mask"),
}


def metric_display_source_key(workspace, data_key):
    """Identify the values, support and geometry needed by one metric layer."""
    from .style import configured_metric_style, render_style_settings

    ws = workspace
    derived = ws.derived
    if data_key == "wss_surface_live":
        field = tuple(id(surface) for surface in derived.wss_surfaces)
    else:
        field_name, _, support_name = _METRIC_FIELDS[data_key]
        field = (id(getattr(derived, field_name)), id(getattr(derived, support_name, None)) if support_name else None)
    mode = configured_metric_style(ws, data_key).get("mode")
    if data_key == "tke_volume":
        field += (id(derived.tke_volume),)
        if mode == "volume":
            return (mode, field, id(ws.segmask_binary), id(ws.segmask_3d), ws.segmentation.revision)
    return (field, id(ws.segmask_binary), id(ws.segmask_labels), id(ws.segmask_labels_3d),
            id(ws.segmask_3d), ws.segmentation.revision,
            repr(render_style_settings(ws).get("metric_surface", {})))


def _display_phase(array, t):
    array = np.asarray(array)
    return array[..., min(max(0, int(t)), array.shape[3]-1)] if array.ndim == 4 else array


def _display_smoothing_operator(mesh):
    from scipy.sparse import csr_matrix
    faces = mesh.faces.reshape(-1, 4)[:, 1:]
    row = np.r_[faces[:, 0], faces[:, 1], faces[:, 2], faces[:, 1], faces[:, 2], faces[:, 0]]
    col = np.r_[faces[:, 1], faces[:, 2], faces[:, 0], faces[:, 0], faces[:, 1], faces[:, 2]]
    adjacency = csr_matrix((np.ones(len(row)), (row, col)), shape=(mesh.n_points, mesh.n_points))
    degree = np.maximum(np.asarray(adjacency.sum(axis=1)).ravel(), 1.)
    return adjacency, degree


def _smooth_display_values(mesh, values, iterations, *, operator=None):
    """Smooth finite display samples, without making unavailable samples valid."""
    values = np.asarray(values, dtype=np.float32)
    valid = np.isfinite(values)
    if not iterations or not np.any(valid):
        return values
    adjacency, degree = _display_smoothing_operator(mesh) if operator is None else operator
    numerator, weight = np.where(valid, values, 0.).astype(float), valid.astype(float)
    for _ in range(int(iterations)):
        numerator = .7*numerator + .3*(adjacency@numerator)/degree
        weight = .7*weight + .3*(adjacency@weight)/degree
    result = np.full(mesh.n_points, np.nan, np.float32)
    np.divide(numerator, weight, out=result, where=valid & (weight > 1e-6))
    return result


def metric_display_mesh(workspace, data_key, t):
    """Phase-specific values on a cleaned lumen surface, with unavailable values transparent.

    Gaussian filtering, local projection and surface interpolation are display
    operations only. Quantitative arrays and their validity masks are untouched.
    """
    from scipy.ndimage import gaussian_filter
    from scipy.spatial import cKDTree
    from ..algorithms.surfaces import build_cell_mask_surface
    from ..config import DEFAULT_RENDER_STYLE_CFG
    from .style import render_style_settings, wss_display_surface

    cfg = {**DEFAULT_RENDER_STYLE_CFG["metric_surface"],
           **render_style_settings(workspace).get("metric_surface", {})}
    spacing = np.asarray(workspace.resolution, float)
    origin = np.asarray(workspace.origin, float)
    native_mask = getattr(workspace, "segmask_binary", None)
    native_mask = None if native_mask is None else _display_phase(native_mask, t).astype(bool)
    native_labels = getattr(workspace, "segmask_labels", None)
    native_labels = None if native_labels is None else _display_phase(native_labels, t)

    if data_key == "wss_surface_live":
        surfaces = workspace.derived.wss_surfaces
        if not surfaces:
            return None
        source_wall = wss_display_surface(surfaces[min(max(int(t), 0), len(surfaces)-1)])
        if source_wall is None:
            return None
        volume, support, scalar = None, native_mask, "wss"
    else:
        field, scalar, support_field = _METRIC_FIELDS[data_key]
        source = getattr(workspace.derived, field, None)
        if source is None:
            return getattr(workspace.derived, "tke_volume", None) if data_key == "tke_volume" else None
        volume = _display_phase(source, t)
        support_source = getattr(workspace.derived, support_field, None) if support_field else None
        support = _display_phase(support_source, t).astype(bool) if support_source is not None else native_mask
        if support is None:
            support = np.isfinite(volume)
        support = np.asarray(support, bool) & np.isfinite(volume)
        if native_mask is not None:
            support &= native_mask

    geometry_labels = getattr(workspace, "segmask_labels_3d", None)
    if geometry_labels is None:
        geometry_labels = getattr(workspace, "segmask_3d", None)
    temporal_geometry = geometry_labels is None
    if geometry_labels is None:
        geometry_labels = native_mask if native_mask is not None else support
    if geometry_labels is None:
        return None
    geometry_spacing = spacing
    geometry_origin = origin - .5 * spacing
    revision = int(getattr(getattr(workspace, "segmentation", None), "revision", 0))
    key = (id(geometry_labels), int(t) if temporal_geometry else -1, revision, tuple(geometry_spacing), tuple(origin),
           int(cfg["surface_smoothing_iterations"]), int(cfg["surface_taubin_iterations"]))
    cache = getattr(workspace, "_metric_display_geometry_cache", None)
    if cache is None or cache[0] != key:
        surface = build_cell_mask_surface(np.asarray(geometry_labels) > 0, geometry_spacing,
                  geometry_origin, smooth_iter=cfg["surface_smoothing_iterations"])
        if surface is None:
            return None
        surface = surface.triangulate()
        if cfg["surface_taubin_iterations"]:
            surface = surface.smooth_taubin(n_iter=cfg["surface_taubin_iterations"], pass_band=.08)
        surface.clear_data()
        workspace._metric_display_geometry_cache = (key, surface)
    else:
        surface = cache[1]
    values = np.full(surface.n_points, np.nan, np.float32)
    max_distance = float(cfg["max_projection_distance_voxels"])*float(np.max(spacing))

    if volume is None:
        raw = np.asarray(source_wall["wss"])
        if source_wall.n_points:
            k = min(4, source_wall.n_points)
            dist, indices = cKDTree(source_wall.points).query(surface.points, k=k)
            if k == 1:
                dist, indices = dist[:, None], indices[:, None]
            samples = raw[indices]
            weights = np.where(np.isfinite(samples), 1./np.maximum(dist, .03)**2, 0.)
            denominator = weights.sum(axis=1)
            available = np.isfinite(samples[:, 0]) & (dist[:, 0] <= max_distance) & (denominator > 0)
            np.divide((np.nan_to_num(samples)*weights).sum(axis=1), denominator,
                      out=values, where=available)
    elif np.any(support):
        sigma = max(0.0, float(cfg["smoothing_sigma"]))
        # Only supported voxels are sampled below. Include the Gaussian's
        # full finite support so original image-edge reflection is preserved.
        from scipy.ndimage import find_objects
        occupied_box = find_objects(support, max_label=1)[0]
        radius = int(4.0 * sigma + 0.5)
        box = tuple(slice(max(0, part.start - radius), min(size, part.stop + radius))
                    for part, size in zip(occupied_box, support.shape))
        local_support = support[box]
        smooth_weight = gaussian_filter(local_support.astype(np.float32), sigma)
        local_field = gaussian_filter(np.where(local_support, volume[box], 0.).astype(np.float32), sigma)
        filtered = np.empty(volume.shape, np.float32)
        np.divide(local_field, np.maximum(smooth_weight, 1e-6), out=filtered[box])
        lumen = native_mask if native_mask is not None else support
        cache = getattr(workspace, "_cycle_projection_cache", None)
        stamp = None
        projection = None
        if cache is not None:
            stamp = (key, int(t), max_distance, support.shape, np.packbits(support).tobytes())
            projection = cache.get(stamp)
        if projection is None:
            projection = []
            if native_labels is None or native_labels.shape != volume.shape:
                native_labels = np.broadcast_to(np.uint8(1), volume.shape)
            occupied = np.argwhere(lumen)
            if len(occupied):
                _, nearest = cKDTree(occupied*spacing+origin).query(
                    surface.points, workers=4 if surface.n_points >= 8192 else 1)
                surface_labels = native_labels[tuple(occupied[nearest].T)]
                # Scan the native volume once, then group only supported cells.
                # Re-scanning XYZ for every anatomical label dominates cold play.
                support_coordinates = np.argwhere(support)
                support_labels = native_labels[tuple(support_coordinates.T)]
                for label in np.unique(surface_labels):
                    target = np.flatnonzero(surface_labels == label)
                    coordinates = support_coordinates[support_labels == label]
                    if not len(coordinates):
                        continue
                    k = min(4, len(coordinates))
                    dist, indices = cKDTree(coordinates*spacing+origin).query(
                        surface.points[target], k=k, workers=4 if len(target) >= 8192 else 1)
                    if k == 1:
                        dist, indices = dist[:, None], indices[:, None]
                    weights = 1./np.maximum(dist, .03)**2
                    available = dist[:, 0] <= max_distance
                    sample_ids = np.ravel_multi_index(coordinates[indices[available]].transpose(2, 0, 1), volume.shape)
                    projection.append((target[available], sample_ids, weights[available]))
            if cache is not None:
                size = len(stamp[-1]) + sum(arr.nbytes for entry in projection for arr in entry)
                if cache.get("bytes", 0) + size <= 128 * 1024**2:
                    cache[stamp] = projection
                    cache["bytes"] = cache.get("bytes", 0) + size
        for target, indices, weights in projection:
            values[target] = (filtered.ravel()[indices] * weights).sum(axis=1) / weights.sum(axis=1)
    result = surface.copy(deep=True)
    operator = None
    if cfg["scalar_smoothing_iterations"] and np.any(np.isfinite(values)):
        cached_operator = getattr(workspace, '_metric_display_smoothing_cache', None)
        if cached_operator is None or cached_operator[0] != key:
            cached_operator = (key, _display_smoothing_operator(surface))
            workspace._metric_display_smoothing_cache = cached_operator
        operator = cached_operator[1]
    result.point_data[scalar] = _smooth_display_values(
        result, values, cfg["scalar_smoothing_iterations"], operator=operator)
    result.point_data["display_valid"] = np.isfinite(result.point_data[scalar]).astype(np.uint8)
    return result
