import numpy as np
import pyvista as pv

from .flow_seeding import volume_seed_domain, volume_seed_points
from ..task_control import TaskCancelled, check_cancelled

from .surfaces import (
    _build_branch_grid,
    create_uniform_grid,
    create_uniform_vector,
    extract_plane_cross_section,
)


_AUTOMATIC_CLIM_PERCENTILE = 99.0


def automatic_streamline_clim(flow_xyzt3, mask=None):
    """Return a robust, all-phase velocity range in m/s for streamline colors."""
    if flow_xyzt3 is None:
        return (0.0, 1.0)
    flow = np.asarray(flow_xyzt3, dtype=np.float32)
    if flow.ndim != 5 or flow.shape[-1] != 3:
        return (0.0, 1.0)

    vectors = None
    if mask is not None:
        mask_arr = np.asarray(mask, dtype=bool)
        if mask_arr.shape == flow.shape[:4]:
            vectors = flow[mask_arr]
        elif mask_arr.shape == flow.shape[:3]:
            vectors = flow[mask_arr].reshape(-1, 3)
        elif mask_arr.ndim == 4 and mask_arr.shape[:3] == flow.shape[:3] and mask_arr.shape[3] == 1:
            vectors = flow[np.broadcast_to(mask_arr, flow.shape[:4])]
    if vectors is None:
        vectors = flow.reshape(-1, 3)
    vectors = np.asarray(vectors, dtype=np.float32).reshape(-1, 3)
    if vectors.size == 0:
        return (0.0, 1.0)
    vectors = vectors[np.all(np.isfinite(vectors), axis=1)]
    if vectors.size == 0:
        return (0.0, 1.0)

    speed_sq = np.einsum("ij,ij->i", vectors, vectors, optimize=True)
    speed_cm_s = np.sqrt(speed_sq)
    speed_limit = float(
        np.percentile(speed_cm_s, _AUTOMATIC_CLIM_PERCENTILE)
    ) / 100.0
    if speed_limit <= 0.0 and np.any(speed_cm_s > 0.0):
        speed_limit = float(np.max(speed_cm_s)) / 100.0
    if not np.isfinite(speed_limit) or speed_limit <= 0.0:
        speed_limit = 1.0
    return (0.0, max(speed_limit, 1e-6))


def _set_streamline_velocity_scalar(streamlines):
    """Color streamlines by the magnitude of the vector used by the tracer."""
    if streamlines is None or "vector" not in streamlines.point_data:
        return streamlines
    vectors = np.asarray(streamlines.point_data["vector"], dtype=np.float32)
    streamlines.point_data["Velocity"] = np.linalg.norm(
        vectors, axis=1
    ).astype(np.float32, copy=False)
    streamlines.set_active_scalars("Velocity")
    return streamlines


def generate_seed_points(mask_3d, spacing, origin, ratio=0.02, rng_seed=0,
                         min_seeds=50, *, distribution="random", grid_spacing_mm=0.,
                         seed_mode="ratio", seed_count=1000):
    return volume_seed_points(mask_3d, spacing, origin, distribution=distribution,
        grid_spacing_mm=grid_spacing_mm, mode=seed_mode, count=seed_count,
        ratio=ratio, min_seeds=min_seeds, rng_seed=rng_seed)


def _crop_vector_domain_to_mask(flow_t, mask_3d, spacing, origin, padding=1):
    mask = np.asarray(mask_3d, dtype=bool)
    occupied = np.where(mask)
    if not occupied[0].size:
        return np.asarray(flow_t), mask, np.asarray(origin, dtype=float).reshape(3)
    pad = max(int(padding), 0)
    lo = np.array([max(int(np.min(axis_values)) - pad, 0) for axis_values in occupied], dtype=int)
    hi = np.array([
        min(int(np.max(axis_values)) + pad + 1, int(mask.shape[axis]))
        for axis, axis_values in enumerate(occupied)
    ], dtype=int)
    spatial_slices = tuple(slice(int(lo[axis]), int(hi[axis])) for axis in range(3))
    cropped_origin = (
        np.asarray(origin, dtype=float).reshape(3)
        + lo.astype(float) * np.asarray(spacing, dtype=float).reshape(3)
    )
    return np.asarray(flow_t)[spatial_slices], mask[spatial_slices], cropped_origin


def generate_streamlines_at_t(flow_xyzt3, t, seeds, spacing, origin, mask_3d=None,
                              max_steps=200, terminal_speed=0.01,
                              seed_ratio=0.1, min_seeds=50, rng_seed=0, *,
                              seed_region=None, noise_keep=None, seed_distribution="random",
                              grid_spacing_mm=0., seed_mode="ratio", seed_count=1000,
                              integration_step_mm=None, return_seed_count=False,
                              integration_backend="auto"):
    def finish(mesh, count=0):
        if mesh is not None:
            mesh.field_data["SeedCount"] = np.asarray([count], np.int64)
        return (mesh, count) if return_seed_count else mesh
    flow_arr = np.asarray(flow_xyzt3)
    if flow_arr.ndim != 5 or flow_arr.shape[-1] != 3:
        raise ValueError(f"flow must be XYZT3, got {flow_arr.shape}")
    if mask_3d is None and seed_region is None:
        return finish(None)
    mask_arr = (volume_seed_domain(flow_arr, seed_region, segmentation=mask_3d,
                                  noise_keep=noise_keep, phase=t)
                if seed_region is not None else np.asarray(mask_3d))
    if mask_arr.ndim != 3 or tuple(mask_arr.shape) != tuple(flow_arr.shape[:3]):
        raise ValueError(
            f"mask_3d must match flow spatial shape {flow_arr.shape[:3]}, got {mask_arr.shape}"
        )
    if not 0 <= int(t) < int(flow_arr.shape[3]):
        raise ValueError(f"time index {t} is outside 0..{flow_arr.shape[3] - 1}")
    flow_t, mask_work, work_origin = _crop_vector_domain_to_mask(
        flow_arr[..., int(t), :],
        mask_arr,
        spacing,
        origin,
    )
    flow_t = np.asarray(flow_t, dtype=np.float32)
    velocity = create_uniform_vector(
        flow_t[..., 0] / 100.0,
        flow_t[..., 1] / 100.0,
        flow_t[..., 2] / 100.0,
        spacing, origin=work_origin)
    mesh = create_uniform_grid(mask_work, spacing, origin=work_origin)
    mesh = mesh.threshold(0.1)
    if mesh.n_points == 0:
        return finish(None)
    volume = mesh.sample(velocity)
    volume.set_active_scalars('Velocity')
    if volume.points.shape[0] == 0:
        return finish(None)
    if seeds is None or len(seeds) == 0:
        seeds = generate_seed_points(
            mask_arr,
            spacing,
            origin,
            ratio=seed_ratio,
            rng_seed=int(rng_seed) + (int(t) if seed_region is None else 0),
            min_seeds=min_seeds,
            distribution=seed_distribution, grid_spacing_mm=grid_spacing_mm,
            seed_mode=seed_mode, seed_count=seed_count,
        )
    source = np.asarray(seeds, dtype=float)
    if source.size == 0:
        return finish(None)
    options = {}
    if integration_step_mm is not None:
        step = float(integration_step_mm)
        if not np.isfinite(step) or step <= 0:
            raise ValueError("Integration step (mm) must be positive or auto")
        options.update(step_unit="l", initial_step_length=step)
    backend = str(integration_backend).strip().lower()
    if backend not in {"auto", "cuda", "vtk"}:
        raise ValueError("Integration backend must be auto, cuda or vtk")
    fallback = None
    if backend != "vtk":
        try:
            from .streamlines_cuda import trace_sampled_volume
            sl = trace_sampled_volume(
                volume, source, mask_work.shape, np.asarray(spacing, float), work_origin,
                max_steps=max_steps, terminal_speed=terminal_speed,
                integration_step_mm=integration_step_mm)
        except TaskCancelled:
            raise
        except Exception as exc:
            if backend == "cuda":
                raise RuntimeError(f"CUDA streamline integration failed: {exc}") from exc
            fallback = f"{type(exc).__name__}: {exc}"
        else:
            if sl is not None:
                sl.field_data["IntegrationBackend"] = ["cuda"]
            return finish(sl, len(source))
    sl = volume.streamlines_from_source(
        vectors='vector',
        source=source,
        integrator_type=4,
        max_steps=int(max_steps),
        terminal_speed=float(terminal_speed),
        compute_vorticity=False,
        **options,
    )
    if sl is None or sl.n_points == 0:
        return finish(None, len(source))
    sl.field_data["IntegrationBackend"] = ["vtk"]
    if fallback is not None:
        sl.field_data["IntegrationFallbackReason"] = [fallback]
    return finish(_set_streamline_velocity_scalar(sl), len(source))


def _plane_seeds(mask_3d, plane, spacing, origin, seed_ratio, min_seeds,
                 rng_seed, branch_labels_3d=None, t=0, max_seeds=None,
                 seed_mode="ratio"):
    if mask_3d is None:
        return None
    mask = np.asarray(mask_3d, dtype=bool)
    if mask.ndim != 3 or any(int(size) <= 0 for size in mask.shape):
        raise ValueError(f"plane seed mask must be a non-empty 3D array, got {mask.shape}")
    if not np.any(mask):
        return None
    spacing_arr = np.asarray(spacing, dtype=float).reshape(-1)
    origin_arr = np.asarray(origin, dtype=float).reshape(-1)
    if spacing_arr.size != 3 or not np.all(np.isfinite(spacing_arr)) or np.any(spacing_arr <= 0.0):
        raise ValueError(f"spacing must contain three positive finite values, got {spacing_arr}")
    if origin_arr.size != 3 or not np.all(np.isfinite(origin_arr)):
        raise ValueError(f"origin must contain three finite values, got {origin_arr}")
    try:
        center = np.asarray(plane.center, dtype=float).reshape(3)
        normal = np.asarray(plane.normal, dtype=float).reshape(3)
    except (AttributeError, TypeError, ValueError) as exc:
        raise ValueError("plane must provide three-element center and normal values") from exc
    if (
        not np.all(np.isfinite(center))
        or not np.all(np.isfinite(normal))
        or np.linalg.norm(normal) <= 1e-12
    ):
        raise ValueError("plane center and normal must be finite, with a non-zero normal")
    if branch_labels_3d is not None and np.asarray(branch_labels_3d).shape != mask.shape:
        raise ValueError(
            f"branch labels must match pathline mask shape {mask.shape}, "
            f"got {np.asarray(branch_labels_3d).shape}"
        )

    mesh = create_uniform_grid(mask, spacing_arr, origin=origin_arr)
    mesh = mesh.threshold(0.1)
    if mesh.n_points == 0:
        return None
    branch_grid = _build_branch_grid(branch_labels_3d, spacing_arr, origin_arr)
    target_label = None
    if branch_labels_3d is not None:
        target_label = int(getattr(plane, 'label', 0) or 0)
        if target_label <= 0:
            # PlaneData.center is local physical space; do not subtract the
            # world origin when converting it to an array index.
            ijk = np.rint(center / (spacing_arr + 1e-12)).astype(int)
            ijk = np.clip(ijk, 0, np.array(np.asarray(branch_labels_3d).shape) - 1)
            target_label = int(np.asarray(branch_labels_3d)[ijk[0], ijk[1], ijk[2]])
    pg = extract_plane_cross_section(mask, plane, spacing_arr, origin_arr, branch_grid=branch_grid, target_label=target_label)
    if pg is None or pg.n_cells == 0:
        return None
    seeds = pg.cell_centers().points
    if len(seeds) == 0:
        return None
    mode = str(seed_mode or "ratio").strip().lower()
    if mode == "fixed":
        n_seeds = max(1, int(max_seeds if max_seeds is not None else min_seeds))
    else:
        n_seeds = int(max(int(min_seeds), int(np.ceil(len(seeds) * float(seed_ratio)))))
        if max_seeds is not None:
            n_seeds = min(n_seeds, max(1, int(max_seeds)))
    n_seeds = max(1, min(int(n_seeds), len(seeds)))
    if len(seeds) > n_seeds:
        rng = np.random.default_rng(int(rng_seed) + 104729 * int(getattr(plane, 'path_index', 0)) + int(t))
        idx = rng.choice(len(seeds), size=n_seeds, replace=False)
        seeds = seeds[np.sort(idx)]
    return np.asarray(seeds, dtype=float)


def _validate_pathline_inputs(flow, mask_4d, mask_3d, spacing, origin, time_index):
    """Validate values before handing arrays to VTK's native tracer."""
    if flow.ndim != 5 or flow.shape[-1] != 3:
        raise ValueError(f"flow must be XYZT3, got {flow.shape}")
    if any(int(size) <= 0 for size in flow.shape[:4]):
        raise ValueError(f"flow has an empty spatial or temporal dimension: {flow.shape}")
    spacing_arr = np.asarray(spacing, dtype=float).reshape(-1)
    origin_arr = np.asarray(origin, dtype=float).reshape(-1)
    if spacing_arr.size != 3 or not np.all(np.isfinite(spacing_arr)) or np.any(spacing_arr <= 0.0):
        raise ValueError(f"spacing must contain three positive finite values, got {spacing_arr}")
    if origin_arr.size != 3 or not np.all(np.isfinite(origin_arr)):
        raise ValueError(f"origin must contain three finite values, got {origin_arr}")

    n_time = int(flow.shape[3])
    if not 0 <= int(time_index) < n_time:
        raise ValueError(f"time index {time_index} is outside 0..{n_time - 1}")
    spatial_shape = tuple(int(size) for size in flow.shape[:3])
    if mask_3d is None or np.asarray(mask_3d).shape != spatial_shape:
        raise ValueError(
            f"mask_3d must match flow spatial shape {spatial_shape}, "
            f"got {None if mask_3d is None else np.asarray(mask_3d).shape}"
        )
    if mask_4d is not None:
        mask_arr = np.asarray(mask_4d)
        if mask_arr.ndim == 4 and mask_arr.shape != flow.shape[:4]:
            raise ValueError(
                f"mask_4d must match flow shape {flow.shape[:4]}, got {mask_arr.shape}"
            )
        if mask_arr.ndim not in (3, 4):
            raise ValueError(f"mask must be 3D or 4D, got {mask_arr.shape}")

    # PolyData connectivity uses signed vtkIdType indices.
    point_count = 1
    for size in spatial_shape:
        point_count *= int(size) + 1
    if point_count <= 0 or point_count > np.iinfo(np.int64).max:
        raise ValueError(f"flow grid is too large for VTK point indexing: {spatial_shape}")
    return spacing_arr, origin_arr


def _coerce_pathline_seeds(seeds, max_seeds):
    if seeds is None:
        return None
    seed_arr = np.asarray(seeds, dtype=float)
    if seed_arr.size == 0:
        return None
    if seed_arr.ndim != 2 or seed_arr.shape[1] != 3:
        raise ValueError(f"pathline seeds must have shape (N, 3), got {seed_arr.shape}")
    seed_arr = seed_arr[np.all(np.isfinite(seed_arr), axis=1)]
    if seed_arr.size == 0:
        return None
    if max_seeds is not None:
        limit = max(1, int(max_seeds))
        seed_arr = seed_arr[:limit]
    return np.ascontiguousarray(seed_arr, dtype=float)


def generate_streamlines_from_plane_at_t(flow_xyzt3, t, plane, spacing, origin,
                                         mask_3d=None, max_steps=200,
                                         terminal_speed=0.01,
                                         seed_ratio=0.1, min_seeds=50,
                                         rng_seed=0,
                                         branch_labels_3d=None):
    flow_t = np.asarray(flow_xyzt3[..., int(t), :], dtype=np.float32)
    velocity = create_uniform_vector(
        flow_t[..., 0] / 100.0,
        flow_t[..., 1] / 100.0,
        flow_t[..., 2] / 100.0,
        spacing, origin=origin)
    if mask_3d is None:
        return None
    mesh = create_uniform_grid(np.asarray(mask_3d) > 0, spacing, origin=origin)
    mesh = mesh.threshold(0.1)
    if mesh.n_points == 0:
        return None
    volume = mesh.sample(velocity)
    volume.set_active_scalars('Velocity')
    if volume.points.shape[0] == 0:
        return None
    seeds = _plane_seeds(
        mask_3d,
        plane,
        spacing,
        origin,
        seed_ratio=seed_ratio,
        min_seeds=min_seeds,
        rng_seed=rng_seed,
        branch_labels_3d=branch_labels_3d,
        t=t,
    )
    if seeds is None or len(seeds) == 0:
        return None
    seeds = np.asarray(seeds, dtype=float).reshape(-1, 3)
    sl = volume.streamlines_from_source(
        vectors='vector',
        source=seeds,
        integrator_type=4,
        max_steps=int(max_steps),
        terminal_speed=float(terminal_speed),
        compute_vorticity=False,
    )
    if sl is None or sl.n_points == 0:
        return None
    return _set_streamline_velocity_scalar(sl)


class _TemporalVelocitySource:
    """Reusable periodic array sampler, independent of VTK pipeline ownership."""

    def __init__(self, flow, mask, spacing, origin, start_phase, rr,
                 temporal_cache_mb=0.0, cycles=1):
        self._flow = np.asarray(flow, dtype=np.float32)
        self._mask = None if mask is None else np.asarray(mask, dtype=bool)
        self._spacing = np.asarray(spacing, dtype=float).reshape(3)
        self._origin = np.asarray(origin, dtype=float).reshape(3)
        self._n_time = self._flow.shape[3]
        self._start_phase = int(start_phase)
        self._rr_seconds = float(rr)/1000.
        self._cycles = max(1, int(cycles))
        self._base_times = np.linspace(0., self._rr_seconds, self._n_time+1).tolist()
        self._times = list(self._base_times)
        self._datasets = {}
        self._cache_all_phases = self._flow.nbytes <= float(temporal_cache_mb)*1024**2

    @property
    def cache_all_phases(self):
        return self._cache_all_phases

    def peak_speed(self):
        if not hasattr(self, '_peak_speed_mm_s'):
            peak = 0.
            for phase in range(self._n_time):
                check_cancelled()
                values = self._flow[..., phase, :]
                mask = self._mask
                if mask is not None:
                    values = values[mask[..., phase] if mask.ndim == 4 else mask]
                speed2 = np.einsum('...i,...i->...', values, values)
                finite = speed2[np.isfinite(speed2)]
                if finite.size:
                    peak = max(peak, float(np.sqrt(finite.max()))*10.)
            self._peak_speed_mm_s = peak
        return self._peak_speed_mm_s

    def sample(self, points, phase):
        """Trilinear space, linear periodic time; cm/s input to mm/s output.

        Match the voxel-domain convention used by the original tracer: the
        last sample extends to the outer voxel face. Masks zero corner values
        before interpolation, and points beyond the FOV are rejected.
        """
        xyz = (np.asarray(points)-self._origin)/self._spacing
        shape = np.asarray(self._flow.shape[:3])
        inside = np.all(np.isfinite(xyz) & (xyz >= 0.) & (xyz <= shape), axis=1)
        xyz = np.clip(np.nan_to_num(xyz), 0., shape-1)
        low = np.floor(xyz).astype(np.int64)
        high = np.minimum(low+1, shape-1)
        fraction = xyz-low
        time = np.asarray(phase, dtype=float) % self._n_time
        first = np.floor(time).astype(np.int64)
        second = (first+1) % self._n_time
        weight = time-first
        # scipy's compiled 4D interpolation avoids Python corner loops for
        # larger CPU jobs. The preparation copy obeys the existing cache cap.
        if self._cache_all_phases:
            from scipy.ndimage import map_coordinates
            if not hasattr(self, '_sample_field'):
                self._sample_field = np.array(self._flow, copy=True, order='C')
                np.nan_to_num(self._sample_field, copy=False, nan=0., posinf=0., neginf=0.)
                if self._mask is not None:
                    self._sample_field[~self._mask] = 0.
            coordinates = np.vstack((xyz.T, np.broadcast_to(time, len(points))))
            result = np.column_stack([map_coordinates(self._sample_field[..., d], coordinates,
                order=1, mode='grid-wrap', prefilter=False, output=np.float64) for d in range(3)])*10.
            result[~inside] = np.nan
            for index in np.unique(np.r_[first, second]):
                self._datasets[int(index)] = self._flow[..., int(index), :]
            return result
        result = np.zeros((len(points), 3), dtype=float)
        for temporal, phase_ids in ((1.-weight, first), (weight, second)):
            for z in (0, 1):
                for y in (0, 1):
                    for x in (0, 1):
                        corner = np.where(np.array([x, y, z]), high, low)
                        i, j, k = corner.T
                        w = temporal*np.prod(np.where(np.array([x, y, z]), fraction, 1.-fraction), axis=1)
                        values = np.nan_to_num(self._flow[i, j, k, phase_ids], nan=0., posinf=0., neginf=0.)
                        if self._mask is not None:
                            active = (self._mask[i, j, k, phase_ids] if self._mask.ndim == 4
                                      else self._mask[i, j, k])
                            w = w*active
                        result += w[:, None]*values
        # Cache phase views only; no copy of the full 4D velocity is needed.
        for index in np.unique(np.r_[first, second]):
            index = int(index)
            self._datasets[index] = self._flow[..., index, :]
        if not self._cache_all_phases:
            self._datasets = dict(list(self._datasets.items())[-2:])
        result *= 10.
        result[~inside] = np.nan
        return result


def create_pathline_temporal_source(flow_xyzt3, mask, spacing, origin,
                                    start_phase, rr, temporal_cache_mb=0.0, *, cycles=1):
    """Create a reusable periodic array sampler for one pathline batch."""
    flow = np.asarray(flow_xyzt3, dtype=np.float32)
    phase = int(start_phase)
    mask_arr = None if mask is None else np.asarray(mask)
    mask_3d = None
    if mask_arr is not None:
        mask_3d = (
            mask_arr[..., min(max(0, phase), mask_arr.shape[3] - 1)]
            if mask_arr.ndim == 4 else mask_arr
        )
    _validate_pathline_inputs(flow, mask_arr, mask_3d, spacing, origin, phase)
    rr_value = float(rr)
    if not np.isfinite(rr_value) or rr_value <= 0.0:
        raise ValueError(f"RR interval must be positive and finite, got {rr}")
    return _TemporalVelocitySource(
        flow, mask_arr, spacing, origin, start_phase=phase, rr=rr_value,
        temporal_cache_mb=temporal_cache_mb, cycles=cycles,
    )


def _particle_samples_to_polydata(samples, *, vector_scale=1000.0):
    """Group native frame arrays by cohort and build geometry in bulk."""
    if not samples:
        return None
    data = {key: np.concatenate([frame[key] for frame in samples]) for key in samples[0]}
    order = np.lexsort((data['phase'], data['seed'], data['injection'], data['source']))
    seed, injection, source = (data[key][order] for key in ('seed', 'injection', 'source'))
    first = np.r_[True, (seed[1:] != seed[:-1]) | (injection[1:] != injection[:-1]) | (source[1:] != source[:-1])]
    starts = np.flatnonzero(first)
    lengths = np.diff(np.r_[starts, len(order)])
    groups = np.cumsum(first)-1
    valid = lengths >= 2
    if not np.any(valid):
        return None
    order = order[valid[groups]]
    lengths = lengths[valid]
    offsets = np.r_[0, np.cumsum(lengths+1)[:-1]]
    lines = np.empty(len(order)+len(lengths), np.int64)
    headers = np.zeros(len(lines), bool); headers[offsets] = True
    lines[headers] = lengths; lines[~headers] = np.arange(len(order))
    result = pv.PolyData(data['points'][order], lines=lines)
    vectors = np.asarray(data['vectors'][order]/float(vector_scale), np.float32)
    result.point_data['Velocity'] = np.linalg.norm(vectors, axis=1)
    result.point_data['VelocityVector_m_s'] = vectors
    result.point_data['PathlinePhase'] = data['phase'][order]
    result.point_data['ParticleAge_ms'] = data['age'][order]*1000.
    result.point_data['ParticleId'] = np.repeat(np.arange(len(lengths), dtype=np.int64), lengths)
    result.point_data['SeedId'] = data['seed'][order]
    result.set_active_scalars('Velocity')
    return result


def pathline_prefix_at_phase(pathline, phase):
    """Return the cached t=0 trajectory through a normalized phase.

    The expensive particle integration is performed once. Playback only
    rebuilds the visible prefix of each polyline from the phase samples stored
    on its points.
    """
    if pathline is None or "PathlinePhase" not in getattr(pathline, "point_data", {}):
        return pathline
    phase_values = np.asarray(pathline.point_data["PathlinePhase"], dtype=float).reshape(-1)
    if phase_values.size == 0 or not hasattr(pathline, "lines"):
        return pathline
    target = float(np.clip(phase, 0.0, 1.0))
    points = np.asarray(pathline.points, dtype=float)
    line_values = np.asarray(pathline.lines, dtype=np.int64).reshape(-1)
    selected_points = []
    selected_lines = []
    selected_ids = []
    initial_ids = []
    cursor = 0
    point_offset = 0
    while cursor < line_values.size:
        count = int(line_values[cursor])
        cursor += 1
        ids = line_values[cursor:cursor + count]
        cursor += count
        if count < 2:
            continue
        initial_ids.append(int(ids[0]))
        keep = ids[phase_values[ids] <= target + 1e-9]
        if keep.size < 2:
            continue
        selected_points.append(points[keep])
        selected_lines.append(np.concatenate(([keep.size], np.arange(point_offset, point_offset + keep.size, dtype=np.int64))))
        selected_ids.append(keep)
        point_offset += int(keep.size)
    if not selected_points:
        if not initial_ids:
            return None
        point_ids = np.asarray(initial_ids, dtype=np.int64)
        result = pv.PolyData(points[point_ids])
        for name, values in pathline.point_data.items():
            result.point_data[name] = np.asarray(values)[point_ids]
        result.set_active_scalars("Velocity")
        return result
    result = pv.PolyData(np.vstack(selected_points))
    result.lines = np.concatenate(selected_lines).astype(np.int64)
    for name, values in pathline.point_data.items():
        values_arr = np.asarray(values)
        result.point_data[name] = np.concatenate([values_arr[ids] for ids in selected_ids])
    result.set_active_scalars("Velocity")
    return result


def pathline_sample_times(source, flow, integration_step_mm=None, max_steps=200):
    """Acquisition-aligned output times, optionally bounded by spatial travel."""
    stride = 1
    if integration_step_mm is not None:
        step = float(integration_step_mm)
        if not np.isfinite(step) or step <= 0.:
            raise ValueError('Integration step (mm) must be positive or auto')
        stride = max(1, int(np.ceil(source._rr_seconds/source._n_time*source.peak_speed()/step)))
    count = source._n_time*stride
    source._times = (np.arange(min(count+1, max(1, int(max_steps))))*source._rr_seconds/count).tolist()
    return np.asarray(source._times)


def _pathline_result(samples, source, times, launch, nseeds, continuous, backend):
    result = _particle_samples_to_polydata(samples)
    if result is not None:
        result.field_data['LaunchPhase'] = np.asarray([launch], np.int64)
        result.field_data['RR_ms'] = np.asarray([source._rr_seconds*1000.])
        result.field_data['SeedCount'] = np.asarray([nseeds], np.int64)
        result.field_data['PeriodicRelease'] = np.asarray([continuous], np.uint8)
        result.field_data['WarmupCycles'] = np.asarray([int(continuous)], np.uint8)
        result.field_data['CompletedCycle'] = np.asarray([times[-1] >= source._rr_seconds-1e-9], np.uint8)
        result.field_data['IntegrationBackend'] = [backend]
        if hasattr(source, '_cuda_pathline_error'):
            result.field_data['IntegrationFallbackReason'] = [source._cuda_pathline_error]
    return result


def generate_pathlines_from_plane_at_t(flow_xyzt3, t, plane, spacing, origin,
                                       mask_4d=None, mask_3d=None, max_steps=200,
                                       terminal_speed=0.0, seed_ratio=0.2, min_seeds=50,
                                       rng_seed=0, rr=1000.0, branch_labels_3d=None, max_seeds=250,
                                       seeds=None, progress_callback=None, seed_mode='ratio',
                                       temporal_source=None, temporal_cache_mb=0.0,
                                       integration_step_mm=None, release_mode='single'):
    """Batch RK4 over all launch phases; playback reuses the resulting tracks."""
    flow = np.asarray(flow_xyzt3, np.float32)
    launch = int(t)
    if mask_3d is None and mask_4d is not None:
        mask = np.asarray(mask_4d)
        mask_3d = mask[..., min(max(0, launch), mask.shape[3]-1)] if mask.ndim == 4 else mask
    spacing, origin = _validate_pathline_inputs(flow, mask_4d, mask_3d, spacing, origin, launch)
    rr_ms = float(rr)
    if not np.isfinite(rr_ms) or rr_ms <= 0.:
        raise ValueError(f'RR interval must be positive and finite, got {rr}')
    if release_mode not in {'single', 'continuous'}:
        raise ValueError(f'Unknown pathline release mode: {release_mode}')
    threshold = float(terminal_speed)*1000.
    if not np.isfinite(threshold) or threshold < 0.:
        raise ValueError('Integration terminal speed must be finite and nonnegative')
    if seeds is None:
        seeds = _plane_seeds(mask_3d, plane, spacing, origin, seed_ratio=seed_ratio,
            min_seeds=min_seeds, rng_seed=rng_seed, branch_labels_3d=branch_labels_3d,
            t=launch, max_seeds=max_seeds, seed_mode=seed_mode)
    seeds = _coerce_pathline_seeds(seeds, max_seeds)
    if seeds is None:
        return None
    source = temporal_source or create_pathline_temporal_source(flow,
        mask_4d if mask_4d is not None else mask_3d, spacing, origin, launch, rr_ms,
        temporal_cache_mb=temporal_cache_mb)
    times = pathline_sample_times(source, flow, integration_step_mm, max_steps)
    nt, nseeds = flow.shape[3], len(seeds)
    continuous = release_mode == 'continuous'
    cohorts = nt if continuous else 1
    offsets = np.repeat(np.arange(cohorts), nseeds)
    seed_ids = np.tile(np.arange(nseeds), cohorts)
    points = np.tile(seeds, (cohorts, 1))
    active = np.ones(len(points), bool)
    samples = []
    # Internal RK4 steps also resolve spatial changes in auto mode. Output
    # phases stay acquisition-aligned; fine numerical steps never emit seeds.
    spatial_step = min(float(np.min(spacing))*.5, float(integration_step_mm or np.inf))
    peak = source.peak_speed()
    if len(points) >= 128 and not hasattr(source, '_cuda_pathline_error'):
        try:
            from .streamlines_cuda import trace_temporal_pathlines
            source._continuous_release = continuous
            def gpu_progress(done, total):
                if progress_callback is not None:
                    work = len(times)*cohorts
                    progress_callback(int(np.ceil(done/total*work)), work)
            samples = trace_temporal_pathlines(source, seeds, cohorts, times, launch,
                threshold, spatial_step, progress_callback=gpu_progress)
            return _pathline_result(samples, source, times, launch, nseeds, continuous, 'cuda_rk4')
        except TaskCancelled:
            raise
        except Exception as exc:
            source._cuda_pathline_error = str(exc)
            # Release partial uploads before retrying on the CPU.
            if hasattr(source, '_cuda_pathline_field'):
                del source._cuda_pathline_field
            samples = []
    for index, age in enumerate(times):
        check_cancelled()
        ids = np.flatnonzero(active)
        if not len(ids):
            break
        phase = launch+offsets[ids]+age/source._rr_seconds*nt
        velocity = source.sample(points[ids], phase)
        valid = np.all(np.isfinite(velocity), axis=1)
        if threshold > 0.:
            valid &= np.linalg.norm(velocity, axis=1) > threshold
        active[ids[~valid]] = False
        ids, velocity = ids[valid], velocity[valid]
        if len(ids):
            for cycle in ((0, 1) if continuous else (0,)):
                position = age/source._rr_seconds + offsets[ids]/nt - (1 if continuous else 0) + cycle
                keep = position <= 1.+1e-9
                selected = ids[keep]
                samples.append(dict(points=points[selected].copy(), vectors=velocity[keep].copy(),
                    phase=position[keep], age=np.full(len(selected), age), seed=seed_ids[selected],
                    injection=offsets[selected]+cycle*nt, source=np.zeros(len(selected), np.int64)))
        if progress_callback is not None:
            progress_callback((index+1)*cohorts, len(times)*cohorts)
        if index+1 == len(times) or not len(ids):
            continue
        duration = times[index+1]-age
        substeps = max(1, int(np.ceil(duration*peak/spatial_step)))
        h = duration/substeps
        for substep in range(substeps):
            check_cancelled()
            ids = np.flatnonzero(active)
            if not len(ids):
                break
            at = launch+offsets[ids]+(age+substep*h)/source._rr_seconds*nt
            half_phase = .5*h/source._rr_seconds*nt
            p = points[ids]
            k1 = source.sample(p, at)
            k2 = source.sample(p+.5*h*k1, at+half_phase)
            k3 = source.sample(p+.5*h*k2, at+half_phase)
            k4 = source.sample(p+h*k3, at+2*half_phase)
            moved = p+h/6.*(k1+2*k2+2*k3+k4)
            valid = np.all(np.isfinite(moved), axis=1)
            if threshold > 0.:
                valid &= np.linalg.norm(k4, axis=1) > threshold
            points[ids[valid]] = moved[valid]
            active[ids[~valid]] = False
    return _pathline_result(samples, source, times, launch, nseeds, continuous, 'numpy_rk4')
