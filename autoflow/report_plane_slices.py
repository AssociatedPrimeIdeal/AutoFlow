"""Render measured cut-cell support and the recorded mask on an oblique slice."""
import base64

import numpy as np
from scipy.ndimage import map_coordinates

from .task_control import check_cancelled


def _pcmra_slice(workspace, phase, coords):
    """Interpolate the magnitude × speed volume used by Generate PC-MRA."""
    mag = workspace.mag_raw
    flow = getattr(workspace, "flow_raw", None)
    if mag is None or flow is None:
        return None
    mag, flow = np.asarray(mag), np.asarray(flow)
    if flow.ndim != 5 or mag.ndim not in (3, 4) or mag.shape[:3] != flow.shape[:3] or phase >= flow.shape[3]:
        return None
    bounds = tuple(range(1, coords.ndim))
    lower = np.maximum(np.floor(coords.min(axis=bounds)).astype(int), 0)
    upper = np.minimum(np.ceil(coords.max(axis=bounds)).astype(int) + 1, flow.shape[:3])
    if np.any(upper <= lower):
        return np.zeros(coords.shape[1:], dtype=np.float32)
    region = tuple(slice(start, end) for start, end in zip(lower, upper))
    magnitude = mag if mag.ndim == 3 else mag[..., min(phase, mag.shape[3] - 1)]
    speed = np.linalg.norm(np.asarray(flow[region + (phase,)], dtype=np.float32), axis=-1)
    patch = np.asarray(magnitude[region], dtype=np.float32) * speed
    patch = np.nan_to_num(patch, nan=0., posinf=0., neginf=0.)
    return map_coordinates(patch, coords - lower[:, None, None], order=1, output=np.float32, prefilter=False)


def plane_review_slices(ws, plane, frames, size=104):
    normal = np.asarray(plane.normal, dtype=float)
    if not np.isfinite(normal).all() or np.linalg.norm(normal) < 1e-12:
        return []
    normal = normal / np.linalg.norm(normal)
    u = np.cross(np.eye(3)[np.argmin(np.abs(normal))], normal)
    u /= np.linalg.norm(u)
    v = np.cross(normal, u)
    center = np.asarray(plane.center, dtype=float)
    pixels = (np.arange(size) + .5) / size - .5
    directions = pixels[None, :, None] * u - pixels[:, None, None] * v
    result = []
    radius = 0.
    for frame in frames:
        if isinstance(frame, dict) and frame.get("ids"):
            voxels = np.column_stack(np.unravel_index(frame["ids"], frame["shape"], order="F"))
            spacing = np.asarray(frame["spacing"])
            relative = (voxels + frame["offset"]) * spacing - center
            radius = max(radius, float(np.max(np.abs(relative @ np.stack((u, v), axis=1)))) + spacing.max())
    fov = max(24., 3.1 * radius)
    local = center + directions * fov
    coords = np.moveaxis(local / np.asarray(ws.resolution), -1, 0)
    previous_grid = None
    for t, frame in enumerate(frames):
        check_cancelled()
        if not isinstance(frame, dict) or not frame.get("ids"):
            result.append(None)
            continue
        # The oblique sampling points are fixed for this plane. Recompute their
        # voxel IDs only if a frame actually uses a different measurement grid.
        grid_key = (tuple(frame["shape"]), tuple(frame["spacing"]), tuple(np.atleast_1d(frame["offset"])))
        if grid_key != previous_grid:
            shape = np.asarray(frame["shape"])
            ijk = np.floor(local / frame["spacing"] - frame["offset"] + .5).astype(int)
            inside = np.all((ijk >= 0) & (ijk < shape), axis=-1)
            ids = ijk[..., 0] + shape[0] * (ijk[..., 1] + shape[1] * ijk[..., 2])
            previous_grid = grid_key
        roi = (inside & np.isin(ids, frame["ids"])).astype(np.uint8)
        roi[(roi == 1) & np.isin(ids, frame["excluded"])] = 2
        cells = roi.reshape(-1, 4)
        packed = cells[:, 0] | (cells[:, 1] << 2) | (cells[:, 2] << 4) | (cells[:, 3] << 6)
        row = {"size": size, "fov_mm": fov, "mask": base64.b64encode(packed).decode(), "source": "Cut plane"}
        gray = _pcmra_slice(ws, t, coords) if ws.pcmra_array is None else None
        source = ws.pcmra_array if ws.pcmra_array is not None else ws.mag_raw
        title = "PC-MRA" if gray is not None or ws.pcmra_array is not None else "Magnitude"
        if gray is None and source is not None and (source.ndim == 3 or (
                source.ndim == 4 and (source.shape[3] == 1 or t < source.shape[3]))):
            volume = source if source.ndim == 3 else source[..., min(t, source.shape[3] - 1)]
            gray = map_coordinates(volume, coords, order=1, output=np.float32, prefilter=False)
        if gray is not None:
            gray = np.nan_to_num(gray, nan=0., posinf=0., neginf=0.)
            high = max(float(np.percentile(gray, 99)), 1e-9)
            image = np.rint(255 * np.sqrt(np.clip(gray / high, 0., 1.))).astype(np.uint8)
            row.update(gray=base64.b64encode(image).decode(), source=title, windowed=True)
        result.append(row)
    return result
