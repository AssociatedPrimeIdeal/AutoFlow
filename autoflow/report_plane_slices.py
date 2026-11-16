"""Render measured cut-cell support and the recorded mask on an oblique slice."""
import base64

import numpy as np
from scipy.ndimage import map_coordinates

from .task_control import check_cancelled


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
    source = ws.pcmra_array if ws.pcmra_array is not None else ws.mag_raw
    title = "PC-MRA" if ws.pcmra_array is not None else "Magnitude"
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
    for t, frame in enumerate(frames):
        check_cancelled()
        if not isinstance(frame, dict) or not frame.get("ids"):
            result.append(None)
            continue
        shape = np.asarray(frame["shape"])
        ijk = np.floor(local / frame["spacing"] - frame["offset"] + .5).astype(int)
        inside = np.all((ijk >= 0) & (ijk < shape), axis=-1)
        ids = ijk[..., 0] + shape[0] * (ijk[..., 1] + shape[1] * ijk[..., 2])
        roi = (inside & np.isin(ids, frame["ids"])).astype(np.uint8)
        roi[(roi == 1) & np.isin(ids, frame["excluded"])] = 2
        cells = roi.reshape(-1, 4)
        packed = cells[:, 0] | (cells[:, 1] << 2) | (cells[:, 2] << 4) | (cells[:, 3] << 6)
        row = {"size": size, "fov_mm": fov, "mask": base64.b64encode(packed).decode(), "source": "Cut plane"}
        if source is not None and (source.ndim == 3 or (source.ndim == 4 and (source.shape[3] == 1 or t < source.shape[3]))):
            volume = source if source.ndim == 3 else source[..., min(t, source.shape[3]-1)]
            coords = np.moveaxis(local / np.asarray(ws.resolution), -1, 0)
            gray = map_coordinates(volume, coords, order=1, output=np.float32, prefilter=False)
            gray = np.nan_to_num(gray, nan=0., posinf=0., neginf=0.)
            high = max(float(np.percentile(gray, 99)), 1e-9)
            image = np.rint(255 * np.sqrt(np.clip(gray / high, 0., 1.))).astype(np.uint8)
            row.update(gray=base64.b64encode(image).decode(), source=title, windowed=True)
        result.append(row)
    return result
