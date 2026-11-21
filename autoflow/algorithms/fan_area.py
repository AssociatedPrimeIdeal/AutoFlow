"""Area of a centerline cycle's triangle fan inside the closed voxel mask."""
import numpy as np

from ..task_control import check_cancelled


def _polygon_area(polygon, spacing):
    edges = (polygon[1:] - polygon[0]) * spacing
    return 0.5 * np.linalg.norm(np.cross(edges[:-1], edges[1:]).sum(axis=0))


def _split_polygon(polygon, axis, plane):
    """Clip a convex polygon into its two halves at one voxel face."""
    lower, upper = [], []
    for a, b in zip(polygon, np.roll(polygon, -1, axis=0)):
        x, y = a[axis] - plane, b[axis] - plane
        if x <= 0:
            lower.append(a)
        if x >= 0:
            upper.append(a)
        if (x < 0 < y) or (y < 0 < x):
            crossing = a + (x / (x - y)) * (b - a)
            crossing[axis] = plane
            lower.append(crossing)
            upper.append(crossing)
    return np.asarray(lower), np.asarray(upper)


def fan_area(curve, mask, spacing, origin):
    """Partition triangles at voxel faces and sum foreground polygon areas in mm²."""
    points = (np.asarray(curve) - origin) / spacing
    center = points.mean(axis=0)
    total = inside = 0.
    shape = np.asarray(mask.shape)
    for a, b in zip(points, np.roll(points, -1, axis=0)):
        triangle = np.asarray([center, a, b])
        total += _polygon_area(triangle, spacing)
        pending = [triangle]
        while pending:
            check_cancelled()
            polygon = pending.pop()
            low, high = polygon.min(axis=0), polygon.max(axis=0)
            # A polygon on a shared face belongs to either adjacent solid cell.
            face = (high - low < 1e-12) & (abs(low + .5 - np.rint(low + .5)) < 1e-12)
            first = np.floor(low + .5).astype(int)
            last = np.ceil(high - .5).astype(int)
            first[face] = np.rint(low[face] + .5).astype(int) - 1
            last[face] = first[face] + 1
            last = np.maximum(first, last)
            lo, hi = np.maximum(first, 0), np.minimum(last + 1, shape)
            if np.any(lo >= hi):
                continue
            block = mask[tuple(slice(l, h) for l, h in zip(lo, hi))]
            if not block.any():
                continue
            spans = np.where(face, 0, last - first)
            if not spans.any() or (np.all(first >= 0) and np.all(last < shape) and block.all()):
                inside += _polygon_area(polygon, spacing)
                continue
            axis = int(spans.argmax())
            plane = (first[axis] + last[axis] - 1) // 2 + .5
            for part in _split_polygon(polygon, axis, plane):
                if len(part) >= 3:
                    pending.append(part)
    fraction = float(np.clip(inside / total, 0, 1)) if total > 1e-12 else 0.
    return dict(area_mm2=float(total), outside_area_mm2=float(total * (1 - fraction)),
                inside_area_fraction=fraction)
