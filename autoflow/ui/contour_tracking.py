"""Track a closed measurement ROI on one physical plane over a cardiac cycle."""

from collections import deque

import numpy as np
from scipy.ndimage import binary_erosion, distance_transform_edt, map_coordinates
from scipy.signal import correlate
from skimage.feature import match_template

from ..task_control import check_cancelled
from .contour_edit import Livewire, _clean_points, _resample, _self_intersects, finish_anchored_contour, polygon_area


def track_roi_operations(plane, magnitude, spacing, basis, reference_frame, reference_polygon):
    """Return only supported edits. Authored frame contours are immutable seeds."""
    reference_frame = int(reference_frame)
    source_polygon = _clean_points(reference_polygon)
    if len(source_polygon) > 1 and np.linalg.norm(source_polygon[0] - source_polygon[-1]) <= 1e-6:
        source_polygon = source_polygon[:-1]
    reference_polygon = _resample(source_polygon, max(0.25, float(min(spacing)) / 4), closed=True)
    if len(reference_polygon) < 3 or abs(polygon_area(reference_polygon)) <= 1e-3 or _self_intersects(reference_polygon):
        return {}, [], "Track phases requires a valid closed reference contour."

    automatic = plane.placement.get("contour_source") == "automatic_lumen"
    bookmarks = {}
    locked = set()
    for key, edits in plane.roi_edit_operations.items():
        if not key.isdigit() or not 0 <= int(key) < magnitude.shape[3] or not edits:
            continue
        frame = int(key)
        scope = edits[0].get("scope")
        simple = len(edits) == 1 and edits[0].get("mode") == "replace"
        if simple and (scope in {"all", "tracked"} or (scope is None and automatic)):
            continue
        locked.add(frame)
        if simple:
            polygon = np.asarray(edits[0].get("polygon", []), dtype=float)
            if polygon.ndim == 2 and polygon.shape[1] == 2 and len(polygon) >= 3 and np.all(np.isfinite(polygon)):
                bookmarks[frame] = polygon
    tracked, missed = track_phase_contours(magnitude, spacing, plane.center, basis,
                                           reference_frame, reference_polygon, bookmarks, locked)
    updates = {str(frame): [{"mode": "replace", "scope": "tracked", "polygon": polygon.tolist()}]
               for frame, polygon in tracked.items()}
    if updates and reference_frame not in locked:
        # Keep the chosen seed as an observed phase on later tracking runs.
        updates[str(reference_frame)] = [{"mode": "replace", "scope": "frame", "polygon": source_polygon.tolist()}]
    note = f"Tracked {len(tracked)} phases." if tracked else "No additional phases were tracked."
    if missed:
        note += " Review phases " + ", ".join(str(frame + 1) for frame in missed) + "; existing ROIs were kept."
    return updates, missed, note


def track_phase_contours(magnitude, spacing, center, basis, reference_frame, reference_polygon, bookmarks, locked):
    """Propagate from accepted contours in both directions around the cardiac cycle."""
    spacing = np.asarray(spacing, dtype=float)
    reference_polygon = np.asarray(reference_polygon, dtype=float)
    seeds = dict(bookmarks)
    seeds[reference_frame] = reference_polygon
    nt = magnitude.shape[3]
    step = max(0.4, float(spacing.min()) / 2.0)
    radius = np.sqrt(abs(polygon_area(reference_polygon)) / np.pi)
    search_mm = np.clip(2.5 + 0.2 * radius, 3.0, 6.0)
    seed_vertices = np.vstack(list(seeds.values()))
    # Leave room for movement around the edited frame and any additional manual anchors.
    padding = max(12.0, radius) + search_mm
    lower = seed_vertices.min(axis=0) - padding
    upper = seed_vertices.max(axis=0) + padding
    step = max(step, float(np.max(upper - lower)) / 240)
    band = min(2.5, max(1.5 * step, 0.26 * radius))
    search = max(2, int(np.ceil(search_mm / step)))
    axes = [np.arange(lo, hi + step * 0.5, step) for lo, hi in zip(lower, upper)]
    uv = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1)
    ijk = ((uv @ np.asarray(basis) + np.asarray(center)) / spacing).reshape(-1, 3).T
    origin = np.asarray([axis[0] for axis in axes])
    slices = {}

    def image(frame):
        if frame not in slices:
            slices[frame] = map_coordinates(
                magnitude[..., frame], ijk, output=np.float32, order=1, mode="constant",
                cval=np.nan, prefilter=False,
            ).reshape(uv.shape[:2])
        return slices[frame]

    # Starting with every manual reference prevents drift through a hand-edited phase.
    pending = deque([reference_frame, *(frame for frame in seeds if frame != reference_frame)])
    tracked = {}
    while pending:
        check_cancelled()
        previous = pending.popleft()
        polygon = seeds[previous] if previous in seeds else tracked[previous]
        for target in ((previous + 1) % nt, (previous - 1) % nt):
            if target in locked or target in seeds or target in tracked:
                continue
            shift = _match_displacement(image(previous), image(target), polygon, origin, step, search)
            if shift is None:
                continue
            refined = _trace_near_prediction(image(target), polygon + shift, origin, step, band)
            if refined is not None:
                tracked[target] = refined
                pending.append(target)

    missed = sorted(set(range(nt)) - set(seeds) - set(locked) - set(tracked))
    return tracked, missed


def _match_displacement(reference, target, polygon, origin, step, search):
    pixels = (polygon - origin) / step
    lo = np.floor(pixels.min(axis=0)).astype(int) - 2
    hi = np.ceil(pixels.max(axis=0)).astype(int) + 3
    start = lo - search
    stop = hi + search
    if np.any(start < 0) or np.any(stop > target.shape):
        return None
    patch = reference[tuple(slice(a, b) for a, b in zip(lo, hi))]
    window = target[tuple(slice(a, b) for a, b in zip(start, stop))]
    valid = np.isfinite(patch)
    if np.mean(valid) < 0.80 or np.std(patch[valid]) <= 1e-7:
        return None
    if valid.all() and np.isfinite(window).all():
        scores = match_template(window, patch)
    else:
        scores = _masked_match_template(window, patch, valid)
    iy = np.unravel_index(int(np.argmax(scores)), scores.shape)
    score = float(scores[iy])
    if not np.isfinite(score) or score < 0.60:
        return None
    peak = np.asarray(iy)
    delta = peak.astype(float) - search
    # Reject a competing distant peak rather than jumping to a nearby vessel.
    across = np.stack(np.meshgrid(*(np.arange(n) for n in scores.shape), indexing="ij"), axis=-1)
    separated = np.linalg.norm(across - peak, axis=-1) >= max(2.0, 1.5 / step)
    if np.any(separated & (scores >= score - 0.025)):
        return None
    # One-dimensional parabolic subpixel correction around the confidence peak.
    for axis, index in enumerate(peak):
        if 0 < index < scores.shape[axis] - 1:
            before, after = peak.copy(), peak.copy()
            before[axis] -= 1
            after[axis] += 1
            left, right = float(scores[tuple(before)]), float(scores[tuple(after)])
            curvature = left - 2 * score + right
            if np.isfinite(curvature) and curvature < -1e-7:
                delta[axis] += np.clip(0.5 * (left - right) / curvature, -0.5, 0.5)
    return delta * step


def _masked_match_template(window, patch, valid):
    """Normalized correlation over the same finite template support at each shift."""
    finite = np.isfinite(window)
    data = np.where(finite, window, 0.0).astype(np.float64)
    support = valid.astype(float)
    count = float(valid.sum())
    template = np.where(valid, patch - np.mean(patch[valid]), 0.0).astype(np.float64)
    overlap = correlate(finite.astype(float), support, mode="valid")
    total = correlate(data, support, mode="valid")
    variance = correlate(data**2, support, mode="valid") - total**2 / count
    numerator = correlate(data, template, mode="valid")
    norm = np.sqrt(np.maximum(variance, 0) * np.sum(template**2))
    return np.divide(numerator, norm, out=np.full_like(norm, -np.inf),
                     where=(overlap >= count - 0.5) & (norm > 1e-12))


def _trace_near_prediction(target, polygon, origin, step, band):
    margin = int(np.ceil(band / step)) + 2
    pixels = (polygon - origin) / step
    lo = np.floor(pixels.min(axis=0)).astype(int) - margin
    hi = np.ceil(pixels.max(axis=0)).astype(int) + margin + 1
    if np.any(lo < 0) or np.any(hi > target.shape):
        return None
    patch = target[tuple(slice(a, b) for a, b in zip(lo, hi))]
    local_origin = origin + lo * step
    fine = _resample(polygon, step * 0.35, closed=True, max_points=2048)
    nearest = np.rint((fine - local_origin) / step).astype(int)
    outline = np.zeros(patch.shape, dtype=bool)
    outline[tuple(nearest.T)] = True
    distance = distance_transform_edt(~outline, sampling=step)
    finite = np.isfinite(patch)
    if np.any(outline & ~finite):
        return None
    allowed = (distance <= band) & binary_erosion(finite, border_value=1)
    if not allowed.any():
        return None
    local = patch[allowed]
    intensity_span = float(np.percentile(local, 95) - np.percentile(local, 5))
    if intensity_span <= 1e-7:
        return None

    wire = Livewire(patch, local_origin, (step, step), allowed=allowed,
                    prior_cost=0.18 * (distance / band)**2)
    perimeter = float(np.linalg.norm(np.diff(np.vstack((polygon, polygon[0])), axis=0), axis=1).sum())
    count = int(np.clip(np.ceil(perimeter / max(4 * band, 4 * step)), 8, 24))
    coarse = fine[np.linspace(0, len(fine), count, endpoint=False, dtype=int)]
    grid = np.stack(np.meshgrid(*(np.arange(n) for n in patch.shape), indexing="ij"), axis=-1)
    grid = local_origin + step * grid[allowed]
    anchors = []
    for i, point in enumerate(coarse):
        tangent = coarse[(i + 1) % count] - coarse[i - 1]
        tangent /= max(np.linalg.norm(tangent), 1e-8)
        offset = grid - point
        radial_distance = np.linalg.norm(offset, axis=1)
        along = np.abs(offset @ tangent)
        cost = (radial_distance / band)**2 * 0.23 + (along / step)**2 * 0.24
        score = wire.edge_strength[allowed] - cost
        score[(radial_distance > band) | (along > step)] = -np.inf
        best = int(np.argmax(score))
        if not np.isfinite(score[best]):
            return None
        anchors.append(grid[best])

    segments = []
    for start, end in zip(anchors, anchors[1:] + anchors[:1]):
        check_cancelled()
        if not wire.set_anchor(start):
            return None
        segment = wire.path_to(end)
        if len(segment) < 2:
            return None
        length = np.linalg.norm(np.diff(segment, axis=0), axis=1).sum()
        if length > 2 * perimeter / count + 2 * band:
            return None
        segments.append(segment[:-1])
    traced = np.concatenate(segments)
    coords = np.rint((traced - local_origin) / step).astype(int)
    if np.median(wire.gradient[tuple(coords.T)]) * step < 0.065 * intensity_span:
        return None
    contour, _ = finish_anchored_contour(traced, step, livewire=True)
    if contour is None:
        return None
    area = abs(polygon_area(contour))
    previous_area = abs(polygon_area(polygon))
    if not 0.55 * previous_area <= area <= 1.8 * previous_area:
        return None
    return contour
