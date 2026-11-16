"""Compact display surface for the segmentation in a standalone QC report."""
import numpy as np

from .core.resources import memory_budget_bytes
from .rendering.datasets import display_support_surface
from .task_control import check_cancelled


def smooth_report_surface(volume, labelled, spacing, extrema, face_budget, boundary_count):
    """Contour the foreground union and retain anatomical labels on the exterior."""
    if not extrema or face_budget < 4:
        return []
    anchors = np.concatenate(list(extrema.values()))
    lo, hi = anchors.min(axis=0), anchors.max(axis=0) + 1
    box = tuple(slice(int(a), int(b)) for a, b in zip(lo, hi))
    values = volume[box]
    # Contouring needs a padded dense scalar grid and temporary surface adjacency.
    available = memory_budget_bytes()
    estimated = 12 * int(np.prod(np.asarray(values.shape) + 2)) + 512 * boundary_count
    if available is not None and estimated > available:
        return []
    mask = np.isfinite(values) & (values > 0)
    # display_support_surface takes the low corner of the first voxel.
    spacing = np.asarray(spacing, dtype=float)
    mesh = display_support_surface(mask, spacing, (lo - .5) * spacing, smooth_iter=0)
    if mesh is None or not mesh.n_cells:
        return []
    check_cancelled()
    if labelled:
        # An isovalue-0.5 vertex lies halfway between one occupied sample and
        # one empty sample. Carry the occupied sample's label through smoothing.
        p = mesh.points / spacing - lo
        near = np.rint(p).astype(int)
        axis = np.argmax(np.abs(p - near), axis=1)
        rows = np.arange(len(p))
        left = near.copy()
        left[rows, axis] = np.floor(p[rows, axis]).astype(int)
        right = left.copy()
        right[rows, axis] += 1
        def labels_at(indices):
            valid = np.all((indices >= 0) & (indices < values.shape), axis=1)
            result = np.zeros(len(indices), dtype=np.int32)
            selected = values[tuple(indices[valid].T)]
            usable = np.isfinite(selected) & (selected > 0) & (selected == np.rint(selected)) & (selected <= np.iinfo(np.int32).max)
            result[valid] = np.where(usable, selected, 0)
            return result
        mesh.point_data['review_label'] = np.maximum(labels_at(left), labels_at(right))

    smoothed = mesh.smooth_taubin(n_iter=20, pass_band=.1, normalize_coordinates=True)
    delta = np.asarray(smoothed.points, dtype=float) - mesh.points
    length = np.linalg.norm(delta, axis=1)
    factor = np.minimum(1., .55 * spacing.min() / np.maximum(length, 1e-12))
    smoothed.points = mesh.points + delta * factor[:, None]
    if smoothed.n_cells > face_budget:
        smoothed = smoothed.decimate_pro(1 - face_budget / smoothed.n_cells, preserve_topology=True, splitting=False)
    # Isolated components can prevent topology-preserving decimation from
    # meeting the report size limit. The sampled boundary is already available.
    if smoothed.n_cells > face_budget or not smoothed.n_cells:
        return []
    check_cancelled()
    triangles = smoothed.faces.reshape(-1, 4)[:, 1:]
    row = {'vertices_mm': np.round(smoothed.points, 4).tolist(), 'triangles': triangles.tolist(),
           'representation': 'smoothed_display_surface'}
    if labelled:
        ids = np.asarray(smoothed.point_data['review_label'])[triangles]
        row['face_labels'] = np.where(ids[:, 1] == ids[:, 2], ids[:, 1], ids[:, 0]).astype(int).tolist()
    return [row]
