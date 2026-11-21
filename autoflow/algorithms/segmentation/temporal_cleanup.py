"""Native-grid vascular component cleanup in 3D or across a cardiac cycle."""

import numpy as np
from scipy import ndimage as ndi
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from ...task_control import check_cancelled

_SPATIAL = np.ones((3, 3, 3), dtype=bool)
_SPACETIME = np.zeros((3, 3, 3, 3), dtype=bool)
_SPACETIME[..., 1] = _SPATIAL
_SPACETIME[1, 1, 1, :] = True
COMPONENT_MODES = (("Per-frame 3D", "3d"), ("Cardiac-cycle 4D", "4d"))


def _connect_cycle_endpoints(components, count):
    first, last = components[..., 0], components[..., -1]
    links = (first != 0) & (last != 0) & (first != last)
    if not links.any():
        return components, count
    graph = coo_matrix((np.ones(np.count_nonzero(links), dtype=bool), (first[links], last[links])),
                       shape=(count + 1, count + 1))
    groups, ids = connected_components(graph, directed=False)
    # The isolated background node keeps ID 0.
    return ids[components], groups - 1


def _remove_components(labels, cleaned, voxel_volume, threshold):
    spacetime = labels.ndim == 4
    foreground = labels != 0
    extents = [np.flatnonzero(foreground.any(axis=tuple(j for j in range(labels.ndim) if j != i)))
               for i in range(3)]
    if not extents[0].size:
        return 0
    box = tuple(slice(axis[0], axis[-1] + 1) for axis in extents)
    if spacetime:
        box += (slice(None),)
    local = labels[box]
    output = cleaned[box]
    removed = 0
    for label in np.unique(local):
        if label == 0:
            continue
        check_cancelled()
        components, count = ndi.label(local == label, _SPACETIME if spacetime else _SPATIAL)
        if count < 2:
            continue
        if spacetime:
            components, count = _connect_cycle_endpoints(components, count)
            if count < 2:
                continue
            sizes = np.zeros(count + 1, dtype=np.intp)
            for frame in range(components.shape[-1]):
                check_cancelled()
                np.maximum(sizes, np.bincount(components[..., frame].ravel(), minlength=count + 1),
                           out=sizes)
        else:
            sizes = np.bincount(components.ravel(), minlength=count + 1)

        drop = (sizes < sizes[1:].max()) & (sizes * voxel_volume < threshold)
        drop[0] = False
        if not drop.any():
            continue
        # Only in-frame contact with other labels protects a candidate.
        other_labels = (local != 0) & (local != label)
        touching = ndi.maximum_filter(other_labels, size=(3, 3, 3, 1) if spacetime else 3,
                                      mode="constant")
        drop[components[touching & drop[components]]] = False
        erase = drop[components]
        output[erase] = 0
        removed += int(np.count_nonzero(erase))
    return removed


def remove_transient_islands(labels, spacing, max_volume_mm3=20.0, *, mode="3d"):
    """Remove small disconnected components, using peak per-frame volume in 4D."""
    labels = np.asarray(labels)
    voxel_volume = float(np.prod(spacing))
    threshold = float(max_volume_mm3)
    if not np.isfinite(threshold) or threshold < 0 or not np.isfinite(voxel_volume) or voxel_volume <= 0:
        raise ValueError("Cleanup requires nonnegative volume and positive finite voxel spacing")
    if mode not in {"3d", "4d"}:
        raise ValueError("Component cleanup mode must be '3d' or '4d'")
    if labels.ndim not in (3, 4) or not labels.size or voxel_volume >= threshold:
        return labels, 0
    cleaned = labels.copy()
    if labels.ndim == 3 or mode == "4d":
        return cleaned, _remove_components(labels, cleaned, voxel_volume, threshold)
    removed = 0
    for frame in range(labels.shape[-1]):
        check_cancelled()
        removed += _remove_components(labels[..., frame], cleaned[..., frame], voxel_volume, threshold)
    return cleaned, removed
