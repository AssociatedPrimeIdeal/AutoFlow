"""Keep the shared posterior trunk skeleton and replace each PCA interior."""
from collections import defaultdict

import networkx as nx
import numpy as np
from scipy import ndimage as ndi
from scipy.spatial import cKDTree
from skimage.graph import MCP_Geometric

from ..task_control import check_cancelled
from .group_contacts import _contact_samples
from .skeleton import generate_skeleton_from_mask3d

_TRUNK = ("BA", "LVA", "RVA")
_SIDES = ("LPCA", "RPCA")


def medial_coordinate(name, lr):
    """Smaller is more medial in the normalized left-to-right coordinate."""
    return -float(lr) if name == "LPCA" else float(lr)


def _mask_route(mask, seeds, spacing, connectivity):
    cost = np.where(mask, 1.0, np.inf)
    finder = MCP_Geometric(cost, fully_connected=connectivity == 26, sampling=tuple(spacing))
    distance, _ = finder.find_costs([tuple(point) for point in seeds])
    return finder, distance


def _ba_distances(skeleton, labels, ba, spacing, connectivity):
    points = skeleton[labels[tuple(skeleton.T)] == ba]
    if not len(points):
        return {}
    radius = np.sqrt(3) if connectivity == 26 else 1.0
    pairs = cKDTree(points).query_pairs(radius + 1e-7, output_type="ndarray")
    graph = nx.Graph()
    graph.add_nodes_from(range(len(points)))
    graph.add_weighted_edges_from((i, j, float(np.linalg.norm((points[i] - points[j]) * spacing)))
                                  for i, j in pairs)
    roots = np.flatnonzero(points[:, 2] == points[:, 2].min()).tolist()
    lengths = nx.multi_source_dijkstra_path_length(graph, roots)
    return {tuple(points[i]): distance for i, distance in lengths.items()}


def _stitch_separate_pca(paths, name, labels, ba, value, base_distances, ba_routes, pca_points,
                         spacing, connectivity, offset):
    contacts = defaultdict(list)
    for left, right, _ in _contact_samples(labels, [(ba, value)], 6):
        ba_first = labels[tuple(left.T)] == ba
        ba_voxels = np.where(ba_first[:, None], left, right)
        pca_voxels = np.where(ba_first[:, None], right, left)
        for p, q in zip(ba_voxels, pca_voxels):
            contacts[tuple(q)].append(tuple(p))
    if not contacts or not len(pca_points) or not base_distances:
        return []

    pca_mask = labels == value
    pca_finder, pca_distance = _mask_route(pca_mask, pca_points, spacing, connectivity)
    ba_finder, ba_distance = ba_routes
    neighborhood = ndi.generate_binary_structure(3, 3 if connectivity == 26 else 1)
    components, _ = ndi.label(pca_mask, neighborhood)
    contact_mask = np.zeros(labels.shape, dtype=bool)
    contact_mask[tuple(np.asarray(list(contacts)).T)] = True
    patches, _ = ndi.label(contact_mask, neighborhood)
    sites = defaultdict(list)
    for q, neighbors in contacts.items():
        check_cancelled()
        if np.isfinite(pca_distance[q]):
            for p in neighbors:
                if np.isfinite(ba_distance[p]):
                    sites[(int(components[q]), int(patches[q]))].append((p, q))

    per_component = defaultdict(list)
    for (component, patch), options in sites.items():
        p, q = min(options, key=lambda pair: (
            round(float(ba_distance[pair[0]] + pca_distance[pair[1]]), 4), pair,
        ))
        ba_path = np.asarray(ba_finder.traceback(p))
        pca_path = np.asarray(pca_finder.traceback(q))
        distance = float(base_distances[tuple(ba_path[0])] + ba_distance[p])
        midpoint = ((np.asarray(p) + q) / 2 + offset) * spacing
        per_component[component].append((midpoint, distance, patch, ba_path, pca_path))

    joins = []
    # A component needs one anatomical join. Connecting every qualifying
    # contact patch would introduce alternative loops into the skeleton.
    for component, options in sorted(per_component.items()):
        point, distance, patch, ba_path, pca_path = min(options, key=lambda item: (
            round(medial_coordinate(name, item[0][0]), 5), item[1], item[2],
        ))
        paths.extend((ba_path, pca_path))
        joins.append(dict(side=name, component=component, interface_patch=patch,
                          entry_mm=point.tolist(), ba_distance_mm=distance))
    return joins


def split_posterior_skeleton(points, labels, support, spacing, group_labels, label_map, connectivity,
                             *, independent_labels=()):
    """Keep BA/VA from a shared pass and replace the two PCA label interiors."""
    wanted = set(group_labels)
    values = {name: label_map[name] for name in (*_TRUNK, *_SIDES)
              if name in label_map and label_map[name] in wanted}
    sides = [name for name in _SIDES if name in values]
    if not sides:
        return None
    spacing = np.asarray(spacing, dtype=float)
    posterior = support & np.isin(labels, list(values.values()))
    populated = np.argwhere(posterior)
    if not len(populated) or not np.isin(labels[tuple(populated.T)], [values[name] for name in sides]).any():
        return None
    lower = np.maximum(0, populated.min(axis=0) - 1)
    upper = np.minimum(labels.shape, populated.max(axis=0) + 2)
    box = tuple(slice(a, b) for a, b in zip(lower, upper))
    local = np.where(posterior[box], labels[box], 0)

    # PCA support is part of thinning at the BA tip and bifurcation. Keep the
    # resulting trunk voxels and replace only the skeleton inside each PCA.
    shared = np.argwhere(generate_skeleton_from_mask3d(local > 0, spacing)[1])
    pca_values = [values[name] for name in sides]
    trunk = shared[~np.isin(local[tuple(shared.T)], pca_values)]
    parts = [trunk]
    ba = values.get("BA")
    connected = [name for name in sides if values[name] not in independent_labels]
    lengths = _ba_distances(trunk, local, ba, spacing, connectivity) if ba is not None and connected else {}
    ba_routes = _mask_route(local == ba, lengths, spacing, connectivity) if lengths else None
    joins = []
    for name in sides:
        check_cancelled()
        value = values[name]
        pca = np.argwhere(generate_skeleton_from_mask3d(local == value, spacing)[1])
        parts.append(pca)
        if lengths and name in connected:
            joins.extend(_stitch_separate_pca(parts, name, local, ba, value, lengths, ba_routes, pca,
                                             spacing, connectivity, lower))

    old_voxels = np.rint(np.asarray(points).reshape(-1, 3) / spacing).astype(int)
    within = np.all((old_voxels >= 0) & (old_voxels < labels.shape), axis=1)
    old_voxels = old_voxels[within]
    kept = old_voxels[~np.isin(labels[tuple(old_voxels.T)], list(values.values()))]
    combined = np.unique(np.vstack([kept, *(part + lower for part in parts if len(part))]), axis=0)
    mask = np.zeros_like(support, dtype=bool)
    mask[tuple(combined.T)] = True

    blocked = [[values[s], values[v]] for s in sides for v in ("LVA", "RVA") if v in values]
    if len(sides) == 2:
        blocked.append([values[sides[0]], values[sides[1]]])
    for value in sorted(set(independent_labels) & {values[name] for name in sides}):
        blocked.extend([value, other] for other in sorted(wanted - {value}))
    blocked = [list(pair) for pair in sorted({tuple(sorted(pair)) for pair in blocked})]
    interfaces = [[ba, values[side]] for side in connected] if ba is not None else []
    return combined * spacing, mask, dict(blocked_label_pairs=blocked, face_only_label_pairs=interfaces, joins=joins)
