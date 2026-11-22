"""Native-grid sampling and mask-boundary operations for skeleton graph cleanup."""
import itertools

import networkx as nx

import numpy as np

from ..core.models import GraphData
from ..task_control import check_cancelled


def _face_parameters(a, b):
    delta = b - a
    crossings = []
    for start, change in zip(a, delta):
        if abs(change) > 1e-14:
            lo, hi = sorted((start, start + change))
            faces = np.arange(np.floor(lo + .5) + .5, hi, 1.)
            crossings.extend((faces - start) / change)
    return crossings


def _in_voxel_solid(mask, point):
    # A path on a shared face belongs to the closure of either foreground voxel.
    nearest = np.floor(point + .5).astype(int)
    shape = mask.shape
    if all(0 <= i < s for i, s in zip(nearest, shape)) and mask[tuple(nearest)]:
        return True
    limits = [range(int(np.ceil(x - .5 - 1e-10)), int(np.floor(x + .5 + 1e-10)) + 1)
              for x in point]
    return any(all(0 <= i < s for i, s in zip(cell, shape)) and mask[cell]
               for cell in itertools.product(*limits))


def _mask_runs(a, b, mask, spacing, origin):
    """Positive-length inside/outside runs on one edge, in edge coordinates."""
    cuts = [0., 1., *_face_parameters((a - origin) / spacing, (b - origin) / spacing)]
    bounds = np.unique(np.clip(cuts, 0., 1.))
    runs = []
    for lo, hi in zip(bounds, bounds[1:]):
        if hi <= lo:
            continue
        center = a + (lo + hi) * .5 * (b - a)
        inside = _in_voxel_solid(mask, (center - origin) / spacing)
        if runs and runs[-1][2] == inside:
            runs[-1] = (runs[-1][0], hi, inside)
        else:
            runs.append((lo, hi, inside))
    return runs


def _outside_connectors(outside_edges, supported):
    """Keep exterior blocks on paths between two distinct mask contacts."""
    if not outside_edges:
        return set()
    outside = nx.Graph()
    outside.add_edges_from(outside_edges)
    # Each biconnected block gets its own tree node. A cycle hanging from one
    # contact is a removable leaf block; a cycle between two contacts survives.
    forest = nx.Graph()
    blocks = []
    for i, edges in enumerate(nx.biconnected_component_edges(outside)):
        block = ('block', i)
        blocks.append((block, edges))
        forest.add_edges_from((block, n) for edge in edges for n in edge)
    leaves = [n for n, degree in forest.degree() if degree <= 1 and n not in supported]
    while leaves:
        n = leaves.pop()
        if n not in forest:
            continue
        neighbors = list(forest[n])
        forest.remove_node(n)
        for other in neighbors:
            if forest.degree(other) <= 1 and other not in supported:
                leaves.append(other)
    return {tuple(sorted(edge)) for block, edges in blocks if block in forest for edge in edges}


def clip_graph_to_working_mask(graph, working, working_spacing, *, origin=(0, 0, 0)):
    """Trim exterior tips and unsupported pieces while preserving interior routes."""
    report = dict(schema="autoflow.graph_mask_clip.v2", mask_source="skeleton_working_mask",
                  input_edges=len(graph.edges), output_edges=len(graph.edges), changed_edges=0,
                  outside_mm=0., retained_outside_mm=0., records=[], removed_isolated=0,
                  boundary_nodes=[], status="unchanged")
    if working is None:
        report["status"] = "no_mask"
        return graph, report
    mask = np.asarray(working, dtype=bool)
    spacing = np.asarray(working_spacing, dtype=float)
    origin = np.asarray(origin, dtype=float)
    if mask.ndim != 3 or spacing.shape != (3,) or not np.all(np.isfinite(spacing)) or np.any(spacing <= 0):
        raise ValueError("Clipping requires a 3D working mask and three positive finite spacings")
    vertices = np.asarray(graph.points, dtype=float)
    points = list(vertices)
    supported = set()
    outside_edges = []
    edge_runs = []
    for edge_index, (i, j) in enumerate(graph.edges):
        if edge_index % 256 == 0:
            check_cancelled()
        a, b = vertices[i], vertices[j]
        segments = []
        left = int(i)
        for lo, hi, inside in _mask_runs(a, b, mask, spacing, origin):
            if hi == 1.:
                right = int(j)
            else:
                right = len(points)
                points.append(a + hi * (b - a))
            segments.append((left, right, inside))
            if inside:
                supported.update((left, right))
            else:
                outside_edges.append((left, right))
            left = right
        edge_runs.append(segments)
    protected = _outside_connectors(outside_edges, supported)
    kept_edges = []
    for index, segments in enumerate(edge_runs):
        start = end = None
        changed = False
        for left, right, inside in segments:
            keep = inside or tuple(sorted((left, right))) in protected
            if not inside:
                a, b = points[left], points[right]
                length = float(np.linalg.norm(b - a))
                report["records"].append(dict(input_edge=index, points_mm=[a.tolist(), b.tolist()],
                    outside_mm=length, decision="retained" if keep else "removed",
                    reason="outside_connects_supported_runs" if keep else "outside_mask"))
                report["retained_outside_mm" if keep else "outside_mm"] += length
            if keep:
                if start is None:
                    start = left
                end = right
            else:
                changed = True
                if start is not None:
                    kept_edges.append((start, end))
                    start = None
        if start is not None:
            kept_edges.append((start, end))
        report["changed_edges"] += int(changed)
    original_used = set(np.asarray(graph.edges).ravel().tolist())
    isolated = [i for i, point in enumerate(vertices) if i not in original_used
                and _in_voxel_solid(mask, (point - origin) / spacing)]
    report["removed_isolated"] = len(vertices) - len(original_used) - len(isolated)
    if not report["changed_edges"] and not report["removed_isolated"]:
        return graph, report
    edges = np.asarray(kept_edges, dtype=int).reshape(-1, 2)
    used = np.union1d(edges.ravel(), np.asarray(isolated, dtype=int))
    clipped = GraphData(points=np.asarray(points, dtype=float).reshape(-1, 3)[used],
                        edges=np.searchsorted(used, edges))
    report.update(output_edges=len(edges), status="applied",
                  boundary_nodes=np.flatnonzero(used >= len(vertices)).tolist())
    return clipped, report


def clip_graph_to_masks(graph, native, native_spacing, working, working_spacing, *, origin=(0, 0, 0)):
    """Compatibility entry point for callers supplying the former native mask."""
    return clip_graph_to_working_mask(graph, working, working_spacing, origin=origin)


def _samples(points, step):
    midpoints, displacements = [], []
    for a,b in zip(points, points[1:]):
        delta = b-a
        length = np.linalg.norm(delta)
        if length <= 1e-12:
            continue
        count = int(np.ceil(length/step))
        midpoints.append(a + ((np.arange(count)+.5)/count)[:, None]*delta)
        displacements.append(np.broadcast_to(delta/count, (count,3)))
    if not midpoints:
        return np.empty((0,3)), np.empty((0,3))
    return np.vstack(midpoints), np.vstack(displacements)


def _sample_labels(labels, mask, indices, count):
    coords = tuple(indices.T)
    values = labels[coords] if labels is not None else np.ones((len(indices),1), bool)
    if values.ndim == 1:
        values = values[:, None]
    if mask is not None:
        valid = mask[coords]
        if valid.ndim == 1:
            valid = valid[:, None]
        values = np.where(valid, values, 0)
    return np.broadcast_to(values, (len(indices), count))


def weighted_flow_direction(points, flow, labels, mask, spacing, origin=(0, 0, 0), *,
                            include_phase_score=False):
    """Integrate signed tangent alignment and optionally score each phase separately."""
    spacing = np.broadcast_to(np.asarray(spacing, float), (3,))
    if np.any(~np.isfinite(spacing)) or np.any(spacing <= 0):
        raise ValueError("Velocity spacing must be finite and positive")
    min_spacing = float(spacing.min())
    result = dict(flow_sign=1, flow_confidence=None, flow_alignment=None, flow_signal_available=False,
                  flow_direction_status="flow_unavailable", sampling="native_centerline_nearest",
                  weighting="none", min_spacing_mm=min_spacing, numerator=0., denominator=0.,
                  valid_segment_phase_pairs=0, midpoint_count=0, possible_segment_phase_pairs=0)
    if include_phase_score:
        result.update(phase_projection_numerator=0., phase_flow_confidence=None)
    if flow is None:
        return result
    field = np.asarray(flow)
    if field.ndim == 4:
        field = field[..., None, :]
    if field.ndim != 5 or field.shape[-1] != 3:
        raise ValueError("Expected native vector field with shape X,Y,Z,T,3")
    nt = field.shape[3]
    phase_projection = np.zeros(nt, dtype=float) if include_phase_score else None
    for array in (labels, mask):
        if array is not None and (array.shape[:3] != field.shape[:3] or array.ndim not in (3, 4)
                                  or (array.ndim == 4 and array.shape[3] not in (1, nt))):
            raise ValueError("Flow-C labels and masks must share the native velocity grid")
    midpoints, displacements = _samples(np.asarray(points, float), .5 * min_spacing)
    result.update(midpoint_count=len(midpoints), possible_segment_phase_pairs=len(midpoints) * nt)
    shape = np.asarray(field.shape[:3])
    origin = np.asarray(origin, float)
    for start in range(0, len(midpoints), 1024):
        check_cancelled()
        voxels = np.rint((midpoints[start:start + 1024] - origin) / spacing).astype(int)
        inside = np.all((voxels >= 0) & (voxels < shape), axis=1)
        voxels = voxels[inside]
        steps = displacements[start:start + 1024][inside]
        if not len(voxels):
            continue
        vectors = np.asarray(field[tuple(voxels.T)], float)
        valid = (_sample_labels(labels, mask, voxels, nt) > 0) & np.all(np.isfinite(vectors), axis=-1)
        vectors = np.where(valid[..., None], vectors, 0.)
        projected = np.einsum("ntd,nd->nt", vectors, steps)
        speed_length = np.linalg.norm(vectors, axis=-1) * np.linalg.norm(steps, axis=1)[:, None]
        result["numerator"] += float(projected.sum())
        if phase_projection is not None:
            phase_projection += projected.sum(axis=0)
        result["denominator"] += float(speed_length.sum())
        result["valid_segment_phase_pairs"] += int(valid.sum())
    if result["denominator"] > 1e-12:
        alignment = float(np.clip(result["numerator"] / result["denominator"], -1., 1.))
        result.update(flow_sign=-1 if alignment < 0 else 1, flow_alignment=alignment,
                      flow_confidence=abs(alignment), flow_signal_available=True,
                      flow_direction_status="reliable" if abs(alignment) >= .05 else "flow_direction_unreliable")
        if phase_projection is not None:
            numerator = float(np.abs(phase_projection).sum())
            result.update(phase_projection_numerator=numerator,
                          phase_flow_confidence=float(np.clip(numerator / result["denominator"], 0., 1.)))
    return result
