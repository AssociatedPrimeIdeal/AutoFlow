"""Native-grid sampling and mask-boundary operations for skeleton graph cleanup."""
import itertools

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


def clip_graph_to_masks(graph, native, native_spacing, working, working_spacing, *, origin=(0, 0, 0)):
    """Split edges at voxel faces, preserving only positive-length supported runs."""
    grids = [(np.asarray(mask), np.asarray(step, float)) for mask, step in
             ((native, native_spacing), (working, working_spacing)) if mask is not None]
    if any(mask.ndim != 3 or np.any(step <= 0) for mask, step in grids):
        raise ValueError("Clipping requires 3D masks and positive spacing")
    report = dict(schema="autoflow.graph_mask_clip.v1", input_edges=len(graph.edges),
                  output_edges=len(graph.edges), changed_edges=0, outside_mm=0., records=[])
    if not grids:
        report["status"] = "no_mask"
        return graph, report
    vertices = np.asarray(graph.points, float)
    origin = np.asarray(origin, float)
    points = list(vertices)
    edges = []
    for edge_index, (i, j) in enumerate(graph.edges):
        if edge_index % 256 == 0:
            check_cancelled()
        a, b = vertices[i], vertices[j]
        delta = b - a
        cuts = [0., 1.]
        for _, step in grids:
            cuts.extend(_face_parameters((a-origin)/step, (b-origin)/step))
        bounds = np.unique(np.clip(cuts, 0., 1.))
        intervals = []
        for lo, hi in zip(bounds, bounds[1:]):
            if hi - lo <= 1e-12:
                continue
            center = a + (.5 * (lo + hi)) * delta
            inside = all(_in_voxel_solid(mask, (center-origin)/step) for mask, step in grids)
            if intervals and intervals[-1][2] == inside:
                intervals[-1] = (intervals[-1][0], hi, inside)
            else:
                intervals.append((lo, hi, inside))
        if all(inside for _, _, inside in intervals):
            edges.append((i, j))
            continue
        report["changed_edges"] += 1
        for lo, hi, inside in intervals:
            start, end = a + lo * delta, a + hi * delta
            if not inside:
                length = float(np.linalg.norm(end-start))
                report["outside_mm"] += length
                report["records"].append(dict(input_edge=int(edge_index), points_mm=[start.tolist(), end.tolist()],
                                              outside_mm=length, decision="removed", reason="outside_mask"))
                continue
            left, right = i, j
            if lo > 0:
                left = len(points)
                points.append(start)
            if hi < 1:
                right = len(points)
                points.append(end)
            edges.append((left, right))
    original_used = set(np.asarray(graph.edges).ravel().tolist())
    isolated = [i for i, pos in enumerate(vertices) if i not in original_used
                and all(_in_voxel_solid(m, (pos-origin)/s) for m,s in grids)]
    report["removed_isolated"] = len(vertices) - len(original_used) - len(isolated)
    if not report["changed_edges"] and not report["removed_isolated"]:
        report["status"] = "unchanged"
        return graph, report
    edges = np.asarray(edges, int).reshape(-1, 2)
    used = np.union1d(edges.ravel(), np.array(isolated, int))
    clipped = GraphData(points=np.asarray(points, float).reshape(-1, 3)[used],
                        edges=np.searchsorted(used, edges))
    report.update(output_edges=len(edges), status="applied", boundary_nodes=np.flatnonzero(used >= len(vertices)).tolist())
    return clipped, report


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


def weighted_flow_direction(points, flow, labels, mask, spacing, origin=(0,0,0)):
    """Average visible same-label native samples equally at each midpoint and phase."""
    spacing = np.broadcast_to(np.asarray(spacing, float), (3,))
    if np.any(~np.isfinite(spacing)) or np.any(spacing <= 0):
        raise ValueError("Velocity spacing must be finite and positive")
    min_spacing = float(spacing.min())
    radius = 2*min_spacing
    result = dict(flow_sign=1, flow_confidence=None, flow_alignment=None, flow_signal_available=False,
                  flow_direction_status="flow_unavailable", weighting="uniform", min_spacing_mm=min_spacing, radius_mm=radius,
                  numerator=0., denominator=0., valid_segment_phase_pairs=0, midpoint_count=0,
                  possible_segment_phase_pairs=0, neighbors_min=None, neighbors_max=None, neighbors_mean=None)
    if flow is None:
        return result
    field = np.asarray(flow)
    if field.ndim == 4:
        field = field[..., None, :]
    if field.ndim != 5 or field.shape[-1] != 3:
        raise ValueError("Expected native vector field with shape X,Y,Z,T,3")
    nt = field.shape[3]
    for arr in (labels,mask):
        if arr is not None and (arr.shape[:3]!=field.shape[:3] or arr.ndim not in (3,4)
                                or (arr.ndim==4 and arr.shape[3] not in (1,nt))):
            raise ValueError("Flow-C labels and masks must share the native velocity grid")
    mid, dl = _samples(np.asarray(points,float), .5*min_spacing)
    result.update(midpoint_count=len(mid), possible_segment_phase_pairs=len(mid)*nt)
    neighbor_sum = 0
    spatial_shape = np.array(field.shape[:3])
    width = np.floor(radius/spacing+.5).astype(int)
    offsets = np.array(list(itertools.product(*(range(-int(w),int(w)+1) for w in width))))
    for start in range(0,len(mid),64):
        check_cancelled()
        xyz = (mid[start:start+64]-origin)/spacing
        steps = dl[start:start+64]
        center = np.rint(xyz).astype(int)
        nearby = center[:,None,:]+offsets
        distance2 = np.sum(((nearby-xyz[:,None,:])*spacing)**2, axis=2)
        good = (np.all((nearby>=0)&(nearby<spatial_shape),axis=2)
                & np.all((center>=0)&(center<spatial_shape),axis=1)[:,None]
                & (distance2 <= radius**2+1e-12))
        rows,cols = np.nonzero(good)
        if not len(rows):
            continue
        neighbor = nearby[rows,cols]
        first = xyz[rows]
        delta = neighbor-first
        center_label = _sample_labels(labels,mask,center[rows],nt)
        visible = (center_label>0) & (_sample_labels(labels,mask,neighbor,nt)==center_label)
        # Within the sampling radius the sightline crosses at most two faces along each native axis.
        # Check every intervening positive-length voxel interval, including diagonal ones.
        with np.errstate(divide="ignore", invalid="ignore"):
            sign = np.sign(delta)
            bounds = [(center[rows]+sign*offset-first)/delta for offset in (.5,1.5)]
        bounds = np.column_stack((np.zeros(len(rows)), *bounds, np.ones(len(rows))))
        bounds = np.sort(np.where((bounds>0)&(bounds<1),bounds,np.where(bounds<=0,0.,1.)),axis=1)
        for k in range(bounds.shape[1]-1):
            lo,hi = bounds[:,k],bounds[:,k+1]
            active = hi-lo>1e-12
            if active.any():
                cells = np.floor(first[active]+(.5*(lo[active]+hi[active]))[:,None]*delta[active]+.5).astype(int)
                cells = np.clip(cells,0,spatial_shape-1)
                visible[active] &= _sample_labels(labels,mask,cells,nt)==center_label[active]
        vectors = np.asarray(field[tuple(neighbor.T)],float)
        visible &= np.all(np.isfinite(vectors),axis=-1)
        vectors = np.where(visible[...,None],vectors,0.)
        projected = np.einsum("ntd,nd->nt",vectors,steps[rows])
        speed_length = np.linalg.norm(vectors,axis=-1)*np.linalg.norm(steps[rows],axis=1)[:,None]
        # np.nonzero enumerates the rows in order, so each group is one midpoint.
        group_starts = np.r_[0,np.flatnonzero(np.diff(rows))+1]
        counts = np.add.reduceat(visible.astype(np.int32),group_starts,axis=0)
        valid = counts>0
        if not np.any(valid):
            continue
        for name,term in (("numerator",projected),("denominator",speed_length)):
            totals = np.add.reduceat(term,group_starts,axis=0)
            result[name] += float(np.sum(totals[valid]/counts[valid]))
        counts = counts[valid]
        neighbor_sum += int(counts.sum())
        result["valid_segment_phase_pairs"] += len(counts)
        old_min,old_max=result["neighbors_min"],result["neighbors_max"]
        result["neighbors_min"]=int(counts.min()) if old_min is None else min(old_min,int(counts.min()))
        result["neighbors_max"]=int(counts.max()) if old_max is None else max(old_max,int(counts.max()))
    if result["valid_segment_phase_pairs"]:
        result["neighbors_mean"]=neighbor_sum/result["valid_segment_phase_pairs"]
    if result["denominator"]>1e-12:
        alignment = float(np.clip(result["numerator"]/result["denominator"],-1.,1.))
        result.update(flow_sign=-1 if alignment<0 else 1, flow_alignment=alignment,
                      flow_confidence=abs(alignment),flow_signal_available=True,
                      flow_direction_status="reliable" if abs(alignment)>=.05 else "flow_direction_unreliable")
    return result
