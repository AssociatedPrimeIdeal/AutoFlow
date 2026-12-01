"""Velocity-based estimates of ordered plane A minus plane B pressure (Pa)."""
from itertools import product

import numpy as np
from scipy.ndimage import binary_erosion, find_objects, label

from ...task_control import TaskCancelled, check_cancelled
from ..surfaces import _build_branch_grid
from .pressure import _build_ste_mac_system, _pressure_stencil, _solve_ste_system
from .sampling import (_add_labeled_plane_support_meshes, _build_mask_phase_lookup,
                       _build_plane_support_mesh_cache, _get_plane_metric_slice_spec,
                       _sample_field_from_slice_spec, _target_label_for_plane)


def _cap_load(points, areas, support, spacing, lower):
    """Distribute cut-cell area to supported velocity nodes by trilinear interpolation."""
    position = points / spacing - lower
    base = np.floor(position).astype(int)
    fraction = position-base
    load = np.zeros(support.shape, dtype=float)
    # Ignore quadrature points lacking complete interpolation support.
    valid = np.ones(len(points), bool)
    contributions = []
    for step in product((0, 1), repeat=3):
        indices = base+step
        weight = np.prod(np.where(step, fraction, 1-fraction), axis=1)
        inside = np.all((indices >= 0) & (indices < support.shape), axis=1)
        ids = tuple(np.clip(indices, 0, np.array(support.shape)-1).T)
        valid &= (weight <= 1e-7) | (inside & support[ids])
        contributions.append((ids, weight))
    for ids, weight in contributions:
        np.add.at(load, ids, areas*weight*valid)
    load[~support] = 0
    return load


def _virtual_drop(flow, mask, t, planes, cuts, spacing, rr, rho, viscosity, cache):
    centers = np.asarray([p.center for p in planes])
    delta = centers[1]-centers[0]
    normals = np.asarray([p.normal for p in planes], float)
    normals /= np.linalg.norm(normals, axis=1)[:, None]
    axial = normals @ delta
    if np.linalg.norm(delta) == 0 or np.any(abs(axial) <= .05*np.linalg.norm(delta)):
        raise ValueError('The two planes must define distinct transverse cuts.')
    occupied = np.argwhere(mask[..., t])
    inside = np.ones(len(occupied), bool)
    for center, normal, sign in zip(centers, normals, [np.sign(axial[0]), -np.sign(axial[1])]):
        # Include nodes used to interpolate the pressure functional at oblique cuts.
        distance = ((occupied*spacing-center) @ normal)*sign
        inside &= distance > -np.sum(abs(normal)*spacing)+1e-7
    bounded = occupied[inside]
    if not len(bounded):
        raise ValueError('No lumen between these cuts.')
    lower = np.maximum(bounded.min(0)-1, 0)
    upper = np.minimum(bounded.max(0)+2, mask.shape[:3])
    box = tuple(slice(a,b) for a,b in zip(lower,upper))
    local = mask[box]
    nt = flow.shape[3]
    valid = local[..., t] & np.isfinite(flow[box][..., t, :]).all(-1)
    support = binary_erosion(valid)
    for phase in ((t-1)%nt, (t+1)%nt):
        support &= local[..., phase] & np.isfinite(flow[box][..., phase, :]).all(-1)
    between = np.zeros_like(support)
    between[tuple((bounded-lower).T)] = True
    support &= between
    caps = [_cap_load(points, areas, support, spacing, lower) for points, areas in cuts]
    components, _ = label(support)
    connected = [np.unique(components[cap > 0]) for cap in caps]
    if any(len(ids) != 1 for ids in connected) or connected[0][0] != connected[1][0]:
        raise ValueError('Both cuts need supported samples on one connected lumen.')
    support = components == connected[0][0]
    crop = find_objects(support.astype(np.uint8))[0]
    support = support[crop]
    lower = lower + [axis.start for axis in crop]
    source = caps[0][crop]/caps[0].sum() - caps[1][crop]/caps[1].sum()
    if np.abs(source).sum() < 1e-8:
        raise ValueError('The two cuts coincide on the velocity grid.')
    ds = spacing*.001
    # The auxiliary field depends only on local geometry and cap area weights.
    key = (support.shape, support.tobytes(), source[support].tobytes())
    if key != cache.get('key'):
        system = _build_ste_mac_system(support, ds)
        if system['fallback']:
            raise ValueError('Insufficient interior faces between the cuts.')
        nf = system['face_count']
        divergence = source[support]/np.prod(ds)
        rhs = np.r_[np.zeros(nf), divergence[system['pressure_indices']]]
        virtual = _solve_ste_system(system, rhs)[:nf]
        face_axis = system['face_axis']
        balance = np.zeros(support.shape)
        left, right = tuple(system['face_low'].T), tuple(system['face_high'].T)
        np.add.at(balance, left, virtual/ds[face_axis])
        np.add.at(balance, right, -virtual/ds[face_axis])
        if np.max(abs(balance[support]-divergence)) > 1e-5*np.max(abs(divergence)):
            raise ValueError('Virtual flux conservation failed on this segment.')
        cache.update(key=key, left=left+(face_axis,), right=right+(face_axis,),
                     work=-np.prod(ds)*virtual)
    local_indices = np.nonzero(support)
    global_indices = tuple(i+offset for i,offset in zip(local_indices,lower))
    phases = np.full(len(local_indices[0]), t)
    grad = np.zeros(support.shape+(3,), np.float32)
    grad[local_indices] = _pressure_stencil(flow, global_indices+(phases,), rr*.001/nt,
                                            ds, rho, viscosity*.001, True)
    return float(cache['work'] @ (.5*(grad[cache['left']].astype(float)+grad[cache['right']])))


def compute_velocity_pressure_difference(planes, data, method, rho, viscosity, rr):
    if method not in ('bernoulli', 'advective', 'virtual_work') or len(planes) != 2:
        raise ValueError('Select two planes and a velocity-based pressure method.')
    mask = np.asarray(data['mask'], bool)
    flow = np.asarray(data['flow'])
    nt = flow.shape[3]
    if mask.ndim == 3:
        mask = mask[..., None]
    mask = np.broadcast_to(mask, mask.shape[:3]+(nt,))
    spacing, field_spacing = np.asarray(data['spacing']), np.asarray(data['field_spacing'])
    origin = np.asarray(data['origin'])
    if method == 'virtual_work' and (mask.shape != flow.shape[:4] or not np.allclose(spacing,field_spacing)):
        raise ValueError('Virtual work requires segmentation on the native velocity grid.')
    if not np.isfinite([rho, viscosity, rr]).all() or rho <= 0 or viscosity < 0 or rr <= 0:
        raise ValueError('Check the fluid density, viscosity and cardiac period.')
    lookup = _build_mask_phase_lookup(mask)
    grid_origin = origin-.5*spacing
    meshes = _build_plane_support_mesh_cache(mask, lookup, spacing, grid_origin, planes=planes)
    labels = data['labels4'] if data['labels4'] is not None else data['labels3']
    _add_labeled_plane_support_meshes(meshes, mask, labels, planes, spacing, grid_origin)
    branches = _build_branch_grid(data['branches'], spacing, grid_origin)
    targets = [_target_label_for_plane(p, data['branches'], spacing, origin) for p in planes]
    caches = [{}, {}]
    virtual_cache = {}
    rates, energy, peaks = np.full((3, nt, 2), np.nan)
    values, reasons = [None]*nt, ['']*nt
    delta = np.asarray(planes[1].center)-planes[0].center
    for t in range(nt):
        check_cancelled()
        cuts = []
        for i, plane in enumerate(planes):
            spec = _get_plane_metric_slice_spec(caches[i], mask, lookup, meshes, plane,t,spacing,origin,
                branch_grid=branches,target_label=targets[i],segmentation_labels_3d=data['labels3'],
                segmentation_labels_4d=data['labels4'],voxel_centered=True)
            if spec is None:
                reasons[t] = f'Plane {"AB"[i]} has no ROI.'
                break
            areas = np.asarray(spec['areas'], float)
            kwargs = dict(field_spacing=field_spacing, mask_spacing=spacing, origin=origin)
            v = _sample_field_from_slice_spec(flow[...,t,:], mask.shape[:3], 'flow', spec, **kwargs)*.01
            keep = (areas > 0) & np.all(np.isfinite(v),axis=1)
            noise = data.get('noise_mask')
            if noise is not None:
                noise_t = noise[...,min(t,noise.shape[3]-1)] if noise.ndim == 4 else noise
                keep &= _sample_field_from_slice_spec(noise_t, mask.shape[:3], 'noise_support', spec, **kwargs).astype(bool)
            if not np.any(keep):
                reasons[t] = f'Plane {"AB"[i]} has no usable velocity samples.'
                break
            if method == 'virtual_work':
                cuts.append((np.asarray(spec['_region'].cell_centers().points)[keep]-origin, areas[keep]))
                continue
            normal = np.asarray(plane.normal, float)
            normal = normal/np.linalg.norm(normal)
            normal_v = v[keep].astype(float) @ normal
            peaks[t,i] = np.max(abs(normal_v))
            orientation = normal @ delta
            if method == 'advective' and abs(orientation) <= 1e-6*np.linalg.norm(delta):
                reasons[t] = 'Cannot orient both transverse cuts along this segment.'
                break
            flux = np.sign(orientation)*normal_v*areas[keep]*1e-6
            rates[t,i] = flux.sum()
            energy[t,i] = .5*rho*np.sum(flux*np.sum(v[keep].astype(float)**2,axis=1))
        if reasons[t]:
            continue
        if method == 'bernoulli':
            values[t] = float(.5*rho*(peaks[t,1]**2-peaks[t,0]**2))
        elif method == 'virtual_work':
            try:
                values[t] = _virtual_drop(flow, mask, t, planes, cuts, spacing, rr, rho, viscosity, virtual_cache)
            except TaskCancelled:
                raise
            except (ValueError, RuntimeError) as exc:
                reasons[t] = str(exc)
    if method == 'advective':
        mean_flow = rates.mean(axis=1)
        peak = np.max(abs(mean_flow[np.isfinite(mean_flow)]), initial=0.)
        for t, q in enumerate(mean_flow):
            if reasons[t]:
                continue
            if rates[t,0]*rates[t,1] <= 0 or abs(q) <= .02*peak:
                reasons[t] = 'Opposing flow or net flow at or below 2% of peak.'
            else:
                values[t] = float((energy[t,1]-energy[t,0])/q)
    finite = [v for v in values if v is not None]
    return dict(pressure_difference_Pa_t=values, valid_t=[v is not None for v in values],
                reason_t=reasons, mean_Pa=float(np.mean(finite)) if len(finite)==nt else None,
                peak_abs_Pa=float(np.max(np.abs(finite))) if finite else None)
