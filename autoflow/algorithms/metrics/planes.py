"""Basic plane flow, area and velocity metrics with isolated-process dispatch."""

import os
import numpy as np
from ...task_control import check_cancelled, task_scope
from ...core.resources import available_cpu_threads, bounded_workers
from ..paths import _determine_plane_forward, _vector_orientation_text
from ..surfaces import _build_branch_grid

from ._common import _ensure_flow5d
from ._parallel import (
    _PlaneProcessToken,
    _mark_plane_process_progress,
    _wait_plane_processes,
)
from .consistency import apply_internal_consistency_to_metrics
from .sampling import (
    _add_labeled_plane_support_meshes,
    _build_mask_phase_lookup,
    _build_plane_support_mesh_cache,
    _get_plane_metric_slice_spec,
    _sample_field_from_slice_spec,
    _target_label_for_plane,
)


def _prepare_noise_keep_mask(noise_keep_mask, flow_shape):
    if noise_keep_mask is None:
        return None
    keep = np.asarray(noise_keep_mask, dtype=bool)
    if keep.ndim == 3:
        keep = keep[..., np.newaxis]
    if (keep.ndim != 4 or keep.shape[:3] != tuple(flow_shape[:3])
            or keep.shape[3] not in (1, int(flow_shape[3]))):
        raise ValueError("noise_keep_mask must use the velocity XYZ grid with one or T frames")
    return keep


def compute_plane_metrics(flow_xyzt3, segmask_binary_4d, spacing, origin, planes, RR=1000.0,
                          branch_labels_3d=None, path_info=None, forks=None,
                          paths=None, return_qc=False, segmentation_labels_3d=None,
                          segmentation_labels_4d=None, skip_support_mesh=False,
                          progress_callback=None, sampling_context=None, flow_spacing=None,
                          noise_keep_mask=None):
    """Measure the full ROI area and an optional noise-screened effective area.

    ``noise_keep_mask`` is an explicit binary keep region on the velocity grid.
    It screens flow/velocity samples without changing or reconnecting the ROI.
    ``area_mm2`` remains the full ROI area for compatibility.
    """
    flow = _ensure_flow5d(flow_xyzt3)
    noise_keep_mask = _prepare_noise_keep_mask(noise_keep_mask, flow.shape)
    mask = np.asarray(segmask_binary_4d, dtype=bool)
    spacing = np.asarray(spacing, dtype=float).reshape(-1)[:3]
    origin = np.asarray(origin, dtype=float).reshape(-1)[:3]
    voxel_centered = flow_spacing is not None
    grid_origin = origin-0.5*spacing if voxel_centered else origin
    if flow.ndim != 5 or flow.shape[-1] != 3:
        raise ValueError(f"flow must be XYZTV, got {flow.shape}")
    if mask.ndim == 3:
        mask = np.repeat(mask[..., np.newaxis], flow.shape[3], axis=3)
    elif mask.ndim == 4 and mask.shape[3] == 1 and flow.shape[3] > 1:
        mask = np.repeat(mask, flow.shape[3], axis=3)
    if mask.shape[3] != flow.shape[3]:
        raise ValueError(f"mask time dimension {mask.shape[3]} does not match flow {flow.shape[3]}")
    Nt = int(flow.shape[3])
    # A replacement ROI is already an explicit local cut; branch ownership is
    # not sampled for that path. The frame-only contour update can therefore
    # skip constructing the full-volume branch grid as well.
    if sampling_context is not None:
        sampling_context.validate(segmask_binary_4d, spacing, origin)
    branch_grid = (sampling_context.branch_grid if sampling_context is not None else
                   None if bool(skip_support_mesh) else _build_branch_grid(branch_labels_3d, spacing, grid_origin))
    mask_phase_lookup = (sampling_context.phase_lookup if sampling_context is not None else
                         _build_mask_phase_lookup(mask))
    # ROI replacement edits build a small local support mesh inside
    # ``_build_plane_slice_region``. Avoid eagerly meshing the entire 3-D mask
    # for the common one-frame contour-edit case.
    needs_support_mesh = not bool(skip_support_mesh)
    support_mesh_cache = (
        (sampling_context.support_mesh_cache if sampling_context is not None else
         _build_plane_support_mesh_cache(mask, mask_phase_lookup, spacing, grid_origin, planes=planes))
        if needs_support_mesh else None
    )
    if support_mesh_cache is not None and sampling_context is None:
        _add_labeled_plane_support_meshes(
            support_mesh_cache, mask,
            segmentation_labels_4d if segmentation_labels_4d is not None else segmentation_labels_3d,
            planes, spacing, grid_origin
        )
    mask_static = all(int(rep_t) == 0 for rep_t in mask_phase_lookup)
    mask_template = mask[..., 0] if mask_static else None

    paths_lookup = None
    if paths is not None:
        paths_lookup = [np.asarray(p, dtype=float).reshape(-1, 3) for p in paths]

    if len(planes) == 0:
        empty_qc = {"path_ic": {}, "segmentation_label_ic": {}, "fork_ic": {}, "forks": []}
        if return_qc:
            return [], empty_qc
        return []

    results = []
    total_planes = len(planes)
    for plane_index, plane in enumerate(planes, start=1):
        check_cancelled()
        target_label = None
        if branch_labels_3d is not None:
            target_label = int(getattr(plane, "label", 0) or 0)
            if target_label <= 0:
                target_label = _target_label_for_plane(plane, branch_labels_3d, spacing, origin)
        pp = None
        if paths_lookup is not None:
            pi = int(getattr(plane, "path_index", -1))
            if 0 <= pi < len(paths_lookup):
                pp = paths_lookup[pi]
        results.append(_compute_single_plane_metric(
            (flow, mask, spacing, origin, plane, Nt, RR,
             branch_grid, target_label, path_info, pp, mask_template, mask_phase_lookup,
             support_mesh_cache, segmentation_labels_3d, segmentation_labels_4d, flow_spacing,
             noise_keep_mask),
            sampling_context=sampling_context,
        ))
        if progress_callback is not None:
            progress_callback({
                "stage": "plane_metric",
                "current": int(plane_index),
                "total": int(total_planes),
                "message": f"Calculated plane metrics ({plane_index}/{total_planes})",
            })

    results, qc = apply_internal_consistency_to_metrics(results, path_info=path_info, forks=forks)
    for plane_index, metric in enumerate(results):
        if isinstance(metric, dict):
            metric["plane_index"] = int(plane_index)
    if return_qc:
        return results, qc
    return results


def _compute_single_plane_metric(args, sampling_context=None):
    (flow, mask, spacing, origin, plane, Nt, RR, branch_grid, target_label,
     path_info, path_points, mask_template, mask_phase_lookup,
     support_mesh_cache, segmentation_labels_3d, segmentation_labels_4d, flow_spacing,
     noise_keep_mask) = args
    normal = np.asarray(plane.normal, dtype=float).reshape(3)
    normal = normal / (np.linalg.norm(normal) + 1e-12)

    forward_sign, forward_sign_source, local_tangent, ntc = _determine_plane_forward(
        plane, path_points, path_info, eps=0.1,
    )

    peakv_abs = 0.0
    peakv_fwd = 0.0
    peakv_rev = 0.0
    flowrate = []        
    flowrate_fwd = []     
    flowrate_rev = []     
    area = []
    effective_area = []
    noise_support = [None] * Nt
    cut_support = [None] * Nt
    meanv_t = []         
    meanv_fwd_t = []     
    meanv_rev_t = []     
    slice_cache = sampling_context.slice_cache(plane) if sampling_context is not None else {}
    roi_source_frame_t = []
    roi_carried_forward_t = []
    roi_interpolated_t, roi_source_frames_t, roi_interpolation_weight_t, roi_resolution_t = [], [], [], []
    sample_valid = []
    peak_abs_t, peak_forward_t, peak_reverse_t = [], [], []

    for t in range(Nt):
        check_cancelled()
        sample_valid.append(False)
        peak_abs_t.append(0.0)
        peak_forward_t.append(0.0)
        peak_reverse_t.append(0.0)
        slice_spec = _get_plane_metric_slice_spec(
            slice_cache, mask, mask_phase_lookup, support_mesh_cache, plane, t,
            spacing, origin, branch_grid=branch_grid, target_label=target_label,
            segmentation_labels_3d=segmentation_labels_3d,
            segmentation_labels_4d=segmentation_labels_4d, voxel_centered=flow_spacing is not None,
        )
        roi_source_frame_t.append(None if slice_spec is None else slice_spec["roi_source_frame"])
        roi_carried_forward_t.append(False if slice_spec is None else slice_spec["roi_carried_forward"])
        provenance = slice_cache.get('_roi_frame_provenance', {}).get(t, {})
        roi_interpolated_t.append(provenance.get('mode') == 'interpolated')
        roi_source_frames_t.append(provenance.get('source_frames', []))
        roi_interpolation_weight_t.append(provenance.get('weight'))
        roi_resolution_t.append(provenance.get('mode', 'missing'))
        if slice_spec is None:
            flowrate.append(0.0); flowrate_fwd.append(0.0); flowrate_rev.append(0.0)
            meanv_t.append(0.0); meanv_fwd_t.append(0.0); meanv_rev_t.append(0.0)
            area.append(0.0)
            effective_area.append(0.0)
            continue
        vec = np.asarray(
            _sample_field_from_slice_spec(flow[..., t, :], mask.shape[:3], "flow", slice_spec,
                                          field_spacing=flow_spacing, mask_spacing=spacing, origin=origin),
            dtype=float,
        )
        ca = np.asarray(slice_spec["areas"], dtype=float).reshape(-1)
        area.append(float(np.sum(ca)) if len(ca) else 0.0)
        if vec.ndim != 2 or vec.shape[1] != 3 or len(vec) != len(ca):
            flowrate.append(0.0); flowrate_fwd.append(0.0); flowrate_rev.append(0.0)
            meanv_t.append(0.0); meanv_fwd_t.append(0.0); meanv_rev_t.append(0.0)
            effective_area.append(0.0)
            continue

        ids = np.asarray(slice_spec["cell_ids"], dtype=np.int64)
        cut_support[t] = {"shape": list(mask.shape[:3]), "spacing": np.asarray(spacing).tolist(),
                          "offset": 0. if flow_spacing is not None else .5,
                          "ids": np.unique(ids).tolist(), "excluded": []}
        if noise_keep_mask is not None:
            keep = np.asarray(_sample_field_from_slice_spec(
                noise_keep_mask[..., min(t, noise_keep_mask.shape[3] - 1)],
                mask.shape[:3], "noise_support", slice_spec,
                field_spacing=flow_spacing, mask_spacing=spacing, origin=origin,
            ), dtype=bool).reshape(-1)
            if keep.size != ca.size:
                raise ValueError("Noise keep-mask samples do not match plane cut cells")
            noise_support[t] = {"roi_mm2": area[-1], "excluded_mm2": float(np.sum(ca[~keep])),
                                "cells": int(keep.size), "excluded_cells": int(np.count_nonzero(~keep))}
            cut_support[t]["excluded"] = np.unique(ids[~keep]).tolist()
            vec, ca = vec[keep], ca[keep]

        proj = np.dot(vec, normal)
        proj_fwd = proj * float(forward_sign)
        pos_mask = proj_fwd > 0.0
        neg_mask = proj_fwd < 0.0

        area_t = float(np.sum(ca)) if len(ca) else 0.0
        effective_area.append(area_t)
        sample_valid[t] = bool(area_t > 0 and np.all(np.isfinite(vec)) and np.all(np.isfinite(ca)))

        fr = float(np.sum(proj * ca) / 100.0) if area_t > 0.0 else 0.0
        if area_t > 0.0:
            fr_fwd = float(np.sum(proj_fwd[pos_mask] * ca[pos_mask]) / 100.0)
            fr_rev = float(-np.sum(proj_fwd[neg_mask] * ca[neg_mask]) / 100.0)
            mv = float(np.sum(proj * ca) / area_t)
            mv_fwd = float(np.sum(np.where(pos_mask, proj_fwd, 0.0) * ca) / area_t)
            mv_rev = float(-np.sum(np.where(neg_mask, proj_fwd, 0.0) * ca) / area_t)
        else:
            fr_fwd = fr_rev = 0.0
            mv = mv_fwd = mv_rev = 0.0

        if len(proj):
            peak_abs_t[t] = float(np.max(np.abs(proj)))
            peakv_abs = max(peakv_abs, peak_abs_t[t])
        if len(proj_fwd):
            if np.any(pos_mask):
                peak_forward_t[t] = float(np.max(proj_fwd[pos_mask]))
                peakv_fwd = max(peakv_fwd, peak_forward_t[t])
            if np.any(neg_mask):
                peak_reverse_t[t] = float(-np.min(proj_fwd[neg_mask]))
                peakv_rev = max(peakv_rev, peak_reverse_t[t])

        flowrate.append(fr)
        flowrate_fwd.append(fr_fwd)
        flowrate_rev.append(fr_rev)
        meanv_t.append(mv)
        meanv_fwd_t.append(mv_fwd)
        meanv_rev_t.append(mv_rev)

    netflow_mag = float(abs(np.mean(flowrate)) * RR / 1000.0) if len(flowrate) else 0.0
    netflow_fwd = float(np.mean(flowrate_fwd) * RR / 1000.0) if len(flowrate_fwd) else 0.0
    netflow_rev = float(np.mean(flowrate_rev) * RR / 1000.0) if len(flowrate_rev) else 0.0
    net_signed = float(netflow_fwd - netflow_rev)
    reflux_frac = float(netflow_rev / netflow_fwd) if netflow_fwd > 1e-12 else 0.0
    meanv_fwd = float(np.mean(meanv_fwd_t)) if meanv_fwd_t else 0.0
    meanv_rev = float(np.mean(meanv_rev_t)) if meanv_rev_t else 0.0

    sgn = float(forward_sign)
    flowrate_signed = [float(x) * sgn for x in flowrate]
    meanv_signed_t = [float(x) * sgn for x in meanv_t]
    meanv_signed = float(np.mean(meanv_signed_t)) if meanv_signed_t else 0.0

    metric = {
        "plane_id": str(getattr(plane, "plane_id", "")),
        "geometry_revision": int(getattr(plane, "geometry_revision", 0)),
        "roi_revision": int(getattr(plane, "roi_revision", 0)),
        "sample_valid_t": sample_valid,
        "rr_ms": float(RR),
        "sample_invalid_reason_t": ["" if valid else (
            "Empty or non-finite effective ROI after noise removal" if noise_keep_mask is not None
            else "Empty or non-finite ROI support") for valid in sample_valid],
        "sampling_status": "complete" if all(sample_valid) else "partial" if any(sample_valid) else "not_assessable",
        "peakv_cm_s_t": peak_abs_t,
        "peakv_forward_cm_s_t": peak_forward_t,
        "peakv_reverse_cm_s_t": peak_reverse_t,
        "center": np.asarray(plane.center, dtype=float).tolist(),
        "normal": normal.tolist(),
        "label": int(plane.label),
        "segmentation_label": int(getattr(plane, "segmentation_label", 0) or 0),
        "path_index": int(plane.path_index),
        "distance": float(plane.distance),
        "target_branch_label": int(target_label) if target_label is not None else 0,
        "peakv_cm_s": float(peakv_abs),
        "flowrate_mL_s": [float(x) for x in flowrate],
        "netflow_mL_beat": netflow_mag,
        "meanv_cm_s": float(np.mean(meanv_t)) if meanv_t else 0.0,
        "meanv_cm_s_t": [float(x) for x in meanv_t],
        "area_mm2": [float(x) for x in area],
        "roi_area_mm2": [float(x) for x in area],
        "effective_area_mm2": [float(x) for x in effective_area],
        "noise_mask_applied": noise_keep_mask is not None,
        "noise_roi_support": noise_support if noise_keep_mask is not None else None,
        "review_cut_cells_t": cut_support,
        "roi_source_frame_t": roi_source_frame_t,
        "roi_carried_forward_t": roi_carried_forward_t,
        "roi_interpolated_t": roi_interpolated_t,
        "roi_source_frames_t": roi_source_frames_t,
        "roi_interpolation_weight_t": roi_interpolation_weight_t,
        "roi_resolution_t": roi_resolution_t,
        "flowrate_forward_mL_s": [float(x) for x in flowrate_fwd],
        "flowrate_reverse_mL_s": [float(x) for x in flowrate_rev],
        "meanv_forward_cm_s_t": [float(x) for x in meanv_fwd_t],
        "meanv_reverse_cm_s_t": [float(x) for x in meanv_rev_t],
        "flowrate_signed_mL_s": flowrate_signed,
        "meanv_signed_cm_s_t": meanv_signed_t,
        "meanv_signed_cm_s": meanv_signed,
        "netflow_forward_mL_beat": netflow_fwd,
        "netflow_reverse_mL_beat": netflow_rev,
        "net_netflow_signed_mL_beat": net_signed,
        "reflux_fraction": reflux_frac,
        "peakv_forward_cm_s": float(peakv_fwd),
        "peakv_reverse_cm_s": float(peakv_rev),
        "meanv_forward_cm_s": meanv_fwd,
        "meanv_reverse_cm_s": meanv_rev,
        "forward_sign": int(forward_sign),
        "forward_sign_source": str(forward_sign_source),
        "local_path_tangent": [float(x) for x in np.asarray(local_tangent, dtype=float).tolist()],
        "local_path_direction": _vector_orientation_text(local_tangent),
        "normal_tangent_cos": float(ntc),
        "roi_mode": "manual_polygon" if len(getattr(plane, "roi_polygon_uv_mm", []) or []) >= 3 else "automatic",
        "roi_polygon_uv_mm": [
            [float(point[0]), float(point[1])]
            for point in (getattr(plane, "roi_polygon_uv_mm", []) or [])
            if len(point) >= 2
        ],
    }
    if path_info is not None and 0 <= int(plane.path_index) < len(path_info):
        info = path_info[int(plane.path_index)]
        metric["path_direction"] = info.get("direction_text", "")
        metric["path_start_point"] = info.get("start_point", [0.0, 0.0, 0.0])
        metric["path_end_point"] = info.get("end_point", [0.0, 0.0, 0.0])
        metric["path_fork_ids"] = info.get("fork_ids", [])
        metric["path_fork_roles"] = info.get("fork_roles", [])
    if sampling_context is not None:
        sampling_context.trim()
    return metric


def _compute_plane_metrics_process_chunk(
    indexed_planes, flow, mask, spacing, origin, RR, branch_labels_3d,
    path_info, paths, segmentation_labels_3d, segmentation_labels_4d,
    progress_path, flow_spacing=None, noise_keep_mask=None,
):
    indices = [int(index) for index, _plane in indexed_planes]
    planes = [plane for _index, plane in indexed_planes]

    def _mark_progress(_payload):
        _mark_plane_process_progress(progress_path)

    with task_scope(_PlaneProcessToken(progress_path)):
        metrics = compute_plane_metrics(
            flow, mask, spacing, origin, planes,
            RR=RR,
            branch_labels_3d=branch_labels_3d,
            path_info=path_info,
            forks=None,
            paths=paths,
            return_qc=False,
            segmentation_labels_3d=segmentation_labels_3d,
            segmentation_labels_4d=segmentation_labels_4d,
            progress_callback=_mark_progress if progress_path else None, flow_spacing=flow_spacing,
            noise_keep_mask=noise_keep_mask,
        )
    return list(zip(indices, metrics))


def _run_plane_metric_processes(
    flow, mask, spacing, origin, planes, RR, branch_labels_3d, path_info,
    paths, segmentation_labels_3d, segmentation_labels_4d, max_workers,
    progress_callback, flow_spacing=None, noise_keep_mask=None,
):
    import tempfile
    from joblib import Parallel, delayed, parallel_config
    worker_count = max(1, min(int(max_workers), len(planes)))
    indexed = list(enumerate(planes))
    chunks = [indexed[offset::worker_count] for offset in range(worker_count)]
    with tempfile.TemporaryDirectory(prefix="autoflow_plane_metrics_") as progress_dir:
        progress_path = os.path.join(progress_dir, "progress.log")
        open(progress_path, "ab").close()
        def calculate():
            with parallel_config(backend="loky", inner_max_num_threads=1):
                return Parallel(n_jobs=worker_count, max_nbytes="10M", mmap_mode="r")(
                    delayed(_compute_plane_metrics_process_chunk)(
                        chunk, flow, mask, spacing, origin, RR, branch_labels_3d,
                        path_info, paths, segmentation_labels_3d, segmentation_labels_4d, progress_path, flow_spacing,
                        noise_keep_mask,
                    ) for chunk in chunks if chunk
                )
        chunk_results = _wait_plane_processes(calculate, progress_path, len(planes), progress_callback)
    results = [None] * len(planes)
    for chunk in chunk_results or []:
        for plane_index, metric in chunk:
            results[int(plane_index)] = metric
    return results


def plane_metric_worker_count(plane_count, phase_count, input_bytes, *, worker_limit=0):
    """Scale automatic basic-metric processes with the plane-phase workload."""
    work = plane_count * phase_count
    if plane_count < 4 or work < 160:
        return 1

    # Calibrated on first-run metric timings. Rounding to a multiple of four
    # keeps nearby workloads on the same worker count.
    estimated_workers = max(4, 4 * int((work / 2.5)**0.5 / 4 + 0.5))
    cpu_count = available_cpu_threads()
    manual_limit = max(0, int(worker_limit or 0))
    requested = min(estimated_workers, plane_count, cpu_count, manual_limit or cpu_count)
    return bounded_workers(requested, max(128 * 1024**2, int(input_bytes)))


def compute_plane_metrics_multithread(flow_xyzt3, segmask_binary_4d, spacing, origin, planes, RR=1000.0,
                                       branch_labels_3d=None, path_info=None, forks=None,
                                       paths=None, return_qc=False, max_workers=None,
                                       segmentation_labels_3d=None, segmentation_labels_4d=None,
                                       progress_callback=None, flow_spacing=None, noise_keep_mask=None,
                                       *, worker_limit=0):
    flow = _ensure_flow5d(flow_xyzt3)
    noise_keep_mask = _prepare_noise_keep_mask(noise_keep_mask, flow.shape)
    mask = np.asarray(segmask_binary_4d, dtype=bool)
    spacing = np.asarray(spacing, dtype=float).reshape(-1)[:3]
    origin = np.asarray(origin, dtype=float).reshape(-1)[:3]
    if flow.ndim != 5 or flow.shape[-1] != 3:
        raise ValueError(f"flow must be XYZTV, got {flow.shape}")
    if mask.ndim == 3:
        mask = np.repeat(mask[..., np.newaxis], flow.shape[3], axis=3)
    elif mask.ndim == 4 and mask.shape[3] == 1 and flow.shape[3] > 1:
        mask = np.repeat(mask, flow.shape[3], axis=3)
    if len(planes) == 0:
        empty_qc = {"path_ic": {}, "segmentation_label_ic": {}, "fork_ic": {}, "forks": []}
        if return_qc:
            return [], empty_qc
        return []

    if max_workers is None:
        max_workers = plane_metric_worker_count(
            len(planes), flow.shape[3], flow.nbytes + mask.nbytes, worker_limit=worker_limit)
    if int(max_workers) > 1:
        from joblib.externals.loky.process_executor import TerminatedWorkerError
        try:
            results = _run_plane_metric_processes(
                flow, mask, spacing, origin, planes, RR, branch_labels_3d,
                path_info, paths, segmentation_labels_3d, segmentation_labels_4d,
                max_workers, progress_callback, flow_spacing, noise_keep_mask,
            )
        except TerminatedWorkerError:
            if progress_callback is not None:
                progress_callback({"stage": "plane_metric", "current": 0, "total": len(planes),
                                   "message": "A plane worker exited. Retrying serially…"})
            max_workers = 1
    if int(max_workers) <= 1:
        return compute_plane_metrics(
            flow, mask, spacing, origin, planes, RR=RR,
            branch_labels_3d=branch_labels_3d, path_info=path_info,
            forks=forks, paths=paths, return_qc=return_qc,
            segmentation_labels_3d=segmentation_labels_3d,
            segmentation_labels_4d=segmentation_labels_4d,
            progress_callback=progress_callback, flow_spacing=flow_spacing,
            noise_keep_mask=noise_keep_mask,
        )
    results, qc = apply_internal_consistency_to_metrics(results, path_info=path_info, forks=forks)
    for plane_index, metric in enumerate(results):
        if isinstance(metric, dict):
            metric["plane_index"] = int(plane_index)
    if return_qc:
        return results, qc
    return results
