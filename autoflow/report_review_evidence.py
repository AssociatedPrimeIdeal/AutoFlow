"""Freeze display evidence for the offline, phase-addressable QC viewer."""

import base64
import gzip
import json
from pathlib import Path
import struct

import numpy as np

from .task_control import TaskCancelled, check_cancelled


def encode(data):
    return base64.b64encode(gzip.compress(data, compresslevel=4, mtime=0)).decode("ascii")


def encode_json(data):
    return encode(json.dumps(data, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode())


class Frame:
    """One binary resource, with aligned little-endian views for the browser."""

    def __init__(self):
        self.data = bytearray()

    def add(self, array, dtype):
        if array is None:
            return None
        self.data.extend(bytes(-len(self.data) % 4))
        view = np.asarray(array, dtype=dtype).tobytes(order="C")
        offset = len(self.data)
        self.data.extend(view)
        return [offset, len(view)]

    def mesh(self, mesh, origin, scalar=None, *, surface=False, alpha=None):
        if mesh is None or not mesh.n_points:
            return None
        points = np.asarray(mesh.points, dtype=np.float32)
        if np.any(origin):
            points = points - origin
        fields = mesh.point_data
        cells = mesh.faces if surface else mesh.lines
        return self.geometry(points, cells, fields.get(scalar) if scalar else None, fields.get("wss_valid"),
                             getattr(mesh, "verts", None) if not surface else None,
                             fields.get(alpha) if alpha else None, mesh.n_cells if surface else mesh.n_lines)

    def geometry(self, points, cells, values, valid=None, heads=None, rgba=None, count=0):
        return {"n": len(points), "count": count, "fields": {
            "xyz": self.add(points, "<f4"), "cells": self.add(cells, "<u4"),
            "values": self.add(values, "<f4"), "valid": self.add(valid, "u1"),
            "heads": self.add(heads, "<u4"), "rgba": self.add(rgba, "u1"),
        }}

    def pack(self, header):
        index = json.dumps(header, separators=(",", ":")).encode()
        prefix = struct.pack("<I", len(index)) + index
        return encode(prefix + bytes(-len(prefix) % 4) + self.data)


def _correction_applied(workspace):
    metadata = workspace.input_state.metadata
    report = metadata.get("background_phase_correction", {})
    return bool(metadata.get("phase_is_corrected") or report.get("applied") or
                any(report.get(side, {}).get("applied") for side in ("dual_venc_low", "dual_venc_high")))


def _uncorrected_input(workspace):
    # A read-only H5 load can recover acquired values before BGC. Other source
    # formats and DV reconstructions may no longer have a comparable encoding.
    from .core.preprocessing import assert_same_input, case_loader_options, case_source
    from .algorithms import load_input_data

    if workspace.uses_dual_venc_reconstruction() or workspace.input_state.metadata.get("phase_is_corrected"):
        return None
    try:
        source = case_source(workspace)
        path = Path(getattr(source, "input_path", source))
        if path.suffix.lower() not in {".h5", ".hdf5"} or not path.is_file():
            return None
        options = case_loader_options(workspace)
        options.update(correction_config={"enabled": False, "write_cache": False},
                       ignore_embedded_segmentation=True, force_recompute_seg=False)
        raw = load_input_data(source, **options)
        assert_same_input(workspace, raw)
        return None if raw.metadata.get("phase_is_corrected") else raw
    except TaskCancelled:
        raise
    except (OSError, ValueError, TypeError, KeyError, RuntimeError):
        return None


def _pcmra_frame(magnitude, velocity, phase, region):
    mag = magnitude if magnitude.ndim == 3 else magnitude[..., min(phase, magnitude.shape[3] - 1)]
    speed = np.linalg.norm(np.asarray(velocity[region + (phase,)], dtype=np.float32), axis=-1)
    return np.nan_to_num(np.asarray(mag[region], dtype=np.float32) * speed,
                         nan=0., posinf=0., neginf=0.)


def _pcmra_assets(workspace, resources):
    flow, mag = workspace.flow_raw, workspace.mag_raw
    if not workspace.data_loaded or flow is None or mag is None:
        return {"count": 0}
    flow, mag = np.asarray(flow), np.asarray(mag)
    if flow.ndim != 5 or flow.shape[-1] != 3 or mag.shape[:3] != flow.shape[:3]:
        return {"count": 0}
    corrected = _correction_applied(workspace)
    if not corrected and workspace.pcmra_array is None:
        return {"count": 0}
    raw = _uncorrected_input(workspace) if corrected else None
    current = workspace.flow_input if corrected and not workspace.uses_dual_venc_reconstruction() else flow
    if current is None or np.shape(current) != flow.shape:
        current = flow
    # Bound the 8-bit display volume; the selected physical spacing travels
    # with it. Plane metrics and quantitative mesh vertices are independent.
    strides = np.ones(3, dtype=int)
    dimensions = np.asarray(flow.shape[:3])
    while np.prod((dimensions + strides - 1) // strides) > 750_000:
        strides[np.argmax(dimensions / strides)] += 1
    region = tuple(slice(None, None, int(step)) for step in strides)
    count = flow.shape[3]
    for phase in range(count):
        check_cancelled()
        before = _pcmra_frame(raw.mag, raw.flow, phase, region) if raw is not None else (
            None if corrected else _pcmra_frame(mag, flow, phase, region))
        after = _pcmra_frame(mag, current, phase, region) if corrected else None
        window = max([1e-9, *(float(np.percentile(array, 99.8)) for array in (before, after) if array is not None)])
        images = [None if frame is None else np.rint(255 * np.sqrt(np.clip(frame / window, 0, 1))).astype("u1")
                  for frame in (before, after)]
        if all(image is not None for image in images):
            delta = images[1].astype(np.int16) - images[0]
            delta = (delta + 128) % 256 - 128
            images[1] = ((delta << 1) ^ (delta >> 15)).astype("u1")
        chunk = Frame()
        resources[f"corrFrame{phase}"] = chunk.pack([chunk.add(image, "u1") for image in images])
    return {"count": count, "shape": ((dimensions + strides - 1) // strides).tolist(),
            "nativeShape": dimensions.tolist(), "strides": strides.tolist(),
            "resolution": (strides * workspace.resolution).tolist(), "afterDelta": raw is not None,
            "before": not corrected or raw is not None, "after": corrected,
            "afterTitle": "Current PC-MRA" if workspace.uses_dual_venc_reconstruction() else "Corrected PC-MRA"}


def _display_mask(labels, spacing):
    if labels is None:
        return None
    from .report_surfaces import smooth_report_surface

    mask = np.asarray(labels)
    mask = np.any(mask > 0, axis=3) if mask.ndim == 4 else mask > 0
    if mask.ndim != 3 or not mask.any():
        return None
    indices = [np.flatnonzero(mask.any(axis=tuple(other for other in range(3) if other != axis)))
               for axis in range(3)]
    bounds = np.asarray([[index[0] for index in indices], [index[-1] for index in indices]])
    surfaces = smooth_report_surface(mask, False, spacing, {0: bounds}, 8_000, 8_000)
    if not surfaces:
        return None
    surface = surfaces[0]
    return {"points": base64.b64encode(np.asarray(surface["vertices_mm"], dtype="<f4")).decode(),
            "triangles": base64.b64encode(np.asarray(surface["triangles"], dtype="<u4")).decode()}


def _style(workspace, key, fallback):
    from matplotlib import colormaps
    from .rendering.style import configured_metric_style, metric_clim, metric_colormap

    cmap = metric_colormap(workspace, key)
    palette = colormaps[cmap] if isinstance(cmap, str) else cmap
    style = configured_metric_style(workspace, key)
    return {"clim": list(map(float, metric_clim(workspace, key, fallback=fallback))),
            "lut": np.rint(255 * palette(np.linspace(0, 1, 256))[:, :3]).astype(int).tolist(),
            "config": {"render": {"opacity": style["opacity"], "line_width": style.get("line_width", 1)}}}


def pathline_frame_settings(workspace, launch, color):
    """Inputs to temporal clipping/colouring, rechecked when a report worker starts."""
    return (int(launch), workspace.time_count(), float(workspace.rr), color, workspace.streamline_params.to_dict())


def _pathline_frames(workspace, count, resources, plane_indices, prepared_pathlines=None):
    from .algorithms.flow_display import pathline_display, pathline_fixed_color

    params = workspace.streamline_params
    sources = []
    for index, cache in workspace.pathline_cache.items():
        if index not in plane_indices or not cache:
            continue
        launch, mesh = next(iter(cache.items()))
        if mesh is not None and mesh.n_points:
            color = pathline_fixed_color(workspace, index)
            prepared = prepared_pathlines.get(index) if prepared_pathlines is not None else None
            frames = None
            if prepared is not None:
                source, settings, cached_frames = prepared
                if source is mesh and settings == pathline_frame_settings(workspace, launch, color):
                    frames = cached_frames
            sources.append((index, launch, mesh, color, frames))
    if not sources:
        return {"available": [], "info": []}
    for phase in range(count):
        check_cancelled()
        frame = Frame()
        rows = []
        for index, launch, mesh, color, frames in sources:
            if frames is not None:
                result = frames[phase]
            else:
                result = pathline_display(mesh, ((phase - launch) % count) / count,
                    style=params.pathline_display_style, trail_duration_ms=params.pathline_trail_duration_ms,
                    rr_ms=workspace.rr, minimum_cm_s=params.pathline_display_min_speed_cm_s, color=color,
                    seed_fraction=params.pathline_visible_seed_fraction, trail_length_mm=params.pathline_trail_length_mm,
                    head_style=params.pathline_head_style, arrow_length_mm=params.pathline_arrow_length_mm)
            rows.append([index, frame.mesh(result, workspace.origin, "Velocity", alpha="PathlineRGBA")])
        resources[f"pathFrame{phase}"] = frame.pack(rows)
    return {"available": list(range(count)), "info": [{"index": index, "color": color}
                                                        for index, _, _, color, _ in sources]}


def build_review_evidence(workspace, status, plane_indices, *, prepared_pathlines=None):
    """Use current mesh caches and native fields, without running analysis stages."""
    resources = {}
    count = workspace.time_count()
    pcmra = _pcmra_assets(workspace, resources)
    raw = _display_mask(workspace.segmask_raw, workspace.resolution)
    prepared = _display_mask(workspace.segmask_3d, workspace.resolution)
    masks = [raw, prepared]
    if any(masks):
        resources["maskFrames"] = encode_json(masks)
    meta = {"prep": {"pcmra": pcmra, "hasMasks": any(masks)}}

    wss = {i: mesh for i, mesh in enumerate(workspace.derived.wss_surfaces or []) if mesh is not None}
    if status.get("wss") != "complete":
        wss = {}
    stream = workspace.streamline_cache
    for key, meshes, scalar, data_key, fallback in (
        ("wss", wss, "wss", "wss_surface_live", (0., 5.)),
        ("stream", stream, "Velocity", "streamlines_live", (0., 1.)),
    ):
        available = []
        for phase, mesh in sorted(meshes.items()):
            if not 0 <= phase < count or mesh is None or not getattr(mesh, "n_points", 0):
                continue
            check_cancelled()
            chunk = Frame()
            if key == "stream":
                from .algorithms.flow_display import clip_flow_lines
                mesh = clip_flow_lines(mesh, workspace.streamline_params.display_min_speed_cm_s)
            row = chunk.mesh(mesh, workspace.origin, scalar, surface=key == "wss")
            if row is not None:
                resources[f"{key}Frame{phase}"] = chunk.pack(row)
                available.append(phase)
        meta[key] = {"available": available, **(_style(workspace, data_key, fallback) if available else {})}
    meta["path"] = _pathline_frames(workspace, count, resources, plane_indices, prepared_pathlines)
    available = []
    tke = workspace.derived.tke_array if status.get("tke") == "complete" else None
    if tke is not None:
        field = np.asarray(tke)
        support = workspace.segmask_binary
        for phase in range(count):
            check_cancelled()
            values = field if field.ndim == 3 else field[..., min(phase, field.shape[3] - 1)]
            keep = np.isfinite(values) & (values != 0)
            if support is not None and support.shape[:3] == values.shape:
                roi = support if support.ndim == 3 else support[..., min(phase, support.shape[3] - 1)]
                keep = np.asarray(roi, dtype=bool) & np.isfinite(values)
            coords = np.column_stack(np.nonzero(keep))
            if coords.size:
                chunk = Frame()
                row = chunk.geometry(coords * workspace.resolution, None, values[keep])
                resources[f"tkeFrame{phase}"] = chunk.pack(row)
                available.append(phase)
    meta["tke"] = {"available": available, **(_style(workspace, "tke_volume", (0., 750.)) if available else {})}
    return {"resources": resources, "meta": meta}
