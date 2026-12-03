"""H5 acquisition discovery and embedded-capability inspection."""

import os
import re
import h5py
import numpy as np
from ...case_types import InputCase
from ...grid import axis_direction

from .h5_metadata import (
    _coerce_h5_numeric_array,
    _case_segmentation_dataset,
    _coerce_h5_text_array,
    _discover_h5_data_group_names,
    _find_h5_dataset,
    _find_h5_dataset_from_scopes,
    _read_h5_value_from_scopes,
    _resolve_h5_data_group,
    _stored_patient_grid,
)
from .venc import _split_dual_venc_triplets


def _h5_group_embedded_features(handle, group_name=None):
    group = handle if not group_name else handle[str(group_name).strip("/")]
    scopes = [group] if group is handle else [group, handle]
    seg_ds = _case_segmentation_dataset(handle, group)
    corr_ds = _find_h5_dataset_from_scopes(scopes, "corr")
    corr_low_ds = _find_h5_dataset_from_scopes(scopes, "corr_low")
    corr_high_ds = _find_h5_dataset_from_scopes(scopes, "corr_high")

    def _cache_method(dataset):
        if dataset is None:
            return None
        value = dataset.attrs.get("corr_algorithm", "msac")
        if isinstance(value, bytes):
            value = value.decode("utf-8", errors="replace")
        token = str(value or "msac").strip().lower().replace("-", "_").replace("+", "_")
        token = {"wrls": "wrls_arto", "arto": "wrls_arto", "wrlsarto": "wrls_arto"}.get(token, token)
        return token if token in {"msac", "wrls_arto"} else None

    correction_method = None
    has_correction_cache = False
    if corr_ds is not None:
        correction_method = _cache_method(corr_ds)
        has_correction_cache = correction_method is not None
    elif corr_low_ds is not None and corr_high_ds is not None:
        low_method = _cache_method(corr_low_ds)
        high_method = _cache_method(corr_high_ds)
        if low_method is not None and low_method == high_method:
            correction_method = low_method
            has_correction_cache = True

    features = {
        "has_embedded_segmentation": seg_ds is not None,
        "has_background_correction_cache": bool(has_correction_cache),
    }
    # Detect legacy dual-VENC cases from metadata and dataset shape without
    # materializing the image volume.  The GUI uses this to ask which source
    # (LV, HV, or reconstructed DV) should be exposed as ``flow``.
    # Image layout belongs to the selected case group.  Root-level metadata
    # may be shared by several groups, so do not use a root image as a dual
    # marker for a nested normalized case.
    img_ds = _find_h5_dataset(group, "img_complex", "img")
    is_dual_venc = bool(
        img_ds is not None
        and np.issubdtype(img_ds.dtype, np.complexfloating)
        and img_ds.ndim == 5
        and int(img_ds.shape[-1]) == 7
    )
    dual_info = {"enabled": is_dual_venc}
    if is_dual_venc:
        try:
            raw_venc = _read_h5_value_from_scopes(scopes, "VENC", "venc", default=None)
            venc_values = _coerce_h5_numeric_array(raw_venc, np.array([], dtype=float))
            if venc_values.size == 6:
                low, high, _low_group, _high_group = _split_dual_venc_triplets(venc_values)
                dual_info.update({"lv_venc": low.astype(float).tolist(), "hv_venc": high.astype(float).tolist()})
        except (TypeError, ValueError):
            # The loader will provide the detailed error if the VENC metadata
            # is malformed; discovery should still list the H5 case.
            pass
    features["has_complex_encodings"] = img_ds is not None and img_ds.dtype.kind == "c"
    features["is_dual_venc"] = is_dual_venc
    features["dual_venc"] = dual_info
    if correction_method is not None:
        features["background_correction_method"] = correction_method
    features["preview"] = _h5_input_preview(group, scopes, is_dual_venc)
    return features


def _h5_input_preview(group, scopes, dual):
    """Describe calibration and reject layouts that cannot reach the loader."""
    img = _find_h5_dataset(group, "img_complex", "img")
    mag = _find_h5_dataset(group, "mag")
    flow = _find_h5_dataset(group, "flow")
    combined = img is not None and (img.dtype.kind == "c" or mag is None or flow is None)
    errors, warnings = [], []
    shape, frames = None, None
    source = "Legacy complex H5" if combined and img.dtype.kind == "c" else "H5"
    if combined:
        if img.ndim != 5 or img.shape[-1] not in ((4, 7) if img.dtype.kind == "c" else (4,)) or min(img.shape) < 1:
            errors.append(f"{img.name} has shape {img.shape}. Expected nonempty XYZT with 4 channels, or 7 complex channels for dual VENC.")
        else:
            shape, frames = img.shape[:3], img.shape[3]
    elif mag is not None and flow is not None:
        if (flow.ndim not in (4, 5) or flow.shape[-1] != 3 or min(flow.shape) < 1
                or mag.ndim not in (3, 4) or mag.shape[:3] != flow.shape[:3]):
            errors.append(f"mag {mag.shape} and flow {flow.shape} must share the same XYZ dimensions. Flow needs 3 velocity components.")
        else:
            shape, frames = flow.shape[:3], flow.shape[3] if flow.ndim == 5 else 1
            if mag.ndim == 4 and mag.shape[3] not in (1, frames):
                errors.append(f"mag has {mag.shape[3]} phases and flow has {frames}. Use matched phases or a static magnitude volume.")
        source = "Normalized H5"
    else:
        errors.append("Missing image data. Supply complex img or both mag and flow datasets.")

    preview = {"source": source, "shape": shape, "frames": frames, "errors": errors, "warnings": warnings}
    stored_grid = None
    if shape is not None:
        try:
            stored_grid = _stored_patient_grid(group, shape)
            if stored_grid is not None:
                preview["stored_affine_ras"] = stored_grid.affine.tolist()
        except ValueError as exc:
            errors.append(str(exc))
        if (stored_grid is None and not errors and "autoflow_dicom_source" in group.file.attrs):
            warnings.append("This conversion has no stored patient affine. For registered mask export, "
                            "reopen the original DICOM directory.")
    for key, sizes, default in (("Resolution", (1, 3), "1 mm"), ("RR", (1,), "1000 ms"),
                                ("VENC", (6,) if dual else (1, 3), "150 cm/s")):
        raw = (stored_grid.spacing if key == "Resolution" and stored_grid is not None
               else _read_h5_value_from_scopes(scopes, key))
        if raw is None:
            if key == "VENC" and dual:
                errors.append("Dual-VENC input requires both VENC triplets. Set VENC in the source H5.")
            else:
                warnings.append(f"{key} missing. AutoFlow will use {default}. Verify the acquisition calibration.")
            continue
        try:
            value = _coerce_h5_numeric_array(raw, [])
        except (TypeError, ValueError):
            value = np.empty(0)
        if value.size not in sizes or not np.all(np.isfinite(value)) or np.any(value <= 0):
            errors.append(f"{key} has invalid calibration values. Correct {key} in the source H5.")
            continue
        if key == "VENC" and dual:
            try:
                _split_dual_venc_triplets(value)
            except ValueError as exc:
                errors.append(str(exc))
        preview[key.lower()] = value.tolist()
    for key in ("SpatialOrder", "VENCOrder"):
        raw = _read_h5_value_from_scopes(scopes, key)
        axes = _coerce_h5_text_array(raw, ("FH", "AP", "LR")).tolist()
        try:
            axis_direction(axes)
        except ValueError:
            errors.append(f"{key} must contain one direction per anatomical axis. Correct {key} in the source H5.")
        preview[key.lower()] = axes
    origin = _read_h5_value_from_scopes(scopes, "Origin")
    if origin is not None:
        try:
            value = _coerce_h5_numeric_array(origin, [])
        except (TypeError, ValueError):
            value = np.empty(0)
        if value.size != 3 or not np.all(np.isfinite(value)):
            errors.append("Origin must contain three finite world coordinates in millimetres.")
    origin_convention = _coerce_h5_text_array(_read_h5_value_from_scopes(scopes, "OriginConvention"),
                                              ("canonical_voxel_center",))
    if origin_convention.size != 1 or origin_convention[0].lower() not in ("canonical_voxel_center", "stored_voxel_center"):
        errors.append("OriginConvention must be canonical_voxel_center or stored_voxel_center.")
    return preview


def summarize_h5_preview(metadata):
    preview = metadata.get("preview", {})
    shape, frames = preview.get("shape"), preview.get("frames")
    lines = [preview.get("source", "H5")]
    if shape:
        lines.append(f"{' × '.join(map(str, shape))} voxels · {frames} phases · {' / '.join(preview['spatialorder'])}")
    for key, label, unit in (("resolution", "Spacing", "mm"), ("rr", "RR", "ms"), ("venc", "VENC", "cm/s")):
        if key in preview:
            lines.append(f"{label} {' / '.join(f'{value:g}' for value in preview[key])} {unit}")
    embedded = [name for key, name in (("has_embedded_segmentation", "segmentation"),
                                      ("has_background_correction_cache", "correction")) if metadata.get(key)]
    if embedded:
        lines.append(f"From H5: {', '.join(embedded)}")
    return "\n".join(lines + preview.get("warnings", []) + preview.get("errors", []))


def inspect_h5_input_case(case):
    """Inspect embedded H5 artifacts without materializing image arrays."""
    if isinstance(case, InputCase):
        path = os.path.abspath(str(case.input_path))
        source_group = case.source_group
    else:
        path = os.path.abspath(str(case))
        source_group = None
    with h5py.File(path, "r") as handle:
        group, group_name = _resolve_h5_data_group(handle, source_group=source_group)
        features = _h5_group_embedded_features(
            handle,
            group_name=None if group is handle else group_name,
        )
    features["source_group"] = group_name
    return features


def discover_h5_input_cases(path):
    path = os.path.abspath(str(path))
    stem = os.path.splitext(os.path.basename(path))[0]
    with h5py.File(path, "r") as handle:
        candidate_names = _discover_h5_data_group_names(handle)
        if not candidate_names or candidate_names == [""]:
            return [
                InputCase(
                    input_path=path,
                    input_kind="h5",
                    display_name=stem,
                    output_name=stem,
                    source_group=None,
                    metadata=_h5_group_embedded_features(handle),
                )
            ]

        cases = []
        for group_name in candidate_names:
            group_token = str(group_name or "").strip("/")
            short_name = group_token.rsplit("/", 1)[-1] if group_token else stem
            safe_group = re.sub(r"[^A-Za-z0-9._-]+", "_", group_token).strip("._-") or "group"
            metadata = {
                "source_group": group_token or None,
                "source_group_name": short_name,
            }
            metadata.update(_h5_group_embedded_features(handle, group_token or None))
            cases.append(
                InputCase(
                    input_path=path,
                    input_kind="h5",
                    display_name=f"{stem} | {group_token}",
                    output_name=f"{stem}__{safe_group}",
                    source_group=group_token or None,
                    metadata=metadata,
                )
            )
    return cases
