"""Input and result handling for the joint preprocessing action."""

from copy import deepcopy
import json
import os
from pathlib import Path
import re
from tempfile import NamedTemporaryFile

import h5py
import numpy as np

from ..algorithms import load_input_data, segmentation_timestamp
from ..algorithms.segmentation.temporal_cleanup import remove_transient_islands
from ..case_types import InputCase
from ..grid import CANONICAL_AXES
from ..task_control import check_cancelled

_CORRECTION_KEYS = {"lv": "dual_venc_low", "hv": "dual_venc_high"}
_ALIASES = {"RCarotid": "RICA", "StraightSinus": "StrS", "LPCA_P1P2": "LPCA",
            "RPCA_P1P2": "RPCA"}


def correction_report(report, mode):
    return report.get(_CORRECTION_KEYS[mode], {}) if mode in _CORRECTION_KEYS else report


def case_source(workspace):
    source = getattr(workspace, "_loaded_input_source", None)
    if source is not None:
        return source
    path = workspace.paths.flow_path or workspace.paths.segmask_path
    if not path:
        raise ValueError("Source input is unavailable")
    state = workspace.input_state
    return InputCase(path, "dicom" if "dicom" in state.source_format else "h5",
                     source_group=state.source_group, metadata=dict(state.metadata))


def joint_source_stamp(source):
    path = getattr(source, "input_path", source)
    try:
        if not str(path).lower().endswith((".h5", ".hdf5")):
            return None
        stat = os.stat(path)
    except (OSError, TypeError):
        return None
    return os.fspath(path), stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


def retain_joint_inputs(workspace, data, stamp):
    workspace._loaded_joint_inputs = None
    magnitudes = getattr(data, "joint_magnitude", None)
    if stamp is None or not magnitudes or stamp != joint_source_stamp(case_source(workspace)):
        return
    _, missing = _joint_correction_targets(workspace)
    phases = {
        name: data.phase_wrapped_high if name == "hv" and workspace.uses_dual_venc_reconstruction() else data.phase_wrapped
        for name in missing
    }
    workspace._loaded_joint_inputs = (stamp, workspace.input_state.source_group, phases, magnitudes)


def case_loader_options(workspace):
    options = dict(getattr(workspace, "_loaded_input_kwargs", {}) or {})
    for key in ("progress_callback", "reuse_existing_corr", "dicom_read_workers", "include_joint_magnitude"):
        options.pop(key, None)
    if not options:
        metadata = workspace.input_state.metadata
        options.update(parameter_overrides=deepcopy(metadata.get("input_parameter_overrides")),
                       dicom_backend=workspace.loader_params.dicom_backend,
                       dicom_h5_dir=workspace.loader_params.dicom_h5_dir)
        mode = metadata.get("dual_venc", {}).get("selected_mode")
        if mode:
            options["dual_venc_mode"] = mode
    return options


def assert_same_input(workspace, data):
    if data.flow.shape != workspace.flow_raw.shape:
        raise ValueError("Source dimensions differ from the loaded input")
    for field in ("resolution", "origin", "venc"):
        if not np.allclose(getattr(data, field), getattr(workspace, field)):
            raise ValueError(f"Source {field} differs from the loaded input. Reload the case.")


def vessels_for_fit(workspace):
    segmentation = workspace.get_active_segmentation()
    if segmentation is None:
        raise ValueError("Load or generate a segmentation before excluding vessels")
    return np.any(segmentation != 0, axis=3) if segmentation.ndim == 4 else segmentation != 0


def supports_joint_model(workspace):
    return (workspace.input_state.capabilities.has_complex_source
            or workspace.input_state.source_format == "legacy_h5_dual_venc")


def _joint_correction_targets(workspace, *, force=False):
    meta = workspace.input_state.metadata
    report = meta.get("background_phase_correction", {})
    dual = workspace.uses_dual_venc_reconstruction()
    mode = meta.get("dual_venc", {}).get("selected_mode") or "selected"
    names = ("lv", "hv") if dual else (mode,)
    fields = {"selected": workspace.correction_raw, "lv": workspace.correction_raw,
              "hv": workspace.correction_high_raw}
    already_corrected = bool(meta.get("phase_is_corrected"))
    correct = {name for name in names if force or (
        fields[name] is None and not already_corrected and not correction_report(report, name).get("applied")
    )}
    return names, correct


def missing_background_correction(workspace):
    if supports_joint_model(workspace):
        return bool(_joint_correction_targets(workspace)[1])
    meta = workspace.input_state.metadata
    return not (meta.get("phase_is_corrected") or workspace.correction_raw is not None
                or meta.get("background_phase_correction", {}).get("applied"))


def joint_preprocess(workspace, *, force=False, exclude_vessels=False, progress=None):
    """Calculate only missing outputs, or regenerate just the requested correction."""
    want_segmentation = workspace.get_active_segmentation() is None and not force
    meta = workspace.input_state.metadata
    dual = workspace.uses_dual_venc_reconstruction()
    if force and meta.get("phase_is_corrected"):
        raise ValueError("This source declares that its phase is already corrected. Reload the original phase to regenerate BGC.")
    names, correct = _joint_correction_targets(workspace, force=force)
    if not want_segmentation and not correct:
        return None, {}, {}

    if not supports_joint_model(workspace):
        raise ValueError(
            "The joint model requires a complex H5 acquisition. For magnitude/velocity inputs, "
            "import a segmentation and use Regenerate BGC with WRLS + ARTO or MSAC if correction is needed."
        )
    requested = [name for name in names if want_segmentation or name in correct]
    cached = getattr(workspace, "_loaded_joint_inputs", None)
    if (not force and cached is not None and cached[0] == joint_source_stamp(case_source(workspace))
            and cached[1] == workspace.input_state.source_group
            and all(cached[2].get(name) is not None for name in correct)
            and all(name in cached[3] for name in requested)):
        _, _, raw_phases, magnitudes = cached
    else:
        raw_options = case_loader_options(workspace)
        raw_options.update(correction_config={"enabled": False}, ignore_embedded_segmentation=True,
                           force_recompute_seg=False, include_joint_magnitude=True)
        raw = load_input_data(case_source(workspace), progress_callback=progress, **raw_options)
        assert_same_input(workspace, raw)
        raw_phases = {name: raw.phase_wrapped_high if dual and name == "hv" else raw.phase_wrapped
                      for name in correct}
        magnitudes = raw.joint_magnitude
    inputs = {}
    for name in requested:
        high = dual and name == "hv"
        phase = (raw_phases[name] if name in correct else
                 workspace.phase_wrapped_high if high else workspace.phase_wrapped)
        if phase is None:
            raise ValueError(f"Raw {name.upper()} wrapped phase is unavailable")
        inputs[name] = (phase, magnitudes[name])
    exclusion = vessels_for_fit(workspace) if exclude_vessels else None
    from ..algorithms.segmentation.joint_model import predict_joint
    labels, results, classes, checkpoint = predict_joint(
        inputs, workspace.resolution, segment=want_segmentation, correct=correct, exclude=exclusion,
        device=workspace.segmentation.auto_device, engine=workspace.segmentation.joint_inference_engine, progress=progress,
    )
    if not force:
        workspace._loaded_joint_inputs = None
    provenance = {"source": "auto", "backend": "Dataset7020 joint segmentation and BGC",
                  "checkpoint": checkpoint, "inference_engine": workspace.segmentation.joint_inference_engine,
                  "created_at": segmentation_timestamp(),
                  "encodings": list(inputs), "fit_excludes_vessels": bool(exclude_vessels)}
    if labels is not None:
        label_map = workspace.label_params.label_map
        mapping = np.arange(30, dtype=np.int16)
        names_by_id = {}
        for label, index in classes.items():
            if not isinstance(index, int):
                continue  # Dataset groups are metadata, not prediction channels.
            mapped = label_map.get(label, label_map.get(_ALIASES.get(label, label), index))
            mapping[index] = mapped
            names_by_id[str(mapped)] = label
        cleanup_mode = workspace.segmentation.transient_island_mode
        volume_limit = workspace.segmentation.transient_island_max_volume_mm3
        labels, removed = remove_transient_islands(mapping[labels], workspace.resolution, volume_limit,
                                                   mode=cleanup_mode)
        provenance.update(label_names=names_by_id, removed_voxels=removed,
                          transient_island_mode=cleanup_mode, transient_island_max_volume_mm3=volume_limit)
    corrections = {}
    for name, (field, coefficients) in results.items():
        phase, _ = inputs[name]
        venc = meta["dual_venc"][name + "_venc"] if dual else workspace.venc
        corrected = np.asarray(phase - field, dtype=np.float32)
        np.add(corrected, np.pi, out=corrected)
        np.remainder(corrected, 2 * np.pi, out=corrected)
        np.subtract(corrected, np.pi, out=corrected)
        flow = (corrected / np.pi) * np.asarray(venc, dtype=np.float32)
        corrections[name] = (field, corrected, flow, coefficients)
    return labels, corrections, provenance


def preprocessing_output(workspace, directory, kind, arrays, provenance):
    """Publish one result atomically without modifying the source H5."""
    base = Path(workspace.paths.flow_path or workspace.paths.segmask_path or "case").stem
    mode = workspace.input_state.metadata.get("dual_venc", {}).get("selected_mode", "")
    token = "_".join(filter(None, (base, str(workspace.input_state.source_group or ""), mode)))
    safe = re.sub(r"[^A-Za-z0-9_.-]+", "_", token)
    path = Path(directory) / f"{safe}_{kind}.h5"
    with NamedTemporaryFile(dir=path.parent, prefix=f".{safe}_{kind}_", suffix=".h5", delete=False) as file:
        tmp = Path(file.name)
    try:
        with h5py.File(tmp, "w") as handle:
            for key, value in arrays.items():
                check_cancelled()
                handle.create_dataset(key, data=value, compression="lzf", shuffle=True)
            if workspace.input_state.metadata.get("native_affine_ras") is not None:
                from ..grid import workspace_grid
                handle["StoredAffineRAS"] = workspace_grid(workspace).affine
            handle.attrs["Resolution"] = workspace.resolution
            handle.attrs["Origin"] = workspace.origin
            handle.attrs["SpatialOrder"] = CANONICAL_AXES
            handle.attrs["VENCOrder"] = CANONICAL_AXES
            handle.attrs["VENC"] = workspace.venc
            for side in ("lv", "hv"):
                value = workspace.input_state.metadata.get("dual_venc", {}).get(side + "_venc")
                if value is not None:
                    handle.attrs[side + "_venc_cm_s"] = value
            if kind == "bgc":
                handle.attrs["units"] = "rad"
            handle.attrs["source_path"] = str(workspace.paths.flow_path or "")
            handle.attrs["source_group"] = str(workspace.input_state.source_group or "")
            handle.attrs["provenance_json"] = json.dumps(provenance, allow_nan=False)
        check_cancelled()
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)
    return str(path)

