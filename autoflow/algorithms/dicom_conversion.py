"""Optional, preserved DICOM-to-H5 conversion using the pinned submodule."""
import hashlib
import importlib
import os
from pathlib import Path
import re
import sys
import tempfile
from time import perf_counter

import h5py
import numpy as np

from .data import discover_h5_input_cases
from ..task_control import check_cancelled


def _converter_module():
    source = Path(__file__).resolve().parents[2] / "third_party/4DFlow_Dicom2H5/src"
    if (source / "dicom2h5/converter.py").is_file() and str(source) not in sys.path:
        # Keep this importable for the converter's process-pool workers.
        sys.path.insert(0, str(source))
    try:
        return importlib.import_module("dicom2h5.converter")
    except ImportError as exc:
        raise RuntimeError(
            "Dicom2H5 is unavailable. Run git submodule update --init "
            "third_party/4DFlow_Dicom2H5 and pip install -e "
            "third_party/4DFlow_Dicom2H5, or pip install 'autoflow-mri[dicom]'."
        ) from exc


def _convert_with_patient_geometry(source, destination):
    """Use the pinned grouping, pixel decoder and writer with measured frame geometry."""
    from itertools import chain
    import pydicom
    from .dicom_geometry import acquisition_geometry

    converter = _converter_module()
    files = converter.get_filtered_dcm_files(source)
    vendor = converter.check_manufacturer(files)
    if not vendor:
        raise ValueError("Could not determine the DICOM manufacturer.")
    groups, layouts = converter.get_filtered_flow_dcm_files(files, vendor)
    with h5py.File(destination, "w") as handle:
        for name, paths in converter.deduplicate_flow_files(groups).items():
            if not paths:
                continue
            layout = layouts[name]
            try:
                data, rr, _, venc, velocity = converter.get_flow_data(
                    paths, vendor, layout, return_metadata=True)
            except (ValueError, KeyError, IndexError) as exc:
                # Other independent acquisitions can still be converted.
                print(f"Skipping invalid sequence group {name}: {exc}")
                continue
            if data.ndim != 5 or data.shape[-1] != 4:
                print(f"Skipping unsupported DICOM channels in group {name}: {data.shape}")
                continue
            headers = (pydicom.dcmread(path, stop_before_pixels=True) for path in paths)
            first = next(headers)
            try:
                spatial = acquisition_geometry(chain((first,), headers), layout, data.shape)
            except (ValueError, TypeError, AttributeError, KeyError) as exc:
                raise ValueError(f"Cannot determine patient geometry for DICOM group {name}: {exc}") from exc
            metadata = converter.extract_dicom_metadata(first)
            metadata["scanner"]["Manufacturer"] = metadata["scanner"].get("Manufacturer") or vendor
            converter.write_h5_group(handle, name, data, rr, spatial["Resolution"].tolist(), venc,
                                     venc_order=velocity["VENCOrder"], spatial_metadata=spatial,
                                     dicom_metadata=metadata)
            group = handle[name]
            group["StoredAffineRAS"] = spatial["StoredAffineRAS"]
            group.attrs["OriginConvention"] = "stored_voxel_center"
            group.attrs["SliceSpacingSource"] = spatial["SliceSpacingSource"]
            del data


def _header_venc(header, converter, vendor):
    """Read classic vendor calibration from the same tags as the converter."""
    if "siemens" in vendor and "P" in getattr(header, "ImageType", ()):
        return converter.extract_siemens_venc(str(getattr(header, "SequenceName", "") or ""))
    if "philips" in vendor:
        image_type = getattr(header, "ImageType", ())
        return getattr(header, "RescaleIntercept", None) if len(image_type) > 1 and image_type[-2] == "P" else None
    if "ge" in vendor and (0x0019, 0x10CC) in header:
        return float(header[0x0019, 0x10CC].value) / 10
    if "uih" in vendor:
        private = header.get((0x0065, 0x1012))
        label = private.value if private is not None else ""
        if isinstance(label, bytes):
            label = label.decode(errors="replace")
        parsed = converter.parse_uih_flowq_label(str(label))
        if parsed is not None:
            return parsed["venc"]
        match = re.search(r"(?:VENC\s*|v)(\d+)",
                          f"{getattr(header, 'SeriesDescription', '')} {label}", re.IGNORECASE)
        return float(match.group(1)) if match else None
    return None


def preview_dicom_input(dicom_directory, progress_callback=None):
    """Inventory series from DICOM headers without loading pixel data."""
    converter = _converter_module()
    import pydicom
    files = converter.get_filtered_dcm_files(str(dicom_directory))
    series = {}
    tags = ["SeriesInstanceUID", "SeriesDescription", "Manufacturer", "NumberOfFrames",
            "NumberOfTemporalPositions", "TemporalPositionIdentifier", "MRVelocityEncodingSequence",
            "VelocityEncodingMaximumValue", "SharedFunctionalGroupsSequence",
            "PerFrameFunctionalGroupsSequence", "ImageOrientationPatient", "SOPInstanceUID",
            "ImageType", "SequenceName", "TriggerTime", "RescaleIntercept",
            (0x0019, 0x0010), (0x0019, 0x10CC), (0x0065, 0x0010), (0x0065, 0x1012),
            (0x2001, 0x0010), (0x2001, 0x1008)]
    for index, file in enumerate(files):
        check_cancelled()
        if progress_callback and index % 64 == 0:
            progress_callback({"message": "Reading DICOM headers…", "current": index, "total": len(files)})
        try:
            header = pydicom.dcmread(file, stop_before_pixels=True, specific_tags=tags, force=True)
        except (OSError, ValueError, pydicom.errors.InvalidDicomError):
            continue
        uid = str(getattr(header, "SeriesInstanceUID", ""))
        if not uid:
            continue
        row = series.setdefault(uid, {
            "description": str(getattr(header, "SeriesDescription", "")) or "Unnamed series",
            "vendor": str(getattr(header, "Manufacturer", "")),
            "objects": set(), "venc": set(), "phases": set(), "trigger_times": set(),
            "phase_count": None, "direction": None,
        })
        object_id = str(getattr(header, "SOPInstanceUID", "") or file)
        if object_id in row["objects"]:
            continue
        row["objects"].add(object_id)
        phase = getattr(header, "TemporalPositionIdentifier", None)
        if phase is not None:
            row["phases"].add(str(phase))
        vendor = str(row["vendor"]).lower()
        trigger = getattr(header, "TriggerTime", None)
        if "philips" in vendor and (0x2001, 0x1008) in header:
            trigger = header[0x2001, 0x1008].value
        if trigger is not None:
            row["trigger_times"].add(str(trigger))
        count = getattr(header, "NumberOfTemporalPositions", None)
        if count is not None:
            row["phase_count"] = int(count)
        if row["direction"] is None:
            orientation = converter.get_image_orientation_patient(header)
            if orientation is not None:
                row["direction"] = [round(float(value), 3) for value in orientation]
        try:
            value = converter.canonical_venc(_header_venc(header, converter, vendor))
        except (AttributeError, TypeError, ValueError):
            value = None
        if value is not None and np.isfinite(value) and value > 0:
            row["venc"].add(value)
        for element in header.iterall():
            if element.keyword == "VelocityEncodingMaximumValue" and element.value is not None:
                try:
                    standard_venc = abs(float(element.value))
                except (TypeError, ValueError):
                    continue
                if np.isfinite(standard_venc) and standard_venc > 0:
                    row["venc"].add(standard_venc)
            elif element.keyword == "TemporalPositionIndex" and element.value is not None:
                row["phases"].add(str(element.value))
            elif element.keyword == "NominalCardiacTriggerDelayTime" and element.value is not None:
                row["trigger_times"].add(str(element.value))
    if not series:
        raise ValueError("No DICOM series were found. Choose a folder containing the original flow DICOM files.")
    return [{"description": row["description"], "vendor": row["vendor"], "direction": row["direction"],
             "objects": len(row["objects"]), "venc": sorted(row["venc"]),
             "phases": row["phase_count"] or len(row["phases"]) or len(row["trigger_times"]) or None}
            for row in series.values()]


def _converted_cases(root, target, seconds=None):
    cases = discover_h5_input_cases(target)
    for case in cases:
        case.input_path = str(target)
        case.metadata.update({"dicom_backend": "dicom2h5", "dicom_source_directory": str(root),
                              "converted_h5": str(target), "dicom_conversion_seconds": seconds})
    return cases


def convert_dicom_input(dicom_directory, output_h5, progress_callback=None):
    """Convert a directory into a new H5 and return all validated InputCases.

    Existing destinations are never replaced. A failed/empty conversion does not
    publish an H5. The original DICOM files are read only.
    """
    started = perf_counter()
    root = Path(dicom_directory).expanduser().resolve()
    target = Path(output_h5).expanduser().absolute()
    if not root.is_dir():
        raise ValueError(f"DICOM input must be a directory: {root}")
    if target.exists():
        raise FileExistsError(f"Converted H5 already exists: {target}. Load it as H5 or choose a new destination.")
    target.parent.mkdir(parents=True, exist_ok=True)
    converter = _converter_module()
    descriptor, temporary = tempfile.mkstemp(prefix=".dicom2h5-", suffix=".h5", dir=target.parent)
    os.close(descriptor)
    try:
        if progress_callback:
            progress_callback({"message": "Converting DICOM to H5...", "current": 0, "total": 0})
        pinned_converter = getattr(converter, "__name__", "") == "dicom2h5.converter"
        if pinned_converter:
            from .segmentation.runtime import _run_subprocess
            def conversion_progress(record):
                if progress_callback:
                    progress_callback(dict(record, stage="dicom_conversion", message="Converting DICOM to H5…"))
            bootstrap = "import sys; sys.path.insert(0, sys.argv.pop(1)); from autoflow.algorithms.dicom_conversion import _convert_with_patient_geometry; _convert_with_patient_geometry(sys.argv[1], sys.argv[2])"
            result = _run_subprocess([sys.executable, "-c", bootstrap, str(Path(__file__).resolve().parents[2]), str(root), temporary],
                                     progress_callback=conversion_progress)
            if result.returncode:
                raise RuntimeError("DICOM conversion failed: "+result.stderr[-8000:])
        else:
            # Custom converter adapters keep their direct callable contract.
            converter.convert_dicom_to_h5(str(root), temporary)
        check_cancelled()
        if progress_callback:
            progress_callback({"message": "Validating converted H5 geometry and calibration...", "current": 0, "total": 0})
        report = converter.validate_native_h5(temporary)
        if not report.get("valid") or not report.get("groups"):
            raise ValueError(f"Dicom2H5 produced no valid flow cases: {report.get('errors', [])}")
        with h5py.File(temporary, "r+") as handle:
            for name in report["groups"]:
                check_cancelled()
                group = handle[name] if name else handle
                for key in ("RR", "Resolution", "VENC", "Origin"):
                    value = np.asarray(group[key], dtype=float)
                    if not np.all(np.isfinite(value)) or (key != "Origin" and np.any(value <= 0)):
                        raise ValueError(f"Dicom2H5 group {name or '<root>'} has invalid {key}. Verify DICOM calibration before converting again.")
            handle.attrs["autoflow_dicom_source"] = str(root)
            handle.attrs["autoflow_dicom_geometry_provider"] = "patient_headers" if pinned_converter else "custom_adapter"
        cases = discover_h5_input_cases(temporary)
        if not cases or all(case.metadata.get("preview", {}).get("errors") for case in cases):
            errors = [error for case in cases for error in case.metadata.get("preview", {}).get("errors", [])]
            raise ValueError("Dicom2H5 produced no loadable flow cases. " + " ".join(errors))
        # Atomic publication without replacing another run's output.
        check_cancelled()
        try:
            os.link(temporary, target)
        except OSError:
            if os.name != "nt":
                raise
            # Windows rename is atomic and fails if the target exists. This
            # supports filesystems that do not implement hard links.
            os.rename(temporary, target)
        cases = _converted_cases(root, target, perf_counter() - started)
        if progress_callback:
            progress_callback({"message": f"Converted {len(cases)} H5 case(s)", "current": 1, "total": 1})
        return cases
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def converted_input_cases(dicom_directory, output_directory):
    """Choose a deterministic destination within a caller-owned output directory."""
    root = Path(dicom_directory).expanduser().resolve()
    digest = hashlib.sha256(str(root).encode("utf-8")).hexdigest()[:10]
    target = Path(output_directory) / f"{root.name or 'dicom'}-{digest}.h5"
    try:
        return convert_dicom_input(root, target)
    except FileExistsError:
        return reuse_dicom_conversion(root, target)


def reuse_dicom_conversion(dicom_directory, output_h5, progress_callback=None):
    root = Path(dicom_directory).expanduser().resolve()
    target = Path(output_h5).expanduser().absolute()
    def inspect(path):
        with h5py.File(path, "r") as handle:
            if handle.attrs.get("autoflow_dicom_source") != str(root):
                raise ValueError("This H5 was not saved by AutoFlow for the selected DICOM folder. Choose a new output name, or open it as H5.")
            cases = _converted_cases(root, path)
            custom = handle.attrs.get("autoflow_dicom_geometry_provider") == "custom_adapter"
            has_geometry = all("StoredAffineRAS" in handle[case.source_group or "/"] for case in cases)
        return cases, custom or has_geometry

    cases, current = inspect(target)
    if not current:
        upgraded = target.with_name(f"{target.stem}.geometry-v2{target.suffix}")
        if progress_callback:
            progress_callback({"message": f"Reconstructing DICOM geometry in {upgraded.name}. Previous labels and caches remain in {target.name}.",
                               "current": 0, "total": 0})
        try:
            cases = convert_dicom_input(root, upgraded, progress_callback=progress_callback)
        except FileExistsError:
            cases, current = inspect(upgraded)
            if not current:
                raise ValueError(f"The geometry-upgrade destination {upgraded} lacks a calibrated grid. Choose a new H5 name.")
        for case in cases:
            case.metadata["previous_dicom_conversion"] = str(target)
    if not cases or all(case.metadata.get("preview", {}).get("errors") for case in cases):
        raise ValueError("The saved conversion contains no loadable 4D Flow cases. Choose a new output name to reconvert.")
    return cases


if __name__ == "__main__":
    import multiprocessing
    multiprocessing.freeze_support()
    if len(sys.argv) != 3:
        raise SystemExit("Usage: python -m autoflow.algorithms.dicom_conversion INPUT OUTPUT")
    _convert_with_patient_geometry(sys.argv[1], sys.argv[2])
