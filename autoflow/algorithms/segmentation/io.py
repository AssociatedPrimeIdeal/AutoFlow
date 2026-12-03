"""Segmentation files, reusable NIfTI features and reviewed H5 masks."""

import json
import os
import re
import shutil
from pathlib import Path
import h5py
import nibabel as nib
import numpy as np
from ..data.h5_metadata import (
    _case_segmentation_dataset, _discover_h5_data_group_names,
    _find_h5_attr, _find_h5_dataset, _is_h5_data_group_candidate, _resolve_h5_data_group, _stored_patient_grid,
)
from ..data.orientation import _reorient_spatial_only
from ..data.h5_metadata import _coerce_h5_text_array, _read_h5_value_from_scopes
from ...grid import CANONICAL_AXES, GridSpec
from ...label_volume import checked_labels, label_time_view, static_label_frame

from ._common import normalize_segmentation_volume, segmentation_timestamp
from .channels import _nnunet_normalize_channel_name
from .models import _AUTOFLOW_INTERNAL_SPATIAL_ORDER


def _collect_h5_datasets(handle):
    datasets = []

    def _visitor(name, obj):
        if isinstance(obj, h5py.Dataset):
            datasets.append((name, obj))

    handle.visititems(_visitor)
    return datasets


def _load_segmentation_from_h5(path):
    with h5py.File(path, "r") as f:
        preferred = []
        for name, ds in _collect_h5_datasets(f):
            lname = name.lower()
            if lname.rsplit('/', 1)[-1] in ('segmentation', 'segmask', 'seg'):
                preferred.append((name, ds))
        if preferred:
            selected = preferred[0]
            if len(preferred) > 1:
                raise ValueError('The H5 contains several segmentation datasets. Export the intended mask as a separate file.')
        else:
            datasets = _collect_h5_datasets(f)
            selected = datasets[0] if len(datasets) == 1 else None
        if selected is not None:
            name, dataset = selected
            group = dataset.parent
            # A root acquisition has its own spatial metadata; it cannot calibrate another case.
            scopes = (group,) if group == f or _is_h5_data_group_candidate(f) else (group, f)
            def metadata(key):
                value = _find_h5_attr(dataset, key)
                return _read_h5_value_from_scopes(scopes, key) if value is None else value

            spacing, origin, axes = (metadata(key) for key in ('Resolution', 'Origin', 'SpatialOrder'))
            geometry = {}
            dataset_affine = _find_h5_attr(dataset, "StoredAffineRAS")
            grid = (_stored_patient_grid(group, dataset.shape[:3]) if dataset_affine is None
                    else GridSpec(dataset.shape[:3], dataset_affine))
            if grid is not None:
                geometry["affine"] = grid.affine.tolist()
                spacing, origin = grid.spacing, grid.origin
            if spacing is not None:
                geometry['resolution'] = np.asarray(spacing, dtype=float).reshape(3).tolist()
            if origin is not None:
                geometry['origin'] = np.asarray(origin, dtype=float).reshape(3).tolist()
            if axes is not None:
                geometry['spatial_order'] = _coerce_h5_text_array(axes, CANONICAL_AXES).tolist()
                convention = _coerce_h5_text_array(metadata('OriginConvention'), ('canonical_voxel_center',))
                if convention.size != 1 or convention[0].lower() not in ('canonical_voxel_center', 'stored_voxel_center'):
                    raise ValueError('Unsupported segmentation H5 OriginConvention')
                geometry['origin_convention'] = convention[0].lower()
            saved = dataset.attrs.get('provenance_json', f.attrs.get('provenance_json', '{}'))
            try:
                saved = json.loads(saved)
            except (TypeError, ValueError):
                saved = None
            if isinstance(saved, dict) and saved.get('grid'):
                geometry['grid'] = saved['grid']
            return dataset[...], name, geometry
    raise ValueError(f"could not find a segmentation dataset in {path}")


def load_segmentation_file(path, spatial_shape=None, time_count=1):
    path = str(path)
    lower_path = path.lower()
    ext = ".nii.gz" if lower_path.endswith(".nii.gz") else os.path.splitext(path)[1].lower()
    dataset_name = ""
    geometry = {}
    if ext == ".npy":
        arr = np.load(path, allow_pickle=False)
    elif ext == ".npz":
        with np.load(path, allow_pickle=False) as payload:
            keys = list(payload.keys())
            if not keys:
                raise ValueError(f"npz file has no arrays: {path}")
            dataset_name = next((key for key in ('segmentation', 'segmask', 'labels', 'arr_0') if key in keys), keys[0])
            arr = payload[dataset_name]
    elif ext in (".h5", ".hdf5"):
        arr, dataset_name, geometry = _load_segmentation_from_h5(path)
    elif ext in (".nii", ".nii.gz"):
        image = nib.load(path)
        arr = np.asanyarray(image.dataobj)
        if arr.ndim not in (3, 4):
            raise ValueError(f"NIfTI segmentation must be 3D or 4D, got shape={arr.shape}")
        dataset_name = "nifti"
        unit, _ = image.header.get_xyzt_units()
        affine = image.affine.copy()
        affine[:3] *= {'meter': 1000., 'micron': .001}.get(unit, 1.)
        grid = GridSpec(arr.shape[:3], affine)
        geometry.update(resolution=grid.spacing.tolist(), origin=grid.origin.tolist(), affine=grid.affine.tolist())
    elif ext == '.nrrd':
        try:
            import nrrd
        except ImportError as exc:
            raise ValueError('Install pynrrd to import an NRRD segmentation.') from exc
        values, nrrd_header = nrrd.read(path, index_order='F')
        if values.ndim not in (3, 4):
            raise ValueError(f"NRRD segmentation must be 3D or 4D, got shape={values.shape}")
        directions = np.array([
            direction if direction is not None else (np.nan, np.nan, np.nan)
            for direction in nrrd_header.get('space directions', ())
        ], dtype=float)
        space = str(nrrd_header.get('space', '')).lower()
        if (directions.shape != (values.ndim, 3)
                or space not in ('right-anterior-superior', 'left-posterior-superior', 'ras', 'lps')):
            raise ValueError('NRRD segmentation must declare three spatial directions in RAS or LPS.')
        spatial = np.isfinite(directions).all(axis=1)
        if spatial.sum() != 3 or not np.isnan(directions[~spatial]).all():
            raise ValueError('NRRD segmentation must declare three spatial axes and at most one non-spatial phase axis.')
        # Some NRRD writers place the non-spatial axis first.
        arr = np.moveaxis(values, np.flatnonzero(spatial), (0, 1, 2))
        affine = np.eye(4, dtype=float)
        affine[:3, :3] = directions[spatial].T
        affine[:3, 3] = nrrd_header.get('space origin', (0., 0., 0.))
        units = nrrd_header.get("space units", ["mm"] * 3)
        millimetres = {"mm": 1., "millimeter": 1., "millimeters": 1., "millimetre": 1., "millimetres": 1.,
                       "cm": 10., "centimeter": 10., "centimeters": 10., "m": 1000., "meter": 1000.,
                       "meters": 1000., "um": .001, "µm": .001, "micron": .001, "microns": .001}
        scales = [millimetres.get(str(unit).strip().lower()) for unit in units]
        if len(scales) != 3 or None in scales:
            raise ValueError(f"Unrecognized NRRD spatial units: {units}")
        affine[:3] *= np.asarray(scales)[:, None]
        if space in ('left-posterior-superior', 'lps'):
            affine[:2] *= -1
        grid = GridSpec(arr.shape[:3], affine)
        dataset_name = 'nrrd'
        geometry.update(resolution=grid.spacing.tolist(), origin=grid.origin.tolist(), affine=grid.affine.tolist())
    else:
        raise ValueError(f"unsupported segmentation file type: {path}")

    seg = normalize_segmentation_volume(arr, spatial_shape=spatial_shape, time_count=time_count)
    provenance = {
        "source": "import",
        "path": os.path.abspath(path),
        "dataset": dataset_name,
        "created_at": segmentation_timestamp(),
    }
    provenance.update(geometry)
    return seg, provenance


def segmentation_alignment(labels, provenance, target):
    """Classify a mask/grid pairing before showing import options."""
    if 'affine' in provenance:
        source = GridSpec(labels.shape[:3], provenance['affine'])
    elif any(key in provenance for key in ('resolution', 'origin', 'spatial_order')):
        spacing = provenance.get('resolution', target.spacing)
        origin = provenance.get('origin', target.origin)
        axes = provenance.get('spatial_order', CANONICAL_AXES)
        if provenance.get('origin_convention') == 'canonical_voxel_center':
            offset = GridSpec.axis_aligned(labels.shape[:3], spacing, (0., 0., 0.), axes=axes).canonical_origin()
            origin = np.asarray(origin) - offset
        source = GridSpec.axis_aligned(labels.shape[:3], spacing, origin, axes=axes)
    elif labels.shape[:3] == target.shape:
        return 'assumed_same_grid', target
    else:
        raise ValueError('This mask has no physical geometry. Use a matching label array or export it with an affine.')
    if source.matches(target):
        return 'same_grid', source
    transform = source.transform_from(target)
    matrix = transform[:3, :3]
    integer = np.rint(matrix).astype(int)
    if (np.allclose(matrix, integer, atol=1e-5, rtol=0)
            and np.all(np.abs(integer).sum(axis=0) == 1)
            and np.all(np.abs(integer).sum(axis=1) == 1)):
        axes = np.argmax(np.abs(integer), axis=0)
        flipped = integer[axes, np.arange(3)] < 0
        offset = np.zeros(3, dtype=float)
        offset[axes[flipped]] = np.asarray(source.shape)[axes[flipped]] - 1
        if (tuple(np.asarray(source.shape)[axes]) == target.shape
                and np.allclose(transform[:3, 3], offset, atol=1e-4, rtol=0)):
            return 'reorient', source
    return 'resample', source


def align_segmentation(labels, source, target, mode):
    if mode in ('same_grid', 'assumed_same_grid'):
        return labels
    transform = source.transform_from(target)
    if mode == 'reorient':
        axes = np.argmax(np.abs(transform[:3, :3]), axis=0)
        aligned = np.transpose(labels, (*axes, *range(3, labels.ndim)))
        flipped = np.flatnonzero(transform[axes, np.arange(3)] < 0)
        return np.flip(aligned, axis=tuple(flipped))
    if mode != 'resample':
        raise ValueError(f'Unknown segmentation alignment {mode!r}')
    from scipy.ndimage import affine_transform

    def sample(frame):
        return affine_transform(frame, transform, output_shape=target.shape,
                                order=0, mode='grid-constant', cval=0, prefilter=False)

    static = static_label_frame(labels)
    if static is not None:
        result = sample(static)
    else:
        result = np.empty(target.shape + (labels.shape[3],), dtype=np.int16)
        for phase in range(labels.shape[3]):
            result[..., phase] = sample(labels[..., phase])
    if np.any(labels) and not np.any(result):
        raise ValueError('The imported foreground does not overlap any target voxel centres. Check its affine and registration.')
    return label_time_view(result, labels.shape[3], copy=False) if labels.ndim == 4 else result


def _export_grid(shape, resolution, origin, affine):
    if affine is not None:
        return GridSpec(shape, affine)
    spacing = np.asarray(resolution if resolution is not None else (1., 1., 1.), dtype=float).reshape(-1)[:3]
    translation = np.asarray(origin if origin is not None else (0., 0., 0.), dtype=float).reshape(-1)[:3]
    return GridSpec.axis_aligned(shape, np.where(np.isfinite(spacing) & (spacing > 0), spacing, 1.),
                                 np.where(np.isfinite(translation), translation, 0.))


def save_segmentation_file(path, segmentation, resolution=None, origin=None, provenance=None, *, affine=None):
    arr = checked_labels(segmentation)
    path = str(path)
    lower_path = path.lower()
    ext = ".nii.gz" if lower_path.endswith(".nii.gz") else os.path.splitext(path)[1].lower()
    if ext == ".npy":
        np.save(path, arr)
        return path
    if ext == ".npz":
        np.savez_compressed(path, segmentation=arr)
        return path
    grid = _export_grid(arr.shape[:3], resolution, origin, affine)
    if ext in (".nii", ".nii.gz"):
        image = nib.Nifti1Image(arr, grid.affine)
        image.header.set_xyzt_units('mm')
        if provenance:
            image.header["descrip"] = json.dumps(provenance, ensure_ascii=True)[:79]
        nib.save(image, path)
        return path
    if ext not in (".h5", ".hdf5"):
        raise ValueError(f"unsupported segmentation save type: {path}")
    with h5py.File(path, "w") as f:
        f["segmentation"] = arr
        if affine is not None:
            f["StoredAffineRAS"] = grid.affine
            f.attrs["OriginConvention"] = "stored_voxel_center"
        if resolution is not None or affine is not None:
            f["Resolution"] = grid.spacing.astype(np.float32)
        if origin is not None or affine is not None:
            f["Origin"] = grid.origin.astype(np.float32)
        if provenance:
            f.attrs["provenance_json"] = json.dumps(provenance, ensure_ascii=False)
    return path


def save_nifti_volume(path, volume, resolution=None, origin=None, *, affine=None):
    """Write a scalar image sequence for external editors such as SpatioTemporal Labeler."""
    arr = np.asarray(volume)
    if arr.ndim not in (3, 4):
        raise ValueError(f"NIfTI volume must be 3D or 4D, got shape={arr.shape}")
    grid = _export_grid(arr.shape[:3], resolution, origin, affine)
    image = nib.Nifti1Image(np.asarray(arr, dtype=np.float32), grid.affine)
    image.header.set_xyzt_units("mm")
    nib.save(image, str(path))
    return str(path)


def save_segmentation_to_source_h5(path, segmentation, resolution=None, origin=None, provenance=None, dataset_name="segmask", source_spatial_order=None, source_group=None):
    native_internal = np.asarray(segmentation, dtype=np.int16)
    source_order = tuple(str(x).upper() for x in (source_spatial_order or ()))
    ext = os.path.splitext(path)[1].lower()
    if ext not in (".h5", ".hdf5"):
        raise ValueError(f"source segmentation cache requires an H5 input: {path}")
    with h5py.File(path, "r+") as handle:
        group, group_name = _resolve_h5_data_group(handle, source_group=source_group)
        image = _find_h5_dataset(group, "img_complex", "flow", "img")
        raw_grid = _stored_patient_grid(group, image.shape[:3]) if image is not None else None
        if raw_grid is not None and not source_order:
            axes = _read_h5_value_from_scopes((group, handle), "SpatialOrder")
            source_order = tuple(_coerce_h5_text_array(axes, ("FH", "AP", "LR")))
        arr = native_internal
        if source_order and source_order != _AUTOFLOW_INTERNAL_SPATIAL_ORDER:
            arr = _reorient_spatial_only(arr, _AUTOFLOW_INTERNAL_SPATIAL_ORDER, source_order)
        arr = np.ascontiguousarray(arr, dtype=np.int16)
        if raw_grid is not None and arr.shape[:3] != raw_grid.shape:
            raise ValueError("The segmentation does not match the selected acquisition's stored voxel grid")
        target_name = str(dataset_name or "segmask")
        if "/" in target_name or target_name in {".", ".."}:
            raise ValueError("Segmentation cache names must be local to the selected H5 group")
        existing = _find_h5_dataset(group, "segmask", "segmentation", "seg", target_name)
        if existing is not None:
            target_name = existing.name.rsplit("/", 1)[-1]
        geometry_name = target_name + "_geometry1mm"
        names = (target_name, geometry_name, geometry_name + "_4d")
        staged = handle.create_group(None)
        ds = staged.create_dataset(target_name, data=arr, compression="gzip")
        geometry_path = (provenance or {}).get("geometry_cache_path")
        if geometry_path:
            from ..geometry_grid import read_geometry_cache, segmentation_digest
            try:
                labels, info = read_geometry_cache(geometry_path)
                if info.get("native_sha256") == segmentation_digest(native_internal):
                    info["origin_mm"] = np.asarray(origin if origin is not None else (0, 0, 0)).tolist()
                    geometry = staged.create_dataset(geometry_name, data=labels, compression="gzip")
                    geometry.attrs["geometry_json"] = json.dumps(info)
                    temporal, _ = read_geometry_cache(geometry_path, temporal=True)
                    if temporal.ndim == 4:
                        staged.create_dataset(geometry_name+"_4d", data=temporal, compression="gzip")
            except (OSError, KeyError, ValueError) as error:
                ds.attrs["geometry_cache_status"] = f"not_embedded: {error}"
        ds.attrs["autoflow_source"] = "auto_segmentation"
        ds.attrs["autoflow_created_at"] = segmentation_timestamp()
        ds.attrs["autoflow_source_group"] = group_name or "/"
        if source_order:
            ds.attrs["SpatialOrder"] = np.asarray(source_order, dtype="S4")
        if raw_grid is not None:
            ds.attrs["StoredAffineRAS"] = raw_grid.affine
            ds.attrs["Resolution"] = raw_grid.spacing
            ds.attrs["Origin"] = raw_grid.origin
            ds.attrs["OriginConvention"] = "stored_voxel_center"
            # SpatialOrder is the file's published order. A transient loader override
            # only affects conversion of the in-memory labels back to this raw array.
            file_axes = _read_h5_value_from_scopes((group, handle), "SpatialOrder")
            ds.attrs["SpatialOrder"] = np.asarray(_coerce_h5_text_array(file_axes, ("FH", "AP", "LR")), dtype="S4")
        else:
            if resolution is not None:
                ds.attrs["Resolution"] = np.asarray(resolution, dtype=np.float32).reshape(3)
            if origin is not None:
                ds.attrs["Origin"] = np.asarray(origin, dtype=np.float32).reshape(3)
        if provenance:
            ds.attrs["provenance_json"] = json.dumps(provenance, ensure_ascii=False)
        handle.flush()

        previous = {name: group[name] for name in names if name in group}
        published = []
        inherited_links = []
        try:
            if existing is not None and group is handle:
                # Keep the labels and geometry of children that currently read
                # the shared root mask. Hard links retain the original data.
                for child_name in _discover_h5_data_group_names(handle):
                    if not child_name:
                        continue
                    child = handle[child_name]
                    if _case_segmentation_dataset(handle, child) != existing:
                        continue
                    for name, original in previous.items():
                        if name not in child:
                            child[name] = original
                            inherited_links.append((child, name))
            for name in names:
                if name in previous:
                    del group[name]
                if name in staged:
                    group[name] = staged[name]
                    published.append(name)
            handle.flush()
        except Exception:
            for child, name in reversed(inherited_links):
                del child[name]
            for name in published:
                del group[name]
            for name, original in previous.items():
                if name not in group:
                    group[name] = original
            raise
    return path


def _sanitize_nnunet_artifact_token(text, default="item"):
    token = re.sub(r"[^A-Za-z0-9._-]+", "_", str(text or "")).strip("._-")
    return token or str(default)


def _nnunet_artifact_paths(artifact_prefix, channel_names, file_ending):
    prefix = str(artifact_prefix or "").strip()
    if not prefix:
        return [], None
    prefix_path = Path(prefix)
    prefix_path.parent.mkdir(parents=True, exist_ok=True)
    feature_paths = []
    for idx, channel_name in enumerate(channel_names):
        channel_token = _sanitize_nnunet_artifact_token(
            _nnunet_normalize_channel_name(channel_name),
            default=f"channel_{idx:04d}",
        )
        feature_paths.append(
            prefix_path.parent / f"{prefix_path.name}_feature_{idx:04d}_{channel_token}{file_ending}"
        )
    prediction_path = prefix_path.parent / f"{prefix_path.name}{file_ending}"
    return feature_paths, prediction_path


def _write_nifti_volume(volume, affine, path):
    img = nib.Nifti1Image(np.asarray(volume, dtype=np.float32), affine)
    nib.save(img, str(path))


def _write_nifti_segmentation(volume, affine, path):
    img = nib.Nifti1Image(np.asarray(volume, dtype=np.int16), affine)
    nib.save(img, str(path))


def _link_or_copy_file(source, destination):
    source = Path(source)
    destination = Path(destination)
    if source.resolve() == destination.resolve():
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    try:
        destination.unlink(missing_ok=True)
        os.link(source, destination)
    except OSError:
        shutil.copy2(source, destination)


def _read_nifti_segmentation(path):
    arr = np.asarray(nib.load(str(path)).dataobj, dtype=np.float32)
    if arr.ndim != 3:
        raise ValueError(f"expected 3D nnUNet segmentation, got shape={arr.shape}")
    return np.rint(arr).astype(np.int16)
