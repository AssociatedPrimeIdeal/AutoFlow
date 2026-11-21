"""Segmentation files, reusable NIfTI features and reviewed H5 masks."""

import json
import os
import re
import shutil
from pathlib import Path
import h5py
import nibabel as nib
import numpy as np
from ..data.h5_metadata import _canonical_h5_key, _find_h5_attr, _find_h5_dataset_from_scopes, _h5_member_name_map, _resolve_h5_data_group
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
            def metadata(key):
                value = _find_h5_attr(dataset, key)
                return _read_h5_value_from_scopes((dataset.parent, f), key) if value is None else value

            spacing, origin, axes = (metadata(key) for key in ('Resolution', 'Origin', 'SpatialOrder'))
            geometry = {}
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


def save_segmentation_file(path, segmentation, resolution=None, origin=None, provenance=None):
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
    if ext in (".nii", ".nii.gz"):
        spacing = np.asarray(resolution if resolution is not None else (1.0, 1.0, 1.0), dtype=float).reshape(-1)
        spacing = np.where(np.isfinite(spacing[:3]) & (spacing[:3] > 0), spacing[:3], 1.0)
        translation = np.asarray(origin if origin is not None else (0.0, 0.0, 0.0), dtype=float).reshape(-1)
        translation = np.where(np.isfinite(translation[:3]), translation[:3], 0.0)
        affine = np.eye(4, dtype=float)
        affine[:3, :3] = np.diag(spacing)
        affine[:3, 3] = translation
        image = nib.Nifti1Image(arr, affine)
        image.header.set_xyzt_units('mm')
        if provenance:
            image.header["descrip"] = str(json.dumps(provenance, ensure_ascii=False))[:79]
        nib.save(image, path)
        return path
    if ext not in (".h5", ".hdf5"):
        raise ValueError(f"unsupported segmentation save type: {path}")
    with h5py.File(path, "w") as f:
        f["segmentation"] = arr
        if resolution is not None:
            f["Resolution"] = np.asarray(resolution, dtype=np.float32).reshape(3)
        if origin is not None:
            f["Origin"] = np.asarray(origin, dtype=np.float32).reshape(3)
        if provenance:
            f.attrs["provenance_json"] = json.dumps(provenance, ensure_ascii=False)
    return path


def save_nifti_volume(path, volume, resolution=None, origin=None):
    """Write a scalar image sequence for external editors such as SpatioTemporal Labeler."""
    arr = np.asarray(volume)
    if arr.ndim not in (3, 4):
        raise ValueError(f"NIfTI volume must be 3D or 4D, got shape={arr.shape}")
    spacing = np.asarray(resolution if resolution is not None else (1.0, 1.0, 1.0), dtype=float).reshape(-1)
    spacing = np.where(np.isfinite(spacing[:3]) & (spacing[:3] > 0), spacing[:3], 1.0)
    translation = np.asarray(origin if origin is not None else (0.0, 0.0, 0.0), dtype=float).reshape(-1)
    translation = np.where(np.isfinite(translation[:3]), translation[:3], 0.0)
    affine = np.eye(4, dtype=float)
    affine[:3, :3] = np.diag(spacing)
    affine[:3, 3] = translation
    nib.save(nib.Nifti1Image(np.asarray(arr, dtype=np.float32), affine), str(path))
    return str(path)


def save_segmentation_to_source_h5(path, segmentation, resolution=None, origin=None, provenance=None, dataset_name="segmask", source_spatial_order=None, source_group=None):
    native_internal = np.asarray(segmentation, dtype=np.int16)
    arr = native_internal
    source_order = tuple(str(x).upper() for x in (source_spatial_order or ()))
    if source_order and source_order != _AUTOFLOW_INTERNAL_SPATIAL_ORDER:
        arr = _reorient_spatial_only(
            arr,
            spatial_order=_AUTOFLOW_INTERNAL_SPATIAL_ORDER,
            target_spatial_order=source_order,
        )
    arr = np.ascontiguousarray(arr, dtype=np.int16)
    ext = os.path.splitext(path)[1].lower()
    if ext not in (".h5", ".hdf5"):
        raise ValueError(f"source segmentation cache requires an H5 input: {path}")
    with h5py.File(path, "r+") as handle:
        group, group_name = _resolve_h5_data_group(handle, source_group=source_group)
        scopes = [group] if group is handle else [group, handle]
        existing = _find_h5_dataset_from_scopes(scopes, "segmask", "segmentation")
        target_group = group
        target_name = str(dataset_name or "segmask")
        if existing is not None:
            target_group = existing.parent
            target_name = str(existing.name.rsplit("/", 1)[-1])
            del target_group[target_name]
        else:
            name_map = _h5_member_name_map(target_group)
            actual = name_map.get(_canonical_h5_key(target_name))
            if actual is not None:
                del target_group[actual]
                target_name = actual
        ds = target_group.create_dataset(target_name, data=arr, compression="gzip")
        geometry_name = target_name + "_geometry1mm"
        if geometry_name in target_group:
            del target_group[geometry_name]
        if geometry_name+"_4d" in target_group:
            del target_group[geometry_name+"_4d"]
        geometry_path = (provenance or {}).get("geometry_cache_path")
        if geometry_path:
            from ..geometry_grid import read_geometry_cache, segmentation_digest
            try:
                labels, info = read_geometry_cache(geometry_path)
                if info.get("native_sha256") == segmentation_digest(native_internal):
                    info["origin_mm"] = np.asarray(origin if origin is not None else (0, 0, 0)).tolist()
                    geometry = target_group.create_dataset(geometry_name, data=labels, compression="gzip")
                    geometry.attrs["geometry_json"] = json.dumps(info)
                    temporal, _ = read_geometry_cache(geometry_path, temporal=True)
                    if temporal.ndim == 4:
                        target_group.create_dataset(geometry_name+"_4d", data=temporal, compression="gzip")
            except (OSError, KeyError, ValueError) as error:
                ds.attrs["geometry_cache_status"] = f"not_embedded: {error}"
        ds.attrs["autoflow_source"] = "auto_segmentation"
        ds.attrs["autoflow_created_at"] = segmentation_timestamp()
        if group_name is not None:
            ds.attrs["autoflow_source_group"] = str(group_name)
        if source_order:
            ds.attrs["SpatialOrder"] = np.asarray(source_order, dtype="S4")
        if resolution is not None:
            ds.attrs["Resolution"] = np.asarray(resolution, dtype=np.float32).reshape(3)
        if origin is not None:
            ds.attrs["Origin"] = np.asarray(origin, dtype=np.float32).reshape(3)
        if provenance:
            ds.attrs["provenance_json"] = json.dumps(provenance, ensure_ascii=False)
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
