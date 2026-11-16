"""Retain model predictions on an exact 1-mm grid before native-grid export."""
import json
from pathlib import Path
import numpy as np
from scipy.ndimage import affine_transform


def capture_model_geometry(logits, properties, configuration, plans, dataset, output, *, device=None, ready_event=None):
    """Interpolate model logits directly to 1 mm, then classify and undo axes.

    The effective preprocessor lattice follows voxel-center alignment: its
    extent is cropped native shape * native spacing (rounded model shape).
    No native exported hard segmentation is used to construct this cache.
    """
    import torch
    from ..geometry_grid import grid_shape
    if isinstance(dataset, str):
        dataset = json.loads(Path(dataset).read_text())
    manager = plans.get_label_manager(dataset)
    array = logits if torch.is_tensor(logits) and logits.is_cuda and not manager.has_regions else (logits.detach().cpu().numpy() if torch.is_tensor(logits) else np.asarray(logits))
    if array.ndim != 4:
        raise ValueError('Model geometry cache requires 3-D logits')
    source_spacing = np.asarray(properties['spacing'])[plans.transpose_forward]
    crop_shape = np.asarray(properties['shape_after_cropping_and_before_resampling'])
    effective = crop_shape * source_spacing / np.asarray(array.shape[1:])
    bbox = np.asarray(properties['bbox_used_for_cropping'])
    first = (bbox[:, 0] - .5)*source_spacing + .5*effective
    full_shape = grid_shape(properties['shape_before_cropping'], source_spacing)
    # AutoFlow LR/AP/FH -> NIfTI HF/AP/RL reverses X and Z. The reader
    # reverses array axes again. Compensate ceil padding on those two axes
    # before restoring AutoFlow axes, so its physical origin stays exact.
    padding = (np.asarray(full_shape)-1) - (np.asarray(properties['shape_before_cropping'])-1)*source_spacing
    reader_padding = padding[plans.transpose_backward]
    reader_origin = np.array([-reader_padding[0], 0., -reader_padding[2]])
    target_origin = reader_origin[plans.transpose_forward]
    lower = np.maximum(0, np.ceil((bbox[:, 0]-.5)*source_spacing-target_origin).astype(int))
    upper = np.minimum(full_shape, np.floor((bbox[:, 1]-.5)*source_spacing-target_origin).astype(int)+1)
    shape = tuple(np.maximum(0, upper-lower))
    final = np.zeros(full_shape, np.int16)
    if all(shape):
        if not manager.has_regions:
            from .model_grid_cuda import classify_model_logits_cuda
            segmentation = classify_model_logits_cuda(
                array, shape, 1/effective, (lower+target_origin-first)/effective,
                device=device, ready_event=ready_event)
            if segmentation is None:
                from .ram_budget import cpu_export_budget
                required = int(np.prod(array.shape)) * 4 + int(np.prod(shape)) * 16
                with cpu_export_budget(required):
                    if ready_event is not None:
                        ready_event.synchronize()
                    array = array.detach().cpu().numpy() if torch.is_tensor(array) else array
                    best = np.full(shape, -np.inf, np.float32)
                    segmentation = np.zeros(shape, np.int16)
                    for channel in range(array.shape[0]):
                        sampled = affine_transform(np.asarray(array[channel], np.float32), np.diag(1/effective),
                            offset=(lower+target_origin-first)/effective, output_shape=shape, order=1,
                            mode='nearest', prefilter=False)
                        selected = sampled > best
                        segmentation[selected] = channel
                        best[selected] = sampled[selected]
        else:
            from .ram_budget import cpu_export_budget
            required = int(np.prod(array.shape)) * 4 + int(np.prod(shape)) * (array.shape[0] * 8 + 16)
            with cpu_export_budget(required):
                sampled = np.stack([affine_transform(np.asarray(channel, np.float32), np.diag(1/effective),
                    offset=(lower+target_origin-first)/effective, output_shape=shape, order=1,
                    mode='nearest', prefilter=False) for channel in array])
                segmentation = manager.convert_logits_to_segmentation(sampled)
                if torch.is_tensor(segmentation):
                    segmentation = segmentation.cpu().numpy()
        final[tuple(slice(int(a), int(b)) for a, b in zip(lower, upper))] = segmentation
    final = final.transpose(plans.transpose_backward)
    rw = plans.image_reader_writer_class()
    from copy import deepcopy
    output_properties = deepcopy(properties)
    output_properties['spacing'] = [1., 1., 1.]
    if 'sitk_stuff' in output_properties:
        output_properties['sitk_stuff']['spacing'] = (1., 1., 1.)
    if 'nibabel_stuff' in output_properties:
        affine = np.asarray(output_properties['nibabel_stuff']['original_affine']).copy()
        affine[:3, :3] /= np.linalg.norm(affine[:3, :3], axis=0)
        output_properties['nibabel_stuff']['original_affine'] = affine
    supported = {
        ('nnunetv2.imageio.nibabel_reader_writer', 'NibabelIO'),
        ('nnunetv2.imageio.simpleitk_reader_writer', 'SimpleITKIO'),
    }
    if ((type(rw).__module__, type(rw).__name__) in supported
            and np.min(final) >= 0):
        # Both standard writers reverse these array axes and quantize positive
        # integer labels exactly. Keep this internal handoff uncompressed;
        # the persistent portable geometry NPZ is still written normally.
        nifti_labels = final.transpose(2, 1, 0)
        if final.size >= 1024**2:
            _save_geometry_region(output, nifti_labels)
        else:
            np.save(str(output)+'.geometry1mm.npy', nifti_labels, allow_pickle=False)
    else:
        rw.write_seg(final, str(output)+'.geometry1mm.nii.gz', output_properties)


def _save_geometry_region(output, nifti_labels):
    """Store an exact foreground crop in AutoFlow coordinates for private handoff."""
    from .channels import _restore_autoflow_segmentation
    from ..preprocess import _component_bbox
    array = _restore_autoflow_segmentation(nifti_labels)
    region = _component_bbox(array)
    if region is None:
        region = (slice(0, 0),) * 3
    np.savez(str(output) + '.geometry1mm.region.npz', shape=array.shape,
             start=[part.start for part in region], labels=array[region])


def _read_geometry_region(path):
    from .channels import _restore_autoflow_segmentation
    from .io import _read_nifti_segmentation
    from ..preprocess import _component_bbox
    if path.suffix == '.npz':
        with np.load(path, allow_pickle=False) as cache:
            shape = tuple(int(n) for n in cache['shape'])
            start = tuple(int(n) for n in cache['start'])
            block = cache['labels']
        if len(shape) != 3 or len(start) != 3 or block.ndim != 3 or block.dtype != np.int16:
            raise ValueError('Invalid private geometry crop')
        region = tuple(slice(a, a + n) for a, n in zip(start, block.shape))
        if any(size <= 0 or part.start < 0 or part.stop > size for size, part in zip(shape, region)):
            raise ValueError('Geometry crop outside the model grid')
        return shape, region if block.size else None, block
    labels = (np.load(path, mmap_mode='r', allow_pickle=False) if path.suffix == '.npy'
              else _read_nifti_segmentation(path))
    array = _restore_autoflow_segmentation(labels)
    region = _component_bbox(array)
    return array.shape, region, array[region] if region is not None else None


def export_prediction_with_geometry(predicted_array_or_file, properties_dict, configuration_manager,
                                    plans_manager, dataset_json_dict_or_file, output_file_truncated,
                                    save_probabilities=False):
    from nnunetv2.inference.export_prediction import export_prediction_from_logits
    capture_model_geometry(predicted_array_or_file, properties_dict, configuration_manager,
                           plans_manager, dataset_json_dict_or_file, output_file_truncated)
    return export_prediction_from_logits(predicted_array_or_file, properties_dict, configuration_manager,
        plans_manager, dataset_json_dict_or_file, output_file_truncated, save_probabilities)


def configure_geometry_export_runtime():
    from .cuda_budget import configure_predictor_cuda_budget
    configure_predictor_cuda_budget()
    import nnunetv2.inference.predict_from_raw_data as runtime
    runtime.export_prediction_from_logits = export_prediction_with_geometry


def collect_geometry_cache(predictions, native, resolution, origin, label_map, artifact_prefix, *, device=None):
    """Vote 4-D model-grid labels and persist a receipt next to native output."""
    from .channels import _apply_label_map
    from ..preprocess import majority_vote_labels_3d
    from ..geometry_grid import save_geometry_cache
    paths = []
    for prediction in predictions:
        prefix = str(prediction)[:-7]
        candidates = [Path(prefix + ext) for ext in ('.geometry1mm.region.npz', '.geometry1mm.npy', '.geometry1mm.nii.gz')]
        paths.append(next((path for path in candidates if path.is_file()), candidates[-1]))
    if not artifact_prefix or not paths or not all(path.is_file() for path in paths):
        return {}
    first = _read_geometry_region(paths[0])
    shape = first[0]
    background = _apply_label_map(np.zeros(1, np.int16), label_map)[0]
    temporal = None
    vote_backend = 'single_frame'
    if len(paths) > 1:
        from .ram_budget import ensure_ram_available
        from .geometry_vote_cuda import vote_geometry_cuda
        ensure_ram_available(int(np.prod(shape)) * 2 * (len(paths) + 1), 'temporal geometry cache')
        temporal = np.zeros(shape + (len(paths),), np.int16)
        if background != 0:
            temporal.fill(background)
        bounds = []
        for frame, path in enumerate(paths):
            frame_shape, region, block = first if frame == 0 else _read_geometry_region(path)
            if frame_shape != shape:
                raise ValueError('Model geometry shape differs across phases')
            if region is not None:
                temporal[region + (frame,)] = _apply_label_map(block, label_map)
                bounds.append(region)
        # Outside the union, every phase has exactly the mapped background.
        labels = np.full(shape, background, np.int16)
        vote_backend = 'constant_background'
        if bounds:
            region = tuple(slice(min(axis.start for axis in spans), max(axis.stop for axis in spans))
                           for spans in zip(*bounds))
            cropped = temporal[region]
            voted = vote_geometry_cuda(cropped, device)
            if voted is None:
                voted = majority_vote_labels_3d(cropped, backend='cpu')
                vote_backend = 'cpu'
            else:
                vote_backend = 'torch_cuda'
            labels[region] = voted
    else:
        labels = np.full(shape, background, np.int16)
        if first[1] is not None:
            labels[first[1]] = _apply_label_map(first[2], label_map)
    path = str(artifact_prefix)+'.geometry1mm.npz'
    metadata = save_geometry_cache(path, labels, native, resolution, origin, 'model_logits_linear_then_classify', temporal_labels=temporal)
    return {'geometry_cache_path': path, 'geometry_cache': metadata,
            'geometry_cache_handoff': ('region_npz' if all(p.suffix == '.npz' for p in paths) else
                                       'npy' if all(p.suffix == '.npy' for p in paths) else 'NIfTI_or_mixed'),
            'geometry_vote_backend': vote_backend}
