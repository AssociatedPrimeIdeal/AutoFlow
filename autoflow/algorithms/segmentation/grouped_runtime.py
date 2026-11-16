"""Exact grouped feature transfer and scoped nnUNet export scheduling.

No nnUNet or external runner files are changed. Crop, normalization, resampling,
network arithmetic and window order are retained. Recognized linear exports
run on CUDA; unsupported plans retain the upstream writer.
"""
from __future__ import annotations
from functools import update_wrapper
from multiprocessing.pool import ThreadPool
from pathlib import Path
import os
import threading
from types import FunctionType, MethodType, SimpleNamespace
from typing import Any, Dict, Iterator, Sequence, Tuple
import numpy as np
from ...task_control import check_cancelled
_inference_lock = threading.RLock()

def _resample_sources(sources, configuration, new_shape, original_spacing, target_spacing, device):
    import torch
    from functools import partial
    from .cuda_budget import available_cuda_memory
    count = len(sources)
    requested = int(os.environ.get('AUTOFLOW_SHARED_RESAMPLE_BATCH', '0'))
    batch = min(count, requested) if requested > 0 else count
    cuda = torch.device(device).type == 'cuda'
    resident = False
    resample = configuration.resampling_fn_data
    if cuda:
        available = available_cuda_memory(torch, device)
        estimate = sources[0].nbytes + int(np.prod(new_shape)) * 4 * 3
        batch = max(1, min(batch, int(max(estimate, available - 16 * 1024 ** 3) // estimate)))
        base = getattr(resample, 'func', resample)
        channels = len(configuration.normalization_schemes)
        required = int(np.prod(new_shape)) * 4 * (count + 2 * channels) + 16 * 1024 ** 3
        if available >= required and getattr(base, '__name__', '') == 'resample_torch_cuda_fornnunet' and ('_cuda_device_for_current_worker' in base.__globals__):
            resample = partial(_function_with_globals(base, _cuda_device_for_current_worker=lambda : torch.device(device)), *getattr(resample, 'args', ()), **getattr(resample, 'keywords', {}) or {})
            resident = True
    from .ram_budget import ensure_ram_available
    source_bytes = int(sources[0].nbytes)
    output_bytes = int(np.prod(new_shape)) * 4
    host_pool = 0 if resident else count * output_bytes
    host = ensure_ram_available(host_pool + 2 * source_bytes,
                                'shared resampled feature pool')
    batch = min(batch, max(1, (host['available_bytes'] - host_pool)
                           // max(1, 2 * source_bytes + (0 if resident else 3 * output_bytes))))
    output = None
    position = 0
    while position < count:
        check_cancelled()
        selected = sources[position:position + batch]
        prepared = None
        try:
            prepared = np.stack(selected)
            if resident:
                prepared = torch.as_tensor(prepared, dtype=torch.float32, device=device)
            part = resample(prepared, new_shape, original_spacing, target_spacing)
            if resident:
                if not torch.is_tensor(part) or part.device != prepared.device:
                    raise RuntimeError('CUDA resampling did not retain the selected-device tensor')
                part = part.to(dtype=torch.float32)
            else:
                part = np.asarray(part, dtype=np.float32)
        except torch.cuda.OutOfMemoryError:
            prepared = None
            if batch == 1:
                raise
            batch = max(1, batch // 2)
            torch.cuda.empty_cache()
            continue
        if output is None:
            shape = (count,) + tuple(part.shape[1:])
            output = torch.empty(shape, dtype=torch.float32, device=device) if resident else np.empty(shape, np.float32)
        output[position:position + len(part)] = part
        position += len(part)
        del prepared, part
    return (output, batch)

def _upload_feature_pool(source, device, sample_channels):
    import torch
    from .cuda_budget import available_cuda_memory
    if torch.device(device).type != 'cuda':
        return None
    if torch.is_tensor(source) and source.is_cuda:
        return source
    required = source.nbytes + 2 * source[0].nbytes * int(sample_channels) + 16 * 1024 ** 3
    free = available_cuda_memory(torch, device)
    if free < required:
        torch.cuda.empty_cache()
        free = available_cuda_memory(torch, device)
    if free < required:
        return None
    try:
        return torch.as_tensor(source, dtype=torch.float32, device=device)
    except torch.cuda.OutOfMemoryError:
        pass
    torch.cuda.empty_cache()
    return None

class _FixedThreadTorch:
    """Forward torch operations while suppressing nested global thread setters."""

    def __init__(self, torch):
        self._torch = torch

    def __getattr__(self, name):
        return getattr(self._torch, name)

    def set_num_threads(self, count):
        pass

def _function_with_globals(function, **overrides):
    namespace = dict(function.__globals__)
    namespace.update(overrides)
    clone = FunctionType(function.__code__, namespace, function.__name__, function.__defaults__, function.__closure__)
    clone.__kwdefaults__ = function.__kwdefaults__
    return update_wrapper(clone, function)

def _predict_loaded_single_model(self, data):
    """Use the private predictor's loaded fold without copying weights per phase."""
    prediction = self.predict_sliding_window_return_logits(data)
    return prediction if getattr(self, '_autoflow_export_logits_on_device', False) else prediction.to('cpu')

def predict_grouped_iterator(predictor, iterator, export_workers=4):
    """Run upstream inference/export with bounded thread-based CPU export.

    Only this predictor and private copies of upstream function globals change.
    The installed runtime and unrelated predictor instances remain untouched.
    CPU or unrecognized upstream implementations retain the normal process pool.
    """
    import torch
    from nnunetv2.inference import export_prediction as export
    from autoflow.nnunet_runtime import _gpu_first_predict
    from .model_grid import capture_model_geometry, export_prediction_with_geometry
    predictor._autoflow_input_runtime = {}
    original_iterator = predictor.predict_from_data_iterator
    original_logits = predictor.predict_logits_from_preprocessed_data
    original_sliding = predictor.predict_sliding_window_return_logits
    original_internal = predictor._internal_predict_sliding_window_return_logits
    converter = export.convert_predicted_logits_to_segmentation_with_correct_shape
    writer = export.export_prediction_from_logits
    iterator_function = getattr(original_iterator, '__func__', None)
    logits_function = getattr(original_logits, '__func__', None)
    if predictor.device.type != 'cuda' or iterator_function is None or logits_function is None or ('multiprocessing' not in iterator_function.__code__.co_names) or ('convert_predicted_logits_to_segmentation_with_correct_shape' not in writer.__code__.co_names):
        iterator, export_workers = _ram_bounded_iterator(predictor, iterator, export_workers)
        if iterator_function is not None and 'export_prediction_from_logits' in iterator_function.__code__.co_names:
            scoped = _function_with_globals(iterator_function, export_prediction_from_logits=export_prediction_with_geometry)
            return scoped(predictor, iterator, save_probabilities=False, num_processes_segmentation_export=export_workers)
        return original_iterator(iterator, save_probabilities=False, num_processes_segmentation_export=export_workers)
    fixed_torch = _FixedThreadTorch(torch)
    converter = _function_with_globals(converter, torch=fixed_torch)
    writer = _function_with_globals(writer, convert_predicted_logits_to_segmentation_with_correct_shape=converter)
    native_writer = writer

    def writer(predicted, properties, configuration, plans, dataset, output, save_probabilities=False, ready_event=None):
        capture_model_geometry(predicted, properties, configuration, plans, dataset, output, device=predictor.device, ready_event=ready_event)
        from .native_grid_cuda import export_native_cuda
        if not save_probabilities and export_native_cuda(predicted, properties, configuration, plans, dataset, output, device=predictor.device, ready_event=ready_event):
            return None
        if torch.is_tensor(predicted):
            if ready_event is not None:
                ready_event.synchronize()
        from .ram_budget import cpu_export_budget
        voxels = max(int(np.prod(predicted.shape[1:])),
                     int(np.prod(properties['shape_before_cropping'])))
        required = voxels * (int(predicted.shape[0]) * 8 * 12 + 16)
        with cpu_export_budget(required):
            if torch.is_tensor(predicted):
                predicted = predicted.detach().cpu().numpy()
            return native_writer(predicted, properties, configuration, plans, dataset, output, save_probabilities)
    pool_runtime = SimpleNamespace(get_context=lambda *_: SimpleNamespace(Pool=ThreadPool))
    threaded = _function_with_globals(iterator_function, multiprocessing=pool_runtime, export_prediction_from_logits=writer, convert_predicted_logits_to_segmentation_with_correct_shape=converter)
    logits = _function_with_globals(logits_function, torch=fixed_torch)
    parameters = getattr(predictor, 'list_of_parameters', None)
    if isinstance(parameters, (list, tuple)) and len(parameters) == 1 and (getattr(predictor, '_autoflow_initialized_single_parameters', None) is parameters[0]):
        logits = _predict_loaded_single_model

    def sliding(self, data):
        return _gpu_first_predict(lambda unused, image: original_sliding(image), self, data, torch)
    with _inference_lock:
        previous_threads = torch.get_num_threads()
        previous_attributes = {name: predictor.__dict__.get(name) for name in ('predict_logits_from_preprocessed_data', 'predict_sliding_window_return_logits', '_internal_predict_sliding_window_return_logits', '_autoflow_export_logits_on_device')}
        torch.set_num_threads(min(8, os.cpu_count() or 1))
        original_sliding = _scoped_cache_reuse(original_sliding, torch)
        predictor._internal_predict_sliding_window_return_logits = _scoped_cache_reuse(original_internal, torch)
        predictor.predict_logits_from_preprocessed_data = MethodType(logits, predictor)
        predictor.predict_sliding_window_return_logits = MethodType(sliding, predictor)
        device_exports = logits is _predict_loaded_single_model
        predictor._autoflow_export_logits_on_device = device_exports
        try:
            if device_exports:
                return _predict_device_iterator(predictor, iterator, writer, max(1, int(export_workers)))
            iterator, export_workers = _ram_bounded_iterator(predictor, iterator, export_workers)
            return threaded(predictor, iterator, save_probabilities=False, num_processes_segmentation_export=max(1, int(export_workers)))
        finally:
            for (name, value) in previous_attributes.items():
                if value is None:
                    predictor.__dict__.pop(name, None)
                else:
                    setattr(predictor, name, value)
            torch.set_num_threads(previous_threads)

def prepare_grouped_temporal_sources(pipeline, sample_inputs, source_paths, plans_manager,
                                     configuration_manager, dataset_json, temporal_radius,
                                     target_sample_ids=None, source_arrays=None, source_properties=None):
    """Crop once and normalize only maps needed by the selected inference samples."""
    from nnunetv2.preprocessing.preprocessors.default_preprocessor import DefaultPreprocessor
    from nnunetv2.preprocessing.resampling.default_resampling import compute_new_shape
    if not sample_inputs:
        return
    pipeline._require_grouped_temporal_normalization(configuration_manager)
    samples = sorted(sample_inputs, key=lambda item: int(item['frame']))
    frames = [int(item['frame']) for item in samples]
    total_frames = len(samples)
    if frames != list(range(total_frames)):
        raise ValueError(f'Grouped 4D preprocessing requires complete 0..T-1 frames, got {frames}')
    expected_channels = len(pipeline.GLOBAL_CHANNEL_NAMES) + len(pipeline.TEMPORAL_FEATURE_NAMES) * (2 * int(temporal_radius) + 1)
    if expected_channels != len(configuration_manager.normalization_schemes):
        raise ValueError(f'Plan has {len(configuration_manager.normalization_schemes)} channels, but temporal radius {temporal_radius} requires {expected_channels}')
    expected_source_paths: Dict[Tuple[str, int, int], None] = {}
    for sample in samples:
        for source_key in pipeline.temporal_source_keys(int(sample['frame']), total_frames, int(temporal_radius)):
            expected_source_paths.setdefault(source_key, None)
    if list(source_paths) != list(expected_source_paths):
        raise ValueError('Grouped 4D preprocessing received incomplete or unordered source inputs')
    from .ram_budget import ensure_ram_available
    if source_arrays is not None and (list(source_arrays) != list(source_paths)
                                      or source_properties is None):
        raise ValueError('In-memory sources require matching ordered keys and reader properties')
    reader_writer = plans_manager.image_reader_writer_class()
    arrays_by_source: Dict[Tuple[str, int, int], np.ndarray] = {}
    base_properties: Dict[str, Any] | None = None
    for (source_key, image_path) in source_paths.items():
        if source_arrays is None:
            (image, properties) = reader_writer.read_images((str(image_path),))
        else:
            image, properties = source_arrays[source_key], source_properties
        if base_properties is None:
            base_properties = properties
        elif list(properties['spacing']) != list(base_properties['spacing']):
            raise ValueError(f'{image_path}: inconsistent 4D source spacing')
        arrays_by_source[source_key] = pipeline._transposed_image(image, plans_manager).astype(np.float32, copy=False)
    if base_properties is None:
        raise RuntimeError('No source image properties were loaded')
    (crop_slices, common_bbox, crop_nonzero_mask) = pipeline.common_4d_crop_metadata(arrays_by_source)
    original_spacing = [base_properties['spacing'][axis] for axis in plans_manager.transpose_forward]
    target_spacing = list(configuration_manager.spacing)
    if len(target_spacing) < len(crop_nonzero_mask.shape):
        target_spacing = [original_spacing[0], *target_spacing]
    new_shape = compute_new_shape(crop_nonzero_mask.shape, original_spacing, target_spacing)
    preprocessor = DefaultPreprocessor(verbose=False)
    normalization_seg = np.where(crop_nonzero_mask, np.int8(0), np.int8(-1))[None]
    selected_samples = [sample for sample in samples
                        if target_sample_ids is None or str(sample['sample_id']) in target_sample_ids]
    if not selected_samples:
        raise ValueError('No temporal samples selected for inference')
    needed = {key for sample in selected_samples for key in pipeline.temporal_source_keys(
        int(sample['frame']), total_frames, int(temporal_radius))}
    normalization_arrays = {key: value for key, value in arrays_by_source.items() if key in needed}
    ordered_sources = list(normalization_arrays)
    ensure_ram_available(sum(x.nbytes for x in normalization_arrays.values()) * 2,
                         'grouped source normalization')
    (normalized_sources, normalization_metadata) = pipeline.normalize_case_source_maps(normalization_arrays, crop_slices, normalization_seg, preprocessor, configuration_manager, plans_manager.foreground_intensity_properties_per_channel)
    return dict(normalized_sources=normalized_sources, ordered_sources=ordered_sources,
                base_properties=base_properties, common_bbox=common_bbox,
                crop_slices=crop_slices, crop_nonzero_mask=crop_nonzero_mask,
                shape_before_cropping=tuple(next(iter(arrays_by_source.values())).shape),
                original_spacing=original_spacing, target_spacing=target_spacing,
                new_shape=tuple(int(x) for x in new_shape), total_frames=total_frames,
                expected_channels=expected_channels, normalization_metadata=normalization_metadata,
                available_source_maps=len(arrays_by_source),
                source_storage='memory_arrays' if source_arrays is not None else 'NIfTI')


def iter_grouped_temporal_samples(pipeline, device, sample_inputs: Sequence[Dict[str, Any]], source_paths: Dict[Tuple[str, int, int], Path], plans_manager: Any, configuration_manager: Any, dataset_json: Dict[str, Any], temporal_radius: int, target_sample_ids: set[str] | None=None, reuse_cuda_window=False, source_arrays=None, source_properties=None, prepared_sources=None, prepared_callback=None) -> Iterator[Tuple[Dict[str, Any], Any, np.ndarray | None, Dict[str, Any]]]:
    """Preprocess one source 4D case with one common crop and deduplicated data resampling.

    All temporal samples from the source case share the nonzero crop produced by
    every source feature across the cardiac cycle. Data maps are then normalized
    and resampled once per unique source map (12 global + 5*T temporal maps),
    before assembly into the normal 37-channel layout. Supported large CUDA
    inference cases instead resample native maps directly into that window.

    reuse_cuda_window is private to synchronous inference: a yielded CUDA window
    is valid until the next pull and must not be retained by another consumer.
    The default produces independent tensors for existing callers.
    """
    prepared = prepared_sources
    if prepared is None:
        prepared = prepare_grouped_temporal_sources(
            pipeline, sample_inputs, source_paths, plans_manager, configuration_manager,
            dataset_json, temporal_radius, target_sample_ids, source_arrays, source_properties)
    if prepared is None:
        return
    if prepared_callback is not None:
        prepared_callback(prepared)
        return
    samples = sorted(sample_inputs, key=lambda item: int(item['frame']))
    total_frames = prepared['total_frames']
    expected_channels = prepared['expected_channels']
    normalized_sources = prepared['normalized_sources']
    ordered_sources = prepared['ordered_sources']
    base_properties = prepared['base_properties']
    common_bbox = prepared['common_bbox']
    crop_slices, crop_nonzero_mask = prepared['crop_slices'], prepared['crop_nonzero_mask']
    original_spacing, target_spacing = prepared['original_spacing'], prepared['target_spacing']
    new_shape, normalization_metadata = prepared['new_shape'], prepared['normalization_metadata']
    native_window = None
    if reuse_cuda_window and all(sample.get('label') is None for sample in samples):
        native_window = _make_cuda_resampled_window(
            normalized_sources, configuration_manager, new_shape, original_spacing,
            target_spacing, expected_channels, device)
    resampled_sources = resident_pool = None
    feature_batch = native_window.batch_size if native_window is not None else 0
    if native_window is None:
        (resampled_sources, feature_batch) = _resample_sources(
            normalized_sources, configuration_manager, new_shape, original_spacing,
            target_spacing, device)
        resident_pool = _upload_feature_pool(resampled_sources, device, expected_channels)
    native_window_fallback = False
    source_index = {source_key: index for (index, source_key) in enumerate(ordered_sources)}
    cuda_window = {}
    use_cuda_window = bool(native_window is None and reuse_cuda_window
                           and resident_pool is None and _can_stage_cuda_window(
                               resampled_sources, configuration_manager, expected_channels, device))
    for sample in samples:
        frame = int(sample['frame'])
        if target_sample_ids is not None and str(sample['sample_id']) not in target_sample_ids:
            continue
        source_keys = pipeline.temporal_source_keys(frame, total_frames, int(temporal_radius))
        check_cancelled()
        indices = [source_index[key] for key in source_keys]
        data = None
        if native_window is not None:
            import torch
            try:
                data = native_window.assemble(indices)
                feature_batch = native_window.batch_size
            except torch.cuda.OutOfMemoryError:
                native_window.close()
                native_window = None
                native_window_fallback = True
                torch.cuda.empty_cache()
                (resampled_sources, feature_batch) = _resample_sources(
                    normalized_sources, configuration_manager, new_shape,
                    original_spacing, target_spacing, device)
                # The old caller may still retain the previous window until this
                # yield completes. Avoid allocating a second CUDA window here.
                resident_pool = None
                use_cuda_window = False
        if resident_pool is not None:
            import torch
            try:
                data = torch.index_select(resident_pool, 0, torch.tensor(indices, device=device))
            except torch.cuda.OutOfMemoryError:
                pass
            if data is None:
                resident_pool = None
                if torch.is_tensor(resampled_sources):
                    resampled_sources = resampled_sources.cpu().numpy()
                torch.cuda.empty_cache()
        if data is None and use_cuda_window:
            import torch
            try:
                data = _assemble_cuda_window(resampled_sources, indices, device, cuda_window)
            except torch.cuda.OutOfMemoryError:
                cuda_window.clear()
                use_cuda_window = False
                torch.cuda.empty_cache()
        if data is None:
            data = np.stack([resampled_sources[index] for index in indices], axis=0)
        properties = dict(base_properties)
        runtime = {
            'version': pipeline.GROUPED_TEMPORAL_PREPROCESS_VERSION,
            'total_frames': total_frames, 'common_bbox': common_bbox,
            'unique_data_maps': len(ordered_sources), 'resample_batch': feature_batch,
            'source_storage': prepared['source_storage'],
            'available_source_maps': prepared['available_source_maps'],
            'sample_assembly': ('cuda_resampled_window' if native_window is not None
                                else 'cuda_window' if use_cuda_window
                                else 'cuda_resident_pool' if resident_pool is not None else 'CPU'),
        }
        if native_window is not None:
            runtime.update(native_window.summary())
        if native_window_fallback:
            runtime['native_window_fallback'] = True
        properties.update({
            'shape_before_cropping': prepared['shape_before_cropping'],
            'bbox_used_for_cropping': common_bbox,
            'shape_after_cropping_and_before_resampling': tuple(int(x) for x in crop_nonzero_mask.shape),
            'temporal_grouped_preprocessing': runtime,
            'temporal_normalization': normalization_metadata,
        })
        segmentation: np.ndarray | None = None
        label_path = sample.get('label')
        if label_path is not None:
            from nnunetv2.preprocessing.preprocessors.default_preprocessor import DefaultPreprocessor
            reader_writer = plans_manager.image_reader_writer_class()
            preprocessor = DefaultPreprocessor(verbose=False)
            (segmentation, class_locations) = pipeline._segmentation_for_grouped_training(Path(label_path), reader_writer, plans_manager, configuration_manager, dataset_json, crop_slices, crop_nonzero_mask, original_spacing, target_spacing, new_shape, preprocessor)
            properties['class_locations'] = class_locations
        yield (sample, data, segmentation, properties)

def _predict_device_iterator(predictor, iterator, writer, export_workers):
    """Retain logits in this process's CUDA export queue until both grids finish."""
    from collections import deque
    from concurrent.futures import ThreadPoolExecutor
    import torch
    from nnunetv2.inference.sliding_window_prediction import compute_gaussian
    from nnunetv2.utilities.helpers import empty_cache
    pending = deque()
    results = []
    try:
        from itertools import chain
        values = iter(iterator)
        first = next(values, None)
        if first is None:
            return []
        (export_workers, max_pending) = _device_export_workers(predictor, first, export_workers)
        predictor._autoflow_actual_export_workers = export_workers
        with ThreadPoolExecutor(max_workers=export_workers, thread_name_prefix='autoflow-device-export') as pool:
            samples = chain((first,), values)
            first = None
            for sample in samples:
                check_cancelled()
                predictor._autoflow_input_runtime = dict(
                    sample.get('data_properties', {}).get('temporal_grouped_preprocessing', {}))
                while len(pending) >= max_pending:
                    results.append(pending.popleft().result())
                if sample['ofile'] is None:
                    raise ValueError('Grouped device export requires an output filename')
                predicted = predictor.predict_logits_from_preprocessed_data(sample['data'])
                ready = None
                if predicted.is_cuda:
                    ready = torch.cuda.Event()
                    ready.record(torch.cuda.current_stream(predictor.device))
                pending.append(pool.submit(writer, predicted, sample['data_properties'], predictor.configuration_manager, predictor.plans_manager, predictor.dataset_json, sample['ofile'], False, ready_event=ready))
                del predicted, ready
            while pending:
                results.append(pending.popleft().result())
        return results
    finally:
        compute_gaussian.cache_clear()
        empty_cache(predictor.device)

def _scoped_cache_reuse(original, torch):
    """Remove only success-path cache purges, preserving all exception handling."""
    import ast, inspect, textwrap
    method = getattr(original, '__func__', None)
    if method is None:
        return original
    raw = inspect.unwrap(method)
    if raw.__name__ not in {'predict_sliding_window_return_logits', '_internal_predict_sliding_window_return_logits'}:
        return original
    try:
        tree = ast.parse(textwrap.dedent(inspect.getsource(raw)))
    except (OSError, TypeError, SyntaxError):
        return original

    class Defer(ast.NodeTransformer):

        def __init__(self):
            self.except_depth = 0
            self.removed = 0

        def visit_ExceptHandler(self, node):
            self.except_depth += 1
            self.generic_visit(node)
            self.except_depth -= 1
            return node

        def visit_Expr(self, node):
            if not self.except_depth and isinstance(node.value, ast.Call) and isinstance(node.value.func, ast.Name) and (node.value.func.id == 'empty_cache'):
                self.removed += 1
                return ast.copy_location(ast.Pass(), node)
            return self.generic_visit(node)
    transform = Defer()
    tree = transform.visit(tree)
    if not transform.removed:
        return original
    function = next((n for n in tree.body if isinstance(n, ast.FunctionDef)))
    function.decorator_list = []
    namespace = dict(raw.__globals__)
    ast.fix_missing_locations(tree)
    exec(compile(tree, raw.__code__.co_filename, 'exec'), namespace)
    return MethodType(torch.inference_mode()(namespace[function.name]), original.__self__)

def _device_export_workers(predictor, sample, requested):
    """Leave a conservative network workspace within the process allocation cap."""
    import torch
    from .cuda_budget import available_cuda_memory
    shape = np.asarray(sample['data'].shape[1:], dtype=np.int64)
    padded = np.maximum(shape, np.asarray(predictor.configuration_manager.patch_size))
    voxel_count = int(np.prod(shape))
    padded_count = int(np.prod(padded))
    channels = int(sample['data'].shape[0])
    classes = int(predictor.label_manager.num_segmentation_heads)
    logits_bytes = classes * padded_count * 2
    export_bytes = voxel_count * 128 + 256 * 1024 ** 2
    workspace = 12 * 1024 ** 3 + max(0, channels * (padded_count - int(np.prod(predictor.configuration_manager.patch_size))) * 4)
    available = available_cuda_memory(torch, predictor.device)
    requested = _host_export_workers(predictor, sample, requested)
    for workers in range(requested, 0, -1):
        pending = workers + 1
        if workspace + workers * export_bytes + pending * logits_bytes <= available:
            return (workers, pending)
    return (1, 1)


def _host_export_workers(predictor, sample, requested):
    """Reserve shared inputs once and bound simultaneous CPU fallback scratch."""
    from .ram_budget import ensure_ram_available
    shape = sample['data'].shape[1:]
    properties = sample.get('data_properties', {})
    native = properties.get('shape_before_cropping', shape)
    voxels = max(int(np.prod(shape)), int(np.prod(native)))
    classes = int(predictor.label_manager.num_segmentation_heads)
    channels = int(sample['data'].shape[0])
    # Conservative float64 score/interpolation buffers, CPU queued results and
    # per-sample padding. Existing shared pools are already counted by RSS.
    function = getattr(predictor.configuration_manager, 'resampling_fn_probabilities', None)
    base = getattr(function, 'func', function)
    keywords = getattr(function, 'keywords', {}) or {}
    fast = (predictor.device.type == 'cuda'
            and not getattr(predictor.label_manager, 'has_regions', True)
            and getattr(base, '__name__', '') == 'resample_data_or_seg_to_shape'
            and keywords.get('order', 3) == 1
            and not keywords.get('is_seg', False))
    estimated = (voxels * (classes * 2 + 32) + 512 * 1024 ** 2 if fast else
                 voxels * (classes * 8 * 12 + channels * 4 * 3 + 16))
    state = ensure_ram_available(estimated, 'one segmentation export')
    return max(1, min(max(1, int(requested)), state['available_bytes'] // max(1, estimated)))


def _ram_bounded_iterator(predictor, iterator, requested):
    from itertools import chain
    values = iter(iterator)
    first = next(values, None)
    if first is None:
        return iter(()), 1
    workers = _host_export_workers(predictor, first, requested)
    return chain((first,), values), workers

def _can_stage_cuda_window(source, configuration, channels, device):
    import torch
    if torch.device(device).type != 'cuda' or torch.is_tensor(source):
        return False
    return _cuda_window_fits(source.shape[1:], configuration, channels, device)


def _assemble_cuda_window(source, indices, device, state):
    """Copy unchanged FP32 maps into one sequential-consumer CUDA window."""
    import torch
    keys = tuple((int(i) for i in indices))
    shape = (len(keys),) + tuple(source.shape[1:])
    with torch.cuda.device(device), torch.inference_mode():
        selected = torch.device('cuda', torch.cuda.current_device())
        data = state.get('data')
        if data is None or tuple(data.shape) != shape or data.device != selected:
            data = torch.empty(shape, dtype=torch.float32, device=selected)
            state.clear()
            state['data'] = data
        previous = state.get('keys')
        shifted = previous is not None and len(keys) >= 17 and (keys[:12] == previous[:12]) and (keys[12:-5] == previous[17:])
        if shifted:
            for first in range(12, len(keys) - 5, 5):
                data[first:first + 5].copy_(data[first + 5:first + 10])
            start = len(keys) - 5
        else:
            start = 0
        for channel in range(start, len(keys)):
            value = torch.from_numpy(np.ascontiguousarray(source[keys[channel]], dtype=np.float32))
            data[channel].copy_(value, non_blocking=False)
        state['keys'] = keys
        state['H2D_maps'] = state.get('H2D_maps', 0) + len(keys) - start
        return data


def _make_cuda_resampled_window(sources, configuration, new_shape, original_spacing,
                                 target_spacing, channels, device):
    """Use native-map streaming only when a full model-grid pool cannot fit."""
    import torch
    from functools import partial
    from .cuda_budget import available_cuda_memory
    from .resampled_window import CudaResampledWindow

    if torch.device(device).type != 'cuda' or not sources:
        return None
    resample = configuration.resampling_fn_data
    base = getattr(resample, 'func', resample)
    kwargs = getattr(resample, 'keywords', {}) or {}
    if (getattr(base, '__name__', '') != 'resample_torch_cuda_fornnunet'
            or '_cuda_device_for_current_worker' not in base.__globals__
            or getattr(resample, 'args', ()) or kwargs.get('is_seg', False)):
        return None
    inner = base.__globals__.get('resample_torch_fornnunet')
    simple = getattr(inner, '__globals__', {}).get('resample_torch_simple')
    if inner is None or simple is None:
        return None
    shape = tuple(int(x) for x in new_shape)
    if (len(shape) != 3 or len(original_spacing) != 3 or len(target_spacing) != 3
            or any(x.ndim != 3 or x.dtype != np.float32 or x.shape != sources[0].shape
                   for x in sources)):
        return None
    from nnunetv2.configuration import ANISO_THRESHOLD
    from nnunetv2.preprocessing.resampling.default_resampling import determine_do_sep_z_and_axis
    separate, _ = determine_do_sep_z_and_axis(
        kwargs.get('force_separate_z'), original_spacing, target_spacing,
        kwargs.get('separate_z_anisotropy_threshold', ANISO_THRESHOLD))
    if separate:
        return None
    available = available_cuda_memory(torch, device)
    out_bytes = int(np.prod(shape)) * 4
    resident_bytes = out_bytes * (len(sources) + 2 * int(channels)) + 16 * 1024 ** 3
    if available >= resident_bytes:
        return None
    requested = int(os.environ.get('AUTOFLOW_SHARED_RESAMPLE_BATCH', '0'))
    # There is no fixed map-count limit. The selected window and network must
    # still fit with at least one resampling map; live scratch is checked again
    # inside assemble(), and OOM retries only lower this case's batch ceiling.
    batch = min(int(channels), requested) if requested > 0 else int(channels)
    scratch = sources[0].nbytes + 2 * out_bytes
    if not _cuda_window_fits(shape, configuration, channels, device, extra_bytes=scratch):
        return None
    with torch.cuda.device(device):
        selected = torch.device('cuda', torch.cuda.current_device())
    # Preserve the upstream arithmetic while avoiding nested global thread setters
    # during concurrent prediction export. The installed package is untouched.
    fixed = _FixedThreadTorch(torch)
    simple = _function_with_globals(simple, torch=fixed)
    inner = _function_with_globals(inner, resample_torch_simple=simple)
    scoped = _function_with_globals(
        base, _cuda_device_for_current_worker=lambda: selected,
        resample_torch_fornnunet=inner)
    return CudaResampledWindow(
        sources, shape, original_spacing, target_spacing, selected,
        partial(scoped, **kwargs), batch_size=batch)


def _cuda_window_fits(shape, configuration, channels, device, *, extra_bytes=0):
    import torch
    from .cuda_budget import available_cuda_memory
    if torch.device(device).type != 'cuda':
        return False
    shape = np.asarray(shape, dtype=np.int64)
    patch = np.asarray(configuration.patch_size, dtype=np.int64)
    padded = np.maximum(shape, patch)
    frame_bytes = int(np.prod(shape)) * int(channels) * 4
    workspace = 12 * 1024 ** 3 + max(
        0, int(channels) * (int(np.prod(padded)) - int(np.prod(patch))) * 4)
    return available_cuda_memory(torch, device) >= frame_bytes + workspace + int(extra_bytes)
