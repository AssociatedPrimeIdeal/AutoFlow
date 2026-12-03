"""Grouped Dataset7020 preprocessing and inference adapter."""
import hashlib
import importlib.util
import os
import shutil
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
from ._common import segmentation_timestamp
from . import shared_helpers
_PREDICTOR_CACHE = {}
from .grouped_runtime import iter_grouped_temporal_samples, predict_grouped_iterator
from .channels import _apply_label_map, _nnunet_channel_volumes, _ordered_mapping_values, _parse_nnunet_temporal_channel, _restore_autoflow_segmentation
from .io import _read_nifti_segmentation, _write_nifti_segmentation, _write_nifti_volume
from .models import _python_from_4d_pipeline_script
from .runtime import _emit_progress

def _speed_from_components(flow):
    """Evaluate the three-term FP32 norm in bounded spatial slabs."""
    if flow.dtype != np.float32 or flow.shape[-1] != 3:
        return np.linalg.norm(flow, axis=-1).astype(np.float32, copy=False)
    speed = np.empty(flow.shape[:-1], dtype=np.float32)
    slab = max(1, (2 * 1024**2) // max(speed[0:1].nbytes, 1))
    for start in range(0, len(flow), slab):
        block = flow[start:start + slab]
        output = speed[start:start + slab]
        np.square(block[..., 0], out=output)
        scratch = np.square(block[..., 1])
        np.add(output, scratch, out=output)
        np.square(block[..., 2], out=scratch)
        np.add(output, scratch, out=output)
        np.sqrt(output, out=output)
    return speed


def _load_4d_pipeline_module(script_path):
    """Load the external grouped-preprocessing helpers when available."""
    path = Path(script_path).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f'4D pipeline script not found: {path}')
    scripts_root = path.parent.parent.parent
    for root in (scripts_root, path.parent.parent, path.parent):
        if str(root) not in sys.path:
            sys.path.insert(0, str(root))
    module_path = path.parent / 'run_4dflow.py'
    if not module_path.is_file():
        raise FileNotFoundError(f'grouped 4D runner not found: {module_path}')
    module_name = 'autoflow_external_4dflow_' + hashlib.sha1(str(module_path).encode('utf-8')).hexdigest()[:12]
    module = sys.modules.get(module_name)
    if module is not None:
        return module
    spec = importlib.util.spec_from_file_location(module_name, module_path)
    if spec is None or spec.loader is None:
        raise ImportError(f'could not load grouped 4D runner: {module_path}')
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    old_cwd = os.getcwd()
    try:
        os.chdir(scripts_root)
        spec.loader.exec_module(module)
    finally:
        os.chdir(old_cwd)
    return module

def _install_nnunet_4d_resampler(script_path):
    """Install the Dataset7020 GPU resampler into the active nnUNet package."""
    path = Path(script_path).expanduser().resolve()
    scripts_root = path.parent.parent.parent
    source_file = scripts_root / 'nnunet' / 'gpu_resampling.py'
    if not source_file.is_file():
        raise FileNotFoundError(f'Dataset7020 GPU resampler not found: {source_file}')
    import nnunetv2
    target_dir = Path(nnunetv2.__file__).resolve().parent / 'preprocessing' / 'resampling'
    target_dir.mkdir(parents=True, exist_ok=True)
    target_file = target_dir / 'gpu_resampling.py'
    try:
        available = importlib.import_module('nnunetv2.preprocessing.resampling.gpu_resampling')
        if callable(getattr(available, 'resample_torch_cuda_fornnunet', None)):
            # Keep the working, version-matched runtime arithmetic. In
            # particular, a 2.5 compatibility bundle must not replace a valid
            # resampler in a newer nnUNet environment merely to select GPU 1.
            return target_file
    except ImportError:
        pass
    # A fresh compatibility installation also needs the pinned relative
    # dependencies shipped beside the external wrapper.
    import re
    pending = [source_file]
    copied = set()
    while pending:
        source = pending.pop()
        if source.name in copied:
            continue
        copied.add(source.name)
        for dependency in re.findall(r'^from \.(_official_[A-Za-z0-9_]+) import',
                                     source.read_text(encoding='utf-8'), flags=re.MULTILINE):
            companion = source_file.parent / (dependency + '.py')
            if not companion.is_file():
                raise FileNotFoundError(f'Missing nnUNet resampler dependency: {companion}')
            pending.append(companion)
        destination = target_dir / source.name
        if not destination.exists() or destination.read_bytes() != source.read_bytes():
            shutil.copy2(source, destination)
    importlib.invalidate_caches()
    return target_file

def _nnunet_4d_temporal_radius(channel_names):
    offsets = [parsed[0] for name in channel_names if (parsed := _parse_nnunet_temporal_channel(name))]
    if not offsets:
        raise ValueError('4D nnUNet model does not define temporal channels')
    radius = max((abs(int(value)) for value in offsets))
    expected = 12 + 5 * (2 * radius + 1)
    if len(channel_names) != expected:
        raise ValueError(f'4D nnUNet channel layout has {len(channel_names)} channels; expected {expected} for temporal radius {radius}')
    return radius

def _generate_nnunet_4d_grouped(mag_nnunet, flow_nnunet, resolution_nnunet, model_path, dataset_json, selected_folds, checkpoint_name, resolved_device, label_map, safe_case_id, affine, pipeline_script, num_processes_segmentation_export, artifact_prefix, progress_callback, t_total_start, origin=None, gpu_memory_limit_gb=24, ram_memory_limit_gb=64, prediction_mode='all', prepare_only=False, prepared_directory=None, artifact_affine=None):
    """Predict all temporal samples with one common crop and shared resampling."""
    pipeline = shared_helpers
    if str(resolved_device).strip().lower().startswith('cuda') and pipeline_script and Path(pipeline_script).is_file():
        _install_nnunet_4d_resampler(pipeline_script)
    channel_names = _ordered_mapping_values(dataset_json.get('channel_names') or dataset_json.get('modality') or {})
    radius = _nnunet_4d_temporal_radius(channel_names)
    nt = int(mag_nnunet.shape[3])
    if nt < 1:
        raise ValueError('4D nnUNet input has no time frames')
    from .ram_budget import ensure_ram_available
    ensure_ram_available(3 * (mag_nnunet.nbytes + flow_nnunet.nbytes),
                         'grouped feature preparation')
    global_names = ['mag_std_xyz', 'mag_mean_xyz', 'pcmra_std_xyz', 'pcmra_mean_xyz', 'flow_x_mean_xyz', 'flow_y_mean_xyz', 'flow_z_mean_xyz', 'flow_mag_mean_xyz', 'flow_x_std_xyz', 'flow_y_std_xyz', 'flow_z_std_xyz', 'flow_mag_std_xyz']
    speed = _speed_from_components(flow_nnunet)
    pcmra = (mag_nnunet * speed).astype(np.float32, copy=False)
    from .prediction_policy import prediction_frames, parse_prediction_mode
    prediction_mode = parse_prediction_mode(prediction_mode)
    selected_frames, frame_selection = prediction_frames(pcmra, prediction_mode)
    global_values = _nnunet_channel_volumes(global_names, mag_nnunet, flow_nnunet, speed=speed, pcmra=pcmra)
    global_by_name = dict(zip(global_names, global_values))
    with TemporaryDirectory(prefix='autoflow_nnunet4d_grouped_') as tmp_root:
        tmp_root = Path(tmp_root)
        input_dir = tmp_root / 'input'
        output_dir = tmp_root / 'output'
        input_dir.mkdir(parents=True, exist_ok=True)
        output_dir.mkdir(parents=True, exist_ok=True)
        source_paths = {}
        source_volumes = {}
        samples = []
        for frame in range(nt):
            sample_id = f'{safe_case_id}__t{frame:03d}'
            samples.append({'sample_id': sample_id, 'frame': frame, 'label': None})
            for source_key in pipeline.temporal_source_keys(frame, nt, radius):
                source_paths.setdefault(source_key, None)
        temporal_features = (flow_nnunet[..., 0], flow_nnunet[..., 1], flow_nnunet[..., 2], mag_nnunet, pcmra)
        for source_key in source_paths:
            (kind, feature_index, frame) = source_key
            if kind == 'global':
                source_volumes[source_key] = global_values[int(feature_index)]
            else:
                source_volumes[source_key] = temporal_features[int(feature_index)][..., int(frame)]

        def _write_source(item):
            (index, (source_key, volume)) = item
            (kind, feature_index, frame) = source_key
            frame_token = 'global' if kind == 'global' else f't{int(frame):03d}'
            path = input_dir / f'source_{kind}_{int(feature_index):02d}_{frame_token}_{index:03d}.nii'
            _write_nifti_volume(volume, affine, path)
            return (source_key, path)
        _emit_progress(progress_callback, stage='autoseg_prepare_inputs', message=f'Preparing grouped 4D inputs ({len(source_paths)} unique maps, {nt} temporal samples)...', current=2, total=5, elapsed_sec=time.perf_counter() - t_total_start, detail_current=0, detail_total=len(source_paths), grouped_preprocessing=True, temporal_radius=radius)
        import torch
        from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor
        torch_device = torch.device(str(resolved_device))
        (predictor, model_reused) = _get_predictor(model_path, selected_folds, checkpoint_name, torch_device, gpu_memory_limit_gb=gpu_memory_limit_gb)
        from .source_memory import memory_source_inputs
        source_arrays, source_properties = memory_source_inputs(
            source_volumes, affine, input_dir, predictor.plans_manager, _write_nifti_volume)
        if source_arrays is None:
            items = list(zip(source_paths.keys(), source_volumes.values()))
            worker_count = min(4, max(1, len(items)))
            per_write = max(volume.nbytes for volume in source_volumes.values()) * 2
            headroom = ensure_ram_available(per_write, 'NIfTI source preparation')
            worker_count = min(worker_count, max(1, headroom['available_bytes'] // per_write))
            with ThreadPoolExecutor(max_workers=worker_count, thread_name_prefix='autoflow-nnunet4d-source') as executor:
                written = list(executor.map(_write_source, enumerate(items)))
            for (source_key, path) in written:
                source_paths[source_key] = path
        if torch_device.type != 'cuda':
            configuration = getattr(predictor.configuration_manager, 'configuration', None)
            if isinstance(configuration, dict):
                configuration['resampling_fn_data'] = 'resample_data_or_seg_to_shape'
                configuration['resampling_fn_data_kwargs'] = {'is_seg': False, 'order': 3, 'order_z': 0, 'force_separate_z': None}
                if 'resampling_fn_probabilities' in configuration:
                    configuration['resampling_fn_probabilities'] = 'resample_data_or_seg_to_shape'
                    configuration['resampling_fn_probabilities_kwargs'] = {'is_seg': False, 'order': 3, 'order_z': 0, 'force_separate_z': None}
        _emit_progress(progress_callback, stage='autoseg_run_inference', message=f'Running grouped 4D nnUNet inference on {resolved_device}...', current=3, total=5, elapsed_sec=time.perf_counter() - t_total_start, grouped_preprocessing=True, temporal_radius=radius, unique_source_maps=len(source_paths))
        selected_ids = {samples[frame]['sample_id'] for frame in selected_frames}
        prepared_path = None
        def persist_prepared(prepared):
            nonlocal prepared_path
            from .prepared_case import save_prepared_case, model_identity
            metadata = dict(model_path=str(model_path), selected_folds=list(selected_folds),
                checkpoint_name=checkpoint_name, dataset_json=dataset_json,
                safe_case_id=safe_case_id, temporal_radius=radius,
                label_map=label_map, affine=np.asarray(affine), artifact_affine=artifact_affine,
                resolution_nnunet=np.asarray(resolution_nnunet),
                origin=np.asarray(origin if origin is not None else (0, 0, 0)),
                artifact_prefix=str(artifact_prefix or ''), selected_frames=selected_frames,
                prediction_mode=prediction_mode, frame_selection=frame_selection,
                model_reused=model_reused, pipeline_script=str(pipeline_script or ''),
                channel_names=channel_names, total_frames=nt,
                unique_source_maps=len(source_paths))
            prepared_path = save_prepared_case(prepared, prepared_directory, samples, metadata,
                model_identity(model_path, selected_folds, checkpoint_name))
        raw_iterator = iter_grouped_temporal_samples(pipeline, torch_device, samples, source_paths, predictor.plans_manager, predictor.configuration_manager, predictor.dataset_json, radius, target_sample_ids=selected_ids, reuse_cuda_window=True, source_arrays=source_arrays, source_properties=source_properties, prepared_callback=persist_prepared if prepare_only else None)
        if prepare_only:
            if not prepared_directory:
                raise ValueError('Shared preparation requires an owned output directory')
            for _ in raw_iterator:
                raise RuntimeError('Preparation unexpectedly yielded prediction data')
            return None, dict(prepared_case=prepared_path, model_reused=model_reused,
                              selected_frames=selected_frames, frame_selection=frame_selection,
                              total_frames=nt)
        import torch

        def _predictor_iterator():
            for (sample, data, segmentation, properties) in raw_iterator:
                if segmentation is not None:
                    raise RuntimeError(f"{sample['sample_id']}: prediction input unexpectedly has a segmentation")
                yield {'data': data if torch.is_tensor(data) else torch.from_numpy(np.ascontiguousarray(data, dtype=np.float32)), 'data_properties': properties, 'ofile': str(output_dir / str(sample['sample_id']))}
        predict_grouped_iterator(predictor, _predictor_iterator(), export_workers=4 if num_processes_segmentation_export is None else max(1, int(num_processes_segmentation_export)))
        _emit_progress(progress_callback, stage='autoseg_read_prediction', message='Reading grouped 4D nnUNet predictions...', current=4, total=5, elapsed_sec=time.perf_counter() - t_total_start, grouped_preprocessing=True)
        seg_4d, cache_provenance, artifact_prediction = _collect_grouped_predictions(
            output_dir, safe_case_id, selected_frames, nt, label_map, affine,
            artifact_prefix, resolution_nnunet, origin, device=torch_device, artifact_affine=artifact_affine)
        elapsed_total = time.perf_counter() - t_total_start
        _emit_progress(progress_callback, stage='autoseg_finalize', message='Finalizing grouped 4D auto segmentation volume...', current=5, total=5, elapsed_sec=elapsed_total, grouped_preprocessing=True)
        provenance = {'source': 'auto', 'backend': 'nnUNet4D', 'model_folder': str(model_path), 'pipeline_script': str(pipeline_script or ''), 'python_executable': str(sys.executable), 'checkpoint': str(checkpoint_name), 'device': str(resolved_device), 'folds': list(selected_folds), 'fold_mode': 'grouped', 'channel_names': list(channel_names), 'time_count': nt, 'temporal_radius': radius, 'grouped_preprocessing': True, 'normalization_policy': shared_helpers.GROUPED_TEMPORAL_PREPROCESS_VERSION, 'model_reused': model_reused, 'unique_source_maps': len(source_paths), 'label_map': {str(k): int(v) for (k, v) in label_map.items()}, 'case_id': str(safe_case_id), 'created_at': segmentation_timestamp(), 'command': [], 'preprocessing_device': 'model', 'feature_files': [], 'segmentation_nifti': '' if artifact_prediction is None else str(artifact_prediction), 'prediction_file': '' if artifact_prediction is None else str(artifact_prediction), 'elapsed_sec': float(elapsed_total)}
        provenance.update(cache_provenance)
        provenance.update(prediction_mode=prediction_mode, predicted_frames=selected_frames,
                          inference_frame_count=len(selected_frames),
                          broadcast_prediction=len(selected_frames) == 1 and nt > 1,
                          **frame_selection)
        from .cuda_budget import cuda_budget_info
        provenance['cuda_memory'] = cuda_budget_info(torch, torch_device)
        provenance['input_runtime'] = dict(getattr(predictor, '_autoflow_input_runtime', {}))
        provenance['actual_export_workers'] = getattr(predictor, '_autoflow_actual_export_workers', None)
        return (np.asarray(seg_4d, dtype=np.int16), provenance)


def _collect_grouped_predictions(output_dir, case_id, frames, total_frames, label_map,
                                 affine, artifact_prefix, resolution_nnunet, origin, *, device=None, artifact_affine=None):
    paths = [Path(output_dir) / f'{case_id}__t{frame:03d}.nii.gz' for frame in frames]
    for path in paths:
        if not path.is_file():
            raise FileNotFoundError(f'grouped 4D nnUNet prediction not found: {path}')
    values = [_read_nifti_segmentation(path) for path in paths]
    seg_nnunet = _apply_label_map(np.stack(values, axis=3), label_map)
    if len(frames) == 1 and total_frames > 1:
        seg_nnunet = np.repeat(seg_nnunet, total_frames, axis=3)
    elif list(frames) != list(range(total_frames)):
        raise ValueError('Full temporal output is incomplete')
    artifact = Path(f'{artifact_prefix}.nii.gz') if artifact_prefix else None
    segmentation = _restore_autoflow_segmentation(seg_nnunet)
    from .model_grid import collect_geometry_cache
    cache = {}
    if artifact is not None:
        artifact.parent.mkdir(parents=True, exist_ok=True)
        # Keep both products private until both writers have finished successfully.
        with TemporaryDirectory(prefix=".grouped_export_", dir=artifact.parent) as staging:
            prefix = Path(staging) / "prediction"
            native_path = prefix.with_suffix(".nii.gz")
            with ThreadPoolExecutor(max_workers=1) as pool:
                if artifact_affine is None:
                    native_export = pool.submit(_write_nifti_segmentation, seg_nnunet, affine, native_path)
                else:
                    from .io import save_segmentation_file
                    native_export = pool.submit(save_segmentation_file, native_path, seg_nnunet, affine=artifact_affine)
                cache = collect_geometry_cache(paths, segmentation, np.asarray(resolution_nnunet)[::-1],
                    np.asarray(origin if origin is not None else (0, 0, 0)), label_map, str(prefix), device=device)
                native_export.result()
            os.replace(native_path, artifact)
            if cache:
                geometry_path = str(artifact_prefix) + ".geometry1mm.npz"
                os.replace(cache["geometry_cache_path"], geometry_path)
                cache["geometry_cache"]["path"] = cache["geometry_cache_path"] = geometry_path
    return segmentation, cache, artifact


def predict_prepared_grouped_case(path, frames, output_dir, device, *,
                                  gpu_memory_limit_gb=24, export_workers=4):
    import torch
    from .prepared_case import load_prepared_case, model_identity
    import pickle
    with Path(path).open('rb') as handle:
        record = pickle.load(handle)
    metadata = record['metadata']
    identity = model_identity(metadata['model_path'], metadata['selected_folds'], metadata['checkpoint_name'])
    prepared = load_prepared_case(path, identity)
    predictor, reused = _get_predictor(Path(metadata['model_path']), metadata['selected_folds'],
        metadata['checkpoint_name'], torch.device(device), gpu_memory_limit_gb=gpu_memory_limit_gb)
    samples = prepared['samples']
    ids = {samples[frame]['sample_id'] for frame in frames}
    raw = iter_grouped_temporal_samples(shared_helpers, torch.device(device), samples, {},
        predictor.plans_manager, predictor.configuration_manager, predictor.dataset_json,
        metadata['temporal_radius'], target_sample_ids=ids, reuse_cuda_window=True,
        prepared_sources=prepared)
    output_dir = Path(output_dir);output_dir.mkdir(parents=True, exist_ok=True)
    def iterator():
        for sample, data, segmentation, properties in raw:
            if segmentation is not None:
                raise RuntimeError('Prepared prediction unexpectedly contains labels')
            yield dict(data=data if torch.is_tensor(data) else torch.from_numpy(np.ascontiguousarray(data)),
                       data_properties=properties, ofile=str(output_dir / sample['sample_id']))
    predict_grouped_iterator(predictor, iterator(), export_workers=export_workers)
    from .cuda_budget import cuda_budget_info
    return dict(frames=list(frames), model_reused=reused,
                input_runtime=dict(getattr(predictor, '_autoflow_input_runtime', {})),
                actual_export_workers=getattr(predictor, '_autoflow_actual_export_workers', None),
                cuda_memory=cuda_budget_info(torch, torch.device(device)))


def finalize_prepared_grouped_case(path, output_dir, workers, device='cpu'):
    import pickle
    with Path(path).open('rb') as handle:
        prepared = pickle.load(handle)
    metadata = prepared['metadata']
    segmentation, cache, artifact = _collect_grouped_predictions(output_dir,
        metadata['safe_case_id'], metadata['selected_frames'], metadata['total_frames'],
        metadata['label_map'], metadata['affine'], metadata['artifact_prefix'],
        metadata['resolution_nnunet'], metadata['origin'], device=device, artifact_affine=metadata.get('artifact_affine'))
    provenance = dict(source='auto', backend='nnUNet4D', model_folder=metadata['model_path'],
        checkpoint=metadata['checkpoint_name'], folds=metadata['selected_folds'],
        channel_names=metadata['channel_names'], case_id=metadata['safe_case_id'],
        created_at=segmentation_timestamp(), pipeline_script=metadata['pipeline_script'],
        time_count=metadata['total_frames'], temporal_radius=metadata['temporal_radius'],
        grouped_preprocessing=True, fold_mode='grouped',
        normalization_policy=shared_helpers.GROUPED_TEMPORAL_PREPROCESS_VERSION,
        label_map={str(k): int(v) for k, v in metadata['label_map'].items()},
        unique_source_maps=metadata['unique_source_maps'],
        prediction_mode=metadata['prediction_mode'], predicted_frames=metadata['selected_frames'],
        inference_frame_count=len(metadata['selected_frames']),
        broadcast_prediction=len(metadata['selected_frames']) == 1 and metadata['total_frames'] > 1,
        segmentation_nifti='' if artifact is None else str(artifact),
        prediction_file='' if artifact is None else str(artifact), feature_files=[], command=[],
        preprocessing_device='model', python_executable=sys.executable,
        worker_results=workers, input_runtime=dict(source_storage=prepared['source_storage'],
            unique_data_maps=len(prepared['ordered_sources'])),
        **metadata['frame_selection'])
    provenance.update(cache)
    return np.asarray(segmentation, np.int16), provenance

def _get_predictor(model_path, selected_folds, checkpoint_name, torch_device, gpu_memory_limit_gb=24):
    from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor
    import torch
    from .cuda_budget import configure_cuda_budget
    configure_cuda_budget(torch, torch_device, gpu_memory_limit_gb)
    checkpoint_stats = tuple(((str(model_path / f'fold_{fold}' / checkpoint_name), (model_path / f'fold_{fold}' / checkpoint_name).stat().st_mtime_ns) for fold in selected_folds))
    key = (str(model_path), tuple(selected_folds), checkpoint_name, str(torch_device), float(gpu_memory_limit_gb), checkpoint_stats, (model_path / 'plans.json').stat().st_mtime_ns, (model_path / 'dataset.json').stat().st_mtime_ns)
    persistent = os.environ.get('AUTOFLOW_SHARED_WORKER_CHILD') == '1'
    if persistent and key in _PREDICTOR_CACHE:
        return (_PREDICTOR_CACHE[key], True)
    _PREDICTOR_CACHE.clear()
    if torch_device.type == 'cuda':
        torch.cuda.empty_cache()
    predictor = nnUNetPredictor(tile_step_size=0.5, use_gaussian=True, use_mirroring=False, perform_everything_on_device=torch_device.type == 'cuda', device=torch_device, verbose=False, verbose_preprocessing=False, allow_tqdm=False)
    predictor.initialize_from_trained_model_folder(str(model_path), use_folds=tuple(selected_folds), checkpoint_name=checkpoint_name)
    parameters = getattr(predictor, 'list_of_parameters', None)
    if isinstance(parameters, (list, tuple)) and len(parameters) == 1:
        network = getattr(predictor.network, '_orig_mod', predictor.network)
        network.load_state_dict(parameters[0])
        predictor._autoflow_initialized_single_parameters = parameters[0]
    if persistent:
        _PREDICTOR_CACHE[key] = predictor
    return (predictor, False)
