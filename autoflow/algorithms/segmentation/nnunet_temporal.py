"""Phase-resolved nnUNet inference through one persistent grouped worker."""

import time
from pathlib import Path
import numpy as np
from ...config import DEFAULT_SKELETON_LABEL_MAP
from .channels import (
    _ensure_nnunet_mag_flow, _nnunet_spatial_affine, _nnunet_export_affine, _ordered_mapping_values,
    _parse_nnunet_label_map, _parse_nnunet_temporal_channel, _prepare_nnunet_inputs,
)
from .io import _sanitize_nnunet_artifact_token
from .models import (
    _NNUNET_4D_CHECKPOINT_DEFAULT, _NNUNET_4D_PIPELINE_DEFAULT,
    _load_nnunet_model_metadata, _resolve_nnunet_checkpoint, _resolve_nnunet_folds,
    _python_from_4d_pipeline_script,
    resolve_nnunet_4d_model_folder,
)
from .runtime import _emit_progress, resolve_auto_segmentation_device


def generate_nnunet_4d_auto_segmentation(
    mag,
    flow,
    resolution,
    origin,
    model_folder="",
    *,
    checkpoint_name="checkpoint_final.pth",
    folds="single",
    device="auto",
    gpu_memory_limit_gb=24,
    ram_memory_limit_gb=64,
    prediction_mode='all',
    auto_label_map="",
    case_id="autoflow_case",
    num_processes_preprocessing=0,
    num_processes_segmentation_export=None,
    artifact_prefix="",
    native_affine_ras=None,
    runner=None,
    progress_callback=None,
    grouped_preprocessing=None,
):
    """Run selected temporal samples through persistent grouped workers.

    The Dataset7020 checkpoint is still a regular nnUNet model; its temporal
    context is encoded in the channel names (``tm2_*`` through ``tp2_*``).
    AutoFlow shares case preprocessing, predicts every frame by default and
    stacks the predictions into ``XYZT``. Peak-PC-MRA mode retains full temporal
    context and reuses one predicted mask across the cycle. Explicit GPU lists
    distribute whole frames using a shared read-only native feature pool.
    Errors are reported directly without switching inference backends. ``folds``
    accepts ``single`` (``fold_all`` or the first available fold), ``all`` for
    an ensemble, or a comma-separated explicit list.
    """
    if runner is not None or grouped_preprocessing is False:
        raise ValueError("4D inference uses the grouped worker; subprocess runner selection is no longer supported")
    from .ram_budget import validate_memory_limits
    gpu_memory_limit_gb, ram_memory_limit_gb = validate_memory_limits(gpu_memory_limit_gb, ram_memory_limit_gb)
    from .prediction_policy import parse_prediction_mode
    prediction_mode = parse_prediction_mode(prediction_mode)
    t_total_start = time.perf_counter()
    total_stages = 5
    _emit_progress(
        progress_callback,
        stage="autoseg_start",
        message="Resolving 4D nnUNet model and input metadata...",
        current=0,
        total=total_stages,
        elapsed_sec=0.0,
    )
    pipeline_script = ""
    if str(model_folder or "").lower().endswith((".sh", ".bash")):
        pipeline_script = str(Path(model_folder).expanduser().resolve())
    inference_python = _python_from_4d_pipeline_script(pipeline_script) if pipeline_script else ""
    model_path = Path(resolve_nnunet_4d_model_folder(model_folder))
    from .devices import resolve_device_plan
    device_plan = resolve_device_plan(device)
    resolved_device = ('cpu' if device_plan[0]['device'] == 'cpu' else
                       'cuda:' + ','.join(item['device'].split(':')[1] for item in device_plan))
    mag, flow = _ensure_nnunet_mag_flow(mag, flow)
    mag_nnunet, flow_nnunet, resolution_nnunet = _prepare_nnunet_inputs(mag, flow, resolution)
    model_path, dataset_json = _load_nnunet_model_metadata(model_path)
    channel_names = _ordered_mapping_values(dataset_json.get("channel_names") or dataset_json.get("modality") or {})
    if not channel_names:
        raise ValueError(f"4D model folder does not define any channel names: {model_path}")
    if not any(_parse_nnunet_temporal_channel(name) for name in channel_names):
        raise ValueError(
            f"4D nnUNet model has no temporal channels: {model_path / 'dataset.json'}"
        )
    model_labels = dataset_json.get("labels", {})
    label_map = _parse_nnunet_label_map(auto_label_map, model_labels)
    merged_labels = {"LCarotid", "RCarotid", "LVenousOutflow", "RVenousOutflow"}
    if not label_map and len(model_labels) == 30 and merged_labels <= model_labels.keys():
        # Keep existing AutoFlow IDs for equivalent labels and give the changed
        # anatomy separate IDs so existing masks and rules remain readable.
        aliases = {"RCarotid": "RICA", "StraightSinus": "StrS",
                   "LPCA_P1P2": "LPCA", "RPCA_P1P2": "RPCA"}
        for name, source_id in model_labels.items():
            target_id = DEFAULT_SKELETON_LABEL_MAP[aliases.get(name, name)]
            if int(source_id) != target_id:
                label_map[int(source_id)] = target_id
    selected_folds = _resolve_nnunet_folds(model_path, folds)
    checkpoint_name = _resolve_nnunet_checkpoint(
        model_path,
        checkpoint_name,
        selected_folds,
        default_checkpoint=_NNUNET_4D_CHECKPOINT_DEFAULT,
    )
    affine = _nnunet_spatial_affine(resolution_nnunet, mag_nnunet.shape[:3])
    _emit_progress(
        progress_callback,
        stage="autoseg_model_ready",
        message=f"Resolved 4D nnUNet model: {model_path.name} | folds={','.join(selected_folds)} | device={resolved_device}",
        current=1,
        total=total_stages,
        elapsed_sec=time.perf_counter() - t_total_start,
        backend="nnUNet4D",
        device=str(resolved_device),
        checkpoint=str(checkpoint_name),
        folds=list(selected_folds),
        model_folder=str(model_path),
    )

    safe_case_id = _sanitize_nnunet_artifact_token(case_id, default="autoflow_case")
    grouped_script = pipeline_script
    if not grouped_script and _NNUNET_4D_PIPELINE_DEFAULT.is_file():
        grouped_script = str(_NNUNET_4D_PIPELINE_DEFAULT)
    from .shared_worker import run_shared_inference
    return run_shared_inference(
        mag_nnunet, flow_nnunet, resolution_nnunet, model_path, dataset_json,
        selected_folds, checkpoint_name, resolved_device, label_map, safe_case_id,
        affine, grouped_script, num_processes_segmentation_export, artifact_prefix,
        progress_callback, t_total_start, origin=origin, python_executable=inference_python,
        gpu_memory_limit_gb=gpu_memory_limit_gb, ram_memory_limit_gb=ram_memory_limit_gb,
        prediction_mode=prediction_mode, device_plan=device_plan,
        artifact_affine=_nnunet_export_affine(mag.shape[:3], native_affine_ras),
    )
