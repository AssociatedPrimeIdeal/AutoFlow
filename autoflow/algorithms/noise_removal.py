"""Independent static binary masks for PC-MRA display and plane measurements.

The local magnitude/velocity rule uses a physical Gaussian neighbourhood and
VENC-normalized speed. Acquired magnitude and velocity are never modified.
"""
import numpy as np


COHERENCE_RAMPS = {"medium": (0.55, 0.92), "strong": (0.70, 0.98)}


def pcmra_coherence_weight(mag, flow, *, strength="strong", backend="auto"):
    """Return a static XYZ display weight, leaving all input buffers intact."""
    from scipy.ndimage import gaussian_filter
    from ..task_control import check_cancelled, TaskCancelled
    if backend not in {"auto", "cpu", "cuda"}:
        raise ValueError("Coherence backend must be auto, cpu or cuda")
    strength = str(strength).strip().lower()
    if strength not in COHERENCE_RAMPS:
        raise ValueError("coherence strength must be medium or strong")
    velocity = np.asarray(flow)
    magnitude = np.asarray(mag)
    if velocity.ndim != 5 or velocity.shape[-1] != 3 or velocity.shape[3] < 1:
        raise ValueError("flow must have shape XYZT3 with at least one phase")
    if magnitude.ndim == 3:
        magnitude = magnitude[..., None]
    if magnitude.ndim != 4 or magnitude.shape[:3] != velocity.shape[:3] or magnitude.shape[3] not in (1, velocity.shape[3]):
        raise ValueError("mag must match flow spatial dimensions and have 1 or T frames")
    check_cancelled()
    score = None
    used_backend = "cpu"
    if backend == "cuda" or (backend == "auto" and velocity.size >= 262_144):
        try:
            from .flow_cuda import coherence_score_cuda
            score = coherence_score_cuda(magnitude, velocity)
            used_backend = "cuda"
        except TaskCancelled:
            raise
        except Exception:
            if backend == "cuda":
                raise
    if score is None:
        score = _coherence_score_cpu(magnitude, velocity)
    check_cancelled()
    score = gaussian_filter(score, sigma=0.6, mode="reflect")
    low, high = COHERENCE_RAMPS[strength]
    ramp = np.clip((score - low) / (high - low), 0, 1)
    weight = np.asarray(ramp * ramp * (3 - 2 * ramp), dtype=np.float32)
    return weight, {"coherence_enabled": True, "coherence_strength": strength,
                    "coherence_ramp": [low, high], "coherence_spatial_window_voxels": 3,
                    "coherence_temporal_window_phases": 3, "coherence_temporal_percentile": 90,
                    "coherence_smoothing_sigma_voxels": 0.6, "coherence_time_boundary": "cyclic",
                    "coherence_mean_display_weight": float(np.mean(weight)),
                    "coherence_backend": used_backend,
                    "coherence_scope": "pcmra_rendering_only"}


def _coherence_score_cpu(magnitude, velocity):
    from scipy.ndimage import uniform_filter
    from ..task_control import check_cancelled, report_progress
    # Sanitizing uses private arrays: readonly acquired arrays are valid inputs.
    v = np.nan_to_num(velocity, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32, copy=False)
    m = np.maximum(np.nan_to_num(magnitude, nan=0.0, posinf=0.0, neginf=0.0), 0).astype(np.float32, copy=False)
    modes = ("reflect", "reflect", "reflect", "wrap")
    denominator = uniform_filter(m * np.linalg.norm(v, axis=-1), size=(3, 3, 3, 3), mode=modes)
    numerator = np.zeros_like(denominator)
    for component in range(3):
        check_cancelled()
        moment = uniform_filter(m * v[..., component], size=(3, 3, 3, 3), mode=modes)
        numerator += moment * moment
        report_progress({"stage": "noise_coherence", "current": component + 1, "total": 3,
                         "message": "Calculating PC-MRA display coherence"})
    np.sqrt(numerator, out=numerator)
    score = np.divide(numerator, denominator, out=np.zeros_like(numerator), where=denominator > 1e-12)
    np.clip(score, 0, 1, out=score)
    check_cancelled()
    return np.percentile(score, 90, axis=3, overwrite_input=True).astype(np.float32)


def pcmra_display_frame(pcmra, phase=0, *, mask=None, weight=None):
    """Apply display filters to a private XYZ frame, never to stored PC-MRA."""
    source = np.asarray(pcmra)
    if source.ndim not in (3, 4):
        raise ValueError("PC-MRA must have shape XYZ or XYZT")
    tidx = min(max(0, int(phase)), source.shape[3] - 1) if source.ndim == 4 else 0
    values = np.array(source[..., tidx] if source.ndim == 4 else source, dtype=np.float32, copy=True)
    for field, binary in ((mask, True), (weight, False)):
        if field is None:
            continue
        region = np.asarray(field)
        if region.ndim == 4:
            region = region[..., min(tidx, region.shape[3] - 1)]
        if region.shape != values.shape:
            raise ValueError("PC-MRA display mask/weight must match the acquired spatial grid")
        if binary:
            values = np.where(region, values, 0.0)
        else:
            values *= np.clip(np.nan_to_num(region, nan=0.0, posinf=0.0, neginf=0.0), 0, 1)
    return values


def noise_mask_arguments(config):
    return {key: value for key, value in config.to_dict().items() if key not in {"enabled", "coherence_strength"}}


def pcmra_render_mask(mag, flow, venc, *, method="magnitude_temporal",
                      magnitude_fraction=0.05, velocity_std_max=0.80,
                      local_magnitude_ratio=0.75, local_sigma_mm=2.0,
                      velocity_gate_enabled=True, velocity_percentile=90.0,
                      velocity_threshold=0.1, spacing=None):
    from ..case_types import NoiseRemovalConfig
    from ..task_control import check_cancelled
    cfg = NoiseRemovalConfig(method=method, magnitude_fraction=magnitude_fraction,
        velocity_std_max=velocity_std_max, local_magnitude_ratio=local_magnitude_ratio,
        local_sigma_mm=local_sigma_mm, velocity_gate_enabled=velocity_gate_enabled,
        velocity_percentile=velocity_percentile, velocity_threshold=velocity_threshold)
    velocity = np.asarray(flow)
    magnitude = np.asarray(mag)
    if velocity.ndim != 5 or velocity.shape[-1] != 3 or velocity.shape[3] < 1:
        raise ValueError("flow must have shape XYZT3 with at least one phase")
    if magnitude.ndim == 3:
        magnitude = magnitude[..., None]
    if magnitude.ndim != 4 or magnitude.shape[:3] != velocity.shape[:3] or magnitude.shape[3] not in (1, velocity.shape[3]):
        raise ValueError("mag must match flow spatial dimensions and have 1 or T frames")
    check_cancelled()
    finite_m = np.all(np.isfinite(magnitude), axis=3)
    mean_m = np.mean(np.nan_to_num(magnitude, nan=0.0, posinf=0.0, neginf=0.0), axis=3, dtype=np.float64)
    positive = mean_m[finite_m & (mean_m > 0)]
    magnitude_max = float(np.max(positive)) if positive.size else 0.0
    threshold = cfg.magnitude_fraction * magnitude_max
    finite_v = np.all(np.isfinite(velocity), axis=(3, 4))
    mask = finite_m & finite_v & (mean_m > threshold)
    report = {"enabled": True, "parameters": cfg.to_dict(), "magnitude_threshold": threshold,
              "magnitude_threshold_mode": "fraction_of_max" if positive.size else "no_positive_signal",
              "magnitude_reference_max": magnitude_max, "magnitude_statistic": "temporal_mean",
              "temporal_screening_applied": False, "temporal_std_threshold": None,
              "temporal_std_reference_max": None, "temporal_std_statistic": "speed",
              "scope": "pcmra_rendering_only", "static_3D": True}
    if cfg.method == "magnitude_local_velocity":
        mask, local_report = _local_velocity_mask(mean_m, mask, velocity, magnitude_max, spacing, venc, cfg)
        report.update(local_report)
    elif velocity.shape[3] >= 2 and cfg.velocity_std_max > 0:
        speed = np.hypot(velocity[..., 0], velocity[..., 1], dtype=np.float64)
        np.hypot(speed, velocity[..., 2], out=speed)
        np.nan_to_num(speed, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
        speed -= speed[..., :1].copy()
        temporal_sd = np.std(speed, axis=3)
        temporal_max = float(np.max(temporal_sd[finite_v])) if np.any(finite_v) else 0.0
        temporal_threshold = cfg.velocity_std_max * temporal_max
        mask &= temporal_sd <= temporal_threshold
        report.update(temporal_screening_applied=True, temporal_std_threshold=temporal_threshold,
                      temporal_std_reference_max=temporal_max)
    check_cancelled()
    report["retained_fraction"] = float(np.mean(mask)) if mask.size else 0.0
    return mask, report


def _local_velocity_mask(mean_m, global_keep, velocity, reference, spacing, venc, config):
    from scipy.ndimage import gaussian_filter
    from ..task_control import check_cancelled
    spacing = np.asarray(spacing, dtype=float).reshape(-1) if spacing is not None else np.empty(0)
    venc = np.asarray(venc, dtype=float).reshape(-1) if venc is not None else np.empty(0)
    if venc.size == 1:
        venc = np.repeat(venc, 3)
    if spacing.size != 3 or np.any(~np.isfinite(spacing)) or np.any(spacing <= 0):
        raise ValueError("magnitude_local_velocity requires three positive finite voxel spacings in mm")
    if venc.size != 3 or np.any(~np.isfinite(venc)) or np.any(venc <= 0):
        raise ValueError("magnitude_local_velocity requires a positive finite scalar or three-component VENC")
    field = np.maximum(mean_m, 0) / reference if reference > 0 else np.zeros_like(mean_m)
    local = gaussian_filter(field, config.local_sigma_mm / spacing, mode="reflect")
    extra = field <= config.local_magnitude_ratio * local
    if config.velocity_gate_enabled:
        check_cancelled()
        # Avoid materializing another XYZT3 float64 velocity volume.
        speed = np.hypot(np.divide(velocity[..., 0], venc[0], dtype=np.float64),
                         np.divide(velocity[..., 1], venc[1], dtype=np.float64))
        np.hypot(speed, np.divide(velocity[..., 2], venc[2], dtype=np.float64), out=speed)
        np.nan_to_num(speed, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
        gate = np.percentile(speed, config.velocity_percentile, axis=3, overwrite_input=True)
        extra &= gate > config.velocity_threshold
    mask = global_keep & ~extra
    return mask, {"local_screening_applied": True, "local_sigma_mm": config.local_sigma_mm,
                  "local_magnitude_ratio": config.local_magnitude_ratio,
                  "gaussian_boundary_mode": "reflect", "spacing_mm": spacing.tolist(),
                  "venc_cm_s": venc.tolist(), "velocity_gate_enabled": bool(config.velocity_gate_enabled),
                  "velocity_percentile": config.velocity_percentile, "velocity_threshold": config.velocity_threshold,
                  "velocity_statistic": "VENC-normalized speed norm",
                  "additional_excluded_voxels": int(np.count_nonzero(global_keep & extra)),
                  "velocity_sign_used": False, "segmentation_used": False}


def measurement_noise_parameters(config):
    """Disabled drafts do not invalidate quantitative results."""
    if not config.enabled:
        return None
    if config.method == "magnitude_temporal":
        return (config.method, float(config.magnitude_fraction), float(config.velocity_std_max))
    return (config.method, float(config.magnitude_fraction), float(config.local_magnitude_ratio),
            float(config.local_sigma_mm), bool(config.velocity_gate_enabled),
            float(config.velocity_percentile) if config.velocity_gate_enabled else None,
            float(config.velocity_threshold) if config.velocity_gate_enabled else None)


def measurement_noise_signature(magnitude, velocity, config, *, spacing=None, venc=None):
    parameters = measurement_noise_parameters(config)
    if parameters is None:
        return None
    grid = (tuple(np.asarray(spacing).reshape(-1)), tuple(np.asarray(venc).reshape(-1))) if config.method == "magnitude_local_velocity" else None
    return (id(magnitude), id(velocity), tuple(np.shape(magnitude)), tuple(np.shape(velocity)), parameters, grid)


def build_measurement_noise_mask(magnitude, velocity, venc, config, *, spacing=None):
    """Build an independent quantitative keep mask on the acquired grid."""
    if not config.enabled:
        return None, {"enabled": False, "parameters": config.to_dict(), "scope": "plane_flow_velocity"}
    if magnitude is None or velocity is None:
        raise ValueError("Measurement noise screening requires magnitude and velocity")
    mask, report = pcmra_render_mask(magnitude, velocity, venc, spacing=spacing, **noise_mask_arguments(config))
    report.update(enabled=True, parameters=config.to_dict(), scope="plane_flow_velocity")
    return mask, report


def ensure_measurement_noise_mask(workspace, *, force=False):
    """Refresh only the quantitative cache, never PC-MRA rendering state."""
    config = workspace.measurement_noise_params
    signature = measurement_noise_signature(workspace.mag_raw, workspace.flow_raw, config,
        spacing=workspace.resolution, venc=workspace.venc)
    if not force and signature is not None and getattr(workspace, "_measurement_noise_signature", None) == signature and workspace.measurement_noise_mask is not None:
        return workspace.measurement_noise_mask
    mask, report = build_measurement_noise_mask(workspace.mag_raw, workspace.flow_raw, workspace.venc, config,
        spacing=workspace.resolution)
    workspace.measurement_noise_mask = mask
    workspace.measurement_noise_result = report
    workspace._measurement_noise_signature = signature
    return mask


def applied_measurement_noise_parameters(report):
    """Missing legacy provenance means unscreened; retired rules cannot match a current rule."""
    from ..case_types import MeasurementNoiseConfig
    if not report or not report.get("enabled", False):
        return None
    payload = report.get("parameters", {})
    if payload.get("method") not in {"magnitude_temporal", "magnitude_local_velocity"}:
        return ("retired_noise_method", payload.get("method"))
    return measurement_noise_parameters(MeasurementNoiseConfig.from_dict(payload))
