from .plane_rules import smoothing_options
from .case_types import normalize_dicom_backend, NoiseRemovalConfig
from .plane_rules import default_label_plane_rules, load_plane_rules_file, normalize_label_plane_rules
import copy
import json
import math
from pathlib import Path
from typing import Any, Dict, Optional

from .core.models import (
    DEFAULT_LOOP_PATH_EXCLUDED_LABELS,
    DEFAULT_LOOP_PATH_FLOW_THRESHOLD,
    DerivedMetricsParams,
    LabelParams,
    LoaderParams,
    PlaneGenerationParams,
    PwvParams,
    SegmentationState,
    SkeletonParams,
    StreamlineParams,
    Workspace,
)

BACKGROUND_COLOR = "#1d2025"
CONTEXT_COLOR = "#8eb6c7"
METRIC_CMAPS = {
    "wss_surface_live": "turbo",
    "tke_volume": "plasma",
    "pressure_gradient_volume": "viridis",
    "relative_pressure_volume": "RdBu_r",
    "streamlines_live": "jet",
}
METRIC_OPACITIES = {
    "wss_surface_live": 1.0,
    "tke_volume": 1.0,
    "pressure_gradient_volume": 1.0,
    "relative_pressure_volume": 1.0,
    "streamlines_live": 1.0,
}


DEFAULT_FOREGROUND_COLORS = {"dark": "#17212b", "light": "#edf2f7"}
DEFAULT_QUANTITATIVE_SURFACE_STYLE = {
    "lighting": False,
    "nan_color": CONTEXT_COLOR,
    "nan_opacity": 0.0,
    "interpolate_before_map": True,
}
DEFAULT_ANATOMICAL_SURFACE_STYLE = {
    "smooth_shading": True, "lighting": True,
    "ambient": 0.30, "diffuse": 0.70,
    "specular": 0.045, "specular_power": 25.0,
}
DEFAULT_METRIC_VOLUME_OPACITY_POINTS = (
    (0.0, 0.0), (0.05, 0.0), (0.2, 0.015),
    (0.45, 0.08), (0.7, 0.25), (1.0, 0.65),
)

METRIC_CMAPS.update({
    "vorticity_magnitude_volume": "turbo",
    "q_criterion_volume": "RdBu_r",
    "swirling_strength_volume": "turbo",
})
METRIC_OPACITIES.update({key: 1.0 for key in METRIC_CMAPS if key not in METRIC_OPACITIES})
METRIC_DATA_KEYS = {
    "wss_surface_live": "wss", "tke_volume": "tke",
    "pressure_gradient_volume": "pressure_gradient",
    "relative_pressure_volume": "relative_pressure", "streamlines_live": "streamlines",
    "vorticity_magnitude_volume": "vorticity_magnitude",
    "q_criterion_volume": "q_criterion", "swirling_strength_volume": "swirling_strength",
}
DEFAULT_METRIC_RENDER_STYLES = {
    name: {"cmap": METRIC_CMAPS[key], "opacity": METRIC_OPACITIES[key]}
    for key, name in METRIC_DATA_KEYS.items()
}
DEFAULT_METRIC_RENDER_STYLES["streamlines"]["line_width"] = 1.0
for _metric_name, _style in DEFAULT_METRIC_RENDER_STYLES.items():
    _style["color_gamma"] = (1.0 if _metric_name == "streamlines" else
        .55 if _metric_name in {"tke", "pressure_gradient"} else
        .65 if _metric_name in {"relative_pressure", "q_criterion"} else .8)
DEFAULT_METRIC_RENDER_STYLES["tke"]["mode"] = "surface"
DEFAULT_METRIC_RENDER_STYLES["tke"]["volume"] = {
    "opacity_points": [list(point) for point in DEFAULT_METRIC_VOLUME_OPACITY_POINTS],
    "shade": False, "blending": "composite", "interpolation": "linear",
    "opacity_unit_distance_scale": 1.0,
}
for _metric_name in ("vorticity_magnitude", "q_criterion", "swirling_strength"):
    DEFAULT_METRIC_RENDER_STYLES[_metric_name].update(clim=None, show_scalar_bar=True)
DEFAULT_RENDER_STYLE_CFG = {
    "anti_aliasing": "auto",
    "metric_surface": {"smoothing_sigma": .7, "surface_smoothing_iterations": 60, "surface_taubin_iterations": 80,
                       "max_projection_distance_voxels": 2.5, "scalar_smoothing_iterations": 5},
    "context": {"color": CONTEXT_COLOR, "opacity": 0.27},
    "text": dict(DEFAULT_FOREGROUND_COLORS),
    "surfaces": {
        "anatomical": dict(DEFAULT_ANATOMICAL_SURFACE_STYLE),
        "quantitative": dict(DEFAULT_QUANTITATIVE_SURFACE_STYLE),
    },
    "metrics": copy.deepcopy(DEFAULT_METRIC_RENDER_STYLES),
}

DEFAULT_WSS_BAR_CFG = {
    "position_x": 0.75,
    "position_y": 0.2,
    "height": 0.22,
    "width": 0.05,
    "title_font_size": 40,
    "label_font_size": 32,
}

DEFAULT_TKE_BAR_CFG = {
    "position_x": 0.75,
    "position_y": 0.2,
    "height": 0.22,
    "width": 0.05,
    "title_font_size": 40,
    "label_font_size": 32,
}

DEFAULT_STREAMLINE_BAR_CFG = {
    "position_x": 0.75,
    "position_y": 0.2,
    "height": 0.22,
    "width": 0.05,
    "title_font_size": 40,
    "label_font_size": 32,
}

DEFAULT_PRESSURE_GRADIENT_BAR_CFG = {
    "position_x": 0.75,
    "position_y": 0.2,
    "height": 0.22,
    "width": 0.05,
    "title_font_size": 40,
    "label_font_size": 32,
}

DEFAULT_RELATIVE_PRESSURE_BAR_CFG = {
    "position_x": 0.75,
    "position_y": 0.2,
    "height": 0.22,
    "width": 0.05,
    "title_font_size": 40,
    "label_font_size": 32,
}

DEFAULT_SHARED_COLORBAR_CFG = {
    "show": True,
    "bar_cfg": {
        "position_x": 0.47,
        "position_y": 0.045,
        "height": 0.12,
        "width": 0.48,
        "title_font_size": 14,
        "label_font_size": 12,
    },
}

# Common scalar-bar appearance; the JSON shared layout uses the same base.
DEFAULT_SCALAR_BAR_STYLE = {
    "vertical": False,
    **copy.deepcopy(DEFAULT_SHARED_COLORBAR_CFG["bar_cfg"]),
    "n_labels": 2, "fmt": "%.0f", "font_family": "arial",
    "bold": False, "italic": False, "shadow": False,
}

DEFAULT_SHARED_COLORBAR_CFG["bar_cfg"].update(DEFAULT_SCALAR_BAR_STYLE)

DEFAULT_PLANE_LABEL_CFG = {
    "prefix": "planeidx=",
    "font_size": 28,
    "text_color": "black",
    "shape_color": "yellow",
    "shape_opacity": 0.85,
}

DEFAULT_PLANE_RENDER_CFG = {
    "plane_size_mm": 24.0,
    "outline_style": "ring",
    "material": "glass",
    "fit_lumen": False,
    "show_inner_contour": False,
    "inner_content": "material",
    "selected_only": False,
    "default": {
        "plane_color": "yellow",
        "plane_opacity": 0.75,
    },
    "groups": {"single_label": {"plane_color": "#75acb2", "plane_opacity": 0.75}},
}

DEFAULT_PLANE_VIDEO_CFG = {
    "show_skeleton": True,
    "skeleton_point_size": 10.0,
    "label": copy.deepcopy(DEFAULT_PLANE_LABEL_CFG),
    "default": {
        "skeleton_color": "",
        "plane_size": None,
        "plane_color": "yellow",
        "plane_opacity": 0.75,
    },
    "groups": {},
}

DEFAULT_SKELETON_LABEL_MAP = {
    "background": 0,
    "AAO": 1,
    "ARCH": 3,
    "DAO": 4,
    "RBCT": 5,
    "CCA": 6,
    "LBCT": 7,
    "MPA": 2,
    "RPA": 8,
    "LPA": 9,
    "HA": 10,
    "SMA": 11,
    "LRA": 12,
    "RRA": 13,
    "PV": 14,
    "SMV": 15,
    "SV": 16,
    "LICA": 17,
    "LVA": 18,
    "RVA": 19,
    "RICA": 20,
    "BA": 21,
    "LTS": 22,
    "SSS": 23,
    "RTS": 24,
    "StrS": 25,
    "LPCA": 26,
    "RPCA": 27,
    "LMCA": 28,
    "RMCA": 29,
    "ACA": 30,
    "LIJV": 31,
    "RIJV": 32,
    "BCT": 33,
    "LCarotid": 34,
    "LSA": 35,
    "LVenousOutflow": 36,
    "RVenousOutflow": 37,
}

DEFAULT_SPECIAL_CONTACT_LABELS = ["BCT", "LCarotid", "LSA", "HA", "SMA", "LRA", "RRA"]

DEFAULT_SKELETON_LABEL_GROUPS = {
    "single_label": {"labels": [], "path_color": "#6bb5cb", "plane_color": "#75acb2"},
    "aorta_systemic_branches": {
        "labels": ["AAO", "ARCH", "DAO", "RBCT", "CCA", "LBCT", "BCT", "LCarotid", "LSA", "HA", "SMA", "LRA", "RRA"],
        "browser_color": "#c92a2a",
        "skeleton_color": "#c92a2a",
        "graph_color": "#e03131",
        "path_color": "#f76707",
        "plane_color": "#ffd43b",
        "preprocess": {"gaussian_enabled": False, "gaussian_sigma": 0.5, "dilation_iters": 0, "erosion_iters": 0, "opening_iters": 0, "closing_iters": 0},
    },
    "pulmonary_arteries": {
        "labels": ["MPA", "RPA", "LPA"],
        "browser_color": "#1971c2",
        "skeleton_color": "#1971c2",
        "graph_color": "#1c7ed6",
        "path_color": "#4dabf7",
        "plane_color": "#a5d8ff",
        "preprocess": {},
    },
    "portal_splenic_venous": {
        "labels": ["PV", "SMV", "SV"],
        "browser_color": "#2b8a3e",
        "skeleton_color": "#2b8a3e",
        "graph_color": "#37b24d",
        "path_color": "#69db7c",
        "plane_color": "#b2f2bb",
        "preprocess": {},
    },
    "intracranial_anterior_arteries": {
        "labels": ["LICA", "LCarotid", "RICA", "LMCA", "RMCA", "ACA"],
        "merge_contacts": {"vertebrobasilar_arteries": [
            ["LICA", "LPCA"], ["LCarotid", "LPCA"], ["RICA", "RPCA"],
            ["LMCA", "LPCA"], ["RMCA", "RPCA"],
        ]},
        "browser_color": "#862e9c",
        "skeleton_color": "#862e9c",
        "graph_color": "#9c36b5",
        "path_color": "#be4bdb",
        "plane_color": "#e599f7",
        "preprocess": {},
    },
    "vertebrobasilar_arteries": {
        "labels": ["LVA", "RVA", "BA", "LPCA", "RPCA"],
        "browser_color": "#5f3dc4",
        "skeleton_color": "#5f3dc4",
        "graph_color": "#7048e8",
        "path_color": "#9775fa",
        "plane_color": "#d0bfff",
        "preprocess": {},
    },
    "intracranial_veins": {
        "labels": ["StrS", "RTS", "SSS", "LTS", "LVenousOutflow", "RVenousOutflow"],
        "browser_color": "#0b7285",
        "skeleton_color": "#0b7285",
        "graph_color": "#1098ad",
        "path_color": "#3bc9db",
        "plane_color": "#99e9f2",
        "preprocess": {},
    },
    "jugular_veins": {
        "labels": ["LIJV", "RIJV"],
        "browser_color": "#495057",
        "skeleton_color": "#495057",
        "graph_color": "#868e96",
        "path_color": "#adb5bd",
        "plane_color": "#dee2e6",
        "preprocess": {},
    },
}

DEFAULT_CONFIG_BUNDLE: Dict[str, Dict[str, Any]] = {
    "batch": {
        "output_dir": "./results",
        "skip_derived": False,
        "skip_wss": False,
        "skip_tke": False,
        "skip_pressure_gradient": False,
        "skip_plane_metrics": False,
        "use_multithread": True,
        "plane_metric_worker_limit": 0,
        "reuse_planes": "",
    },
    "ui": {"theme": "dark", "background_color": BACKGROUND_COLOR},
    "render_style": {key: copy.deepcopy(value) for key, value in DEFAULT_RENDER_STYLE_CFG.items()
                     if key != "metrics"},
    "loader": {
        "background_phase_correction": {
            "enabled": False,
            "method": "wrls_arto",
            "corr_fit_order": 3,
            "threshold": 0.2,
            "wrls_lambda": 5.0,
            "wrls_magnitude_threshold": 0.04,
            "wrls_mid_fov_fraction": 0.5,
            "wrls_mid_slice_fraction": 0.65,
            "wrls_arto_iterations": 4,
            "wrls_tau": 3.0,
            "wrls_delta": 2.0,
            "wrls_central_probability": 0.5,
            "wrls_fista_iterations": 5000,
            "wrls_gmm_iterations": 1000,
            "dual_venc_ratio1": 0.0,
            "dual_venc_ratio2": 0.0,
            "force_recompute": False,
            "write_cache": True,
        },
        "dicom_backend": "dicom2h5",
        "dicom_h5_dir": "",
        "ignore_embedded_segmentation": False,
    },
    "noise_removal": {"enabled": True, "method": "magnitude_temporal", "magnitude_fraction": 0.05, "velocity_std_max": 0.80,
                      "coherence_strength": "strong",
                      "local_magnitude_ratio": 0.75, "local_sigma_mm": 2.0, "velocity_gate_enabled": True,
                      "velocity_percentile": 90.0, "velocity_threshold": 0.1},
    "measurement_noise": {"enabled": True, "method": "magnitude_local_velocity", "magnitude_fraction": 0.025,
                          "velocity_std_max": 0.80, "local_magnitude_ratio": 0.75, "local_sigma_mm": 2.0,
                          "velocity_gate_enabled": True, "velocity_percentile": 90.0, "velocity_threshold": 0.1},
    "phase_unwrapping": {
        "dv_target": "hv",
        "mask_source": "auto",
        "device": "auto",
        "tfc": True,
        "lap4d_ts": 2.0,
        "nprs_upsampling_factor": 2,
        "nprs_pi_unwrap": True,
        "nprs_auto_crop": True,
        "backend_params": {},
        "write_output": True,
    },
    "skeleton": {
        "geometry_spacing_mm": 1.0,
        "posterior_split_pca": False,
        "remove_small_cc": True,
        "special_merge_radius_mm": 1.5,
        "special_contact_labels": list(DEFAULT_SPECIAL_CONTACT_LABELS),
        "min_cc_volume_mm3": 200.0,
        "cc_filter_mode": "absolute",
        "cc_rel_min_ratio": 0.10,
        "min_edge_points": 10,
        "graph_connectivity": 26,
        "cycle_flow_threshold": 0.25,
        "cycle_preserve_connectivity": True,
        "loop_path_cleanup_enabled": True,
        "loop_path_excluded_labels": list(DEFAULT_LOOP_PATH_EXCLUDED_LABELS),
        "loop_path_flow_threshold": DEFAULT_LOOP_PATH_FLOW_THRESHOLD,
        "loop_path_preserve_label_contacts": False,
        "junction_cluster_enabled": True,
        "junction_cluster_max_extent_voxels": 0.0,
        "junction_cluster_min_cycle_rank": 2,
        "do_closing": False,
        "do_opening": False,
        "gaussian_sigma": 0.5,
        "gaussian_enabled": False,
        "dilation_iters": 0,
        "erosion_iters": 0,
        "opening_iters": 0,
        "closing_iters": 0,
    },
    "labels": {
        "single_label_group_name": "single_label",
        "single_label_browser_color": "#8eb6c7",
        "default_group_browser_color": "#1c7ed6",
        "label_map": dict(DEFAULT_SKELETON_LABEL_MAP),
        "label_groups": copy.deepcopy(DEFAULT_SKELETON_LABEL_GROUPS),
    },
    "planes": {
        "positions_file": "",
        "import_mode": "world",
        "plane_mode": "by_label",
        "label_rules": default_label_plane_rules(),
        "label_rules_file": "",
        "plane_count": 3,
        "cross_section_distance": 5.0,
        "start_distance": 0.0,
        "end_distance": 0.0,
        "anchor": "center",
        "anchor_offset_mm": 5.0,
        "direction": "both",
        "spacing_mode": "fraction",
        "spacing_ratio": 0.25,
        "segmentation_filter": True,
        "fov_boundary_filter": True,
        "fov_boundary_max_fraction": 0.25,
        'smoothing_method': 'radius_adaptive',
        'smoothing_radius_factor': 2.0,
        'smoothing_max_displacement_ratio': 0.15,
        'smoothing_sample_step_mm': 0.5,
        'smoothing_radius_sigma_mm': 3.0,
        'smoothing_backend': 'auto',
        "smoothing_window": 15,
        "smoothing_polyorder": 2,
        "inter_time": 10,
        "render": copy.deepcopy(DEFAULT_PLANE_RENDER_CFG),
    },
    "streamlines": {
        "integration_backend": "auto",
        "seed_ratio": 0.1,
        "max_steps": 200,
        "min_seeds": 50,
        "terminal_speed": 0.01,
        "rng_seed": 0,
        "tube_radius": 0.05,
        "seed_region": "segmentation",
        "seed_distribution": "uniform",
        "seed_mode": "ratio",
        "seed_count": 1000,
        "grid_spacing_mm": 0.0,
        "integration_step_mm": None,
        "display_style": "voxel_tubes",
        "tube_diameter_voxels": .10,
        "display_min_speed_cm_s": 0.0,
        "render": {
            **copy.deepcopy(DEFAULT_METRIC_RENDER_STYLES["streamlines"]),
            "clim": None,
            "show_scalar_bar": True,
        },
    },
    "pathlines": {
        "seed_ratio": 0.2,
        "max_steps": 200,
        "min_seeds": 50,
        "seed_mode": "fixed",
        "seed_count": 250,
        "terminal_speed": 0.01,
        "rng_seed": 0,
        "tube_radius": 0.25,
        "color": "deepskyblue",
        "color_mode": "uniform",
        "temporal_cache_mb": 512.0,
        "seed_region": "segmentation",
        "seed_distribution": "uniform",
        "grid_spacing_mm": .8,
        "integration_step_mm": None,
        "display_style": "trails",
        "display_min_speed_cm_s": 0.0,
        "trail_duration_ms": 100.0,
        "trail_length_mm": 0.0,
        "visible_seed_fraction": .10,
    },
    "derived": {
    },
    "fluid": {
        "rho": 1060.0,
        "viscosity": 4.0,
    },
    "wss": {
        "smoothing_iteration": 200,
        "inward_distance": "auto",
        "parabolic_fitting": True,
        "no_slip_condition": True,
        "render": {
            **copy.deepcopy(DEFAULT_METRIC_RENDER_STYLES["wss"]),
            "clim": [0.0, 10.0],
            "show_scalar_bar": True,
        },
    },
    "tke": {
        "render": {
            **copy.deepcopy(DEFAULT_METRIC_RENDER_STYLES["tke"]),
            "clim": [0.0, 100.0],
            "show_scalar_bar": True,
        },
    },
    "pressure_gradient": {
        "method": "ppe",
        "smoothing_sigma": 0.0,
        "support_erosion_iters": 0,
        "use_convective_acceleration": True,
        "render": {
            **copy.deepcopy(DEFAULT_METRIC_RENDER_STYLES["pressure_gradient"]),
            "relative_pressure": dict(DEFAULT_METRIC_RENDER_STYLES["relative_pressure"],
                                      clim=None, show_scalar_bar=True),
            "clim": None,
            "show_scalar_bar": True,
        },
    },
    "vortex": {
        "smoothing_sigma": 0.0,
        "support_erosion_iters": 1,
        "render": {name: copy.deepcopy(DEFAULT_METRIC_RENDER_STYLES[name])
                   for name in ("vorticity_magnitude", "q_criterion", "swirling_strength")},
    },
    "pwv": {
        "enabled": False,
        "groups": [],
        "plane_interval_mm": 10.0,
        "start_distance": 0.0,
        "end_distance": 0.0,
        "smoothing_window": 15,
        "smoothing_polyorder": 2,
        "inter_time": 10,
        "waveform_key": "flowrate_mL_s",
        "transit_time_method": "foot_to_foot",
        "foot_method": "tangent",
        "foot_savgol_window": 5,
        "foot_savgol_polyorder": 2,
        "foot_threshold_percent": 10.0,
        "xcorr_window": "full",
        "xcorr_interp_factor": 10,
        "allow_cycle_wrap": True,
        "minimum_valid_planes": 2,
        "scene_visible": True,
        "scene_color": "#ffd43b",
        "plot_color": "#2b8a3e",
        "fit_color": "#f08c00",
        "plot_dpi": 160,
    },
    "segmentation": {
        "visible": True,
        "opacity": 0.35,
        "active_label": 1,
        "editing_enabled": False,
        "tool": "brush",
        "brush_radius": 3,
        "edit_all_timepoints": True,
        "transient_island_mode": "3d",
        "transient_island_max_volume_mm3": 200.0,
        "cleanup_4d_components": False,
        "cleanup_4d_mode": "absolute",
        "cleanup_4d_min_volume_mm3": 200.0,
        "mode": "input",
        "input_source": "original",
        "import_path": "",
        "threshold_scalar": "pcmra",
        "threshold_value": {
            "mode": "manual",
            "min_percent": 10.0,
            "max_percent": 100.0,
        },
        "threshold_keep_largest_cc": False,
        "threshold_min_component_volume_mm3": 200.0,
        "threshold_closing": True,
        "threshold_opening": False,
        "auto_backend": "nnUNet4D",
        "auto_model": "auto",
        "auto_checkpoint": "auto",
        "auto_folds": "single",
        "auto_device": "auto",
        "auto_prediction_mode": "all",
        "auto_gpu_memory_limit_gb": 24.0,
        "auto_ram_memory_limit_gb": 64.0,
        "auto_label_map": "",
    },
    "colorbar": copy.deepcopy(DEFAULT_SHARED_COLORBAR_CFG),
    "video_exporting": {
        "fps": 12,
        "plane_rotation_frames": 180,
        "make_plane_video": False,
        "make_wss_video": False,
        "make_pressure_gradient_video": False,
        "make_streamlines_video": False,
        "make_tke_video": False,
        "camera_view": "right",
        "camera_distance_scale": 1.5,
        "rotate_dynamic_video": True,
        "dynamic_rotation_frames": 180,
        "dynamic_rotation_elevation_deg": 10.0,
        "dynamic_time_repeat": 3,
        "add_plane_idx": True,
        "add_path_idx": False,
        "window_size": [1600, 1200],
        "plane_video": copy.deepcopy(DEFAULT_PLANE_VIDEO_CFG),
    },
}

CONFIG_MODULES = tuple(DEFAULT_CONFIG_BUNDLE.keys())


def default_config_dir() -> Path:
    from .runtime_paths import portable_root

    root = portable_root()
    if root is not None:
        return root / "configs"
    return Path(__file__).resolve().parents[1] / "configs"


def resolve_config_dir(config_dir: Optional[str] = None, *, require_exists: bool = False) -> Path:
    if config_dir:
        path = Path(config_dir).expanduser()
        if not path.is_absolute():
            path = Path.cwd() / path
        path = path.resolve()
        if require_exists and not path.exists():
            raise FileNotFoundError(f"config directory not found: {path}")
        return path
    return default_config_dir()


def _deep_merge(base: Any, override: Any) -> Any:
    if isinstance(base, dict) and isinstance(override, dict):
        merged = copy.deepcopy(base)
        for key, value in override.items():
            merged[key] = _deep_merge(merged[key], value) if key in merged else copy.deepcopy(value)
        return merged
    return copy.deepcopy(override)


def normalize_render_style_cfg(payload):
    """Fill style defaults and reject malformed display parameters early."""
    if not isinstance(payload, dict):
        raise ValueError("render_style must be an object")
    cfg = _deep_merge(DEFAULT_RENDER_STYLE_CFG, payload)
    def number(value, name, lower=0.0, upper=None):
        if isinstance(value, bool):
            raise ValueError(f"{name} must be a finite number")
        try:
            value = float(value)
        except (ValueError, TypeError) as error:
            raise ValueError(f"{name} must be a finite number") from error
        if not math.isfinite(value) or value < lower or (upper is not None and value > upper):
            raise ValueError(f"{name} is outside its permitted range")
        return value
    def boolean(value, name):
        if not isinstance(value, bool):
            raise ValueError(f"{name} must be a boolean")
        return value
    def color(value, name):
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{name} must be a colour string")
        return value
    if cfg["anti_aliasing"] not in {"auto", "none", "ssaa", "fxaa", "msaa"}:
        raise ValueError("render_style.anti_aliasing must be auto/none/ssaa/fxaa/msaa")
    for name in ("context", "text", "surfaces", "metrics"):
        if not isinstance(cfg[name], dict):
            raise ValueError(f"render_style.{name} must be an object")
    cfg["context"]["color"] = color(cfg["context"]["color"], "context.color")
    cfg["context"]["opacity"] = number(cfg["context"]["opacity"], "context.opacity", upper=1.0)
    if not isinstance(cfg["metric_surface"], dict):
        raise ValueError("render_style.metric_surface must be an object")
    for name, value in cfg["metric_surface"].items():
        if name not in DEFAULT_RENDER_STYLE_CFG["metric_surface"]:
            raise ValueError(f"unsupported metric_surface field: {name}")
        value = number(value, f"metric_surface.{name}")
        if name.endswith("iterations"):
            if value != int(value):
                raise ValueError(f"metric_surface.{name} must be an integer")
            value = int(value)
        cfg["metric_surface"][name] = value
    for name in ("dark", "light"):
        cfg["text"][name] = color(cfg["text"][name], f"text.{name}")
    allowed = {"anatomical": set(DEFAULT_ANATOMICAL_SURFACE_STYLE),
               "quantitative": set(DEFAULT_QUANTITATIVE_SURFACE_STYLE)}
    for group, keys in allowed.items():
        surface = cfg["surfaces"][group]
        if not isinstance(surface, dict) or set(surface) - keys:
            raise ValueError(f"unsupported render_style.surfaces.{group} fields")
        for name, value in surface.items():
            path = f"surfaces.{group}.{name}"
            if name in {"lighting", "smooth_shading", "interpolate_before_map"}:
                surface[name] = boolean(value, path)
            elif name == "nan_color":
                surface[name] = color(value, path)
            else:
                surface[name] = number(value, path, upper=None if name == "specular_power" else 1.0)
    for name, layer in cfg["metrics"].items():
        if name not in DEFAULT_METRIC_RENDER_STYLES or not isinstance(layer, dict):
            raise ValueError(f"unsupported metric render style: {name}")
        layer["cmap"] = color(layer["cmap"], f"{name}.cmap")
        layer["opacity"] = number(layer["opacity"], f"{name}.opacity", upper=1.0)
        layer["color_gamma"] = number(layer["color_gamma"], f"{name}.color_gamma", lower=1e-6)
        if "mode" in layer and layer["mode"] not in {"surface", "volume"}:
            raise ValueError(f"unsupported {name}.mode")
        if "line_width" in layer:
            layer["line_width"] = number(layer["line_width"], f"{name}.line_width", lower=0.01)
        if "volume" not in layer:
            continue
        volume = layer["volume"]
        if not isinstance(volume, dict):
            raise ValueError(f"{name}.volume must be an object")
        points = volume["opacity_points"]
        if not isinstance(points, (list, tuple)) or len(points) < 2:
            raise ValueError("volume.opacity_points needs at least two [fraction, opacity] pairs")
        normalized = []
        for pair in points:
            if not isinstance(pair, (list, tuple)) or len(pair) != 2:
                raise ValueError("volume.opacity_points must contain [fraction, opacity] pairs")
            normalized.append([number(pair[0], "opacity fraction", upper=1.0),
                               number(pair[1], "opacity value", upper=1.0)])
        if (normalized[0] != [0.0, 0.0] or normalized[-1][0] != 1.0
                or any(b[0] <= a[0] for a, b in zip(normalized, normalized[1:]))):
            raise ValueError("volume.opacity_points must start at [0,0], end at fraction 1 and increase strictly")
        volume["opacity_points"] = normalized
        volume["shade"] = boolean(volume["shade"], "volume.shade")
        if volume["blending"] not in {"composite", "maximum", "minimum", "average", "additive"}:
            raise ValueError("unsupported volume.blending")
        if volume["interpolation"] not in {"linear", "nearest"}:
            raise ValueError("volume.interpolation must be linear or nearest")
        volume["opacity_unit_distance_scale"] = number(volume["opacity_unit_distance_scale"],
                                                        "volume.opacity_unit_distance_scale", lower=1e-6)
    return cfg


def _resolve_render_style_cfg(config_bundle):
    shared = copy.deepcopy(config_bundle.get("render_style", {}))
    metrics = {}
    pressure = _feature_render_cfg(config_bundle.get("pressure_gradient", {}))
    vortex = _feature_render_cfg(config_bundle.get("vortex", {}))
    for name, defaults in DEFAULT_METRIC_RENDER_STYLES.items():
        if name == "relative_pressure":
            feature = pressure.get("relative_pressure", {})
        elif name in ("vorticity_magnitude", "q_criterion", "swirling_strength"):
            feature = vortex.get(name, {})
        elif name == "pressure_gradient":
            feature = pressure
        else:
            feature = _feature_render_cfg(config_bundle.get(name, {}))
        if not isinstance(feature, dict):
            raise ValueError(f"{name}.render must be an object")
        metrics[name] = _deep_merge(defaults, feature)
    shared["metrics"] = metrics
    return normalize_render_style_cfg(shared)


def load_config_module(module_name: str, config_dir: Optional[str] = None) -> Dict[str, Any]:
    if module_name not in DEFAULT_CONFIG_BUNDLE:
        raise KeyError(f"unknown config module: {module_name}")
    config_root = resolve_config_dir(config_dir, require_exists=bool(config_dir))
    config_path = config_root / f"{module_name}.json"
    defaults = copy.deepcopy(DEFAULT_CONFIG_BUNDLE[module_name])
    if not config_path.exists():
        if module_name == "video_exporting":
            legacy_path = config_root / "rendering.json"
            if legacy_path.exists():
                config_path = legacy_path
            else:
                return defaults
        else:
            return defaults
    with config_path.open("r", encoding="utf-8") as f:
        payload = json.load(f)
    if not isinstance(payload, dict):
        raise ValueError(f"config file must contain a JSON object: {config_path}")
    merged = _deep_merge(defaults, payload)
    if module_name == "planes":
        if payload.get("positions_file"):
            positions = Path(payload["positions_file"]).expanduser()
            if not positions.is_absolute():
                positions = config_root / positions
            merged["positions_file"] = str(positions.resolve())
        if payload.get("label_rules_file"):
            if "label_rules" in payload:
                raise ValueError("Use either planes.label_rules_file or inline label_rules, not both")
            source = Path(payload["label_rules_file"]).expanduser()
            if not source.is_absolute():
                source = config_root / source
            merged["label_rules"] = load_plane_rules_file(source)
            merged["label_rules_file"] = str(source.resolve())
        elif "label_rules" in payload:
            # The measurement list is complete: unspecified labels mean zero.
            merged["label_rules"] = normalize_label_plane_rules(payload["label_rules"])
            merged["label_rules_file"] = ""
    return merged


def load_config_bundle(config_dir: Optional[str] = None) -> Dict[str, Dict[str, Any]]:
    bundle = {name: load_config_module(name, config_dir=config_dir) for name in CONFIG_MODULES}
    # Older user config directories put pathline values in streamlines.json.
    # Preserve those values when no dedicated pathlines.json exists yet.
    if config_dir:
        config_root = resolve_config_dir(config_dir, require_exists=True)
        if not (config_root / "pathlines.json").exists():
            legacy = bundle.get("streamlines", {})
            pathlines = bundle.setdefault("pathlines", {})
            legacy_map = {
                "pathline_seed_ratio": "seed_ratio",
                "pathline_seed_mode": "seed_mode",
                "pathline_max_seeds": "seed_count",
                "pathline_max_steps": "max_steps",
                "pathline_min_seeds": "min_seeds",
                "pathline_terminal_speed": "terminal_speed",
                "pathline_rng_seed": "rng_seed",
                "pathline_tube_radius": "tube_radius",
                "pathline_color": "color",
                "pathline_color_mode": "color_mode",
                "pathline_temporal_cache_mb": "temporal_cache_mb",
            }
            for old_key, new_key in legacy_map.items():
                if old_key in legacy:
                    pathlines[new_key] = copy.deepcopy(legacy[old_key])
            for old_key, new_key in (("seed_ratio", "seed_ratio"), ("max_steps", "max_steps"), ("min_seeds", "min_seeds"), ("terminal_speed", "terminal_speed"), ("rng_seed", "rng_seed"), ("tube_radius", "tube_radius")):
                if old_key in legacy:
                    pathlines[new_key] = copy.deepcopy(legacy[old_key])
    return bundle


def _pathline_model_payload(config_bundle: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    path_cfg = dict(config_bundle.get("pathlines", {}) or {})
    legacy = dict(config_bundle.get("streamlines", {}) or {})

    def pick(new_key, legacy_key, default):
        if new_key in path_cfg:
            return path_cfg[new_key]
        if legacy_key in legacy:
            return legacy[legacy_key]
        return default

    return {
        "pathline_seed_ratio": pick("seed_ratio", "pathline_seed_ratio", 0.2),
        "pathline_max_steps": pick("max_steps", "pathline_max_steps", 200),
        "pathline_min_seeds": pick("min_seeds", "pathline_min_seeds", 50),
        "pathline_seed_mode": pick("seed_mode", "pathline_seed_mode", "fixed"),
        "pathline_max_seeds": pick("seed_count", "pathline_max_seeds", 250),
        "pathline_terminal_speed": pick("terminal_speed", "pathline_terminal_speed", 0.0),
        "pathline_release_mode": pick('release_mode', 'pathline_release_mode', 'continuous'),
        "pathline_rng_seed": pick("rng_seed", "pathline_rng_seed", 0),
        "pathline_tube_radius": pick("tube_radius", "pathline_tube_radius", 0.25),
        "pathline_color": pick("color", "pathline_color", "deepskyblue"),
        "pathline_color_mode": pick("color_mode", "pathline_color_mode", "uniform"),
        "pathline_temporal_cache_mb": pick("temporal_cache_mb", "pathline_temporal_cache_mb", 512.0),
        "pathline_seed_region": pick("seed_region", "pathline_seed_region", "segmentation"),
        "pathline_seed_distribution": pick("seed_distribution", "pathline_seed_distribution", "uniform"),
        "pathline_grid_spacing_mm": pick("grid_spacing_mm", "pathline_grid_spacing_mm", .8),
        "pathline_integration_step_mm": pick("integration_step_mm", "pathline_integration_step_mm", None),
        "pathline_display_style": pick("display_style", "pathline_display_style", "trails"),
        "pathline_display_min_speed_cm_s": pick("display_min_speed_cm_s", "pathline_display_min_speed_cm_s", 0.0),
        "pathline_trail_duration_ms": pick("trail_duration_ms", "pathline_trail_duration_ms", 100.0),
        "pathline_trail_length_mm": pick('trail_length_mm', 'pathline_trail_length_mm', 0.0),
        "pathline_visible_seed_fraction": pick('visible_seed_fraction', 'pathline_visible_seed_fraction', .10),
        "pathline_head_style": pick('head_style', 'pathline_head_style', 'dot'),
        "pathline_arrow_length_mm": pick('arrow_length_mm', 'pathline_arrow_length_mm', 3.0),
    }


def _coerce_render_clim(value: Any) -> Optional[tuple[float, float]]:
    if value is None:
        return None
    if not isinstance(value, (list, tuple)):
        return None
    if len(value) < 2:
        return None
    return (float(value[0]), float(value[1]))


def _coerce_window_size(value: Any) -> tuple[int, int]:
    if not isinstance(value, (list, tuple)) or len(value) < 2:
        return (1600, 1200)
    return (max(int(value[0]), 1), max(int(value[1]), 1))


def _feature_render_cfg(module_cfg: Dict[str, Any]) -> Dict[str, Any]:
    render_cfg = module_cfg.get("render", {}) if isinstance(module_cfg, dict) else {}
    return dict(render_cfg) if isinstance(render_cfg, dict) else {}


def migrate_plane_material(cfg):
    """Translate the retired amber material and fill in saved display settings."""
    if cfg.get("material") == "lumen":
        cfg["material"] = "glass"
    if cfg.get("inner_content") == "amber":
        cfg["inner_content"] = "outline"


def _plane_render_cfg(render_cfg: Dict[str, Any]) -> Dict[str, Any]:
    resolved = copy.deepcopy(DEFAULT_PLANE_RENDER_CFG)
    cfg = dict(render_cfg) if isinstance(render_cfg, dict) else {}
    migrate_plane_material(cfg)
    size_mm = float(cfg.get("plane_size_mm", resolved["plane_size_mm"]))
    if not math.isfinite(size_mm) or not 1.0 <= size_mm <= 200.0:
        raise ValueError("planes.render.plane_size_mm must be between 1 and 200 mm")
    selected_only = cfg.get("selected_only", resolved["selected_only"])
    if not isinstance(selected_only, bool):
        raise ValueError("planes.render.selected_only must be a boolean")
    style = cfg.get("outline_style", resolved["outline_style"])
    if style not in ("ring", "diamond", "square"):
        raise ValueError("planes.render.outline_style must be ring, diamond or square")
    material = cfg.get("material", "glass")
    if material not in ("glass", "magnitude", "speed"):
        raise ValueError("Unknown plane material")
    fit = cfg.get("fit_lumen", resolved["fit_lumen"])
    if not isinstance(fit, bool):
        raise ValueError("planes.render.fit_lumen must be a boolean")
    show_inner = cfg.get("show_inner_contour", False)
    if not isinstance(show_inner, bool):
        raise ValueError("planes.render.show_inner_contour must be a boolean")
    content = cfg.get("inner_content", "material")
    if not ((type(content) is int and 0 <= content <= 27) or content in ("material", "outline")):
        raise ValueError("Unknown planes.render.inner_content")
    resolved["inner_content"] = content
    resolved["show_inner_contour"] = show_inner
    resolved["fit_lumen"] = fit
    resolved["material"] = material
    resolved["outline_style"] = style
    resolved["plane_size_mm"] = size_mm
    resolved["selected_only"] = selected_only
    default_cfg = cfg.get("default", {}) if isinstance(cfg.get("default"), dict) else {}
    group_cfgs = cfg.get("groups", {}) if isinstance(cfg.get("groups"), dict) else {}

    for key in ("plane_color", "plane_opacity"):
        if key in default_cfg:
            resolved["default"][key] = copy.deepcopy(default_cfg[key])
    for group_name, raw_group_cfg in group_cfgs.items():
        if not isinstance(raw_group_cfg, dict):
            continue
        group_cfg = {}
        for key in ("plane_color", "plane_opacity"):
            if key in raw_group_cfg:
                group_cfg[key] = copy.deepcopy(raw_group_cfg[key])
        if group_cfg:
            resolved["groups"][str(group_name)] = group_cfg
    return resolved


def _legacy_plane_video_cfg(render_cfg: Dict[str, Any]) -> Dict[str, Any]:
    cfg = render_cfg if isinstance(render_cfg, dict) else {}
    legacy = {}
    if "show_skeleton" in cfg:
        legacy["show_skeleton"] = copy.deepcopy(cfg.get("show_skeleton"))
    if "skeleton_point_size" in cfg:
        legacy["skeleton_point_size"] = copy.deepcopy(cfg.get("skeleton_point_size"))
    if isinstance(cfg.get("label"), dict):
        legacy["label"] = copy.deepcopy(cfg.get("label"))
    default_cfg = cfg.get("default", {}) if isinstance(cfg.get("default"), dict) else {}
    legacy_default = {}
    for key in ("skeleton_color", "plane_size", "plane_color", "plane_opacity"):
        if key in default_cfg:
            legacy_default[key] = copy.deepcopy(default_cfg[key])
    if legacy_default:
        legacy["default"] = legacy_default
    group_cfgs = cfg.get("groups", {}) if isinstance(cfg.get("groups"), dict) else {}
    legacy_groups = {}
    for group_name, raw_group_cfg in group_cfgs.items():
        if not isinstance(raw_group_cfg, dict):
            continue
        group_cfg = {}
        for key in ("skeleton_color", "plane_size", "plane_color", "plane_opacity"):
            if key in raw_group_cfg:
                group_cfg[key] = copy.deepcopy(raw_group_cfg[key])
        if group_cfg:
            legacy_groups[str(group_name)] = group_cfg
    if legacy_groups:
        legacy["groups"] = legacy_groups
    return legacy


def _resolve_clim(primary: Any, fallback: Any, default: Optional[tuple[float, float]]) -> Optional[tuple[float, float]]:
    value = _coerce_render_clim(primary)
    if value is not None:
        return value
    value = _coerce_render_clim(fallback)
    if value is not None:
        return value
    return default


def _resolve_bar_cfg(primary: Any, fallback: Any, default: Dict[str, Any]) -> Dict[str, Any]:
    cfg = dict(default)
    if isinstance(fallback, dict):
        cfg.update(copy.deepcopy(fallback))
    if isinstance(primary, dict):
        cfg.update(copy.deepcopy(primary))
    return cfg


def resolve_render_settings(config_bundle: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    video_exporting_cfg = dict(config_bundle.get("video_exporting", config_bundle.get("rendering", {})))
    plane_cfg = dict(config_bundle.get("planes", {}))
    wss_cfg = dict(config_bundle.get("wss", {}))
    tke_cfg = dict(config_bundle.get("tke", {}))
    pressure_gradient_cfg = dict(config_bundle.get("pressure_gradient", {}))
    vortex_cfg = dict(config_bundle.get("vortex", {}))
    streamline_cfg = dict(config_bundle.get("streamlines", {}))
    colorbar_cfg = dict(config_bundle.get("colorbar", {}))

    raw_plane_render_cfg = _feature_render_cfg(plane_cfg)
    plane_render_cfg = _plane_render_cfg(raw_plane_render_cfg)
    wss_render_cfg = _feature_render_cfg(wss_cfg)
    tke_render_cfg = _feature_render_cfg(tke_cfg)
    pressure_gradient_render_cfg = _feature_render_cfg(pressure_gradient_cfg)
    relative_pressure_render_cfg = pressure_gradient_render_cfg.get("relative_pressure", {})
    streamline_render_cfg = _feature_render_cfg(streamline_cfg)
    shared_colorbar_bar_cfg = _resolve_bar_cfg(colorbar_cfg.get("bar_cfg", None), video_exporting_cfg.get("shared_colorbar_bar_cfg", None), DEFAULT_SHARED_COLORBAR_CFG["bar_cfg"])
    shared_colorbar_show = bool(colorbar_cfg.get("show", video_exporting_cfg.get("shared_colorbar_show", True)))

    plane_video_cfg = copy.deepcopy(DEFAULT_PLANE_VIDEO_CFG)
    configured_plane_video_cfg = video_exporting_cfg.get("plane_video", {})
    if isinstance(configured_plane_video_cfg, dict) and configured_plane_video_cfg:
        plane_video_cfg = _deep_merge(plane_video_cfg, configured_plane_video_cfg)
    else:
        legacy_plane_video_cfg = _legacy_plane_video_cfg(raw_plane_render_cfg)
        if legacy_plane_video_cfg:
            plane_video_cfg = _deep_merge(plane_video_cfg, legacy_plane_video_cfg)

    return {
        "render_style_cfg": _resolve_render_style_cfg(config_bundle),
        "render_background_color": str(config_bundle.get("ui", {}).get("background_color") or BACKGROUND_COLOR),
        "fps": int(video_exporting_cfg.get("fps", 12)),
        "plane_rotation_frames": int(video_exporting_cfg.get("plane_rotation_frames", 180)),
        "make_plane_video": bool(video_exporting_cfg.get("make_plane_video", False)),
        "make_wss_video": bool(video_exporting_cfg.get("make_wss_video", False)),
        "make_pressure_gradient_video": bool(video_exporting_cfg.get("make_pressure_gradient_video", False)),
        "make_streamlines_video": bool(video_exporting_cfg.get("make_streamlines_video", False)),
        "make_tke_video": bool(video_exporting_cfg.get("make_tke_video", False)),
        "camera_view": str(video_exporting_cfg.get("camera_view", "right")),
        "camera_distance_scale": float(video_exporting_cfg.get("camera_distance_scale", 1.5)),
        "rotate_dynamic_video": bool(video_exporting_cfg.get("rotate_dynamic_video", True)),
        "dynamic_rotation_frames": int(video_exporting_cfg.get("dynamic_rotation_frames", 180)),
        "dynamic_rotation_elevation_deg": video_exporting_cfg.get("dynamic_rotation_elevation_deg", 10.0),
        "dynamic_time_repeat": int(video_exporting_cfg.get("dynamic_time_repeat", 3)),
        "add_plane_idx": bool(video_exporting_cfg.get("add_plane_idx", True)),
        "add_path_idx": bool(video_exporting_cfg.get("add_path_idx", False)),
        "plane_render_cfg": plane_render_cfg,
        "plane_video_cfg": plane_video_cfg,
        "window_size": _coerce_window_size(video_exporting_cfg.get("window_size", video_exporting_cfg.get("figsize", [1600, 1200]))),
        "shared_colorbar_show": shared_colorbar_show,
        "shared_colorbar_bar_cfg": shared_colorbar_bar_cfg,
        "wss_clim": _resolve_clim(wss_render_cfg.get("clim", None), video_exporting_cfg.get("wss_clim", None), (0.0, 10.0)),
        "wss_show_scalar_bar": bool(wss_render_cfg.get("show_scalar_bar", video_exporting_cfg.get("wss_show_scalar_bar", True))),
        "wss_bar_cfg": _resolve_bar_cfg(wss_render_cfg.get("bar_cfg", None), video_exporting_cfg.get("wss_bar_cfg", None), DEFAULT_WSS_BAR_CFG),
        "tke_clim": _resolve_clim(tke_render_cfg.get("clim", None), video_exporting_cfg.get("tke_clim", None), (0.0, 100.0)),
        "tke_show_scalar_bar": bool(tke_render_cfg.get("show_scalar_bar", video_exporting_cfg.get("tke_show_scalar_bar", True))),
        "tke_bar_cfg": _resolve_bar_cfg(tke_render_cfg.get("bar_cfg", None), video_exporting_cfg.get("tke_bar_cfg", None), DEFAULT_TKE_BAR_CFG),
        "pressure_gradient_clim": _resolve_clim(pressure_gradient_render_cfg.get("clim", None), video_exporting_cfg.get("pressure_gradient_clim", None), None),
        "pressure_gradient_show_scalar_bar": bool(pressure_gradient_render_cfg.get("show_scalar_bar", video_exporting_cfg.get("pressure_gradient_show_scalar_bar", True))),
        "pressure_gradient_bar_cfg": _resolve_bar_cfg(pressure_gradient_render_cfg.get("bar_cfg", None), video_exporting_cfg.get("pressure_gradient_bar_cfg", None), DEFAULT_PRESSURE_GRADIENT_BAR_CFG),
        "relative_pressure_clim": _resolve_clim(relative_pressure_render_cfg.get("clim", None), video_exporting_cfg.get("relative_pressure_clim", None), None),
        "relative_pressure_show_scalar_bar": bool(relative_pressure_render_cfg.get("show_scalar_bar", video_exporting_cfg.get("show_relative_pressure_scalar_bar", video_exporting_cfg.get("pressure_gradient_show_scalar_bar", True)))),
        "relative_pressure_bar_cfg": _resolve_bar_cfg(relative_pressure_render_cfg.get("bar_cfg", None), video_exporting_cfg.get("relative_pressure_bar_cfg", None), DEFAULT_RELATIVE_PRESSURE_BAR_CFG),
        "streamline_clim": _resolve_clim(streamline_render_cfg.get("clim", None), video_exporting_cfg.get("streamline_clim", None), None),
        "streamline_show_scalar_bar": bool(streamline_render_cfg.get("show_scalar_bar", video_exporting_cfg.get("streamline_show_scalar_bar", True))),
        "streamline_bar_cfg": _resolve_bar_cfg(streamline_render_cfg.get("bar_cfg", None), video_exporting_cfg.get("streamline_bar_cfg", None), DEFAULT_STREAMLINE_BAR_CFG),
    }


def _build_derived_metrics_config(config_bundle: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    legacy_cfg = dict(config_bundle.get("derived", {}))
    fluid_cfg = dict(config_bundle.get("fluid", {}))
    wss_cfg = dict(config_bundle.get("wss", {}))
    tke_cfg = dict(config_bundle.get("tke", {}))
    pressure_gradient_cfg = dict(config_bundle.get("pressure_gradient", {}))
    vortex_cfg = dict(config_bundle.get("vortex", {}))
    shared_viscosity = float(fluid_cfg.get("viscosity", legacy_cfg.get("viscosity", 4.0)))
    shared_rho = float(fluid_cfg.get("rho", legacy_cfg.get("rho", 1060.0)))
    return {
        "selected_families": legacy_cfg.get("selected_families", ["wss", "tke", "pressure", "vortex"]),
        "wss_smoothing_iteration": int(wss_cfg.get("smoothing_iteration", legacy_cfg.get("wss_smoothing_iteration", legacy_cfg.get("smoothing_iteration", 200)))),
        "wss_viscosity": float(wss_cfg.get("viscosity", legacy_cfg.get("wss_viscosity", shared_viscosity))),
        "wss_inward_distance": wss_cfg.get("inward_distance", legacy_cfg.get("wss_inward_distance", legacy_cfg.get("inward_distance", "auto"))),
        "wss_parabolic_fitting": bool(wss_cfg.get("parabolic_fitting", legacy_cfg.get("wss_parabolic_fitting", legacy_cfg.get("parabolic_fitting", True)))),
        "wss_no_slip_condition": bool(wss_cfg.get("no_slip_condition", legacy_cfg.get("wss_no_slip_condition", legacy_cfg.get("no_slip_condition", True)))),
        "tke_rho": float(tke_cfg.get("rho", legacy_cfg.get("tke_rho", shared_rho))),
        "pressure_gradient_rho": float(pressure_gradient_cfg.get("rho", legacy_cfg.get("pressure_gradient_rho", shared_rho))),
        "pressure_gradient_viscosity": float(pressure_gradient_cfg.get("viscosity", legacy_cfg.get("pressure_gradient_viscosity", shared_viscosity))),
        "pressure_gradient_smoothing_sigma": float(pressure_gradient_cfg.get("smoothing_sigma", legacy_cfg.get("pressure_gradient_smoothing_sigma", 0.0))),
        "pressure_gradient_support_erosion_iters": int(pressure_gradient_cfg.get("support_erosion_iters", legacy_cfg.get("pressure_gradient_support_erosion_iters", 0))),
        "pressure_gradient_layer_opacity": float(pressure_gradient_cfg.get("render", {}).get("opacity", legacy_cfg.get("pressure_gradient_layer_opacity", 1.0))),
        "relative_pressure_layer_opacity": float(pressure_gradient_cfg.get("render", {}).get("relative_pressure", {}).get("opacity", legacy_cfg.get("relative_pressure_layer_opacity", 1.0))),
        "pressure_gradient_use_convective_acceleration": bool(pressure_gradient_cfg.get("use_convective_acceleration", legacy_cfg.get("pressure_gradient_use_convective_acceleration", True))),
        "pressure_method": str(pressure_gradient_cfg.get("method", legacy_cfg.get("pressure_method", legacy_cfg.get("pressure_gradient_method", "ppe"))) or "ppe"),
        "vortex_smoothing_sigma": max(float(vortex_cfg.get("smoothing_sigma", legacy_cfg.get("vortex_smoothing_sigma", 0.0))), 0.0),
        "vortex_support_erosion_iters": max(int(vortex_cfg.get("support_erosion_iters", legacy_cfg.get("vortex_support_erosion_iters", 1))), 0),
        "step_size": int(legacy_cfg.get("step_size", 5)),
        "tube_radius": float(legacy_cfg.get("tube_radius", 0.1)),
    }


def apply_config_bundle_to_workspace(workspace: Workspace, config_bundle: Dict[str, Dict[str, Any]]) -> Workspace:
    skeleton_cfg = config_bundle.get("skeleton", {})
    labels_cfg = dict(config_bundle.get("labels", {}))
    for key in [
        "label_map",
        "label_groups",
        "single_label_group_name",
        "single_label_browser_color",
        "default_group_browser_color",
    ]:
        if key not in labels_cfg and key in skeleton_cfg:
            labels_cfg[key] = copy.deepcopy(skeleton_cfg[key])
    workspace.loader_params = LoaderParams.from_dict(config_bundle.get("loader", {}))
    from .case_types import PhaseUnwrappingConfig, NoiseRemovalConfig, MeasurementNoiseConfig
    workspace.phase_unwrap_params = PhaseUnwrappingConfig.from_dict(config_bundle.get("phase_unwrapping", {}))
    workspace.noise_removal_params = NoiseRemovalConfig.from_dict(config_bundle.get("noise_removal", {}))
    workspace.measurement_noise_params = MeasurementNoiseConfig.from_dict(config_bundle.get("measurement_noise", {}))
    workspace.skeleton_params = SkeletonParams.from_dict(skeleton_cfg)
    workspace.label_params = LabelParams.from_dict(labels_cfg)
    workspace.skeleton_params.label_map = copy.deepcopy(workspace.label_params.label_map)
    workspace.skeleton_params.label_groups = copy.deepcopy(workspace.label_params.label_groups)
    workspace.skeleton_params.single_label_group_name = str(workspace.label_params.single_label_group_name)
    workspace.skeleton_params.single_label_browser_color = str(workspace.label_params.single_label_browser_color)
    workspace.skeleton_params.default_group_browser_color = str(workspace.label_params.default_group_browser_color)
    workspace.plane_gen_params = PlaneGenerationParams.from_dict(config_bundle.get("planes", {}))
    streamline_payload = dict(config_bundle.get("streamlines", {}) or {})
    streamline_payload.setdefault("line_width", _feature_render_cfg(streamline_payload).get("line_width", 1.0))
    streamline_payload.update(_pathline_model_payload(config_bundle))
    workspace.streamline_params = StreamlineParams.from_dict(streamline_payload)
    workspace.derived_params = DerivedMetricsParams.from_dict(_build_derived_metrics_config(config_bundle))
    workspace.pwv_params = PwvParams.from_dict(config_bundle.get("pwv", {}), label_map=workspace.label_params.label_map)
    workspace.render_settings = resolve_render_settings(config_bundle)
    workspace.derived_params.use_multithread = bool(
        config_bundle.get("batch", {}).get("use_multithread", workspace.derived_params.use_multithread)
    )
    workspace.derived_params.plane_metric_worker_limit = max(0, int(
        config_bundle.get("batch", {}).get("plane_metric_worker_limit", workspace.derived_params.plane_metric_worker_limit) or 0
    ))
    workspace.segmentation = SegmentationState.from_dict(config_bundle.get("segmentation", {}))
    return workspace


def bundle_to_autoflow_kwargs(config_bundle: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    batch_cfg = config_bundle.get("batch", {})
    loader_cfg = config_bundle.get("loader", {})
    bpc_cfg = loader_cfg.get("background_phase_correction", {})
    unwrap_cfg = config_bundle.get("phase_unwrapping", {}) or {}
    noise_cfg = NoiseRemovalConfig.from_dict(config_bundle.get("noise_removal", {})).to_dict()
    plane_cfg = config_bundle.get("planes", {})
    skeleton_cfg = config_bundle.get("skeleton", {})
    streamline_cfg = config_bundle.get("streamlines", {})
    pathline_cfg = _pathline_model_payload(config_bundle)
    render_settings = copy.deepcopy(resolve_render_settings(config_bundle))
    render_settings.pop("plane_render_cfg", None)
    # Shared/per-metric style stays in the workspace; it is not a flat API field.
    render_settings.pop("render_style_cfg", None)
    derived_cfg = _build_derived_metrics_config(config_bundle)
    plane_count = int(plane_cfg.get("plane_count", 1) or 1)
    if plane_count != -1:
        plane_count = max(1, plane_count)
    return {
        "output_dir": str(batch_cfg.get("output_dir", "./results")),
        "skip_derived": bool(batch_cfg.get("skip_derived", False)),
        "skip_wss": bool(batch_cfg.get("skip_wss", False)),
        "skip_tke": bool(batch_cfg.get("skip_tke", False)),
        "skip_pressure_gradient": bool(batch_cfg.get("skip_pressure_gradient", False)),
        "skip_plane_metrics": bool(batch_cfg.get("skip_plane_metrics", False)),
        "use_multithread": bool(batch_cfg.get("use_multithread", True)),
        "plane_metric_worker_limit": max(0, int(batch_cfg.get("plane_metric_worker_limit") or 0)),
        "reuse_planes": str(batch_cfg.get("reuse_planes") or plane_cfg.get("positions_file", "")),
        "plane_import_mode": str(plane_cfg.get("import_mode", "world") or "world"),
        "background_phase_correction": bool(bpc_cfg.get("enabled", False)),
        "background_phase_method": str(bpc_cfg.get("method", "wrls_arto") or "wrls_arto"),
        "background_phase_corr_fit_order": int(bpc_cfg.get("corr_fit_order", 3)),
        "background_phase_threshold": float(bpc_cfg.get("threshold", 0.2)),
        "background_phase_wrls_lambda": float(bpc_cfg.get("wrls_lambda", 5.0)),
        "background_phase_wrls_magnitude_threshold": float(bpc_cfg.get("wrls_magnitude_threshold", 0.04)),
        "background_phase_wrls_mid_fov_fraction": float(bpc_cfg.get("wrls_mid_fov_fraction", 0.5)),
        "background_phase_wrls_mid_slice_fraction": float(bpc_cfg.get("wrls_mid_slice_fraction", 0.65)),
        "background_phase_wrls_arto_iterations": int(bpc_cfg.get("wrls_arto_iterations", 4)),
        "background_phase_wrls_tau": float(bpc_cfg.get("wrls_tau", 3.0)),
        "background_phase_wrls_delta": float(bpc_cfg.get("wrls_delta", 2.0)),
        "background_phase_wrls_central_probability": float(bpc_cfg.get("wrls_central_probability", 0.5)),
        "background_phase_wrls_fista_iterations": int(bpc_cfg.get("wrls_fista_iterations", 5000)),
        "background_phase_wrls_gmm_iterations": int(bpc_cfg.get("wrls_gmm_iterations", 1000)),
        "dual_venc_ratio1": float(bpc_cfg.get("dual_venc_ratio1", 0.0)),
        "dual_venc_ratio2": float(bpc_cfg.get("dual_venc_ratio2", 0.0)),
        "force_recompute_corr": bool(bpc_cfg.get("force_recompute", False)),
        "background_phase_write_cache": bool(bpc_cfg.get("write_cache", True)),
        "phase_unwrap_enabled": bool(unwrap_cfg.get("enabled", False)),
        "phase_unwrap_method": str(unwrap_cfg.get("method", "none") or "none"),
        "phase_unwrap_mask": str(unwrap_cfg.get("mask_source", "auto") or "auto"),
        "correction_all": bool(batch_cfg.get("correction_all", False)),
        "noise_removal": bool(noise_cfg.get("enabled", True)),
        "noise_removal_method": str(noise_cfg.get("method", "magnitude_temporal")),
        "noise_magnitude_fraction": float(noise_cfg.get("magnitude_fraction", 0.05)),
        "noise_velocity_std_max": float(noise_cfg.get("velocity_std_max", 0.80)),
        "noise_local_magnitude_ratio": float(noise_cfg.get("local_magnitude_ratio", 0.75)),
        "noise_local_sigma_mm": float(noise_cfg.get("local_sigma_mm", 2.0)),
        "noise_velocity_gate_enabled": bool(noise_cfg.get("velocity_gate_enabled", True)),
        "noise_velocity_percentile": float(noise_cfg.get("velocity_percentile", 90.0)),
        "noise_velocity_threshold": float(noise_cfg.get("velocity_threshold", 0.1)),
        "phase_unwrap_device": str(unwrap_cfg.get("device", "auto") or "auto"),
        "phase_unwrap_tfc": bool(unwrap_cfg.get("tfc", True)),
        "phase_unwrap_lap4d_ts": float(unwrap_cfg.get("lap4d_ts", 2.0)),
        "phase_unwrap_nprs_upsampling_factor": int(unwrap_cfg.get("nprs_upsampling_factor", 2)),
        "phase_unwrap_nprs_pi_unwrap": bool(unwrap_cfg.get("nprs_pi_unwrap", True)),
        "phase_unwrap_nprs_auto_crop": bool(unwrap_cfg.get("nprs_auto_crop", True)),
        "phase_unwrap_backend_params": copy.deepcopy(unwrap_cfg.get("backend_params", {}) or {}),
        "dicom_backend": normalize_dicom_backend(loader_cfg.get("dicom_backend", "dicom2h5")),
        "dicom_h5_dir": str(loader_cfg.get("dicom_h5_dir", "")),
        "ignore_embedded_segmentation": bool(loader_cfg.get("ignore_embedded_segmentation", False)),
        **{"path_"+key: value for key, value in smoothing_options(plane_cfg).items()},
        "plane_mode": str(plane_cfg.get("plane_mode", "by_label") or "by_label"),
        "plane_config": str(plane_cfg.get("label_rules_file", "") or ""),
        "plane_label_rules": None if plane_cfg.get("label_rules_file") else copy.deepcopy(plane_cfg.get("label_rules", default_label_plane_rules())),
        "plane_count": plane_count,
        "cross_section_dist": float(plane_cfg.get("cross_section_distance", 5.0)),
        "start_dist": float(plane_cfg.get("start_distance", 0.0)),
        "end_dist": float(plane_cfg.get("end_distance", 0.0)),
        "plane_anchor": str(plane_cfg.get("anchor", "center") or "center"),
        "plane_offset_mm": float(plane_cfg.get("anchor_offset_mm", 5.0)),
        "plane_direction": str(plane_cfg.get("direction", "both") or "both"),
        "plane_spacing_mode": str(plane_cfg.get("spacing_mode", "fraction") or "fraction"),
        "plane_spacing_ratio": float(plane_cfg.get("spacing_ratio", 0.25)),
        "segmentation_filter": bool(plane_cfg.get("segmentation_filter", True)),
        "fov_boundary_filter": bool(plane_cfg.get("fov_boundary_filter", True)),
        "fov_boundary_max_fraction": float(plane_cfg.get("fov_boundary_max_fraction", 0.25)),
        "use_center_plane": plane_cfg.get("use_center_plane", None),
        "remove_small_cc": bool(skeleton_cfg.get("remove_small_cc", True)),
        "special_merge_radius_mm": float(skeleton_cfg.get("special_merge_radius_mm", 1.5)),
        "special_contact_labels": copy.deepcopy(skeleton_cfg.get("special_contact_labels", DEFAULT_SPECIAL_CONTACT_LABELS)),
        "min_cc_volume": float(skeleton_cfg.get("min_cc_volume_mm3", 200.0)),
        "cc_filter_mode": str(skeleton_cfg.get("cc_filter_mode", "absolute") or "absolute"),
        "cc_rel_min_ratio": float(skeleton_cfg.get("cc_rel_min_ratio", 0.10)),
        "min_edge_points": max(0, int(skeleton_cfg.get("min_edge_points", skeleton_cfg.get("min_edge_count", 10)) or 0)),
        "graph_connectivity": skeleton_cfg.get("graph_connectivity", 26),
        "cycle_flow_threshold": skeleton_cfg.get("cycle_flow_threshold", 0.25),
        "cycle_preserve_connectivity": skeleton_cfg.get("cycle_preserve_connectivity", True),
        "junction_cluster_enabled": skeleton_cfg.get("junction_cluster_enabled", True),
        "junction_cluster_max_extent_voxels": skeleton_cfg.get("junction_cluster_max_extent_voxels", 0.0),
        "junction_cluster_min_cycle_rank": skeleton_cfg.get("junction_cluster_min_cycle_rank", 2),
        "seed_ratio": float(streamline_cfg.get("seed_ratio", 0.1)),
        "max_steps": int(streamline_cfg.get("max_steps", 200)),
        "min_seeds": int(streamline_cfg.get("min_seeds", 50)),
        "terminal_speed": float(streamline_cfg.get("terminal_speed", 0.01)),
        "rng_seed": int(streamline_cfg.get("rng_seed", 0)),
        "tube_radius": float(streamline_cfg.get("tube_radius", 0.05)),
        "pathline_seed_mode": ("ratio" if str(pathline_cfg["pathline_seed_mode"] or "fixed").strip().lower() == "ratio" else "fixed"),
        "pathline_max_seeds": max(1, int(pathline_cfg["pathline_max_seeds"])),
        "pathline_seed_ratio": float(pathline_cfg["pathline_seed_ratio"]),
        "pathline_max_steps": int(pathline_cfg["pathline_max_steps"]),
        "pathline_min_seeds": int(pathline_cfg["pathline_min_seeds"]),
        "pathline_terminal_speed": float(pathline_cfg["pathline_terminal_speed"]),
        "pathline_rng_seed": int(pathline_cfg["pathline_rng_seed"]),
        "pathline_tube_radius": float(pathline_cfg["pathline_tube_radius"]),
        "pathline_color": str(pathline_cfg["pathline_color"] or "deepskyblue"),
        "pathline_color_mode": (str(pathline_cfg["pathline_color_mode"] or "uniform").strip().lower() if str(pathline_cfg["pathline_color_mode"] or "uniform").strip().lower() in {"uniform", "per_plane", "random_per_plane", "per_group", "velocity", "age", "lifetime", "direction"} else "uniform"),
        "pathline_temporal_cache_mb": max(0.0, float(pathline_cfg["pathline_temporal_cache_mb"])),
        "pressure_method": str(derived_cfg.get("pressure_method", "ppe") or "ppe"),
        "force_recompute_seg": bool(config_bundle.get("segmentation", {}).get("force_recompute_auto_cache", False)),
        "write_segmentation_cache": bool(config_bundle.get("segmentation", {}).get("write_auto_cache", True)),
        "autoseg_backend": 'nnUNet4D',
        "autoseg_model": str(config_bundle.get("segmentation", {}).get("auto_model", "") or ""),
        "autoseg_checkpoint": str(config_bundle.get("segmentation", {}).get("auto_checkpoint", "auto") or "auto"),
        "autoseg_folds": str(config_bundle.get("segmentation", {}).get("auto_folds", "single") or "single"),
        "joint_inference_engine": config_bundle.get("segmentation", {}).get("joint_inference_engine", "tensorrt-fp16"),
        "autoseg_device": str(config_bundle.get("segmentation", {}).get("auto_device", "auto") or "auto"),
        "autoseg_prediction_mode": str(config_bundle.get('segmentation', {}).get('auto_prediction_mode', 'all')),
        "autoseg_gpu_memory_limit_gb": float(config_bundle.get("segmentation", {}).get("auto_gpu_memory_limit_gb", 24.0)),
        "autoseg_ram_memory_limit_gb": float(config_bundle.get("segmentation", {}).get("auto_ram_memory_limit_gb", 64.0)),
        "autoseg_label_map": str(config_bundle.get("segmentation", {}).get("auto_label_map", "") or ""),
        **copy.deepcopy(render_settings),
    }
