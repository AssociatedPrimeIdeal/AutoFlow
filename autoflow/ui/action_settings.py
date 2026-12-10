"""Transactional action settings, with method-dependent form rows."""

from .theme import SemanticButtonBox
import copy
import json
import math
import re
from dataclasses import dataclass
from pathlib import Path

from PySide6 import QtCore, QtGui, QtWidgets

from ..algorithms.data.input_parameters import normalize_input_parameters
from ..algorithms.flow_seeding import VOLUME_SEED_GRID_VOXELS
from ..algorithms.phase_unwrapping import backend_available, mask_sources_for_method, resolve_mask_source
from ..algorithms.segmentation import resolve_nnunet_model_folder, resolve_nnunet_4d_model_folder
from ..config import apply_config_bundle_to_workspace
from ..core.models import PwvParams, StepId, Workspace
from ..core.preprocessing import supports_joint_model
from ..core.resources import available_cpu_threads
from ..plane_rules import load_plane_rules_file, normalize_label_plane_rules, save_plane_rules_file
from .parameter_help import bind_help, compact_label, parameter_help
from .pinned_metrics import DEFAULT_PINNED_METRICS, PINNED_METRICS


class _RatioSpinBox(QtWidgets.QDoubleSpinBox):
    def textFromValue(self, value):
        return f"{value:.6g}"

    def valueFromText(self, text):
        # Compact display must not round stored thirds when focus changes.
        if text.strip() == self.textFromValue(self.value()):
            return self.value()
        return super().valueFromText(text)


class _VoxelSpinBox(QtWidgets.QDoubleSpinBox):
    """Edit native millimetres through a voxel-relative length or diameter."""
    def __init__(self, mm_per_unit):
        self._mm_per_unit = float(mm_per_unit)
        super().__init__()

    def textFromValue(self, value):
        return f"{value / self._mm_per_unit:.5g}"

    def valueFromText(self, text):
        value, ok = self.locale().toDouble(text.strip())
        return value * self._mm_per_unit if ok else self.minimum()


class _SeedSpacingSpinBox(_VoxelSpinBox):
    def __init__(self, resolution):
        super().__init__(min(resolution) if len(resolution) else 1.)
        self._automatic_spacing = tuple(VOLUME_SEED_GRID_VOXELS * float(value) for value in resolution)
        labels = tuple(f"{value:.7g}" for value in self._automatic_spacing)
        if labels:
            spacing = labels[0] if len(set(labels)) == 1 else " × ".join(labels)
            self.setSpecialValueText(f"3× per axis ({spacing} mm)")
        else:
            self.setSpecialValueText("Auto")

    def stepEnabled(self):
        enabled = super().stepEnabled()
        if self.value() == 0 and self._automatic_spacing:
            enabled |= QtWidgets.QAbstractSpinBox.StepDownEnabled
        return enabled

    def stepBy(self, steps):
        if self.value() == 0 and self._automatic_spacing and steps:
            # Start manual stepping beyond the automatic spacing on every axis.
            start = min(self._automatic_spacing) if steps < 0 else max(self._automatic_spacing)
            self.setValue(max(10 ** -self.decimals(), start + steps * self.singleStep()))
        else:
            super().stepBy(steps)


@dataclass
class Field:
    key: str
    label: str
    kind: str = "text"
    choices: tuple = ()
    minimum: float = 0
    maximum: float = 1e6
    visible: object = None
    default: object = None
    help: str = ""


def option(key, label, *choices, visible=None):
    return Field(key, label, "choice", tuple((x, x) if isinstance(x, str) else x for x in choices), visible=visible)


def number(key, label, minimum=0, maximum=1e6, integer=False, visible=None):
    return Field(key, label, "int" if integer else "float", minimum=minimum, maximum=maximum, visible=visible)


def flag(key, label, visible=None):
    return Field(key, label, "bool", visible=visible)


def _flow_display_setting(key):
    return key.startswith("streamline_params.") and key.split(".", 1)[1] in {
        "display_style", "display_min_speed_cm_s", "line_width", "tube_radius", "tube_diameter_voxels",
        "pathline_display_style", "pathline_display_min_speed_cm_s", "pathline_trail_duration_ms",
        "pathline_tube_radius", "pathline_color_mode", "pathline_color",
        "pathline_trail_length_mm", "pathline_visible_seed_fraction",
        "pathline_head_style", "pathline_arrow_length_mm",
    }


def _get(root, path, default=None):
    value = root
    for key in path.split("."):
        value = value.get(key, default) if isinstance(value, dict) else getattr(value, key, default)
        if value is None:
            break
    return copy.deepcopy(value)


def _set(root, path, value):
    keys = path.split(".")
    for key in keys[:-1]:
        root = root.setdefault(key, {}) if isinstance(root, dict) else getattr(root, key)
    if isinstance(root, dict):
        root[keys[-1]] = copy.deepcopy(value)
    else:
        setattr(root, keys[-1], copy.deepcopy(value))


def _action_sections(action, ws):
    """Return only GUI-exposed settings; existing config-only fields stay intact."""
    b = "loader_params.background_phase_correction."
    s = "skeleton_params."
    p = "plane_gen_params."
    f = "streamline_params."
    d = "derived_params."
    u = "phase_unwrap_params."
    w = "pwv_params."
    if action == "labeler":
        return [("Images", [Field("input_state.metadata.labeler_extra_features", "Additional images", "checklist",
            choices=(("Magnitude", "mag"), ("Flow X", "flow_x"), ("Flow Y", "flow_y"), ("Flow Z", "flow_z")),
            default=[], help="PC-MRA and the current segmentation are always included. Check extra images to cache and open. Unchecked image caches are removed after a successful export; saved masks are retained.")])]
    if action == "measurements":
        field = number("render_settings.measurements.flowrate_spline_order", "Curve interpolation order", 1, 3, integer=True)
        field.default = 3
        field.help = ("1: straight segments; 2: quadratic; 3: cubic. Only displayed time-series curves change, including flowrate, velocity and pressure. "
                      "Original samples, current-phase values, metrics and exports are preserved; short series lower the order automatically; missing phases remain gaps.")
        pinned = Field("render_settings.measurements.pinned_metrics", "Show", "checklist",
                       choices=tuple((f"{name} ({unit})", key) for key, name, unit, _source in PINNED_METRICS),
                       default=list(DEFAULT_PINNED_METRICS),
                       help="Keep these cycle summaries visible when switching the selected curve metric. Unavailable, stale or incomplete-cycle values show a dash.")
        return [("Curves", [field]), ("Pinned metrics", [pinned])]
    if action == "input":
        return [("Physical calibration", [Field("input.resolution", "Voxel spacing (mm)", "input_triplet"),
                                           Field("input.venc", "VENC (cm/s)", "input_triplet")]),
                ("Source axes / channels", [Field("input.spatial_order", "Stored spatial dimensions · SpatialOrder", "input_order"),
                                             Field("input.venc_order", "Stored velocity channels · VENCOrder", "input_order")])]
    if action == "segmentation":
        return [("Segmentation", [
            Field("segmentation.auto_model", "Model", "model"),
            option("segmentation.auto_prediction_mode", "Frames", ("All phases", "all"), ("Peak PC-MRA frame", "peak_pcmra")),
            Field("segmentation.auto_checkpoint", "Checkpoint", "checkpoint"),
            Field("segmentation.auto_folds", "Folds"),
            Field("segmentation.auto_device", "Device", "device"),
            number("segmentation.auto_gpu_memory_limit_gb", "GPU limit per card (GB)", 1, 4096),
            number("segmentation.auto_ram_memory_limit_gb", "RAM limit (GB)", 4, 1048576),
            Field("segmentation.auto_label_map", "Label map (JSON)", "json"),
        ])]
    if action == StepId.SEGMENT_AND_BGC:
        from ..algorithms.segmentation.temporal_cleanup import COMPONENT_MODES

        mode = option("segmentation.transient_island_mode", "Connected components", *COMPONENT_MODES)
        mode.help = "Per-frame 3D treats each phase independently. Cardiac-cycle 4D uses each component's largest volume in any one phase."
        volume = number("segmentation.transient_island_max_volume_mm3", "Maximum island volume (mm³)", 0, 1e6)
        volume.help = "For new model predictions. Removes eligible islands strictly below this physical volume. Zero disables cleanup."
        engine = option("segmentation.joint_inference_engine", "Inference engine",
                        ("TensorRT FP16", "tensorrt-fp16"), ("TensorRT FP32", "tensorrt-fp32"),
                        ("PyTorch", "pytorch"))
        engine.help = "For new complex-H5 predictions. The first TensorRT run builds a local CUDA engine. Its results can differ from PyTorch."
        return [("Joint model", [engine]), ("Segmentation cleanup", [mode, volume])]
    if action == "regenerate_bgc":
        key = "input_state.metadata.bgc_regenerate_method"
        options = [("Joint model", "joint")] if supports_joint_model(ws) else []
        options.extend((("WRLS + ARTO", "wrls_arto"), ("MSAC", "msac")))
        method = option(key, "Method", *options)
        method.default = options[0][1]
        return [("Background correction", [
            method,
            flag("input_state.metadata.bgc_regenerate_exclude", "Exclude segmented vessels"),
            number(b + "corr_fit_order", "Fit order", 0, 3, integer=True, visible=lambda values: values[key] != "joint"),
            number(b + "threshold", "MSAC threshold", .001, 10, visible=lambda values: values[key] == "msac"),
        ])]
    if action == StepId.BACKGROUND_CORRECTION:
        return [("Background correction", [
            option(b + "method", "Method", ("WRLS + ARTO", "wrls_arto"), ("MSAC", "msac")),
            number(b + "corr_fit_order", "Fit order", 0, 3, integer=True),
            number(b + "threshold", "MSAC threshold", .001, 10,
                   visible=lambda v: v[b + "method"] == "msac"),
        ])]
    if action == StepId.RECONSTRUCT_DUAL_VENC:
        if not ws.uses_dual_venc_reconstruction():
            return []
        return [("Dual-VENC Reconstruction", [
            number(b + "dual_venc_ratio1", "Ratio 1", -10, 10),
            number(b + "dual_venc_ratio2", "Ratio 2", -10, 10),
        ])]
    if action == StepId.REMOVE_NOISE:
        n = "noise_removal_params."
        m = "measurement_noise_params."
        methods = (("Magnitude + temporal speed SD", "magnitude_temporal"),
                   ("Global/local magnitude + velocity", "magnitude_local_velocity"))
        render_enabled = lambda v: v[n + "enabled"]
        measurement_enabled = lambda v: v[m + "enabled"]
        render_flag = flag(n + "enabled", "Enable")
        render_flag.help = "Filter PC-MRA rendering only. Measurement screening is configured independently on the Measurements page."
        measurement_flag = flag(m + "enabled", "Enable")
        measurement_flag.help = "Screen basic plane flow and velocity samples; retain the complete anatomical ROI area. Enabled by default with the global/local magnitude + velocity mask. Advanced TKE, WSS and pressure fields are unchanged."
        return [("PC-MRA rendering", [
            render_flag,
            option(n + "method", "Method", *methods, visible=render_enabled),
            option(n + "coherence_strength", "Coherence weighting", ("Off", "off"),
                   ("Medium", "medium"), ("Strong", "strong"), visible=render_enabled),
            number(n + "magnitude_fraction", "Magnitude fraction of maximum", 0, 1, visible=render_enabled),
            number(n + "velocity_std_max", "Temporal SD fraction of maximum", 0, 1,
                   visible=lambda v: render_enabled(v) and v[n + "method"] == "magnitude_temporal"),
            number(n + "local_magnitude_ratio", "Local magnitude ratio", 0, 1,
                   visible=lambda v: render_enabled(v) and v[n + "method"] == "magnitude_local_velocity"),
            number(n + "local_sigma_mm", "Gaussian sigma (mm)", 0.01, 100,
                   visible=lambda v: render_enabled(v) and v[n + "method"] == "magnitude_local_velocity"),
            flag(n + "velocity_gate_enabled", "Velocity gate",
                 visible=lambda v: render_enabled(v) and v[n + "method"] == "magnitude_local_velocity"),
            number(n + "velocity_percentile", "Speed percentile", 0, 100,
                   visible=lambda v: render_enabled(v) and v[n + "method"] == "magnitude_local_velocity" and v[n + "velocity_gate_enabled"]),
            number(n + "velocity_threshold", "Normalized speed threshold", 0, 100,
                   visible=lambda v: render_enabled(v) and v[n + "method"] == "magnitude_local_velocity" and v[n + "velocity_gate_enabled"]),
        ]), ("Measurements", [
            measurement_flag,
            option(m + "method", "Method", *methods, visible=measurement_enabled),
            number(m + "magnitude_fraction", "Magnitude fraction of maximum", 0, 1, visible=measurement_enabled),
            number(m + "velocity_std_max", "Temporal SD fraction of maximum", 0, 1,
                   visible=lambda v: measurement_enabled(v) and v[m + "method"] == "magnitude_temporal"),
            number(m + "local_magnitude_ratio", "Local magnitude ratio", 0, 1,
                   visible=lambda v: measurement_enabled(v) and v[m + "method"] == "magnitude_local_velocity"),
            number(m + "local_sigma_mm", "Gaussian sigma (mm)", 0.01, 100,
                   visible=lambda v: measurement_enabled(v) and v[m + "method"] == "magnitude_local_velocity"),
            flag(m + "velocity_gate_enabled", "Velocity gate",
                 visible=lambda v: measurement_enabled(v) and v[m + "method"] == "magnitude_local_velocity"),
            number(m + "velocity_percentile", "Speed percentile", 0, 100,
                   visible=lambda v: measurement_enabled(v) and v[m + "method"] == "magnitude_local_velocity" and v[m + "velocity_gate_enabled"]),
            number(m + "velocity_threshold", "Normalized speed threshold", 0, 100,
                   visible=lambda v: measurement_enabled(v) and v[m + "method"] == "magnitude_local_velocity" and v[m + "velocity_gate_enabled"]),
        ])]
    if action == StepId.UNWRAP_PHASE:
        methods = [("Laplacian 4D", "lap4D"), ("Graph-cut 3D", "gc3D"), ("NPRS", "nprs")]
        methods += [(label, key) for label, key in [("PUDIP-Flow", "pudip"), ("GUST-Flow", "gust")]
                    if backend_available(key)]
        target = ([option(u + "dv_target", "DV target", ("Off", "none"), ("LV", "lv"),
                          ("HV", "hv"), ("Both", "both"))] if ws.uses_dual_venc_reconstruction() else [])
        return [("Phase unwrapping", [
            option(u + "method", "Method", ("Off", "none"), *methods),
            *target,
            option(u + "mask_source", "Mask / initialization", ("None (whole volume)", "none")),
            option(u + "device", "Device", ("Auto", "auto"), ("CPU", "cpu"), ("CUDA", "cuda")),
            number(u + "lap4d_ts", "Temporal weight", .0001, 1e4, visible=lambda v: v[u + "method"] == "lap4D"),
            number(u + "nprs_upsampling_factor", "Upsampling factor", 1, 32, integer=True,
                   visible=lambda v: v[u + "method"] == "nprs"),
            flag(u + "nprs_pi_unwrap", "π unwrap", visible=lambda v: v[u + "method"] == "nprs"),
            flag(u + "nprs_auto_crop", "Auto crop", visible=lambda v: v[u + "method"] == "nprs"),
        ])]
    if action == StepId.GENERATE_SKELETON:
        filtering = lambda v: v[s + "remove_small_cc"]
        return [("Skeleton", [
            number(s + "geometry_spacing_mm", "Skeleton spacing (mm)", 1, 1),
            flag(s + "posterior_split_pca", "Thin PCA labels separately"),
            option("segmentation.surface_grid_3d", "3D segmentation surface",
                   ("Image resolution", "native"), ("1 mm", "1mm")),
            flag(s + "remove_small_cc", "Remove small components"),
            option(s + "cc_filter_mode", "Component filter", "hybrid", "absolute", "relative", "largest", visible=filtering),
            number(s + "min_cc_volume_mm3", "Minimum volume (mm³)", visible=lambda v: filtering(v) and v[s + "cc_filter_mode"] in {"hybrid", "absolute"}),
            number(s + "cc_rel_min_ratio", "Relative minimum ratio", 0, 1,
                   visible=lambda v: filtering(v) and v[s + "cc_filter_mode"] in {"hybrid", "relative"}),
            flag(s + "do_closing", "Closing"), flag(s + "do_opening", "Opening"),
            flag(s + "gaussian_enabled", "Gaussian smoothing"),
            number(s + "gaussian_sigma", "Gaussian σ (vox)", visible=lambda v: v[s + "gaussian_enabled"]),
        ])]
    if action == StepId.GENERATE_GRAPH:
        return [("Graph", [option(s + "graph_connectivity", "Skeleton graph connectivity",
                                  ("6 — face neighbors", 6), ("26 — face, edge and corner neighbors", 26)),
                           flag(s + "junction_cluster_enabled", "Simplify compact junction clusters"),
                           number(s + "junction_cluster_max_extent_voxels", "Optional cluster extent per axis (voxels; 0 = unlimited)", 0, 10000),
                           number(s + "junction_cluster_min_cycle_rank", "Minimum cluster cycle rank", 1, 1000000, integer=True),
                           number(s + "cycle_flow_threshold", "Flow C threshold (delete paths below)", 0, 1),
                           flag(s + "cycle_preserve_connectivity", "Protect components and label coverage"),
                           number(s + "min_edge_points", "Minimum terminal edge count", 0, 100000, integer=True)])]
    if action == StepId.GENERATE_PLANES:
        fixed = lambda v: v[p + "plane_mode"] == "fixed_step"
        global_layout = lambda v: v[p + "plane_mode"] != "by_label"
        spacing = lambda v: v[p + "plane_mode"] in {"distance", "anchored_offset"} or (fixed(v) and v[p + "spacing_mode"] == "distance") or (v[p + "plane_mode"] in {"uniform", "count"} and v.get(p + "plane_count", ws.plane_gen_params.plane_count) == -1)
        return [("Planes", [
            option(p + "plane_mode", "Mode", ("By label (default)", "by_label"), ("Uniform", "uniform"), ("Fixed step", "fixed_step"),
                   ("From junction", "anchored_offset"), ("Evenly spaced (legacy)", "count"),
                   ("Fixed spacing (legacy)", "distance")),
            Field(p + "label_rules_file", "Plan file", "plane_file", visible=lambda v: not global_layout(v)),
            Field(p + "label_rules", "Per-label measurements", "plane_rules", visible=lambda v: not global_layout(v)),
            number(p + "plane_count", "Plane count (-1 = all)", -1, 100000, integer=True, visible=global_layout),
            option(p + "anchor", "Anchor", ("Start", "start"), ("Center", "center"), ("End", "end"), ("Junction", "junction"), visible=fixed),
            option(p + "direction", "Direction", ("Toward start", "toward_start"), ("Toward end", "toward_end"), ("Both sides", "both"), visible=fixed),
            option(p + "spacing_mode", "Spacing", ("Fraction of path", "fraction"), ("Distance (mm)", "distance"), visible=fixed),
            number(p + "spacing_ratio", "Spacing ratio", .0001, 1, visible=lambda v: fixed(v) and v[p + "spacing_mode"] == "fraction"),
            number(p + "cross_section_distance", "Spacing (mm)", .0001, visible=spacing),
            number(p + "anchor_offset_mm", "Junction offset (mm)", visible=lambda v: v[p + "plane_mode"] == "anchored_offset"),
            number(p + "start_distance", "Start distance (mm)", visible=global_layout),
            number(p + "end_distance", "End distance (mm)", visible=global_layout),
            flag(p + "segmentation_filter", "Segmentation filter", visible=global_layout),
            flag(p + "fov_boundary_filter", "Warn on FOV boundary contact"),
            number(p + "fov_boundary_max_fraction", "FOV contact warning threshold", 0, 1,
                   visible=lambda v: v[p + "fov_boundary_filter"]),
            option(p + "smoothing_method", "Path smoothing", ("Radius adaptive (default)", "radius_adaptive"),
                   ("Savitzky-Golay (legacy)", "savgol"), ("None", "none")),
            number(p + "smoothing_radius_factor", "Half-window / lumen radius", .01, 100,
                   visible=lambda v: v[p + "smoothing_method"] == "radius_adaptive"),
            number(p + "smoothing_max_displacement_ratio", "Maximum displacement / radius", 0, 1,
                   visible=lambda v: v[p + "smoothing_method"] == "radius_adaptive"),
            number(p + "smoothing_sample_step_mm", "Physical sample spacing (mm)", .01, 100,
                   visible=lambda v: v[p + "smoothing_method"] == "radius_adaptive"),
            number(p + "smoothing_radius_sigma_mm", "Radius smoothing scale (mm)", 0, 100,
                   visible=lambda v: v[p + "smoothing_method"] == "radius_adaptive"),
            option(p + "smoothing_backend", "Fit backend", ("Auto (CPU for paths)", "auto"), ("CPU", "cpu"), ("GPU with CPU fallback", "gpu"),
                   visible=lambda v: v[p + "smoothing_method"] == "radius_adaptive"),
            number(p + "smoothing_window", "Legacy SG window", 1, 100001, integer=True,
                   visible=lambda v: v[p + "smoothing_method"] == "savgol"),
            number(p + "smoothing_polyorder", "Legacy SG order", 0, 100, integer=True,
                   visible=lambda v: v[p + "smoothing_method"] == "savgol"),
            number(p + "inter_time", "Path interpolation factor", 1, 1000, integer=True),
        ])]
    if action == StepId.COMPUTE_PLANE_METRICS:
        return [("Plane metrics", [
            flag(d + "use_multithread", "Parallel plane metrics"),
            number(d + "plane_metric_worker_limit", "Maximum processes", 0, 2**31 - 1, integer=True,
                   visible=lambda v: v[d + "use_multithread"]),
        ])] + _action_sections("measurements", ws)
    if action == StepId.COMPUTE_DERIVED_METRICS:
        return [
            ("Metrics", [Field(d + "selected_families", "Calculate", "checklist",
                choices=(("WSS", "wss"), ("TKE", "tke"),
                         ("Pressure gradient + relative pressure", "pressure"), ("Vortex", "vortex")),
                help="Calculate only checked families. Existing cached fields are retained. TKE is skipped when source data are unavailable.")]),
            ("Fluid", [number(d + "viscosity", "Viscosity (mPa·s)"), number(d + "rho", "Density (kg/m³)", 1)]),
            ("WSS", [number(d + "smoothing_iteration", "Surface smoothing iterations", 0, 100000, integer=True),
                     Field(d + "inward_distance", "Inward distance (mm or auto)", "optional_positive"),
                     flag(d + "parabolic_fitting", "Parabolic fitting"), flag(d + "no_slip_condition", "No-slip condition")]),
            ("Pressure", [option(d + "pressure_method", "Relative pressure method", ("PPE", "ppe"), ("STE", "ste"),
                                 ("WLS (experimental)", "wls")),
                          number(d + "pressure_gradient_smoothing_sigma", "Gaussian σ (vox)"),
                          number(d + "pressure_gradient_support_erosion_iters", "Support erosion (vox)", 0, 100, integer=True)]),
            ("Vortex", [number(d + "vortex_smoothing_sigma", "Gaussian σ (vox)"),
                        number(d + "vortex_support_erosion_iters", "Support erosion (vox)", 0, 100, integer=True)]),
        ]
    if action == StepId.GENERATE_STREAMLINES:
        random = lambda v: v[f + "seed_distribution"] == "random"
        ratio = lambda v: random(v) and v[f + "seed_mode"] == "ratio"
        info = Field("streamline_seed_info", "Actual seeds (last run)", "info",
                     default=str(ws.input_state.metadata.get("flow_seed_counts", {}).get("streamlines", "Not generated")))
        return [("Basic", [
            option(f + "seed_region", "Seed region", ("Full FOV", "fov"), ("Inside segmented vessels", "segmentation"), ("Noise removed region", "noise_free")),
            number(f + "grid_spacing_mm", "Seed spacing (× voxel)", 0, 1e4, visible=lambda v: not random(v)),
            number(f + "seed_count", "Seed count", 1, 2000000, integer=True, visible=lambda v: random(v) and not ratio(v)),
            number(f + "seed_ratio", "Seed ratio", .0001, 1, visible=ratio),
            number(f + "line_width", "Thickness (px)", .25, 20, visible=lambda v: v[f + "display_style"] == "lines"),
            number(f + "tube_diameter_voxels", "Tube diameter (× voxel)", .001, 100, visible=lambda v: v[f + "display_style"] == "voxel_tubes"),
            number(f + "tube_radius", "Tube diameter (× voxel)", .001, 1e4, visible=lambda v: v[f + "display_style"] == "tubes"),
            info,
        ]), ("Advanced", [
            option(f + "seed_distribution", "Seed distribution", ("Random", "random"), ("Uniform grid", "uniform")),
            option(f + "seed_mode", "Random seed amount", ("Fixed count", "fixed"), ("Ratio", "ratio"), visible=random),
            number(f + "min_seeds", "Minimum seeds", 1, 2000000, integer=True, visible=ratio),
            number(f + "rng_seed", "Random seed", -2147483647, 2147483647, integer=True, visible=random),
            Field(f + "integration_step_mm", "Integration step (mm)", "optional_positive"),
            option(f + "integration_backend", "Integration device", ("GPU preferred", "auto"), ("CPU (VTK)", "vtk"), ("GPU (CUDA)", "cuda")),
            number(f + "max_steps", "Maximum steps", 1, 200000, integer=True),
            number(f + "terminal_speed", "Integration terminal speed (m/s)"),
            option(f + "display_style", "Display style", ("Voxel-scaled tubes", "voxel_tubes"), ("Screen lines", "lines"), ("Fixed-mm tubes", "tubes")),
            number(f + "display_min_speed_cm_s", "Minimum display speed (cm/s)"),
        ])]
    if action == StepId.PLANE_STREAMLINES:
        random = lambda v: v[f + "pathline_seed_distribution"] == "random"
        ratio = lambda v: random(v) and v[f + "pathline_seed_mode"] == "ratio"
        counts = ws.input_state.metadata.get("flow_seed_counts", {}).get("pathlines", {})
        info = Field("pathline_seed_info", "Actual seeds (last run)", "info",
                     default=", ".join(f"Plane {index}: {counts[plane.plane_id]:,}" for index, plane in enumerate(ws.planes)
                                       if plane.plane_id in counts) or "Not generated")
        return [("Integration", [
            option(f + "pathline_seed_region", "Seed region", ("Inside segmentation", "segmentation"), ("Inside current contour", "contour")),
            option(f + 'pathline_release_mode', 'Particle release', ('Every phase', 'continuous'), ('Single batch', 'single')),
            option(f + "pathline_seed_distribution", "Seed distribution", ("Random", "random"), ("Uniform grid", "uniform")),
            number(f + "pathline_grid_spacing_mm", "Grid spacing (mm)", .01, 1e4, visible=lambda v: not random(v)),
            option(f + "pathline_seed_mode", "Seed mode", ("Fixed count", "fixed"), ("Ratio", "ratio"), visible=random),
            number(f + "pathline_max_seeds", "Seed count / limit", 1, 2000000, integer=True, visible=random),
            number(f + "pathline_seed_ratio", "Seed ratio", .0001, 1, visible=ratio),
            number(f + "pathline_min_seeds", "Minimum seeds", 1, 100000, integer=True, visible=ratio),
            info, Field(f + "pathline_integration_step_mm", "Integration step (mm or auto)", "optional_positive"),
            number(f + "pathline_max_steps", "Maximum steps", 1, 200000, integer=True),
            number(f + "pathline_terminal_speed", "Integration terminal speed (m/s)"),
            number(f + "pathline_rng_seed", "Random seed", -2147483647, 2147483647, integer=True, visible=random),
            number(f + "pathline_temporal_cache_mb", "Temporal cache (MiB)", 0, 8192),
        ]), ("Display", [
                         option(f + "pathline_display_style", "Display style", ("Particles", "particles"), ("Particles + short trails", "trails"), ("Full history", "history")),
                         option(f + 'pathline_head_style', 'Particle head', ('Dot', 'dot'), ('Arrow', 'arrow'), visible=lambda v: v[f + 'pathline_display_style'] != 'history'),
                         number(f + 'pathline_arrow_length_mm', 'Arrow length (mm)', .1, 1000., visible=lambda v: v[f + 'pathline_display_style'] != 'history' and v[f + 'pathline_head_style'] == 'arrow'),
                         number(f + "pathline_display_min_speed_cm_s", "Minimum display speed (cm/s)"),
                         number(f + "pathline_trail_duration_ms", "Trail duration (ms)", .001, 1e6, visible=lambda v: v[f + "pathline_display_style"] == "trails"),
                         number(f + 'pathline_trail_length_mm', 'Maximum trail length (mm)', 0, 10000, visible=lambda v: v[f + 'pathline_display_style'] == 'trails'),
                         number(f + 'pathline_visible_seed_fraction', 'Visible seed fraction', .001, 1.),
                         number(f + "pathline_tube_radius", "Tube radius (mm)", .001, 1e4, visible=lambda v: v[f + "pathline_display_style"] == "history"),
                         option(f + "pathline_color_mode", "Color mode", ("Random per plane", "random_per_plane"), ("Per plane", "per_plane"), ("Per group", "per_group"), ("Fixed color", "uniform"), ("Velocity magnitude", "velocity"), ("Particle age", "age"), ("Tracked lifetime", "lifetime"), ("Direction (LR / AP / FH)", "direction")),
                         Field(f + "pathline_color", "Uniform color", "color", visible=lambda v: v[f + "pathline_color_mode"] == "uniform")])]
    if action == StepId.COMPUTE_PWV:
        foot = lambda v: v[w + "transit_time_method"] == "foot_to_foot"
        tangent = lambda v: foot(v) and v[w + "foot_method"] == "tangent"
        xcorr = lambda v: v[w + "transit_time_method"] == "cross_correlation"
        return [
            ("Groups", [Field(w + "groups", "PWV groups", "groups")]),
            ("Path / planes", [number(w + "plane_interval_mm", "Plane interval (mm)", .1),
                               number(w + "start_distance", "Start distance (mm)"), number(w + "end_distance", "End distance (mm)"),
                               number(w + "smoothing_window", "Path smoothing window", 1, 100001, integer=True),
                               number(w + "smoothing_polyorder", "Path smoothing order", 0, 100, integer=True),
                               number(w + "inter_time", "Path interpolation factor", 1, 1000, integer=True),
                               number(w + "minimum_valid_planes", "Minimum valid planes", 2, 100000, integer=True)]),
            ("Transit time", [Field(w + "waveform_key", "Waveform"),
                              option(w + "transit_time_method", "Method", ("Foot-to-foot", "foot_to_foot"), ("Cross-correlation", "cross_correlation")),
                              option(w + "foot_method", "Foot method", ("Tangent", "tangent"), ("Threshold", "threshold"), visible=foot),
                              number(w + "foot_savgol_window", "Foot smoothing window", 1, 100001, integer=True, visible=foot),
                              number(w + "foot_savgol_polyorder", "Foot smoothing order", 0, 100, integer=True, visible=foot),
                              number(w + "foot_threshold_percent", "Foot threshold (%)", 0, 100, visible=lambda v: foot(v) and not tangent(v)),
                              option(w + "xcorr_window", "Correlation window", ("Full cycle", "full"), ("Upstroke", "upstroke"), visible=xcorr),
                              number(w + "xcorr_interp_factor", "Correlation interpolation", 1, 1000, integer=True, visible=xcorr),
                              flag(w + "allow_cycle_wrap", "Allow cycle wrap")]),
            ("Display / output", [flag(w + "scene_visible", "Show PWV planes"),
                                  Field(w + "scene_color", "Plane color", "color", visible=lambda v: v[w + "scene_visible"]),
                                  Field(w + "plot_color", "Waveform color", "color"), Field(w + "fit_color", "Fit color", "color"),
                                  number(w + "plot_dpi", "Plot DPI", 72, 1200, integer=True)]),
        ]
    if action == "render":
        bars = []
        for key, label, value, lo, hi in [("width", "Width", .08, .01, 1), ("height", "Height", .65, .05, 1),
                                         ("stack_gap", "Gap", .03, 0, 1), ("position_x", "X", .87, 0, .98),
                                         ("position_y", "Y", .15, 0, .95), ("title_font_size", "Title font", 14, 1, 100),
                                         ("label_font_size", "Label font", 11, 1, 100)]:
            field = number("render_settings.shared_colorbar_bar_cfg." + key, label, lo, hi, integer="font" in key)
            field.default = value
            bars.append(field)
        return [("Colorbar layout", bars)]
    return []


def action_sections(action, ws):
    from .settings_layout import compact_action_sections
    sections = _action_sections(action, ws)
    if action == StepId.GENERATE_PLANES:
        fields = sections[0][1]
        method = fields[0]
        method.label = "Placement method"
        method.choices += (("From coordinate file", "coordinate_file"),)
        from_file = lambda values: values[method.key] == "coordinate_file"
        for field in fields[1:]:
            condition = field.visible
            field.visible = lambda values, condition=condition: not from_file(values) and (condition is None or condition(values))
        mapping = option("plane_gen_params.import_mode", "Coordinates", ("World (mm)", "world"),
                         ("Local (mm)", "local"), ("Relative centerline", "path_relative"),
                         ("Restore saved results (same case)", "restore"), visible=from_file)
        mapping.help = ("World: retain coordinates in a shared registered frame. Local: retain local physical positions. "
                        "Relative centerline: map along corresponding target centerlines by group and path order. "
                        "Restore saved results: use planes.json from this case to recover its contours and recompute measurements.")
        fields[1:1] = [
            Field("plane_gen_params.positions_file", "Plane positions file", "positions_file", visible=from_file,
                  help="Choose a coordinate JSON. Running this step replaces current planes with its positions and normals."),
            mapping,
        ]
    return compact_action_sections(action, sections)


def input_values(ws):
    saved = ws.input_state.metadata.get("gui_input_parameters")
    return normalize_input_parameters(saved if saved is not None else {
        "resolution": ws.resolution, "venc": ws.venc,
        "spatial_order": ws.spatial_order, "venc_order": ws.venc_order,
    })


class ActionSettingsDialog(QtWidgets.QDialog):
    """Own draft values only. Callers publish values after Accepted."""

    def __init__(self, title, sections, workspace, defaults, parent=None, *, run_label="Save and run", auxiliary=()):
        super().__init__(parent)
        self.setWindowTitle(title + " settings")
        self.setMinimumWidth(480)
        self.resize(620, 520)
        self.workspace = workspace
        self.fields = [field for _, fields in sections for field in fields]
        self._input_settings = any(field.key.startswith("input.") for field in self.fields)
        if self._input_settings:
            self.setMinimumWidth(720)
            self.resize(860, 740)
        if any(field.kind == "plane_rules" for field in self.fields):
            self.resize(800, 540)
        elif any(field.key == "pwv_params.groups" for field in self.fields):
            self.resize(660, 480)
        self.controls = {}
        self.rows = {}
        self.forms = {}
        self._pages = {}
        self._auto_height = None
        self.run_requested = False
        self.operation = None
        self._initial = self._read_workspace(workspace)
        self._defaults = self._read_workspace(defaults)
        self._mask_memory = copy.deepcopy(workspace.input_state.metadata.get("gui_phase_unwrap_masks", {}))
        self._mask_method = None
        self._model_backend = None
        self._model_presets = set()
        layout = QtWidgets.QVBoxLayout(self)
        if self._input_settings:
            source = str(workspace.paths.flow_path or "No source loaded")
            group = str(workspace.input_state.metadata.get("source_group") or "/")
            context = QtWidgets.QLabel(f"Source: {source}\nData group: {group}")
            context.setTextFormat(QtCore.Qt.PlainText)
            context.setWordWrap(True)
            layout.addWidget(context)
        self.tabs = QtWidgets.QTabWidget()
        layout.addWidget(self.tabs)
        nested_tabs = {}
        for title, fields in sections:
            target_tabs = self.tabs
            parts = title.split("::")
            for depth, group in enumerate(parts[:-1], 1):
                prefix = tuple(parts[:depth])
                if prefix not in nested_tabs:
                    nested_tabs[prefix] = QtWidgets.QTabWidget()
                    target_tabs.addTab(nested_tabs[prefix], group)
                target_tabs = nested_tabs[prefix]
            title = parts[-1]
            page = QtWidgets.QWidget()
            form = QtWidgets.QFormLayout(page)
            form.setFieldGrowthPolicy(QtWidgets.QFormLayout.AllNonFixedFieldsGrow)
            form.setLabelAlignment(QtCore.Qt.AlignLeft | QtCore.Qt.AlignVCenter)
            if self._input_settings:
                form.setRowWrapPolicy(QtWidgets.QFormLayout.WrapAllRows)
            elif any(field.key.startswith(("plane_gen_params.", "pwv_params.")) for field in fields):
                form.setRowWrapPolicy(QtWidgets.QFormLayout.WrapLongRows)
            section_keys = {field.key for field in fields}
            if "streamline_params.pathline_display_style" in section_keys or "streamline_params.grid_spacing_mm" in section_keys:
                presets = QtWidgets.QComboBox()
                presets.addItem("Choose a look…", {})
                if "streamline_params.pathline_display_style" in section_keys:
                    for name, head, fraction, length, duration in (
                        ("Short dots", "dot", .10, 0., 100.), ("Sparse arrows", "arrow", .025, 9., 35.),
                        ("Long comets", "dot", .10, 32., 110.), ("Dense arrows", "arrow", .15, 14., 65.)):
                        presets.addItem(name, dict(pathline_display_style="trails", pathline_head_style=head,
                            pathline_visible_seed_fraction=fraction, pathline_trail_length_mm=length,
                            pathline_trail_duration_ms=duration, pathline_arrow_length_mm=3.))
                else:
                    voxel = min(workspace.resolution)
                    for spacing, diameter in ((4., .20), (3., .10), (2., .10)):
                        name = f"{spacing:g}× spacing · {diameter:g}× diameter"
                        presets.addItem(name, dict(seed_distribution="uniform",
                            grid_spacing_mm=0. if spacing == 3 else spacing * voxel,
                            display_style="voxel_tubes", tube_diameter_voxels=diameter))
                presets.activated.connect(lambda index, box=presets: self._apply_flow_preset(box, index))
                form.addRow("Preset", presets)
            if "streamline_params.pathline_integration_step_mm" in section_keys:
                fine = QtWidgets.QPushButton("Sample every ½ voxel")
                fine.setToolTip("Save more RK4 positions along each trajectory. Sets the output step to half the smallest voxel spacing and allows at least 4096 samples.")
                fine.clicked.connect(self._set_fine_pathline_sampling)
                form.addRow("Curve sampling", fine)
            for field in fields:
                control, widget = self._make_control(field)
                control.setObjectName(field.key)
                if field.kind in {"plane_rules", "groups"}:
                    form.addRow(widget)
                else:
                    form.addRow(compact_label(field.label), widget)
                    bind_help(form, widget, field.help or parameter_help(field.key, field.label, control.toolTip()))
                self.controls[field.key] = control
                self.rows[field.key] = widget
                self.forms[field.key] = form
            if any(field.key == "input.venc_order" for field in fields):
                from .input_calibration import source_channel_help
                for key in ("input.spatial_order", "input.venc_order"):
                    widget = self.rows[key]
                    bind_help(form, widget, parameter_help(key, key.rsplit(".", 1)[-1])+"\n\n"+source_channel_help(workspace))
                self.input_mapping_preview = QtWidgets.QLabel()
                self.input_mapping_preview.setWordWrap(True)
                self.input_mapping_preview.setTextFormat(QtCore.Qt.RichText)
                self.input_mapping_preview.setTextInteractionFlags(QtCore.Qt.TextSelectableByMouse)
                self.input_mapping_preview.setStyleSheet("background: #eef5f2; padding: 8px;")
                form.addRow(self.input_mapping_preview)
            if any(field.key == "derived_params.rho" for field in fields):
                available = workspace.source_sigma is not None or workspace.source_tke_array is not None
                notice = QtWidgets.QLabel("TKE: source data available" if available else "TKE: unavailable; skipped when source data are missing")
                notice.setWordWrap(True)
                form.addRow(notice)
            scroll = QtWidgets.QScrollArea()
            scroll.setWidgetResizable(True)
            scroll.setFrameShape(QtWidgets.QFrame.NoFrame)
            scroll.setWidget(page)
            index = target_tabs.addTab(scroll, title)
            self._pages[target_tabs, index] = fields
        self.tabs.tabBar().setVisible(self.tabs.count() > 1)
        self.error = QtWidgets.QLabel()
        self.error.setWordWrap(True)
        self.error.setStyleSheet("color: #a12622")
        layout.addWidget(self.error)
        if auxiliary:
            row = QtWidgets.QHBoxLayout()
            for label, operation in auxiliary:
                button = QtWidgets.QPushButton(label)
                button.clicked.connect(lambda checked=False, op=operation: self._choose_operation(op))
                row.addWidget(button)
            layout.addLayout(row)
        buttons = SemanticButtonBox()
        self.defaults_button = buttons.addButton("Restore applied values" if self._input_settings else "Restore defaults", QtWidgets.QDialogButtonBox.ResetRole)
        self.defaults_button.clicked.connect(lambda: self.set_values(self._defaults))
        buttons.addButton(QtWidgets.QDialogButtonBox.Cancel).clicked.connect(self.reject)
        save = buttons.addButton("Save for next reload" if self._input_settings else "Save", QtWidgets.QDialogButtonBox.AcceptRole)
        save.setDefault(True)
        save.clicked.connect(self.accept)
        if run_label:
            self.run_button = buttons.addButton(run_label, QtWidgets.QDialogButtonBox.ActionRole)
            self.run_button.setEnabled(bool(workspace.data_loaded))
            self.run_button.clicked.connect(self._save_and_run)
        layout.addWidget(buttons)
        self.set_values(self._initial)
        self.tabs.currentChanged.connect(self._settings_page_changed)
        for nested in self.tabs.findChildren(QtWidgets.QTabWidget):
            nested.currentChanged.connect(self._settings_page_changed)
        for control in self.controls.values():
            if self._input_settings:
                control.changed.connect(self._update_input_mapping)
            elif isinstance(control, QtWidgets.QLineEdit):
                control.textChanged.connect(self._update_visibility)
            elif hasattr(getattr(control, 'selectionChanged', None), 'connect'):
                control.selectionChanged.connect(self._update_visibility)
            elif isinstance(control, QtWidgets.QComboBox):
                control.currentIndexChanged.connect(self._update_visibility)
            elif isinstance(control, QtWidgets.QCheckBox):
                control.toggled.connect(self._update_visibility)
            elif isinstance(control, QtWidgets.QListWidget):
                control.itemChanged.connect(self._update_visibility)
            elif isinstance(control, (QtWidgets.QSpinBox, QtWidgets.QDoubleSpinBox)):
                control.valueChanged.connect(self._update_visibility)

    def _read_workspace(self, ws):
        values = {}
        for field in self.fields:
            if field.key.startswith("input."):
                value = input_values(ws)[field.key.split(".")[1]]
            elif field.kind == "groups":
                value = [{"name": group.name, "labels": list(group.labels)} for group in ws.pwv_params.groups]
            else:
                value = _get(ws, field.key, field.default)
                layer = {"derived_params.pressure_gradient_layer_opacity": "pressure_gradient_volume",
                         "derived_params.relative_pressure_layer_opacity": "relative_pressure_volume"}.get(field.key)
                if layer:
                    value = next((obj.opacity for obj in ws.scene_objects.values() if obj.data_key == layer), value)
            values[field.key] = value
        return values

    def _make_control(self, field):
        if field.kind == "device":
            from .segmentation_devices import SegmentationDeviceSelector
            control = SegmentationDeviceSelector()
        elif field.kind == "info":
            control = QtWidgets.QLabel()
            control.setWordWrap(True)
        elif field.kind in {"input_triplet", "input_order"}:
            from .input_calibration import InputTripletEditor
            control = InputTripletEditor(field.key.split(".")[1])
        elif field.kind in {"choice", "model"}:
            control = QtWidgets.QComboBox()
            control.setEditable(field.kind == "model")
            for label, value in field.choices:
                control.addItem(label, value)
            if field.key in {"streamline_params.seed_region", "streamline_params.pathline_seed_region"}:
                segmentation = any(mask is not None for mask in (self.workspace.segmask_binary, self.workspace.segmask_raw, self.workspace.segmask_3d))
                contour = bool(self.workspace.planes) and (segmentation or any(
                    getattr(plane, "roi_edit_operations", {}) or getattr(plane, "roi_polygon_uv_mm", [])
                    for plane in self.workspace.planes))
                available = {"fov": True, "segmentation": segmentation,
                             "noise_free": self.workspace.pcmra_render_mask is not None, "contour": contour}
                for index in range(control.count()):
                    item = control.model().item(index)
                    if not available[control.itemData(index)]:
                        item.setEnabled(False)
                        item.setToolTip("Load or generate the corresponding segmentation, noise mask, or plane contour first")
        elif field.kind == "checklist":
            control = QtWidgets.QListWidget()
            control.setSelectionMode(QtWidgets.QAbstractItemView.NoSelection)
            control.setMinimumHeight(220)
            control.setMaximumHeight(280)
            for label, value in field.choices:
                item = QtWidgets.QListWidgetItem(label, control)
                item.setData(QtCore.Qt.UserRole, value)
                item.setFlags(item.flags() | QtCore.Qt.ItemIsUserCheckable)
                item.setCheckState(QtCore.Qt.Unchecked)
        elif field.kind == "bool":
            control = QtWidgets.QCheckBox()
        elif field.kind in {"int", "float"}:
            compact_memory = field.key.endswith(('_gpu_memory_limit_gb', '_ram_memory_limit_gb'))
            if field.key == "streamline_params.grid_spacing_mm":
                has_grid = self.workspace.data_loaded or self.workspace.flow_raw is not None
                resolution = self.workspace.resolution if has_grid else ()
                control = _SeedSpacingSpinBox(resolution)
            elif field.key == "streamline_params.tube_radius":
                control = _VoxelSpinBox(min(self.workspace.resolution) / 2.)
            else:
                control = (QtWidgets.QSpinBox() if field.kind == "int" else
                           _RatioSpinBox() if compact_memory else QtWidgets.QDoubleSpinBox())
            if field.kind == "float":
                control.setDecimals(4)
                control.setSingleStep(1. if compact_memory else .01)
            control.setRange(field.minimum, field.maximum)
            if field.key == "derived_params.plane_metric_worker_limit":
                control.setSpecialValueText(f"System CPU count ({available_cpu_threads()})")
        elif field.kind == "json":
            control = QtWidgets.QPlainTextEdit()
            control.setMaximumHeight(90)
            control.setPlaceholderText('{"aorta": 1}')
        elif field.kind == "positions_file":
            control = QtWidgets.QLineEdit()
            control.setPlaceholderText("Choose a plane coordinate JSON")
            control.setClearButtonEnabled(True)
            widget = QtWidgets.QWidget()
            row = QtWidgets.QHBoxLayout(widget)
            row.setContentsMargins(0, 0, 0, 0)
            row.addWidget(control, 1)
            choose = QtWidgets.QPushButton("Choose…")
            def choose_file():
                path, _ = QtWidgets.QFileDialog.getOpenFileName(
                    self, "Plane positions file", control.text(), "Plane coordinates (*.json)")
                if path:
                    control.setText(path)
                    results = self.workspace.paths.output_dir
                    if results and Path(path).resolve() == Path(results, "planes.json").resolve():
                        mapping = self.controls["plane_gen_params.import_mode"]
                        mapping.setCurrentIndex(mapping.findData("restore"))
            choose.clicked.connect(choose_file)
            row.addWidget(choose)
            return control, widget
        elif field.kind == "plane_file":
            control = QtWidgets.QLineEdit()
            control.setReadOnly(True)
            control.setPlaceholderText("Default plan")
            widget = QtWidgets.QWidget()
            layout = QtWidgets.QHBoxLayout(widget)
            layout.setContentsMargins(0, 0, 0, 0)
            layout.addWidget(control, 1)
            from ..config import default_config_dir
            defaults = QtWidgets.QPushButton("Load standard")
            defaults.setObjectName("plane_plan_defaults")
            defaults.clicked.connect(lambda: self._load_plane_rules_source(
                str(default_config_dir() / "plane_plans" / "default.json")))
            layout.addWidget(defaults)
            load = QtWidgets.QPushButton("Load…")
            save = QtWidgets.QPushButton("Save…")
            load.clicked.connect(self._load_plane_config)
            save.clicked.connect(self._save_plane_config)
            layout.addWidget(load)
            layout.addWidget(save)
            return control, widget
        elif field.kind == "plane_rules":
            control = QtWidgets.QTableWidget(0, 7)
            control.setHorizontalHeaderLabels(["Vessel", "Planes", "Spacing ratio", "Flow roots", "Layout", "", "Placement"])
            control.verticalHeader().hide()
            header = control.horizontalHeader()
            header.setSectionResizeMode(QtWidgets.QHeaderView.ResizeToContents)
            header.setSectionResizeMode(1, QtWidgets.QHeaderView.Fixed)
            header.setSectionResizeMode(5, QtWidgets.QHeaderView.Fixed)
            header.setSectionResizeMode(6, QtWidgets.QHeaderView.Stretch)
            control.setColumnWidth(1, 80)
            control.setColumnWidth(5, 65)
            control.itemDoubleClicked.connect(lambda item: self._edit_label_rule(control, item.row()) if item.column() == 6 else None)
            control.setWordWrap(False)
            control.setContextMenuPolicy(QtCore.Qt.CustomContextMenu)
            control.customContextMenuRequested.connect(lambda point: self._plane_plan_context_menu(control, point))
            control.setMinimumHeight(220)
            control.horizontalHeader().setMinimumSectionSize(64)
            control.setToolTip("Landmark plans use explicit anatomical junctions or path levels. Unavailable positions are omitted and recorded as QC errors; processing continues. Zero disables a label.")
        elif field.kind == "groups":
            control = QtWidgets.QTableWidget(0, 2)
            control.setHorizontalHeaderLabels(["Group", "Vessels"])
            control.horizontalHeader().setSectionResizeMode(QtWidgets.QHeaderView.Stretch)
            control.setFixedHeight(142)
            widget = QtWidgets.QWidget()
            layout = QtWidgets.QVBoxLayout(widget)
            layout.setContentsMargins(0, 0, 0, 0)
            layout.addWidget(control)
            row = QtWidgets.QHBoxLayout()
            add = QtWidgets.QPushButton("Add group")
            remove = QtWidgets.QPushButton("Remove selected")
            remove.setEnabled(False)
            control.itemSelectionChanged.connect(lambda: remove.setEnabled(bool(control.selectedItems())))
            choose = QtWidgets.QPushButton("Add vessels…")
            choose.setEnabled(self.workspace.has_segmentation())
            choose.clicked.connect(lambda: self._choose_group_vessels(control, add=True))
            control.cellDoubleClicked.connect(lambda _row, column: self._choose_group_vessels(control)
                                               if column == 1 and choose.isEnabled() else None)
            add.setVisible(not choose.isEnabled())
            row.addWidget(choose)
            def add_group():
                index = control.rowCount()
                control.insertRow(index)
                control.setCurrentCell(index, 0)
            add.clicked.connect(add_group)
            remove.clicked.connect(lambda: self._remove_groups(control))
            row.addWidget(add)
            row.addWidget(remove)
            layout.addLayout(row)
            return control, widget
        else:
            control = QtWidgets.QLineEdit()
        if field.kind in {"model", "checkpoint"}:
            widget = QtWidgets.QWidget()
            row = QtWidgets.QHBoxLayout(widget)
            row.setContentsMargins(0, 0, 0, 0)
            row.addWidget(control, 1)
            browse = QtWidgets.QPushButton("Browse…")
            browse.clicked.connect(lambda: self._browse(field))
            row.addWidget(browse)
            return control, widget
        return control, control

    def _load_plane_config(self, *_args):
        field = self.controls["plane_gen_params.label_rules_file"]
        source, _ = QtWidgets.QFileDialog.getOpenFileName(self, "Load plane config", field.text(), "JSON (*.json)")
        if not source:
            return
        self._load_plane_rules_source(source)

    def _load_plane_rules_source(self, source):
        if not source:
            return
        field = self.controls["plane_gen_params.label_rules_file"]
        try:
            rules = load_plane_rules_file(source)
            self._populate_plane_rules(self.controls["plane_gen_params.label_rules"], rules)
            field.setText(str(Path(source).resolve()))
            self.error.clear()
            self._update_visibility()
        except (OSError, ValueError, TypeError) as exc:
            self.error.setText(str(exc))

    def _save_plane_config(self, *_args):
        field = self.controls["plane_gen_params.label_rules_file"]
        destination, _ = QtWidgets.QFileDialog.getSaveFileName(self, "Save shared plane config", field.text(), "JSON (*.json)")
        if not destination:
            return
        try:
            rule_field = next(f for f in self.fields if f.kind == "plane_rules")
            saved = save_plane_rules_file(destination, self._raw_value(rule_field))
            field.setText(saved)
            self.error.clear()
        except (OSError, ValueError, TypeError) as exc:
            self.error.setText(str(exc))

    def _populate_plane_rules(self, table, rules):
        from ..plane_rules import default_label_placements
        rules = dict(rules)
        for name, value in self.workspace.skeleton_params.label_map.items():
            if int(value) > 0 and name not in rules and str(value) not in rules:
                placements = default_label_placements(name)
                rules[name] = ({"plane_count": 0, "plane_mode": "landmark", "placements": placements}
                               if placements else {"plane_count": 0})
        table.setRowCount(len(rules))
        for row, (name, raw_rule) in enumerate(rules.items()):
            rule = normalize_label_plane_rules({name: raw_rule})[name]
            item = QtWidgets.QTableWidgetItem(name)
            item.setFlags(item.flags() & ~QtCore.Qt.ItemIsEditable)
            item.setData(QtCore.Qt.UserRole, rule)
            table.setItem(row, 0, item)
            count = QtWidgets.QSpinBox()
            count.setRange(-1, 100000)
            count.setToolTip("0 disables this label; -1 places all planes that fit the selected mode.")
            count.setValue(rule["plane_count"])
            table.setCellWidget(row, 1, count)
            ratio = _RatioSpinBox()
            ratio.setDecimals(12)
            ratio.setSingleStep(.01)
            ratio.setRange(.000000000001, 1)
            ratio.setValue(rule["spacing_ratio"])
            count.valueChanged.connect(lambda n, widget=ratio: widget.setValue(1 / 3 if n == 2 else .3))
            table.setCellWidget(row, 2, ratio)
            combo = QtWidgets.QComboBox()
            combo.addItem("Not used (landmark plan)", None)
            combo.addItem("Inflow roots (all entries)", "inflow")
            combo.addItem("Outflow roots (all exits)", "outflow")
            combo.setCurrentIndex(combo.findData(rule.get("main_path")))
            table.setCellWidget(row, 3, combo)
            mode = QtWidgets.QComboBox()
            for title, value in (("Connections / path plan", "landmark"), ("Fixed step", "fixed_step"), ("Uniform", "uniform"),
                                 ("From junction", "anchored_offset"), ("Evenly spaced (legacy)", "count"),
                                 ("Fixed spacing (legacy)", "distance")):
                mode.addItem(title, value)
            mode.setCurrentIndex(mode.findData(rule["plane_mode"]))
            def refresh_mode(_index=0, mode=mode, combo=combo, ratio=ratio, count=count):
                landmark = mode.currentData() == "landmark"
                combo.setEnabled(not landmark)
                ratio.setEnabled(not landmark)
                count.setReadOnly(landmark)
                count.setButtonSymbols(QtWidgets.QAbstractSpinBox.NoButtons if landmark else QtWidgets.QAbstractSpinBox.UpDownArrows)
                if landmark:
                    combo.setCurrentIndex(0)
                    count.setToolTip("Declared planes per resolved path. Use Edit to change or disable placement rules.")
                elif combo.currentData() is None:
                    combo.setCurrentIndex(1)
            mode.currentIndexChanged.connect(refresh_mode)
            refresh_mode()
            table.setCellWidget(row, 4, mode)
            mode.setSizeAdjustPolicy(QtWidgets.QComboBox.AdjustToMinimumContentsLengthWithIcon)
            mode.setMinimumContentsLength(12)
            parameters = QtWidgets.QPushButton("Edit…")
            parameters.clicked.connect(lambda checked=False, target=row: self._edit_label_rule(table, target))
            table.setCellWidget(row, 5, parameters)
            summary = QtWidgets.QTableWidgetItem()
            summary.setFlags(summary.flags() & ~QtCore.Qt.ItemIsEditable)
            table.setItem(row, 6, summary)
            mode.currentIndexChanged.connect(lambda *_args, target=table: self._refresh_plane_plan_table(target))
            count.valueChanged.connect(lambda *_args, target=table: self._refresh_plane_plan_table(target))
        self._refresh_plane_plan_table(table)

    def _plane_plan_context_menu(self, table, point):
        menu = QtWidgets.QMenu(table)
        show_layout = menu.addAction("Show layout controls")
        show_layout.setCheckable(True)
        show_layout.setChecked(bool(table.property("show_layout_controls")))
        if menu.exec(table.viewport().mapToGlobal(point)) == show_layout:
            table.setProperty("show_layout_controls", show_layout.isChecked())
            self._refresh_plane_plan_table(table)

    def _refresh_plane_plan_table(self, table):
        from .landmark_editor import placement_summary
        legacy = bool(table.property("show_layout_controls"))
        for row in range(table.rowCount()):
            if table.cellWidget(row, 4) is None or table.item(row, 6) is None:
                continue
            mode = table.cellWidget(row, 4).currentData()
            legacy |= mode != "landmark"
            rule = dict(table.item(row, 0).data(QtCore.Qt.UserRole) or {})
            rule.update(plane_mode=mode, plane_count=table.cellWidget(row, 1).value())
            summary = placement_summary(rule)
            table.item(row, 6).setText(summary)
            table.item(row, 6).setToolTip(summary + "\nDouble-click or use Edit plan to change anchors and positions.")
        table.setColumnHidden(2, not legacy)
        table.setColumnHidden(3, not legacy)
        table.setColumnHidden(4, not legacy)

    def _edit_label_rule(self, table, row):
        item = table.item(row, 0)
        rule = dict(item.data(QtCore.Qt.UserRole))
        rule.update(plane_count=table.cellWidget(row, 1).value(), spacing_ratio=table.cellWidget(row, 2).value(),
                    main_path=table.cellWidget(row, 3).currentData(), plane_mode=table.cellWidget(row, 4).currentData())
        if rule["plane_mode"] == "landmark":
            self._edit_landmark_rule(table, row, rule)
            return
        draft = copy.copy(self.workspace)
        draft.plane_gen_params = copy.copy(self.workspace.plane_gen_params)
        global_values = {field.key.split(".", 1)[1]: self._raw_value(field) for field in self.fields
                         if field.key.startswith("plane_gen_params.") and field.kind not in {"plane_rules", "plane_file"}}
        for key, value in rule.items():
            if hasattr(draft.plane_gen_params, key):
                setattr(draft.plane_gen_params, key, global_values.get(key, getattr(draft.plane_gen_params, key))
                        if value is None else value)
        fields = [copy.copy(field) for _, group in _action_sections(StepId.GENERATE_PLANES, draft) for field in group
                  if field.kind not in {"plane_rules", "plane_file"} and not field.key.endswith(".plane_count")]
        fields[0].choices = tuple(pair for pair in fields[0].choices if pair[1] != "by_label")
        defaults = copy.copy(draft)
        defaults.plane_gen_params = copy.copy(draft.plane_gen_params)
        default_rule = normalize_label_plane_rules({item.text(): {"plane_count": rule["plane_count"]}})[item.text()]
        for key, value in default_rule.items():
            if hasattr(defaults.plane_gen_params, key):
                setattr(defaults.plane_gen_params, key, global_values.get(key, getattr(self.workspace.plane_gen_params, key))
                        if value is None else value)
        dialog = ActionSettingsDialog(item.text() + " planes", [("Parameters", fields)], draft, defaults,
                                      self, run_label="")
        try:
            if dialog.exec() != QtWidgets.QDialog.Accepted:
                return
            for key, value in dialog.values().items():
                key = key.split(".", 1)[1]
                rule[key] = None if default_rule.get(key, "explicit") is None and value == global_values.get(key) else value
            rule = normalize_label_plane_rules({item.text(): rule})[item.text()]
            item.setData(QtCore.Qt.UserRole, rule)
            table.cellWidget(row, 2).setValue(rule["spacing_ratio"])
            table.cellWidget(row, 4).setCurrentIndex(table.cellWidget(row, 4).findData(rule["plane_mode"]))
        finally:
            dialog.deleteLater()

    def _edit_landmark_rule(self, table, row, rule):
        from .landmark_editor import LandmarkPlanDialog
        item = table.item(row, 0)
        rule.pop("main_path", None)
        if not rule.get("placements"):
            from ..plane_rules import default_label_placements
            rule["placements"] = default_label_placements(item.text())
        dialog = LandmarkPlanDialog(item.text(), rule, self)
        try:
            if dialog.exec() == QtWidgets.QDialog.Accepted:
                normalized = dialog.rule
                item.setData(QtCore.Qt.UserRole, normalized)
                table.cellWidget(row, 1).setValue(normalized["plane_count"])
                self._refresh_plane_plan_table(table)
        finally:
            dialog.deleteLater()

    def _choose_group_vessels(self, table, *, add=False):
        row = -1 if add else table.currentRow()
        item = table.item(row, 1) if row >= 0 else None
        label_map = self.workspace.label_params.label_map
        names = {int(value): name for name, value in label_map.items()}
        tokens = re.split(r"[,;+\s]+", item.text()) if item else []
        checked = set(PwvParams._coerce_labels(tokens, label_map))
        present = set(self.workspace.unique_labels())
        dialog = QtWidgets.QDialog(self)
        dialog.setWindowTitle("Choose PWV vessels")
        layout = QtWidgets.QVBoxLayout(dialog)
        choices = QtWidgets.QListWidget(dialog)
        for label in sorted(present | checked):
            name = names.get(label, str(label))
            entry = QtWidgets.QListWidgetItem(name if label in present else f"{name} (absent)", choices)
            entry.setData(QtCore.Qt.UserRole, label)
            entry.setCheckState(QtCore.Qt.Checked if label in checked else QtCore.Qt.Unchecked)
        layout.addWidget(choices)
        buttons = QtWidgets.QDialogButtonBox(
            QtWidgets.QDialogButtonBox.Ok | QtWidgets.QDialogButtonBox.Cancel)
        buttons.accepted.connect(dialog.accept)
        buttons.rejected.connect(dialog.reject)
        layout.addWidget(buttons)
        if dialog.exec() != QtWidgets.QDialog.Accepted:
            return
        labels = [choices.item(i).data(QtCore.Qt.UserRole) for i in range(choices.count())
                  if choices.item(i).checkState() == QtCore.Qt.Checked]
        if not labels:
            return
        if row < 0:
            row = table.rowCount()
            table.insertRow(row)
        selected = [names.get(label, str(label)) for label in labels]
        if not table.item(row, 0) or not table.item(row, 0).text().strip():
            table.setItem(row, 0, QtWidgets.QTableWidgetItem(" + ".join(selected)))
        table.setItem(row, 1, QtWidgets.QTableWidgetItem(", ".join(selected)))
        table.setCurrentCell(row, 1)

    def _remove_groups(self, table):
        rows = {index.row() for index in table.selectedIndexes()}
        for row in sorted(rows or {table.currentRow()}, reverse=True):
            if row >= 0:
                table.removeRow(row)

    def _browse(self, field):
        if field.kind == "model":
            value = QtWidgets.QFileDialog.getExistingDirectory(self, "Select nnUNet model")
            if value:
                self.controls[field.key].setEditText(value)
        else:
            value, _ = QtWidgets.QFileDialog.getOpenFileName(self, "Select checkpoint", "", "Checkpoint (*.pth)")
            if value:
                path = Path(value)
                self.controls[field.key].setText(path.name)
                if path.parent.name.startswith("fold_"):
                    self.controls["segmentation.auto_model"].setEditText(str(path.parent.parent))

    def _set_fine_pathline_sampling(self):
        step = min(self.workspace.resolution) * .5
        self.controls["streamline_params.pathline_integration_step_mm"].setText(f"{step:.7g}")
        limit = self.controls["streamline_params.pathline_max_steps"]
        limit.setValue(max(4096, limit.value()))

    def _apply_flow_preset(self, box, index):
        for key, value in box.itemData(index).items():
            control = self.controls["streamline_params." + key]
            if isinstance(control, QtWidgets.QComboBox):
                control.setCurrentIndex(control.findData(value))
            else:
                control.setValue(value)
        box.setCurrentIndex(0)
        self._update_visibility()

    def set_values(self, values):
        for field in self.fields:
            control = self.controls[field.key]
            value = values[field.key]
            if field.key == "plane_gen_params.plane_mode" and values.get("plane_gen_params.positions_file"):
                value = "coordinate_file"
            blocker = QtCore.QSignalBlocker(control)
            if field.kind in {"input_triplet", "input_order"}:
                control.set_values(value)
            elif field.kind == "choice":
                if field.key == "phase_unwrap_params.method" and value not in {control.itemData(i) for i in range(control.count())}:
                    value = "lap4D"
                index = control.findData(value)
                control.setCurrentIndex(max(index, 0))
            elif field.kind == "model":
                control.setEditText(str(value or "auto"))
            elif field.kind == "device":
                control.setValue(value)
            elif field.kind == "checklist":
                chosen = set(value or [])
                for index in range(control.count()):
                    item = control.item(index)
                    item.setCheckState(QtCore.Qt.Checked if item.data(QtCore.Qt.UserRole) in chosen else QtCore.Qt.Unchecked)
            elif field.kind == "bool":
                control.setChecked(bool(value))
            elif field.kind in {"int", "float"}:
                control.setValue(value)
            elif field.kind == "json":
                control.setPlainText(str(value or ""))
            elif field.kind == "plane_rules":
                self._populate_plane_rules(control, value)
            elif field.kind == "groups":
                control.setRowCount(len(value))
                reverse = {int(v): k for k, v in self.workspace.label_params.label_map.items()}
                for row, group in enumerate(value):
                    control.setItem(row, 0, QtWidgets.QTableWidgetItem(group["name"]))
                    control.setItem(row, 1, QtWidgets.QTableWidgetItem(", ".join(str(reverse.get(x, x)) for x in group["labels"])))
            else:
                if isinstance(value, (list, tuple)):
                    value = ", ".join(f"{x:g}" if isinstance(x, (int, float)) else str(x) for x in value)
                control.setText("auto" if value is None else str(value))
            del blocker
        self._mask_method = None
        if "phase_unwrap_params.mask_source" in values:
            method = self.controls["phase_unwrap_params.method"].currentData()
            self._mask_memory[method] = values["phase_unwrap_params.mask_source"]
        self._model_backend = None
        self._update_visibility()
        self._update_input_mapping()

    def _update_input_mapping(self, *_args):
        if not hasattr(self, "input_mapping_preview") or len(self.controls) < 4:
            return
        from .input_calibration import input_mapping_html
        try:
            values = {key.split(".")[1]: control.text() for key, control in self.controls.items() if key.startswith("input.")}
            self.input_mapping_preview.setText(input_mapping_html(values))
        except (ValueError, TypeError) as exc:
            import html
            self.input_mapping_preview.setText("<b>Mapping unavailable</b><br>"+html.escape(str(exc)))

    def _raw_value(self, field):
        control = self.controls[field.key]
        if field.kind == 'device':
            return control.value()
        if field.kind == "choice":
            return control.currentData()
        if field.kind == "model":
            # An edited path must not inherit the previously selected item's data.
            index = control.currentIndex()
            return str(control.itemData(index) if index >= 0 and control.currentText() == control.itemText(index) else control.currentText()).strip() or "auto"
        if field.kind == "checklist":
            return [control.item(index).data(QtCore.Qt.UserRole) for index in range(control.count())
                    if control.item(index).checkState() == QtCore.Qt.Checked]
        if field.kind == "bool":
            return control.isChecked()
        if field.kind in {"int", "float"}:
            return control.value()
        if field.kind == "json":
            return control.toPlainText().strip()
        if field.kind == "plane_rules":
            rules = {}
            for row in range(control.rowCount()):
                item = control.item(row, 0)
                rule = dict(item.data(QtCore.Qt.UserRole) or {})
                rule["plane_count"] = control.cellWidget(row, 1).value()
                rule["plane_mode"] = control.cellWidget(row, 4).currentData()
                if rule["plane_mode"] != "landmark":
                    rule["spacing_ratio"] = control.cellWidget(row, 2).value()
                rule["main_path"] = control.cellWidget(row, 3).currentData()
                rules[item.text()] = rule
            return rules
        if field.kind == "groups":
            groups = []
            for row in range(control.rowCount()):
                name = control.item(row, 0)
                labels = control.item(row, 1)
                groups.append({"name": name.text().strip() if name else "",
                               "labels": [x.strip() for x in re.split(r"[,;+\s]+", labels.text() if labels else "") if x.strip()]})
            return groups
        return control.text().strip()

    def _settings_page_changed(self, *_args):
        if self._auto_height is None or self.height() == self._auto_height:
            self._auto_height = None
        self._update_visibility()

    def _update_visibility(self, *_args):
        self._update_masks()
        self._update_models()
        values = {field.key: self._raw_value(field) for field in self.fields}
        for field in self.fields:
            visible = field.visible is None or field.visible(values)
            form = self.forms[field.key]
            widget = self.rows[field.key]
            widget.setVisible(visible)
            label = form.labelForField(widget)
            if label is not None:
                label.setVisible(visible)
        if "plane_gen_params.positions_file" in self.controls:
            for (tabs, index), fields in self._pages.items():
                if all(field.key.startswith("plane_gen_params.") for field in fields):
                    tabs.setTabVisible(index, any(not self.rows[field.key].isHidden() for field in fields))
                    tabs.tabBar().setVisible(sum(tabs.isTabVisible(i) for i in range(tabs.count())) > 1)
            if all(field.key.startswith("plane_gen_params.") for field in self.fields) and self.width() in {620, 800}:
                file_mode = values["plane_gen_params.plane_mode"] == "coordinate_file"
                self.resize(620 if file_mode else 800, self.height())
        if self._auto_height is None or self.height() == self._auto_height:
            pages = self._pages.values()
            active = [fields for fields in pages if any(self.rows[field.key].isVisibleTo(self) for field in fields)]
            pages = active or pages
            height = max(sum(240 if field.kind == "plane_rules" else 192 if field.kind == "groups" else 240 if field.kind == "checklist" else 90 if field.kind == "json" else 32
                             for field in fields if not self.rows[field.key].isHidden()) for fields in pages)
            height = min(650, max(220, height + 125 + (32 if len(self._pages) > 1 else 0)))
            if self._input_settings:
                screen = self.screen()
                height = min(740, max(500, screen.availableGeometry().height()-100))
            self.resize(self.width(), height)
            self._auto_height = self.height()

    def _update_masks(self):
        method_control = self.controls.get("phase_unwrap_params.method")
        if method_control is None:
            return
        method = method_control.currentData()
        combo = self.controls["phase_unwrap_params.mask_source"]
        if method == self._mask_method:
            return
        if self._mask_method is not None:
            self._mask_memory[self._mask_method] = combo.currentData()
        sources = mask_sources_for_method(method)
        selected = self._mask_memory.get(method, "auto")
        try:
            selected = resolve_mask_source(method, selected)
        except ValueError:
            selected = sources[0]
        if selected == "segmask" and self.workspace.segmask_raw is None:
            selected = sources[0]
        blocker = QtCore.QSignalBlocker(combo)
        combo.clear()
        for source in sources:
            combo.addItem({"none": "None (whole volume)", "segmask": "Segmentation", "pcmra_std": "PC-MRA SD", "pcmra_mean": "PC-MRA mean"}[source], source)
            if source == "segmask":
                item = combo.model().item(combo.count() - 1)
                item.setEnabled(self.workspace.segmask_raw is not None)
                item.setToolTip("Generate or import a segmentation first" if self.workspace.segmask_raw is None else "Active segmentation")
        combo.setCurrentIndex(max(0, combo.findData(selected)))
        del blocker
        self._mask_method = method

    def _update_models(self):
        if 'segmentation.auto_model' not in self.controls or self._model_backend == 'nnUNet4D':
            return
        combo = self.controls["segmentation.auto_model"]
        value = self._raw_value(next(f for f in self.fields if f.key == "segmentation.auto_model"))
        if self._model_backend is not None and value in self._model_presets:
            value = "auto"
        resolver = resolve_nnunet_4d_model_folder
        try:
            resolved = str(resolver("auto"))
        except Exception:
            resolved = ""
        blocker = QtCore.QSignalBlocker(combo)
        combo.clear()
        combo.addItem("Automatic model", "auto")
        self._model_presets = {"auto"}
        if resolved and Path(resolved).is_dir():
            combo.addItem("Detected local model", resolved)
            self._model_presets.add(resolved)
        index = combo.findData(value)
        if index >= 0:
            combo.setCurrentIndex(index)
        else:
            combo.setEditText(value)
        del blocker
        self._model_backend = 'nnUNet4D'

    def values(self):
        values = dict(self._initial)
        for field in self.fields:
            if field.kind == "info":
                values.pop(field.key, None)
                continue
            if (field.visible is not None and self.rows[field.key].isHidden()
                    and field.key not in {"streamline_params.line_width", "streamline_params.tube_radius"}):
                continue
            value = self._raw_value(field)
            if field.key.endswith("seed_region") and self.workspace.data_loaded:
                combo = self.controls[field.key]
                if not combo.model().item(combo.currentIndex()).isEnabled():
                    raise ValueError("The selected seed region is unavailable; choose an available region first.")
            if field.kind == "optional_positive":
                value = None if value.lower() in {"", "auto", "none"} else float(value)
                if value is not None and (not math.isfinite(value) or value <= 0):
                    raise ValueError(field.label + " must be positive or auto.")
            elif field.kind == "range":
                if value.lower() in {"", "auto", "none"}:
                    value = None
                else:
                    value = [float(x.strip()) for x in value.split(",")]
                    if len(value) != 2 or not all(math.isfinite(x) for x in value) or value[0] >= value[1]:
                        raise ValueError(field.label + ": enter min, max with min < max.")
            elif field.kind == "color" and not (QtGui.QColor(value).isValid() or value in {"deepskyblue"}):
                # Matplotlib also accepts names Qt does not know.
                from matplotlib.colors import is_color_like
                if not is_color_like(value):
                    raise ValueError(field.label + ": invalid color.")
            elif field.kind == "plane_rules":
                value = normalize_label_plane_rules(value)
            elif field.kind == "json" and value:
                parsed = json.loads(value)
                if not isinstance(parsed, dict) or any(not isinstance(x, int) or isinstance(x, bool) or x < 0 for x in parsed.values()):
                    raise ValueError("Label map must be a JSON object of names to nonnegative integer ids.")
            values[field.key] = value
        if "input.resolution" in values:
            normalize_input_parameters({key.split(".")[1]: value for key, value in values.items()})
        if "plane_gen_params.positions_file" in values:
            if values["plane_gen_params.plane_mode"] == "coordinate_file":
                path = values["plane_gen_params.positions_file"]
                if not path:
                    raise ValueError("Choose a plane positions file.")
                if not Path(path).is_file():
                    raise ValueError("Plane positions file does not exist.")
                # The saved JSON path selects file placement across GUI, CLI and API.
                values["plane_gen_params.plane_mode"] = self._initial["plane_gen_params.plane_mode"]
            else:
                values["plane_gen_params.positions_file"] = ""
        if not values.get("plane_gen_params.positions_file") and values.get("plane_gen_params.plane_count") == 0:
            raise ValueError("Plane count must be positive, or -1 for all.")
        if "pwv_params.groups" in values:
            groups = values["pwv_params.groups"]
            names = [group["name"] for group in groups]
            if any(not group["name"] or not group["labels"] for group in groups) or len(set(names)) != len(names):
                raise ValueError("Each PWV group needs a unique name and at least one label.")
            parsed = PwvParams.from_dict({key.split(".")[1]: value for key, value in values.items() if key.startswith("pwv_params.")}, label_map=self.workspace.label_params.label_map)
            values["pwv_params.groups"] = [{"name": group.name, "labels": list(group.labels)} for group in parsed.groups]
        return values

    def accept(self):
        try:
            self.values()
        except (ValueError, TypeError) as exc:
            self.error.setText(str(exc))
            return
        super().accept()

    def _save_and_run(self):
        self.run_requested = True
        self.accept()
        if self.result() != QtWidgets.QDialog.Accepted:
            self.run_requested = False

    def _choose_operation(self, operation):
        self.operation = operation
        # Reset/revert act on existing results and discard parameter drafts.
        super().accept()


class ActionSettingsMixin:
    def _prepare_unwrap_action(self):
        params = self.workspace.phase_unwrap_params
        params.enabled = str(params.method or "").lower() not in {"", "none", "disabled"}

    def _attach_action_settings(self, button, action, run=None):
        button.setContextMenuPolicy(QtCore.Qt.CustomContextMenu)
        button.customContextMenuRequested.connect(lambda position: self._open_action_settings(action, run))
        button._settings_shortcut = QtGui.QShortcut(QtGui.QKeySequence("Shift+F10"), button)
        button._settings_shortcut.setContext(QtCore.Qt.WidgetShortcut)
        button._settings_shortcut.activated.connect(lambda: self._open_action_settings(action, run))
        button.setToolTip(button.toolTip() + "\nLeft-click to run; right-click or Shift+F10 for settings.")

    def _settings_sections(self, action):
        if isinstance(action, tuple):
            sections = []
            for key in action:
                name = {StepId.COMPUTE_PLANE_METRICS: "Plane metrics", StepId.COMPUTE_DERIVED_METRICS: "Derived",
                        StepId.GENERATE_STREAMLINES: "Streamlines", StepId.PLANE_STREAMLINES: "Pathlines",
                        StepId.GENERATE_SKELETON: "Skeleton", StepId.GENERATE_GRAPH: "Graph",
                        StepId.GENERATE_PLANES: "Planes", StepId.SEGMENT_AND_BGC: "Segment & BGC",
                        StepId.REMOVE_NOISE: "Noise", StepId.UNWRAP_PHASE: "Unwrap",
                        StepId.RECONSTRUCT_DUAL_VENC: "Dual-VENC"}.get(key, key.label)
                pages = action_sections(key, self.workspace)
                sections.extend((name + ("::" + title if len(pages) > 1 else ""), fields)
                                for title, fields in pages)
            return sections
        return action_sections(action, self.workspace)

    def _open_action_settings(self, action, run=None):
        if (self._pipeline_running_guard("changing action settings") or self._autoseg_running_guard("changing action settings")
                or self._pathline_running_guard("changing action settings") or self._edit_mode is not None):
            return
        if action == "render":
            from .colorbar_layout import ColorbarLayoutDialog
            dialog = ColorbarLayoutDialog(self)
            dialog.exec()
            dialog.deleteLater()
            return
        stage_title = None
        if action == "run_all":
            stage_title = self.btn_run_all.text().replace("&&", "&")
            stage = self._workflow_stage_key()
            action = {
                "correction": (StepId.SEGMENT_AND_BGC, StepId.UNWRAP_PHASE, StepId.RECONSTRUCT_DUAL_VENC, StepId.REMOVE_NOISE),
                "centerline": (StepId.GENERATE_SKELETON, StepId.GENERATE_GRAPH, StepId.GENERATE_PLANES),
                "hemodynamics": (StepId.COMPUTE_PLANE_METRICS, StepId.COMPUTE_DERIVED_METRICS),
            }.get(stage, ())
        sections = self._settings_sections(action)
        if not sections:
            return
        defaults = Workspace()
        apply_config_bundle_to_workspace(defaults, self._config_bundle)
        if action == "input":
            # Input defaults belong to the current source, never a generic 1 mm / 150 VENC case.
            defaults.resolution = self.workspace.resolution
            defaults.venc = self.workspace.venc
            defaults.spatial_order = self.workspace.spatial_order
            defaults.venc_order = self.workspace.venc_order
        title = action.label.replace("&&", "&") if isinstance(action, StepId) else {
            "input": "Reload input", "regenerate_bgc": "Regenerate BGC", "segmentation": "Automatic segmentation", "render": "3D colorbar layout", "measurements": "Measurements", "labeler": "Labeler images",
        }.get(action if isinstance(action, str) else "", stage_title or "Action settings")
        auxiliary = (("Reset noise masks", "reset_noise"),) if action == StepId.REMOVE_NOISE else (
            (("Revert unwrapping", "revert_unwrap"),) if action == StepId.UNWRAP_PHASE else ())
        dialog = ActionSettingsDialog(title, sections, self.workspace, defaults, self,
                                      run_label="Apply and reload" if action == "input" else ("Save and run" if run is not None else None),
                                      auxiliary=auxiliary)
        try:
            if dialog.exec() != QtWidgets.QDialog.Accepted:
                return
            if dialog.operation == "reset_noise":
                self._reset_noise_removal()
                return
            if dialog.operation == "revert_unwrap":
                self._revert_phase_unwrap()
                return
            values = dialog.values()
            changed_keys = {key for key, value in values.items() if value != dialog._initial[key]}
            changed = bool(changed_keys)
            computation_changed = action != "labeler" and any(
                key != "segmentation.surface_grid_3d" and not (
                    _flow_display_setting(key) or key.startswith("render_settings.measurements."))
                for key in changed_keys
            )
            self._publish_action_settings(values)
            if "phase_unwrap_params.method" in values:
                method = values["phase_unwrap_params.method"]
                dialog._mask_memory[method] = values["phase_unwrap_params.mask_source"]
                self.workspace.input_state.metadata["gui_phase_unwrap_masks"] = dialog._mask_memory
            if computation_changed and (not isinstance(action, str) or action not in {"render", "input", "segmentation", "regenerate_bgc"}):
                keys = action if isinstance(action, tuple) else (action,)
                self._mark_action_settings_pending(keys)
            if changed:
                self.log(f"{title} settings saved." + (" Rerun to update results." if computation_changed and action != "render" else ""))
            self._sync_params_to_ui()
            if dialog.run_requested and run is not None:
                run()
        finally:
            dialog.deleteLater()

    def _publish_action_settings(self, values):
        from ..core.plane_state import invalidate_metric_families
        from ..algorithms.noise_removal import measurement_noise_parameters
        previous_noise = measurement_noise_parameters(self.workspace.measurement_noise_params)
        surface_grid_changed = ("segmentation.surface_grid_3d" in values
            and values["segmentation.surface_grid_3d"] != self.workspace.segmentation.surface_grid_3d)
        flow_display_changed = any(_flow_display_setting(key) and value != _get(self.workspace, key, None)
                                   for key, value in values.items())
        families = set()
        pwv_changed = False
        for key, value in values.items():
            if key.startswith("derived_params.") and value != _get(self.workspace, key, None):
                field = key.split(".", 1)[1]
                if any(word in field for word in ("opacity", "color", "cmap", "clim", "render")):
                    continue
                if field.startswith("wss_"):
                    families.add("wss")
                elif field.startswith("tke_"):
                    families.add("tke")
                elif field.startswith(("pressure_", "relative_pressure_")):
                    families.add("pressure")
                elif field.startswith("vortex_"):
                    families.add("vortex")
            previous_pwv = self.workspace.pwv_params.to_dict().get("groups") if key == "pwv_params.groups" else _get(self.workspace, key, None)
            if key.startswith("pwv_params.") and not key.endswith(("plot_color", "fit_color")) and value != previous_pwv:
                pwv_changed = True
        ws = self.workspace
        input_parameters = {key.split(".")[1]: value for key, value in values.items() if key.startswith("input.")}
        if input_parameters:
            ws.input_state.metadata["gui_input_parameters"] = normalize_input_parameters(input_parameters)
            return
        # Validate everything on a small parameter-only candidate before publishing.
        candidate = copy.copy(ws)
        roots = {key.split(".")[0] for key in values}
        for root in roots:
            current = getattr(ws, root)
            # SegmentationState contains image arrays; settings edits must not
            # duplicate a complete 4D case on the GUI thread.
            setattr(candidate, root, copy.copy(current) if root == "segmentation" else copy.deepcopy(current))
        for key, value in values.items():
            if key == "pwv_params.groups":
                continue
            _set(candidate, key, value)
        if "pwv_params.groups" in values:
            payload = candidate.pwv_params.to_dict()
            payload["groups"] = values["pwv_params.groups"]
            candidate.pwv_params = PwvParams.from_dict(payload, label_map=ws.label_params.label_map)
        if "phase_unwrap_params.method" in values:
            candidate.phase_unwrap_params.enabled = values["phase_unwrap_params.method"] != "none"
        for root in roots & {"noise_removal_params", "measurement_noise_params"}:
            getattr(candidate, root).__post_init__()
        for root in roots:
            setattr(ws, root, getattr(candidate, root))
        if previous_noise != measurement_noise_parameters(ws.measurement_noise_params):
            from ..core.plane_state import invalidate_planes
            ws.measurement_noise_mask = None
            ws.measurement_noise_result = {}
            ws._measurement_noise_signature = None
            invalidate_planes(ws, [plane.plane_id for plane in ws.planes], "Measurement noise settings changed")
            self._mark_action_settings_pending((StepId.COMPUTE_PLANE_METRICS,))
            self._last_quality_report = None
            self._refresh_selection_info()
        invalidate_metric_families(ws, families)
        if pwv_changed:
            ws.analysis_revision += 1
            for result in ws.derived.pwv_results:
                result.update(validity="stale", stale_reason="PWV parameters changed")
        if families or pwv_changed:
            self._last_quality_report = None
        if any(key.startswith("render_settings.") and not key.startswith("render_settings.measurements.") for key in values):
            shared = ws.render_settings.get("shared_colorbar_bar_cfg", {})
            for key in ("wss", "tke", "pressure_gradient", "relative_pressure", "streamline"):
                ws.render_settings.setdefault(key + "_bar_cfg", {}).update(shared)
            self._apply_render_settings_to_scene_objects()
        if any(key.startswith("render_settings.measurements.") for key in values):
            self._refresh_analysis_panel()
        if "streamline_params.pathline_color" in values:
            self._refresh_automatic_pathline_colors()
        if surface_grid_changed and any(obj.data_key.startswith("segmask") for obj in ws.scene_objects.values()):
            self.scene.invalidate_cache("segmask")
            self.scene.sync_from_workspace(rebuild_prefixes=("segmask",))
        if flow_display_changed:
            self.scene.apply_flow_display_settings()
            self.ortho_viewer.refresh()

    def _mark_action_settings_pending(self, keys):
        dependencies = {
            StepId.BACKGROUND_CORRECTION: (StepId.RECONSTRUCT_DUAL_VENC, StepId.GENERATE_PCMRA, StepId.GENERATE_SKELETON, StepId.GENERATE_GRAPH, StepId.GENERATE_PLANES, StepId.COMPUTE_PLANE_METRICS, StepId.COMPUTE_DERIVED_METRICS, StepId.COMPUTE_PWV, StepId.GENERATE_STREAMLINES, StepId.PLANE_STREAMLINES),
            StepId.UNWRAP_PHASE: (StepId.RECONSTRUCT_DUAL_VENC, StepId.REMOVE_NOISE, StepId.GENERATE_PCMRA, StepId.COMPUTE_PLANE_METRICS, StepId.COMPUTE_DERIVED_METRICS, StepId.COMPUTE_PWV, StepId.GENERATE_STREAMLINES, StepId.PLANE_STREAMLINES),
            StepId.RECONSTRUCT_DUAL_VENC: (StepId.GENERATE_PCMRA, StepId.COMPUTE_PLANE_METRICS, StepId.COMPUTE_DERIVED_METRICS, StepId.COMPUTE_PWV, StepId.GENERATE_STREAMLINES, StepId.PLANE_STREAMLINES),
            StepId.GENERATE_SKELETON: (StepId.GENERATE_GRAPH, StepId.GENERATE_PLANES, StepId.COMPUTE_PLANE_METRICS, StepId.COMPUTE_PWV),
            StepId.GENERATE_GRAPH: (StepId.GENERATE_PLANES, StepId.COMPUTE_PLANE_METRICS, StepId.COMPUTE_PWV),
            StepId.GENERATE_PLANES: (StepId.COMPUTE_PLANE_METRICS, StepId.COMPUTE_PWV),
            StepId.COMPUTE_DERIVED_METRICS: (StepId.COMPUTE_PLANE_METRICS,),
        }
        pending = set(self.workspace.input_state.metadata.get("gui_pending_settings", []))
        pathlines_changed = False
        for key in keys:
            for step in (key,) + dependencies.get(key, ()):
                if isinstance(step, StepId):
                    if step == StepId.RECONSTRUCT_DUAL_VENC and not self.workspace.uses_dual_venc_reconstruction():
                        continue
                    self.workspace.pipeline.completed.pop(step.value, None)
                    self.workspace.pipeline.skipped.pop(step.value, None)
                    pending.add(step.value)
                    pathlines_changed = pathlines_changed or step == StepId.PLANE_STREAMLINES
        self.workspace.input_state.metadata["gui_pending_settings"] = sorted(pending)
        if pathlines_changed:
            self.workspace.input_state.metadata["gui_pending_pathline_planes"] = list(range(len(self.workspace.planes)))

    def _sync_params_to_ws(self, *, workspace=None):
        # Computation settings already live in Workspace. Only the review dock
        # has live controls outside the transactional dialogs.
        if hasattr(self, "segmentation_panel"):
            panel = self.segmentation_panel
            seg = (self.workspace if workspace is None else workspace).segmentation
            seg.cleanup_4d_components = panel.check_cleanup_4d.isChecked()
            seg.cleanup_4d_mode = str(panel.combo_cleanup_4d_mode.currentData() or "absolute")
            seg.cleanup_4d_min_volume_mm3 = panel.spin_cleanup_4d_volume.value()

    def _sync_params_to_ui(self):
        pending = set(self.workspace.input_state.metadata.get("gui_pending_settings", []))
        for step, action in self.step_actions.items():
            if self.workspace.pipeline.is_done(step):
                pending.discard(step.value)
            if not hasattr(action, "_settings_base_tooltip"):
                action._settings_base_tooltip = action.toolTip()
            fields = [field for _, fields in action_sections(step, self.workspace) for field in fields]
            summary = []
            for field in fields:
                if field.visible is None and field.kind != "groups":
                    value = _get(self.workspace, field.key, field.default)
                    if field.key == "plane_gen_params.plane_mode":
                        params = self.workspace.plane_gen_params
                        value = (f"From coordinate file ({params.positions_file})" if params.positions_file else
                                 next((label for label, key in field.choices if key == value), value))
                    summary.append(f"{field.label}: {value if value is not None else 'auto'}")
                if len(summary) == 3:
                    break
            action.setToolTip(action._settings_base_tooltip + ("\n" + "\n".join(summary) if summary else "") +
                              ("\nSettings changed; rerun to update results." if step.value in pending else ""))
        self.workspace.input_state.metadata["gui_pending_settings"] = sorted(pending)
        self._refresh_workflow_status()

    def _input_parameters_from_ui(self):
        # Retained method name for the reload/signature call sites.
        return input_values(self.workspace)
