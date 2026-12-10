import argparse

from .api import AutoFlowConfig, run_batch
from .algorithms.phase_unwrapping import backend_available, resolve_mask_source


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run the AutoFlow batch pipeline without the Qt GUI.")
    parser.add_argument("inputs", nargs="+", help="H5/HDF5 files, H5 batch directories, or DICOM acquisition directories to convert.")
    parser.add_argument(
        "--config-dir",
        default=None,
        help="Directory containing per-module JSON configs used to build CLI defaults. When omitted, AutoFlow uses repo-level configs/ if present.",
    )
    parser.add_argument("--output-dir", default=None, help="Root output directory. Overrides configs/batch.json.")
    parser.add_argument("--dual-venc-mode", choices=("lv", "hv", "dv"), default=None,
                        help="Select the LV, HV or DV acquisition for dual-VENC H5 cases (default: DV).")
    parser.add_argument(
        "--import-planes",
        "--reuse-planes",
        dest="reuse_planes",
        default=None,
        help="Import plane positions and normals from JSON, or per-case plane_positions.json files. Saved contours and measurements are ignored.",
    )
    parser.add_argument("--add-plane", dest="manual_planes", action="append", nargs=3, type=float,
                        metavar=("LR", "AP", "FH"), help="Place a free plane at this center in mm, normal to LR. Repeat for multiple planes.")
    parser.add_argument("--add-plane-with-normal", dest="manual_planes", action="append", nargs=6, type=float,
                        metavar=("LR", "AP", "FH", "N_LR", "N_AP", "N_FH"), help="Place a free plane with an explicit normal. Repeat or combine with --add-plane.")
    parser.add_argument("--plane-coordinates", choices=("local", "world"), default="local",
                        help="Coordinate system for explicit plane centers in mm (default: local).")
    parser.add_argument(
        "--plane-import-mode",
        choices=["world", "local", "path_relative"],
        default=None,
        help="Map imported planes by canonical world-mm coordinates, local physical coordinates, or relative centerline position.",
    )
    parser.add_argument(
        "--export-planes",
        default=None,
        help="Export plane positions and normals only (no contours or measurements). For a multi-case run, provide a directory.",
    )

    parser.add_argument("--skip-derived", action="store_true", help="Skip all WSS/TKE/relative-pressure derived metrics.")
    parser.add_argument("--skip-wss", action="store_true", help="Skip WSS computation, export, and derived summaries.")
    parser.add_argument("--skip-tke", action="store_true", help="Skip TKE computation, export, and derived summaries.")
    parser.add_argument("--skip-pressure-gradient", action="store_true", help="Skip relative-pressure reconstruction, centerline pressure-drop outputs, and pressure-gradient-derived summaries.")
    parser.add_argument("--skip-plane-metrics", action="store_true", help="Skip plane metric export.")
    parser.add_argument("--single-thread", dest="use_multithread", action="store_false", help="Disable parallel plane metric calculation.")
    parser.add_argument("--plane-metric-worker-limit", type=int, default=None,
                        help="Maximum automatic basic metric processes. Use 0 for the available CPU count.")
    parser.add_argument("--correction", action="store_true", help="Prepare correction, unwrap, DV reconstruction when applicable, noise screening and PC-MRA. Complex H5 runs the joint model first. The unwrap default for this group is lap4D.")
    parser.add_argument("--generate-pcmra", action="store_true", default=None, help="Generate PC-MRA from current working velocity after requested correction steps.")
    parser.add_argument("--noise-removal", action=argparse.BooleanOptionalAction, default=None, help="Filter only PC-MRA display; enabled by default. Preserve magnitude, velocity and measurement ROI.")
    parser.add_argument("--noise-removal-method", choices=["magnitude_temporal", "magnitude_local_velocity"], default=None)
    parser.add_argument("--noise-magnitude-fraction", type=float, default=None, help="Fraction of maximum temporal-mean magnitude; default 0.05. 0 keeps all positive magnitude.")
    parser.add_argument("--noise-velocity-std-max", type=float, default=None, help="Fraction of maximum temporal speed SD; default 0.80. 0 disables temporal screening; not VENC-normalized.")
    parser.add_argument("--noise-local-magnitude-ratio", type=float, default=None, help="Local magnitude ratio; default 0.75.")
    parser.add_argument("--noise-local-sigma-mm", type=float, default=None, help="Physical Gaussian standard deviation in mm; default 2.")
    parser.add_argument("--noise-velocity-gate", dest="noise_velocity_gate_enabled", action=argparse.BooleanOptionalAction,
                        default=None, help="Require sufficient VENC-normalized speed for additional local rejection; default on.")
    parser.add_argument("--noise-velocity-percentile", type=float, default=None, help="Temporal normalized-speed percentile; default 90.")
    parser.add_argument("--noise-velocity-threshold", type=float, default=None, help="Normalized-speed gate; default 0.1. Applies only to local rejection.")
    parser.add_argument("--bgc", dest="background_phase_correction", action="store_true", help="Enable traditional background correction for normalized inputs. Complex H5 automatically uses Segment & BGC.")
    parser.add_argument(
        "--bgc-method",
        choices=["msac", "wrls_arto"],
        default=None,
        help="Traditional correction method for normalized inputs. Complex H5 uses the Dataset7020 joint checkpoint.",
    )
    parser.add_argument(
        "--bgc-fit-order",
        "--background-phase-fit-order",
        dest="background_phase_fit_order",
        type=int,
        default=None,
        help="Polynomial fit order used by MSAC background phase correction when --bgc is enabled.",
    )
    parser.add_argument(
        "--bgc-threshold",
        "--background-phase-threshold",
        dest="background_phase_threshold",
        type=float,
        default=None,
        help="MSAC threshold in venc units for background phase correction when --bgc is enabled.",
    )
    parser.add_argument("--bgc-wrls-lambda", type=float, default=None, help="WRLS+ARTO L1 regularization strength.")
    parser.add_argument("--bgc-wrls-magnitude-threshold", type=float, default=None, help="WRLS+ARTO reference-magnitude mask fraction.")
    parser.add_argument("--bgc-wrls-mid-fov-fraction", type=float, default=None, help="WRLS+ARTO middle-FOV initialization fraction.")
    parser.add_argument("--bgc-wrls-mid-slice-fraction", type=float, default=None, help="WRLS+ARTO through-plane initialization fraction.")
    parser.add_argument("--bgc-wrls-arto-iterations", type=int, default=None, help="WRLS+ARTO exclusion/refit iteration count.")
    parser.add_argument("--bgc-wrls-tau", type=float, default=None, help="WRLS+ARTO central-Gaussian exclusion width in standard deviations.")
    parser.add_argument("--bgc-wrls-delta", type=float, default=None, help="WRLS+ARTO minimum side-Gaussian separation.")
    parser.add_argument("--bgc-wrls-central-probability", type=float, default=None, help="WRLS+ARTO minimum central-Gaussian prior.")
    parser.add_argument("--bgc-wrls-fista-iterations", type=int, default=None, help="WRLS+ARTO FISTA iteration count per fit.")
    parser.add_argument("--bgc-wrls-gmm-iterations", type=int, default=None, help="WRLS+ARTO maximum GMM EM iterations per ARTO pass.")
    parser.add_argument(
        "--dual-venc-ratio1",
        type=float,
        default=None,
        help="Dual-venc alias threshold ratio1 used by the explicit reconstruction step for legacy Nv=7 complex H5 inputs.",
    )
    parser.add_argument(
        "--dual-venc-ratio2",
        type=float,
        default=None,
        help="Dual-venc alias threshold ratio2 used by the explicit reconstruction step for legacy Nv=7 complex H5 inputs.",
    )
    parser.add_argument(
        "--force-recompute-corr",
        action="store_true",
        help="Ignore reusable H5 background phase correction caches and recompute them before optionally overwriting the cache.",
    )
    parser.add_argument(
        "--no-cache-write",
        dest="background_phase_write_cache",
        action="store_false",
        help="Do not write newly computed correction or automatic-segmentation caches back to the input H5 (useful for read-only benchmarks).",
    )
    parser.add_argument("--dicom-backend", choices=("dicom2h5",), default=None, help="Compatibility flag: DICOM directories always convert through Dicom2H5 before H5 loading.")
    parser.add_argument("--dicom-h5-dir", default=None, help="Directory for new Dicom2H5 outputs; defaults to OUTPUT_DIR/_dicom_h5. Existing H5 files are never replaced.")
    parser.set_defaults(use_multithread=None)
    parser.set_defaults(background_phase_correction=None)
    parser.set_defaults(background_phase_write_cache=None)

    parser.add_argument("--path-smoothing", dest="path_smoothing_method", choices=["radius_adaptive", "savgol", "none"], default=None, help="Centerline smoothing; default radius_adaptive uses a 2r window, 0.15r movement cap and lumen containment.")
    parser.add_argument("--path-smoothing-radius-factor", type=float, default=None, help="Half-window in local lumen radii; default 2.")
    parser.add_argument("--path-smoothing-max-displacement-ratio", type=float, default=None, help="Maximum centerline displacement / local radius; default 0.15.")
    parser.add_argument("--path-smoothing-step-mm", dest="path_smoothing_sample_step_mm", type=float, default=None, help="Physical centerline sample spacing; default 0.5 mm.")
    parser.add_argument("--path-smoothing-radius-sigma-mm", type=float, default=None, help="Arc-length smoothing scale for lumen radius; default 3 mm.")
    parser.add_argument("--path-smoothing-backend", choices=["auto", "cpu", "gpu"], default=None, help="Local fit backend. Auto uses vectorized CPU for small host-resident paths; GPU is optional with CPU fallback.")
    parser.add_argument("--plane-mode", choices=["by_label", "uniform", "fixed_step", "count", "distance", "anchored_offset"], default=None, help="Plane placement mode. Default by_label uses one selected label-contained segment per label.")
    parser.add_argument("--plane-config", default=None, help="Standalone per-label plane JSON shared with the GUI. Missing labels are disabled.")
    parser.add_argument("--plane-count", type=int, default=None, help="Global plane modes only: plane count; -1 places every position that fits. By-label counts come from planes.label_rules.")
    parser.add_argument("--plane-anchor", choices=["start", "center", "end", "junction"], default=None, help="Anchor for fixed_step placement.")
    parser.add_argument("--plane-direction", choices=["toward_start", "toward_end", "both"], default=None, help="Direction from the anchor.")
    parser.add_argument("--plane-spacing-mode", choices=["distance", "fraction"], default=None, help="Interpret fixed-step spacing as millimetres or a fraction of path length.")
    parser.add_argument("--plane-spacing-ratio", type=float, default=None, help="Fixed-step spacing as a fraction of path length (for fraction mode).")
    parser.add_argument("--segmentation-filter", dest="segmentation_filter", action="store_true", help="Restrict each path and its planes/metrics to its topology-aware segmentation label (default).")
    parser.add_argument("--no-segmentation-filter", dest="segmentation_filter", action="store_false", help="Disable topology-aware segmentation path filtering.")
    parser.set_defaults(segmentation_filter=None)
    parser.add_argument("--fov-boundary-max-fraction", type=float, default=None, help="Warn when FOV contact length / outer ROI perimeter reaches this fraction (default: 0.25).")
    parser.add_argument("--no-fov-boundary-filter", dest="fov_boundary_filter", action="store_false", default=None, help="Disable the FOV contact warning for generated planes.")
    parser.add_argument("--plane-offset-mm", type=float, default=None, help="First distance in mm from a graph junction in anchored_offset mode.")
    parser.add_argument("--plane-by-distance", dest="use_center_plane", action="store_false", help="Deprecated compatibility flag. Equivalent to --plane-mode distance.")
    parser.add_argument("--cross-section-dist", type=float, default=None, help="Plane spacing in mm when using distance spacing mode.")
    parser.add_argument("--start-dist", type=float, default=None, help="Distance from path start before the first plane.")
    parser.add_argument("--end-dist", type=float, default=None, help="Distance from path end to stop placing planes.")
    parser.set_defaults(use_center_plane=None)

    parser.add_argument("--remove-small-cc", action="store_true", help="Remove small connected components before skeletonization.")
    parser.add_argument("--min-cc-volume", type=float, default=None, help="Minimum component volume in mm^3 when removal is enabled.")
    parser.add_argument("--cc-filter-mode", choices=["absolute", "relative", "hybrid", "largest"], default=None, help="Connected-component filtering mode used during skeleton preprocessing.")
    parser.add_argument("--cc-rel-min-ratio", type=float, default=None, help="Relative component threshold ratio against the largest connected component when using relative or hybrid filtering.")
    parser.add_argument("--graph-connectivity", type=int, choices=[6, 26], default=None,
                        help="Skeleton graph neighbors: 26 including edges/corners (default), or 6 face neighbors.")
    junction_group = parser.add_mutually_exclusive_group()
    junction_group.add_argument("--junction-cluster-cleanup", dest="junction_cluster_enabled", action="store_true",
        help="Simplify compact junction clusters after triangle contraction and before Flow filtering (default).")
    junction_group.add_argument("--no-junction-cluster-cleanup", dest="junction_cluster_enabled", action="store_false",
        help="Disable compact junction-cluster routing.")
    parser.set_defaults(junction_cluster_enabled=None)
    parser.add_argument("--junction-cluster-max-extent-voxels", type=float, default=None,
        help="Optional maximum junction-cluster extent per voxel axis; 0 means unlimited (default: 0).")
    parser.add_argument("--junction-cluster-min-cycle-rank", type=int, default=None,
        help="Minimum independent-cycle count for a junction-cluster candidate (default: 2).")
    parser.add_argument("--cycle-flow-threshold", type=float, default=None,
                        help="Delete positive-label paths, including cross-label paths, with per-phase Flow C strictly below this value in [0, 1] (default: 0.25); zero disables deletions.")
    cycle_guard = parser.add_mutually_exclusive_group()
    cycle_guard.add_argument("--cycle-preserve-connectivity", dest="cycle_preserve_connectivity", action="store_true",
                             help="Keep each surviving component connected and retain positive-label coverage. Terminals and whole components may be removed (default).")
    cycle_guard.add_argument("--no-cycle-preserve-connectivity", dest="cycle_preserve_connectivity", action="store_false",
                             help="Allow Flow filtering to split or erase components and eliminate labels; unknown-label edges remain outside filtering.")
    parser.set_defaults(cycle_preserve_connectivity=None)
    parser.add_argument(
        "--min-edge-points",
        "--min-edge-count",
        dest="min_edge_points",
        type=int,
        default=None,
        help="Minimum retained graph-edge count in a terminal branch (default: 10, removes up to 9 edges); 0 or 1 disables pruning.",
    )

    parser.add_argument("--seed-ratio", type=float, default=None, help="Seed ratio for streamline rendering.")
    parser.add_argument("--tube-radius", type=float, default=None, help="Tube radius used in streamline rendering.")
    parser.add_argument(
        "--pressure-method",
        choices=["ppe", "ste", "wls", "least_squares"],
        default=None,
        help="Pressure reconstruction method: ppe (the merged LS/PPE solver), ste (Stokes estimator), wls (experimental uncertainty weighting), or legacy least_squares alias.",
    )

    parser.add_argument("--autoseg", action="store_true", help="Enable standalone automatic segmentation on normalized inputs. Complex H5 fills missing segmentation and BGC with the joint checkpoint by default.")
    parser.add_argument("--autoseg-backend", default=None, choices=['nnUNet4D'], help="4D temporal auto segmentation.")
    parser.add_argument("--autoseg-model", default=None, help="Auto segmentation model folder, or 'auto' for the backend-specific Dataset7010/Dataset7020 profile.")
    parser.add_argument("--autoseg-checkpoint", default=None, help="Checkpoint name, or 'auto' for Dataset7010 final / Dataset7020 best.")
    parser.add_argument(
        "--autoseg-folds",
        default=None,
        help="Auto segmentation folds: single, all (ensemble), or comma-separated fold IDs (default: single).",
    )
    parser.add_argument("--joint-inference-engine", choices=("tensorrt-fp16", "tensorrt-fp32", "pytorch"), default=None,
                        help="Inference engine for complex-H5 joint segmentation and background correction.")
    parser.add_argument("--autoseg-device", default=None, help="Auto, CPU, or detected GPU IDs, for example cuda:0 or cuda:0,2.")
    parser.add_argument("--autoseg-prediction-mode", choices=['all', 'peak_pcmra'], default=None, help="Predict all phases (default), or only the frame with the strongest mean PC-MRA signal.")
    parser.add_argument("--autoseg-gpu-memory-limit-gb", type=float, default=None, help="Auto segmentation GPU memory budget per device, in GB (default: 24).")
    parser.add_argument("--autoseg-ram-memory-limit-gb", type=float, default=None, help="Auto segmentation shared RAM budget, in GB (default: 64).")
    parser.add_argument("--autoseg-label-map", default=None, help="Optional JSON label remap passed to auto segmentation.")
    parser.add_argument(
        "--force-recompute-seg",
        action="store_true",
        help="Ignore H5 auto-segmentation caches tagged as AutoFlow-generated and rerun auto segmentation. Original or imported segmentations are not bypassed.",
    )
    parser.add_argument(
        "--ignore-embedded-segmentation",
        action="store_true",
        help="Ignore any segmentation embedded in the input (including original labels) without modifying the source file.",
    )
    parser.add_argument(
        "--segmentation-only",
        action="store_true",
        help="Stop after loading or generating segmentation; skip skeleton, planes, metrics, and videos.",
    )
    phase_unwrap_methods = ["none", "gc3D", "lap4D", "nprs"]
    phase_unwrap_methods.extend(method for method in ("pudip", "gust") if backend_available(method))
    parser.add_argument(
        "--phase-unwrap-method",
        choices=phase_unwrap_methods,
        default=None,
        help="Optional phase-unwrapping method (pudip and gust require their git-submodule backends).",
    )
    parser.add_argument(
        "--phase-unwrap-mask",
        choices=["auto", "none", "segmask", "pcmra_std", "pcmra_mean"],
        default=None,
        help="Method-specific mask: traditional methods support none/segmask; learned methods also support pcmra_std/pcmra_mean. Auto defaults to none or pcmra_std.",
    )
    parser.add_argument("--phase-unwrap-device", choices=["auto", "cpu", "cuda"], default=None, help="Device for phase unwrapping; lap4D uses CUDA when available.")

    parser.add_argument(
        "--with",
        dest="requested_metrics",
        default=None,
        help="Comma-separated optional computations to enable. Supported: pwv,wss,tke,pg,vortex. Default computes only plane metrics.",
    )
    parser.add_argument(
        "--video",
        dest="requested_videos",
        default=None,
        help="Comma-separated videos to export. Supported: plane,wss,tke,pg,streamlines.",
    )
    parser.add_argument("--fps", type=int, default=None, help="Output video FPS.")
    parser.add_argument("--plane-rotation-frames", type=int, default=None, help="Frame count for plane rotation video.")

    parser.add_argument("--camera-view", default=None, help="Camera preset used for rendered videos.")
    parser.add_argument("--camera-distance-scale", type=float, default=None, help="Camera distance scale for rendered videos.")
    parser.add_argument("--rotate-dynamic-video", dest="rotate_dynamic_video", action="store_true", help="Rotate dynamic videos while sweeping time.")
    parser.add_argument("--no-rotate-dynamic-video", dest="rotate_dynamic_video", action="store_false", help="Disable dynamic video rotation.")
    parser.add_argument("--dynamic-rotation-frames", type=int, default=None, help="Rotation frame count for dynamic videos.")
    parser.add_argument("--dynamic-time-repeat", type=int, default=None, help="Repeat each time frame this many times in dynamic videos.")
    parser.add_argument("--dynamic-rotation-elevation-deg", type=float, default=None, help="Optional elevation override for dynamic rotation.")

    parser.add_argument("--add-plane-idx", action="store_true", help="Annotate plane indices in the plane video.")
    parser.add_argument("--add-path-idx", dest="add_path_idx", action="store_true", help="Annotate path indices in the plane video.")
    parser.add_argument("--no-path-idx", dest="add_path_idx", action="store_false", help="Disable path index annotations in the plane video.")
    parser.set_defaults(add_path_idx=None, rotate_dynamic_video=None)
    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    if args.manual_planes and args.reuse_planes:
        parser.error("--add-plane and --add-plane-with-normal cannot be combined with --import-planes.")
    if args.manual_planes and args.segmentation_only:
        parser.error("Explicit plane placement requires running beyond segmentation.")
    if args.plane_metric_worker_limit is not None and args.plane_metric_worker_limit < 0:
        parser.error("--plane-metric-worker-limit must be nonnegative.")
    config = AutoFlowConfig.from_config_dir(args.config_dir, inputs=args.inputs)

    overrides = {
        "output_dir": args.output_dir,
        "dual_venc_mode": args.dual_venc_mode,
        "reuse_planes": args.reuse_planes,
        "plane_import_mode": args.plane_import_mode,
        "manual_planes": args.manual_planes,
        "manual_plane_coordinates": args.plane_coordinates,
        "export_planes": args.export_planes,
        "use_multithread": args.use_multithread,
        "plane_metric_worker_limit": args.plane_metric_worker_limit,
        "background_phase_correction": args.background_phase_correction,
        "correction_all": True if args.correction else None,
        "generate_pcmra": args.generate_pcmra,
        "noise_removal": args.noise_removal,
        "noise_removal_method": args.noise_removal_method,
        "noise_magnitude_fraction": args.noise_magnitude_fraction,
        "noise_velocity_std_max": args.noise_velocity_std_max,
        "noise_local_magnitude_ratio": args.noise_local_magnitude_ratio,
        "noise_local_sigma_mm": args.noise_local_sigma_mm,
        "noise_velocity_gate_enabled": args.noise_velocity_gate_enabled,
        "noise_velocity_percentile": args.noise_velocity_percentile,
        "noise_velocity_threshold": args.noise_velocity_threshold,
        "background_phase_method": args.bgc_method,
        "background_phase_corr_fit_order": args.background_phase_fit_order,
        "background_phase_threshold": args.background_phase_threshold,
        "background_phase_wrls_lambda": args.bgc_wrls_lambda,
        "background_phase_wrls_magnitude_threshold": args.bgc_wrls_magnitude_threshold,
        "background_phase_wrls_mid_fov_fraction": args.bgc_wrls_mid_fov_fraction,
        "background_phase_wrls_mid_slice_fraction": args.bgc_wrls_mid_slice_fraction,
        "background_phase_wrls_arto_iterations": args.bgc_wrls_arto_iterations,
        "background_phase_wrls_tau": args.bgc_wrls_tau,
        "background_phase_wrls_delta": args.bgc_wrls_delta,
        "background_phase_wrls_central_probability": args.bgc_wrls_central_probability,
        "background_phase_wrls_fista_iterations": args.bgc_wrls_fista_iterations,
        "background_phase_wrls_gmm_iterations": args.bgc_wrls_gmm_iterations,
        "dual_venc_ratio1": args.dual_venc_ratio1,
        "dual_venc_ratio2": args.dual_venc_ratio2,
        "force_recompute_corr": args.force_recompute_corr,
        "background_phase_write_cache": args.background_phase_write_cache,
        "write_segmentation_cache": (
            False if args.background_phase_write_cache is False else None
        ),
        "dicom_backend": args.dicom_backend,
        "dicom_h5_dir": args.dicom_h5_dir,
        "path_smoothing_method": args.path_smoothing_method,
        "path_smoothing_radius_factor": args.path_smoothing_radius_factor,
        "path_smoothing_max_displacement_ratio": args.path_smoothing_max_displacement_ratio,
        "path_smoothing_sample_step_mm": args.path_smoothing_sample_step_mm,
        "path_smoothing_radius_sigma_mm": args.path_smoothing_radius_sigma_mm,
        "path_smoothing_backend": args.path_smoothing_backend,
        "plane_mode": args.plane_mode,
        "plane_config": args.plane_config,
        "plane_count": args.plane_count,
        "use_center_plane": args.use_center_plane,
        "cross_section_dist": args.cross_section_dist,
        "start_dist": args.start_dist,
        "end_dist": args.end_dist,
        "plane_anchor": args.plane_anchor,
        "plane_offset_mm": args.plane_offset_mm,
        "plane_direction": args.plane_direction,
        "plane_spacing_mode": args.plane_spacing_mode,
        "plane_spacing_ratio": args.plane_spacing_ratio,
        "segmentation_filter": args.segmentation_filter,
        "fov_boundary_filter": args.fov_boundary_filter,
        "fov_boundary_max_fraction": args.fov_boundary_max_fraction,
        "min_cc_volume": args.min_cc_volume,
        "cc_filter_mode": args.cc_filter_mode,
        "cc_rel_min_ratio": args.cc_rel_min_ratio,
        "min_edge_points": args.min_edge_points,
        "graph_connectivity": args.graph_connectivity,
        "cycle_flow_threshold": args.cycle_flow_threshold,
        "cycle_preserve_connectivity": args.cycle_preserve_connectivity,
        "junction_cluster_enabled": args.junction_cluster_enabled,
        "junction_cluster_max_extent_voxels": args.junction_cluster_max_extent_voxels,
        "junction_cluster_min_cycle_rank": args.junction_cluster_min_cycle_rank,
        "seed_ratio": args.seed_ratio,
        "tube_radius": args.tube_radius,
        "pressure_method": args.pressure_method,
        "autoseg_backend": args.autoseg_backend,
        "autoseg_model": args.autoseg_model,
        "autoseg_checkpoint": args.autoseg_checkpoint,
        "autoseg_folds": args.autoseg_folds,
        "autoseg_device": args.autoseg_device,
        "joint_inference_engine": args.joint_inference_engine,
        "autoseg_prediction_mode": args.autoseg_prediction_mode,
        "autoseg_gpu_memory_limit_gb": args.autoseg_gpu_memory_limit_gb,
        "autoseg_ram_memory_limit_gb": args.autoseg_ram_memory_limit_gb,
        "autoseg_label_map": args.autoseg_label_map,
        "force_recompute_seg": args.force_recompute_seg,
        "ignore_embedded_segmentation": args.ignore_embedded_segmentation,
        "segmentation_only": args.segmentation_only,
        "phase_unwrap_enabled": (None if args.phase_unwrap_method is None else args.phase_unwrap_method != "none"),
        "phase_unwrap_method": args.phase_unwrap_method,
        "phase_unwrap_mask": args.phase_unwrap_mask,
        "phase_unwrap_device": args.phase_unwrap_device,
        "requested_metrics": [] if args.requested_metrics is None else [args.requested_metrics],
        "requested_videos": [] if args.requested_videos is None else [args.requested_videos],
        "fps": args.fps,
        "plane_rotation_frames": args.plane_rotation_frames,
        "camera_view": args.camera_view,
        "camera_distance_scale": args.camera_distance_scale,
        "rotate_dynamic_video": args.rotate_dynamic_video,
        "dynamic_rotation_frames": args.dynamic_rotation_frames,
        "dynamic_time_repeat": args.dynamic_time_repeat,
        "dynamic_rotation_elevation_deg": args.dynamic_rotation_elevation_deg,
        "add_path_idx": args.add_path_idx,
    }
    for key, value in overrides.items():
        if value is not None:
            setattr(config, key, value)

    if args.plane_config is not None:
        config.plane_label_rules = None

    if args.skip_derived:
        config.skip_derived = True
    if args.skip_wss:
        config.skip_wss = True
    if args.skip_tke:
        config.skip_tke = True
    if args.skip_pressure_gradient:
        config.skip_pressure_gradient = True
    if args.skip_plane_metrics:
        config.skip_plane_metrics = True
    if args.remove_small_cc:
        config.remove_small_cc = True
    if args.add_plane_idx:
        config.add_plane_idx = True
    if args.autoseg:
        config.autoseg = True

    selected_method = str(config.phase_unwrap_method or "").strip().lower()
    if selected_method in {"pudip", "pudip-flow", "pudipflow", "gust", "gust-flow", "gustflow"}:
        if not backend_available(config.phase_unwrap_method):
            parser.error(
                f"phase unwrapping method {config.phase_unwrap_method!r} requires the optional backends; "
                "install them with pip install .[pu]"
            )

    method = config.phase_unwrap_method
    if config.correction_all and str(method).lower() in {"", "none", "disabled"}:
        method = "lap4D"
    if str(method).lower() not in {"", "none", "disabled"}:
        try:
            resolve_mask_source(method, config.phase_unwrap_mask)
        except ValueError as exc:
            parser.error(str(exc))
    from .case_types import NoiseRemovalConfig
    try:
        NoiseRemovalConfig(method=config.noise_removal_method, magnitude_fraction=config.noise_magnitude_fraction,
                           velocity_std_max=config.noise_velocity_std_max,
                           local_magnitude_ratio=config.noise_local_magnitude_ratio,
                           local_sigma_mm=config.noise_local_sigma_mm,
                           velocity_gate_enabled=config.noise_velocity_gate_enabled,
                           velocity_percentile=config.noise_velocity_percentile,
                           velocity_threshold=config.noise_velocity_threshold)
    except ValueError as exc:
        parser.error(str(exc))
    results, _ = run_batch(config)
    return 0 if results and all(item.get("status") == "ok" for item in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
