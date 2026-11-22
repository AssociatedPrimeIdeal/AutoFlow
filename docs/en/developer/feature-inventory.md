# AutoFlow feature inventory

Use this catalog to plan release acceptance, trace a reported problem to its entry point, and decide which checks to repeat after a change. Each row identifies a user-visible capability and its expected behavior. The linked guides contain parameters, defaults, formats, and examples.

## Maintenance

- Update the relevant rows in the same change as any new, changed, deprecated, or removed capability. Include changes to secondary controls, context menus, shortcuts, defaults, prerequisites, units, persistence, output formats, and error handling.
- Keep identifiers stable while the capability is available. Add a row when a new action needs its own acceptance check. Update the detailed guide and parameter reference whenever their content is affected.
- Use the IDs in test reports. Record the revision, case, configuration, backend, expected result, actual result, and evidence. Record skipped checks and their reasons. Coverage here describes what to verify. For test execution, see [Testing](testing.md).
- Treat **GUI** as the desktop application and its integrated review tools, **CLI** as `autoflow-run`, and **API** as the public Python entry points or the documented library interfaces. Conditional and experimental options carry their own prerequisites.

## Input and workspace

| ID | Capability and entry point | Acceptance check |
| --- | --- | --- |
| IN-01 | GUI **Open case → Load H5**, startup **Open H5…** and H5 drag-and-drop. CLI/API accept H5 input. | Load complex single-/dual-VENC and normalized magnitude/velocity inputs. Verify selection of the H5 group, output dimensions, physical coordinates, and calibration. |
| IN-02 | H5 header preview and group selection. | Exercise one case, several groups, and a malformed group. Verify the preview shows stored axes, phases, VENC, geometry, and availability of corr/seg. |
| IN-03 | Legacy dual-VENC source selection **LV / HV / DV**. | Verify each choice uses the corresponding acquisition/working state and that DV exposes reconstruction. |
| IN-04 | GUI **Open case → Load DICOM** and startup **Import DICOM…**, acquisition-directory drop, CLI DICOM root and conversion-only workflow, API converter. | Choose the H5 destination, inspect series preview, convert, select a resulting group when applicable, and open it. Reopen a matching conversion, protect an unrelated destination, and cancel a fresh conversion. |
| IN-05 | DICOM vendor parsing, volume assembly, and calibration. | Use representative supported vendor/format cases; verify component signs, units, voxel spacing, origin, RR, VENC and phases against an independent reference. |
| IN-06 | **Input & QC → Reload Input** and **Actions → Input Calibration…**. | Override spacing, VENC, spatial/velocity axis order and direction; check reloaded calibration and downstream state, then restore source values. |
| IN-07 | Applying stored correction and segmentation at load. | Test each corr/seg availability combination, individual DV fields, invalid caches and `PhaseCorrected`. Verify only valid saved data become active. |
| IN-08 | Source switching, **Clear Workspace**, **Exit**, load cancellation and invalid input. | Verify prior-case layers disappear after a successful switch and remain after a cancelled/failed load. Exercise guards for active processing and unapplied edits. |
| IN-09 | Capabilities and common physical conventions. | Check cm/s velocity, mm geometry, axis normalization, optional sigma/TKE and unavailable operations. Use anisotropic spacing and nonzero origin. |
| IN-10 | Config directory, overrides and results folder. | Verify shipped defaults, alternate config directory, action settings, explicit CLI/API overrides and distinct case output destinations. |
| IN-11 | Interactive task progress, cancel and recovery. | Verify progress units, terminal state and useful error details. Cancel representative load, compute and export actions and retry without accepting partial output. |

Details are in [Inputs](../user/inputs.md), [DICOM](../features/dicom-loading.md), [GUI](../user/gui.md), and [Configuration](../user/parameters.md).

## Preprocessing and segmentation

| ID | Capability and entry point | Acceptance check |
| --- | --- | --- |
| PRE-01 | **Preprocessing → Actions → Segment & BGC** and automatic batch joint preprocessing on complex H5. | Cover all four combinations of embedded corr/seg. Verify independent reuse, generated mask activation, correction applied once, and separate H5 results when the model computes missing fields. Check reuse of loaded joint inputs and source rereads after changes or on explicit reruns. Check the `autoflow-run` path, sidecars, per-phase predictions and merged BGC for one GPU and an explicit list of GPUs. |
| PRE-02 | **Segment & BGC** on normalized magnitude/velocity H5, including DICOM conversion. | Check traditional BGC where needed, prompted/imported segmentation workflow, and reuse for a source marked already corrected. |
| PRE-03 | **Preprocessing → Actions → Regenerate BGC…** and traditional BGC in CLI/API. | Exercise joint, WRLS + ARTO and MSAC where supported, optional vessel exclusion, alternate parameters, original phase re-read, source/cache policy and downstream invalidation. |
| PRE-04 | **Unwrap Phase**, quick settings and **Revert unwrapping**. | Check method-specific options and required inputs, mask sources, disabled/missing-mask behavior, wrap support/count/difference displays, output and restoring phase/velocity. |
| PRE-05 | Dual-VENC unwrap targets **LV / HV / Both / Off** and **Dual-VENC Reconstruction**. | Verify side-specific correction, mask use, reconstruction parameters, LV/HV handoff and dependent state after rerun. |
| PRE-06 | **Noise Removal** visualization and measurement sections, preview content and reset. | Vary each threshold/method and reset. Verify PC-MRA display mask and quantitative screen can change independently, with distinct anatomical/effective ROI areas. |
| PRE-07 | **Generate PC-MRA**. | Verify one phase-resolved result from current velocity, correct availability/refresh after preprocessing, and export when requested. |
| PRE-08 | Embedded, imported, generated and edited segmentation sources. **Input & QC → Import Segmentation…** or the segmentation dock. | Import 3D and 4D NIfTI/NRRD after both H5 and DICOM loading. Check static reuse, phase count, NRRD phase-axis order, aligned and reoriented/resampled geometry, provenance, source switching and cancellation. |
| PRE-09 | CLI/API segmentation modes and models. | Exercise embedded/external/model-generated cases, nnUNet and nnUNet4D, threshold compatibility, model/device/fold settings, cache reuse/force, and segmentation-only runs. |
| PRE-10 | Segmentation dock label list, visible/opacity, source, import and save. | Verify label values/names/colors and overlay consistency. Export then re-import a supported mask and verify geometry and provenance. |
| PRE-11 | **Post-process Segmentation…** and optional connected component cleanup. | Exercise 3D per-frame and cardiac-cycle 4D cleanup, volume thresholds, preview/apply/cancel, largest-component settings where exposed, and downstream refresh. |
| PRE-12 | **Edit Segmentation… / Open in SpatioTemporal Labeler**. | Check native/editing geometry and selected image channels, time-aware labels, saving/re-importing changes, original source recovery, case-switch guard and absence of the optional editor. |
| PRE-13 | **Preprocessing → Prepare Case**, plan summary beside the view preset, full stage plan and settings. | Verify that valid corr and segmentation exclude Segment & BGC from dispatch, a single missing result is filled independently, and optional unwrap, DV reconstruction, noise and PC-MRA follow currentness. Verify the plan menu, Rerun Stage, and explicit Regenerate BGC. |

Details are in [Segmentation](../features/segmentation.md), [BGC](../features/background-phase-correction.md), [Unwrapping](../features/phase-unwrapping.md), [Dual VENC](../features/dual-venc.md) and [Noise removal](../features/noise-removal.md).

## Centerlines, planes and edits

| ID | Capability and entry point | Acceptance check |
| --- | --- | --- |
| GEO-01 | **Generate Skeleton**, per-group settings, and 1 mm topology with native-grid measurement masks. | Verify temporal voting, group and component filtering, optional morphology, branch-wise skeleton extraction and the absent-segmentation guard. Compare ordered skeleton points and masks after local cropping and phase-contiguous processing. Check CPU and CUDA results and fallback. Restore an older workspace with contact-surface settings and confirm that regeneration uses the current branch-wise method. |
| GEO-02 | **Edit Skeleton**. | Select and manipulate points, test click/multiselect/box, delete and move, verify undo/redo, cancel, commit and reconstruction of dependent geometry. |
| GEO-03 | **Generate Graph**, centerlines and path smoothing. | Verify mask clipping before ring removal, survival of coherently reversing paths under per-phase Flow-C, the default nine-edge terminal cutoff, and junction, component, cycle and path grading output. Inspect grouped hierarchy, references, unresolved direction and QC evidence. |
| GEO-04 | **Edit Graph**. | Test node drag/move-to-cursor, edge/chain selection, connect/disconnect, undo/redo and commit. Check generated planes and manual planes after geometry changes. |
| GEO-05 | **Generate Planes** and **Centerline & Planes → Build Centerlines & Planes**. | Confirm skeleton → graph → planes and test the shared default plan, label-specific anchors, manual/custom plans, insufficient support, FOV warnings and missing labels. Verify inferior AAO and superior DAO anchor selection. For both PCAs, check BA arc-length ranking, mixed-label and PCA-only entry paths, and QC for unresolved entries. Check physical arm selection at cerebral, pulmonary, vertebral and portal junctions, MCA precedence when the PCA connection branches upstream, separate portal inlets, the BA common trunk and connection fallback receipts. Check that Defaults disables LTS, RTS, SSS and StrS, and that a custom plan can re-enable their placements. |
| GEO-06 | Plane plan editor. | Exercise label and path rules, anchors/directions/distance/fraction, per-path generation, loading/saving plans and restoring defaults. Check provenance and omitted placements. |
| GEO-07 | **Add Plane**, add at cursor/coordinates, on path, or at normal offset. | Confirm initial center/normal, control of offset, selected-path association, and unbound manual planes. |
| GEO-08 | **Edit plane** and **Edit contour** in the right panel; object menus in Browser and 3D. | Verify unlock, translation and rotation handles, wheel movement, live preview, cancel/done and edit history. Confirm expected invalidation after committing. |
| GEO-09 | **Edit contour** with Freehand, Spline and Livewire, image refinement and per-phase ROI. | Verify multi-join Freehand edits, endpoint snap limits and enclosing loops. Check that inward strokes keep the larger piece and equal areas retain the original ROI. Verify Spline anchors and Livewire edge tracing on the measurement slice, point removal, cancel, single-step undo and immediate measurement scheduling. Verify All phases copies the finished polygon. Verify Track phases follows translation and area changes on a fixed measurement plane, preserves manual phases, leaves low-confidence frames unchanged, and applies the result in one undoable draft edit. Test current/all phase scope, reuse and interpolation, apply/cancel, undo/redo and propagation to area/flow/velocity. Verify that bright neighbouring labels cannot alter a labelled contour, that each phase follows the component at its centre, and that binary-seed image refinement stays local. Check FOV edges. |
| GEO-10 | Rename, reverse positive direction, select/delete planes and edit history. | Check name propagation, default-name generation for legacy records and preservation of a custom name. Verify stable IDs, signed flow and normal consistency after reversal, multi-selection, deletion and undo. |
| GEO-11 | Plane coordinate **Import / Export**, CLI/API reuse. | Round-trip selected/all positions across local, world and relative-centerline modes. Check ID, origin, velocity normal and re-measurement on the target case. |
| GEO-12 | Geometry edit guards, drafts and stale measurements. | Try switching case or running downstream actions while a draft is active. Confirm atomic commit/rollback and report the current/stale status after edits or failed recompute. |

Details are in [Skeleton](../features/skeleton.md), [Graph and paths](../features/graph-paths.md), [Centerline smoothing](../features/centerline-smoothing.md) and [Planes](../features/planes.md).

## Measurement and flow visualization

| ID | Capability and entry point | Acceptance check |
| --- | --- | --- |
| HEM-01 | **Basic Metrics**, CLI/API plane measurements, and **Maximum processes** for automatic parallelism. | Verify ROI area/effective area, signed flow, forward/reverse volume, velocity, phase counts, cycle summaries, pixelwise results and analytic reference tolerances. Check serial selection for small workloads and the formula for larger workloads. Verify the default available logical CPU limit, custom limits, memory constraints and workspace persistence. Exercise the GUI control, CLI flag and config/API setting, and compare serial and parallel metrics and QC. |
| HEM-02 | **Measurements**, fixed right details and plane curves. | Switch adjacent planes without inserting Browser rows or resizing panes. Verify plane edits, phase cursor, units, metric switching, pinned statistics, copy details and stale values. |
| HEM-03 | **Advanced Metrics → WSS**. | Verify native-wall support, wall direction and units, available surface/plane results and changes across phases. |
| HEM-04 | **Advanced Metrics → TKE**, conditional on input. | Use a supported input with TKE/signal data and a normalized case without it. Check actual TKE values and playback on the former and clean unavailability on the latter. |
| HEM-05 | **Advanced Metrics → Pressure**. | Check pressure gradient, relative pressure, supported-gauge components, centerline profiles and valid drops, with pressure phantoms and derived-layer toggles. |
| HEM-06 | **Calculate Pressure Difference** for two planes. | Verify ordered sign, Pa/mmHg, common-gauge validity, saved comparisons, selection and dependent refresh after an edit. |
| HEM-07 | **Advanced Metrics → Vortex**. | Toggle requested vorticity, Q and swirling strength families. Verify distinct scalar fields, current support, color scale and exports. |
| HEM-08 | **Set up PWV…**. | Set group/waveform/method, foot or correlation parameters, distance/time/wrap options, and run with adequate and inadequate timing/spatial support. |
| HEM-09 | **Generate Streamlines**, 3D. | Verify current-phase trajectories, full FOV / segmentation / noise region, random vs uniform seeds, anisotropic spacing, speed/line/tube settings, cache and CPU/GPU agreement where available. |
| HEM-10 | **Pathlines** for all planes, a path, one plane or selected planes. | Verify seed region/distribution, 3D release/time and breath of phases, tracks/trails, opacity/color, head shape and speed, result accumulation/reuse and cancellation. Compare all-phase display preparation time and check clipped coordinates, topology and color data. |
| HEM-11 | **Planes & Measurements → Calculate Metrics**, stage plan and settings. | Verify missing/stale basic and selected advanced metrics, reuse and optional data skips. Confirm separate Streamlines and Pathlines actions and the explicit rerun. |

Details are in [Metrics](../features/metrics.md), [WSS](../features/wss.md), [TKE](../features/tke.md), [Pressure](../features/pressure.md), [Vortex kinematics](../features/vortex-kinematics.md), [PWV](../features/pwv.md), [Streamlines](../features/streamlines.md) and [Pathlines](../features/pathlines.md).

## 3D and 2D display

| ID | Capability and entry point | Acceptance check |
| --- | --- | --- |
| VIS-01 | Browser tree, right details panel and selection. | Traverse groups/subgroups, references, paths, planes and global layers. Verify click/3D pick selection, Ctrl/Shift selection, preserved expansion/scroll and independent eye toggles. |
| VIS-02 | Layer and group visibility, opacity, delete, selected-item overlay and category toggles. | Exercise per-layer, subgroup and all-plane/all-pathline controls, mixed state, appearance edits, reset, and dependent removal. |
| VIS-03 | **Settings → 3D Colorbar Layout…** or **Appearance → Layout…**. | Try Top/Bottom/Left/Right and custom orientation, length, thickness, x/y, title size, label size and visibility. Check viewport clamping, live preview, Apply, Cancel/Esc, Restore Defaults, workspace snapshot restore and current-view video. |
| VIS-04 | Right-click a continuous 3D colorbar → **Color limits… / Reset to automatic**. | Change Minimum/Maximum, reject inverted/equal/nonfinite values, verify mapper range and ticks, kPa/m in the pressure-gradient dialog, independent layer limits, cardiac phase transitions and workspace restore. Check categorical legends and bar hit-testing separately. |
| VIS-05 | 3D layer appearance, palette, units, Window/Level/Auto. | Compare volume, velocity, surface and trajectory styling; check fixed/manual vs automatic ranges and matching legend and rendered values. |
| VIS-06 | 3D camera, background, viewport and orientation marker. | Rotate/pan/zoom, use standard anatomical views and axes visibility, adjust background, cycle/select marker, test size, axis reversal and VTP import/export. Check preserved camera and numeric coordinates. |
| VIS-07 | Ortho standard/selected-plane layout, linked cursor and navigation. | Exercise slice stepping, zoom/pan, reset, reorder, maximize/restore and selection transfer. Confirm orientation labels, physical axes, titles and pinned measurement cut. |
| VIS-08 | **Content** source selection. | Open available magnitude, PC-MRA, flow components, speed, correction/wrap, noise and derived sources. Check signed through-plane flow with a selected cut, defaults on case change and unavailable layers. |
| VIS-09 | **Display → Image** and 2D scalar colorbars. | Exercise colormap/interpolation and per-slice/current-frame/across-phase/manual limits, drag window/level, verify independent range sharing and per-view/source persistence. |
| VIS-10 | **Display → Overlays / View** and 2D colors/labels/guides. | Adjust segmentation label color/visibility/opacity, ROI and noise overlay styles, crosshair/guides, backgrounds, orientation labels, linked navigation, bar width/font/visibility and saved defaults. |
| VIS-11 | **Display → Flow**, 2D slice streamlines and 3D projection. | Run each overlay separately and together; check source filtering, viewport/cut slab, density/arrows/opacity, fixed or speed colors and independent/shared legends as applicable. |
| VIS-12 | **Content → 3D Render**, volume/MIP and movable orthogonal cuts. | Add, switch, re-add, show/hide and drag cuts from active scalar content. Check range, opacity, data/order/origin, mouse interaction quality and source capability. |
| VIS-13 | Shared imaging timeline, previous/next, keyboard, scrubbing, Play/Pause and Playback settings. | Verify consecutive acquired phases, effective FPS, cache warm-up, available views, no stale pixels after edits, and restoration after export. Verify all phases of every dynamic 3D layer are prepared before its first timeline interaction. Measure cache construction, Play/Pause timer cadence, frame capture rate and the independent 2D refresh cost. Compare per-phase images after reuse of metric surface projection weights. |
| VIS-14 | App shell, window icon, docks, logs, theme, and action settings. | Verify that the surfing penguin window icon matches the README and the Windows launcher. Check menus and workflows, dock reopen/visibility, light/dark rendering, right-click and keyboard access, Basic/Advanced fields, reset/apply/save-and-run behavior and tooltips. |
| VIS-15 | Linux GUI rendering modes. | Exercise server EGL/Qt rendering, supported native desktop presentation and forwarded remote display where configured. Measure 3D rotation and pan separately. Record OpenGL renderer, preview and stationary viewport sizes, capture/paint time and transport separately. |
| VIS-16 | Plane and path display controls, selection highlights, and measurement labels. | Test selected-only plane display, plane outline/size controls, centered anatomical cuts and aligned annotations. Check visibility, readability and interaction after resizing or switching cardiac phase. |
| VIS-17 | Four resizable workspace areas and **3D overview / Plane review** presets. | Drag all three dividers after loading a case. Switch presets and return to check per-preset imaging widths. Select another plane while the right panel is open and verify widths and Browser scroll remain stable. |
| VIS-18 | Shared horizontal 2D colorbar below the cuts. Right-click for color limits, automatic limits and colormap. | Verify that all Plane review cuts use the same limits and lookup table. Reject reversed limits, change ranges and maps, switch phases and Content, then restore automatic limits. Check independent 3D display state. |

Details are in [GUI](../user/gui.md), [Viewer display](../features/viewer-display.md), [PC-MRA and Content rendering](../features/pcmra-volume-rendering.md), [Streamlines](../features/streamlines.md) and [Pathlines](../features/pathlines.md).

## QC, reports and delivery

| ID | Capability and entry point | Acceptance check |
| --- | --- | --- |
| OUT-01 | **Review & Export → QC Marks and Notes**, staged checks and scene markers. | Exercise inputs, preprocessing, mask support, topology, placement and consistency. Verify selecting a row/marker, warning vs execution error, stale state, review note persistence and recovery on rerun. |
| OUT-02 | **View QC Report** and **Export Analysis Report…**. | Open a single-case report. Exercise Overview/Processing/3D Review, clicking a Flow-C path and selecting retained or resegmented audit rows, recorded node counts, scores, cutoffs and reasons, raw and smoothed path comparisons, the posterior default and reset orientation with patient L/R in both 3D views, missing-plane counts and omission reasons in **Plane Placement** (including a filtered vessel without a resolved count), three-part plane rules below the measurements, measured phase-specific 3D contours, default plane visibility and focus. Check offline branding, curve currentness, and unavailable results. |
| OUT-03 | **Open Batch QC…** and batch HTML. | Verify one-click sidebar switching, keyboard and button navigation through filtered cases, the **No Pass** and **Plane path changed** filters and their combined option, opening directly in 3D Review, per-case pass/fail decisions and comments preserved after switching and reload, a Planes changed badge for previously passed cases until re-reviewed, portable links and unavailable cases. |
| OUT-04 | **Generate full segmentation QC**. | Generate detailed per-label/phase evidence on demand. Check publish, stale state, partial-work protection, and readability of label/phase findings. |
| OUT-05 | **Export QC Report**, **Plane Measurements…**, **Export Planes…** and case folders. | Check formats, data/currentness, selected vs all semantics, settings/file pickers and browse/output folder. Reopen outputs and check names, metadata and units. |
| OUT-06 | **Generate QC Videos**. | Render available computed families, confirm data/settings cache keys, embedded playback and MP4/WebM companions. Confirm optional families skip when absent. |
| OUT-07 | **Export Videos…** and CLI/API family video options. | Export selected plane, WSS, TKE, pressure and streamline videos with applicable data. Check output dimensions, frame count, timing and cancellation or partial failure. |
| OUT-08 | **Export Current 3D View Video…**. | Capture visible layers with current colors/ranges and current phase, requested cycles, resolution, FPS and marker choice. Decode MP4 and verify restoration of camera/phase/display. |
| OUT-09 | **Export Rotating 3D View Video…**. | Check screen/patient axis, direction, angle, speed and rotation duration. Decode first/middle/last frames; verify state restoration and preservation of an existing file after cancellation. |
| OUT-10 | Saved workspace/results and output compatibility. | Verify analysis exports, JSON/H5/NPZ schemas, label grids/provenance and snapshot restoration of appearance/selection/measurement controls. |
| OUT-11 | CLI case/batch and public Python API. | Run a single case and mixed batch, inspect progress, exit status, skip/retry behavior, stale and partial outputs, requested metrics/media and public results from `run_case`, `run_batch`, `build_workspace` and GUI launch. |
| OUT-12 | Packaging and installed entry points. | Check startup, package version, dependencies, model discovery, GUI/CLI command smoke and optional connector/backend availability on the target platform. |

Details are in [QC](../features/quality-control.md), [Reports](../features/reports.md), [Videos](../features/videos.md), [Outputs](../user/outputs.md), [CLI](../user/cli.md) and [Python API](../user/python-api.md).

## Acceptance runs and timing

- Use the five import scenarios in IN-04 and PRE-01/PRE-02 as workflow runs. Add DV, TKE-capable input, optional Labeler and a calibrated analytic phantom where the checks require them. An embedded mask tests reuse. Model inference requires its own cold run.
- Time the registered DV case with embedded corr and seg inactive for a whole-pipeline benchmark. Record cold and reuse runs separately. Keep a fixed checkpoint, parameters, source storage, viewport pixels, visible layers and display backend for paired measurements. See [Performance](performance.md).
- Record compute and output-writing times separately from button-to-result time where possible. For display, record first layer preparation, individual interaction latency, steady-state frame p50/p95, and export time. Compare speed against identical quantitative and visible outputs.
- Use the existing smoke and phantom suites for automated checks. Verify actual file dialogs, multi-step flows, rendering, configuration persistence, paint/interaction latency and recovery on the target desktop/renderer where appropriate.
