# Changelog

[GitHub Releases](https://github.com/AssociatedPrimeIdeal/AutoFlow/releases) contains the changelog for each published version and its downloadable files. Each automatic application release lists non-merge commits since the preceding version, links each change to its commit, and includes a full code comparison.

Pushes to `dev` publish the next numbered Windows release after Linux regression tests and Windows portable verification pass. Pull requests, manual CI runs and pushes to `main` run the Linux tests only. Publication failures stay in drafts until a successful retry.

## Unreleased

DICOM conversions now preserve measured pixel spacing, patient orientation and slice positions, including reversed and oblique stacks. Segmentation import, NIfTI export and the Labeler exchange use this patient geometry on both native and 1 mm grids. Reopening a legacy AutoFlow conversion via its original DICOM directory creates a sibling `.geometry-v2.h5` and keeps the old file and its annotations. In **Save Active Segmentation**, choose **NIfTI - active label grid** to keep acquired voxels or retain fine-grid edits. Choose **NIfTI - 1 mm editing grid** to export the resampled display mask. Ordinary H5 files without a patient affine retain their previous geometry.

Opening a multi-acquisition H5 shows the available groups, VENC, cardiac phases and segmentation. The window title identifies the selected case. Each group's explicit VENC has priority over the root calibration. Segmentation write-back targets the active group, and Labeler uses separate sidecars for acquisitions that share an H5.

Background phase correction on normalized physical velocity preserves velocities outside the wrapped VENC range. Unwrapping diagnostics use the selected encoding throughout. Selecting **Both** writes `lv_` and `hv_` arrays in `phase_unwrap.npz`. Applying or reverting changes to working velocity marks dependent measurements for recalculation. An empty-mask retry preserves an active unwrapping result.

The plane editor identifies the plane and phase. **Apply** commits the draft, with **All phases** selected by default. Drag the cyan centre in any slice to move the plane, and start a contour stroke outside the handle in the measurement slice. A cross-case JSON import through **Place planes** calculates area, flow and velocity using the target case. PV and other vessel plans can combine fixed-spacing and percentage placements. Measurements can display an outdated curve as a dashed historical trace and recalculate the affected results. WSS curves leave gaps where a plane has no valid wall samples. The phase sample count and the fraction of phases with available WSS are shown in the measurement view and report; valid measured zero remains 0 Pa.

The plane context menu now offers a method submenu under **Calculate Pressure Difference**. Choose the reconstructed field, advective pressure difference, modified Bernoulli or experimental local virtual work to calculate the ordered pair and open its curve in Measurements. The reconstructed-field option also supports experimental WLS in the GUI, CLI and Python.

The full phantom generator now includes `dynamic-lumen.h5`, a 20-phase moving-wall tube with reference pressure, cross-sectional area, flow and segment storage for two fixed measurement planes.

The stage menus now let users select individual steps. Right-click a configurable action to open its parameters. New grouped mask, skeleton, graph and fork layers start at 50% opacity.

The 3D marker offers six animals with a fixed patient-left heart, a labelled cube and a compass. Both direction models show camera-linked edge and Near/Far labels. Import static VTP, STL, PLY, OBJ and GLB models from the marker menu. Plane Appearance now has one content menu with Default and all available 2D View fields. Selecting a field displays its fill and smoothed contour. New planes have a fixed rim with automatic lumen fit and inner contour off. Visible overlays update on demand as the displayed phase changes. Plane details open expanded and the cycle summary appears above the curve with Net flow first.

Freehand contour editing shows the pen tip and current stroke on the measurement slice. Speed-coloured overlays share the image legend slot during editing. Streamline geometry presets express spacing and tube diameter in voxels with jet as the default colormap. Pathlines add anatomical direction colouring and a half-voxel sampling shortcut for smooth turns.

The shared plane plan places both PCAs at 10%, both MCAs at 20%, and bilateral vertebral and venous outflow planes at 40% and 50%. BA, SMV, SV and both pulmonary daughters use 8 mm at their existing anatomical references. Load **Defaults** in an existing workspace and regenerate planes to apply the offsets. See [default branch rules](../features/planes.md).

The shared plane plan disables automatic measurements for LTS, RTS, SSS and StrS. Enable the labels in a custom plan to place their measurement planes.

Automatic basic metrics use a square-root rule based on the number of plane-phase evaluations, with a serial threshold for small workloads. **Basic Metrics → Maximum processes** overrides the default limit of the available logical CPU count. Skeleton generation keeps each phase of the 1 mm group masks contiguous for component filtering.

Skeleton generation uses separate passes for configured systemic branches. Older workspaces open normally, and rebuilding the skeleton and graph applies the current method. The **Contact surface** option has been removed from the GUI, CLI and API. Dynamic 1 mm label resampling writes each phase contiguously to reduce skeleton preparation time.

PC-MRA keeps its selected 3D colormap when the layer is rebuilt. Newly generated PC-MRA QC videos use the same colormap as the 3D layer. 3D PC-MRA defaults to Strong coherence weighting. Choose Medium or Off in **Noise Removal → PC-MRA rendering**.

In 3D View, left-click to select a plane or centerline path, Ctrl+left-click to toggle planes, and right-click to open the object's menu. The path menu adds a batch of cross-sections. Its dialog asks for the plane count and offers spacing and end margins under **Advanced Parameters**.

Planes use label-based names such as `AAO 1`. In the GUI, new planes use the label found by their automatic contour. **Rename Plane…** changes the saved display name in the Browser and QC HTML.

**Browser → … → View QC Report** opens the current HTML in a browser, including a preview when no case is loaded. The GUI uses `Documents/AutoFlow/Results` by default. Case folders include H5 group names and LV/HV/DV selections. Manual GUI exports use filenames timestamped to the second. See [results folders and filenames](outputs.md#results-folders).

The GUI's **Preprocessing** stage combines segmentation and background correction. **Segment & BGC** fills missing results with the Dataset7020 joint checkpoint. Its context menu opens segmentation editing, small-island cleanup and correction regeneration. For DV, set **Unwrap Phase** to Off, LV, HV or Both before reconstruction. See [GUI workflow](gui.md).

LPCA planes use the anterior-most eligible BA–LPCA transition on a physical fork arm. The entry must lie within eight working voxel lengths of the fork and the continuous LPCA interval must be at least two working voxel lengths long. RPCA planes use the medial BA entry with a superior tie-breaker. If the BA entry cannot be resolved, each PCA uses its unique upstream flow-entry path. Placement uses 10% of the continuous PCA interval from the selected entry. MCA planes use a sustained outward MCA arm when the ICA connection leads into a mixed ACA/PCA junction.

Graph generation supports whole-path loop cleanup immediately after Flow-C. The default `skeleton.json` settings apply a strict C < 0.60 upper bound and allow direct label contacts to disappear. Whole-path cleanup now uses an empty default label exclusion list, so PCA, MCA, ACA and BA participate when eligible. See [Graph and paths](../features/graph-paths.md) for the run order and the configuration keys.

The default portal plan places a plane 8 mm upstream of each independent SMV or SV inlet, using the arc-length midpoint for shorter inlets. When SMV and SV share a confirmed three-way skeleton junction, its physical vertex is the distance origin. The resolver can confirm the same junction across short label transitions. The plan places three planes along the common PV trunk before its first liver-side fork. The plane-layout QC records inlets and PV routes that cannot be measured. See [portal plane placement](../features/planes.md#portal-inlets-and-the-common-pv-trunk).

## v2.0.0

Source and inference-model baseline. The current locked model resources were moved from `windows-models-20261106` to this normal version tag without changing model bytes or checksums. The obsolete `windows-models-20261017` release and both date-based tags were removed.

This baseline provides source and model resources. Windows portable application downloads start with the next successful push release, `v2.0.1`; see [Windows portable application](windows-portable.md).

Maintainers: see [Windows builds and releases](../developer/windows-packaging.md) for version selection, model assets, release notes, and publication checks.
