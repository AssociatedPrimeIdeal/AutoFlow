"""Plane edit transactions inside the existing Selection panel."""

from .theme import semantic_button
from .theme import SemanticButtonBox
import copy

import numpy as np
from PySide6 import QtCore, QtGui, QtWidgets

from ..core.models import ObjectKind, PlaneData
from ..core.plane_state import (invalidate_planes, metric_validity, mutation_snapshot,
    plane_signature, refresh_plane_consistency, selected_metric, stamp_metric, workspace_signature)
from ..algorithms.paths import (_path_cumulative_distance, _path_point_at_distance,
    _path_tangent_from_segment, _project_point_to_path)
from ..plane_io import assign_plane_names, make_manual_plane, set_contour_plane_name
from .plane_tasks import PlaneCalculationQueue
from .plane_measurements import remember_unsampled_curves


_FREE_PLANE_NORMAL = (0.0, 0.0, 1.0)
_DEFAULT_NORMAL_OFFSET_MM = 15.0


def _basis(normal):
    n = np.asarray(normal, dtype=float)
    n = n / np.linalg.norm(n)
    u = np.cross(np.eye(3)[int(np.argmin(np.abs(n)))], n)
    u /= np.linalg.norm(u)
    return u, np.cross(n, u)


def transport_plane_basis(axis_u, axis_v, new_normal):
    """Minimal rigid rotation, continuous across canonical reference-axis ties."""
    u, v = np.asarray(axis_u), np.asarray(axis_v)
    old = np.cross(u, v)
    old /= np.linalg.norm(old)
    target = np.asarray(new_normal)/np.linalg.norm(new_normal)
    cross = np.cross(old, target)
    cosine = float(np.clip(np.dot(old, target), -1, 1))
    if cosine < -1+1e-10:
        return u.copy(), -v.copy()
    skew = np.array([[0, -cross[2], cross[1]], [cross[2], 0, -cross[0]], [-cross[1], cross[0], 0]])
    rotation = np.eye(3)+skew+skew@skew/max(1+cosine, 1e-12)
    return rotation@u, rotation@v


class _PlaneCommand(QtGui.QUndoCommand):
    def __init__(self, owner, before, after, text):
        super().__init__(text)
        self.owner, self.before, self.after = owner, before, after
        self.initial = True

    def redo(self):
        if self.initial:
            self.initial = False
        else:
            self.owner._restore_plane_snapshot(self.after, persist=True)

    def undo(self):
        self.owner._restore_plane_snapshot(self.before, persist=True)


class PlaneEditingMixin:
    def _begin_roi_transaction(self, index):
        self._roi_before = mutation_snapshot(self.workspace)
        if self._play_timer.isActive():
            self._on_pause()

    def _finish_roi_transaction(self, index, changed):
        before = getattr(self, "_roi_before", None)
        self._roi_before = None
        if changed and before is not None:
            self._on_plane_roi_changed(index)
            self._plane_undo_stack.push(_PlaneCommand(self, before, mutation_snapshot(self.workspace), "Edit ROI"))
        self._last_quality_report = None
        self._refresh_selection_info()
        self.ortho_viewer._update_plane_metric_label()

    def _initialize_plane_transactions(self):
        self._plane_edit_session = None
        self._plane_preview_result = None
        self._plane_draft_undo, self._plane_draft_redo = [], []
        self._plane_gesture_before = None
        self._plane_undo_stack = QtGui.QUndoStack(self)
        self._plane_jobs = PlaneCalculationQueue(self)
        self._plane_jobs.ready.connect(self._plane_result_ready)
        self._plane_jobs.failed.connect(self._show_blocking_error)
        self._plane_jobs.idle.connect(self._refresh_plane_edit_controls)
        self._plane_preview_timer = QtCore.QTimer(self)
        self._plane_preview_timer.setSingleShot(True)
        self._plane_preview_timer.setInterval(30)
        self._plane_preview_timer.timeout.connect(self._preview_plane_geometry)
        self._plane_flow_timer = QtCore.QTimer(self)
        self._plane_flow_timer.setSingleShot(True)
        self._plane_flow_timer.setInterval(120)
        self._plane_flow_timer.timeout.connect(self._calculate_draft_plane_flow)

    def _plane_display_metric(self, index):
        """Keep draft readings in the GUI, outside committed/exported metrics."""
        session = self._plane_edit_session
        if session is not None and session['index'] == int(index):
            result = self._plane_preview_result
            plane = self.workspace.planes[int(index)]
            if (result and result['metric'] and result['signature'] == plane_signature(plane)
                    and result['input_signature'] == workspace_signature(self.workspace, include_analysis=False)):
                return dict(result['metric'], _preview=True)
            return None
        return selected_metric(self.workspace, index)

    def _queue_draft_plane_flow(self, *, immediate=False):
        if self._plane_edit_session is None:
            return
        self._plane_preview_result = None
        if self._plane_gesture_before is not None:
            self._plane_flow_timer.stop()
        else:
            self._plane_flow_timer.start(0 if immediate else 120)
        self.ortho_viewer._update_plane_metric_label()

    def _calculate_draft_plane_flow(self):
        session = self._plane_edit_session
        if session is None or self._plane_gesture_before is not None:
            return
        index = session['index']
        plane = self.workspace.planes[index]
        self._schedule_plane_calculation(index, auto_contour=self._draft_needs_auto_contour(plane, session),
                                         preview=True, name_from_contour=session['kind'] == 'add')
        self.ortho_viewer._update_plane_metric_label()

    def _draft_needs_auto_contour(self, plane, session):
        from ..core.plane_state import requires_manual_contour, has_manual_contour
        from ..algorithms.geometry_grid import measurement_segmentation
        geometry = measurement_segmentation(self.workspace)
        if geometry.binary is None or session.get('auto_contour_initialized'):
            return False
        missing = any(str(t) not in plane.roi_edit_operations for t in range(self.workspace.time_count()))
        return bool(session.get('geometry_changed') or requires_manual_contour(plane)
                    and (not has_manual_contour(plane) or missing))

    def _record_plane_roi_draft(self):
        if self._plane_edit_session is None:
            return False
        plane = self.workspace.planes[self._plane_edit_session['index']]
        self._plane_draft_undo.append({'plane': copy.deepcopy(plane),
            'u': copy.deepcopy(self._plane_axis_u), 'v': copy.deepcopy(self._plane_axis_v)})
        self._plane_draft_redo.clear()
        return True

    def _plane_roi_preview_changed(self, index):
        if self._plane_edit_session is None or self._plane_edit_session['index'] != int(index):
            return
        self.ortho_viewer.refresh_plane_contours()
        self._queue_draft_plane_flow(immediate=True)
        self._refresh_plane_edit_controls()

    def _toggle_plane_contour_tool(self, checked):
        viewer = self.ortho_viewer
        index = viewer._selected_plane_idx
        if not checked:
            if index is not None and 0 <= int(index) < len(self.workspace.planes):
                plane_id = self.workspace.planes[int(index)].plane_id
                if self._plane_jobs.is_tracking(plane_id):
                    self._plane_jobs.cancel_plane(plane_id)
            viewer._roi_transaction = None
            viewer._stop_plane_roi_editor()
            self._refresh_plane_edit_controls()
            return
        if index is None or not 0 <= int(index) < len(self.workspace.planes):
            return
        if abs(viewer._plane_browse_offsets["axial"]) > 1e-8:
            viewer._stop_plane_roi_editor()
            self.statusBar().showMessage("Return to the selected measurement slice (0 mm) to draw its contour.", 6000)
            return
        if self._plane_edit_session is None:
            if self._pipeline_running_guard("editing a contour"):
                viewer._stop_plane_roi_editor()
                return
            self._activate_plane_drag_widgets(int(index))
            return
        if self._plane_edit_session['index'] != int(index):
            return
        plane = self.workspace.planes[int(index)]
        if viewer._roi_transaction is not None and viewer._roi_transaction[0] is plane:
            return
        viewer._roi_transaction = (plane, copy.deepcopy(viewer._snapshot_plane_roi(plane)))
        viewer._roi_edit_frame = int(self.workspace.current_t)
        viewer._roi_scope_base = copy.deepcopy(plane.roi_edit_operations)
        viewer._plane_roi_workspace = self.workspace
        viewer._plane_roi_planes = tuple(self.workspace.planes)
        blocker = QtCore.QSignalBlocker(viewer.btn_edit_contour)
        viewer.btn_edit_contour.setChecked(True)
        del blocker
        viewer.roi_edit_tools.show()
        viewer.btn_undo_plane_roi.hide()
        viewer.btn_redo_plane_roi.hide()
        viewer.btn_apply_plane_roi.hide()
        viewer.btn_cancel_plane_roi.hide()
        viewer._contour_tool_changed()
        viewer._edit_boundary = viewer._current_edit_boundary()
        viewer._edit_boundary_ready = True
        self._refresh_plane_edit_controls()

    def _build_plane_transaction_controls(self, layout, *, source_layout=None, actions_layout=None):
        self.combo_plane_add_source = QtWidgets.QComboBox()
        self.combo_plane_add_source.addItems(["At cursor", "On selected path", "After previous plane"])
        self.combo_plane_add_source.setCurrentIndex(2)
        (source_layout if source_layout is not None else layout).addWidget(self.combo_plane_add_source)
        self.plane_geometry_toggle = QtWidgets.QToolButton()
        self.plane_geometry_toggle.setText("Adjust plane")
        self.plane_geometry_toggle.setToolButtonStyle(QtCore.Qt.ToolButtonTextBesideIcon)
        self.plane_geometry_toggle.setCheckable(True)
        self.plane_geometry_toggle.setArrowType(QtCore.Qt.RightArrow)
        self.plane_geometry_toggle.toggled.connect(self._toggle_plane_geometry)
        layout.addWidget(self.plane_geometry_toggle)
        self.plane_edit_tools = QtWidgets.QWidget()
        form = QtWidgets.QFormLayout(self.plane_edit_tools)
        self.plane_gesture_hint = QtWidgets.QLabel("Drag a cyan handle to move or the orange tips in 2D to rotate.")
        self.plane_gesture_hint.setWordWrap(True)
        form.addRow(self.plane_gesture_hint)
        form.setContentsMargins(0, 0, 0, 0)
        form.setRowWrapPolicy(QtWidgets.QFormLayout.WrapAllRows)
        form.setFieldGrowthPolicy(QtWidgets.QFormLayout.AllNonFixedFieldsGrow)
        from .parameter_help import bind_help
        self.plane_center_controls, self.plane_normal_controls = [], []
        for caption, target, minimum, maximum in (
                ("Center LR / AP / FH (mm)", self.plane_center_controls, -10000, 10000),
                ("Normal LR / AP / FH", self.plane_normal_controls, -1, 1)):
            row = QtWidgets.QWidget()
            row_layout = QtWidgets.QHBoxLayout(row)
            row_layout.setContentsMargins(0, 0, 0, 0)
            for _ in range(3):
                spin = QtWidgets.QDoubleSpinBox()
                spin.setSizePolicy(QtWidgets.QSizePolicy.Ignored, QtWidgets.QSizePolicy.Fixed)
                spin.setMinimumWidth(76)
                spin.setRange(minimum, maximum)
                spin.setDecimals(3)
                spin.setSingleStep(.5 if maximum > 1 else .05)
                spin.setKeyboardTracking(False)
                spin.editingFinished.connect(self._apply_plane_numeric_controls)
                target.append(spin)
                row_layout.addWidget(spin)
            form.addRow(caption, row)
            bind_help(form, row, "Local physical centre coordinates in millimetres, ordered LR/AP/FH." if target is self.plane_center_controls
                      else "Plane normal direction in LR/AP/FH. A non-zero vector is normalised when applied.")
        self.check_plane_path_locked = QtWidgets.QCheckBox("Locked to path")
        self.check_plane_path_locked.toggled.connect(self._plane_path_lock_changed)
        self.spin_plane_distance = QtWidgets.QDoubleSpinBox()
        self.spin_plane_distance.setRange(0, 10000)
        self.spin_plane_distance.setSuffix(" mm")
        self.spin_plane_distance.setDecimals(2)
        self.spin_plane_distance.setKeyboardTracking(False)
        self.spin_plane_distance.editingFinished.connect(self._move_plane_to_distance)
        form.addRow(self.check_plane_path_locked, self.spin_plane_distance)
        self.spin_plane_distance.setToolTip("Distance along the assigned centerline")
        self.btn_flip_plane_normal = QtWidgets.QPushButton("Flip normal")
        self.btn_flip_plane_normal.clicked.connect(self._flip_plane_normal)
        self.btn_cancel_plane_edit = semantic_button(QtWidgets.QPushButton("Cancel / Esc"), "cancel")
        self.btn_cancel_plane_edit.clicked.connect(self._cancel_plane_edit)
        row = QtWidgets.QHBoxLayout()
        row.addWidget(self.btn_flip_plane_normal)
        if actions_layout is None:
            row.addWidget(self.btn_cancel_plane_edit)
        else:
            actions_layout.addWidget(self.btn_cancel_plane_edit)
            self.btn_cancel_plane_edit.hide()
        form.addRow(row)
        row = QtWidgets.QHBoxLayout()
        self.btn_snap_plane = QtWidgets.QPushButton("Snap to centerline")
        self.btn_snap_plane.clicked.connect(self._snap_plane_to_path)
        self.btn_reset_plane_draft = QtWidgets.QPushButton("Reset draft")
        self.btn_reset_plane_draft.clicked.connect(self._reset_plane_draft)
        row.addWidget(self.btn_snap_plane)
        row.addWidget(self.btn_reset_plane_draft)
        form.addRow(row)
        layout.addWidget(self.plane_edit_tools)
        self.plane_edit_tools.hide()
        row = QtWidgets.QHBoxLayout()
        self.btn_undo_plane = QtWidgets.QPushButton("Undo")
        self.btn_redo_plane = QtWidgets.QPushButton("Redo")
        self.btn_undo_plane.clicked.connect(self._undo_plane_change)
        self.btn_redo_plane.clicked.connect(self._redo_plane_change)
        row.addWidget(self.btn_undo_plane)
        row.addWidget(self.btn_redo_plane)
        layout.addLayout(row)
        self.btn_cancel_plane_calculation = semantic_button(QtWidgets.QPushButton("Cancel plane calculation"), "cancel")
        self.btn_cancel_plane_calculation.clicked.connect(self._plane_jobs.cancel)
        layout.addWidget(self.btn_cancel_plane_calculation)
        self.btn_cancel_plane_calculation.hide()

    def _sync_plane_numeric_controls(self):
        session = self._plane_edit_session
        if not session or not hasattr(self, "plane_center_controls"):
            return
        plane = self.workspace.planes[session["index"]]
        for control, value in zip(self.plane_center_controls + self.plane_normal_controls,
                                  list(plane.center) + list(plane.normal)):
            blocker = QtCore.QSignalBlocker(control)
            control.setValue(float(value))
            del blocker
        blocker = QtCore.QSignalBlocker(self.check_plane_path_locked)
        self.check_plane_path_locked.setChecked(session.get("path_locked", False))
        self.check_plane_path_locked.setVisible(plane.path_index >= 0)
        self.spin_plane_distance.setVisible(plane.path_index >= 0)
        self.btn_snap_plane.setVisible(plane.path_index >= 0)
        del blocker
        blocker = QtCore.QSignalBlocker(self.spin_plane_distance)
        self.spin_plane_distance.setValue(float(plane.distance))
        self.spin_plane_distance.setEnabled(plane.path_index >= 0 and session.get("path_locked", False))
        del blocker

    def _start_plane_session(self, index, kind="edit", before=None):
        if self._plane_edit_session is not None:
            return False
        before = before or mutation_snapshot(self.workspace)
        original = copy.deepcopy(self.workspace.planes[index])
        draft = copy.deepcopy(original)
        draft.placement = dict(draft.placement, _draft=True)
        self.workspace.planes[index] = draft
        self._plane_edit_session = {"kind": kind, "index": index, "before": before,
                                    "original": original, "had_metrics": bool(original.metrics),
                                    "path_locked": kind == "add" and original.path_index >= 0}
        with QtCore.QSignalBlocker(self.plane_geometry_toggle):
            self.plane_geometry_toggle.setChecked(False)
        self.plane_geometry_toggle.setArrowType(QtCore.Qt.RightArrow)
        viewer = self.ortho_viewer
        with QtCore.QSignalBlocker(viewer.combo_contour_tool):
            viewer.combo_contour_tool.setCurrentIndex(viewer.combo_contour_tool.findData("freehand"))
        viewer.contour_options.setChecked(False)
        self._plane_preview_result = None
        self._plane_draft_undo, self._plane_draft_redo = [], []
        with QtCore.QSignalBlocker(viewer.check_roi_all_frames):
            viewer.check_roi_all_frames.setChecked(True)
        return True

    def _add_plane_at_coordinates(self):
        ws = self.workspace
        dialog = QtWidgets.QDialog(self)
        dialog.setWindowTitle("Add Plane at Coordinates")
        form = QtWidgets.QFormLayout(dialog)
        frame = QtWidgets.QComboBox(dialog)
        frame.addItems(["Local (mm)", "World (mm)"])
        form.addRow("Coordinates", frame)
        cursor = np.asarray(ws.ortho_cursor) * np.asarray(ws.resolution)
        fields = []
        for axis, value in zip(("LR", "AP", "FH"), cursor):
            field = QtWidgets.QDoubleSpinBox(dialog)
            field.setDecimals(6)
            field.setRange(-1e9, 1e9)
            field.setValue(value)
            form.addRow(axis, field)
            fields.append(field)

        def change_frame(index):
            for field, offset in zip(fields, ws.origin):
                field.setValue(field.value() + (offset if index else -offset))

        frame.currentIndexChanged.connect(change_frame)
        buttons = SemanticButtonBox(QtWidgets.QDialogButtonBox.Ok | QtWidgets.QDialogButtonBox.Cancel)
        buttons.button(QtWidgets.QDialogButtonBox.Ok).setText("Preview")
        plane = None

        def preview():
            nonlocal plane
            try:
                plane = make_manual_plane(ws, [field.value() for field in fields],
                                          coordinate_system="world" if frame.currentIndex() else "local",
                                          normal=_FREE_PLANE_NORMAL)
            except ValueError as exc:
                QtWidgets.QMessageBox.warning(dialog, "Add Plane at Coordinates", str(exc))
                return
            dialog.accept()

        buttons.accepted.connect(preview)
        buttons.rejected.connect(dialog.reject)
        form.addRow(buttons)
        if dialog.exec() == QtWidgets.QDialog.Accepted and plane is not None:
            self._add_manual_plane(initial_plane=plane)
            self._sync_context_panels()

    def _open_3d_path_context_menu(self, uid, index, position):
        if self._edit_mode is not None or self._plane_edit_enabled:
            return
        previous = getattr(self, "_path_context_menu", None)
        if previous is not None:
            previous.close()
            previous.deleteLater()
        menu = QtWidgets.QMenu(self)
        self._path_context_menu = menu
        menu.addAction("Generate Planes…", lambda: self._generate_planes_on_path(uid, index))
        menu.popup(position)

    def _generate_planes_on_path(self, uid, index):
        if self._edit_mode is not None or self._plane_edit_session is not None:
            return
        if self._pipeline_running_guard("generating planes") or self._autoseg_running_guard("generating planes"):
            return
        ws = self.workspace
        obj = ws.scene_objects.get(uid)
        paths = ws.centerline_paths_smooth or ws.centerline_paths
        if not ws.data_loaded or obj is None or not 0 <= index < len(paths):
            return
        source = paths[index]
        path = np.asarray(source, dtype=float).reshape(-1, 3)
        if len(path) < 2 or not np.all(np.isfinite(path)):
            self.statusBar().showMessage("The selected path has no usable centerline.", 6000)
            return
        steps = np.linalg.norm(np.diff(path, axis=0), axis=1)
        path = path[np.r_[True, steps > 1e-12]]
        length = float(_path_cumulative_distance(path)[-1])
        if not np.isfinite(length) or length <= 0:
            self.statusBar().showMessage("The selected path needs a positive arc length.", 6000)
            return

        distances = self._ask_path_plane_layout(path, length)
        paths = ws.centerline_paths_smooth or ws.centerline_paths
        if (distances is None or self.workspace is not ws or ws.scene_objects.get(uid) is not obj
                or index >= len(paths) or paths[index] is not source):
            return
        if self._pipeline_running_guard("generating planes") or self._autoseg_running_guard("generating planes"):
            return

        planes = []
        for distance in distances:
            center, segment, _, _ = _path_point_at_distance(path, distance)
            normal, _, _, _ = _path_tangent_from_segment(path, segment)
            if not np.any(normal):
                tangent = path[segment + 1] - path[segment]
                normal = tangent / np.linalg.norm(tangent)
            planes.append(PlaneData(center=center, normal=normal, label=index + 1,
                                    path_index=index, distance=float(distance), group_name=obj.group_name,
                                    placement={"geometry_source": "manual"}))
        before = mutation_snapshot(ws)
        first_index = len(ws.planes)
        ws.planes.extend(planes)
        group = ws.multilabel_groups.get(obj.group_name)
        if group is not None:
            group_planes = group.setdefault("planes", [])
            if not group_planes:
                group["plane_index_offset"] = first_index
            group_planes.extend(planes)
        invalidate_planes(ws, [plane.plane_id for plane in planes], "Planes added to path")
        refresh_plane_consistency(ws)
        self._last_quality_report = None
        self._sync_plane_scene(before["planes"])
        self._plane_undo_stack.push(_PlaneCommand(self, before, mutation_snapshot(ws), "Generate planes on path"))
        self._refresh_browser()
        self._select_view_plane(self._find_uid_by_indexed_data_key("plane", first_index))
        self._persist_plane_outputs(include_pixelwise=False)
        self.statusBar().showMessage(f"Added {len(planes)} planes to the selected path.", 6000)

    def _ask_path_plane_layout(self, path, length):
        dialog = QtWidgets.QDialog(self)
        dialog.setWindowTitle("Generate Planes on Path")
        form = QtWidgets.QFormLayout(dialog)
        form.setSizeConstraint(QtWidgets.QLayout.SetFixedSize)
        count = QtWidgets.QSpinBox()
        count.setRange(1, 1000)
        count.setValue(3)
        form.addRow("Plane count", count)

        advanced_toggle = QtWidgets.QToolButton()
        advanced_toggle.setText("Advanced Parameters")
        advanced_toggle.setCheckable(True)
        advanced_toggle.setArrowType(QtCore.Qt.RightArrow)
        advanced_toggle.setToolButtonStyle(QtCore.Qt.ToolButtonTextBesideIcon)
        form.addRow(advanced_toggle)
        advanced = QtWidgets.QWidget()
        advanced_form = QtWidgets.QFormLayout(advanced)
        advanced_form.setContentsMargins(0, 0, 0, 0)
        advanced_form.addRow("Path length", QtWidgets.QLabel(f"{length:.3f} mm"))
        form.addRow(advanced)
        advanced.hide()

        mode = QtWidgets.QComboBox()
        mode.addItems(["Even spacing", "Fixed spacing"])
        advanced_form.addRow("Placement", mode)

        def distance_field(label, value):
            field = QtWidgets.QDoubleSpinBox()
            field.setDecimals(3)
            field.setRange(0, length)
            field.setValue(value)
            field.setSuffix(" mm")
            advanced_form.addRow(label, field)
            return field

        start = distance_field("Start margin", length * 0.1)
        end = distance_field("End margin", length * 0.1)
        for field, point in ((start, path[0]), (end, path[-1])):
            coords = ", ".join(f"{value:.2f}" for value in point)
            field.setToolTip(f"Path endpoint in local LR / AP / FH (mm)\n{coords}")
        spacing = distance_field("Spacing", 0)
        summary = QtWidgets.QLabel()
        summary.setWordWrap(True)
        form.addRow(summary)
        buttons = SemanticButtonBox(QtWidgets.QDialogButtonBox.Ok | QtWidgets.QDialogButtonBox.Cancel)
        generate = buttons.button(QtWidgets.QDialogButtonBox.Ok)
        generate.setText("Generate")
        form.addRow(buttons)
        buttons.accepted.connect(dialog.accept)
        buttons.rejected.connect(dialog.reject)
        closed_path = np.linalg.norm(path[-1] - path[0]) <= 1e-12
        distances = None

        def update_layout():
            nonlocal distances
            n = count.value()
            lo, hi = start.value(), length - end.value()
            fixed = mode.currentIndex() == 1 and n > 1
            spacing.setReadOnly(not fixed)
            spacing.setEnabled(n > 1)
            if not fixed and n > 1:
                with QtCore.QSignalBlocker(spacing):
                    spacing.setValue(max(0, (hi - lo) / (n - 1)))
            distances = None
            message = ""
            if hi <= lo:
                message = "The margins must leave a positive length."
            elif n == 1:
                distances = np.array([(lo + hi) * 0.5])
                if advanced_toggle.isChecked():
                    message = f"Plane at {distances[0]:.3f} mm from the start."
            else:
                last = lo + (n - 1) * spacing.value() if fixed else hi
                if fixed and spacing.value() <= 0:
                    message = "Enter a positive spacing."
                elif last > hi + 1e-9:
                    message = "The planes do not fit. Reduce the count, spacing, or margins."
                elif closed_path and lo <= 1e-12 and last >= length - 1e-12:
                    message = "Leave a margin at either end of the closed path."
                else:
                    distances = np.linspace(lo, min(hi, last), num=n)
                    if fixed and advanced_toggle.isChecked():
                        message = f"Actual end margin: {length - distances[-1]:.3f} mm."
            summary.setText(message)
            summary.setVisible(bool(message))
            generate.setEnabled(distances is not None)

        def toggle_advanced(expanded):
            advanced_toggle.setArrowType(QtCore.Qt.DownArrow if expanded else QtCore.Qt.RightArrow)
            advanced.setVisible(expanded)
            update_layout()

        advanced_toggle.toggled.connect(toggle_advanced)
        for field in (count, start, end, spacing):
            field.valueChanged.connect(update_layout)
        mode.currentIndexChanged.connect(update_layout)
        update_layout()
        count.setFocus()
        count.selectAll()
        return distances if dialog.exec() == QtWidgets.QDialog.Accepted else None

    def _add_manual_plane(self, *, initial_plane=None):
        if getattr(self, "_edit_mode", None) is not None:
            self.statusBar().showMessage("Finish the geometry edit first.", 4000)
            return
        if self._plane_edit_session is not None:
            self.statusBar().showMessage("Finish or cancel the current plane first.", 6000)
            return
        if self._pipeline_running_guard("adding a plane") or self._autoseg_running_guard("adding a plane"):
            return
        ws = self.workspace
        if not ws.data_loaded:
            self.log("Load a case before adding a plane.")
            return
        before = mutation_snapshot(ws)
        center = np.asarray(ws.ortho_cursor, dtype=float) * np.asarray(ws.resolution, dtype=float)
        plane = initial_plane if initial_plane is not None else PlaneData(
            center=center, normal=np.array(_FREE_PLANE_NORMAL), label=0, path_index=-1)
        source = self.combo_plane_add_source.currentIndex()
        if initial_plane is None and source == 2 and ws.planes:
            selected = int(self._selected_plane_index)
            previous = ws.planes[selected if 0 <= selected < len(ws.planes) else -1]
            normal = np.asarray(previous.normal, float).copy()
            normal /= np.linalg.norm(normal)
            step = self._next_plane_offset()
            plane = PlaneData(center=np.asarray(previous.center, float)+step*normal, normal=normal,
                label=previous.label, segmentation_label=previous.segmentation_label,
                path_index=previous.path_index, group_name=previous.group_name)
            if previous.placement.get('reverse_forward'):
                plane.placement['reverse_forward'] = True
            paths = ws.centerline_paths_smooth or ws.centerline_paths
            if 0 <= plane.path_index < len(paths):
                plane.distance = float(_project_point_to_path(paths[plane.path_index], plane.center)[3])
        if initial_plane is None and self.combo_plane_add_source.currentIndex() == 1:
            paths = ws.centerline_paths_smooth or ws.centerline_paths
            index = int(ws.selected_path_index)
            if not 0 <= index < len(paths):
                self.log("Select a centerline path before using On selected path.")
                return
            path = np.asarray(paths[index], dtype=float).reshape(-1, 3)
            if len(path) < 2:
                self.log("The selected path needs at least two points.")
                return
            center, segment, _, distance, _, _ = _project_point_to_path(path, center)
            normal = path[min(segment+1, len(path)-1)] - path[max(0, segment)]
            if np.linalg.norm(normal) <= 1e-12:
                self.log("The selected path has no valid local tangent.")
                return
            group = str(ws.path_info[index].get("group_name", "")) if index < len(ws.path_info) else ""
            plane = PlaneData(center=center, normal=normal/np.linalg.norm(normal), label=index+1,
                              path_index=index, distance=distance, group_name=group)
        plane.placement["contour_source"] = "manual"
        assign_plane_names(ws)
        ws.planes.append(plane)
        set_contour_plane_name(ws, plane, 0)
        ws.derived.plane_metrics = [dict(p.metrics or {}) for p in ws.planes]
        self._start_plane_session(len(ws.planes)-1, "add", before)
        self._plane_edit_session['path_locked'] = initial_plane is None and source == 1
        self._sync_plane_scene(before["planes"])
        self._selected_plane_index = len(ws.planes)-1
        self._activate_plane_drag_widgets(self._selected_plane_index)
        self._refresh_browser()
        self._select_browser_item_by_uid(self._find_uid_by_indexed_data_key("plane", self._selected_plane_index))
        self._refresh_selection_info()
        self.ortho_viewer.focus_new_plane()
        self._queue_draft_plane_flow(immediate=True)
        self.log("New plane: flow measurements update while editing. Apply fixes and saves the plane.")

    def _next_plane_offset(self):
        settings = self.workspace.render_settings.get('plane_editing') or {}
        try:
            value = float(settings.get('normal_offset_mm', _DEFAULT_NORMAL_OFFSET_MM))
        except (TypeError, ValueError):
            return _DEFAULT_NORMAL_OFFSET_MM
        return value if np.isfinite(value) and value > 0 else _DEFAULT_NORMAL_OFFSET_MM

    def _activate_plane_drag_widgets(self, plane_idx):
        if getattr(self, "_edit_mode", None) is not None:
            self.statusBar().showMessage("Finish the geometry edit first.", 4000)
            return
        index = int(plane_idx)
        if not 0 <= index < len(self.workspace.planes):
            return
        self._selected_plane_index = index
        if self._plane_edit_session is None:
            self._start_plane_session(index)
        elif self._plane_edit_session["index"] != index:
            self.log("Apply or cancel the current plane draft first.")
            return
        self._plane_internal_setup = True
        try:
            self._legacy_activate_plane_drag_widgets(index)
        finally:
            self._plane_internal_setup = False
        self._sync_plane_numeric_controls()
        if hasattr(self, "selection_tabs"):
            self.selection_tabs.setCurrentIndex(0)
            self.details_scroll.verticalScrollBar().setValue(0)
        if self._plane_handles is not None:
            self._plane_handles.set_mode("move")
            self.scene.update_plane_geometry(self._find_uid_by_indexed_data_key("plane", index))
        self.ortho_viewer.set_plane_rotation_enabled(self._plane_edit_enabled)
        self._preview_plane_geometry()
        if self._plane_edit_enabled:
            self._toggle_plane_contour_tool(not self.plane_geometry_toggle.isChecked())
        self._queue_draft_plane_flow()
        if not self._plane_edit_enabled:
            self._cancel_plane_edit()

    def _toggle_plane_geometry(self, expanded):
        viewer = self.ortho_viewer
        if expanded and not viewer._finish_anchored_contour():
            with QtCore.QSignalBlocker(self.plane_geometry_toggle):
                self.plane_geometry_toggle.setChecked(False)
            return
        self.plane_geometry_toggle.setArrowType(QtCore.Qt.DownArrow if expanded else QtCore.Qt.RightArrow)
        if self._plane_edit_session is not None:
            self._toggle_plane_contour_tool(not expanded)
            if expanded and any(viewer._plane_browse_offsets.values()):
                viewer._plane_browse_offsets = dict.fromkeys(viewer._plane_browse_offsets, 0.0)
                self._preview_plane_geometry()

    def _step_plane_from_2d(self, name, delta):
        if not self._plane_edit_session or self._plane_gesture_before is not None:
            return
        viewer = self.ortho_viewer
        direction = viewer._view_slice_direction(name)
        step = 1.0 / max(float(np.linalg.norm(direction / viewer._get_resolution())), 1e-12)
        index = self._plane_edit_session["index"]
        plane = self.workspace.planes[index]
        center = np.asarray(plane.center, float) + int(delta)*step*direction
        shape = viewer._get_volume_shape()
        if shape is not None:
            center = np.clip(center, 0, (np.asarray(shape[:3])-1)*viewer._get_resolution())
        self._begin_plane_gesture()
        self._update_plane_from_drag(index, center=center)
        self._end_plane_gesture()

    def _begin_plane_2d_translation(self, name):
        if not self._plane_edit_session:
            return
        self._begin_plane_gesture()
        plane = self.workspace.planes[self._plane_edit_session["index"]]
        horizontal, vertical = self.ortho_viewer._plane_view_bases(plane.normal)[name]
        self.ortho_viewer._plane_translation_reference = {"name": name,
            "basis": (horizontal.copy(), vertical.copy())}

    def _move_plane_from_2d(self, name, horizontal, vertical):
        reference = self.ortho_viewer._plane_translation_reference
        before = self._plane_gesture_before
        if not reference or reference["name"] != name or before is None or not self._plane_edit_session:
            return
        u, v = reference["basis"]
        center = np.asarray(before["plane"].center)+horizontal*u+vertical*v
        shape = self.ortho_viewer._get_volume_shape()
        if shape is not None:
            center = np.clip(center, 0, np.asarray(shape[:3])*np.asarray(self.workspace.resolution))
        self._update_plane_from_drag(self._plane_edit_session["index"], center=center)
        self._preview_plane_geometry()
        self.scene.request_render()

    def _finish_plane_2d_translation(self, name):
        reference = self.ortho_viewer._plane_translation_reference
        if reference and reference["name"] == name:
            self.ortho_viewer._plane_translation_reference = None
            self._end_plane_gesture()

    def _begin_plane_2d_rotation(self, name):
        if not self._plane_edit_session or name not in {"coronal", "sagittal"}:
            return
        self._begin_plane_gesture()
        plane = self.workspace.planes[self._plane_edit_session["index"]]
        viewer = self.ortho_viewer
        horizontal, vertical = viewer._plane_view_bases(plane.normal)[name]
        viewer._plane_rotation_reference = {"name": name,
            "basis": (horizontal.copy(), vertical.copy())}
        self._plane_rotation_axis = np.cross(horizontal, vertical)
        self._plane_rotation_axis /= np.linalg.norm(self._plane_rotation_axis)

    def _rotate_plane_from_2d(self, name, angle):
        reference = self.ortho_viewer._plane_rotation_reference
        before = self._plane_gesture_before
        if not reference or reference["name"] != name or before is None or not self._plane_edit_session:
            return
        axis = self._plane_rotation_axis
        cross = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
        rotation = np.eye(3) + np.sin(angle)*cross + (1-np.cos(angle))*(cross@cross)
        self._plane_axis_u = rotation @ before["u"]
        self._plane_axis_v = rotation @ before["v"]
        self._update_plane_from_drag(self._plane_edit_session["index"], normal=rotation @ before["plane"].normal)
        self.scene.request_render()

    def _finish_plane_2d_rotation(self, name):
        reference = self.ortho_viewer._plane_rotation_reference
        if reference and reference["name"] == name:
            self.ortho_viewer._plane_rotation_reference = None
            self._end_plane_gesture()

    def _cancel_plane_2d_gesture(self):
        viewer = self.ortho_viewer
        if self._plane_gesture_before is None or not self._plane_edit_session or not (
                viewer._plane_rotation_reference or viewer._plane_translation_reference):
            return False
        state = self._plane_gesture_before
        index = self._plane_edit_session["index"]
        self.workspace.planes[index].__dict__.update(copy.deepcopy(vars(state['plane'])))
        self._plane_axis_u, self._plane_axis_v = state["u"], state["v"]
        self._plane_gesture_before = None
        viewer._plane_gesture_active = False
        self.scene.set_interaction_preview(False, render=False)
        viewer._plane_rotation_reference = viewer._plane_translation_reference = None
        for view in viewer.slice_views.values():
            view.view_box.cancel_plane_gesture()
            view.plane_controls.finish_angle()
        self.scene.update_plane_geometry(self._find_uid_by_indexed_data_key("plane", index))
        self._position_plane_handles()
        self._sync_plane_numeric_controls()
        self._plane_preview_timer.stop()
        self._preview_plane_geometry()
        if not self.plane_geometry_toggle.isChecked():
            self._toggle_plane_contour_tool(True)
        self._refresh_plane_edit_controls()
        self._queue_draft_plane_flow()
        return True

    def _snap_plane_to_path(self):
        if self._plane_edit_session and self._plane_edit_session["original"].path_index >= 0:
            self.check_plane_path_locked.setChecked(True)
            self._begin_plane_gesture()
            index = self._plane_edit_session["index"]
            self._update_plane_from_drag(index, center=self.workspace.planes[index].center)
            self._end_plane_gesture()

    def _reset_plane_draft(self):
        if not self._plane_edit_session:
            return
        self._begin_plane_gesture()
        index = self._plane_edit_session["index"]
        plane = copy.deepcopy(self._plane_edit_session["original"])
        plane.placement["_draft"] = True
        self.workspace.planes[index] = plane
        self._plane_axis_u, self._plane_axis_v = _basis(plane.normal)
        self.scene.update_plane_geometry(self._find_uid_by_indexed_data_key("plane", index))
        self._position_plane_handles()
        self._sync_plane_numeric_controls()
        self._end_plane_gesture()

    def _clear_plane_drag_widgets(self):
        if self._plane_edit_session is not None and not getattr(self, "_plane_internal_setup", False):
            self._cancel_plane_edit()
        else:
            self._legacy_clear_plane_drag_widgets()

    def _toggle_selected_plane_edit(self):
        if self._plane_edit_enabled:
            self._finalize_plane_drag(self._plane_drag_index)
        elif 0 <= int(self._selected_plane_index) < len(self.workspace.planes):
            if not self._pipeline_running_guard("editing a plane"):
                self._activate_plane_drag_widgets(int(self._selected_plane_index))

    def _begin_plane_gesture(self):
        if self.ortho_viewer._roi_transaction is not None:
            self._toggle_plane_contour_tool(False)
        if self._play_timer.isActive():
            self._on_pause()
        if self._plane_edit_session:
            self._plane_flow_timer.stop()
            index = self._plane_edit_session['index']
            self._plane_jobs.cancel_plane(self.workspace.planes[index].plane_id)
            self.ortho_viewer._plane_gesture_active = True
            self.scene.set_interaction_preview(True, render=False)
            self._plane_gesture_before = {"plane": copy.deepcopy(self.workspace.planes[self._plane_edit_session["index"]]),
                "u": copy.deepcopy(self._plane_axis_u), "v": copy.deepcopy(self._plane_axis_v)}

    def _end_plane_gesture(self):
        self.ortho_viewer._plane_gesture_active = False
        self.scene.set_interaction_preview(False, render=False)
        if self._plane_gesture_before is not None and self._plane_edit_session:
            plane = self.workspace.planes[self._plane_edit_session["index"]]
            if plane_signature(plane) != plane_signature(self._plane_gesture_before["plane"]):
                self._plane_draft_undo.append(self._plane_gesture_before)
                self._plane_draft_redo.clear()
        self._plane_gesture_before = None
        self._plane_preview_timer.stop()
        self._preview_plane_geometry()
        if self._plane_edit_session and not self.plane_geometry_toggle.isChecked():
            self._toggle_plane_contour_tool(True)
        self._refresh_plane_edit_controls()
        self.scene.request_render()
        self._queue_draft_plane_flow(immediate=True)

    def _update_plane_from_drag(self, plane_idx, center=None, normal=None):
        plane = self.workspace.planes[int(plane_idx)]
        before = (np.asarray(plane.center).copy(), np.asarray(plane.normal).copy())
        self._legacy_update_plane_from_drag(plane_idx, center=center, normal=normal)
        if self._plane_edit_session and (not np.array_equal(before[0], plane.center)
                                        or not np.array_equal(before[1], plane.normal)):
            # Contours describe a physical cut. Clear them as soon as the cut
            # changes, so a later contour stroke belongs to the new geometry.
            plane.roi_polygon_uv_mm = []
            plane.roi_edit_operations = {}
            self._plane_edit_session['geometry_changed'] = True
            self._plane_edit_session['auto_contour_initialized'] = False
            self._plane_preview_result = None
            viewer = self.ortho_viewer
            viewer._contour_display_override = None
            viewer._edit_boundary = None
            viewer._edit_boundary_ready = False
            for group in ('plane_region', 'plane_content', 'plane_contours', 'plane_roi_history'):
                viewer._cache.pop(group, None)
            if self._plane_gesture_before is None:
                self._plane_flow_timer.start()
        self._sync_plane_numeric_controls()
        if self._plane_edit_session and not self._plane_preview_timer.isActive():
            self._plane_preview_timer.start()

    def _preview_plane_geometry(self):
        if self._plane_edit_session and self._plane_edit_enabled:
            reference = self.ortho_viewer._plane_translation_reference
            if reference is not None:
                plane = self.workspace.planes[self._plane_edit_session["index"]]
                offset = np.asarray(plane.center)-self._plane_gesture_before["plane"].center
                u, v = reference["basis"]
                self.ortho_viewer.slice_views[reference["name"]].set_plane_drag_center(
                    float(np.dot(offset, u)), float(np.dot(offset, v)))
                return  # Keep the slice image fixed under the center drag; reslice on release.
            self.ortho_viewer._draft_plane_basis = (self._plane_axis_u.copy(), self._plane_axis_v.copy())
            self.ortho_viewer.set_selected_plane(self._plane_edit_session["index"], geometry_preview=True)
            self.ortho_viewer._update_plane_metric_label()

    def _apply_plane_numeric_controls(self):
        if not self._plane_edit_session:
            return
        center = np.array([spin.value() for spin in self.plane_center_controls])
        normal = np.array([spin.value() for spin in self.plane_normal_controls])
        if np.linalg.norm(normal) <= 1e-12:
            self.log("Plane normal must be non-zero.")
            return
        self._begin_plane_gesture()
        self._plane_axis_u, self._plane_axis_v = transport_plane_basis(self._plane_axis_u, self._plane_axis_v, normal)
        self._update_plane_from_drag(self._plane_edit_session["index"], center, normal)
        self._end_plane_gesture()

    def _plane_path_lock_changed(self, locked):
        if not self._plane_edit_session:
            return
        self._begin_plane_gesture()
        plane = self.workspace.planes[self._plane_edit_session["index"]]
        self._plane_edit_session["path_locked"] = bool(locked and plane.path_index >= 0)
        if self._plane_edit_session["path_locked"]:
            self._update_plane_from_drag(self._plane_edit_session["index"], center=plane.center)
        self._sync_plane_numeric_controls()
        self._end_plane_gesture()

    def _move_plane_to_distance(self):
        if not self._plane_edit_session:
            return
        plane = self.workspace.planes[self._plane_edit_session["index"]]
        paths = self.workspace.centerline_paths_smooth or self.workspace.centerline_paths
        if not 0 <= plane.path_index < len(paths):
            return
        path = np.asarray(paths[plane.path_index], dtype=float)
        arc = np.r_[0., np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]
        distance = np.clip(self.spin_plane_distance.value(), 0, arc[-1])
        center = np.array([np.interp(distance, arc, path[:, axis]) for axis in range(3)])
        self._begin_plane_gesture()
        self._update_plane_from_drag(self._plane_edit_session["index"], center=center)
        self._end_plane_gesture()

    def _flip_plane_normal(self):
        if self._plane_edit_session:
            self._begin_plane_gesture()
            index = self._plane_edit_session["index"]
            self._plane_axis_v = -self._plane_axis_v
            self._update_plane_from_drag(index, normal=-self.workspace.planes[index].normal)
            self._end_plane_gesture()

    def _finalize_plane_drag(self, plane_idx, *, calculate=True):
        session = self._plane_edit_session
        if session is None:
            return self._legacy_finalize_plane_drag(plane_idx)
        plane = self.workspace.planes[session["index"]]
        if self._plane_jobs.is_tracking(plane.plane_id):
            self.statusBar().showMessage("Tracking phases. Wait for the result or cancel the calculation.", 5000)
            return
        if not np.all(np.isfinite(plane.center)) or not np.all(np.isfinite(plane.normal)) or np.linalg.norm(plane.normal) <= 1e-12:
            self.log("Enter finite coordinates and a non-zero plane normal before applying the draft.")
            return
        magnitude = float(np.linalg.norm(plane.normal))
        if not np.isclose(magnitude, 1., rtol=0, atol=1e-12):
            plane.normal = np.asarray(plane.normal) / magnitude
        if self.workspace.flow_raw is not None:
            bounds = np.asarray(self.workspace.flow_raw.shape[:3])*np.asarray(self.workspace.resolution)
            if np.any(plane.center < 0) or np.any(plane.center > bounds):
                self.log("Plane center is outside the loaded physical field of view. Move it inside before applying the draft.")
                return
        if not self.ortho_viewer._finish_anchored_contour():
            return
        # ROI strokes are stored in the canonical plane basis even while the
        # display uses continuously transported axes. Do not overwrite new
        # strokes with the contours from the start of this edit.
        old = session["original"]
        geometry_changed = (not np.allclose(plane.center, old.center, rtol=0, atol=1e-10)
                            or not np.allclose(plane.normal, old.normal, rtol=0, atol=1e-10))
        roi_changed = (plane.roi_polygon_uv_mm != old.roi_polygon_uv_mm
                       or plane.roi_edit_operations != old.roi_edit_operations)
        changed = session["kind"] == "add" or plane_signature(plane) != plane_signature(old)
        auto_contour = self._draft_needs_auto_contour(plane, session)
        if session['kind'] == 'add' and auto_contour:
            set_contour_plane_name(self.workspace, plane, 0)
            self._update_plane_browser_name(session['index'])
        preview = self._plane_display_metric(session['index'])
        self._plane_flow_timer.stop()
        self.ortho_viewer._roi_transaction = None
        self.ortho_viewer._stop_plane_roi_editor()
        for key in ('_draft', '_roi_draft'):
            plane.placement.pop(key, None)
        self.scene.update_plane_geometry(self._find_uid_by_indexed_data_key("plane", session["index"]),
                                         render=False)
        self._legacy_clear_plane_drag_widgets()
        self._plane_preview_timer.stop()
        self._plane_edit_session = None
        self._plane_preview_result = None
        if changed:
            plane.placement["manual_geometry"] = True
            reason = "Plane geometry changed" if geometry_changed else "Plane contour changed"
            invalidate_planes(self.workspace, [plane.plane_id], reason,
                              geometry=geometry_changed, roi=roi_changed)
            if preview:
                preview.pop('_preview', None)
                preview['velocity_revision'] = int(self.workspace.input_state.metadata.get('velocity_revision', 0))
                remember_unsampled_curves(self.workspace, session["index"], preview, reason)
                plane.metrics = stamp_metric(plane, preview, session['index'])
                self.workspace.derived.plane_metrics = [dict(p.metrics or {}) for p in self.workspace.planes]
            self._last_quality_report = None
            after = mutation_snapshot(self.workspace)
            self._plane_undo_stack.push(_PlaneCommand(self, session["before"], after,
                                                    "Add plane" if session["kind"] == "add" else "Edit plane"))
            self._persist_plane_outputs(include_pixelwise=False)
        if changed:
            self.ortho_viewer._contour_display_override = None
            self.ortho_viewer.refresh()
        if calculate:
            self._schedule_plane_calculation(session["index"], auto_contour=auto_contour,
                                             name_from_contour=session['kind'] == 'add')
        self._refresh_plane_edit_controls()
        self._refresh_selection_info()
        self.scene.request_render()
        return True

    def _cancel_plane_edit(self):
        session = self._plane_edit_session
        if session is None:
            return
        self._plane_flow_timer.stop()
        self._plane_preview_result = None
        self._plane_jobs.cancel_plane(self.workspace.planes[session['index']].plane_id)
        self.ortho_viewer._roi_transaction = None
        self.ortho_viewer._stop_plane_roi_editor()
        self._plane_preview_timer.stop()
        self._legacy_clear_plane_drag_widgets()
        self._plane_edit_session = None
        # Other completed planes can finish their background summaries while
        # this draft is open. Cancelling it must not roll those results back.
        snapshot = dict(session['before'])
        current = {p.plane_id: p for i, p in enumerate(self.workspace.planes) if i != session['index']}
        snapshot['planes'] = [copy.deepcopy(current.get(p.plane_id, p)) for p in snapshot['planes']]
        snapshot['metrics'] = [dict(p.metrics or {}) for p in snapshot['planes']]
        self._restore_plane_snapshot(snapshot, persist=False, cancel_jobs=False)
        self.statusBar().showMessage("Plane draft discarded.", 5000)

    def _restore_plane_snapshot(self, snapshot, persist=True, *, cancel_jobs=True):
        ws = self.workspace
        if snapshot.get("case_identity") != (id(ws), str(ws.paths.flow_path), ws.input_state.source_group):
            self.log("Plane undo belongs to another case and was discarded.")
            return
        if cancel_jobs:
            self._plane_jobs.cancel()
        previous = list(self.workspace.planes)
        same_input = snapshot["input_signature"] == workspace_signature(ws, include_analysis=False)
        ws.planes = copy.deepcopy(snapshot["planes"])
        overrides = {plane.plane_id: plane.name for plane in previous}
        for plane in ws.planes:
            plane.name = overrides.get(plane.plane_id, plane.name)
        ws.derived.plane_metrics = copy.deepcopy(snapshot["metrics"])
        ws.derived.plane_qc = copy.deepcopy(snapshot["qc"])
        ws.derived.pwv_results = copy.deepcopy(snapshot["pwv"])
        ws.derived.plane_pixelwise_file = snapshot["pixelwise"]
        ws.pathline_cache, ws.pathline_seed_cache = dict(snapshot["pathlines"]), dict(snapshot["pathline_seeds"])
        ws.pathline_colors = dict(snapshot["pathline_colors"])
        ws.active_pathline_plane_indices = list(snapshot["active_pathlines"])
        ws.analysis_revision += 1
        if not same_input:
            invalidate_planes(ws, [p.plane_id for p in ws.planes], "Input changed since this undo snapshot")
        indices = {plane.plane_id: index for index, plane in enumerate(ws.planes)}
        for key, ids in snapshot["group_plane_ids"].items():
            if key in ws.multilabel_groups:
                group = ws.multilabel_groups[key]
                members = [indices[uid] for uid in ids if uid in indices]
                group["planes"] = [ws.planes[index] for index in members]
                group["plane_index_offset"] = min(members, default=0)
        self._last_quality_report = None
        self._sync_plane_scene(previous)
        self._selected_plane_index = min(int(self._selected_plane_index), len(ws.planes)-1)
        self.ortho_viewer.set_selected_plane(self._selected_plane_index if self._selected_plane_index >= 0 else None)
        self._refresh_browser()
        self._refresh_selection_info()
        if persist:
            self._persist_plane_outputs(include_pixelwise=False)

    def _update_plane_browser_name(self, index):
        uid = self._find_uid_by_indexed_data_key("plane", index)
        obj = self.workspace.scene_objects.get(uid)
        if obj is not None:
            obj.name = self.workspace.planes[index].display_name
            item = self._find_browser_item_by_uid(uid)
            if item is not None:
                blocker = QtCore.QSignalBlocker(self.tree_objects)
                item.setText(0, obj.name)
                item.setToolTip(0, obj.name)
                del blocker

    def _sync_plane_scene(self, previous_planes):
        assign_plane_names(self.workspace)
        ids = {i: plane.plane_id for i, plane in enumerate(previous_planes)}
        indices = {plane.plane_id: i for i, plane in enumerate(self.workspace.planes)}
        present = set()
        with self.scene.render_batch():
            for obj in list(self.workspace.scene_objects.values()):
                if obj.kind == ObjectKind.PLANE:
                    old_index = int(str(obj.data_key).rsplit("_", 1)[-1])
                    uid = ids.get(old_index)
                    if uid not in indices:
                        self.scene.remove_object(obj.uid)
                        continue
                    index = indices[uid]
                    obj.data_key = obj.data_key.rsplit("_", 1)[0] + "_" + str(index)
                    obj.name = self.workspace.planes[index].display_name
                    self.scene.update_plane_geometry(obj.uid, render=False)
                    present.add(uid)
            for plane in self.workspace.planes:
                if plane.plane_id not in present:
                    i = indices[plane.plane_id]
                    self.workspace.add_object(name=plane.display_name, kind=ObjectKind.PLANE,
                        data_key=self._plane_data_key("plane", i), group_name=plane.group_name,
                        visible=True, opacity=.75, color="yellow", line_width=2)
            self.scene.sync_from_workspace(rebuild_prefixes=())

    def _undo_plane_change(self):
        self._change_plane_history(False)

    def _redo_plane_change(self):
        self._change_plane_history(True)

    def _change_plane_history(self, redo):
        if not self._plane_edit_session:
            self._plane_undo_stack.redo() if redo else self._plane_undo_stack.undo()
            return
        source = self._plane_draft_redo if redo else self._plane_draft_undo
        target = self._plane_draft_undo if redo else self._plane_draft_redo
        if source:
            self.ortho_viewer._discard_anchored_contour()
            index = self._plane_edit_session["index"]
            target.append({"plane": copy.deepcopy(self.workspace.planes[index]), "u": copy.deepcopy(self._plane_axis_u), "v": copy.deepcopy(self._plane_axis_v)})
            state = source.pop()
            self.workspace.planes[index].__dict__.update(copy.deepcopy(vars(state['plane'])))
            self._plane_axis_u, self._plane_axis_v = state["u"], state["v"]
            self.scene.update_plane_geometry(self._find_uid_by_indexed_data_key("plane", index))
            self._position_plane_handles()
            self._sync_plane_numeric_controls()
            self._preview_plane_geometry()
            self._refresh_plane_edit_controls()
            viewer = self.ortho_viewer
            viewer._contour_display_override = None
            viewer._edit_boundary = None
            viewer._edit_boundary_ready = False
            if viewer._roi_transaction is not None:
                viewer._roi_scope_base = copy.deepcopy(self.workspace.planes[index].roi_edit_operations)
                viewer.refresh_plane_contours()
            self._queue_draft_plane_flow()

    def _commit_plane_edits_for_metrics(self):
        if self._plane_edit_session is not None:
            self.statusBar().showMessage('Flow previews update automatically. Apply the draft before calculating and saving all planes.', 6000)
            return False
        self._suspend_plane_calculation = True
        try:
            self.ortho_viewer._apply_plane_roi()
        finally:
            self._suspend_plane_calculation = False
        self._plane_jobs.cancel()
        return True

    def _schedule_plane_calculation(self, index, *, auto_contour=False, preview=False, name_from_contour=False):
        ws = self.workspace
        if getattr(self, "_suspend_plane_calculation", False):
            return
        if not 0 <= int(index) < len(ws.planes) or ws.flow_raw is None:
            return
        plane = ws.planes[int(index)]
        from ..algorithms.geometry_grid import measurement_segmentation
        from ..algorithms.noise_removal import measurement_noise_signature
        noise_signature = measurement_noise_signature(ws.mag_raw, ws.flow_raw, ws.measurement_noise_params,
            spacing=ws.resolution, venc=ws.venc)
        geometry = measurement_segmentation(ws, manual_planes=[plane])
        if geometry.source == 'manual_contours':
            from ..algorithms.geometry_grid import MeasurementSegmentation
            canvas_key = (id(ws), id(ws.flow_raw), ws.flow_raw.shape[:4])
            cached = getattr(self, '_plane_manual_canvas', None)
            if cached is None or cached[0] != canvas_key:
                cached = (canvas_key, np.broadcast_to(False, ws.flow_raw.shape[:4]))
                self._plane_manual_canvas = cached
            geometry = MeasurementSegmentation(cached[1], None, None, None,
                np.asarray(ws.resolution), 'manual_contours')
        from ..core.plane_state import requires_manual_contour, has_manual_contour
        if auto_contour and geometry.binary is None:
            from ..algorithms.geometry_grid import MeasurementSegmentation
            geometry = MeasurementSegmentation(np.broadcast_to(False, ws.flow_raw.shape[:4]),
                None, None, None, np.asarray(ws.resolution), 'manual_contours')
        if geometry.binary is None or (not auto_contour and requires_manual_contour(plane) and not has_manual_contour(plane)):
            message = f"Plane {index}: draw a contour to preview flow measurements."
            if not preview:
                self.log(message)
            self.statusBar().showMessage(message, 8000)
            return
        payload = {"plane": copy.deepcopy(plane), "signature": plane_signature(plane), "auto_contour": auto_contour, 'preview': preview,
            "name_from_contour": name_from_contour,
            "input_signature": workspace_signature(ws, include_analysis=False),
            "data": {"flow": ws.flow_raw, "mag": ws.mag_raw, "pcmra": ws.pcmra_array, "mask": geometry.binary, "spacing": geometry.spacing.copy(),
                "measurement_noise_config": ws.measurement_noise_params.to_dict(), "venc": np.asarray(ws.venc).copy(),
                "measurement_noise_result": copy.deepcopy(ws.measurement_noise_result),
                "noise_signature": noise_signature,
                "noise_keep_mask": ws.measurement_noise_mask if noise_signature is not None and noise_signature == getattr(ws, "_measurement_noise_signature", None) else None,
                "source": geometry.source, "field_spacing": np.asarray(ws.resolution).copy(),
                "origin": np.asarray(ws.origin).copy(), "rr": float(ws.rr), "branches": geometry.branches,
                "labels3": geometry.labels_3d, "labels4": geometry.labels,
                "paths": ws.centerline_paths_smooth or ws.centerline_paths,
                "path_info": copy.deepcopy(ws.path_info), "forks": copy.deepcopy(ws.forks),
                "tke": ws.derived.tke_array, "pg": ws.derived.pressure_gradient_array,
                "pressure": ws.derived.relative_pressure_array, "wss": ws.derived.wss_surfaces,
                "pressure_support": ws.derived.pressure_gradient_support_mask}}
        stale = set(ws.input_state.metadata.get("stale_metric_families", []))
        if geometry.source == 'manual_contours':
            stale.update(("wss", "tke", "pressure"))
        for family, keys in (("wss", ("wss",)), ("tke", ("tke",)), ("pressure", ("pg", "pressure", "pressure_support"))):
            if preview or family in stale:
                for key in keys:
                    payload["data"][key] = [] if key == "wss" else None
        self._plane_jobs.submit(payload)
        self.statusBar().showMessage(f"Updating plane {index} {'flow preview' if preview else 'measurements'}…")

    def _track_plane_roi(self, index, polygon):
        ws = self.workspace
        mag = ws.mag_raw
        nt = ws.time_count()
        if mag is None or mag.ndim != 4 or mag.shape[3] != nt or nt < 2:
            self.statusBar().showMessage("Tracking requires a magnitude image for each cardiac phase.", 5000)
            return
        plane = ws.planes[index]
        self._plane_flow_timer.stop()
        self._plane_edit_session.pop("tracking_note", None)
        self._plane_jobs.submit({
            "plane": copy.deepcopy(plane),
            "signature": plane_signature(plane),
            "input_signature": workspace_signature(ws, include_analysis=False),
            "data": {},
            "track_roi": {
                "mag": mag,
                "spacing": np.asarray(ws.resolution, dtype=float).copy(),
                "basis": np.asarray(self.ortho_viewer._canonical_plane_axes(plane.normal)),
                "reference_frame": int(ws.current_t),
                "polygon": polygon.copy(),
            },
        })
        self._refresh_plane_edit_controls()
        self.statusBar().showMessage(f"Tracking plane {index} through {nt} cardiac phases…")

    def _tracked_plane_roi_ready(self, index, result):
        ws = self.workspace
        viewer = self.ortho_viewer
        session = self._plane_edit_session
        if (session is None or session["index"] != index or viewer._roi_transaction is None
                or result["request"]["track_roi"]["mag"] is not ws.mag_raw):
            return
        note = result["tracking_note"]
        self.log(note)
        updates = result["tracked_operations"]
        if updates:
            self._record_plane_roi_draft()
            plane = ws.planes[index]
            plane.roi_edit_operations.update(updates)
            # Editing a single frame after tracking should preserve other frames.
            blocker = QtCore.QSignalBlocker(viewer.check_roi_all_frames)
            viewer.check_roi_all_frames.setChecked(False)
            del blocker
            viewer._roi_scope_base = copy.deepcopy(plane.roi_edit_operations)
            viewer._edit_boundary = viewer._contour_display_override = None
            viewer._edit_boundary_ready = False
            for group in ("plane_region", "plane_content", "plane_contours", "plane_roi_history"):
                viewer._cache.pop(group, None)
            session["auto_contour_initialized"] = True
            session["tracking_note"] = note
            self._plane_roi_preview_changed(index)
        self.statusBar().showMessage(note, 10000)

    @QtCore.Slot(object)
    def _plane_result_ready(self, result):
        request = result["request"]
        ws = self.workspace
        if request["input_signature"] != workspace_signature(ws, include_analysis=False):
            return
        index = next((i for i, p in enumerate(ws.planes) if p.plane_id == request["plane"].plane_id), None)
        if index is None or plane_signature(ws.planes[index]) != request["signature"]:
            return
        if request.get("track_roi") is not None:
            self._tracked_plane_roi_ready(index, result)
            return
        is_preview = bool(request.get('preview'))
        if is_preview:
            if self._plane_edit_session is None or self._plane_edit_session['index'] != index:
                return
            if request.get('auto_contour'):
                self._plane_edit_session['auto_contour_initialized'] = True
        elif any(ws.planes[index].placement.get(key) for key in ('_draft', '_roi_draft')):
            return
        if "measurement_noise_mask" in result:
            ws.measurement_noise_mask = result["measurement_noise_mask"]
            ws.measurement_noise_result = result["measurement_noise_result"]
            ws._measurement_noise_signature = request["data"].get("noise_signature")
        if is_preview:
            if request.get('auto_contour') and request.get('name_from_contour'):
                set_contour_plane_name(ws, ws.planes[index], result.get('contour_label', 0))
                self._update_plane_browser_name(index)
            if request.get('auto_contour') and result['metric']:
                ws.planes[index].roi_edit_operations = copy.deepcopy(request['plane'].roi_edit_operations)
                ws.planes[index].placement['contour_source'] = 'automatic_lumen'
                viewer = self.ortho_viewer
                if viewer._roi_transaction is not None:
                    viewer._roi_scope_base = copy.deepcopy(ws.planes[index].roi_edit_operations)
                    viewer._edit_boundary_ready = False
                for group in ('plane_region', 'plane_content', 'plane_contours', 'plane_roi_history'):
                    viewer._cache.pop(group, None)
                viewer.refresh_plane_contours()
            self._plane_preview_result = dict(signature=plane_signature(ws.planes[index]),
                input_signature=request['input_signature'], metric=result['metric'])
            self._refresh_selection_info()
            self._refresh_plane_curve_metric_options()
            self._refresh_analysis_panel()
            self.ortho_viewer._update_plane_metric_label()
            tracking_note = self._plane_edit_session.pop("tracking_note", None)
            contour_note = result.get('contour_note') or tracking_note
            self.statusBar().showMessage(contour_note or f"Plane {index} flow preview updated.",
                                         8000 if contour_note else 3000)
            return
        remember_unsampled_curves(ws, index, result["metric"], "Plane measurement needs fresh field samples")
        if result['metric']:
            result['metric']['velocity_revision'] = int(ws.input_state.metadata.get('velocity_revision', 0))
        if request.get('auto_contour') and result['metric']:
            before = mutation_snapshot(ws)
            if request.get('name_from_contour'):
                set_contour_plane_name(ws, ws.planes[index], result.get('contour_label', 0))
                self._update_plane_browser_name(index)
            ws.planes[index].roi_edit_operations = copy.deepcopy(request['plane'].roi_edit_operations)
            ws.planes[index].placement['contour_source'] = 'automatic_lumen'
            invalidate_planes(ws, [ws.planes[index].plane_id], 'Automatic lumen contour', roi=True)
            ws.planes[index].metrics = stamp_metric(ws.planes[index], result['metric'], index)
            self._plane_undo_stack.push(_PlaneCommand(self, before, mutation_snapshot(ws), 'Automatic lumen contour'))
        else:
            ws.planes[index].metrics = stamp_metric(ws.planes[index], result['metric'], index)
        if result.get('contour_note'):
            self.log(result['contour_note'])
        refresh_plane_consistency(ws)
        self._last_quality_report = None
        self._persist_plane_outputs(include_pixelwise=False)
        self._refresh_selection_info()
        self._refresh_plane_curve_metric_options()
        self._refresh_analysis_panel()
        self.ortho_viewer._update_plane_metric_label()
        if request.get('auto_contour'):
            self.ortho_viewer.refresh_plane_contours()
        self.statusBar().showMessage(f"Plane {index} measurements updated.", 5000)

    def _recompute_dragged_plane_metrics(self, persist=False, frame_only=False):
        # Full selected-plane series also refreshes peaks, derived ROI summaries
        # and every carry-forward dependency. Global derived fields are reused.
        if self._plane_drag_index is not None:
            self._schedule_plane_calculation(int(self._plane_drag_index))
        self._plane_drag_metrics_dirty = False
