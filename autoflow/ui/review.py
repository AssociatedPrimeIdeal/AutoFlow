"""Native QC inspection and report export actions."""

from .theme import SemanticButtonBox
import html
import copy
import os
import base64
import numpy as np
from datetime import datetime, timezone
from PySide6 import QtCore, QtGui, QtWidgets

from ..core.plane_state import workspace_signature
from ..qc_locations import iter_issues
from .qc_overlay import QCOverlay


class ReviewMixin:
    def _capture_report_images(self):
        from ..qc_locations import issue_anchors
        images = []
        ws = self.workspace
        signature = workspace_signature(ws)
        camera = copy.deepcopy(self.plotter.camera_position)
        preview = self.scene._interaction_preview_active
        label_actor = None
        def encoded(qimage):
            buffer = QtCore.QBuffer()
            buffer.open(QtCore.QIODevice.OpenModeFlag.WriteOnly)
            qimage.save(buffer, "PNG")
            return bytes(buffer.data().toBase64()).decode("ascii")
        try:
            self.scene.set_interaction_preview(False, render=False)
            self._update_qc_overlay()
            self._qc_overlay.update(self._last_quality_report, enabled=True, on_top=True)
            anchors = issue_anchors(ws, self._last_quality_report or {})
            if anchors:
                label_actor = self.plotter.add_point_labels(self._qc_overlay.points,
                    [f"QC {i+1}" for i in range(len(anchors))], show_points=False, font_size=12,
                    always_visible=True, reset_camera=False, render=False, name="qc_report_labels")
            self.plotter.view_isometric(render=False)
            self.scene.request_render()
            self.scene.flush_render()
            image = self.plotter.screenshot(return_img=True)
            image = np.ascontiguousarray(image[:, :, :3])
            qimage = QtGui.QImage(image.data, image.shape[1], image.shape[0], image.strides[0], QtGui.QImage.Format.Format_RGB888).copy()
            images.append({"mime": "image/png", "data_base64": encoded(qimage), "plane_id": None,
                "phase": ws.current_t, "camera": str(self.plotter.camera_position),
                "caption": "3D QC context at displayed phase; red dots mark warnings and errors, gray marks stale findings. Path-level markers represent the whole path / whole cycle. "+
                    "; ".join(f"QC {i+1}: {record['issue_id']}" for i, record in enumerate(anchors)),
                "issues": [record["issue_id"] for record in anchors], "anchors": anchors,
                "dependency_signature": signature})
            index = self.ortho_viewer._selected_plane_idx
            if index is not None and 0 <= index < len(ws.planes):
                images.append({"mime": "image/png", "data_base64": encoded(self.ortho_viewer.slice_views["axial"].grab().toImage()),
                    "plane_id": ws.planes[index].plane_id, "phase": ws.current_t,
                    "caption": f"Selected plane {index} cross section and displayed contour", "dependency_signature": signature})
        finally:
            if label_actor is not None:
                self.plotter.remove_actor(label_actor, render=False)
            if hasattr(self, "_qc_overlay"):
                self._update_qc_overlay()
            self.plotter.camera_position = camera
            self.scene.set_interaction_preview(preview, render=False)
            self.scene.request_render()
            self.scene.flush_render()
        return images

    def _on_export_analysis_report(self):
        from ..report_snapshot import build_report_snapshot, save_report_html
        if self._pipeline_running_guard("exporting an analysis report") or not self.workspace.data_loaded:
            return
        path = self._select_case_export_path("Export Analysis Report", "analysis_report.html", "HTML (*.html)")
        if not path:
            return
        dialog = QtWidgets.QDialog(self)
        dialog.setWindowTitle("Report sections")
        layout = QtWidgets.QVBoxLayout(dialog)
        layout.addWidget(QtWidgets.QLabel("Required QC findings, missing results, and provenance are always included."))
        options = {}
        for key, label in (("metrics", "Metrics"), ("curves", "Flow curves"), ("images", "3D QC and selected-plane image"),
                           ("qc", "Full QC evidence and human review"), ("methods", "Parameters and methods"),
                           ("videos", "Rotation and playback videos")):
            box = QtWidgets.QCheckBox(label)
            box.setChecked(True)
            layout.addWidget(box)
            options[key] = box
        buttons = SemanticButtonBox(QtWidgets.QDialogButtonBox.StandardButton.Ok | QtWidgets.QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(dialog.accept)
        buttons.rejected.connect(dialog.reject)
        layout.addWidget(buttons)
        if dialog.exec() != QtWidgets.QDialog.DialogCode.Accepted:
            return
        self._on_pause()
        self._refresh_quality_panel()
        try:
            sections = [key for key, box in options.items() if box.isChecked()]
            images = self._capture_report_images() if "images" in sections else []
            workspace = self.workspace
            prepared_pathlines = self.scene.prepared_report_pathlines() if self.scene is not None and "images" in sections else {}

            def export(progress, _log):
                progress({"stage": "report", "message": "Preparing the analysis report…"})
                snapshot = build_report_snapshot(workspace, images=images, include_spatial="images" in sections,
                                                 _prepared_pathlines=prepared_pathlines)
                return save_report_html(snapshot, path, sections=sections)

            self._run_modal_task("Export analysis report", "Writing a self-contained HTML report…", export)
            self.log("Analysis report exported: "+path)
            self._open_report_file(path)
        except Exception as exc:
            self.log(f"REPORT EXPORT ERROR: {type(exc).__name__}: {exc}")

    def _build_qc_details(self, layout):
        self.check_qc_markers = QtWidgets.QCheckBox("Show Fail / Warn / Stale markers in 3D")
        self.check_qc_markers.setChecked(True)
        self.check_qc_markers.toggled.connect(lambda _: self._update_qc_overlay())
        self.check_qc_all = QtWidgets.QCheckBox("Show passed checks and unavailable checks")
        self.check_qc_all.toggled.connect(self._filter_qc_rows)
        layout.addWidget(self.check_qc_markers)
        self.check_qc_marker_on_top = QtWidgets.QCheckBox("Show QC markers through surfaces")
        self.check_qc_marker_on_top.setChecked(True)
        self.check_qc_marker_on_top.setToolTip("Display overlay only; physical issue coordinates and automatic QC are unchanged")
        self.check_qc_marker_on_top.toggled.connect(lambda _: self._update_qc_overlay())
        layout.addWidget(self.check_qc_marker_on_top)
        layout.addWidget(self.check_qc_all)
        self.quality_details = QtWidgets.QTextBrowser()
        self.quality_details.setMinimumHeight(130)
        self.quality_details.setMaximumHeight(230)
        layout.addWidget(self.quality_details)
        self.quality_review_note = QtWidgets.QLineEdit()
        self.quality_review_note.setPlaceholderText("Review note (kept separately from automatic QC)")
        layout.addWidget(self.quality_review_note)
        self.btn_mark_quality_reviewed = QtWidgets.QPushButton("Mark selected issue reviewed")
        self.btn_mark_quality_reviewed.clicked.connect(self._mark_quality_reviewed)
        layout.addWidget(self.btn_mark_quality_reviewed)
        self.quality_table.itemSelectionChanged.connect(self._quality_selection_changed)

    def _stage_checks(self):
        from .app import _WORKFLOW_STEPS
        stage = self._workflow_stage_key()
        stages = {"input": {"Input & QC"}, "correction": {"Segmentation", "Preprocessing"},
                  "centerline": {"Centerline & Planes"}, "hemodynamics": {"Hemodynamics"}}
        steps = {step.value for step in _WORKFLOW_STEPS.get(stage, ())}
        return [check for check in (self._last_quality_report or {}).get("checks", ())
                if check.get("stage") in stages.get(stage, ())
                or check["id"].removeprefix("execution.") in steps]

    def _refresh_stage_qc(self):
        from concurrent.futures import ThreadPoolExecutor
        from ..quality import build_quality_report
        ws = self.workspace
        if (not ws.data_loaded or self._workflow_stage_key() == "export" or self._edit_mode
                or self._plane_edit_session or self._pipeline_thread or self._autoseg_thread):
            self.stage_qc_button.hide()
            if self._pipeline_thread or self._autoseg_thread:
                self._stage_qc_timer.start(500)
            return
        signature = workspace_signature(ws)
        key = (signature, repr(ws.pipeline.errors), tuple(ws.pipeline.completed.items()))
        if self._stage_qc_future is not None:
            if not self._stage_qc_future.done():
                self._stage_qc_timer.start(200)
                return
            future, self._stage_qc_future = self._stage_qc_future, None
            if self._stage_qc_key == key:
                try:
                    self._display_quality_report(future.result())
                except Exception as exc:
                    self.log(f"Stage QC unavailable: {exc}")
                    self.stage_qc_button.hide()
                    return
        if key != self._stage_qc_key:
            self.stage_qc_button.hide()
            self._stage_qc_key = key
            if self._stage_qc_executor is None:
                self._stage_qc_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="AutoFlow-QC")
            self._stage_qc_future = self._stage_qc_executor.submit(
                build_quality_report, ws.copy_for_task(), dependency_signature=signature)
            self._stage_qc_timer.start(200)
            return
        findings = [issue for issue in iter_issues({"checks": self._stage_checks()})
                    if issue.get("status") in {"warn", "fail"} or issue.get("validity") == "stale"]
        self.stage_qc_button.setVisible(bool(findings))
        if findings:
            title = findings[0]["title"]
            if len(findings) > 1:
                title += f" (+{len(findings) - 1})"
            self.stage_qc_button.setText(title)
            self.stage_qc_button.setToolTip("\n".join(f"{item['title']} — {item['summary']}" for item in findings[:8]))

    def _filter_qc_rows(self):
        if not hasattr(self, "quality_table"):
            return
        checks = self._stage_checks()
        stage_ids = {check["id"] for check in checks}
        show_flow = self._workflow_stage_key() == "hemodynamics"
        self.flow_report_tree.setVisible(show_flow)
        self.flow_report_summary_label.setVisible(show_flow)
        self.quality_summary_label.setText(" · ".join(f"{status.replace('_', ' ')} {sum(c['status'] == status for c in checks)}"
            for status in ("fail", "warn", "pass", "not_run") if any(c["status"] == status for c in checks)))
        for index in range(self.quality_table.topLevelItemCount()):
            item = self.quality_table.topLevelItem(index)
            check = item.data(0, QtCore.Qt.ItemDataRole.UserRole) or {}
            actionable = any(i.get("status") in {"warn", "fail"} or i.get("validity") == "stale"
                             for i in iter_issues({"checks": [check]}))
            item.setHidden(check.get("id") not in stage_ids or (not self.check_qc_all.isChecked() and not actionable))
            if check.get("details"):
                item.setExpanded(True)

    def _update_qc_overlay(self):
        if self.scene is None:
            return
        if not hasattr(self, "_qc_overlay"):
            self._qc_overlay = QCOverlay(self.scene, self._qc_marker_selected, self)
        enabled = (self.workspace.data_loaded and self._workflow_stage_key() != "export"
                   and self._plane_edit_session is None and self._edit_mode is None
                   and self.check_qc_markers.isChecked())
        current = (self._last_quality_report or {}).get("dependency_signature")
        if enabled and current != workspace_signature(self.workspace):
            enabled = False
            if not self._stage_qc_timer.isActive():
                self._stage_qc_timer.start(200)
        report = {"checks": self._stage_checks()} if enabled else None
        self._qc_overlay.update(report, enabled=enabled, on_top=self.check_qc_marker_on_top.isChecked())

    def _qc_marker_selected(self, ids):
        if len(ids) > 1:
            menu = QtWidgets.QMenu(self)
            checks = {c["issue_id"]: c for c in iter_issues(self._last_quality_report or {})}
            actions = {menu.addAction(checks[uid]["title"]+" · "+checks[uid]["summary"]): uid for uid in ids if uid in checks}
            action = menu.exec(self.cursor().pos())
            if action not in actions:
                return
            ids = [actions[action]]
        if self.review_panel.isHidden():
            self._inspect_qc_in_3d()
        iterator = QtWidgets.QTreeWidgetItemIterator(self.quality_table)
        while iterator.value():
            item = iterator.value()
            check = item.data(0, QtCore.Qt.ItemDataRole.UserRole) or {}
            if check.get("issue_id") in ids:
                item.setHidden(False)
                self.quality_table.setCurrentItem(item)
                self.quality_table.scrollToItem(item)
                return
            iterator += 1

    def _quality_selection_changed(self):
        item = self.quality_table.currentItem()
        check = item.data(0, QtCore.Qt.ItemDataRole.UserRole) if item is not None else None
        if not check:
            return
        esc = lambda value: html.escape(str(value if value is not None else "—"))
        self.quality_details.setHtml("<b>"+esc(check["title"])+"</b><br>"+"<br>".join(
            f"<b>{label}:</b> {esc(value)}" for label, value in (
                ("Automatic QC", check["status"]), ("Validity", check.get("validity")),
                ("Scope", str(check.get("scope_kind"))+" / "+str(check.get("phase_scope"))),
                ("Evidence", check.get("summary")), ("Observed", check.get("observed")),
                ("Threshold", check.get("threshold")), ("Next action", check.get("action")),
                ("Location", check.get("location_method")), ("Issue ID", check.get("issue_id")),
                ("Human review", check.get("review", {}).get("status", "unreviewed")))))
        self.quality_review_note.setText(check.get("review", {}).get("note", ""))
        self.btn_mark_quality_reviewed.setEnabled(check.get("validity") == "current")
        uid_set = set(check.get("plane_ids", []))
        index = next((i for i, plane in enumerate(self.workspace.planes) if plane.plane_id in uid_set), None)
        if index is not None and self._plane_edit_session is None and self.ortho_viewer._roi_transaction is None:
            self._selected_plane_index = index
            uid = self._find_uid_by_indexed_data_key("plane", index)
            self._select_browser_item_by_uid(uid)
            self.ortho_viewer.set_selected_plane(index)
            self.scene.highlight_plane(uid)
        if check.get("scope_kind") == "path" and check.get("path_ids"):
            path_index = check["path_ids"][0]
            self.scene.highlight_path(self._find_uid_by_indexed_data_key("smooth_path", path_index))

    def _mark_quality_reviewed(self):
        item = self.quality_table.currentItem()
        check = item.data(0, QtCore.Qt.ItemDataRole.UserRole) if item is not None else None
        if not check or check.get("validity") != "current":
            return
        self.workspace.input_state.metadata.setdefault("quality_reviews", {})[check["issue_id"]] = {
            "status": "reviewed", "note": self.quality_review_note.text(),
            "at": datetime.now(timezone.utc).isoformat(), "dependency_signature": check["dependency_signature"]}
        issue_id = check["issue_id"]
        self._refresh_quality_panel()
        self._qc_marker_selected([issue_id])
