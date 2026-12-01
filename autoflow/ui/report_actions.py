"""Shared case HTML, batch HTML and video actions for the main window."""

from pathlib import Path
import time
from tempfile import TemporaryDirectory
from PySide6 import QtCore, QtGui, QtWidgets

from ..task_control import TaskCancelled


class ReportActionsMixin:
    def _open_report_file(self, path, *, title="QC Report", key="qc"):
        url = QtCore.QUrl.fromLocalFile(str(Path(path).resolve()))
        if not QtGui.QDesktopServices.openUrl(url):
            from .html_view import open_html_document
            open_html_document(self, path, title, key)

    def _report_preview_dir(self):
        if not hasattr(self, "_qc_preview_directory"):
            self._qc_preview_directory = TemporaryDirectory(prefix="autoflow-qc-")
        return Path(self._qc_preview_directory.name)

    def _open_qc_placeholder(self, filename, heading, message):
        # All callers supply constant English text. The preview is independent
        # of the current case and never creates a case output directory.
        path = self._report_preview_dir() / filename
        path.write_text(
            '<!doctype html><html lang="en"><meta charset="utf-8">'
            '<title>AutoFlow · QC Report</title><main><h1>' + heading +
            '</h1><p>' + message + '</p></main></html>', encoding="utf8")
        self._open_report_file(path)

    def _generate_case_qc(self, checked=False, *, show=True):
        from ..report_media import review_signature
        from ..report_snapshot import build_report_snapshot, save_report_html

        workspace = self.workspace
        if not workspace.data_loaded:
            if show:
                self._open_qc_placeholder("no-case.html", "No case loaded",
                                          "Open a case in AutoFlow to review its results.")
            return None
        if getattr(self, "_qc_report_building", False):
            return None
        busy = (self._edit_mode is not None or self._pipeline_running_guard("building the QC report")
                or self._autoseg_running_guard("building the QC report"))
        if busy:
            path = self._case_results_path(workspace) / "analysis_report.html"
            if show and path.is_file():
                self.statusBar().showMessage("Opening the last saved QC report while the task or edit is active.", 7000)
                self._open_report_file(path)
            elif show:
                self._open_qc_placeholder("busy.html", "Analysis in progress",
                                          "Open the report again after the current task or edit finishes.")
            return None

        signature = review_signature(workspace)
        preview = self._report_preview_dir()
        candidate = workspace.copy_for_task()
        prepared_pathlines = self.scene.prepared_report_pathlines() if self.scene is not None else {}

        def generate(progress, log):
            pending = getattr(candidate, "_preprocess_qc_inputs", None)
            if pending is not None:
                # These are diagnostics for masks the user already prepared.
                # Work on the copy so opening a report cannot advance the case.
                self.pipeline.generate_segmentation_preprocess_qc(candidate)
            progress({'stage': 'report', 'message': 'Writing QC report…'})
            snapshot = build_report_snapshot(candidate, _prepared_pathlines=prepared_pathlines)
            try:
                target = Path(self.pipeline._output_dir(candidate)) / "analysis_report.html"
                return Path(save_report_html(snapshot, target)), False
            except OSError as exc:
                log(f"Case output unavailable; using a temporary QC preview: {exc}")
                target = preview / "analysis_report.html"
                return Path(save_report_html(snapshot, target)), True

        self._qc_report_building = True
        try:
            path, temporary = self._run_modal_task("View QC Report", "Preparing current results…", generate)
        except TaskCancelled:
            self.log("QC generation cancelled; previous evidence retained.")
            return None
        except Exception as exc:
            self.log(f"QC generation failed: {type(exc).__name__}: {exc}")
            self.statusBar().showMessage("Unable to generate QC report. See Log.", 8000)
            return None
        finally:
            self._qc_report_building = False
        if temporary:
            self.statusBar().showMessage("Opened a temporary preview. The case report was not saved.", 8000)
        elif workspace.mag_raw is self.workspace.mag_raw:
            self._qc_report_cache = (path, signature)
        self.log(f"QC HTML saved: {path}")
        if show:
            self._open_report_file(path)
        return path

    def _on_open_case_qc(self):
        from ..report_media import review_signature
        if self.workspace.data_loaded:
            path, signature = getattr(self, "_qc_report_cache", (None, None))
            if path is not None and path.is_file() and signature == review_signature(self.workspace):
                self._open_report_file(path)
                return path
        return self._generate_case_qc()

    def _on_open_batch_qc(self):
        path, _ = QtWidgets.QFileDialog.getOpenFileName(self, "Open batch QC report",
            str(self._results_root()), "HTML (*.html)")
        if path:
            self._open_report_file(path, title="Batch QC", key="batch_qc")

    def _on_generate_qc_videos(self):
        if self._pipeline_running_guard('generating QC videos') or not self.workspace.data_loaded:
            return
        from ..report_media import available_video_jobs, report_video_records, video_config_signature, register_report_videos
        from ..rendering.jobs import export_videos_in_process
        self._on_pause()
        self._sync_params_to_ws()
        config = self._rendering_kwargs()
        config['rotate_dynamic_video'] = True
        available = available_video_jobs(self.workspace)
        signature = video_config_signature(config)
        records = {r['family']: r for r in report_video_records(self.workspace)}
        needed = [key for key in available if records.get(key, {}).get('validity') != 'current'
                  or records[key].get('config_signature') != signature]
        if needed:
            config['qc_families'] = needed
            workspace = self.workspace.copy_for_task()
            try:
                out_dir = Path(self.pipeline._output_dir(self.workspace)) / 'qc_videos'
                result = self._run_modal_task('Generate QC Videos', 'Rendering available computed metric families…',
                    lambda progress, log: export_videos_in_process(workspace, out_dir, config, {'qc_all': True}, progress))
                # qc_families is a dispatch selector, not a visual setting.
                stamp_config = dict(config);stamp_config.pop('qc_families', None)
                register_report_videos(self.workspace, result['outputs'], stamp_config)
                for name, error in result.get('errors', {}).items():
                    self.log(f'QC VIDEO ERROR ({name}): {error}')
                    record = self.workspace.input_state.metadata.get('report_videos', {}).get(name)
                    if record is not None:
                        record['browser_error'] = error
                self.log('QC videos: ' + ', '.join(f'{key}: {value or "unavailable"}' for key, value in result['outputs'].items()))
            except TaskCancelled:
                self.log('QC video generation cancelled.')
                return
            except Exception as exc:
                self.log(f'QC VIDEO ERROR: {type(exc).__name__}: {exc}')
                return
        self._on_open_case_qc()

    def _on_export_current_view_video(self, checked=False, *, rotate=False):
        if self._pipeline_running_guard('exporting the current 3D view') or not self.workspace.data_loaded:
            return
        filename = "current_view_rotation.mp4" if rotate else "current_view_cycle.mp4"
        path = self._select_case_export_path("Export Current 3D View Video", filename, "MP4 (*.mp4)")
        if not path:
            return
        from .video_options import CurrentViewVideoDialog
        dialog = CurrentViewVideoDialog(self, self.spin_fps.value(), rotate=rotate)
        if dialog.exec() != QtWidgets.QDialog.DialogCode.Accepted:
            return
        progress = QtWidgets.QProgressDialog('Capturing the current 3D view…', 'Cancel', 0, 1, self)
        progress.setWindowModality(QtCore.Qt.WindowModality.WindowModal)
        progress.setMinimumDuration(0)
        self._view_export_progress = progress
        try:
            from .view_video import export_current_view
            from ..report_media import ensure_browser_video, register_report_videos
            def update(current, total):
                progress.setMaximum(total);progress.setValue(current)
            result = export_current_view(self, path, fps=dialog.fps.value(), cycles=dialog.cycles.value(),
                                         resolution=dialog.output_resolution(), **dialog.motion_options(),
                                         cancelled=progress.wasCanceled, progress=update)
            progress.close()
            self._run_modal_task('Encode browser video', 'Preparing in-app playback…',
                lambda emit, log: ensure_browser_video(path))
            register_report_videos(self.workspace, {'current_view': path}, result,
                                   camera_behavior='rotating_current_view' if result['rotate'] else 'fixed_current_view', phase_behavior='cardiac_cycle')
            self.log(f'Current 3D view video saved: {path} ({result["frames"]} frames, {result["resolution"][0]} x {result["resolution"][1]} px)')
        except TaskCancelled:
            self.log('Current 3D view video export cancelled.')
        except Exception as exc:
            self.log(f'CURRENT VIEW VIDEO ERROR: {type(exc).__name__}: {exc}')
        finally:
            progress.close();progress.deleteLater();self._view_export_progress = None
