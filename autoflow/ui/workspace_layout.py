"""Contextual workspace panels and selected-layer appearance controls."""

from pathlib import Path

from PySide6 import QtCore, QtGui, QtWidgets

from ..core.models import ObjectKind
from .parameter_help import bind_help
from .pinned_metrics import PINNED_METRICS, pinned_metric_keys
from .browser import BrowserStateMixin
from .theme import interface_accent, interface_icon, standard_icon


class StageShortcuts(QtWidgets.QWidget):
    """Use the toolbar's free width without increasing its minimum width."""

    def __init__(self, buttons, overflow):
        super().__init__()
        self._overflow = overflow
        self.setSizePolicy(QtWidgets.QSizePolicy.Ignored, QtWidgets.QSizePolicy.Preferred)
        self._buttons = tuple(buttons)
        self._candidates = ()
        row = QtWidgets.QHBoxLayout(self)
        row.setContentsMargins(0, 0, 0, 0)
        for button in self._buttons:
            row.addWidget(button)
            button.hide()
        row.addWidget(overflow)
        row.addStretch(1)

    def set_buttons(self, buttons):
        self._candidates = tuple(buttons)
        self._fit_buttons()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._fit_buttons()

    def _fit_buttons(self):
        spacing = self.layout().spacing()
        remaining = self.width() - self._overflow.sizeHint().width() - spacing
        visible = set()
        for button in self._candidates:
            width = button.sizeHint().width()
            if width > remaining:
                break
            visible.add(button)
            remaining -= width + spacing
        for button in self._buttons:
            button.setVisible(button in visible)


class WorkspaceLayoutMixin(BrowserStateMixin):
    def _build_layer_appearance(self, layout):
        self.appearance_panel = QtWidgets.QGroupBox()
        self.appearance_panel.setFlat(True)
        self.appearance_layout = QtWidgets.QVBoxLayout(self.appearance_panel)
        self.appearance_layout.setContentsMargins(6, 6, 6, 6)
        self.appearance_layout.setSizeConstraint(QtWidgets.QLayout.SetMinimumSize)
        self.appearance_layout.setAlignment(QtCore.Qt.AlignTop)
        self.appearance_form = QtWidgets.QFormLayout()
        self.appearance_form.setRowWrapPolicy(QtWidgets.QFormLayout.WrapLongRows)
        self.layer_cmap = QtWidgets.QComboBox()
        self.layer_cmap.addItems(['jet', 'turbo', 'viridis', 'plasma', 'magma', 'gray', 'inferno', 'RdBu_r', 'tab10'])
        self.layer_cmap.currentTextChanged.connect(self._set_layer_cmap)
        self.appearance_form.addRow('Colormap', self.layer_cmap)
        bind_help(self.appearance_form, self.layer_cmap, 'Colormap for the selected scalar layer(s). Source data and numerical results are unchanged.')
        self.layer_color = QtWidgets.QPushButton('Choose color…')
        self.layer_color.clicked.connect(self._choose_layer_color)
        self.appearance_form.addRow('Color', self.layer_color)
        bind_help(self.appearance_form, self.layer_color, 'Uniform color for the selected layer(s) without scalar coloring. Segmentation label colors remain in the segmentation workspace.')
        self.layer_scalar_bar = QtWidgets.QCheckBox('Show colorbar')
        self.layer_scalar_bar.toggled.connect(self._set_layer_scalar_bar)
        self.layer_colorbar_row = QtWidgets.QWidget()
        bar_row = QtWidgets.QHBoxLayout(self.layer_colorbar_row)
        bar_row.setContentsMargins(0, 0, 0, 0)
        bar_row.addWidget(self.layer_scalar_bar)
        self.layer_colorbar_layout = QtWidgets.QPushButton('Layout…')
        self.layer_colorbar_layout.setObjectName('colorbarLayoutButton')
        self.layer_colorbar_layout.clicked.connect(lambda: self._open_action_settings('render'))
        bar_row.addWidget(self.layer_colorbar_layout)
        self.appearance_form.addRow(self.layer_colorbar_row)
        self.appearance_layout.addLayout(self.appearance_form)
        self.appearance_panel.hide()
        layout.addWidget(self.appearance_panel)

    def _finish_compact_workspace(self, log_widget):
        self._build_selection_details()
        self.log_dock = QtWidgets.QDockWidget('Log', self)
        self.log_dock.setObjectName('LogDock')
        self.log_dock.setWidget(log_widget)
        self.addDockWidget(QtCore.Qt.BottomDockWidgetArea, self.log_dock)
        self.log_dock.hide()
        self.pwv_dock.hide()
        self._document_dock_state = None
        self.workspace_pages.currentChanged.connect(self._sync_workspace_docks)
        view_menu = self.view_menu
        view_menu.addSeparator()
        view_menu.addAction(self.pwv_dock.toggleViewAction())
        view_menu.addAction(self.segmentation_dock.toggleViewAction())
        view_menu.addAction(self.log_dock.toggleViewAction())
        self.log_toggle = QtWidgets.QToolButton()
        self.log_toggle.setDefaultAction(self.log_dock.toggleViewAction())
        self.statusBar().addPermanentWidget(self.log_toggle)
        self._measurement_plane = None
        self._sync_context_panels()

    def _build_selection_details(self):
        self.details_scroll = QtWidgets.QScrollArea(self.details_panel)
        self.details_scroll.setWidgetResizable(True)
        self.details_scroll.setFrameShape(QtWidgets.QFrame.NoFrame)
        self.details_layout.addWidget(self.details_scroll)
        self.selection_details = QtWidgets.QFrame(self.details_scroll)
        self.selection_details.setObjectName("selectionDetails")
        details = QtWidgets.QVBoxLayout(self.selection_details)
        details.setContentsMargins(10, 6, 10, 6)
        details.setSpacing(8)
        self.selection_tabs.add_to(details)
        self.details_placeholder = QtWidgets.QLabel("Select a path, plane, or layer.")
        self.details_placeholder.setWordWrap(True)
        details.addWidget(self.details_placeholder)
        self._build_pwv_dock()
        details.addWidget(self.pwv_dock)
        self.appearance_toggle = QtWidgets.QToolButton()
        self.appearance_toggle.setObjectName("browserAppearanceToggle")
        self.appearance_toggle.setText("Appearance")
        self.appearance_toggle.setCheckable(True)
        self.appearance_toggle.setArrowType(QtCore.Qt.RightArrow)
        self.appearance_toggle.setToolButtonStyle(QtCore.Qt.ToolButtonTextBesideIcon)
        self.appearance_toggle.toggled.connect(self._toggle_selection_appearance)
        details.addWidget(self.appearance_toggle)
        details.addWidget(self.appearance_panel)
        details.addStretch(1)
        self.details_scroll.setWidget(self.selection_details)
        self._selection_details_timer = QtCore.QTimer(self)
        self._selection_details_timer.setSingleShot(True)
        self._selection_details_timer.timeout.connect(self._refresh_detail_controls)
        self._selection_details_key = None

    def _toggle_selection_appearance(self, checked):
        direction = QtCore.Qt.DownArrow if checked else QtCore.Qt.RightArrow
        self.appearance_toggle.setArrowType(direction)
        self.appearance_panel.setVisible(checked and bool(self._browser_selected_objects()))

    def _queue_detail_refresh(self):
        timer = getattr(self, "_selection_details_timer", None)
        if timer is not None and not timer.isActive():
            timer.start(0)

    def _refresh_detail_controls(self):
        show = (self._plane_edit_enabled or not self.btn_undo_plane.isHidden()
                or not self.btn_redo_plane.isHidden() or self._plane_jobs.is_running)
        self.plane_controls.setVisible(show)
        has_rows = not self.text_plane_info.title.isHidden() and bool(self.text_plane_info._row_labels)
        has_curve = not self.pwv_dock.isHidden() and self._analysis_mode() == "plane_curve"
        self.btn_plane_details.setVisible(has_rows and has_curve)
        expanded = self.btn_plane_details.isChecked()
        self.btn_plane_details.setArrowType(QtCore.Qt.DownArrow if expanded else QtCore.Qt.RightArrow)
        self.text_plane_info.rows.setVisible(has_rows and (not has_curve or expanded))
        duplicates = set()
        if has_rows and not self.pwv_dock.isHidden() and not self.label_pwv_status.pinned.isHidden():
            pinned = set(pinned_metric_keys(self.workspace))
            duplicates = {name for key, name, _, _ in PINNED_METRICS
                          if key in ('net_flow', 'peak_velocity') and key in pinned}
        self.text_plane_info.hide_duplicate_rows(duplicates)

    def _set_image_preset(self, index):
        splitter = self.image_splitter
        previous = self._image_preset_index
        sizes = splitter.sizes()
        if previous is not None and all(sizes):
            self._image_preset_sizes[previous] = sizes
        self._image_preset_index = index
        splitter.setSizes(self._image_preset_sizes[index])
        self.ortho_viewer.set_plane_review(bool(index))

    def _select_workflow_page(self, key):
        for index in range(self.workflow_tabs.count()):
            if self._workflow_stage_key(index) == key:
                blocker = QtCore.QSignalBlocker(self.workflow_tabs)
                self.workflow_tabs.setCurrentIndex(index)
                del blocker
                self._on_workflow_stage_changed(index)
                return

    def _toggle_stage_qc_panel(self):
        if self.review_panel.isVisible():
            self.review_panel.hide()
            self.mid_splitter.widget(1).hide()
        else:
            self._inspect_qc_in_3d()

    def _inspect_qc_in_3d(self):
        if self.workspace_pages.currentWidget() is not self.workspace_page:
            self._select_workflow_page("input")
        if self._last_quality_report is None:
            self._refresh_quality_panel()
        self._filter_qc_rows()
        self.mid_splitter.widget(1).show()
        self.review_panel.show()
        self.mid_splitter.setSizes([330, 360])
        self.scene.request_render()

    def _sync_workspace_docks(self, index):
        docks = {'segmentation': self.segmentation_dock, 'measurements': self.pwv_dock}
        if self.workspace_pages.currentWidget() is not self.workspace_page:
            if self._document_dock_state is None:
                self._document_dock_state = {key: dock.isVisible() for key, dock in docks.items()}
            for dock in docks.values():
                dock.hide()
        elif self._document_dock_state is not None:
            stage = self._workflow_stage_key()
            for key, dock in docks.items():
                allowed = stage == "correction" if key == "segmentation" else True
                dock.setVisible(self._document_dock_state.get(key, False) and allowed)
            self._document_dock_state = None

    def _build_export_page(self):
        page = self._export_page = QtWidgets.QScrollArea(self.workspace_pages)
        page.setObjectName('exportPage')
        page.setWidgetResizable(True)
        page.setFrameShape(QtWidgets.QFrame.NoFrame)
        body = QtWidgets.QWidget()
        outer = QtWidgets.QHBoxLayout(body)
        outer.setContentsMargins(24, 24, 24, 24)
        panel = QtWidgets.QWidget()
        panel.setMaximumWidth(1040)
        layout = QtWidgets.QVBoxLayout(panel)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(18)
        review = QtWidgets.QHBoxLayout()
        self.btn_view_case_qc = QtWidgets.QPushButton("View QC Report")
        self.btn_view_case_qc.setProperty("role", "primary")
        self.btn_view_case_qc.setIcon(interface_icon("document", "#ffffff"))
        self.btn_view_case_qc.clicked.connect(self._on_open_case_qc)
        review.addWidget(self.btn_view_case_qc, 2)
        layout.addLayout(review)
        self.export_output_label = QtWidgets.QLabel()
        self.export_output_label.setWordWrap(True)
        self.export_output_label.setTextFormat(QtCore.Qt.PlainText)
        self.export_output_label.setTextInteractionFlags(QtCore.Qt.TextSelectableByMouse)
        folder = QtWidgets.QHBoxLayout()
        folder.addWidget(self.export_output_label, 1)
        default_folder = QtWidgets.QPushButton('Default folder…')
        default_folder.clicked.connect(self._on_choose_results_folder)
        folder.addWidget(default_folder)
        self.btn_open_results_folder = QtWidgets.QPushButton('Open folder')
        self.btn_open_results_folder.setIcon(standard_icon(self, 'SP_DirOpenIcon'))
        self.btn_open_results_folder.clicked.connect(self._on_open_results_folder)
        folder.addWidget(self.btn_open_results_folder)
        layout.addLayout(folder)
        self._export_case_buttons = []

        def group(title, tone, buttons):
            box = QtWidgets.QGroupBox(title)
            accent = interface_accent(tone, self)
            box.setStyleSheet(f"QGroupBox {{ border-left: 3px solid {accent}; }} "
                              f"QGroupBox::title {{ color: {accent}; }}")
            grid = QtWidgets.QGridLayout(box)
            grid.setSpacing(10)
            for index, (button, icon) in enumerate(buttons):
                button.setIcon(interface_icon(icon, accent))
                button.setMinimumHeight(44)
                grid.addWidget(button, index // 2, index % 2)
                self._export_case_buttons.append(button)
            grid.setColumnStretch(0, 1)
            grid.setColumnStretch(1, 1)
            layout.addWidget(box)

        self.btn_export_analysis_report = QtWidgets.QPushButton("Analysis Report (HTML)…")
        self.btn_export_analysis_report.clicked.connect(self._on_export_analysis_report)
        self.btn_export_quality = QtWidgets.QPushButton("QC Results (JSON)…")
        self.btn_export_quality.clicked.connect(self._on_export_quality_report)
        group('Reports', 'review', [(self.btn_export_analysis_report, 'document'),
                                    (self.btn_export_quality, 'document')])
        self.btn_export_planes = QtWidgets.QPushButton("Plane Coordinates (JSON)…")
        self.btn_export_planes.clicked.connect(self._on_export_plane_coordinates)
        self.btn_export_plane_measurements = QtWidgets.QPushButton('Plane Measurements (JSON)…')
        self.btn_export_plane_measurements.clicked.connect(self._on_export_plane_measurements)
        group('Planes', 'geometry', [(self.btn_export_planes, 'planes'),
                                     (self.btn_export_plane_measurements, 'metrics')])
        videos = []
        for label, callback, name in [
                ('Metric Videos (MP4)…', self._on_export_videos, 'exportVideos'),
                ('Current 3D View (MP4)…', self._on_export_current_view_video, 'exportCurrentViewVideo'),
                ('Rotating 3D View (MP4)…', lambda checked=False: self._on_export_current_view_video(rotate=True), 'exportRotatingViewVideo'),
                ('QC Videos (MP4)…', self._on_generate_qc_videos, 'generateQCVideos')]:
            button = QtWidgets.QPushButton(label)
            button.setObjectName(name)
            button.clicked.connect(callback)
            icon = 'orbit' if name == 'exportRotatingViewVideo' else 'video'
            videos.append((button, icon))
        group('Videos', 'measure', videos)
        layout.addStretch(1)
        outer.addStretch(1)
        outer.addWidget(panel, 5)
        outer.addStretch(1)
        page.setWidget(body)
        self.workspace_pages.addWidget(page)

    def _results_root(self):
        settings = QtCore.QSettings("AutoFlow", "AutoFlow")
        selected = settings.value("paths/results_root", "", type=str)
        if selected:
            return Path(selected).expanduser()
        documents = QtCore.QStandardPaths.writableLocation(QtCore.QStandardPaths.DocumentsLocation)
        return Path(documents or Path.home() / "Documents") / "AutoFlow" / "Results"

    def _case_results_path(self, workspace=None):
        workspace = self.workspace if workspace is None else workspace
        if workspace.data_loaded and workspace.paths.output_dir:
            try:
                return Path(self.pipeline._output_dir(workspace, reserve=False))
            except OSError:
                return Path(workspace.paths.output_dir)
        return self._results_root()

    def _on_open_results_folder(self):
        target = self._case_results_path().resolve()
        if target.is_dir():
            QtGui.QDesktopServices.openUrl(QtCore.QUrl.fromLocalFile(str(target)))

    def _select_case_export_path(self, title, filename, file_filter):
        from ..case_output import timestamped_export_path

        directory = self._case_results_path()
        default = timestamped_export_path(directory, filename)
        path, _ = QtWidgets.QFileDialog.getSaveFileName(self, title, default, file_filter)
        if not path:
            return ""
        path = Path(path)
        suffix = Path(filename).suffix
        if path.suffix.lower() != suffix:
            path = path.with_name(path.name + suffix)
        if path.parent.resolve() == directory.resolve():
            try:
                parent = Path(self.pipeline._output_dir(self.workspace))
            except OSError as exc:
                self._show_blocking_error(f"Unable to write to the results folder: {exc}", title=title)
                return ""
            path = parent / path.name
            self._refresh_export_page()
        return str(path)

    def _on_choose_results_folder(self):
        folder = QtWidgets.QFileDialog.getExistingDirectory(self, "Choose Default Results Folder",
                                                            str(self._results_root()))
        if folder:
            QtCore.QSettings("AutoFlow", "AutoFlow").setValue("paths/results_root", folder)
            self._refresh_export_page()
            self.statusBar().showMessage("Results folder set for newly opened cases.", 6000)

    def _on_open_export_page(self):
        self._select_workflow_page('export')

    def _refresh_export_page(self):
        from ..core.plane_state import current_plane_metrics

        path = self._case_results_path()
        self.export_output_label.setText(str(path))
        self.btn_open_results_folder.setEnabled(path.is_dir())
        for button in self._export_case_buttons:
            button.setEnabled(bool(self.workspace.data_loaded))
        self.btn_export_planes.setEnabled(self.workspace.data_loaded and bool(self.workspace.planes))
        self.btn_export_plane_measurements.setEnabled(bool(current_plane_metrics(self.workspace)))

    def _build_browser_tools(self, layout):
        row = QtWidgets.QHBoxLayout()
        title = QtWidgets.QLabel('Browser')
        title.setObjectName('browserTitle')
        row.addWidget(title, 1)
        self.btn_browser_add_plane = QtWidgets.QToolButton()
        self.btn_browser_add_plane.setText('+ Add plane')
        self.btn_browser_add_plane.setPopupMode(QtWidgets.QToolButton.MenuButtonPopup)
        self.btn_browser_add_plane.clicked.connect(lambda: self._add_plane_from_browser(2))
        menu = QtWidgets.QMenu(self.btn_browser_add_plane)
        for label, index in [('After previous plane', 2), ('At cursor', 0), ('On selected path', 1)]:
            action = menu.addAction(label)
            action.triggered.connect(lambda checked=False, source=index: self._add_plane_from_browser(source))
        coordinates = menu.addAction('At coordinates…')
        coordinates.triggered.connect(self._add_plane_at_coordinates)
        offset_widget = QtWidgets.QWidget(menu)
        offset_layout = QtWidgets.QHBoxLayout(offset_widget)
        offset_layout.addWidget(QtWidgets.QLabel('Normal offset'))
        self.spin_next_plane_offset = QtWidgets.QDoubleSpinBox()
        self.spin_next_plane_offset.setRange(.1, 1000.)
        self.spin_next_plane_offset.setDecimals(1)
        self.spin_next_plane_offset.setSuffix(' mm')
        self.spin_next_plane_offset.setValue(self._next_plane_offset())
        self.spin_next_plane_offset.valueChanged.connect(lambda value:
            self.workspace.render_settings.setdefault('plane_editing', {}).update(normal_offset_mm=float(value)))
        offset_layout.addWidget(self.spin_next_plane_offset)
        offset_action = QtWidgets.QWidgetAction(menu)
        offset_action.setDefaultWidget(offset_widget)
        menu.addSeparator()
        menu.addAction(offset_action)
        button = self.btn_browser_add_plane
        button.setMenu(menu)
        button.setContextMenuPolicy(QtCore.Qt.CustomContextMenu)
        button.customContextMenuRequested.connect(lambda point: menu.exec(button.mapToGlobal(point)))
        row.addWidget(self.btn_browser_add_plane)
        self.browser_options_button = QtWidgets.QToolButton()
        self.browser_options_button.setText('…')
        self.browser_options_button.setToolTip('Browser options')
        self.browser_options_button.setPopupMode(QtWidgets.QToolButton.InstantPopup)
        row.addWidget(self.browser_options_button)
        self.btn_measurements = QtWidgets.QPushButton('Measurements', self._browser_parking)
        self.btn_measurements.clicked.connect(lambda: self._show_measurements())
        layout.addLayout(row)

    def _add_plane_from_browser(self, source):
        self.combo_plane_add_source.setCurrentIndex(source)
        self._add_manual_plane()
        self._sync_context_panels()

    def _show_measurements(self, mode=None):
        if mode is not None:
            index = self.combo_analysis_mode.findData(mode)
            if index >= 0:
                self.combo_analysis_mode.setCurrentIndex(index)
        if self.workspace_pages.currentWidget() is self.workspace_page:
            self.pwv_dock.show()
        elif self._document_dock_state is not None:
            self._document_dock_state['measurements'] = True
        self._refresh_analysis_panel()

    def _on_browser_select(self):
        self._apply_browser_selection()
        self._sync_context_panels()

    def _sync_context_panels(self):
        if not hasattr(self, 'selection_details'):
            return
        self.btn_browser_add_plane.setEnabled(bool(self.workspace.data_loaded) and not self._plane_edit_enabled and self._edit_mode is None)
        items = self.tree_objects.selectedItems()
        self.btn_delete_obj.setEnabled(bool(items) and not self._plane_edit_enabled and self._edit_mode is None)
        current = self.tree_objects.currentItem()
        item = current if current in items else (items[0] if items else None)
        if item is None:
            self._selection_details_key = None
            self._measurement_plane = None
            self.selection_tabs.hide()
            self.appearance_toggle.hide()
            self.appearance_panel.hide()
            self.details_placeholder.show()
            if self._analysis_mode() == "plane_curve":
                self.pwv_dock.hide()
            return
        self.details_placeholder.hide()
        plane = int(self._selected_plane_index)
        node = item.data(0, int(QtCore.Qt.UserRole)+1)
        single = len(items) == 1
        has_plane = (0 <= plane < len(self.workspace.planes) and bool(items)
                     and all((self.workspace.scene_objects.get(row.data(0, QtCore.Qt.UserRole)) is not None
                              and self.workspace.scene_objects[row.data(0, QtCore.Qt.UserRole)].kind == ObjectKind.PLANE)
                             for row in items))
        has_path = single and (self.workspace.selected_path_index >= 0 or node in {'path', 'path_reference'})
        if has_plane:
            self.selection_tabs.setCurrentIndex(0)
            information = self.text_plane_info
        elif has_path:
            self.selection_tabs.setCurrentIndex(1)
            information = self.text_path_info
        else:
            self.selection_tabs.setCurrentIndex(2)
            information = self.text_layer_info
            objects = self._browser_selected_objects()
            title = item.text(0) if single else f'{len(objects)} layers selected'
            if not single:
                subtitle = ''
            elif item.data(0, QtCore.Qt.UserRole) is None:
                subtitle = f'{len(objects)} layers'
            elif objects and objects[0].kind == ObjectKind.SEGMENTATION:
                subtitle = 'Segmentation'
            elif objects and objects[0].kind == ObjectKind.METRIC:
                subtitle = 'Metric layer'
            else:
                subtitle = ''
            information.set_summary(title, subtitle, [], '', plain_text=title)
        information.header_layout.addWidget(self.btn_measurements)
        self.selection_tabs.show()
        key = tuple(self._browser_view_key(selected) for selected in items)
        changed = key != self._selection_details_key
        if changed:
            self._selection_details_key = key
            self.appearance_toggle.setChecked(not (has_plane or has_path))
        self.appearance_toggle.setVisible(bool(self._browser_selected_objects()))
        self._refresh_layer_appearance(self._browser_selected_objects())
        self._toggle_selection_appearance(self.appearance_toggle.isChecked())
        identity = (id(self.workspace.planes[plane]), plane) if has_plane else None
        if identity is not None and identity != getattr(self, '_measurement_plane', None):
            self._show_measurements('plane_curve')
        elif identity is None and self._measurement_plane is not None and self._analysis_mode() == "plane_curve":
            self.pwv_dock.hide()
        self.btn_measurements.setVisible((has_plane or has_path) and self.pwv_dock.isHidden())
        self._measurement_plane = identity
        self._queue_detail_refresh()

    def _refresh_layer_appearance(self, objects):
        if not hasattr(self, 'appearance_panel'):
            return
        self.appearance_toggle.setVisible(bool(objects))
        self.appearance_panel.setVisible(bool(objects) and self.appearance_toggle.isChecked())
        if not objects:
            return
        obj = objects[0]
        scalar = all(bool(item.scalars) or item.data_key == 'pcmra_volume' or self.scene.is_content_render(item) for item in objects)
        categorical = any(item.kind == ObjectKind.SEGMENTATION for item in objects)
        solid = all(not item.scalars and item.data_key != 'pcmra_volume' and not self.scene.is_content_render(item) for item in objects)
        for control, visible in ((self.layer_cmap, scalar and not categorical),
                                 (self.layer_color, solid), (self.layer_colorbar_row, scalar)):
            control.setVisible(visible)
            label = self.appearance_form.labelForField(control)
            if label is not None:
                label.setVisible(visible)
        blocker = QtCore.QSignalBlocker(self.layer_cmap)
        if self.layer_cmap.findText(str(obj.cmap)) < 0:
            self.layer_cmap.addItem(str(obj.cmap))
        self.layer_cmap.setCurrentText(str(obj.cmap))
        del blocker
        blocker = QtCore.QSignalBlocker(self.layer_scalar_bar)
        self.layer_scalar_bar.setChecked(all(item.show_scalar_bar for item in objects))
        del blocker
        color = QtGui.QColor(str(obj.color or '#ffffff'))
        swatch = QtGui.QPixmap(12, 12)
        swatch.fill(color if color.isValid() else QtCore.Qt.transparent)
        self.layer_color.setIcon(QtGui.QIcon(swatch))
        planes_selected = any(item.kind == ObjectKind.PLANE for item in objects)
        self.plane_display_controls.setVisible(planes_selected)
        if planes_selected:
            self._sync_plane_display_controls()
        self._queue_detail_refresh()

    def _set_layer_cmap(self, value):
        if not self.scene:
            return
        for obj in self._browser_selected_objects():
            if self.scene.is_content_render(obj):
                self.scene.update_content_render(obj.uid, cmap=value)
            elif obj.scalars or obj.data_key == 'pcmra_volume':
                obj.cmap = value
                if obj.data_key == "streamlines_live":
                    from copy import deepcopy
                    from ..rendering.style import render_style_settings
                    styles = deepcopy(render_style_settings(self.workspace))
                    styles["metrics"].setdefault("streamlines", {})["cmap"] = value
                    self.workspace.render_settings["render_style_cfg"] = styles
                if obj.data_key.startswith("pathline_"):
                    index = int(obj.data_key.rsplit("_", 1)[-1])
                    self.workspace.render_settings.setdefault("pathline_cmaps", {})[self.workspace.planes[index].plane_id] = value
                self.scene.readd_object(obj, refresh_scalar_bar=False)
        self.scene.render_all()
        self._refresh_content_render_controls()

    def _set_layer_scalar_bar(self, checked):
        if not self.scene:
            return
        for obj in self._browser_selected_objects():
            obj.show_scalar_bar = bool(checked)
            self.scene.apply_object_properties(obj, render=False)
        self.scene.render_all()

    def _choose_layer_color(self):
        objects = [obj for obj in self._browser_selected_objects() if not obj.scalars]
        if not objects:
            return
        color = QtWidgets.QColorDialog.getColor(QtGui.QColor(str(objects[0].color)), self, 'Layer color')
        if not color.isValid():
            return
        for obj in objects:
            if obj.data_key.startswith('pathline_') and obj.data_key.rsplit('_', 1)[-1].isdigit():
                self._set_pathline_color(int(obj.data_key.rsplit('_', 1)[-1]), color.name())
            else:
                obj.color = color.name()
                self.scene.apply_object_properties(obj, render=False)
        self.scene.render_all()
        self._refresh_layer_appearance(objects)
