"""Structured anatomical placement controls shared by the plane settings table."""

from .theme import SemanticButtonBox
import copy

from PySide6 import QtCore, QtWidgets

from ..plane_rules import PCA_CONNECTION_ANCHORS, normalize_label_plane_rules, placement_count, supports_connection_flow_fallback


ANCHORS = (
    ("Straight continuous trunk", "straight_label_trunk"),
    ("Label branch", "label_branch"),
    ("Branch at vessel connection", "label_reference_branch"),
    ("MCA exit from ICA junction", "mca_ica_exit"),
    ("Proximal MCA from ICA", "continuous_mca_exit"),
    ("Most medial PCA flow inlet", "pca_medial_inlet"),
    ("Proximal PCA from inlet", "continuous_pca_inlet"),
    ("Most medial PCA inlet via BA or ICA", "ba_pca_medial_entry"),
    ("Shortest BA route to the PCA inlet", "ba_pca_shortest_entry"),
    ("Anterior LPCA entry at BA fork", "ba_lpca_anterior_entry"),
    ("BA fork entry (left: superior exit; right: medial entry)", "ba_pca_fork_entry"),
    ("Most medial PCA entry connected to BA", "medial_ba_pca"),
    ("Flow-entry branch", "flow_inlet_branch"),
    ("Flow-exit branch", "flow_outlet_branch"),
    ("PV branch at the confluence", "portal_branch"),
    ("PV trunk after the inlets", "portal_common_trunk"),
    ("Independent portal inlets", "portal_inlet"),
    ("Saved multi-branch label route", "label_trunk"),
    ("Saved route from vessel reference", "label_reference"),
    ("Observed label connections (all arms)", "label_connections"),
    ("Longest label interval on one branch", "label_longest"),
    ("Label-local path level", "label_level"), ("Highest label-local path level", "label_terminal"),
    ("MPA trunk at LPA/RPA", "mpa_connected_trunk"),
    ("MPA / LPA / RPA junction", "pulmonary_split"), ("SMV / SV / PV confluence", "portal_confluence"),
    ("First PV split after confluence", "pv_first_split"), ("Common PV route", "portal_trunk"),
    ("LVA / RVA / BA confluence", "vertebral_confluence"), ("BA / LPCA / RPCA junction", "pca_split"),
    ("Left ICA / MCA / ACA junction", "left_carotid_split"), ("Right ICA / MCA / ACA junction", "right_carotid_split"),
    ("SSS / StrS / LTS / RTS confluence", "sinus_confluence"), ("Aortic side-branch origin", "aortic_origin"),
    ("ARCH route from AAO to DAO", "arch_route"),
)
ANCHOR_TITLES = {value: title for title, value in ANCHORS}
PATH_CHOICES = (("Require one branch", "unique"), ("Dominant branch / longest saved interval", "longest"),
                ("Each independent origin / saved path", "all"),
                ("Greatest foot–head span", "longest_fh_span"),
                ("Longest FH-oriented branch", "hf_longest"),
                ("Most inferior label endpoint", "lowest_fh_endpoint"))


def placement_summary(rule):
    if rule.get("plane_mode") != "landmark":
        return "Legacy layout: " + str(rule.get("plane_mode", "fixed_step"))
    rows = []
    for spec in rule.get("placements", []):
        title = ANCHOR_TITLES.get(spec["anchor"], spec["anchor"])
        if spec["anchor"] == "label_level":
            title += f" L{spec.get('level', 1)}"
        if spec["anchor"] in {"label_level", "label_terminal", "label_trunk", "label_reference", "label_branch", "label_reference_branch", "mca_ica_exit", "continuous_mca_exit", "flow_inlet_branch", "flow_outlet_branch", "portal_branch"}:
            title += "; " + dict((value, label) for label, value in PATH_CHOICES)[spec.get("path_selection", "unique")]
        position = (f"{spec['count']} planes every {spec['spacing_mm']:g} mm" if spec["position"] == "fixed_spacing" else
                    "before flow-oriented end " + f"{spec.get('offset_mm',5):g} mm" if spec["position"]=="before_end" else
                    "after flow-oriented start " + f"{spec.get('offset_mm',5):g} mm" if spec["position"]=="after_start" else
                    "inside label +" + f"{spec.get('offset_mm', 5):g} mm" if spec["position"] == "near" else
                    "Random " + "–".join(f"{100 * float(x):.6g}%" for x in spec.get("fraction_range", [.1,.9]))
                    if spec["position"] == "random" else
                    ", ".join(f"{100 * float(x):.6g}%" for x in spec["fractions"]))
        if spec.get("fraction_reference"):
            position += " from flow-oriented " + ("end" if spec["fraction_reference"] == "flow_end" else "start")
        if spec.get("flow_direction_fallback") == "midpoint":
            position += " (midpoint for short intervals or unknown flow)"
        rows.append(title + " → " + position)
        if spec.get('inlet_selection') == 'lowest_z':
            rows[-1] += '; most inferior branch start' if spec["anchor"] == "label_reference_branch" else '; lowest Z terminal entry'
        if spec.get('inlet_selection') == 'highest_fh': rows[-1] += '; most superior terminal entry'
        if spec.get('outlet_selection') == 'lowest_z': rows[-1] += '; lowest Z terminal exit'
        if spec.get("connection_fallback") == "flow_endpoint":
            endpoint = "PCA flow entry" if spec["anchor"] in PCA_CONNECTION_ANCHORS else "label flow endpoint"
            rows[-1] += f"; fallback: {endpoint}"
        if spec.get("reference_labels"):
            rows[-1] += " from " + " / ".join(spec["reference_labels"])
        if spec.get("scope")=="label":
            rows[-1] += "; whole label"
        if spec.get("when_connected_to"):
            rows[-1] += "; when connected to " + ", ".join(spec["when_connected_to"]) + f"; otherwise L{spec['otherwise_level']}"
        if spec.get("fallback"):
            rows[-1] += "; no connection: " + placement_summary({"plane_mode":"landmark", "plane_count":1,
                                                               "placements":[spec["fallback"]]})
    condition = rule.get("when_labels_present")
    if condition:
        alternative = placement_summary(dict(condition, plane_mode="landmark"))
        rows.append(f"When {' and '.join(condition['labels'])} are present, use {alternative}")
    return ("Disabled; " if rule.get("plane_count") == 0 else "") + " | ".join(rows)


class LandmarkPlanDialog(QtWidgets.QDialog):
    def __init__(self, name, rule, parent=None, *, allow_fallback=True):
        super().__init__(parent)
        self.name, self.original = str(name), copy.deepcopy(rule)
        self.rule = None
        self.allow_fallback = False
        self.setWindowTitle(self.name + " — landmark placement plan")
        self.resize(850, 495)
        layout = QtWidgets.QVBoxLayout(self)
        self.enabled = QtWidgets.QCheckBox("Enable measurements for " + self.name)
        self.enabled.setObjectName("landmark_enabled")
        self.enabled.setChecked(rule.get("plane_count", 0) > 0)
        layout.addWidget(self.enabled)
        self.enabled.setToolTip("Each row defines a connection or path property and positions inside the target label. "
            "The pulmonary and portal defaults can use a label flow endpoint when a connection is missing. "
            "Missing placements and rejected sections retain per-label reasons.")
        self.table = QtWidgets.QTableWidget(0, 12)
        self.table.setObjectName("landmark_placements")
        self.table.setHorizontalHeaderLabels(["Anchor", "Level", "Paths", "Position", "Distance (mm)", "Position (%)", "No connection", "Level condition", "Scope", "Endpoint", "Fallback", "Planes"])
        for column, explanation in enumerate((
                "Anatomical connection or path property used to locate this measurement.",
                "Label-local level of the selected path.", "Which paths at that level receive measurements.",
                "Placement by physical offset or fractional positions.", "Physical offset in millimetres from the chosen anchor.",
                "Fixed positions, or two bounds for Random, as percentages along the selected label interval.",
                "Fallback used only when the requested anatomical connection is absent.",
                "Apply a level condition when the specified labels connect in the same physical component.",
                "Resolve this plan for each component or across the complete label.")):
            self.table.horizontalHeaderItem(column).setToolTip(explanation)
        self.table.setColumnHidden(6, True)
        self.table.setColumnHidden(7, True)
        self.table.horizontalHeader().setSectionResizeMode(QtWidgets.QHeaderView.Interactive)
        for column, width in enumerate((188, 66, 190, 205, 92, 96, 125, 135, 112, 155, 170, 66)):
            self.table.setColumnWidth(column, width)
        self.table.horizontalHeader().moveSection(11, 4)
        self.table.horizontalHeader().setStretchLastSection(True)
        self.table.setHorizontalScrollMode(QtWidgets.QAbstractItemView.ScrollPerPixel)
        self.table.setVerticalScrollMode(QtWidgets.QAbstractItemView.ScrollPerPixel)
        self.table.setMinimumHeight(128)
        self.table.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectRows)
        layout.addWidget(self.table, 1)
        actions = QtWidgets.QHBoxLayout()
        add = QtWidgets.QPushButton("Add placement")
        add.setObjectName("add_landmark_placement")
        remove = QtWidgets.QPushButton("Remove selected")
        remove.setObjectName("remove_landmark_placement")
        add.clicked.connect(lambda: self.add_placement({"anchor": "label_level", "level": 1,
            "position": "fractions", "fractions": [.5]}))
        remove.clicked.connect(self.remove_selected)
        actions.addWidget(add)
        actions.addWidget(remove)
        actions.addStretch()
        layout.addLayout(actions)
        self.advanced_toggle = QtWidgets.QToolButton()
        self.advanced_toggle.setText("Advanced")
        self.advanced_toggle.setCheckable(True)
        self.advanced_toggle.setArrowType(QtCore.Qt.RightArrow)
        self.advanced_toggle.setToolButtonStyle(QtCore.Qt.ToolButtonTextBesideIcon)
        self.advanced_toggle.toggled.connect(self.refresh)
        layout.addWidget(self.advanced_toggle)
        advanced = QtWidgets.QGroupBox("Filters and smoothing")
        advanced.setToolTip("Inherit shared settings unless explicitly overridden for this label.")
        form = QtWidgets.QFormLayout(advanced)
        self.overrides = {}
        for key, title in (("segmentation_filter", "Branch support"), ("fov_boundary_filter", "Warn on FOV boundary contact")):
            combo = QtWidgets.QComboBox()
            for text, data in (("Inherit", None), ("Enabled", True), ("Disabled", False)):
                combo.addItem(text, data)
            combo.setCurrentIndex(combo.findData(rule.get(key)))
            combo.setObjectName("landmark_" + key)
            self.overrides[key] = combo
            form.addRow(title, combo)
        for key, title, choices in (
            ('smoothing_method', 'Path smoothing', (('Radius adaptive','radius_adaptive'),('Savitzky-Golay (legacy)','savgol'),('None','none'))),
            ('smoothing_backend', 'Fit backend', (('Auto (CPU for paths)','auto'),('CPU','cpu'),('GPU with CPU fallback','gpu'))),
        ):
            control = QtWidgets.QComboBox()
            control.addItem('Inherit', None)
            for label,value in choices:
                control.addItem(label,value)
            control.setCurrentIndex(control.findData(rule.get(key)))
            control.setObjectName('landmark_'+key)
            self.overrides[key] = control
            form.addRow(title,control)
        for key, title, minimum, maximum in (
            ("fov_boundary_max_fraction", "FOV contact warning threshold", -1., 1.),
            ('smoothing_radius_factor', 'Half-window / radius', 0., 100.),
            ('smoothing_max_displacement_ratio', 'Maximum displacement / radius', -1., 1.),
            ('smoothing_sample_step_mm', 'Physical sample spacing (mm)', 0., 100.),
            ('smoothing_radius_sigma_mm', 'Radius smoothing scale (mm)', -1., 100.),
            ("smoothing_window", "Path smoothing window", 0, 100001),
            ("smoothing_polyorder", "Path smoothing order", -1, 100),
            ("inter_time", "Path interpolation factor", 0, 1000),
        ):
            control = QtWidgets.QDoubleSpinBox() if isinstance(minimum, float) else QtWidgets.QSpinBox()
            control.setRange(minimum, maximum)
            control.setSpecialValueText("Inherit")
            if isinstance(control, QtWidgets.QDoubleSpinBox):
                control.setDecimals(4)
                control.setSingleStep(.01)
            control.setValue(rule[key] if rule.get(key) is not None else minimum)
            control.setObjectName("landmark_" + key)
            self.overrides[key] = control
            form.addRow(title, control)
        scroll = QtWidgets.QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QtWidgets.QFrame.NoFrame)
        scroll.setWidget(advanced)
        scroll.setMaximumHeight(215)
        scroll.hide()
        self.advanced_toggle.toggled.connect(scroll.setVisible)
        layout.addWidget(scroll)
        self.error = QtWidgets.QLabel()
        self.error.setWordWrap(True)
        self.error.setStyleSheet("color: #b42318")
        layout.addWidget(self.error)
        buttons = SemanticButtonBox(QtWidgets.QDialogButtonBox.Ok | QtWidgets.QDialogButtonBox.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)
        for spec in rule.get("placements", []):
            self.add_placement(spec)
        self.enabled.toggled.connect(self.refresh)
        self.refresh()

    def add_placement(self, spec):
        row = self.table.rowCount()
        self.table.insertRow(row)
        anchor = QtWidgets.QComboBox()
        for title, value in ANCHORS:
            if value in {"mca_ica_exit", "continuous_mca_exit"} and self.name not in {"LMCA", "RMCA"}:
                continue
            if value == "ba_lpca_anterior_entry" and self.name != "LPCA":
                continue
            if value == "mpa_connected_trunk" and self.name != "MPA":
                continue
            if value in {"pca_medial_inlet", "continuous_pca_inlet", "ba_pca_medial_entry", "ba_pca_shortest_entry", "ba_pca_fork_entry", "medial_ba_pca"} and self.name not in {"LPCA", "RPCA"} and spec["anchor"] != value:
                continue
            if value in {"label_trunk","label_reference"} and spec["anchor"] != value:
                continue
            anchor.addItem(title, value)
        anchor.setCurrentIndex(anchor.findData(spec["anchor"]))
        anchor.setProperty("reference_labels", spec.get("reference_labels"))
        level = QtWidgets.QSpinBox()
        level.setRange(1, 10000)
        level.setValue(spec.get("level", 1))
        paths = QtWidgets.QComboBox()
        for title, value in PATH_CHOICES:
            paths.addItem(title, value)
        paths.setCurrentIndex(paths.findData(spec.get("path_selection", "unique")))
        position = QtWidgets.QComboBox()
        position.addItem("Offset inside label", "near")
        position.addItem("Fixed spacing", "fixed_spacing")
        position.addItem("Fractions of label interval", "fractions")
        position.addItem("Random within selected branch", "random")
        position.addItem("Random from flow-oriented start", "flow_start_random")
        position.addItem("Random from flow-oriented end", "flow_end_random")
        position.addItem("Before flow-oriented end", "before_end")
        position.addItem("After flow-oriented start", "after_start")
        if self.name == "BA":
            position.addItem("After flow start (midpoint if unknown)", "after_start_midpoint")
        position.addItem("Fractions from flow-oriented start", "flow_start_fractions")
        position.addItem("Fractions from flow-oriented end", "flow_end_fractions")
        position_value = spec["position"]
        if spec.get("fraction_reference"):
            position_value = spec["fraction_reference"] + "_" + position_value
        elif spec.get("flow_direction_fallback") == "midpoint":
            position_value = "after_start_midpoint"
        position.setCurrentIndex(position.findData(position_value))
        offset = QtWidgets.QDoubleSpinBox()
        offset.setDecimals(3)
        offset.setRange(0, 10000)
        offset.setValue(spec.get("spacing_mm", spec.get("offset_mm", 5.)))
        offset.setToolTip("Millimetres between sections in Fixed spacing, or a single offset for an offset method.")
        quantity = QtWidgets.QSpinBox()
        quantity.setRange(1, 100000)
        quantity.setValue(spec.get("count", 2))
        quantity.setToolTip("Number of evenly spaced planes. The first plane is one spacing from the anchor.")
        self.table.setCellWidget(row, 11, quantity)
        source_positions = spec.get("fraction_range", [.1,.9]) if spec["position"] == "random" else spec.get("fractions", [.5])
        fractions = QtWidgets.QLineEdit(", ".join(f"{100 * float(x):.15g}" for x in source_positions))
        fractions.setToolTip("Fixed percentages such as 20, 50, 80. Random takes two bounds such as 10, 90 and draws a fresh position on every generation.")
        fractions.setProperty("source_text", fractions.text())
        fractions.setProperty("source_fractions", list(source_positions))
        for column, control in enumerate((anchor, level, paths, position, offset, fractions)):
            if isinstance(control, QtWidgets.QComboBox):
                control.setSizeAdjustPolicy(QtWidgets.QComboBox.AdjustToMinimumContentsLengthWithIcon)
                control.setMinimumContentsLength(6)
                control.setToolTip(control.currentText())
                control.currentTextChanged.connect(control.setToolTip)
            self.table.setCellWidget(row, column, control)
            signal = (control.currentIndexChanged if isinstance(control, QtWidgets.QComboBox) else
                      control.textChanged if isinstance(control, QtWidgets.QLineEdit) else control.valueChanged)
            signal.connect(self.refresh)
        def update_random_bounds():
            if position.currentData() in {"random", "flow_start_random", "flow_end_random"}:
                fractions.setText("10, 90")
        position.currentIndexChanged.connect(update_random_bounds)
        fallback = QtWidgets.QPushButton("Edit fallback…" if spec.get("fallback") else "No fallback")
        fallback.setProperty("fallback_spec", copy.deepcopy(spec.get("fallback")))
        fallback.clicked.connect(lambda *_args, widget=fallback: self.edit_fallback(widget))
        self.table.setCellWidget(row, 6, fallback)
        condition = QtWidgets.QPushButton("Edit condition…" if spec.get("when_connected_to") else "Always this level")
        condition.setProperty("connected_labels", list(spec.get("when_connected_to", [])))
        condition.setProperty("otherwise_level", spec.get("otherwise_level", 1))
        condition.clicked.connect(lambda *_args, widget=condition: self.edit_condition(widget))
        self.table.setCellWidget(row, 7, condition)
        scope=QtWidgets.QComboBox()
        scope.addItem("Each component","component")
        scope.addItem("Whole label","label")
        scope.setCurrentIndex(scope.findData(spec.get("scope","component")))
        self.table.setCellWidget(row,8,scope)
        scope.currentIndexChanged.connect(self.refresh)
        inlet = QtWidgets.QComboBox()
        inlet.addItem("Any observed endpoint", "any")
        inlet.addItem("Terminal endpoint", "terminal")
        inlet.addItem("Most anterior endpoint", "anterior")
        inlet.addItem("Patient rightmost endpoint", "rightmost")
        inlet.addItem("Patient leftmost endpoint", "leftmost")
        inlet.addItem("Most inferior endpoint", "lowest_z")
        inlet.addItem("Most superior endpoint", "highest_fh")
        inlet.setCurrentIndex(inlet.findData(spec.get("outlet_selection", spec.get("inlet_selection", "any"))))
        self.table.setCellWidget(row, 9, inlet); inlet.currentIndexChanged.connect(self.refresh)
        fallback_combo = QtWidgets.QComboBox()
        fallback_combo.setProperty("original_value", spec.get("connection_fallback"))
        fallback_combo.addItem("No fallback", "none")
        fallback_label = "Use PCA flow entry" if self.name in {"LPCA", "RPCA"} else "Use label flow endpoint"
        fallback_combo.addItem(fallback_label, "flow_endpoint")
        fallback_combo.setCurrentIndex(fallback_combo.findData(spec.get("connection_fallback",
            "flow_endpoint" if spec["anchor"] == "mpa_connected_trunk" else "none")))
        self.table.setCellWidget(row, 10, fallback_combo)
        fallback_combo.currentIndexChanged.connect(self.refresh)
        self.table.selectRow(row)
        self.refresh()

    def edit_fallback(self, button):
        spec = button.property("fallback_spec") or {"anchor":"label_longest", "position":"fractions", "fractions":[.5]}
        count = placement_count(spec)
        dialog = LandmarkPlanDialog(self.name + " fallback", {"plane_mode":"landmark", "plane_count":count,
                                    "placements":[spec]}, self, allow_fallback=False)
        try:
            if dialog.exec() != QtWidgets.QDialog.Accepted:
                return
            fallback = dialog.rule["placements"]
            if dialog.rule["plane_count"] and len(fallback) != 1:
                QtWidgets.QMessageBox.warning(self, "Fallback", "Use exactly one fallback placement.")
                return
            value = fallback[0] if dialog.rule["plane_count"] else None
            button.setProperty("fallback_spec", copy.deepcopy(value))
            button.setText("Edit fallback…" if value else "No fallback")
            self.refresh()
        finally:
            dialog.deleteLater()

    def edit_condition(self, button):
        dialog = QtWidgets.QDialog(self)
        dialog.setWindowTitle("Conditional label-local level")
        form = QtWidgets.QFormLayout(dialog)
        labels = QtWidgets.QLineEdit(", ".join(button.property("connected_labels") or []))
        other = QtWidgets.QSpinBox(); other.setRange(1,10000); other.setValue(button.property("otherwise_level") or 1)
        form.addRow("Connected labels (comma separated)", labels)
        form.addRow("Otherwise use L", other)
        from .parameter_help import bind_help
        bind_help(form, labels, "Use the selected L level only when all listed labels connect in the same physical component. Leave blank to always use this level.")
        bind_help(form, other, "Label-local level used when the required connected labels are absent.")
        buttons = SemanticButtonBox(QtWidgets.QDialogButtonBox.Ok | QtWidgets.QDialogButtonBox.Cancel)
        buttons.accepted.connect(dialog.accept); buttons.rejected.connect(dialog.reject); form.addRow(buttons)
        try:
            if dialog.exec() == QtWidgets.QDialog.Accepted:
                values = [value.strip() for value in labels.text().replace("，",",").split(",") if value.strip()]
                button.setProperty("connected_labels", values)
                button.setProperty("otherwise_level", other.value())
                button.setText("Edit condition…" if values else "Always this level")
                self.refresh()
        finally:
            dialog.deleteLater()

    def remove_selected(self):
        rows = {index.row() for index in self.table.selectedIndexes()}
        if not rows and self.table.currentRow() >= 0:
            rows = {self.table.currentRow()}
        for row in sorted(rows, reverse=True):
            self.table.removeRow(row)
        self.refresh()

    def placements(self):
        placements = []
        for row in range(self.table.rowCount()):
            anchor, level, paths, position, offset, fractions = [self.table.cellWidget(row, i) for i in range(6)]
            value = position.currentData()
            spec = {"anchor": anchor.currentData(), "position": value.rsplit("_", 1)[-1]
                    if value.startswith(("flow_start_", "flow_end_")) else value}
            if value.startswith(("flow_start_", "flow_end_")):
                spec["fraction_reference"] = value.rsplit("_", 1)[0]
            elif value == "after_start_midpoint":
                spec.update(position="after_start", flow_direction_fallback="midpoint")
            if spec["anchor"] == "label_level":
                spec["level"] = level.value()
            if spec["anchor"] == "label_reference_branch" and anchor.property("reference_labels"):
                spec["reference_labels"] = list(anchor.property("reference_labels"))
            if spec["anchor"] in {"label_level", "label_terminal", "label_trunk", "label_reference", "label_branch", "label_reference_branch", "mca_ica_exit", "continuous_mca_exit", "flow_inlet_branch", "flow_outlet_branch", "portal_branch"}:
                choice = paths.currentData()
                if choice == "lowest_fh_endpoint" and spec["anchor"] != "label_branch":
                    choice = "unique"
                if choice != "unique" or spec["anchor"] in {"label_branch","label_reference_branch","mca_ica_exit","continuous_mca_exit","flow_inlet_branch","flow_outlet_branch","portal_branch"}:
                    spec["path_selection"] = choice
            scope=self.table.cellWidget(row,8)
            if spec["anchor"] in {"label_level","label_terminal","label_longest","label_trunk","label_branch","flow_inlet_branch","flow_outlet_branch"} and scope.currentData()=="label":
                spec["scope"]="label"
            fallback = self.table.cellWidget(row, 6)
            if self.allow_fallback and spec["anchor"] == "label_connections" and fallback.property("fallback_spec"):
                spec["fallback"] = copy.deepcopy(fallback.property("fallback_spec"))
            condition = self.table.cellWidget(row, 7)
            if False and spec["anchor"] == "label_level" and condition.property("connected_labels"):
                spec["when_connected_to"] = list(condition.property("connected_labels"))
                spec["otherwise_level"] = int(condition.property("otherwise_level"))
            if spec["position"] == "fixed_spacing":
                spec.update(spacing_mm=offset.value(), count=self.table.cellWidget(row, 11).value())
            elif spec["position"] in {"near","before_end","after_start"}:
                spec["offset_mm"] = offset.value()
            else:
                text = fractions.text().strip()
                key = "fraction_range" if spec["position"] == "random" else "fractions"
                if text == fractions.property("source_text"):
                    spec[key] = list(fractions.property("source_fractions"))
                else:
                    spec[key] = [float(part.strip().removesuffix("%")) / 100 for part in text.replace("，", ",").split(",")]
            inlet, fallback_combo = self.table.cellWidget(row, 9), self.table.cellWidget(row, 10)
            if inlet.currentData() != 'any':
                if spec['anchor'] in {'flow_inlet_branch', 'label_reference_branch'}:
                    spec['inlet_selection'] = inlet.currentData()
                elif spec['anchor'] == 'flow_outlet_branch':
                    spec['outlet_selection'] = inlet.currentData()
            if supports_connection_flow_fallback(self.name, spec['anchor']):
                selected_fallback = fallback_combo.currentData()
                implicit_fallback = 'flow_endpoint' if spec['anchor'] == 'mpa_connected_trunk' else 'none'
                if selected_fallback != implicit_fallback or fallback_combo.property("original_value") is not None:
                    spec['connection_fallback'] = selected_fallback
            placements.append(spec)
        return placements

    def refresh(self, *_args):
        advanced = self.advanced_toggle.isChecked()
        self.advanced_toggle.setArrowType(QtCore.Qt.DownArrow if advanced else QtCore.Qt.RightArrow)
        relevant_columns = set()
        for row in range(self.table.rowCount()):
            anchor, level, paths, position, offset, fractions = [self.table.cellWidget(row, i) for i in range(6)]
            if fractions is None:
                continue
            continuous_pca = anchor.currentData() == "continuous_pca_inlet"
            if continuous_pca and position.currentData() != "fractions":
                position.setCurrentIndex(position.findData("fractions"))
            position.setEnabled(not continuous_pca)
            level.setEnabled(anchor.currentData() == "label_level")
            paths.setEnabled(anchor.currentData() in {"label_level", "label_terminal", "label_trunk", "label_reference", "label_branch", "label_reference_branch", "mca_ica_exit", "continuous_mca_exit", "flow_inlet_branch", "flow_outlet_branch", "portal_branch"})
            fallback = self.table.cellWidget(row, 6)
            condition = self.table.cellWidget(row, 7)
            scope=self.table.cellWidget(row,8)
            if scope is not None:
                scope.setEnabled(anchor.currentData() in {"label_level","label_terminal","label_longest","label_trunk","label_branch","flow_inlet_branch","flow_outlet_branch"})
            if fallback is not None:
                fallback.setEnabled(self.allow_fallback and anchor.currentData() == "label_connections")
            if condition is not None:
                condition.setEnabled(False)
            inlet, fallback_combo = self.table.cellWidget(row, 9), self.table.cellWidget(row, 10)
            if inlet is not None:
                is_reference = anchor.currentData() == "label_reference_branch"
                inlet.setEnabled(is_reference or anchor.currentData() in {"flow_inlet_branch", "flow_outlet_branch"})
                inlet.model().item(inlet.findData("terminal")).setEnabled(not is_reference)
                if is_reference and inlet.currentData() == "terminal":
                    inlet.setCurrentIndex(inlet.findData("any"))
            if fallback_combo is not None:
                fallback_combo.setEnabled(supports_connection_flow_fallback(self.name, anchor.currentData()))
            midpoint_index = position.findData("after_start_midpoint")
            if midpoint_index >= 0:
                eligible = anchor.currentData() == "label_branch" and paths.currentData() == "longest_fh_span"
                position.model().item(midpoint_index).setEnabled(eligible)
                if not eligible and position.currentIndex() == midpoint_index:
                    position.setCurrentIndex(position.findData("after_start"))
            fixed = position.currentData() == "fixed_spacing"
            self.table.cellWidget(row, 11).setEnabled(fixed)
            offset.setEnabled(fixed or position.currentData() in {"near", "before_end", "after_start", "after_start_midpoint"})
            fractions.setEnabled(not offset.isEnabled())
            for column in (1, 2, 4, 5, 6, 7, 8, 9, 10, 11):
                control = self.table.cellWidget(row, column)
                if control is not None and control.isEnabled():
                    relevant_columns.add(column)
        for column in (1, 2, 4, 5, 6, 7, 8, 9, 10, 11):
            self.table.setColumnHidden(column, column not in relevant_columns or (6 <= column <= 10 and not advanced))

    def accept(self):
        try:
            rule = copy.deepcopy(self.original)
            rule.pop("main_path", None)
            rule["plane_mode"] = "landmark"
            rule["placements"] = self.placements()
            rule["plane_count"] = (sum(placement_count(spec) for spec in rule["placements"]) if self.enabled.isChecked() else 0)
            for key, control in self.overrides.items():
                rule[key] = (control.currentData() if isinstance(control, QtWidgets.QComboBox) else
                             None if control.value() == control.minimum() else control.value())
            self.rule = normalize_label_plane_rules({self.name: rule})[self.name]
        except (ValueError, TypeError) as exc:
            self.error.setText(str(exc))
            return
        super().accept()
