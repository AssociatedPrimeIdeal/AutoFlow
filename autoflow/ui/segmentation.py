from .theme import semantic_button
from PySide6 import QtCore, QtWidgets


SOURCE_LABELS = {
    "original": "Original",
    "imported": "Imported",
    "threshold": "Threshold",
    "auto": "Auto",
}


class SegmentationDock(QtWidgets.QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self._build_ui()

    def _build_ui(self):
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(6, 6, 6, 6)
        layout.setSpacing(6)

        source_group = QtWidgets.QGroupBox("Source")
        source_form = QtWidgets.QFormLayout(source_group)
        self.combo_source = QtWidgets.QComboBox()
        self.check_visible = QtWidgets.QCheckBox()
        self.check_visible.setChecked(True)
        self.slider_opacity = QtWidgets.QSlider(QtCore.Qt.Horizontal)
        self.slider_opacity.setRange(0, 100)
        self.slider_opacity.setValue(15)
        self.provenance_toggle = QtWidgets.QToolButton()
        self.provenance_toggle.setText("Provenance")
        self.provenance_toggle.setToolButtonStyle(QtCore.Qt.ToolButtonTextBesideIcon)
        self.provenance_toggle.setCheckable(True)
        self.provenance_toggle.setArrowType(QtCore.Qt.RightArrow)
        self.provenance_toggle.toggled.connect(self._toggle_provenance)
        self.provenance_toggle.hide()
        self.text_provenance = QtWidgets.QPlainTextEdit()
        self.text_provenance.setReadOnly(True)
        self.text_provenance.setMaximumHeight(100)
        self.text_provenance.hide()
        source_actions = QtWidgets.QWidget()
        source_actions_layout = QtWidgets.QHBoxLayout(source_actions)
        source_actions_layout.setContentsMargins(0, 0, 0, 0)
        source_actions_layout.setSpacing(4)
        self.btn_import = QtWidgets.QPushButton("Import...")
        self.btn_save = semantic_button(QtWidgets.QPushButton("Save..."), "apply")
        self.btn_import.setIcon(
            self.style().standardIcon(QtWidgets.QStyle.StandardPixmap.SP_DialogOpenButton)
        )
        self.btn_save.setIcon(
            self.style().standardIcon(QtWidgets.QStyle.StandardPixmap.SP_DialogSaveButton)
        )
        source_actions_layout.addWidget(self.btn_import)
        source_actions_layout.addWidget(self.btn_save)
        source_form.addRow("Active Source", self.combo_source)
        source_form.addRow("Visible", self.check_visible)
        source_form.addRow("Opacity", self.slider_opacity)
        source_form.addRow(source_actions)
        source_form.addRow(self.provenance_toggle)
        source_form.addRow(self.text_provenance)
        layout.addWidget(source_group)

        labels_group = QtWidgets.QGroupBox("Labels")
        labels_layout = QtWidgets.QVBoxLayout(labels_group)
        self.table_labels = QtWidgets.QTableWidget(0, 4)
        self.table_labels.setHorizontalHeaderLabels(["Label", "Name", "Voxels", "Color"])
        header = self.table_labels.horizontalHeader()
        for column in (0, 2, 3):
            header.setSectionResizeMode(column, QtWidgets.QHeaderView.ResizeToContents)
        header.setSectionResizeMode(1, QtWidgets.QHeaderView.Stretch)
        self.table_labels.verticalHeader().setVisible(False)
        self.table_labels.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectRows)
        self.table_labels.setSelectionMode(QtWidgets.QAbstractItemView.SingleSelection)
        self.table_labels.setEditTriggers(
            QtWidgets.QAbstractItemView.DoubleClicked
            | QtWidgets.QAbstractItemView.EditKeyPressed
            | QtWidgets.QAbstractItemView.SelectedClicked
        )
        labels_layout.addWidget(self.table_labels)
        self.btn_add_label = QtWidgets.QPushButton("Add label…")
        labels_layout.addWidget(self.btn_add_label, alignment=QtCore.Qt.AlignRight)
        layout.addWidget(labels_group, 1)

        actions_group = QtWidgets.QGroupBox("Edit")
        actions_layout = QtWidgets.QVBoxLayout(actions_group)
        self.btn_external_editor = QtWidgets.QPushButton("Open in SpatioTemporal Labeler")
        self.btn_external_editor.setIcon(
            self.style().standardIcon(QtWidgets.QStyle.StandardPixmap.SP_FileDialogDetailedView)
        )
        self.btn_external_editor.setProperty("role", "primary")
        self.btn_external_editor.setToolTip(
            "Open PC-MRA and the active segmentation. Right-click to choose additional cached images."
        )
        actions_layout.addWidget(self.btn_external_editor)
        layout.addWidget(actions_group)

        cleanup_group = QtWidgets.QGroupBox("4D Connected Components")
        cleanup_form = QtWidgets.QFormLayout(cleanup_group)
        self.check_cleanup_4d = QtWidgets.QCheckBox("Enable cleanup")
        self.combo_cleanup_4d_mode = QtWidgets.QComboBox()
        self.combo_cleanup_4d_mode.addItem("Remove below volume", "absolute")
        self.combo_cleanup_4d_mode.addItem("Keep largest per label", "largest")
        self.spin_cleanup_4d_volume = QtWidgets.QDoubleSpinBox()
        self.spin_cleanup_4d_volume.setRange(0.0, 1e9)
        self.spin_cleanup_4d_volume.setDecimals(2)
        self.spin_cleanup_4d_volume.setSuffix(" mm^3")
        self.btn_apply_cleanup_4d = semantic_button(QtWidgets.QPushButton("Apply / Rebuild"), "apply")
        cleanup_form.addRow("Mode", self.combo_cleanup_4d_mode)
        cleanup_form.addRow("Minimum volume", self.spin_cleanup_4d_volume)
        cleanup_form.addRow("", self.check_cleanup_4d)
        cleanup_form.addRow("", self.btn_apply_cleanup_4d)
        layout.addWidget(cleanup_group)

        self.label_status = QtWidgets.QLabel("No active segmentation")
        self.label_status.setWordWrap(True)
        layout.addWidget(self.label_status)

    def set_provenance(self, text):
        self.text_provenance.setPlainText(text)
        self.provenance_toggle.setVisible(bool(text))
        if not text:
            self.provenance_toggle.setChecked(False)
        self._toggle_provenance(self.provenance_toggle.isChecked())

    def _toggle_provenance(self, expanded):
        self.provenance_toggle.setArrowType(QtCore.Qt.DownArrow if expanded else QtCore.Qt.RightArrow)
        self.text_provenance.setVisible(expanded and bool(self.text_provenance.toPlainText()))
