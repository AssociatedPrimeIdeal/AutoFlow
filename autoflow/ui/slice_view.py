from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from PySide6 import QtCore, QtGui, QtWidgets
import pyqtgraph as pg
from matplotlib import colormaps


pg.setConfigOption("imageAxisOrder", "row-major")


@dataclass(frozen=True)
class PlaneSpec:
    name: str
    title: str
    horizontal_axis: int
    vertical_axis: int
    fixed_axis: int
    horizontal_name: str
    vertical_name: str
    fixed_name: str
    horizontal_ends: tuple[str, str]
    vertical_ends: tuple[str, str]


PLANE_SPECS = {
    "axial": PlaneSpec(
        "axial", "Axial", 0, 1, 2, "LR", "AP", "FH", ("L", "R"), ("A", "P")
    ),
    "coronal": PlaneSpec(
        "coronal", "Coronal", 0, 2, 1, "LR", "FH", "AP", ("L", "R"), ("F", "H")
    ),
    "sagittal": PlaneSpec(
        "sagittal", "Sagittal", 1, 2, 0, "AP", "FH", "LR", ("A", "P"), ("F", "H")
    ),
}


def anatomical_direction_label(vector):
    """Approximate direction in the loaded LR/AP/FH frame, dominant first."""
    vector = np.asarray(vector, dtype=float).reshape(3)
    weights = np.abs(vector)
    if not np.all(np.isfinite(weights)) or np.max(weights) < 1e-12:
        return "?"
    positive, negative = ("R", "P", "H"), ("L", "A", "F")
    return "".join((positive[index] if vector[index] > 0 else negative[index])
                   for index in np.argsort(-weights, kind="stable")
                   if weights[index] >= .2*np.max(weights))


def plane_orientation_labels(horizontal, vertical, horizontal_name=None, vertical_name=None):
    """Anatomical edge labels; legacy local-axis names are not displayed."""
    def ends(vector):
        return tuple(anatomical_direction_label(sign*np.asarray(vector)) for sign in (-1, 1))
    return ends(horizontal), ends(vertical)


def anatomical_plane_title(horizontal, vertical):
    """Name the actual displayed axes without exposing local U/V/N notation."""
    def axis(vector):
        weights = np.abs(np.asarray(vector, dtype=float).reshape(3))
        if not np.all(np.isfinite(weights)) or np.max(weights) < 1e-12:
            return "?"
        names = ("LR", "AP", "HF")
        return "/".join(names[index] for index in np.argsort(-weights, kind="stable")
                        if weights[index] >= .2*np.max(weights))
    return f"{axis(horizontal)} × {axis(vertical)}"


@lru_cache(maxsize=16)
def make_colormap(name: str) -> pg.ColorMap:
    try:
        cmap = colormaps.get_cmap(str(name or "gray"))
    except ValueError:
        cmap = colormaps.get_cmap("gray")
    positions = np.linspace(0.0, 1.0, 256)
    colors = np.asarray(cmap(positions), dtype=float)
    return pg.ColorMap(positions, np.rint(colors * 255.0).astype(np.uint8))


def make_label_overlay(
    labels: np.ndarray | None,
    colors: dict[int, str],
    opacity: float,
) -> np.ndarray | None:
    if labels is None:
        return None
    data = np.asarray(labels)
    rgba = np.zeros((*data.shape, 4), dtype=np.uint8)
    alpha = int(round(255.0 * float(np.clip(opacity, 0.0, 1.0))))
    positive = data > 0
    if not np.any(positive):
        return rgba
    max_label = int(np.max(data[positive]))
    if max_label <= 65535:
        lut = np.zeros((max_label + 1, 4), dtype=np.uint8)
        lut[1:, :] = np.array([255, 107, 107, alpha], dtype=np.uint8)
        for raw_label, raw_color in colors.items():
            label = int(raw_label)
            if not (0 < label <= max_label):
                continue
            color = QtGui.QColor(str(raw_color))
            if not color.isValid():
                color = QtGui.QColor("#ff6b6b")
            lut[label] = (color.red(), color.green(), color.blue(), alpha)
        rgba[positive] = lut[np.asarray(data[positive], dtype=np.int64)]
        return rgba
    for value in np.unique(data[positive]):
        label = int(value)
        color = QtGui.QColor(colors.get(label, "#ff6b6b"))
        if not color.isValid():
            color = QtGui.QColor("#ff6b6b")
        rgba[data == label] = (color.red(), color.green(), color.blue(), alpha)
    return rgba


class SliceImageItem(pg.ImageItem):
    smooth = False

    def paint(self, painter, *args):
        painter.setRenderHint(QtGui.QPainter.SmoothPixmapTransform, bool(self.smooth))
        super().paint(painter, *args)


class ColoredStreamlineItem(pg.GraphicsObject):
    """One cached painter picture for many independently coloured segments."""

    def __init__(self):
        super().__init__()
        self._picture = QtGui.QPicture()
        self._bounds = QtCore.QRectF()
        self._data = np.empty((0, 2))
        self.segment_colors = np.empty((0, 4), dtype=np.uint8)

    def set_segments(self, data, colors, width):
        self.prepareGeometryChange()
        self._data = np.asarray(data, dtype=float).reshape(-1, 2)
        self.segment_colors = np.asarray(colors, dtype=np.uint8).reshape(-1, 4)
        self._picture = QtGui.QPicture()
        painter = QtGui.QPainter(self._picture)
        painter.setRenderHint(QtGui.QPainter.Antialiasing)
        segments = self._data.reshape(-1, 2, 2)
        for color in np.unique(self.segment_colors, axis=0):
            selected = np.all(self.segment_colors == color, axis=1)
            path = QtGui.QPainterPath()
            for first, second in segments[selected]:
                path.moveTo(float(first[0]), float(first[1]))
                path.lineTo(float(second[0]), float(second[1]))
            painter.setPen(pg.mkPen(QtGui.QColor(*map(int, color)), width=float(width), cosmetic=True))
            painter.drawPath(path)
        painter.end()
        if len(self._data):
            low, high = np.min(self._data, axis=0), np.max(self._data, axis=0)
            self._bounds = QtCore.QRectF(float(low[0] - 1), float(low[1] - 1),
                                        float(high[0] - low[0] + 2), float(high[1] - low[1] + 2))
        else:
            self._bounds = QtCore.QRectF()
        self.update()

    def getData(self):
        return self._data[:, 0], self._data[:, 1]

    def clear(self):
        if self._data.size:
            self.set_segments(np.empty((0, 2)), np.empty((0, 4)), 1.0)

    def boundingRect(self):
        return self._bounds

    def paint(self, painter, option, widget=None):
        painter.drawPicture(0, 0, self._picture)


class SliceViewBox(pg.ViewBox):
    planeTranslationStarted = QtCore.Signal(str)
    planeTranslationChanged = QtCore.Signal(str, float, float)
    planeTranslationFinished = QtCore.Signal(str)
    planeRotationStarted = QtCore.Signal(str)
    planeRotationChanged = QtCore.Signal(str, float)
    planeRotationFinished = QtCore.Signal(str)
    cursorRequested = QtCore.Signal(str, int, int)
    strokeStarted = QtCore.Signal(str, int, int, bool)
    strokeMoved = QtCore.Signal(str, int, int, bool)
    strokeFinished = QtCore.Signal(str)
    sliceStepRequested = QtCore.Signal(str, int)
    brushSizeStepRequested = QtCore.Signal(int)
    windowLevelDragged = QtCore.Signal(float, float)
    viewDoubleClicked = QtCore.Signal(str)
    contourEditRequested = QtCore.Signal()
    contourStrokeStarted = QtCore.Signal(str, float, float)
    contourStrokeMoved = QtCore.Signal(str, float, float)
    contourStrokeFinished = QtCore.Signal(str)
    contourPointClicked = QtCore.Signal(float, float, bool)
    contourAnchorDragged = QtCore.Signal(float, float, float, float, bool, bool)

    def __init__(self, plane: str):
        super().__init__(enableMenu=False)
        self.plane = str(plane)
        self.editable = False
        self.contour_editable = False
        self.contour_mode = 'freehand'
        self.plane_rotation_enabled = False
        self.plane_translation_enabled = False
        self._translating_plane = False
        self._rotating_plane = False
        self._rotation_angle = 0.0
        self._plane_drag_cancelled = False
        self.rotation_hit_test = lambda position: False
        self.spacing = (1.0, 1.0)
        self._image_shape = (0, 0)
        self._sample_origin = (0.0, 0.0)
        self.setAspectLocked(True)
        self.setMouseEnabled(x=False, y=False)

    def set_geometry(self, shape, spacing):
        self._image_shape = tuple(int(value) for value in shape[:2])
        self.spacing = tuple(
            float(value) if np.isfinite(value) and float(value) > 0.0 else 1.0
            for value in spacing[:2]
        )

    def _voxel_at(self, scene_position):
        if self._image_shape[0] <= 0 or self._image_shape[1] <= 0:
            return None
        point = self.mapSceneToView(scene_position)
        h = int(
            np.clip(
                np.rint((point.x() - self._sample_origin[0]) / self.spacing[0]),
                0,
                self._image_shape[0] - 1,
            )
        )
        v = int(
            np.clip(
                np.rint((point.y() - self._sample_origin[1]) / self.spacing[1]),
                0,
                self._image_shape[1] - 1,
            )
        )
        return h, v

    def contour_point(self, scene_position):
        point = self.mapSceneToView(scene_position)
        coords = (np.asarray([point.x(), point.y()]) - self._sample_origin) / self.spacing
        if np.all(coords >= -0.5) and np.all(coords < np.asarray(self._image_shape) - 0.5):
            return point
        return None

    def mouseClickEvent(self, event):
        if self.contour_editable and event.button() == QtCore.Qt.MouseButton.LeftButton:
            if self.contour_mode != "freehand":
                point = self.contour_point(event.scenePos())
                if point is not None:
                    self.contourPointClicked.emit(point.x(), point.y(), event.double())
                event.accept()
                return
            point = self.mapSceneToView(event.scenePos())
            self.contourStrokeStarted.emit(self.plane, float(point.x()), float(point.y()))
            self.contourStrokeFinished.emit(self.plane)
            event.accept()
            return
        point = self._voxel_at(event.scenePos())
        if point is None:
            event.ignore()
            return
        h, v = point
        modifiers = event.modifiers()
        if event.button() == QtCore.Qt.MouseButton.LeftButton:
            if self.editable and not (modifiers & QtCore.Qt.KeyboardModifier.ShiftModifier):
                self.strokeStarted.emit(self.plane, h, v, False)
                self.strokeFinished.emit(self.plane)
            else:
                self.cursorRequested.emit(self.plane, h, v)
            event.accept()
            return
        if event.button() == QtCore.Qt.MouseButton.RightButton and self.editable:
            self.strokeStarted.emit(self.plane, h, v, True)
            self.strokeFinished.emit(self.plane)
            event.accept()
            return
        if event.button() == QtCore.Qt.MouseButton.RightButton:
            point = self.mapSceneToView(event.scenePos())
            self.scaleBy((1.18, 1.18), center=point)
            event.accept()
            return
        event.ignore()

    def _rotation_hit(self, scene_position):
        return self.rotation_hit_test(scene_position)

    def plane_center_hit(self, scene_position):
        if not self.plane_translation_enabled:
            return False
        center = self.mapViewToScene(QtCore.QPointF(0, 0))
        radius = 9 if self.plane == "axial" else 16
        return np.hypot(scene_position.x() - center.x(), scene_position.y() - center.y()) <= radius

    def cancel_plane_gesture(self):
        self._plane_drag_cancelled = self._rotating_plane or self._translating_plane
        self._rotating_plane = self._translating_plane = False

    def mouseDragEvent(self, event, axis=None):
        if self._plane_drag_cancelled:
            if event.isStart():
                self._plane_drag_cancelled = False
            else:
                if event.isFinish():
                    self._plane_drag_cancelled = False
                event.accept()
                return
        if (self._translating_plane or (self.plane_translation_enabled
                and not self.editable and event.button() == QtCore.Qt.MouseButton.LeftButton
                and not event.modifiers())):
            if event.isStart() and self.plane_center_hit(event.buttonDownScenePos()):
                pressed = event.buttonDownScenePos()
                self._translation_origin = self.mapSceneToView(pressed)
                self._translating_plane = True
                self.planeTranslationStarted.emit(self.plane)
            if self._translating_plane:
                point = self.mapSceneToView(event.scenePos())-self._translation_origin
                self.planeTranslationChanged.emit(self.plane, float(point.x()), float(point.y()))
                if event.isFinish():
                    self._translating_plane = False
                    self.planeTranslationFinished.emit(self.plane)
                event.accept()
                return
        if (self._rotating_plane or (self.plane_rotation_enabled and not self.contour_editable and not self.editable
                and event.button() == QtCore.Qt.MouseButton.LeftButton and not event.modifiers())):
            if event.isStart() and self._rotation_hit(event.buttonDownScenePos()):
                point = self.mapSceneToView(event.buttonDownScenePos())
                self._rotation_previous = np.arctan2(point.y(), point.x())
                self._rotation_angle = 0.0
                self._rotating_plane = True
                self.planeRotationStarted.emit(self.plane)
            if self._rotating_plane:
                point = self.mapSceneToView(event.scenePos())
                # Keep the previous angle when the pointer crosses the pivot.
                if np.hypot(point.x(), point.y()) > 1e-6:
                    angle = np.arctan2(point.y(), point.x())
                    delta = angle-self._rotation_previous
                    self._rotation_angle += np.arctan2(np.sin(delta), np.cos(delta))
                    self._rotation_previous = angle
                    self.planeRotationChanged.emit(self.plane, float(self._rotation_angle))
                if event.isFinish():
                    self._rotating_plane = False
                    self.planeRotationFinished.emit(self.plane)
                event.accept()
                return
        if (
            self.contour_editable
            and event.button() == QtCore.Qt.MouseButton.LeftButton
            and not (event.modifiers() & QtCore.Qt.KeyboardModifier.ShiftModifier)
        ):
            if self.contour_mode != "freehand":
                if self.contour_mode == "spline":
                    start = self.mapSceneToView(event.buttonDownScenePos())
                    point = self.contour_point(event.scenePos())
                    if point is not None:
                        self.contourAnchorDragged.emit(start.x(), start.y(), point.x(), point.y(),
                                                       event.isStart(), event.isFinish())
                event.accept()
                return
            if event.isStart():
                start = self.mapSceneToView(event.buttonDownScenePos())
                self.contourStrokeStarted.emit(self.plane, float(start.x()), float(start.y()))
            point = self.mapSceneToView(event.scenePos())
            self.contourStrokeMoved.emit(self.plane, float(point.x()), float(point.y()))
            if event.isFinish():
                self.contourStrokeFinished.emit(self.plane)
            event.accept()
            return
        point = self._voxel_at(event.scenePos())
        if point is None:
            event.ignore()
            return
        h, v = point
        button = event.button()
        modifiers = event.modifiers()

        if button == QtCore.Qt.MouseButton.MiddleButton:
            delta = event.pos() - event.lastPos()
            self.windowLevelDragged.emit(float(delta.x()), float(delta.y()))
            event.accept()
            return

        if button == QtCore.Qt.MouseButton.LeftButton and (
            modifiers & QtCore.Qt.KeyboardModifier.ShiftModifier
        ):
            if not event.isStart():
                current = self.mapSceneToView(event.scenePos())
                previous = self.mapSceneToView(event.lastScenePos())
                delta = current - previous
                self.translateBy(x=-float(delta.x()), y=-float(delta.y()))
            event.accept()
            return

        temporary_erase = button == QtCore.Qt.MouseButton.RightButton
        if self.editable and button in (
            QtCore.Qt.MouseButton.LeftButton,
            QtCore.Qt.MouseButton.RightButton,
        ):
            if event.isStart():
                self.strokeStarted.emit(self.plane, h, v, temporary_erase)
            elif not event.isFinish():
                self.strokeMoved.emit(self.plane, h, v, temporary_erase)
            if event.isFinish():
                self.strokeFinished.emit(self.plane)
            event.accept()
            return

        if button == QtCore.Qt.MouseButton.RightButton:
            if not event.isStart():
                current = self.mapSceneToView(event.scenePos())
                previous = self.mapSceneToView(event.lastScenePos())
                delta_y = float(current.y() - previous.y())
                factor = float(np.exp(np.clip(delta_y * 0.012, -0.12, 0.12)))
                self.scaleBy((factor, factor), center=current)
            event.accept()
            return

        if button == QtCore.Qt.MouseButton.LeftButton:
            self.cursorRequested.emit(self.plane, h, v)
            event.accept()
            return
        event.ignore()

    def wheelEvent(self, event, axis=None):
        delta = 1 if event.delta() > 0 else -1
        modifiers = event.modifiers()
        if modifiers & QtCore.Qt.KeyboardModifier.ControlModifier:
            factor = 0.85 if delta > 0 else 1.0 / 0.85
            point = self.mapSceneToView(event.scenePos())
            self.scaleBy((factor, factor), center=point)
            event.accept()
            return
        if self.editable and modifiers & QtCore.Qt.KeyboardModifier.ShiftModifier:
            self.brushSizeStepRequested.emit(delta)
            event.accept()
            return
        self.sliceStepRequested.emit(self.plane, delta)
        event.accept()

    def mouseDoubleClickEvent(self, event):
        if (self.contour_editable and self.contour_mode != "freehand"
                and event.button() == QtCore.Qt.MouseButton.LeftButton):
            point = self.contour_point(event.scenePos())
            if point is not None:
                self.contourPointClicked.emit(point.x(), point.y(), True)
            event.accept()
            return
        self.viewDoubleClicked.emit(self.plane)
        event.accept()


class SliceView(QtWidgets.QFrame):
    contourPointHovered = QtCore.Signal(float, float)
    contourAnchorUndoRequested = QtCore.Signal()
    cursorRequested = QtCore.Signal(str, int, int)
    hoverMoved = QtCore.Signal(str, int, int)
    strokeStarted = QtCore.Signal(str, int, int, bool)
    strokeMoved = QtCore.Signal(str, int, int, bool)
    strokeFinished = QtCore.Signal(str)
    sliceStepRequested = QtCore.Signal(str, int)
    brushSizeStepRequested = QtCore.Signal(int)
    windowLevelDragged = QtCore.Signal(float, float)
    viewDoubleClicked = QtCore.Signal(str)
    contourStrokeStarted = QtCore.Signal(str, float, float)
    contourStrokeMoved = QtCore.Signal(str, float, float)
    contourStrokeFinished = QtCore.Signal(str)
    contourPointClicked = QtCore.Signal(float, float, bool)
    contourAnchorDragged = QtCore.Signal(float, float, float, float, bool, bool)

    def __init__(self, plane: str, parent=None):
        super().__init__(parent)
        self.spec = PLANE_SPECS[str(plane)]
        self._spacing = (1.0, 1.0)
        self._shape = (0, 0)
        self._extent = None
        self._view_center = None
        self._default_view_fraction = 0.92
        self._hover_voxel = None
        self._brush_diameter_mm = 6.0
        self._brush_color = QtGui.QColor("#39d5c5")
        self._brush_visible = False
        self._build_ui()

    def _build_ui(self):
        self.setObjectName("sliceView")
        self.setFrameShape(QtWidgets.QFrame.Shape.StyledPanel)
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)

        header = QtWidgets.QWidget()
        header.setObjectName("sliceHeader")
        header_layout = QtWidgets.QHBoxLayout(header)
        header_layout.setContentsMargins(7, 3, 7, 3)
        self.title_label = QtWidgets.QLabel()
        self.title_label.setObjectName("sliceTitle")
        self.position_label = QtWidgets.QLabel()
        self.position_label.setObjectName("slicePosition")
        from .plane_slice_controls import SLICE_LINK_COLORS
        self.plane_link_badge = QtWidgets.QLabel()
        self.plane_link_badge.setFixedSize(6, 12)
        self.plane_link_badge.setStyleSheet(f"background: {SLICE_LINK_COLORS[self.spec.name]}; border-radius: 3px;")
        self.plane_link_badge.hide()
        header_layout.addWidget(self.plane_link_badge)
        header_layout.addWidget(self.title_label)
        header_layout.addStretch(1)
        header_layout.addWidget(self.position_label)
        layout.addWidget(header)

        self.view_box = SliceViewBox(self.spec.name)
        self.plot = pg.PlotWidget(viewBox=self.view_box, background="#050809")
        self.plot.installEventFilter(self)
        self.plot.viewport().installEventFilter(self)
        self.plot.setMenuEnabled(False)
        self.plot.hideAxis("left")
        self.plot.hideAxis("bottom")
        self.plot.setMouseTracking(True)
        layout.addWidget(self.plot, 1)

        self.image_item = SliceImageItem(axisOrder="row-major")
        self.noise_overlay_item = pg.ImageItem(axisOrder="row-major")
        self.overlay_item = pg.ImageItem(axisOrder="row-major")
        self.image_item.setZValue(0)
        self.noise_overlay_item.setZValue(11)
        self.overlay_item.setZValue(10)
        self.view_box.addItem(self.image_item)
        self.view_box.addItem(self.noise_overlay_item)
        self.view_box.addItem(self.overlay_item)
        self.streamline_items = {}
        self._streamline_geometry = {}
        self._streamline_style = {}
        for name, color in (("planar", "#00e5ff"), ("projection", "#ffb347")):
            line = ColoredStreamlineItem()
            arrows = ColoredStreamlineItem()
            for item in (line, arrows):
                item.setZValue(20 if name == "planar" else 21)
                item.setAcceptedMouseButtons(QtCore.Qt.MouseButton.NoButton)
                item.hide()
                self.view_box.addItem(item)
            self.streamline_items[name] = (line, arrows)
        self.segmentation_boundaries = []
        self.contour_items = []
        self.draft_stroke_item = pg.PlotCurveItem(pen=pg.mkPen("#ffdf67", width=2.5), antialias=True)
        self._pending_contour_press = None
        self._forward_contour_release = False
        self._drawing_contour = False
        self.draft_stroke_item.setZValue(45)
        self.draft_stroke_item.hide()
        self.view_box.addItem(self.draft_stroke_item, ignoreBounds=True)
        self.contour_anchor_item = pg.ScatterPlotItem(size=7, pen=pg.mkPen("#121820"), brush=pg.mkBrush("#ffd43b"))
        self.contour_anchor_item.mouseClickEvent = lambda event: event.ignore()
        self.contour_anchor_item.setAcceptedMouseButtons(QtCore.Qt.MouseButton.NoButton)
        self.contour_anchor_item.setZValue(46)
        self.contour_anchor_item.hide()
        self.view_box.addItem(self.contour_anchor_item, ignoreBounds=True)

        self.vertical_line = pg.InfiniteLine(angle=90, movable=False, pen=pg.mkPen("#ff5f5f", width=1.0))
        self.horizontal_line = pg.InfiniteLine(angle=0, movable=False, pen=pg.mkPen("#58d178", width=1.0))
        self.vertical_line.setZValue(30)
        self.horizontal_line.setZValue(30)
        self.view_box.addItem(self.vertical_line)
        self.view_box.addItem(self.horizontal_line)
        self.plane_line = pg.PlotCurveItem(pen=pg.mkPen("#ffd43b", width=1.5, style=QtCore.Qt.PenStyle.DashLine))
        self.plane_line.setZValue(35)
        self.plane_line.hide()
        self.view_box.addItem(self.plane_line)
        self.plane_center_item = pg.ScatterPlotItem([0], [0], symbol="o", size=14,
            pen=pg.mkPen("#e0ffff", width=1.5), brush=pg.mkBrush(0, 210, 225, 210))
        self.plane_center_item.setZValue(48)
        self.plane_center_item.setAcceptedMouseButtons(QtCore.Qt.MouseButton.NoButton)
        self.plane_center_item.hide()
        self.view_box.addItem(self.plane_center_item, ignoreBounds=True)
        from .plane_slice_controls import PlaneSliceControls
        self.plane_controls = PlaneSliceControls(self)

        self.brush_item = QtWidgets.QGraphicsEllipseItem()
        self.brush_item.setAcceptedMouseButtons(QtCore.Qt.MouseButton.NoButton)
        self.brush_item.setZValue(50)
        self.brush_item.hide()
        self.view_box.addItem(self.brush_item)

        self.orientation_items = {
            "h0": pg.TextItem(anchor=(0.0, 0.5), color="#d8dbe0", fill=(11, 12, 14, 180)),
            "h1": pg.TextItem(anchor=(1.0, 0.5), color="#d8dbe0", fill=(11, 12, 14, 180)),
            "v0": pg.TextItem(anchor=(0.5, 1.0), color="#d8dbe0", fill=(11, 12, 14, 180)),
            "v1": pg.TextItem(anchor=(0.5, 0.0), color="#d8dbe0", fill=(11, 12, 14, 180)),
        }
        orientation_font = QtGui.QFont(self.font())
        orientation_font.setPointSizeF(9.)
        orientation_font.setBold(False)
        for item in self.orientation_items.values():
            item.setZValue(70)
            item.setFont(orientation_font)
            item.setAcceptedMouseButtons(QtCore.Qt.MouseButton.NoButton)
            self.view_box.addItem(item, ignoreBounds=True)
        self.orientation_items["h0"].setText(self.spec.horizontal_ends[0])
        self.orientation_items["h1"].setText(self.spec.horizontal_ends[1])
        self.orientation_items["v0"].setText(self.spec.vertical_ends[0])
        self.orientation_items["v1"].setText(self.spec.vertical_ends[1])

        self.view_box.cursorRequested.connect(self.cursorRequested)
        self.view_box.strokeStarted.connect(self.strokeStarted)
        self.view_box.strokeMoved.connect(self.strokeMoved)
        self.view_box.strokeFinished.connect(self.strokeFinished)
        self.view_box.sliceStepRequested.connect(self.sliceStepRequested)
        self.view_box.brushSizeStepRequested.connect(self.brushSizeStepRequested)
        self.view_box.windowLevelDragged.connect(self.windowLevelDragged)
        self.view_box.viewDoubleClicked.connect(self.viewDoubleClicked)
        self.view_box.contourStrokeStarted.connect(self.contourStrokeStarted)
        self.view_box.contourStrokeMoved.connect(self.contourStrokeMoved)
        self.view_box.contourStrokeFinished.connect(self.contourStrokeFinished)
        self.view_box.contourPointClicked.connect(self.contourPointClicked)
        self.view_box.contourAnchorDragged.connect(self.contourAnchorDragged)
        self.plot.scene().sigMouseMoved.connect(self._scene_mouse_moved)
        self.view_box.sigRangeChanged.connect(self._update_orientation_positions)
        self.view_box.sigResized.connect(self._update_orientation_positions)

    def set_editable(self, enabled: bool):
        self.view_box.editable = bool(enabled)
        if not enabled:
            self.brush_item.hide()

    def set_brush(self, diameter_mm: float, color: str, visible: bool = True):
        self._brush_diameter_mm = max(float(diameter_mm), 0.1)
        parsed = QtGui.QColor(str(color))
        self._brush_color = parsed if parsed.isValid() else QtGui.QColor("#39d5c5")
        self._brush_visible = bool(visible)
        self._update_brush_item()

    def set_plane_translation(self, enabled):
        enabled = bool(enabled)
        previously_enabled = self.view_box.plane_translation_enabled
        # A completed drag reslices about the new plane center (view origin).
        # Reset every guide even when editing remains enabled between gestures.
        if enabled and not self.view_box._translating_plane:
            self.set_plane_drag_center(0, 0)
        if enabled == previously_enabled:
            return
        self.view_box.plane_translation_enabled = bool(enabled)
        self.plane_link_badge.setVisible(bool(enabled))
        if not enabled:
            self.plane_controls.set_reference_guides([])
        self.plane_center_item.setVisible(bool(enabled))
        if not enabled:
            self.view_box._translating_plane = False
        if enabled or previously_enabled:
            self.set_plane_drag_center(0, 0)

    def set_plane_drag_center(self, horizontal, vertical):
        self.plane_center_item.setData([horizontal], [vertical])
        self.vertical_line.setPos(horizontal)
        self.horizontal_line.setPos(vertical)
        self.plane_controls.set_center(horizontal, vertical)

    def set_plane_rotation(self, enabled, angle=0.0):
        self.view_box.plane_rotation_enabled = bool(enabled)
        self.plane_controls.set_geometry(enabled, angle)
        if enabled:
            self.vertical_line.hide()
            self.horizontal_line.hide()
        else:
            self.view_box._rotating_plane = False
        if self.view_box.plane_translation_enabled:
            hint = "Drag the cyan center to move. "
            if enabled:
                hint += "Drag the mint line or its direction markers to rotate. "
            self.plot.setToolTip(hint + "Shift+drag pans; right-drag zooms.")
        else:
            self.plot.setToolTip("")

    def set_plane_intersection(self, endpoints):
        if endpoints is None:
            self.plane_line.hide()
            return
        points = np.asarray(endpoints, dtype=float).reshape(-1, 2)
        if len(points) < 2:
            self.plane_line.hide()
            return
        self.plane_line.setData(points[:, 0], points[:, 1])
        self.plane_line.show()

    def set_streamlines(self, name, curves, opacity=0.85, *, values=None, style=None, clim=(0.0, 100.0)):
        """Update persistent line/arrow items without changing image geometry."""
        line, arrows = self.streamline_items[name]
        if curves is None or not len(curves):
            line.clear()
            arrows.clear()
            line.hide()
            arrows.hide()
            self._streamline_geometry.pop(name, None)
            self._streamline_style.pop(name, None)
            return
        style = dict(style or {})
        style_key = (tuple(sorted(style.items())), tuple(clim), id(values))
        if self._streamline_geometry.get(name) is not curves or self._streamline_style.get(name) != style_key:
            segments, heads, segment_values, head_values = [], [], [], []
            size = float(style.get("arrow_size", min(1.5, max(0.25, float(min(self._spacing))))))
            interval = max(float(style.get("arrow_spacing", 8.0 * size)), 1e-3)
            for curve_index, raw in enumerate(curves):
                points = np.asarray(raw, dtype=float).reshape(-1, 2)
                if len(points) < 2:
                    continue
                lengths = np.linalg.norm(np.diff(points, axis=0), axis=1)
                total = float(np.sum(lengths))
                if total < float(style.get("min_length", 0.0)):
                    continue
                speed = np.asarray(values[curve_index], dtype=float) if values is not None else np.zeros(len(points))
                segments.append(np.stack((points[:-1], points[1:]), axis=1).reshape(-1, 2))
                segment_values.extend(0.5 * (speed[:-1] + speed[1:]))
                if total < 2.0 * size or not style.get("arrows", True):
                    continue
                cumulative = np.cumsum(lengths)
                for distance in np.arange(min(total / 2.0, interval / 2.0), total, interval):
                    index = min(int(np.searchsorted(cumulative, distance)), len(lengths) - 1)
                    if lengths[index] <= 1e-10:
                        continue
                    unit = (points[index + 1] - points[index]) / lengths[index]
                    previous = cumulative[index - 1] if index else 0.0
                    tip = points[index] + (distance - previous) * unit
                    side = np.array([-unit[1], unit[0]])
                    tail = tip - size * unit
                    heads.extend((tip, tail + 0.5 * size * side, tip, tail - 0.5 * size * side))
                    arrow_speed = speed[index] + (distance - previous) / lengths[index] * (speed[index + 1] - speed[index])
                    head_values.extend((arrow_speed, arrow_speed))
            data = np.vstack(segments) if segments else np.empty((0, 2))
            arrow_data = np.asarray(heads).reshape(-1, 2)
            def colors(speeds):
                if style.get("color_mode", "fixed") == "fixed":
                    color = QtGui.QColor(style.get("color", "#00e5ff" if name == "planar" else "#ffb347"))
                    return np.tile(color.getRgb(), (len(speeds), 1))
                fractions = (np.asarray(speeds) - clim[0]) / max(clim[1] - clim[0], 1e-8)
                bins = np.rint(np.clip(np.nan_to_num(fractions), 0, 1) * 31).astype(int)
                lut = np.rint(colormaps.get_cmap(style.get("cmap", "turbo"))(np.linspace(0, 1, 32)) * 255).astype(np.uint8)
                result = lut[bins].copy()
                result[~np.isfinite(np.asarray(speeds)), 3] = 0
                return result
            line.set_segments(data, colors(segment_values), style.get("line_width", 1.5))
            arrows.set_segments(arrow_data, colors(head_values), style.get("line_width", 1.5))
            self._streamline_geometry[name] = curves
            self._streamline_style[name] = style_key
        for item in (line, arrows):
            item.setOpacity(float(opacity))
            item.show()
        arrows.setVisible(bool(style.get("arrows", True)))

    def set_segmentation_boundaries(self, labels, colors, width=1.5, opacity=0.35):
        from skimage.measure import find_contours
        key = None if labels is None else (
            labels.shape, labels.dtype.str, labels.tobytes(),
            tuple(self._spacing), tuple(self._sample_origin))
        if getattr(self, "_segmentation_boundary_key", object()) != key:
            for item in self.segmentation_boundaries:
                self.view_box.removeItem(item)
            self.segmentation_boundaries.clear()
            self._segmentation_boundary_labels = []
            if labels is not None:
                for value in np.unique(labels):
                    if value <= 0:
                        continue
                    for contour in find_contours(np.pad(labels == value, 1), 0.5):
                        points = (contour - 1) * self._spacing + self._sample_origin
                        item = pg.PlotCurveItem(points[:, 0], points[:, 1])
                        item.setZValue(12)
                        self.view_box.addItem(item)
                        self.segmentation_boundaries.append(item)
                        self._segmentation_boundary_labels.append(int(value))
            self._segmentation_boundary_key = key
        for item, value in zip(self.segmentation_boundaries, self._segmentation_boundary_labels):
            item.setPen(pg.mkPen(colors[value], width=width))
            item.setOpacity(float(opacity))

    def set_contours(self, contours):
        if contours is getattr(self, "_shown_contours", None) and contours is not None:
            return
        self.clear_contours()
        self._shown_contours = contours
        for points, color, width, dashed in contours or []:
            points = np.asarray(points, dtype=float).reshape(-1, 2)
            if len(points) < 2:
                continue
            style = QtCore.Qt.PenStyle.DashLine if dashed else QtCore.Qt.PenStyle.SolidLine
            item = pg.PlotCurveItem(
                points[:, 0],
                points[:, 1],
                pen=pg.mkPen(str(color), width=float(width), style=style), antialias=True,
            )
            item.setZValue(36)
            item._contour_role = "manual" if str(color).lower() == "#ffd43b" else "roi"
            self.view_box.addItem(item)
            self.contour_items.append(item)

    def eventFilter(self, watched, event):
        box = self.view_box
        if watched is self.plot.viewport() and box.plane == "axial":
            kind = event.type()
            if kind == QtCore.QEvent.MouseButtonPress:
                self._pending_contour_press = None
                if (event.button() == QtCore.Qt.LeftButton and not event.modifiers()
                        and not box.editable and not box.contour_editable and not box.plane_translation_enabled):
                    screen = event.position().toPoint()
                    point = box.contour_point(self.plot.mapToScene(screen))
                    if point is not None:
                        self._pending_contour_press = screen, point
            elif kind == QtCore.QEvent.MouseMove and self._pending_contour_press is not None:
                start, point = self._pending_contour_press
                distance = (event.position().toPoint() - start).manhattanLength()
                if event.buttons() & QtCore.Qt.LeftButton and distance >= QtWidgets.QApplication.startDragDistance():
                    self._pending_contour_press = None
                    box.contourEditRequested.emit()
                    if box.contour_editable:
                        self._drawing_contour = self._forward_contour_release = True
                        box.contourStrokeStarted.emit(box.plane, point.x(), point.y())
            elif kind == QtCore.QEvent.MouseButtonRelease:
                self._pending_contour_press = None
        if (watched is self.plot.viewport() and box.contour_editable and box.contour_mode == "freehand"
                and event.type() in (QtCore.QEvent.MouseButtonPress, QtCore.QEvent.MouseMove,
                                     QtCore.QEvent.MouseButtonRelease)):
            kind = event.type()
            scene_pos = self.plot.mapToScene(event.position().toPoint())
            point = box.contour_point(scene_pos)
            if kind == QtCore.QEvent.MouseButtonPress and event.button() == QtCore.Qt.LeftButton and not event.modifiers() and point is not None:
                if box.plane_center_hit(scene_pos):
                    return False  # Forward the press to the ViewBox drag handler.
                self._drawing_contour = True
                box.contourStrokeStarted.emit(box.plane, point.x(), point.y())
                return True
            if self._drawing_contour:
                if point is not None:
                    box.contourStrokeMoved.emit(box.plane, point.x(), point.y())
                if kind == QtCore.QEvent.MouseButtonRelease and event.button() == QtCore.Qt.LeftButton:
                    self._drawing_contour = False
                    box.contourStrokeFinished.emit(box.plane)
                    if self._forward_contour_release:
                        self._forward_contour_release = False
                        return False
                return True
        if (event.type() in (QtCore.QEvent.Type.ShortcutOverride, QtCore.QEvent.Type.KeyPress)
                and self.view_box.contour_editable and self.view_box.contour_mode != "freehand"
                and event.key() == QtCore.Qt.Key.Key_Backspace):
            if event.type() == QtCore.QEvent.Type.KeyPress:
                self.contourAnchorUndoRequested.emit()
            event.accept()
            return True
        return super().eventFilter(watched, event)

    def set_contour_editing(self, enabled, mode="freehand"):
        self.view_box.contour_editable = bool(enabled)
        self.view_box.contour_mode = mode
        self._drawing_contour = False
        if enabled:
            self.plot.viewport().setCursor(QtCore.Qt.CrossCursor)
        else:
            self.plot.viewport().unsetCursor()
        if not enabled:
            self.clear_contour_draft()

    def contour_image(self):
        image = self.image_item.image
        if image is None or image.ndim != 2 or min(image.shape) < 2:
            return None
        return image.T, self._sample_origin, self._spacing

    def set_contour_anchors(self, anchors):
        points = np.asarray(anchors, dtype=float).reshape(-1, 2)
        self.contour_anchor_item.setData(points[:, 0], points[:, 1])
        self.contour_anchor_item.setVisible(bool(len(points)))

    def set_contour_draft(self, stroke):
        stroke = np.asarray(stroke, dtype=float).reshape(-1, 2)
        if self.view_box.contour_mode == "freehand":
            self.set_contour_anchors(stroke[-1:])
        if len(stroke) >= 2:
            self.draft_stroke_item.setData(stroke[:, 0], stroke[:, 1])
            self.draft_stroke_item.show()
        else:
            self.draft_stroke_item.hide()

    def clear_contour_draft(self):
        self.draft_stroke_item.clear()
        self.draft_stroke_item.hide()
        self.contour_anchor_item.hide()

    def clear_contours(self):
        self._shown_contours = None
        for item in self.contour_items:
            self.view_box.removeItem(item)
        self.contour_items.clear()

    def set_default_view_fraction(self, fraction: float):
        self._default_view_fraction = float(np.clip(fraction, 0.1, 1.0))

    def set_orientation_labels(self, horizontal_ends=None, vertical_ends=None):
        horizontal_ends = horizontal_ends or self.spec.horizontal_ends
        vertical_ends = vertical_ends or self.spec.vertical_ends
        state = tuple(map(str, (*horizontal_ends, *vertical_ends)))
        if getattr(self, "_orientation_label_state", None) == state:
            return
        self._orientation_label_state = state
        self.orientation_items["h0"].setText(str(horizontal_ends[0]))
        self.orientation_items["h1"].setText(str(horizontal_ends[1]))
        self.orientation_items["v0"].setText(str(vertical_ends[0]))
        self.orientation_items["v1"].setText(str(vertical_ends[1]))
        self._update_orientation_positions()

    def _update_orientation_positions(self, *_args):
        """Keep the compass visible through zoom, pan, aspect and size changes."""
        rect = self.view_box.sceneBoundingRect()
        if rect.width() <= 1 or rect.height() <= 1:
            return
        (x0, x1), (y0, y1) = self.view_box.viewRange()
        center = rect.center()
        points = {"h0": (x0, (y0+y1)/2), "h1": (x1, (y0+y1)/2),
                  "v0": ((x0+x1)/2, y0), "v1": ((x0+x1)/2, y1)}
        margin = 8.
        for key, point in points.items():
            scene = self.view_box.mapViewToScene(QtCore.QPointF(*point))
            if key.startswith("h"):
                left = scene.x() < center.x()
                scene = QtCore.QPointF(rect.left()+margin if left else rect.right()-margin, center.y())
                anchor = (0., .5) if left else (1., .5)
            else:
                top = scene.y() < center.y()
                scene = QtCore.QPointF(center.x(), rect.top()+margin if top else rect.bottom()-margin)
                anchor = (.5, 0.) if top else (.5, 1.)
            item = self.orientation_items[key]
            item.setAnchor(anchor)
            item.setPos(self.view_box.mapSceneToView(scene))

    def reset_view(self, zoom=None):
        if self._shape[0] <= 0 or self._shape[1] <= 0:
            return
        if self._extent is None:
            x0 = -0.5 * self._spacing[0]
            x1 = (self._shape[0] - 0.5) * self._spacing[0]
            y0 = -0.5 * self._spacing[1]
            y1 = (self._shape[1] - 0.5) * self._spacing[1]
        else:
            x0, x1, y0, y1 = self._extent
        if zoom is None:
            zoom = self._default_view_fraction
        zoom = max(float(zoom), 1e-3)
        if self._view_center is None:
            x_center = 0.5 * (x0 + x1)
            y_center = 0.5 * (y0 + y1)
        else:
            x_center, y_center = self._view_center
        x_half = 0.5 * (x1 - x0) * zoom
        y_half = 0.5 * (y1 - y0) * zoom
        self.view_box.setRange(
            xRange=(x_center - x_half, x_center + x_half),
            yRange=(y_center - y_half, y_center + y_half),
            padding=0.0,
        )

    def _scene_mouse_moved(self, scene_position):
        if not self.plot.sceneBoundingRect().contains(scene_position):
            self._brush_visible = False
            self.brush_item.hide()
            return
        voxel = self.view_box._voxel_at(scene_position)
        if voxel is None:
            return
        self._hover_voxel = voxel
        self.hoverMoved.emit(self.spec.name, voxel[0], voxel[1])
        if self.view_box.contour_editable and self.view_box.contour_mode == "livewire":
            point = self.view_box.contour_point(scene_position)
            if point is not None:
                self.contourPointHovered.emit(point.x(), point.y())
        if self.view_box.editable:
            self._brush_visible = True
            self._update_brush_item()

    def _update_brush_item(self):
        if not self._brush_visible or self._hover_voxel is None or not self.view_box.editable:
            self.brush_item.hide()
            return
        h, v = self._hover_voxel
        center_x = self.view_box._sample_origin[0] + h * self._spacing[0]
        center_y = self.view_box._sample_origin[1] + v * self._spacing[1]
        radius = self._brush_diameter_mm / 2.0
        self.brush_item.setRect(center_x - radius, center_y - radius, 2.0 * radius, 2.0 * radius)
        color = self._brush_color
        self.brush_item.setPen(pg.mkPen(color, width=1.5))
        fill = QtGui.QColor(color)
        fill.setAlpha(35)
        self.brush_item.setBrush(QtGui.QBrush(fill))
        self.brush_item.show()

    def set_colormap(self, colormap):
        if getattr(self, "_image_colormap", None) is not colormap:
            self.image_item.setLookupTable(colormap.getLookupTable(nPts=256, alpha=True))
            self._image_colormap = colormap

    def set_slice(
        self,
        image: np.ndarray,
        overlay: np.ndarray | None,
        spacing,
        cursor,
        fixed_index: int,
        colormap: pg.ColorMap,
        levels,
        extent=None,
        view_center=None,
        noise_overlay=None,
    ):
        data = np.asarray(image)
        self._shape = tuple(int(value) for value in data.shape[:2])
        self._spacing = tuple(
            float(value) if np.isfinite(value) and float(value) > 0.0 else 1.0
            for value in spacing[:2]
        )
        if extent is None:
            normalized_extent = (
                -0.5 * self._spacing[0],
                (self._shape[0] - 0.5) * self._spacing[0],
                -0.5 * self._spacing[1],
                (self._shape[1] - 0.5) * self._spacing[1],
            )
        else:
            values = tuple(float(value) for value in extent)
            if len(values) != 4 or not all(np.isfinite(value) for value in values):
                raise ValueError("slice extent must be (x0, x1, y0, y1)")
            normalized_extent = values
        geometry_changed = (
            self.view_box._image_shape,
            self.view_box.spacing,
            self._extent,
            self._view_center,
        ) != (self._shape, self._spacing, normalized_extent, view_center)
        self.view_box.set_geometry(self._shape, self._spacing)
        self._extent = normalized_extent
        self._view_center = None if view_center is None else tuple(float(value) for value in view_center[:2])
        self._sample_origin = (
            normalized_extent[0] + 0.5 * self._spacing[0],
            normalized_extent[2] + 0.5 * self._spacing[1],
        )
        self.view_box._sample_origin = self._sample_origin
        rect = QtCore.QRectF(
            normalized_extent[0],
            normalized_extent[2],
            normalized_extent[1] - normalized_extent[0],
            normalized_extent[3] - normalized_extent[2],
        )
        self.image_item.setImage(data.T, autoLevels=False, levels=levels)
        self.set_colormap(colormap)
        self.image_item.setRect(rect)
        self.set_overlay(overlay, rect=rect)
        self.set_noise_overlay(noise_overlay, rect=rect)

        self.set_title(f"{self.spec.title}  {self.spec.horizontal_name} x {self.spec.vertical_name}")
        self.update_cursor(cursor, fixed_index)
        self._update_orientation_positions()
        self._update_brush_item()
        if geometry_changed:
            self.reset_view()

    def set_overlay(self, overlay: np.ndarray | None, rect=None):
        if overlay is None:
            if self.overlay_item.image is not None:
                self.overlay_item.clear()
            self.overlay_item.hide()
            return
        if rect is None:
            if self._extent is not None:
                rect = QtCore.QRectF(
                    self._extent[0], self._extent[2],
                    self._extent[1] - self._extent[0],
                    self._extent[3] - self._extent[2],
                )
            else:
                rect = QtCore.QRectF(
                    -0.5 * self._spacing[0],
                    -0.5 * self._spacing[1],
                    self._shape[0] * self._spacing[0],
                    self._shape[1] * self._spacing[1],
                )
        rgba = np.asarray(overlay, dtype=np.uint8)
        self.overlay_item.setImage(np.transpose(rgba, (1, 0, 2)), autoLevels=False)
        self.overlay_item.setOpacity(float(np.max(rgba[..., 3])) / 255.0)
        self.overlay_item.setRect(rect)
        self.overlay_item.show()

    def set_noise_overlay(self, overlay: np.ndarray | None, rect=None):
        if overlay is None:
            if self.noise_overlay_item.image is not None:
                self.noise_overlay_item.clear()
            self.noise_overlay_item.hide()
            return
        if rect is None:
            if self._extent is not None:
                rect = QtCore.QRectF(
                    self._extent[0], self._extent[2],
                    self._extent[1] - self._extent[0],
                    self._extent[3] - self._extent[2],
                )
            else:
                rect = QtCore.QRectF(
                    -0.5 * self._spacing[0],
                    -0.5 * self._spacing[1],
                    self._shape[0] * self._spacing[0],
                    self._shape[1] * self._spacing[1],
                )
        rgba = np.asarray(overlay, dtype=np.uint8)
        self.noise_overlay_item.setImage(np.transpose(rgba, (1, 0, 2)), autoLevels=False)
        geometry = (rect.x(), rect.y(), rect.width(), rect.height(), tuple(rgba.shape[:2]))
        if getattr(self, "_noise_overlay_geometry", None) != geometry:
            self.noise_overlay_item.setRect(rect)
            self._noise_overlay_geometry = geometry
        self.noise_overlay_item.show()

    def update_image(
        self,
        image: np.ndarray,
        overlay: np.ndarray | None,
        cursor,
        fixed_index: int,
        levels,
        noise_overlay=None,
    ):
        """Replace pixels during playback without rebuilding static presentation."""
        self.image_item.setImage(np.asarray(image).T, autoLevels=False, levels=levels)
        if overlay is None:
            if self.overlay_item.image is not None:
                self.overlay_item.clear()
            self.overlay_item.hide()
        else:
            rgba = np.asarray(overlay, dtype=np.uint8)
            self.overlay_item.setImage(np.transpose(rgba, (1, 0, 2)), autoLevels=False)
            self.overlay_item.setOpacity(float(np.max(rgba[..., 3])) / 255.0)
            self.overlay_item.show()
        self.set_noise_overlay(noise_overlay)
        self.update_cursor(cursor, fixed_index)

    def update_cursor(self, cursor, fixed_index: int, levels=None):
        h, v = float(cursor[0]), float(cursor[1])
        self.vertical_line.setPos(self._sample_origin[0] + h * self._spacing[0])
        self.horizontal_line.setPos(self._sample_origin[1] + v * self._spacing[1])
        position = f"{self.spec.fixed_name} {int(fixed_index) + 1}"
        if self.position_label.text() != position:
            self.position_label.setText(position)
        if levels is not None and (self.image_item.levels is None
                or tuple(self.image_item.levels) != tuple(levels)):
            self.image_item.setLevels(levels)

    def set_title(self, title, position=None):
        if self.title_label.text() != str(title):
            self.title_label.setText(str(title))
        if position is not None and self.position_label.text() != str(position):
            self.position_label.setText(str(position))

    def clear(self):
        self.image_item.clear()
        self.noise_overlay_item.clear()
        self.noise_overlay_item.hide()
        self.overlay_item.clear()
        self.overlay_item.hide()
        for name in self.streamline_items:
            self.set_streamlines(name, None)
        self.set_segmentation_boundaries(None, {})
        self.plane_line.hide()
        self.clear_contours()
        self.clear_contour_draft()
        self.position_label.setText("-")
        self.brush_item.hide()
