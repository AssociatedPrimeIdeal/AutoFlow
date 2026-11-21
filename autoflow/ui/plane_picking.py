"""Scene clicks without stealing camera, marker or editing gestures."""

import numpy as np
import pyvista as pv
from PySide6 import QtCore, QtWidgets

from ..core.models import ObjectKind


class PlanePickingFilter(QtCore.QObject):
    def __init__(self, scene):
        super().__init__(scene.plotter)
        self.scene = scene
        self.press = None

    def _blocked(self):
        scene = self.scene
        window = scene.plotter.window()
        return (scene._plane_selection_locked or getattr(window, '_edit_mode', None) is not None
                or getattr(scene, '_content_widget_dragging', False))

    def _vtk_position(self, position):
        widget = self.scene.plotter
        width, height = widget.render_window.GetSize()
        return (position.x() * width / max(1, widget.width()),
                height - 1 - position.y() * height / max(1, widget.height()))

    def _reserved(self, position):
        scene = self.scene
        if scene._scalar_bar_object_at(position.x(), position.y()) is not None:
            return True
        marker = scene._orientation_marker
        if marker is not None and scene._axes_shown and marker.widget.GetEnabled():
            viewport = np.asarray(marker.widget.GetViewport()).reshape(2, 2)
            size = np.asarray(scene.plotter.render_window.GetSize())
            point = np.asarray(self._vtk_position(position))
            return bool(np.all((point >= viewport[0] * size) & (point <= viewport[1] * size)))
        return False

    def eventFilter(self, watched, event):  # noqa: N802
        kind = event.type()
        if kind == QtCore.QEvent.Type.MouseButtonPress:
            self.press = None
            button = event.button()
            modifiers = event.modifiers()
            if (button not in (QtCore.Qt.LeftButton, QtCore.Qt.RightButton)
                    or event.buttons() != button or self._blocked() or self._reserved(event.position())
                    or modifiers & (QtCore.Qt.ShiftModifier | QtCore.Qt.AltModifier)):
                return False
            self.press = (event.position().toPoint(), button, modifiers)
        elif kind == QtCore.QEvent.Type.MouseMove and self.press is not None:
            distance = (event.position().toPoint() - self.press[0]).manhattanLength()
            if self._blocked() or distance >= QtWidgets.QApplication.startDragDistance():
                self.press = None
        elif kind == QtCore.QEvent.Type.MouseButtonRelease and self.press is not None:
            position, button, modifiers = self.press
            self.press = None
            if (event.button() != button or self._blocked() or self._reserved(event.position())
                    or (event.position().toPoint() - position).manhattanLength()
                    >= QtWidgets.QApplication.startDragDistance()):
                return False
            x, y = self._vtk_position(event.position())
            right_click = button == QtCore.Qt.RightButton
            additive = bool(modifiers & QtCore.Qt.ControlModifier)
            menu_pos = event.globalPosition().toPoint() if right_click else None
            # Let VTK finish the camera gesture before picking or opening a menu.
            QtCore.QTimer.singleShot(0, self, lambda: self._click(x, y, additive, menu_pos))
        return False

    def _click(self, x, y, additive, menu_pos):
        scene = self.scene
        if self._blocked():
            return
        kind, uid, index = pick_plane_or_path(scene, x, y)
        if menu_pos is not None:
            if kind == 'plane' and scene._plane_menu_callback is not None:
                scene._plane_menu_callback(uid, menu_pos)
            elif kind == 'path' and scene._path_menu_callback is not None:
                scene._path_menu_callback(uid, index, menu_pos)
            return
        if kind == 'plane' and scene._plane_pick_callback is not None:
            if additive:
                scene._plane_pick_callback(uid, index, additive=True)
            else:
                scene._plane_pick_callback(uid, index)
        elif kind == 'path' and not additive and scene._path_pick_callback is not None:
            scene._path_pick_callback(uid, index)
        elif kind is None and not additive and scene._plane_pick_callback is not None:
            scene._plane_pick_callback(None, None)


def pick_plane_or_path(scene, x, y):
    """Keep displayed plane faces ahead of overlapping path/volume actors."""
    from .viewer import _parse_indexed_data_key

    uid, index = scene._plane_uid_at_display_position(x, y)
    if uid is not None:
        return 'plane', uid, index
    picker = pv._vtk.vtkCellPicker()
    picker.SetTolerance(0.005)
    picker.PickFromListOn()
    paths = scene.workspace.centerline_paths_smooth or scene.workspace.centerline_paths
    candidates = {}
    for uid, obj in scene.workspace.scene_objects.items():
        if obj.kind != ObjectKind.BRANCH or obj.actor is None or not obj.actor.GetVisibility():
            continue
        index = _parse_indexed_data_key(obj.data_key, 'smooth_path')
        if index is not None and 0 <= index < len(paths):
            picker.AddPickList(obj.actor)
            candidates[obj.actor] = (uid, index)
    if candidates and picker.Pick(float(x), float(y), 0.0, scene.plotter.renderer):
        hit = candidates.get(picker.GetActor())
        if hit is not None:
            return 'path', *hit

    picker.PickFromListOff()
    for renderer in (scene._selection_renderer, scene._plane_overlay_renderer, scene.plotter.renderer):
        if renderer is None or not picker.Pick(float(x), float(y), 0.0, renderer):
            continue
        actor = picker.GetActor()
        for uid, plane in scene.workspace.scene_objects.items():
            if plane.kind == ObjectKind.PLANE and plane.actor is not None and actor == plane.actor:
                return 'plane', uid, _parse_indexed_data_key(plane.data_key, 'plane')
        position = picker.GetPickPosition()
        uid, index = scene.find_plane_uid_at_position(position)
        if uid is not None:
            return 'plane', uid, index
    return None, None, None
