from ..display_units import pressure_gradient_legend_mapper
import numpy as np
from ..config import METRIC_DATA_KEYS
from ..algorithms.noise_removal import pcmra_display_frame
from ..rendering.style import configured_metric_style, metric_colormap
from ..rendering.datasets import metric_display_mesh, metric_display_source_key
import hashlib
import weakref
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import contextmanager
from typing import NamedTuple, Optional
import pyvista as pv
from pyvista import _vtk

from ..core.models import ObjectKind
from ..core.cache import ByteLRUCache
from ..algorithms.flow_display import (clip_flow_lines, pathline_display, pathline_color_style,
                                      pathline_fixed_color, pathline_render_kwargs)
from ..algorithms.flow_seeding import plane_seed_points, phase_mask
from ..config import BACKGROUND_COLOR
from ..rendering.style import (
    configure_plotter, scalar_bar_args, style_scalar_bar, surface_style, plane_display_size,
    wss_display_surface, metric_volume_kwargs, apply_metric_volume_opacity,
)
from ..rendering.datasets import (tke_display_mesh, display_support_surface,
                                  sample_display_field, active_wrap_mesh, noise_display_points)
from .content_rendering import ContentRenderingMixin
from .interaction_rendering import InteractionRenderingMixin
from .scene_layers import SceneLayersMixin
from .scalar_bar_controls import ScalarBarControlsMixin
from .orientation_marker import AnatomicalOrientationMarker
from ..algorithms import (
    build_multilabel_surface_t,
    build_surface_from_mask3d,
    graph_to_polydata,
    generate_seed_points,
    generate_streamlines_at_t,
    generate_streamlines_from_plane_at_t,
    generate_pathlines_from_plane_at_t,
    create_uniform_grid,
)
from ..algorithms.surfaces import build_cell_mask_surface
from ..algorithms.streamlines import (
    _plane_seeds,
    automatic_streamline_clim,
    pathline_prefix_at_phase,
)


_DISPLAY_AXIS_DEFAULTS = ("LR", "AP", "FH")
_DISPLAY_AXIS_CHOICES = (("LR", "RL"), ("AP", "PA"), ("FH", "HF"))


def _parse_indexed_data_key(data_key, prefix):
    token = f"{prefix}_"
    if not isinstance(data_key, str) or not data_key.startswith(token):
        return None
    suffix = data_key[len(token):]
    tail = suffix.rsplit("_", 1)[-1]
    if tail.isdigit():
        return int(tail)
    return None


def _parse_group_name_from_data_key(data_key, prefix):
    token = f"{prefix}_"
    if not isinstance(data_key, str) or not data_key.startswith(token):
        return ""
    suffix = data_key[len(token):]
    parts = suffix.rsplit("_", 1)
    if len(parts) == 2 and parts[1].isdigit():
        return str(parts[0])
    if suffix and not suffix.isdigit():
        return str(suffix)
    return ""


def _path_polydata(path, origin):
    pts = np.asarray(path, dtype=float)
    if len(pts) == 0:
        return None
    poly = pv.PolyData(pts + np.asarray(origin, dtype=float).reshape(1, 3))
    if len(pts) >= 2:
        cells = np.empty((len(pts) - 1, 3), dtype=np.int64)
        cells[:, 0] = 2
        cells[:, 1] = np.arange(len(pts) - 1)
        cells[:, 2] = np.arange(1, len(pts))
        poly.lines = cells.ravel()
    return poly


_PLANE_EDIT_DISPLAY_SCALE = 1.5


def _plane_outline_points(center, normal, size, style):
    normal = np.asarray(normal, dtype=float)
    normal = normal / max(np.linalg.norm(normal), 1e-12)
    u = np.cross(np.eye(3)[np.argmin(abs(normal))], normal)
    u /= max(np.linalg.norm(u), 1e-12)
    v = np.cross(normal, u)
    if style == "square":
        uv = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]])
    else:
        count = 48 if style == "ring" else 4
        angles = 2 * np.pi * np.arange(count) / count
        uv = np.column_stack((np.cos(angles), np.sin(angles)))
    return center + (size / 2) * (uv[:, :1] * u + uv[:, 1:] * v)


def _pwv_planes_polydata(planes, origin, plane_size=25.0):
    rows = list(planes or [])
    if not rows:
        return None
    org = np.asarray(origin, dtype=float).reshape(3)
    meshes = []
    for row in rows:
        center = np.asarray(row.get("center", [0.0, 0.0, 0.0]), dtype=float).reshape(3) + org
        normal = np.asarray(row.get("normal", [1.0, 0.0, 0.0]), dtype=float).reshape(3)
        if np.linalg.norm(normal) <= 1e-12:
            normal = np.array([1.0, 0.0, 0.0], dtype=float)
        meshes.append(pv.Plane(center=center, direction=normal, i_size=float(plane_size), j_size=float(plane_size)))
    merged = meshes[0].copy(deep=True)
    for mesh in meshes[1:]:
        merged = merged.merge(mesh)
    return merged


class _PreparedFrame(NamedTuple):
    raw: object
    display: object
    control_range: Optional[tuple]
    window: Optional[tuple]
    preview: object


class SceneController(ContentRenderingMixin, InteractionRenderingMixin, SceneLayersMixin, ScalarBarControlsMixin):
    def __init__(self, plotter, workspace, logger):
        self.plotter = plotter
        self.workspace = workspace
        self.logger = logger
        self._axes_shown = True
        self._orientation_marker = None
        self.plane_region_provider = None
        self._plane_material_cache = ByteLRUCache(64 * 1024 ** 2)
        self._mesh_cache = ByteLRUCache()
        self.prepare_cycle_task = None
        self._render_cycles = {}
        self._preparing_cycles = False
        self._building_cycle = False
        self._display_mesh_cache = ByteLRUCache(512 * 1024 ** 2)
        self._phase_lookup_cache = ByteLRUCache(4 * 1024 ** 2)
        self._render_depth = 0
        self._render_pending = False
        self._render_timer = None
        self._automatic_clim_cache = {}
        self._tracked_actors = {}
        self._saved_camera = None
        self._background_color = BACKGROUND_COLOR
        self._display_axis_directions = list(_DISPLAY_AXIS_DEFAULTS)
        self._display_axis_signs = np.ones(3, dtype=float)
        self._display_center = None
        self._display_transform_cache = {}
        self._playback_active = False
        self._highlight_plane_uid = None
        self._highlight_plane_actor = None
        self._selected_plane_actors = {}
        self._highlight_path_uid = None
        self._highlight_path_actor = None
        self._context_path_actors = []
        self._highlight_fork_actor = None
        self._plane_pick_obs_id = None
        self._path_pick_obs_id = None
        self._plane_pick_callback = None
        self._plane_menu_callback = None
        self._path_pick_callback = None
        self._path_menu_callback = None
        self._shared_pick_obs_id = None
        self._plane_selection_locked = False
        self._active_scalar_bar_uid = None
        self._volume_range_cache = {}
        self._volume_scalar_range_cache = ByteLRUCache(128 * 1024)
        self._volume_wl_observer_ids = []
        self._volume_wl_active = False
        self._volume_wl_pending_event = None
        self._volume_wl_uid = None
        self._volume_wl_start = None
        self._volume_wl_base = None
        self._interaction_last_position = None
        self._volume_wl_user_callback = None
        self._qt_mouse_filter = None
        self._plane_overlay_renderer = None
        self._initialize_scene_layers()
        self._initialize_content_rendering()
        self._initialize_interaction_rendering()

    def request_render(self, *, defer=True):
        self._render_pending = True
        if self._render_depth:
            return
        if defer:
            from PySide6 import QtCore, QtWidgets
            if QtWidgets.QApplication.instance() is not None:
                if self._render_timer is None:
                    self._render_timer = QtCore.QTimer()
                    self._render_timer.setSingleShot(True)
                    self._render_timer.timeout.connect(self.flush_render)
                if not self._render_timer.isActive():
                    self._render_timer.start(0)
                return
        self.flush_render()

    def flush_render(self):
        if self._render_timer is not None:
            self._render_timer.stop()
        if self._render_pending and not self._render_depth:
            self._render_pending = False
            self.plotter.render()

    def cancel_pending_render(self):
        if self._render_timer is not None:
            self._render_timer.stop()
        self._render_pending = False

    @contextmanager
    def render_batch(self):
        self._render_depth += 1
        try:
            yield
        finally:
            self._render_depth -= 1
            if not self._render_depth:
                self.flush_render()

    def _is_volume_object(self, obj):
        if self.is_content_render(obj):
            return self.content_render_settings(obj.data_key)["mode"] != "slices"
        return obj.data_key == "tke_volume" and configured_metric_style(self.workspace, "tke_volume")["mode"] == "volume"

    @staticmethod
    def _foreground_volume_range(values):
        finite = values[np.isfinite(values) & (values > 0.0)]
        if not finite.size:
            return 0.0, 1.0
        lo, hi = (float(value) for value in np.percentile(finite, (5.0, 99.0)))
        return lo, hi if hi > lo else lo + 1.0

    def _volume_mapper_name(self):
        try:
            if self.plotter.render_window.GetClassName() == "vtkOSOpenGLRenderWindow":
                return "fixed_point"
        except AttributeError:
            pass
        return "smart"

    def _volume_scalar_range(self, obj, data, respect_clim=True):
        """Resolve the PC-MRA window from the current frame foreground."""
        if not respect_clim or getattr(obj, "clim", None) is None:
            cycle = self._render_cycles.get(obj.data_key)
            if cycle and cycle[1]:
                frame = cycle[1][self.workspace.current_t]
                if (data is frame.raw or data is frame.display) and frame.window is not None:
                    return frame.window
        if obj.data_key == 'tke_volume' and (not respect_clim or obj.clim is None):
            values = self.workspace.derived.tke_array
            values = np.asarray(data['TKE'] if values is None else values)
            key = ("tke_volume_range", id(values))
            cached = self._volume_scalar_range_cache.get(key)
            if cached is None or cached[0]() is not values:
                finite = values[np.isfinite(values)]
                cached = (weakref.ref(values), (0.0, max(float(np.max(finite)) if finite.size else 1.0, 1e-6)))
                self._volume_scalar_range_cache[key] = cached
            return cached[1]
        range_cache_key = None
        range_cache_stamp = None
        if respect_clim and getattr(obj, "clim", None) is not None:
            lo, hi = (float(x) for x in obj.clim)
        else:
            if self.is_content_render(obj):
                if data is not None and "Content display range" in data.field_data:
                    lo, hi = (float(value) for value in data.field_data["Content display range"])
                    if np.isfinite(lo) and np.isfinite(hi) and hi > lo:
                        return lo, hi
            if obj.data_key == "pcmra_volume" and self.workspace.pcmra_array is not None:
                key = (id(self.workspace.pcmra_array), id(self.workspace.pcmra_render_mask),
                       id(self.workspace.pcmra_render_weight), int(self.workspace.current_t))
                cached = self._volume_range_cache.get(key)
                if cached is not None:
                    return cached
                volume = self._build_dataset(obj.data_key)
                cached = self._volume_range_cache.get(key)
                if cached is None and volume is not None and "PC-MRA display range" in volume.field_data:
                    cached = tuple(float(value) for value in volume.field_data["PC-MRA display range"])
                    self._volume_range_cache[key] = cached
                if cached is not None:
                    return cached
            values = None
            name = str(getattr(obj, "scalars", "") or "PC-MRA")
            try:
                if name in data.cell_data:
                    attributes, association = data.cell_data, "cell"
                    array = data.GetCellData().GetArray(name)
                elif name in data.point_data:
                    attributes, association = data.point_data, "point"
                    array = data.GetPointData().GetArray(name)
                else:
                    attributes, array = None, None
                if array is not None:
                    range_cache_key = (id(data), association, name)
                    range_cache_stamp = int(array.GetMTime())
                    cached = self._volume_scalar_range_cache.get(range_cache_key)
                    if cached is not None and cached[0]() is data and cached[1] == range_cache_stamp:
                        return cached[2]
                if attributes is not None:
                    values = np.asarray(attributes[name], dtype=float)
            except Exception:
                values = None
            finite = values[np.isfinite(values)] if values is not None else np.empty(0)
            lo = 0.0
            hi = float(np.percentile(finite, 99.5)) if finite.size else 1.0
        if not np.isfinite(lo):
            lo = 0.0
        if not np.isfinite(hi) or hi <= lo:
            hi = lo + 1.0
        result = (float(lo), float(hi))
        if range_cache_key is not None:
            self._volume_scalar_range_cache[range_cache_key] = (weakref.ref(data), range_cache_stamp, result)
        return result

    def _set_volume_opacity(self, obj, data=None):
        """Update window/level and opacity without recreating the volume actor."""
        actor = getattr(obj, "actor", None)
        if actor is None or not self._is_volume_object(obj):
            return
        try:
            prop = actor.GetProperty()
            if data is None:
                data = self._build_dataset(obj.data_key)
            if data is None:
                return
            lo, hi = self._volume_scalar_range(obj, data)
            if obj.data_key == 'tke_volume':
                actor.GetMapper().scalar_range = (lo, hi)
                apply_metric_volume_opacity(actor, (lo, hi), obj.opacity, self.workspace.resolution,
                                            workspace=self.workspace, data_key=obj.data_key)
                return
            mapper = actor.GetMapper()
            # AutoFlow builds both transfer functions below. Avoid PyVista
            # rebuilding its 256-entry functions first on every range change.
            # Older PyVista versions without this observer hook keep the
            # original (correct, but slower) path.
            try:
                lookup = getattr(prop, "_lookup_table", None)
                observer = getattr(prop, "_lookup_table_observer_id", None)
                if observer is not None and lookup is mapper.lookup_table:
                    lookup.RemoveObserver(observer)
                    prop._lookup_table_observer_id = None
            except (AttributeError, TypeError):
                pass
            try:
                if tuple(mapper.scalar_range) != (lo, hi):
                    mapper.scalar_range = (lo, hi)
            except Exception:
                pass
            try:
                # Changing the LUT range makes PyVista replace both transfer
                # functions. Fetch them afterwards to avoid modifying an old
                # opacity function that is no longer attached to the actor.
                transfer = prop.GetScalarOpacity(0)
                if transfer is None:
                    return
                colors = prop.GetRGBTransferFunction(0)
                colors.RemoveAllPoints()
                anatomy = (self.content_render_settings(obj.data_key) if self.is_content_render(obj) else None)
                if anatomy:
                    lut = pv.LookupTable(cmap=obj.cmap, n_values=32)
                    for fraction, rgba in zip(np.linspace(0, 1, 32), lut.values):
                        colors.AddRGBPoint(lo + (hi - lo) * fraction, *(np.asarray(rgba[:3]) / 255.0))
                    prop.SetInterpolationTypeToLinear()
                    prop.SetShade(bool(anatomy["shade"]))
                else:
                    for fraction in (0.0, 0.18, 0.42, 0.68, 1.0):
                        colors.AddRGBPoint(lo + (hi - lo) * fraction, fraction, fraction, fraction)
                    prop.SetInterpolationTypeToNearest()
                prop.SetScalarOpacityUnitDistance(max(float(np.mean(np.asarray(self.workspace.resolution, dtype=float))), 0.1))
                transfer.RemoveAllPoints()
                width = max(float(hi - lo), 1e-6)
                opacity_scale = float(np.clip(getattr(obj, "opacity", 1.0), 0.0, 1.0))
                for fraction, alpha in (
                    (0.00, 0.00),
                    (0.05, 0.00),
                    (0.18, 0.015),
                    (0.38, 0.05),
                    (0.62, 0.14),
                    (0.82, 0.28),
                    (1.00, 0.42),
                ):
                    value = lo + width * fraction
                    transfer.AddPoint(value, alpha * opacity_scale if value > 0.0 else 0.0)
                transfer.AddPoint(0.0, 0.0)
                if anatomy:
                    cutoff = lo + width * float(anatomy["threshold"])
                    transfer.RemoveAllPoints()
                    transfer.AddPoint(min(0.0, lo), 0.0)
                    transfer.AddPoint(cutoff, 0.0)
                    for fraction, alpha in ((0.18, 0.015), (0.38, 0.05), (0.62, 0.14), (0.82, 0.28), (1.0, 0.42)):
                        value = cutoff + (hi - cutoff) * fraction
                        transfer.AddPoint(value, alpha * opacity_scale)
                    if lo < 0:
                        extent = max(abs(lo), abs(hi))
                        cutoff = extent * float(anatomy["threshold"])
                        transfer.RemoveAllPoints()
                        for value in np.linspace(lo, hi, 129):
                            alpha = max(0.0, (abs(value) - cutoff) / max(extent - cutoff, 1e-12))
                            transfer.AddPoint(float(value), 0.42 * opacity_scale * alpha)
                        transfer.AddPoint(0.0, 0.0)
            except Exception:
                pass
        except Exception:
            pass

    def _set_noise_point_opacity(self, obj):
        data = obj.actor.GetMapper().dataset
        weights = np.asarray(data.point_data['Noise mask'], dtype=float)
        rgba = np.zeros((data.n_points, 4), dtype=np.uint8)
        rgba[:, :3] = pv.Color(obj.color or '#ff0000').int_rgb
        rgba[:, 3] = np.rint(255 * np.clip(weights * obj.opacity, 0.0, 1.0)).astype(np.uint8)
        data.point_data['Noise RGBA'] = rgba
        obj.actor.GetMapper().Update()
        obj.actor.GetProperty().SetOpacity(1.0)
        obj.actor.GetProperty().SetPointSize(float(obj.point_size))

    def initialize(self):
        configure_plotter(self.plotter, self._background_color, workspace=self.workspace)
        self._ensure_interaction_rendering()
        self._ensure_plane_overlay_renderer()
        self._ensure_scene_layers()
        self._ensure_scalar_bar_interaction()
        self._add_orientation_axes()
        self._ensure_volume_window_level_interaction()
        self._ensure_native_qt_mouse_bridge()
        # Start from the patient's anterior side, matching the marker's face.
        camera = self.plotter.camera
        center = np.asarray(camera.GetFocalPoint())
        distance = max(np.linalg.norm(np.asarray(camera.GetPosition()) - center), 1.0)
        camera.SetPosition(*(center + np.array([0., -1., 0.]) * self._display_axis_signs * distance))
        camera.SetViewUp(*(np.array([0., 0., 1.]) * self._display_axis_signs))
        self.reset_camera(render=False)

    def _ensure_plane_overlay_renderer(self):
        render_window = getattr(self.plotter, "render_window", None)
        main_renderer = getattr(self.plotter, "renderer", None)
        if render_window is None or main_renderer is None:
            return None
        try:
            render_window.SetNumberOfLayers(max(2, render_window.GetNumberOfLayers()))
        except Exception:
            return None
        if self._plane_overlay_renderer is None:
            try:
                renderer = _vtk.vtkRenderer()
                renderer.SetLayer(1)
                renderer.SetInteractive(0)
                # Clear this layer's depth on every frame while retaining the
                # main scene's colours. EraseOff also disables depth clearing.
                renderer.SetErase(True)
                renderer.SetPreserveColorBuffer(True)
                renderer.SetPreserveDepthBuffer(False)
                renderer.SetBackgroundAlpha(0.0)
                renderer.SetActiveCamera(main_renderer.GetActiveCamera())
                render_window.AddRenderer(renderer)
                self._plane_overlay_renderer = renderer
            except Exception:
                self._plane_overlay_renderer = None
        else:
            try:
                self._plane_overlay_renderer.SetActiveCamera(main_renderer.GetActiveCamera())
            except Exception:
                pass
        return self._plane_overlay_renderer

    def _move_actor_to_plane_overlay(self, actor):
        overlay = self._ensure_plane_overlay_renderer()
        if actor is None or overlay is None:
            return
        try:
            self.plotter.renderer.RemoveActor(actor)
        except Exception:
            pass
        try:
            overlay.AddActor(actor)
        except Exception:
            pass

    def _visible_volume_object(self):
        for obj in reversed(list(self.workspace.scene_objects.values())):
            if self._is_volume_object(obj) and bool(getattr(obj, "visible", False)) and getattr(obj, "actor", None) is not None:
                return obj
        return None

    def _ensure_native_qt_mouse_bridge(self):
        """Route marker gestures and Shift+left window/level before QVTK.

        All other native Qt mouse events are left to QVTK's normal event
        handler so ``vtkInteractorStyleTrackballCamera`` owns the camera
        gestures.
        """
        if self._qt_mouse_filter is not None or hasattr(self.plotter, "_plotter"):
            return
        widget = self.plotter
        if not callable(getattr(widget, "installEventFilter", None)):
            return
        try:
            from PySide6 import QtCore
        except Exception:
            return
        try:
            interactor = getattr(widget.iren, "interactor", widget.iren)
        except Exception:
            return

        controller = self

        class _MouseBridge(QtCore.QObject):
            def eventFilter(self, watched, event):  # noqa: N802
                event_type = event.type()
                mouse_move = event_type == QtCore.QEvent.Type.MouseMove
                button_press = event_type == QtCore.QEvent.Type.MouseButtonPress
                button_release = event_type == QtCore.QEvent.Type.MouseButtonRelease
                if not (mouse_move or button_press or button_release):
                    return False
                try:
                    position = event.position()
                    x, y = int(round(position.x())), int(round(position.y()))
                except Exception:
                    try:
                        x, y = int(event.x()), int(event.y())
                    except Exception:
                        return False
                try:
                    modifiers = event.modifiers()
                    ctrl = int(bool(modifiers & QtCore.Qt.KeyboardModifier.ControlModifier))
                    shift = int(bool(modifiers & QtCore.Qt.KeyboardModifier.ShiftModifier))
                    previous_position = interactor.GetEventPosition()
                    previous_last_position = interactor.GetLastEventPosition()
                    widget._setEventInformation(x, y, ctrl, shift, chr(0), 0, None)
                    interactor.SetAltKey(
                        int(bool(modifiers & QtCore.Qt.KeyboardModifier.AltModifier))
                    )
                except Exception:
                    return False
                marker = controller._orientation_marker
                if marker is not None and (mouse_move or event.button() in (
                        QtCore.Qt.MouseButton.LeftButton, QtCore.Qt.MouseButton.RightButton)):
                    kind = "move" if mouse_move else ("press" if button_press else "release")
                    if not mouse_move and event.button() == QtCore.Qt.MouseButton.RightButton:
                        kind = 'right_' + kind
                    if marker.dispatch(kind):
                        return True
                if mouse_move:
                    shift_left = controller._volume_wl_active
                elif button_press:
                    shift_left = bool(
                        event.modifiers() & QtCore.Qt.KeyboardModifier.ShiftModifier
                    ) and event.button() == QtCore.Qt.MouseButton.LeftButton and (
                        controller._visible_volume_object() is not None
                    )
                else:
                    shift_left = (
                        controller._volume_wl_active
                        and event.button() == QtCore.Qt.MouseButton.LeftButton
                    )
                if not shift_left:
                    # QVTK will set this event's coordinates itself. Restore
                    # the preceding state or its second SetEventInformation
                    # makes the trackball see a zero mouse displacement.
                    interactor.SetEventPosition(*previous_position)
                    interactor.SetLastEventPosition(*previous_last_position)
                    return False
                if mouse_move:
                    controller._dispatch_volume_window_level_event("move")
                elif button_press:
                    controller._dispatch_volume_window_level_event("press")
                elif button_release:
                    controller._dispatch_volume_window_level_event("release")
                return True

        try:
            self._qt_mouse_filter = _MouseBridge(widget)
            widget.installEventFilter(self._qt_mouse_filter)
        except Exception:
            self._qt_mouse_filter = None

    @staticmethod
    def _event_position(interactor):
        try:
            x, y = interactor.GetEventPosition()
            return float(x), float(y)
        except Exception:
            return None

    def _ensure_volume_window_level_interaction(self):
        """Add Shift+left window/level without changing VTK camera gestures."""
        if self._volume_wl_observer_ids:
            return
        try:
            interactor = self.plotter.iren
        except Exception:
            return
        try:
            style = interactor.GetInteractorStyle()
            if style is not None:
                style.SetEnabled(1)
        except Exception:
            pass

        def _on_press():
            pos = self._event_position(interactor)
            if pos is None:
                return
            volume = self._visible_volume_object()
            if volume is not None:
                data = self._build_dataset(volume.data_key)
                if data is None:
                    return
                self._volume_wl_active = True
                self.set_interaction_preview(True)
                try:
                    self.plotter._autoflow_window_level_active = True
                except Exception:
                    pass
                self._volume_wl_uid = volume.uid
                self._volume_wl_start = pos
                self._volume_wl_base = self._volume_scalar_range(volume, data)
                self._interaction_last_position = None
                return

        def _on_move(_obj, _event):
            pos = self._event_position(interactor)
            if pos is None:
                return
            # Native Qt and the bridge can both report the same move.  Avoid
            # applying a camera/WL step twice for one screen position.
            if self._interaction_last_position == pos:
                return
            self._interaction_last_position = pos
            if self._volume_wl_active:
                volume = self.workspace.scene_objects.get(self._volume_wl_uid)
                if volume is None or not self._is_volume_object(volume):
                    return
                if self._volume_wl_start is None or self._volume_wl_base is None:
                    return
                dx = float(pos[0] - self._volume_wl_start[0])
                dy = float(pos[1] - self._volume_wl_start[1])
                base_low, base_high = self._volume_wl_base
                base_width = max(float(base_high - base_low), 1e-6)
                base_level = (float(base_low) + float(base_high)) * 0.5
                width = max(base_width * 0.01, base_width * float(np.exp(dx * 0.012)))
                level = base_level - dy * width * 0.004
                self._apply_volume_window_level(
                    volume, (level - width * 0.5, level + width * 0.5), render=True
                )
                return
            return

        def _on_release():
            if self._volume_wl_active:
                self._volume_wl_active = False
                self._volume_wl_uid = None
                self._volume_wl_start = None
                self._volume_wl_base = None
                try:
                    self.plotter._autoflow_window_level_active = False
                except Exception:
                    pass
                self.set_interaction_preview(False)
            return

        def _on_native_left_press(_obj, _event):
            if interactor.GetShiftKey() and self._visible_volume_object() is not None:
                _on_press()

        def _on_native_left_release(_obj, _event):
            if self._volume_wl_active:
                _on_release()

        def _on_user_event(_obj, _event):
            event_name = self._volume_wl_pending_event
            self._volume_wl_pending_event = None
            if event_name == "press":
                _on_press()
            elif event_name == "move":
                _on_move(_obj, _event)
            elif event_name == "release":
                _on_release()

        try:
            self._volume_wl_user_callback = _on_user_event
            self._volume_wl_observer_ids = [
                interactor.AddObserver("UserEvent", _on_user_event, 1.0),
                interactor.AddObserver("MouseMoveEvent", _on_move, 1.0),
                interactor.AddObserver("LeftButtonPressEvent", _on_native_left_press, 1.0),
                interactor.AddObserver("LeftButtonReleaseEvent", _on_native_left_release, 1.0),
            ]
            self.plotter._autoflow_window_level_dispatch = (
                self._dispatch_volume_window_level_event
            )
        except Exception:
            self._volume_wl_observer_ids = []

    def _dispatch_volume_window_level_event(self, event_name):
        self._volume_wl_pending_event = str(event_name)
        try:
            callback = self._volume_wl_user_callback
            if callback is not None:
                callback(self.plotter.iren, "UserEvent")
            else:
                self.plotter.iren.InvokeEvent("UserEvent")
        except Exception:
            self._volume_wl_pending_event = None

    def _apply_volume_window_level(self, obj, clim, *, render=True):
        if not self._is_volume_object(obj):
            return
        low, high = (float(value) for value in clim)
        if not np.isfinite(low) or not np.isfinite(high):
            return
        if high <= low:
            high = low + 1e-6
        obj.clim = (low, high)
        actor = getattr(obj, "actor", None)
        if actor is not None:
            try:
                self._set_volume_opacity(obj)
                actor.GetProperty().Modified()
            except Exception:
                pass
        if render:
            try:
                self.request_render()
            except Exception:
                pass

    def reset_volume_window_level(self):
        """Restore the automatic current-frame PC-MRA window and level."""
        obj = self._visible_volume_object()
        if obj is None:
            return False
        obj.clim = None
        self._update_dynamic_object(obj)
        try:
            self.request_render()
        except Exception:
            pass
        return True

    def _add_orientation_axes(self):
        if not callable(getattr(self.plotter, "add_orientation_widget", None)):
            return
        if self._orientation_marker is not None:
            self._orientation_marker.close()
        self._orientation_marker = AnatomicalOrientationMarker(self)
        self.plotter._autoflow_orientation_dispatch = self._orientation_marker.dispatch
        if not self._axes_shown:
            self.plotter.hide_axes()

    def set_display_axis_directions(self, directions):
        """Set display-only positive axis directions and rebuild rendered actors."""
        values = [str(value or "").strip().upper() for value in (directions or ())]
        if len(values) < 3:
            return False
        normalized = []
        for value, choices in zip(values[:3], _DISPLAY_AXIS_CHOICES):
            normalized.append(value if value in choices else choices[0])
        signs = np.asarray([1.0 if value == default else -1.0 for value, default in zip(normalized, _DISPLAY_AXIS_DEFAULTS)], dtype=float)
        if normalized == self._display_axis_directions:
            return True
        if self._display_center is None:
            self._display_center = self._current_scene_center()
        self._display_axis_directions = normalized
        self._display_axis_signs = signs
        self._render_cycles.clear()
        self._display_transform_cache.clear()
        highlighted_plane = self._highlight_plane_uid
        highlighted_path = self._highlight_path_uid
        highlighted_path_idx = None
        if highlighted_path is not None:
            highlighted_obj = self.workspace.scene_objects.get(highlighted_path)
            if highlighted_obj is not None:
                highlighted_path_idx = _parse_indexed_data_key(highlighted_obj.data_key, "smooth_path")
        self._remove_plane_highlight()
        self._remove_path_highlight()
        self._clear_fork_and_context_actors()
        try:
            remover = getattr(self.plotter, "_remove_axes_widget", None)
            if callable(remover):
                remover()
            else:
                self.plotter.hide_axes()
        except Exception:
            pass
        self._add_orientation_axes()
        self.sync_from_workspace()
        if highlighted_plane is not None:
            self.highlight_plane(highlighted_plane)
        if highlighted_path is not None:
            self.highlight_path(highlighted_path)
            if highlighted_path_idx is not None:
                self.show_forks_for_path(highlighted_path_idx)
        return True

    def display_axis_directions(self):
        return tuple(self._display_axis_directions)

    def _current_scene_center(self):
        try:
            bounds = np.asarray(tuple(float(value) for value in self.plotter.bounds), dtype=float)
            if bounds.size == 6 and np.all(np.isfinite(bounds)):
                extent = bounds[[1, 3, 5]] - bounds[[0, 2, 4]]
                if np.any(extent > 1e-9):
                    return bounds.reshape(3, 2).mean(axis=1)
        except Exception:
            pass
        return None

    def _ensure_display_center(self, data=None):
        if self._display_center is not None:
            return np.asarray(self._display_center, dtype=float).reshape(3)
        center = self._current_scene_center()
        if center is None and data is not None:
            try:
                bounds = np.asarray(data.bounds, dtype=float).reshape(3, 2)
                center = bounds.mean(axis=1)
            except Exception:
                center = np.zeros(3, dtype=float)
        self._display_center = np.asarray(center if center is not None else np.zeros(3), dtype=float).reshape(3)
        return self._display_center

    def _workspace_scene_center(self):
        bounds_rows = []
        for obj in self.workspace.scene_objects.values():
            if not getattr(obj, "visible", True):
                continue
            try:
                data = self._build_dataset(obj.data_key)
                bounds = np.asarray(data.bounds, dtype=float).reshape(3, 2) if data is not None else None
                if bounds is not None and np.all(np.isfinite(bounds)):
                    bounds_rows.append(bounds)
            except Exception:
                continue
        if not bounds_rows:
            return None
        bounds = np.stack(bounds_rows, axis=0)
        return np.stack([np.min(bounds[:, axis, 0]) for axis in range(3)] + [
            np.max(bounds[:, axis, 1]) for axis in range(3)
        ]).reshape(2, 3).mean(axis=0)

    def world_to_display_points(self, points):
        arr = np.asarray(points, dtype=float)
        original_shape = arr.shape
        flat = arr.reshape(-1, 3)
        if np.all(self._display_axis_signs == 1.0):
            return arr.copy()
        center = self._ensure_display_center()
        return (center + (flat - center) * self._display_axis_signs.reshape(1, 3)).reshape(original_shape)

    def display_to_world_points(self, points):
        return self.world_to_display_points(points)

    def world_to_display_point(self, point):
        return self.world_to_display_points(np.asarray(point, dtype=float).reshape(1, 3))[0]

    def display_to_world_point(self, point):
        return self.display_to_world_points(np.asarray(point, dtype=float).reshape(1, 3))[0]

    def world_to_display_vector(self, vector):
        value = np.asarray(vector, dtype=float).reshape(3)
        return value * self._display_axis_signs

    def display_to_world_vector(self, vector):
        return self.world_to_display_vector(vector)

    def _transform_display_dataset(self, data, *, plane_key=None):
        if data is None or np.all(self._display_axis_signs == 1.0):
            return data
        center = tuple(float(value) for value in self._ensure_display_center(data))
        stamp = (int(data.GetMTime()), tuple(float(value) for value in self._display_axis_signs), center)
        key = plane_key if plane_key is not None else (id(data), *stamp)
        cached = self._display_transform_cache.get(key)
        if cached is not None and cached[0] is data and cached[2] == stamp:
            return cached[1]
        try:
            matrix = np.eye(4, dtype=float)
            matrix[:3, :3] = np.diag(self._display_axis_signs)
            matrix[:3, 3] = np.asarray(center) - self._display_axis_signs * np.asarray(center)
            transformed = data.copy(deep=True)
            transformed.transform(matrix, transform_all_input_vectors=True, inplace=True)
        except Exception:
            try:
                transformed = data.copy(deep=True)
                transformed.points = self.world_to_display_points(np.asarray(data.points, dtype=float))
            except Exception:
                transformed = data
        # Retain the source with its transform: temporary cut/axis meshes can
        # otherwise reuse an object's Python id and retrieve unrelated scalars.
        if key not in self._display_transform_cache and len(self._display_transform_cache) >= 64:
            self._display_transform_cache.pop(next(iter(self._display_transform_cache)))
        self._display_transform_cache[key] = (data, transformed, stamp)
        return transformed

    def reset_scene(self):
        self.set_interaction_preview(False, render=False)
        self._clear_scene_layers()
        self._clear_content_widgets()
        self._content_selected_uid = None
        self._ensure_content_source()
        if self._plane_overlay_renderer is not None:
            try:
                self._plane_overlay_renderer.RemoveAllViewProps()
            except Exception:
                pass
        try:
            self.plotter.clear()
        except Exception:
            try:
                self.plotter.renderer.RemoveAllViewProps()
            except Exception:
                pass
        for obj in self.workspace.scene_objects.values():
            obj.actor = None
            obj.label_actor = None
        self._tracked_actors.clear()
        self._render_cycles.clear()
        self._plane_material_cache.clear()
        self._mesh_cache.clear()
        self._display_mesh_cache.clear()
        self._phase_lookup_cache.clear()
        self._automatic_clim_cache.clear()
        self._volume_range_cache.clear()
        self._volume_scalar_range_cache.clear()
        self._display_transform_cache.clear()
        self._active_scalar_bar_uid = None
        self._remove_plane_highlight()
        self._remove_path_highlight()
        self.initialize()

    def reset_display_reference(self):
        self._display_center = None
        self._display_transform_cache.clear()

    def invalidate_cache(self, prefix=None, *, keep_prepared=False):
        if not keep_prepared:
            for key in list(self._render_cycles):
                if prefix is None or key.startswith(prefix):
                    del self._render_cycles[key]
        manager = getattr(self, "_streamline_requests", None)
        if not keep_prepared and manager is not None and (prefix is None or str(prefix).startswith("streamlines")):
            manager.invalidate()
        self._content_source._cache.clear()
        if prefix is None or str(prefix).startswith("segmask"):
            self._plane_material_cache.clear()
        elif str(prefix).startswith("plane"):
            for key in list(self._plane_material_cache):
                if key.startswith(prefix):
                    del self._plane_material_cache[key]
        if prefix is None or str(prefix).startswith("segmask"):
            self._phase_lookup_cache.clear()
        if not keep_prepared and (prefix is None or str(prefix).startswith("streamlines")):
            self._automatic_clim_cache.clear()
        self._volume_range_cache.clear()
        self._volume_scalar_range_cache.clear()
        self._display_transform_cache.clear()
        if prefix is None:
            self._mesh_cache.clear()
            self._display_mesh_cache.clear()
        else:
            for cache in (self._mesh_cache, self._display_mesh_cache):
                for key in list(cache):
                    if str(key[0]).startswith(prefix):
                        del cache[key]

    def set_background(self, color):
        self._background_color = str(color or BACKGROUND_COLOR)
        self.workspace.render_settings["render_background_color"] = self._background_color
        self.plotter.set_background(self._background_color)
        self.render_all()

    def toggle_axes(self):
        self._axes_shown = not self._axes_shown
        try:
            if self._axes_shown:
                self.plotter.show_axes()
            else:
                self.plotter.hide_axes()
            self.request_render()
        except Exception:
            pass

    def reset_camera(self, render=True):
        try:
            self.plotter.reset_camera(bounds=self._visible_scene_bounds(), render=False)
            if render:
                self.request_render()
        except Exception:
            pass

    def save_camera(self):
        try:
            self._saved_camera = self.plotter.camera_position
        except Exception:
            self._saved_camera = None

    def restore_camera(self):
        if self._saved_camera is not None:
            try:
                self.plotter.camera_position = self._saved_camera
            except Exception:
                pass

    def set_playback_active(self, active):
        self._playback_active = active
        if active:
            self.save_camera()

    def sync_from_workspace(self, rebuild_prefixes=None):
        had_rendered_scene = bool(self._tracked_actors)
        if self._display_center is None and not np.all(self._display_axis_signs == 1.0):
            self._display_center = self._workspace_scene_center()
        prefixes = None if rebuild_prefixes is None else tuple(str(x) for x in rebuild_prefixes)
        current_uids = set(self.workspace.scene_objects.keys())
        live = {obj.data_key for obj in self.workspace.scene_objects.values() if self._uses_render_cycle(obj)}
        for key in self._render_cycles.keys() - live:
            del self._render_cycles[key]
        previous_cycles = self._render_cycles.copy()
        self.prepare_render_cycles(self.workspace.scene_objects.values())
        if self._highlight_plane_uid is not None and self._highlight_plane_uid not in current_uids:
            self._remove_plane_highlight()
        if self._highlight_path_uid is not None and self._highlight_path_uid not in current_uids:
            self._remove_path_highlight()
            self._clear_fork_and_context_actors()
        stale = set(self._tracked_actors.keys()) - current_uids
        for uid in stale:
            actor = self._tracked_actors.pop(uid, None)
            self._detach_actor(actor)
        for obj in self.workspace.scene_objects.values():
            rebuild = prefixes is None or any(obj.data_key.startswith(prefix) for prefix in prefixes)
            frames_changed = previous_cycles.get(obj.data_key) is not self._render_cycles.get(obj.data_key)
            if obj.actor is None or rebuild or frames_changed:
                self._render_object(obj, refresh_scalar_bar=False)
            else:
                self._apply_basic_properties_only(obj)
        self._refresh_secondary_plane_highlights()
        self._refresh_shared_scalar_bar(render=False)
        if not had_rendered_scene and self._tracked_actors:
            self.reset_camera(render=False)
        try:
            self.request_render()
        except Exception:
            pass

    def remove_object(self, uid):
        if self._content_selected_uid == uid:
            self.select_content_render(None)
        obj = self.workspace.scene_objects.get(uid)
        if obj is not None:
            self._remove_actor(obj)
            del self.workspace.scene_objects[uid]
            if not any(other.data_key == obj.data_key for other in self.workspace.scene_objects.values()):
                self._render_cycles.pop(obj.data_key, None)
        actor = self._tracked_actors.pop(uid, None)
        self._detach_actor(actor)
        if self._highlight_plane_uid == uid:
            self._remove_plane_highlight()
        if self._highlight_path_uid == uid:
            self._remove_path_highlight()
        self._refresh_shared_scalar_bar(render=False)
        try:
            self.request_render()
        except Exception:
            pass

    def render_all(self):
        self.sync_from_workspace(rebuild_prefixes=())

    def update_time(self, t):
        self.workspace.current_t = int(t)
        cam_before = None
        if self._playback_active:
            try:
                cam_before = self.plotter.camera_position
            except Exception:
                cam_before = None
        plane_cfg = self.workspace.render_settings.get("plane_render_cfg", {})
        phase_dependent_planes = plane_cfg.get("fit_lumen", False) or plane_cfg.get("show_inner_contour", False)
        for obj in self.workspace.scene_objects.values():
            # Hidden layers can be costly to rebuild (for example TKE,
            # pressure, streamlines, and 4D segmentation surfaces). Keep the
            # actor at its last phase and bring it current only when shown.
            if obj.kind == ObjectKind.PLANE:
                if phase_dependent_planes and self._object_visible_in_view(obj):
                    self.update_plane_geometry(obj.uid, render=False)
            elif obj.dynamic and obj.visible:
                self._update_dynamic_object(obj)
        if self._playback_active and cam_before is not None:
            try:
                self.plotter.camera_position = cam_before
            except Exception:
                pass
        try:
            self.request_render()
        except Exception:
            pass

    def rebuild_dynamic(self):
        for obj in self.workspace.scene_objects.values():
            if self._uses_render_cycle(obj):
                self._update_dynamic_object(obj)

    def _update_dynamic_object(self, obj):
        if obj.dynamic and self.prepare_cycle_task and not self._content_widget_dragging:
            cycle = self._render_cycles.get(obj.data_key)
            if cycle is None or cycle[1] is None:
                return
        data = self._build_dataset(obj.data_key)
        if data is None:
            self._remove_actor(obj)
            return
        if obj.actor is None:
            self._render_object(obj, refresh_scalar_bar=False, prepare_dynamic=False)
            return
        try:
            data_show = self._prepared_display(obj, data)
            mapper = obj.actor.GetMapper()
            if self._is_volume_object(obj):
                # Select the scalar explicitly on each cached volume. Meshes
                # keep the PyVista mapper pipeline below for LUT colors.
                data_show.set_active_scalars(str(obj.scalars or "PC-MRA"), preference="point")
            elif obj.kind == ObjectKind.SEGMENTATION and obj.scalars:
                name = f"__autoflow_category_{obj.scalars}"
                if name in data_show.array_names:
                    data_show.set_active_scalars(name)
            # Preserve PyVista's active-scalar pipeline when swapping phases.
            # Raw VTK SetInputData leaves the mapper's scalar texture connected
            # to the previous dataset and renders much of the new mesh black.
            mapper.dataset = data_show
            if not obj.data_key.startswith("pathline_"):
                mapper.Update()
            if self._is_volume_object(obj):
                self._set_volume_opacity(obj, data_show)
                self._apply_interaction_mapper_quality(obj)
            elif (self.content_render_settings(obj.data_key) if self.is_content_render(obj) else None):
                mapper.scalar_range = self._volume_scalar_range(obj, data_show)
        except Exception:
            self.readd_object(obj, refresh_scalar_bar=False)

    def readd_object(self, obj, refresh_scalar_bar=True):
        self._remove_actor(obj)
        self._render_object(obj, refresh_scalar_bar=refresh_scalar_bar)

    def update_plane_geometry(self, uid, *, render=True):
        obj = self.workspace.scene_objects.get(uid)
        if obj is None or obj.kind != ObjectKind.PLANE:
            return False
        data = self._build_dataset(obj.data_key)
        if data is None:
            return False
        source = data
        data = self._transform_display_dataset(source, plane_key=obj.data_key)
        actors = [obj.actor, self._selected_plane_actors.get(uid)]
        if self._highlight_plane_uid == uid:
            actors.append(self._highlight_plane_actor)
        updated = False
        for actor in actors:
            if actor is None:
                continue
            try:
                mapper = actor.GetMapper()
                if actor is self._highlight_plane_actor:
                    mapper.dataset = self._plane_highlight_geometry(uid, source)
                elif actor is obj.actor:
                    mapper.dataset = data
                else:
                    rim = pv.lines_from_points(source.field_data["PlaneRim"], close=True)
                    mapper.dataset = self._transform_display_dataset(rim)
                mapper.Update()
                updated = True
            except Exception:
                continue
        if not updated and obj.actor is not None:
            self.readd_object(obj, refresh_scalar_bar=False)
            updated = True
        if render:
            try:
                self.request_render()
            except Exception:
                pass
        return updated

    def apply_object_properties(self, obj, *, render=True, refresh_scalar_bar=True):
        if self.is_content_render(obj):
            self._sync_content_widgets()
        self._sync_plane_highlight_visibility(obj)
        if obj.actor is None:
            self._render_object(obj, refresh_scalar_bar=refresh_scalar_bar)
            if render:
                self.request_render()
            return
        was_visible = False
        try:
            was_visible = bool(obj.actor.GetVisibility())
        except Exception:
            pass
        if obj.kind == ObjectKind.PLANE and self._object_visible_in_view(obj):
            self.update_plane_geometry(obj.uid, render=False)
        if self._uses_render_cycle(obj) and obj.visible and not was_visible:
            self._update_dynamic_object(obj)
        try:
            obj.actor.SetVisibility(1 if self._object_visible_in_view(obj) else 0)
        except Exception:
            pass
        if self._is_volume_object(obj):
            self._set_volume_opacity(obj)
            if refresh_scalar_bar:
                self._refresh_shared_scalar_bar(render=False)
            if render:
                try:
                    self.request_render()
                except Exception:
                    pass
            return
        if obj.data_key == "noise_region":
            self._set_noise_point_opacity(obj)
            if render:
                self.request_render()
            return
        try:
            prop = obj.actor.GetProperty()
            prop.SetOpacity(float(obj.opacity))
            prop.SetLineWidth(float(obj.line_width))
            prop.SetPointSize(float(obj.point_size))
            if obj.data_key.startswith("segmask_group_"):
                prop.SetRepresentationToWireframe()
                prop.SetLighting(False)
                prop.SetLineWidth(0.6)
            if obj.kind == ObjectKind.PLANE:
                prop.SetRepresentationToSurface()
                prop.SetLighting(False)
            if not obj.scalars and obj.color:
                prop.SetColor(*pv.Color(obj.color).float_rgb)
        except Exception:
            pass
        if refresh_scalar_bar:
            self._refresh_shared_scalar_bar(render=False)
        if render:
            try:
                self.request_render()
            except Exception:
                pass


    def plane_display_size(self):
        return plane_display_size(self.workspace)

    def _object_visible_in_view(self, obj):
        if not bool(obj.visible):
            return False
        if obj.kind == ObjectKind.PLANE:
            cfg = self.workspace.render_settings.get("plane_render_cfg", {}) or {}
            if cfg.get("selected_only", False):
                return obj.uid == self._highlight_plane_uid or obj.uid in self._selected_layer_uids
        return True

    def _sync_plane_highlight_visibility(self, obj):
        if obj.uid in self._selected_plane_actors:
            self._selected_plane_actors[obj.uid].SetVisibility(bool(obj.visible))
        if obj.uid == self._highlight_plane_uid and self._highlight_plane_actor is not None:
            self._highlight_plane_actor.SetVisibility(1 if self._object_visible_in_view(obj) else 0)

    def _refresh_plane_visibility(self):
        for obj in self.workspace.scene_objects.values():
            if obj.kind != ObjectKind.PLANE:
                continue
            if obj.actor is None and self._object_visible_in_view(obj):
                self._render_object(obj, refresh_scalar_bar=False)
            elif obj.actor is not None:
                if self._object_visible_in_view(obj) and not obj.actor.GetVisibility():
                    self.update_plane_geometry(obj.uid, render=False)
                self._apply_basic_properties_only(obj)

    def set_plane_display_settings(self, *, size_mm=None, selected_only=None, style=None, material=None, fit_lumen=None,
                                   show_inner_contour=None, inner_content=None, render=True):
        cfg = self.workspace.render_settings.setdefault("plane_render_cfg", {})
        if size_mm is not None:
            value = float(size_mm)
            if not np.isfinite(value) or not 1.0 <= value <= 200.0:
                raise ValueError("plane display size must be between 1 and 200 mm")
            cfg["plane_size_mm"] = value
            cfg["fit_lumen"] = False
        if fit_lumen is not None:
            cfg["fit_lumen"] = bool(fit_lumen)
        if style is not None:
            if style not in ("ring", "diamond", "square"):
                raise ValueError("unknown plane outline style")
            cfg["outline_style"] = style
        if material is not None:
            if material not in ("glass", "magnitude", "speed"):
                raise ValueError("Unknown plane material")
            cfg["material"] = material
        if show_inner_contour is not None:
            cfg["show_inner_contour"] = bool(show_inner_contour)
        if inner_content is not None:
            cfg["inner_content"] = inner_content
        if selected_only is not None:
            cfg["selected_only"] = bool(selected_only)
        if any(value is not None for value in (size_mm, style, material, fit_lumen, show_inner_contour, inner_content)):
            self.refresh_plane_materials()
        self._refresh_plane_visibility()
        if render:
            self.request_render()

    def refresh_plane_materials(self):
        for obj in self.workspace.scene_objects.values():
            if obj.kind == ObjectKind.PLANE and self._object_visible_in_view(obj):
                self.update_plane_geometry(obj.uid, render=False)

    def _refresh_secondary_plane_highlights(self):
        wanted = {uid for uid in self._selected_layer_uids if uid != self._highlight_plane_uid
                  and uid in self.workspace.scene_objects
                  and self.workspace.scene_objects[uid].kind == ObjectKind.PLANE
                  and self._object_visible_in_view(self.workspace.scene_objects[uid])}
        for uid in list(self._selected_plane_actors):
            if uid not in wanted:
                actor = self._selected_plane_actors.pop(uid)
                self._forget_front_prop(actor)
                if self._plane_overlay_renderer is not None:
                    self._plane_overlay_renderer.RemoveActor(actor)
                self.plotter.remove_actor(actor, render=False)
        for uid in wanted:
            obj = self.workspace.scene_objects[uid]
            data = self._build_dataset(obj.data_key)
            if data is None:
                continue
            rim = pv.lines_from_points(data.field_data["PlaneRim"], close=True)
            data = self._transform_display_dataset(rim)
            actor = self._selected_plane_actors.get(uid)
            if actor is None:
                actor = self.plotter.add_mesh(data,
                    color='cyan', line_width=6, style='wireframe', pickable=False,
                    name=f'__plane_selected_{uid}', render=False)
                self._selected_plane_actors[uid] = actor
                self._promote_overlay_actor(actor)
            else:
                actor.GetMapper().dataset = data
            actor.SetVisibility(bool(obj.visible))
            self._place_selected_prop(actor, uid, self._ensure_plane_overlay_renderer())

    def _plane_highlight_geometry(self, uid, data):
        from ..algorithms.paths import _determine_plane_forward
        ws = self.workspace
        index = _parse_indexed_data_key(ws.scene_objects[uid].data_key, "plane")
        plane = ws.planes[index]
        paths = ws.centerline_paths_smooth if len(ws.centerline_paths_smooth) else ws.centerline_paths
        path = paths[plane.path_index] if 0 <= plane.path_index < len(paths) else None
        sign, _, _, _ = _determine_plane_forward(plane, path, ws.path_info)
        direction = np.asarray(plane.normal, dtype=float) * sign
        direction /= max(np.linalg.norm(direction), 1e-12)
        side = np.cross(direction, np.eye(3)[int(np.argmin(np.abs(direction)))])
        side /= max(np.linalg.norm(side), 1e-12)
        center = np.asarray(plane.center) + np.asarray(ws.origin)
        scale = _PLANE_EDIT_DISPLAY_SCALE if plane.placement.get("_draft") else 1.0
        length = self.plane_display_size() * scale * 0.75
        tip = center + length * direction * .5
        head = tip - length * .22 * direction
        other_side = np.cross(direction, side)
        arrow = pv.PolyData(np.array([center - length * direction * .5, tip,
            head + length * .10 * side, head - length * .10 * side,
            head + length * .10 * other_side, head - length * .10 * other_side]))
        arrow.lines = np.array([2,0,1,2,1,2,2,1,3,2,1,4,2,1,5])
        rim = pv.lines_from_points(data.field_data["PlaneRim"], close=True)
        return self._transform_display_dataset(rim.merge(arrow))

    def highlight_plane(self, uid):
        self._remove_plane_highlight()
        self._highlight_plane_uid = uid
        self._refresh_secondary_plane_highlights()
        self._refresh_plane_visibility()
        if uid is None:
            try:
                self.request_render()
            except Exception:
                pass
            return
        obj = self.workspace.scene_objects.get(uid)
        if obj is None or obj.kind != ObjectKind.PLANE:
            self._highlight_plane_uid = None
            return
        data = self._build_dataset(obj.data_key)
        if data is None:
            return
        data = self._plane_highlight_geometry(uid, data)
        try:
            self._highlight_plane_actor = self.plotter.add_mesh(
                data, color="#ffba57", opacity=0.95, line_width=3,
                style="wireframe", name="__plane_highlight__")
            self._promote_overlay_actor(self._highlight_plane_actor)
            self._sync_plane_highlight_visibility(obj)
        except Exception:
            self._highlight_plane_actor = None
        try:
            self.request_render()
        except Exception:
            pass

    def highlight_path(self, uid):
        self._remove_path_highlight()
        self._highlight_path_uid = uid
        if uid is None:
            try:
                self.request_render()
            except Exception:
                pass
            return
        obj = self.workspace.scene_objects.get(uid)
        if obj is None or obj.kind != ObjectKind.BRANCH:
            self._highlight_path_uid = None
            return
        data = self._build_dataset(obj.data_key)
        if data is None:
            return
        data = self._transform_display_dataset(data)
        try:
            self._highlight_path_actor = self.plotter.add_mesh(
                data, color="magenta", opacity=1.0, line_width=8,
                render_lines_as_tubes=True,
                name="__path_highlight__")
            self._promote_overlay_actor(self._highlight_path_actor)
        except Exception:
            self._highlight_path_actor = None
        try:
            self.request_render()
        except Exception:
            pass

    def show_forks_for_path(self, path_idx):
        self._clear_fork_and_context_actors()
        if int(path_idx) < 0:
            try:
                self.request_render()
            except Exception:
                pass
            return
        org = np.asarray(self.workspace.origin, dtype=float).reshape(3)
        pts = []
        incoming_ids = set()
        outgoing_ids = set()
        if 0 <= int(path_idx) < len(self.workspace.path_info):
            info = self.workspace.path_info[int(path_idx)]
            incoming_ids.update(int(x) for x in info.get("incoming_path_ids", []))
            outgoing_ids.update(int(x) for x in info.get("outgoing_path_ids", []))
        for fork in self.workspace.forks:
            if int(path_idx) in fork.get("left", []) or int(path_idx) in fork.get("right", []):
                pts.append(np.asarray(fork.get("crosspoint", [0.0, 0.0, 0.0]), dtype=float) + org)
                incoming_ids.update(int(x) for x in fork.get("left", []) if int(x) != int(path_idx))
                outgoing_ids.update(int(x) for x in fork.get("right", []) if int(x) != int(path_idx))
        incoming_ids.discard(int(path_idx))
        outgoing_ids.discard(int(path_idx))
        for pid, color in [(sorted(incoming_ids), "deepskyblue"), (sorted(outgoing_ids), "orange")]:
            for idx in pid:
                if not (0 <= int(idx) < len(self.workspace.centerline_paths_smooth)):
                    continue
                poly = _path_polydata(self.workspace.centerline_paths_smooth[int(idx)], org)
                if poly is None:
                    continue
                poly = self._transform_display_dataset(poly)
                try:
                    actor = self.plotter.add_mesh(
                        poly, color=color, opacity=1.0, line_width=8,
                        render_lines_as_tubes=True,
                        name=f"__path_context_{color}_{int(idx)}__")
                    self._promote_overlay_actor(actor)
                    self._context_path_actors.append(actor)
                except Exception:
                    pass
        if pts:
            try:
                poly = pv.PolyData(np.asarray(pts, dtype=float).reshape(-1, 3))
                poly = self._transform_display_dataset(poly)
                self._highlight_fork_actor = self.plotter.add_mesh(
                    poly, color="magenta", point_size=22, render_points_as_spheres=True,
                    name="__fork_highlight__")
                self._promote_overlay_actor(self._highlight_fork_actor)
            except Exception:
                self._highlight_fork_actor = None
        try:
            self.request_render()
        except Exception:
            pass

    def _remove_plane_highlight(self):
        if self._highlight_plane_actor is not None:
            self._forget_front_prop(self._highlight_plane_actor)
            if self._plane_overlay_renderer is not None:
                try:
                    self._plane_overlay_renderer.RemoveActor(self._highlight_plane_actor)
                except Exception:
                    pass
            try:
                self.plotter.remove_actor(self._highlight_plane_actor)
            except Exception:
                try:
                    self.plotter.renderer.RemoveActor(self._highlight_plane_actor)
                except Exception:
                    pass
        self._highlight_plane_actor = None
        self._highlight_plane_uid = None

    def _remove_path_highlight(self):
        if self._highlight_path_actor is not None:
            self._forget_front_prop(self._highlight_path_actor)
            if self._plane_overlay_renderer is not None:
                try:
                    self._plane_overlay_renderer.RemoveActor(self._highlight_path_actor)
                except Exception:
                    pass
            try:
                self.plotter.remove_actor(self._highlight_path_actor)
            except Exception:
                try:
                    self.plotter.renderer.RemoveActor(self._highlight_path_actor)
                except Exception:
                    pass
        self._highlight_path_actor = None
        self._highlight_path_uid = None
        self._clear_fork_and_context_actors()

    def _clear_fork_and_context_actors(self):
        if self._highlight_fork_actor is not None:
            if self._plane_overlay_renderer is not None:
                try:
                    self._plane_overlay_renderer.RemoveActor(self._highlight_fork_actor)
                except Exception:
                    pass
            try:
                self.plotter.remove_actor(self._highlight_fork_actor)
            except Exception:
                try:
                    self.plotter.renderer.RemoveActor(self._highlight_fork_actor)
                except Exception:
                    pass
        self._highlight_fork_actor = None
        for actor in list(self._context_path_actors):
            if actor is not None:
                if self._plane_overlay_renderer is not None:
                    try:
                        self._plane_overlay_renderer.RemoveActor(actor)
                    except Exception:
                        pass
                try:
                    self.plotter.remove_actor(actor)
                except Exception:
                    try:
                        self.plotter.renderer.RemoveActor(actor)
                    except Exception:
                        pass
        self._context_path_actors = []
        try:
            self.plotter.remove_actor("__fork_highlight__")
        except Exception:
            pass
        try:
            renderer = self.plotter.renderer
            actors_to_remove = []
            it = renderer.GetActors()
            it.InitTraversal()
            for _ in range(it.GetNumberOfItems()):
                a = it.GetNextItem()
                if a is not None:
                    try:
                        name = a.GetObjectName() if hasattr(a, "GetObjectName") else ""
                        if name and ("__path_context_" in name or "__fork_highlight__" in name):
                            actors_to_remove.append(a)
                    except Exception:
                        pass
            for a in actors_to_remove:
                try:
                    renderer.RemoveActor(a)
                except Exception:
                    pass
        except Exception:
            pass


    def _promote_overlay_actor(self, actor):
        if actor is None:
            return
        try:
            actor.PickableOff()
        except Exception:
            pass
        try:
            prop = actor.GetProperty()
            prop.SetLighting(False)
        except Exception:
            pass
        self._move_actor_to_plane_overlay(actor)
        self._place_selected_highlights()

    def refresh_plane_labels(self):
        pass

    def remove_all_plane_labels(self):
        pass

    def _detach_actor(self, actor):
        """Remove an actor from every renderer that can own a scene object."""
        if actor is not None:
            self._forget_front_prop(actor)
            if self._plane_overlay_renderer is not None:
                try:
                    self._plane_overlay_renderer.RemoveActor(actor)
                except Exception:
                    pass
            try:
                self.plotter.remove_actor(actor, render=False)
            except Exception:
                try:
                    self.plotter.renderer.RemoveActor(actor)
                except Exception:
                    pass

    def _remove_actor(self, obj):
        if self._content_widget_uid == obj.uid:
            self._clear_content_widgets()
        self._detach_actor(obj.actor)
        self._detach_actor(getattr(obj, "label_actor", None))
        self._tracked_actors.pop(obj.uid, None)
        obj.actor = None
        obj.label_actor = None

    def _render_object(self, obj, refresh_scalar_bar=True, *, prepare_dynamic=True):
        if (prepare_dynamic and self._uses_render_cycle(obj) and self.prepare_cycle_task
                and not self.prepare_render_cycles([obj])):
            return
        if not self._object_visible_in_view(obj):
            if obj.actor is not None:
                try:
                    obj.actor.SetVisibility(0)
                except Exception:
                    pass
            if refresh_scalar_bar:
                self._refresh_shared_scalar_bar(render=False)
            return
        data = self._build_dataset(obj.data_key)
        if data is None:
            self._remove_actor(obj)
            if refresh_scalar_bar:
                self._refresh_shared_scalar_bar(render=False)
            return
        if obj.actor is not None:
            self._remove_actor(obj)
        kwargs = self._mesh_kwargs(obj, data)
        try:
            data_show = self._prepared_display(obj, data)
            if self._is_volume_object(obj):
                obj.actor = self.plotter.add_volume(data_show, name=obj.uid, **kwargs)
                try:
                    obj.actor.PickableOff()
                except Exception:
                    pass
                self._set_volume_opacity(obj, data_show)
            else:
                obj.actor = self.plotter.add_mesh(data_show, name=obj.uid, **kwargs)
                if obj.kind == ObjectKind.PLANE:
                    self._move_actor_to_plane_overlay(obj.actor)
            self._tracked_actors[obj.uid] = obj.actor
            self._apply_interaction_mapper_quality(obj)
            self._apply_basic_properties_only(obj)
            self._place_selected_object(obj)
        except Exception as e:
            self.logger(f"Render failed: {obj.name}: {type(e).__name__}: {e}")
        if refresh_scalar_bar:
            self._refresh_shared_scalar_bar(preferred_uid=obj.uid if obj.visible else None, render=False)

    def _apply_basic_properties_only(self, obj):
        if self.is_content_render(obj):
            self._sync_content_widgets()
        self._sync_plane_highlight_visibility(obj)
        try:
            obj.actor.SetVisibility(1 if self._object_visible_in_view(obj) else 0)
        except Exception:
            pass
        if self._is_volume_object(obj):
            self._set_volume_opacity(obj)
            return
        if obj.data_key == "noise_region":
            self._set_noise_point_opacity(obj)
            return
        try:
            prop = obj.actor.GetProperty()
            prop.SetOpacity(float(obj.opacity))
            prop.SetLineWidth(float(obj.line_width))
            prop.SetPointSize(float(obj.point_size))
            if obj.data_key.startswith("segmask_group_"):
                prop.SetRepresentationToWireframe()
                prop.SetLighting(False)
                prop.SetLineWidth(0.6)
            if obj.kind == ObjectKind.PLANE:
                prop.SetRepresentationToSurface()
                prop.SetLighting(False)
        except Exception:
            pass

    def _mesh_kwargs(self, obj, data):
        if obj.kind == ObjectKind.PLANE and 'PlaneRGBA' in data.point_data:
            return dict(scalars='PlaneRGBA', rgba=True, lighting=False, show_scalar_bar=False,
                        opacity=float(obj.opacity), line_width=obj.line_width, render=False, reset_camera=False)
        if obj.data_key.startswith('pathline_') and 'PathlineRGBA' in data.point_data and not obj.scalars:
            return dict(pathline_render_kwargs(data, point_size=obj.point_size, line_width=obj.line_width),
                        opacity=float(obj.opacity), render=False, reset_camera=False)
        anatomy = (self.content_render_settings(obj.data_key) if self.is_content_render(obj) else None)
        if anatomy and anatomy["mode"] == "slices":
            # An explicit LUT uses byte alpha, not normalized 0–1 values.
            lut = np.full(256, 255, dtype=np.uint8)
            lo, hi = self._volume_scalar_range(obj, data)
            levels = np.linspace(lo, hi, 256)
            if lo < 0:
                lut[np.abs(levels) <= anatomy["threshold"] * max(abs(lo), abs(hi))] = 0
            else:
                lut[levels <= lo + (hi - lo) * anatomy["threshold"]] = 0
            return dict(scalars=obj.scalars, cmap=obj.cmap, clim=self._volume_scalar_range(obj, data),
                        opacity=lut, lighting=False, show_scalar_bar=False, render=False, reset_camera=False)
        if obj.data_key == 'tke_volume' and self._is_volume_object(obj):
            kwargs = metric_volume_kwargs(self.workspace, obj.data_key, self._volume_scalar_range(obj, data))
            return dict(kwargs, scalars='TKE', mapper=self._volume_mapper_name(),
                        show_scalar_bar=False, render=False, reset_camera=False)
        if obj.data_key == 'noise_region':
            weights = np.asarray(data['Noise mask'], dtype=float)
            rgba = np.zeros((data.n_points, 4), dtype=np.uint8)
            rgba[:, :3] = pv.Color(obj.color or '#ff0000').int_rgb
            rgba[:, 3] = np.rint(255 * np.clip(weights * obj.opacity, 0.0, 1.0)).astype(np.uint8)
            data.point_data['Noise RGBA'] = rgba
            return dict(scalars='Noise RGBA', rgba=True, opacity=1.0,
                        point_size=float(obj.point_size), render_points_as_spheres=False,
                        lighting=False, show_scalar_bar=False, render=False, reset_camera=False)
        if self._is_volume_object(obj):
            return {
                "scalars": str(obj.scalars or "PC-MRA"),
                "cmap": str(obj.cmap or "gray"),
                "clim": self._volume_scalar_range(obj, data),
                "opacity": "linear",
                "ambient": 0.35,
                "diffuse": 0.65,
                "specular": 0.05,
                "specular_power": 8.0,
                "shade": False,
                "blending": anatomy["mode"] if anatomy else "composite",
                "mapper": self._volume_mapper_name(),
                "opacity_unit_distance": max(float(np.mean(np.asarray(self.workspace.resolution, dtype=float))), 0.1),
                "show_scalar_bar": False,
                "render": False,
                "reset_camera": False,
            }
        kw = {"opacity": float(obj.opacity), "show_scalar_bar": False, "render": False, "reset_camera": False}
        use_scalars = False
        if obj.scalars:
            if hasattr(data, "point_data") and obj.scalars in data.point_data:
                use_scalars = True
            if hasattr(data, "cell_data") and obj.scalars in data.cell_data:
                use_scalars = True
        if use_scalars:
            category_metadata = self._segmentation_category_metadata(obj, data)
            if category_metadata is None:
                kw["scalars"] = obj.scalars
                kw["cmap"] = (metric_colormap(self.workspace, obj.data_key, obj.cmap)
                              if obj.data_key in METRIC_DATA_KEYS else obj.cmap)
            else:
                display_name, labels = category_metadata
                kw["scalars"] = display_name
                label_names = getattr(self.workspace.segmentation, "label_names", {})
                label_colors = getattr(self.workspace.segmentation, "label_colors", {})
                kw["categories"] = True
                kw["n_colors"] = max(2, len(labels))
                kw["clim"] = (0, max(1, len(labels) - 1))
                kw["annotations"] = {
                    float(index): str(label_names.get(str(label), f"Label {label}"))
                    for index, label in enumerate(labels)
                }
                colors = [label_colors.get(str(label), "") for label in labels]
                kw["cmap"] = colors if colors and all(colors) else obj.cmap
            clim = self._resolved_object_clim(obj)
            if clim is not None and category_metadata is None:
                kw["clim"] = clim
        else:
            kw["color"] = obj.color
        kw.update(surface_style(quantitative=use_scalars and obj.kind != ObjectKind.SEGMENTATION, workspace=self.workspace))
        if obj.data_key.startswith("segmask_group_"):
            kw.update(style="wireframe", lighting=False, smooth_shading=False, line_width=0.6)
        if obj.data_key == "pwv_planes":
            kw["show_edges"] = True
            kw["edge_color"] = "black"
            kw["line_width"] = max(float(obj.line_width), 2.0)
            return kw
        if obj.kind.value in ("Skeleton", "Aux"):
            kw["render_points_as_spheres"] = True
            kw["point_size"] = obj.point_size
        if obj.kind.value in ("Graph", "Branch", "Flow", "Aux"):
            kw["line_width"] = obj.line_width
            kw["render_lines_as_tubes"] = True
        if obj.data_key.startswith("pathline_") and (getattr(data, "n_lines", 0) == 0 or self.workspace.streamline_params.pathline_display_style in {"particles", "trails"}):
            kw["render_points_as_spheres"] = True
            kw["point_size"] = max(float(obj.point_size), 1.0)
        if obj.kind == ObjectKind.FLOW and use_scalars:
            # Quantitative streamline colors must match the scalar bar instead
            # of being darkened by the tube surface orientation.
            kw["lighting"] = False
        if obj.kind == ObjectKind.PLANE:
            kw["style"] = "wireframe"
            kw["lighting"] = False
            kw["line_width"] = max(float(obj.line_width), 4.0)
        return kw

    def _resolved_object_clim(self, obj):
        if obj.clim is not None:
            return tuple(obj.clim)
        if obj.data_key != "streamlines_live" or obj.scalars != "Velocity":
            return None
        ws = self.workspace
        flow = ws.flow_raw
        region = ws.streamline_params.seed_region
        from .streamline_jobs import streamline_segmentation
        mask = streamline_segmentation(ws) if region == "segmentation" else None
        if region == "noise_free":
            mask = ws.pcmra_render_mask
        key = (id(flow), id(mask), ws.segmentation.revision if region == "segmentation" else None)
        clim = self._automatic_clim_cache.get(key)
        if clim is None:
            clim = automatic_streamline_clim(flow, mask)
            self._automatic_clim_cache[key] = clim
        return clim

    def layer_control_range(self, obj, data):
        if obj.data_key == "pcmra_volume":
            return self._volume_scalar_range(obj, data, respect_clim=False)
        if data is None or not obj.scalars:
            return None
        values = None
        if obj.scalars in getattr(data, "point_data", {}):
            values = np.asarray(data.point_data[obj.scalars], dtype=float)
        elif obj.scalars in getattr(data, "cell_data", {}):
            values = np.asarray(data.cell_data[obj.scalars], dtype=float)
        if values is None:
            return None
        finite = values[np.isfinite(values)]
        if finite.size == 0:
            return None
        low = float(np.min(finite))
        high = float(np.percentile(finite, 99.5))
        if not np.isfinite(high) or high <= low:
            high = float(np.max(finite))
        return (low, high if high > low else low + 1.0)

    def _prepared_display(self, obj, data):
        cycle = self._render_cycles.get(obj.data_key)
        if cycle is not None and cycle[1] is not None:
            frame = cycle[1][self.workspace.current_t]
            if frame.raw is data:
                if frame.preview is not None and self._streamline_interaction_preview(obj, data):
                    return frame.preview
                return frame.display
        if not self._building_cycle:
            self._segmentation_category_metadata(obj, data)
        return self._transform_display_dataset(self._display_dataset(obj, data),
                                               plane_key=obj.data_key if obj.kind == ObjectKind.PLANE else None)

    def _cycle_key(self, obj):
        ws = self.workspace
        key = obj.data_key
        if self.is_content_render(obj):
            cfg = self.content_render_settings(key)
            geometry = (tuple(cfg['planes']), tuple(cfg['positions'])) if cfg['mode'] == 'slices' else ()
            source = (geometry,
                      self._ensure_content_source().frame_source_key(cfg['content'], cfg.get('plane_index')))
            if key == "pcmra_volume":
                source += (id(ws.pcmra_render_mask), id(ws.pcmra_render_weight))
        elif key == "streamlines_live":
            from .streamline_jobs import _context
            params = ws.streamline_params
            return (_context(ws), params.display_style, params.display_min_speed_cm_s,
                    obj.scalars, obj.tube_radius, tuple(self._display_axis_signs))
        elif key.startswith("pathline_"):
            from ..core.plane_state import plane_signature
            idx = _parse_indexed_data_key(key, "pathline")
            geometry = plane_signature(ws.planes[idx]) if idx is not None and 0 <= idx < len(ws.planes) else None
            p = ws.streamline_params
            source = (geometry, ws.rr, p.pathline_display_style, p.pathline_trail_duration_ms,
                      p.pathline_display_min_speed_cm_s, p.pathline_visible_seed_fraction,
                      p.pathline_trail_length_mm, p.pathline_head_style, p.pathline_arrow_length_mm,
                      p.pathline_color_mode, tuple((t, id(mesh)) for t, mesh in ws.pathline_cache.get(idx, {}).items()),
                      pathline_fixed_color(ws, idx) if idx is not None else None)
        elif key == "derived_streamlines_live":
            source = tuple(id(mesh) for mesh in (ws.derived.streamlines or []))
        elif key in {"phase_wrap_mask", "phase_wrap_count"}:
            source = id((ws.phase_unwrap_result or {}).get(key.removeprefix('phase_')))
        elif key == "noise_region":
            threshold = (ws.noise_removal_result or {}).get('magnitude_threshold')
            source = (id(ws.pcmra_render_mask), id(ws.mag_raw), threshold)
        elif key == "segmask_raw_surface":
            source = (id(ws.segmask_raw), ws.segmentation.revision, ws.segmentation.active_source,
                      ws.segmentation.surface_grid_3d)
        elif key == "segmask_pre_surface":
            source = (id(ws.segmask_labels), id(ws.segmentation_analysis_labels),
                      ws.segmentation.revision, ws.segmentation.surface_grid_3d)
        elif key in METRIC_DATA_KEYS:
            source = metric_display_source_key(ws, key)
        else:
            source = ws.analysis_revision
        return (ws.time_count(), obj.scalars, obj.tube_radius,
                tuple(ws.resolution), tuple(ws.origin), tuple(self._display_axis_signs), source)

    def prepared_report_pathlines(self):
        """Read-only patient-space display meshes for this workspace revision."""
        from ..report_review_evidence import pathline_frame_settings

        ws = self.workspace
        # These two GUI modes attach additional colour or lifetime scalars.
        # Keep the report's existing offline representation for these modes.
        if ws.streamline_params.pathline_color_mode in {"direction", "lifetime"}:
            return {}
        ready = {}
        for obj in ws.scene_objects.values():
            index = _parse_indexed_data_key(obj.data_key, "pathline")
            if index is None or index not in ws.active_pathline_plane_indices:
                continue
            cycle = self._render_cycles.get(obj.data_key)
            if cycle is None or cycle[1] is None or cycle[0] != self._cycle_key(obj):
                continue
            tracks = ws.pathline_cache.get(index, {})
            launch, raw = next(iter(tracks.items()), (None, None))
            if raw is not None and "PathlinePhase" in raw.point_data and len(cycle[1]) == ws.time_count():
                settings = pathline_frame_settings(ws, launch, pathline_fixed_color(ws, index))
                ready[index] = (raw, settings, tuple(frame.raw for frame in cycle[1]))
        return ready

    @staticmethod
    def _uses_render_cycle(obj):
        # Plane material follows the displayed phase, including in older saved scenes.
        return obj.dynamic and obj.kind != ObjectKind.PLANE

    def unprepared_visible_layers(self):
        if self.prepare_cycle_task is None:
            return []
        missing = []
        for obj in self.workspace.scene_objects.values():
            if self._uses_render_cycle(obj) and obj.visible:
                cycle = self._render_cycles.get(obj.data_key)
                if cycle is None or cycle[1] is None or cycle[0] != self._cycle_key(obj):
                    missing.append(obj.name)
        return missing

    def prepare_render_cycles(self, objects, *, retry=False):
        if self.prepare_cycle_task is None or self._preparing_cycles:
            return True
        objects = tuple(obj for obj in objects if self._uses_render_cycle(obj))
        targets = []
        for obj in objects:
            stamp = self._cycle_key(obj)
            old = self._render_cycles.get(obj.data_key)
            if old is None or old[0] != stamp or (retry and old[1] is None):
                targets.append((obj, stamp))
        if not targets:
            return all(self._render_cycles[o.data_key][1] is not None for o in objects)

        from ..task_control import check_cancelled
        from .streamline_jobs import streamline_requests
        ws = self.workspace
        prepares_streamlines = any(obj.data_key == "streamlines_live" for obj, _ in targets)
        manager = streamline_requests(ws) if prepares_streamlines else None
        reuse_streamlines = manager is not None and manager.cache_is_current()
        def prepare(progress, log):
            snapshot = ws.copy_for_task()
            worker = SceneController(None, snapshot, log)
            worker._building_cycle = True
            snapshot._cycle_projection_cache = {}
            worker._display_axis_signs = self._display_axis_signs.copy()
            worker._display_center = self._display_center
            worker.adopt_segmentation_cache(self.segmentation_cache())
            worker._automatic_clim_cache.update(self._automatic_clim_cache)
            ready = {}
            count = max(1, ws.time_count())
            launch_phase = snapshot.current_t
            for index, (obj, stamp) in enumerate(targets):
                display_obj = snapshot.scene_objects[obj.uid]
                if obj.data_key == "streamlines_live":
                    if not reuse_streamlines:
                        snapshot.streamline_cache.clear()
                    worker._trace_streamline_cycle(count, launch_phase, progress)
                    worker._resolved_object_clim(obj)
                plane_index = _parse_indexed_data_key(obj.data_key, "pathline")
                if (plane_index is not None and snapshot.streamline_params.pathline_seed_region == "contour"
                        and not snapshot.pathline_cache.get(plane_index)):
                    snapshot.current_t = launch_phase
                    worker._get_pathline_mesh(plane_index, launch_phase)
                frames = []
                by_dataset = {}
                for phase in range(count):
                    check_cancelled()
                    snapshot.current_t = phase
                    progress(dict(stage="prepare_3d", current=index*count+phase+1,
                                  total=len(targets)*count, message=f"{obj.name}: phase {phase+1}/{count}"))
                    raw = worker._build_dataset(obj.data_key)
                    if id(raw) not in by_dataset:
                        display = worker._prepared_display(display_obj, raw) if raw is not None else None
                        limits = worker.layer_control_range(display_obj, raw) if raw is not None else None
                        window = (worker._volume_scalar_range(display_obj, raw, respect_clim=False)
                                  if raw is not None and (worker._is_volume_object(display_obj) or worker.is_content_render(display_obj)) else None)
                        preview = (worker._transform_display_dataset(raw) if raw is not None and obj.data_key == "streamlines_live"
                                   and display is not raw and obj.tube_radius > 0 else None)
                        by_dataset[id(raw)] = _PreparedFrame(raw, display, limits, window, preview)
                    frames.append(by_dataset[id(raw)])
                    if raw is not None and phase + 1 < count:
                        from ..core.resources import memory_budget_bytes
                        headroom = memory_budget_bytes(1.0)
                        frame_bytes = raw.GetActualMemorySize() * 1024
                        if headroom is not None and frame_bytes * 2 > headroom:
                            raise MemoryError(f"Insufficient memory for the remaining {obj.name} phases")
                categories = worker._prepare_cycle_categories(obj, frames)
                ready[obj.data_key] = (stamp, frames, categories)
            del snapshot._cycle_projection_cache
            return ready, snapshot, worker._automatic_clim_cache
        self._preparing_cycles = True
        try:
            only_streamlines = prepares_streamlines and len(targets) == 1
            title = "Generate Streamlines" if only_streamlines else "Prepare 3D View"
            message = "Integrating all cardiac phases…" if only_streamlines else "Preparing all cardiac phases…"
            ready, snapshot, clims = self.prepare_cycle_task(title, message, prepare)
            if hasattr(snapshot, "_metric_display_geometry_cache"):
                ws._metric_display_geometry_cache = snapshot._metric_display_geometry_cache
            for obj, _ in targets:
                index = _parse_indexed_data_key(obj.data_key, "pathline")
                if index is not None and not ws.pathline_cache.get(index) and snapshot.pathline_cache.get(index):
                    ws.pathline_cache[index] = snapshot.pathline_cache[index]
                    if index in snapshot.pathline_seed_cache:
                        ws.pathline_seed_cache[index] = snapshot.pathline_seed_cache[index]
                    ready[obj.data_key] = (self._cycle_key(obj), *ready[obj.data_key][1:])
            self._render_cycles.update(ready)
            if "streamlines_live" in ready:
                ws.streamline_cache.clear()
                ws.streamline_cache.update(snapshot.streamline_cache)
                manager.adopt_current_cache()
                self._automatic_clim_cache.update(clims)
                ws.input_state.metadata.setdefault("flow_seed_counts", {}).update(
                    snapshot.input_state.metadata.get("flow_seed_counts", {}))
            return all(self._render_cycles[o.data_key][1] is not None for o in objects)
        except Exception as exc:
            for obj, stamp in targets:
                self._render_cycles[obj.data_key] = (stamp, None)
                if obj.actor is not None:
                    self._remove_actor(obj)
            self.logger(f"3D frames were not prepared: {exc}. Regenerate the layer before playback.")
            return False
        finally:
            self._preparing_cycles = False

    def _trace_streamline_cycle(self, count, launch_phase, progress):
        from os import cpu_count
        from ..core.resources import bounded_workers, memory_budget_bytes
        from ..task_control import current_cancellation_token, task_scope
        from .streamline_jobs import streamline_arguments

        ws = self.workspace
        phases = [phase for phase in range(count) if phase not in ws.streamline_cache]
        if not phases:
            return
        token = current_cancellation_token()
        limit = 4 if ws.streamline_params.integration_backend == "vtk" else 2
        scratch_bytes = int(np.prod(ws.flow_raw.shape[:3])) * 256
        workers = bounded_workers(min(len(phases), cpu_count() or 1, limit), scratch_bytes)

        def trace(phase):
            with task_scope(token):
                args, kwargs = streamline_arguments(ws, phase)
                return generate_streamlines_at_t(*args, **kwargs, return_seed_count=True)

        with ThreadPoolExecutor(max_workers=workers) as pool:
            pending = {pool.submit(trace, phase): phase for phase in phases}
            try:
                for index, future in enumerate(as_completed(pending), 1):
                    phase = pending[future]
                    mesh, seed_count = future.result()
                    ws.streamline_cache[phase] = mesh
                    if phase == launch_phase:
                        ws.input_state.metadata.setdefault("flow_seed_counts", {})["streamlines"] = (
                            f"Phase {phase + 1}: {seed_count:,}")
                    headroom = memory_budget_bytes(1.0)
                    if (mesh is not None and index < len(phases) and headroom is not None
                            and mesh.GetActualMemorySize()*2048 > headroom):
                        raise MemoryError("Insufficient memory for the remaining streamline phases")
                    progress(dict(stage="trace_streamlines", current=index, total=len(phases),
                                  message=f"Integrating streamlines: {index}/{len(phases)} phases"))
            finally:
                for future in pending:
                    future.cancel()

    def _display_dataset(self, obj, data):
        if obj.data_key == "wss_surface_live":
            key = (obj.data_key, id(data), "wss_display")
            if key not in self._display_mesh_cache:
                self._display_mesh_cache[key] = wss_display_surface(data)
            return self._display_mesh_cache[key]
        if not (
            obj.tube_radius > 0
            and hasattr(data, "tube")
            and obj.kind.value in ("Graph", "Branch", "Flow", "Metric", "Skeleton")
        ):
            return data
        # Keep live streamlines as lightweight polylines.  ``PolyData.tube``
        # expands every trajectory into a large triangle mesh before VTK can
        # render it; camera interaction then has to redraw that mesh on every
        # mouse move.  ``_mesh_kwargs`` already enables VTK line tubes for the
        # flow actor, which preserves the rounded appearance without the
        # heavy CPU-side geometry expansion.
        if str(getattr(obj, "data_key", "")) == "streamlines_live":
            if self.workspace.streamline_params.display_style == "lines":
                return data
            if self._streamline_interaction_preview(obj, data):
                self._interaction_flow_uids.add(obj.uid)
                return data
        if str(getattr(obj, "data_key", "")).startswith("pathline_") and self.workspace.streamline_params.pathline_display_style in {"particles", "trails"}:
            return data
        key = (str(obj.data_key), id(data), float(obj.tube_radius), str(obj.scalars or ""))
        cached = self._display_mesh_cache.get(key)
        if cached is None:
            source = data
            if obj.data_key == "streamlines_live":
                # Auxiliary integration/vector arrays are retained in the
                # scientific polyline cache, not expanded onto every tube
                # vertex. Keep only arrays needed for this actor's colors.
                source = data.copy(deep=False)
                for attributes in (source.point_data, source.cell_data):
                    for name in list(attributes):
                        if name != obj.scalars:
                            del attributes[name]
            cached = source.tube(radius=float(obj.tube_radius))
            cached._flow_display_source = data
            self._display_mesh_cache[key] = cached
        return cached

    @staticmethod
    def _prepare_cycle_categories(obj, frames):
        if obj.kind != ObjectKind.SEGMENTATION or not obj.scalars:
            return None
        # A label may disappear for a phase. Use the same LUT indices for
        # every phase, including display meshes transformed to the view axes.
        meshes = {id(mesh): mesh for frame in frames
                  for mesh in (frame.raw, frame.display) if mesh is not None}
        attributes = [attrs for mesh in meshes.values() for attrs in (mesh.point_data, mesh.cell_data)
                      if obj.scalars in attrs]
        labels = sorted({int(i) for attrs in attributes for i in np.unique(attrs[obj.scalars]) if np.isfinite(i)})
        if not labels:
            return None
        name = f"__autoflow_category_{obj.scalars}"
        lut = np.asarray(labels)
        for attrs in attributes:
            attrs[name] = np.searchsorted(lut, attrs[obj.scalars]).astype(np.int32)
        return name, labels

    def _segmentation_category_metadata(self, obj, data):
        if obj.kind != ObjectKind.SEGMENTATION or not obj.scalars:
            return None
        cycle = self._render_cycles.get(obj.data_key)
        if cycle and cycle[1] and cycle[2] is not None:
            return cycle[2]
        association = None
        if hasattr(data, "point_data") and obj.scalars in data.point_data:
            association = data.point_data
        elif hasattr(data, "cell_data") and obj.scalars in data.cell_data:
            association = data.cell_data
        if association is None:
            return None
        scalar_values = np.asarray(association[obj.scalars])
        labels = sorted(int(value) for value in np.unique(scalar_values) if np.isfinite(value))
        if not labels:
            return None
        display_name = f"__autoflow_category_{obj.scalars}"
        association[display_name] = np.searchsorted(
            np.asarray(labels, dtype=np.int64), scalar_values.astype(np.int64)
        ).astype(np.int16, copy=False)
        return display_name, labels

    def _scalar_bar_args_for_object(self, obj):
        settings = getattr(self.workspace, "render_settings", {}) or {}
        args = scalar_bar_args(
            obj.scalar_bar_title, obj.scalar_bar_cfg,
            settings.get("shared_colorbar_bar_cfg"), self.plotter.background_color, workspace=self.workspace,
        )
        if obj.data_key == "pressure_gradient_volume":
            args["title"] = str(args["title"]).replace("(Pa/m)", "(kPa/m)")
            if args.get("fmt") == "%.0f":
                args["fmt"] = "%.3g"
        if obj.kind == ObjectKind.SEGMENTATION:
            args["n_labels"] = 0
        return args

    def _object_can_drive_scalar_bar(self, obj):
        render_settings = getattr(self.workspace, "render_settings", {}) or {}
        if not bool(render_settings.get("shared_colorbar_show", True)):
            return False
        if obj is None or not bool(obj.visible) or not bool(obj.show_scalar_bar) or not obj.scalars:
            return False
        actor = getattr(obj, "actor", None)
        if actor is None:
            return False
        try:
            return actor.GetMapper() is not None
        except Exception:
            return False

    def _clear_shared_scalar_bar(self, render=False):
        self._clear_hud_scalar_bars()
        try:
            scalar_bars = getattr(self.plotter, "scalar_bars", None)
            titles = list(scalar_bars.keys()) if scalar_bars is not None else []
        except Exception:
            titles = []
        removed = False
        for title in titles:
            try:
                self.plotter.remove_scalar_bar(title=title, render=False)
                removed = True
            except Exception:
                pass
        if not titles:
            try:
                self.plotter.remove_scalar_bar(render=False)
                removed = True
            except Exception:
                pass
        if removed:
            self._active_scalar_bar_uid = None
        if render:
            try:
                self.request_render()
            except Exception:
                pass

    def select_scalar_bar_object(self, uid):
        self._selected_scalar_bar_uid = uid
        self._refresh_shared_scalar_bar(render=False)

    def _select_scalar_bar_object(self, preferred_uid=None):
        selected = self.workspace.scene_objects.get(getattr(self, '_selected_scalar_bar_uid', None))
        if self._object_can_drive_scalar_bar(selected):
            return selected
        if preferred_uid is not None:
            preferred = self.workspace.scene_objects.get(preferred_uid)
            if self._object_can_drive_scalar_bar(preferred):
                return preferred
        if self._active_scalar_bar_uid is not None:
            active = self.workspace.scene_objects.get(self._active_scalar_bar_uid)
            if self._object_can_drive_scalar_bar(active):
                return active
        candidates = [obj for obj in self.workspace.scene_objects.values() if self._object_can_drive_scalar_bar(obj)]
        if not candidates:
            return None
        return candidates[-1]

    def _refresh_shared_scalar_bar(self, preferred_uid=None, render=False):
        obj = self._select_scalar_bar_object(preferred_uid=preferred_uid)
        if obj is None:
            self._clear_shared_scalar_bar(render=render)
            return
        try:
            mapper = obj.actor.GetMapper()
        except Exception:
            mapper = None
        if mapper is None:
            self._clear_shared_scalar_bar(render=render)
            return
        self._clear_shared_scalar_bar(render=False)
        try:
            if self._is_volume_object(obj):
                # A VTK volume can outlive its Python mapper wrapper and its
                # private LUT. Build the legend from the actual transfer
                # function, with opaque swatches and no volume-data copy.
                transfer = obj.actor.GetProperty().GetRGBTransferFunction(0)
                limits = self._volume_scalar_range(obj, self._build_dataset(obj.data_key))
                lut = pv.LookupTable(n_values=256)
                colors = np.array([transfer.GetColor(value) for value in np.linspace(*limits, 256)])
                lut.values = np.column_stack((np.rint(colors * 255).astype(np.uint8), np.full(256, 255, np.uint8)))
                lut.scalar_range = limits
                mapper = pv.DataSetMapper()
                mapper.lookup_table = lut
                mapper.scalar_range = limits
                self._scalar_bar_mapper = mapper
            if obj.data_key == "pressure_gradient_volume":
                mapper = pressure_gradient_legend_mapper(mapper)
                self._scalar_bar_mapper = mapper
            bar = self.plotter.add_scalar_bar(mapper=mapper, render=False, **self._scalar_bar_args_for_object(obj))
            style_scalar_bar(bar)
            self._place_hud_scalar_bar(bar)
            self._active_scalar_bar_uid = obj.uid
        except Exception as e:
            self._active_scalar_bar_uid = None
            self.logger(f"Scalar bar refresh failed: {obj.name}: {type(e).__name__}: {e}")
        if render:
            try:
                self.request_render()
            except Exception:
                pass

    def _voxel_centered_grid(self, values, name):
        spacing = np.asarray(self.workspace.resolution, dtype=float).reshape(-1)[:3]
        origin = np.asarray(self.workspace.origin, dtype=float).reshape(-1)[:3] - spacing
        grid = pv.ImageData(
            dimensions=tuple((np.asarray(values.shape, dtype=int) + 2).tolist()),
            spacing=tuple(spacing.tolist()),
            origin=tuple(origin.tolist()),
        )
        grid.point_data[name] = np.pad(values, 1).ravel(order="F")
        return grid

    def _build_dataset(self, data_key):
        ws = self.workspace
        cycle = self._render_cycles.get(data_key)
        if cycle is not None:
            if cycle[1] is None:
                return None
            return cycle[1][min(max(int(ws.current_t), 0), len(cycle[1])-1)][0]
        t = ws.current_t
        sp = ws.resolution
        org = ws.origin

        if data_key.startswith("content_volume_"):
            return self._build_content_volume(data_key)

        if data_key == "magnitude_volume":
            if ws.mag_raw is None:
                return None
            magnitude = np.asarray(ws.mag_raw)
            if magnitude.ndim not in {3, 4} or not magnitude.size:
                return None
            phase = min(max(int(t), 0), magnitude.shape[3] - 1) if magnitude.ndim == 4 and magnitude.strides[3] else 0
            def build_magnitude():
                values = magnitude[..., phase] if magnitude.ndim == 4 else magnitude
                values = np.where(np.isfinite(values) & (values > 0), values, 0).astype(np.float32)
                grid = self._voxel_centered_grid(values, "Magnitude")
                grid.field_data["Magnitude display range"] = self._foreground_volume_range(values)
                return grid
            grid = self._cached(f"magnitude_volume_{id(ws.mag_raw)}", phase, build_magnitude)
            return self._content_slice_dataset(data_key, grid)

        if data_key == 'noise_region':
            phase = int(t) if ws.pcmra_render_mask is not None and np.asarray(ws.pcmra_render_mask).ndim == 4 else 0
            return self._cached(f'noise_region_{id(ws.pcmra_render_mask)}_{id(ws.mag_raw)}', phase,
                                lambda: noise_display_points(ws, phase=phase))

        if data_key == "pcmra_volume":
            if ws.pcmra_array is None:
                return None
            pcmra = np.asarray(ws.pcmra_array)
            if pcmra.ndim != 4 or pcmra.shape[3] == 0:
                return None
            cache_key = f"pcmra_volume_{id(ws.pcmra_array)}_{id(ws.pcmra_render_mask)}_{id(ws.pcmra_render_weight)}"
            def _build_pcmra():
                tidx = min(max(0, int(t)), pcmra.shape[3] - 1)
                values = pcmra_display_frame(pcmra, tidx, mask=ws.pcmra_render_mask,
                                             weight=ws.pcmra_render_weight)
                range_key = (id(ws.pcmra_array), id(ws.pcmra_render_mask), id(ws.pcmra_render_weight), int(t))
                self._volume_range_cache[range_key] = self._foreground_volume_range(values)
                grid = self._voxel_centered_grid(values, "PC-MRA")
                grid.field_data["PC-MRA display range"] = self._volume_range_cache[range_key]
                return grid
            return self._content_slice_dataset(data_key, self._cached(cache_key, t, _build_pcmra))

        if data_key == "segmask_raw_surface":
            seg_display, seg_sp = self._segmentation_mesh_input(data_key)
            if seg_display is None:
                return None
            rep_t = self._representative_phase(seg_display, t)
            return self._cached(data_key, rep_t, lambda: build_multilabel_surface_t(seg_display, rep_t, seg_sp, np.asarray(org)-0.5*seg_sp))

        if data_key == "segmask_pre_surface":
            labels, seg_sp = self._segmentation_mesh_input(data_key)
            if labels is None:
                return None
            if labels.ndim == 3:
                labels = labels[..., None]
            phase = self._representative_phase(labels, t)
            return self._cached(data_key, phase, lambda: build_multilabel_surface_t(labels, phase, seg_sp, np.asarray(org)-0.5*seg_sp))

        if data_key == "segmask_3d_surface":
            mask, seg_sp = self._segmentation_mesh_input(data_key)
            if mask is None:
                return None
            return self._cached(data_key, 0, lambda: build_cell_mask_surface(
                mask, seg_sp, np.asarray(org)-0.5*seg_sp, smooth_iter=1000))

        if data_key in {"phase_wrap_mask", "phase_wrap_count"}:
            result = getattr(ws, "phase_unwrap_result", {}) or {}
            return self._cached(f'{data_key}_{id(result)}', int(t), lambda: active_wrap_mesh(
                result, t, sp, org, counts=data_key == 'phase_wrap_count'))

        if isinstance(data_key, str) and data_key.startswith("segmask_group_"):
            mask, seg_sp = self._segmentation_mesh_input(data_key)
            if mask is None:
                return None
            def wireframe():
                surface = build_cell_mask_surface(mask, seg_sp, np.asarray(org)-0.5*seg_sp, smooth_iter=1000)
                if surface is None or surface.n_cells < 64:
                    return surface
                return surface.decimate_pro(.82, preserve_topology=True)

            return self._cached(data_key, 0, wireframe)

        if data_key == "skeleton_points":
            if ws.skeleton_points is None or len(ws.skeleton_points) == 0:
                return None
            return pv.PolyData(
                np.asarray(ws.skeleton_points, dtype=float)
                + np.asarray(org, dtype=float).reshape(1, 3)
            )

        if data_key == "skeleton_mask_surface":
            if ws.skeleton_mask is None:
                return None
            return self._cached(
                data_key,
                0,
                lambda: build_surface_from_mask3d(
                    ws.skeleton_mask, getattr(ws, "skeleton_spacing", None) if getattr(ws, "skeleton_spacing", None) is not None else sp, org, smooth_iter=1000
                ),
            )

        if isinstance(data_key, str) and data_key.startswith("skeleton_"):
            group_name = str(data_key[len("skeleton_"):])
            if group_name and group_name != "points":
                group_state = ws.multilabel_groups.get(group_name, {})
                points = group_state.get("skeleton_points")
                if points is None or len(points) == 0:
                    return None
                return pv.PolyData(
                    np.asarray(points, dtype=float)
                    + np.asarray(org, dtype=float).reshape(1, 3)
                )

        if data_key == "graph_lines":
            if ws.graph is None or len(ws.graph.points) == 0:
                return None
            return graph_to_polydata(
                np.asarray(ws.graph.points, dtype=float)
                + np.asarray(org, dtype=float).reshape(1, 3),
                ws.graph.edges,
            )

        if isinstance(data_key, str) and data_key.startswith("graph_"):
            group_name = str(data_key[len("graph_"):])
            if group_name and group_name != "lines":
                group_state = ws.multilabel_groups.get(group_name, {})
                graph = group_state.get("graph")
                if graph is None or len(getattr(graph, "points", [])) == 0:
                    return None
                return graph_to_polydata(
                    np.asarray(graph.points, dtype=float)
                    + np.asarray(org, dtype=float).reshape(1, 3),
                    graph.edges,
                )

        if isinstance(data_key, str) and data_key.startswith("forks_"):
            group_name = str(data_key[len("forks_"):])
            group_state = ws.multilabel_groups.get(group_name, {})
            forks = list(group_state.get("forks", []))
            points = [
                np.asarray(fork.get("crosspoint", [0.0, 0.0, 0.0]), dtype=float)
                + np.asarray(org, dtype=float).reshape(3)
                for fork in forks
            ]
            if not points:
                return None
            return pv.PolyData(np.asarray(points, dtype=float).reshape(-1, 3))

        if data_key == "streamlines_live":
            mesh = self._get_streamline_mesh(t)
            minimum = float(ws.streamline_params.display_min_speed_cm_s)
            if mesh is None or minimum == 0:
                return mesh
            visible = self._cached("streamline_display_speed", (id(mesh), minimum),
                                   lambda: clip_flow_lines(mesh, minimum))
            return visible if visible.n_points else None

        idx = _parse_indexed_data_key(data_key, "pathline")
        if idx is not None:
            return self._get_pathline_mesh(idx, t)

        if data_key in METRIC_DATA_KEYS and data_key != "streamlines_live":
            if data_key == "tke_volume" and configured_metric_style(ws, data_key)["mode"] == "volume":
                return self._cached(data_key, t, lambda: tke_display_mesh(ws, t))
            return self._cached(data_key, t, lambda: metric_display_mesh(ws, data_key, t))

        if data_key == "derived_streamlines_live":
            if not ws.derived.streamlines:
                return None
            return ws.derived.streamlines[min(max(0, t), len(ws.derived.streamlines) - 1)]

        if data_key == "pwv_planes":
            if not ws.derived.pwv_planes:
                return None
            plane_size = max(10.0, float(np.mean(np.asarray(sp, dtype=float).reshape(3))) * 12.0)
            return self._cached(data_key, 0, lambda: _pwv_planes_polydata(ws.derived.pwv_planes, org, plane_size=plane_size))

        idx = _parse_indexed_data_key(data_key, "smooth_path")
        if idx is not None:
            paths = ws.centerline_paths_smooth if ws.centerline_paths_smooth else ws.centerline_paths
            if idx >= len(paths):
                return None
            path = np.asarray(paths[idx], dtype=float)
            if len(path) == 0:
                return None
            return _path_polydata(path, org)

        idx = _parse_indexed_data_key(data_key, "path_arrow")
        if idx is not None:
            if idx >= len(ws.centerline_paths_smooth):
                return None
            path = np.asarray(ws.centerline_paths_smooth[idx], dtype=float)
            if len(path) < 2:
                return None
            org_r = np.asarray(org, dtype=float).reshape(3)
            seglens = np.linalg.norm(np.diff(path, axis=0), axis=1)
            total = float(np.sum(seglens))
            if total < 1e-6:
                return None
            overall = path[-1] - path[0]
            n = np.linalg.norm(overall)
            if n < 1e-12:
                return None
            overall = overall / n
            mid = 0.5 * (path[0] + path[-1])
            arrow_len = max(2.0, total * 0.45)
            shaft_r = max(0.25, arrow_len * 0.05)
            tip_r = max(0.6, arrow_len * 0.12)
            tip_l = max(2.0, arrow_len * 0.25)
            start = mid + org_r - overall * (arrow_len * 0.5)
            return pv.Arrow(
                start=start,
                direction=overall * arrow_len,
                shaft_radius=shaft_r,
                tip_radius=tip_r,
                tip_length=tip_l,
            )

        idx = _parse_indexed_data_key(data_key, "path")
        if idx is not None:
            if idx >= len(ws.centerline_paths):
                return None
            path = np.asarray(ws.centerline_paths[idx], dtype=float)
            if len(path) == 0:
                return None
            return _path_polydata(path, org)

        if data_key == "fork_markers":
            pts = [np.asarray(f.get("crosspoint", [0.0, 0.0, 0.0]), dtype=float) + np.asarray(org, dtype=float).reshape(3) for f in ws.forks]
            if not pts:
                return None
            return pv.PolyData(np.asarray(pts, dtype=float).reshape(-1, 3))

        idx = _parse_indexed_data_key(data_key, "plane")
        if idx is not None:
            if idx >= len(ws.planes):
                return None
            p = ws.planes[idx]
            style = ws.render_settings.get("plane_render_cfg", {}).get("outline_style", "ring")
            size = self.plane_display_size()
            from .plane_materials import material_overlay, plane_material
            from ..core.plane_state import plane_signature
            cfg = ws.render_settings.get("plane_render_cfg", {})
            display_scale = _PLANE_EDIT_DISPLAY_SCALE if p.placement.get("_draft") else 1.0
            material = cfg.get("material", "glass")
            show_inner = cfg.get("show_inner_contour", False)
            fit = cfg.get("fit_lumen", False)
            content = material_overlay(material, cfg.get("inner_content", "material"))
            source = self._ensure_content_source() if show_inner and isinstance(content, int) else None
            from .display_settings import shared_image_cmap
            cmap = shared_image_cmap(ws.render_settings.get("viewer_display", {}), content)
            smoothing = ws.render_settings.get("viewer_display", {}).get("contours", {}).get("smoothing", .8)
            dependencies = source.frame_source_key(content, idx) if source is not None else None
            rim_color = next((obj.color for obj in ws.scene_objects.values() if obj.data_key == data_key), None)
            stamp = (rim_color, plane_signature(p), int(t) if fit or show_inner else None, style, material, size,
                     display_scale, fit, show_inner, content, dependencies, cmap, smoothing if show_inner else None,
                     int(ws.segmentation.revision), ws.analysis_revision, id(ws.flow_raw), id(ws.mag_raw),
                     id(ws.segmask_binary), id(ws.segmask_labels), id(ws.segmentation_analysis_binary),
                     id(ws.segmentation_analysis_labels), id(ws.branch_labels), tuple(org), tuple(sp))
            cached = self._plane_material_cache.get(data_key)
            if cached is not None and cached[0] == stamp:
                return cached[1]
            region = self.plane_region_provider(p, t) if (fit or show_inner) and self.plane_region_provider is not None else None
            frame = None
            if source is not None and region is not None:
                source._selected_plane_idx = idx
                values, title, scalar_style = source.scalar_volume(t, content)
                if cmap != "auto":
                    scalar_style = dict(scalar_style, cmap=cmap)
                frame = values, title, scalar_style
            points = _plane_outline_points(np.asarray(p.center) + org, p.normal, size, style)
            outline = pv.PolyData(points, np.r_[len(points), np.arange(len(points))])
            mesh = plane_material(ws, p, outline, material, region, rim_color,
                                  scalar_frame=frame, display_scale=display_scale)
            self._plane_material_cache[data_key] = (stamp, mesh)
            return mesh

        return None

    def segmentation_cache(self):
        """Snapshot bounded segmentation cache entries for a private worker."""
        return {"meshes": [(key, value) for key, value in self._mesh_cache.items()
                           if str(key[0]).startswith("segmask")],
                "phases": list(self._phase_lookup_cache.items())}

    def adopt_segmentation_cache(self, cache):
        if cache:
            for key, value in cache.get("meshes", []):
                self._mesh_cache[key] = value
            for key, value in cache.get("phases", []):
                self._phase_lookup_cache[key] = value

    @staticmethod
    def prepare_segmentation_cache(workspace, seed=None):
        """Build datasets without a plotter, Qt widgets, actors or OpenGL.

        The caller publishes the returned cache only after its workspace task
        succeeds. Existing immutable meshes can be retained by their owners.
        """
        from ..task_control import check_cancelled, report_progress, TaskCancelled
        prepared = SceneController(None, workspace, lambda message: None)
        prepared.adopt_segmentation_cache(seed)
        keys = [obj.data_key for obj in workspace.scene_objects.values()
                if obj.visible and str(obj.data_key).startswith("segmask")]
        for index, key in enumerate(keys):
            report_progress({"stage": "segmentation_view", "current": index, "total": len(keys),
                             "message": "Preparing segmentation view…"})
            try:
                prepared._build_dataset(key)
            except TaskCancelled:
                raise
            except Exception:
                # Rendering preparation cannot discard completed numerical work;
                # the normal GUI renderer retains its existing error handling.
                continue
            check_cancelled()
        return prepared.segmentation_cache()

    def _segmentation_mesh_input(self, data_key):
        ws = self.workspace
        fine = ws.segmentation.surface_grid_3d == "1mm"
        if data_key == "segmask_raw_surface":
            if fine:
                return ws.segmentation_display_4d(), ws.segmentation_spacing
            return ws.segmentation_surface_grid()
        if data_key == "segmask_pre_surface":
            native, topology = ws.segmask_labels, ws.segmentation_analysis_labels
        elif data_key == "segmask_3d_surface":
            native, topology = ws.segmask_3d, ws.segmentation_analysis_mask
        else:
            group = ws.multilabel_groups.get(data_key[len("segmask_group_"):], {})
            native, topology = group.get("segmask_3d"), group.get("geometry_mask_3d")
        if fine and topology is not None:
            return topology, ws.segmentation_spacing
        return native, ws.resolution

    def _cached(self, data_key, t, builder):
        ws = self.workspace
        if str(data_key).startswith("segmask_group_") or data_key == "segmask_3d_surface":
            mask, spacing = self._segmentation_mesh_input(data_key)
            # These masks are immutable prepared spatial inputs. Source edits
            # replace them; exact topology comparisons may retain their owners.
            # Velocity and derived-volume changes do not alter their surfaces.
            key = (data_key, t, "spatial_mask", id(mask),
                   tuple(spacing), tuple(ws.origin))
        elif data_key in {"segmask_raw_surface", "segmask_pre_surface"}:
            mask, spacing = self._segmentation_mesh_input(data_key)
            shape, strides = mask.shape, mask.strides
            while isinstance(mask.base, np.ndarray):
                mask = mask.base
            key = (data_key, t, "temporal_mask", id(mask), shape, strides, int(ws.segmentation.revision),
                   tuple(spacing), tuple(ws.origin))
        else:
            key = (data_key, t, int(ws.segmentation.revision), id(ws.flow_raw), id(ws.pcmra_array),
                   id(ws.derived.wss_volume), id(ws.derived.pressure_gradient_array),
                   id(ws.derived.relative_pressure_array))
        spatial = len(key) > 2 and key[2] in {"spatial_mask", "temporal_mask"}
        if key in self._mesh_cache:
            entry = self._mesh_cache[key]
            if not spatial:
                return entry
            if entry[0]() is mask:
                return entry[1]
            del self._mesh_cache[key]
        mesh = builder()
        if mesh is not None:
            self._mesh_cache[key] = (weakref.ref(mask), mesh) if spatial else mesh
        return mesh

    def _representative_phase(self, array, t):
        arr = np.asarray(array)
        if arr.ndim < 4 or arr.shape[3] <= 1 or arr.strides[3] == 0:
            return 0
        key = (id(array), tuple(int(x) for x in arr.shape), arr.dtype.str,
               int(self.workspace.segmentation.revision))
        lookup = self._phase_lookup_cache.get(key)
        if lookup is None:
            representatives = {}
            lookup = []
            for tidx in range(int(arr.shape[3])):
                value = np.ascontiguousarray(arr[..., tidx])
                token = hashlib.blake2b(value.view(np.uint8), digest_size=16).digest()
                candidates = representatives.setdefault(token, [])
                rep_t = next((index for index in candidates if np.array_equal(value, arr[..., index])), None)
                if rep_t is None:
                    rep_t = int(tidx)
                    candidates.append(rep_t)
                lookup.append(rep_t)
            self._phase_lookup_cache[key] = lookup
        return int(lookup[min(max(0, int(t)), len(lookup) - 1)])

    def _sample_supported_surface(self, volume_t, support_4d_or_3d, t, spacing, origin, *, name, cache_key=None):
        support = np.asarray(support_4d_or_3d, dtype=bool)
        if support.ndim == 4:
            rep_t = self._representative_phase(support_4d_or_3d, t)
            support_t = support[..., rep_t]
        else:
            rep_t = 0
            support_t = support
        surface = self._cached(
            f"{str(cache_key or name)}_support_surface_{id(support_4d_or_3d)}",
            rep_t,
            lambda: display_support_surface(
                support_t, spacing, origin=origin, smooth_iter=80
            ),
        )
        return sample_display_field(
            volume_t, support_t, surface, spacing, origin=origin, name=name
        )

    def _get_streamline_mesh(self, t):
        if self._building_cycle:
            from .streamline_jobs import streamline_arguments
            ws = self.workspace
            if t not in ws.streamline_cache:
                args, kwargs = streamline_arguments(ws, t)
                mesh, count = generate_streamlines_at_t(*args, **kwargs, return_seed_count=True)
                ws.streamline_cache[t] = mesh
                ws.input_state.metadata.setdefault("flow_seed_counts", {})["streamlines"] = f"Phase {t + 1}: {count:,}"
            return ws.streamline_cache[t]
        from .streamline_jobs import streamline_requests
        ws = self.workspace
        manager = streamline_requests(ws)
        previous = getattr(self, "_streamline_requests", None)
        if previous is not manager:
            if previous is not None:
                try:
                    previous.ready.disconnect(self._streamline_mesh_ready)
                    previous.failed.disconnect(self.logger)
                except (RuntimeError, TypeError):
                    pass
            manager.ready.connect(self._streamline_mesh_ready)
            manager.failed.connect(self.logger)
            self._streamline_requests = manager
        return manager.request(t)

    def _streamline_mesh_ready(self, phase):
        ws = self.workspace
        if not ws.streamline_active or int(ws.current_t) != phase or ws.streamline_cache.get(phase) is None:
            return
        obj = next((item for item in ws.scene_objects.values() if item.data_key == "streamlines_live"), None)
        if obj is not None and obj.visible:
            had_rendered_scene = bool(self._tracked_actors)
            self._render_object(obj)
            if not had_rendered_scene and self._tracked_actors:
                self.reset_camera(render=False)
            self.request_render()

    def _get_pathline_mesh(self, plane_idx, t):
        ws = self.workspace
        if int(plane_idx) not in ws.active_pathline_plane_indices:
            return None
        if not 0 <= int(plane_idx) < len(ws.planes) or ws.flow_raw is None:
            return None
        p = ws.streamline_params
        plane_cache = ws.pathline_cache.setdefault(int(plane_idx), {})
        launch = int(next(iter(plane_cache))) if plane_cache else (int(ws.current_t) if p.pathline_seed_region == "contour" else 0)
        if launch not in plane_cache:
            segmentation = ws.segmask_binary if ws.segmask_binary is not None else ws.segmask_3d
            if p.pathline_seed_region == "segmentation" and segmentation is None:
                return None
            plane = ws.planes[int(plane_idx)]
            seeds, roi_source = plane_seed_points(ws.flow_raw, plane, ws.resolution, ws.origin,
                phase=launch, region=p.pathline_seed_region, segmentation=segmentation,
                segmentation_labels=ws.segmask_labels, branch_labels=ws.branch_labels,
                distribution=p.pathline_seed_distribution, grid_spacing_mm=p.pathline_grid_spacing_mm,
                mode=p.pathline_seed_mode, count=p.pathline_max_seeds, ratio=p.pathline_seed_ratio,
                min_seeds=p.pathline_min_seeds, rng_seed=p.pathline_rng_seed)
            ws.pathline_seed_cache[int(plane_idx)] = seeds
            domain = segmentation if p.pathline_seed_region == "segmentation" else np.ones(ws.flow_raw.shape[:3], bool)
            mask = phase_mask(domain, ws.flow_raw.shape[:3], launch)
            mesh = generate_pathlines_from_plane_at_t(ws.flow_raw, launch, plane, ws.resolution, ws.origin,
                mask_4d=domain, mask_3d=mask, max_steps=p.pathline_max_steps,
                terminal_speed=p.pathline_terminal_speed, rng_seed=p.pathline_rng_seed, rr=ws.rr,
                seeds=seeds, max_seeds=None if p.pathline_seed_distribution == "uniform" else p.pathline_max_seeds,
                integration_step_mm=p.pathline_integration_step_mm,
                temporal_cache_mb=p.pathline_temporal_cache_mb,
                release_mode=p.pathline_release_mode)
            if mesh is not None:
                mesh.field_data["ROISourcePhase"] = np.asarray([-1 if roi_source is None else roi_source], np.int64)
            plane_cache[launch] = mesh
            ws.input_state.metadata.setdefault("flow_seed_counts", {}).setdefault("pathlines", {})[plane.plane_id] = len(seeds)
        full = plane_cache[launch]
        if full is None:
            return None
        if "PathlinePhase" not in getattr(full, "point_data", {}):
            return full
        time_count = max(1, int(ws.time_count()))
        progress = float((int(t) - launch) % time_count) / float(time_count)
        color = pathline_fixed_color(ws, plane_idx)
        key = (id(full), int(t), launch, p.pathline_display_style, p.pathline_trail_duration_ms,
               p.pathline_display_min_speed_cm_s, float(ws.rr), color, p.pathline_color_mode,
               p.pathline_visible_seed_fraction, p.pathline_trail_length_mm,
               p.pathline_head_style, p.pathline_arrow_length_mm)
        result = self._cached(f"pathline_display_{int(plane_idx)}", key,
            lambda: pathline_display(full, progress, style=p.pathline_display_style,
                trail_duration_ms=p.pathline_trail_duration_ms, rr_ms=ws.rr,
                minimum_cm_s=p.pathline_display_min_speed_cm_s, color=color,
                direction_color=p.pathline_color_mode == "direction",
                lifetime_color=p.pathline_color_mode == "lifetime",
                seed_fraction=p.pathline_visible_seed_fraction, trail_length_mm=p.pathline_trail_length_mm,
                head_style=p.pathline_head_style, arrow_length_mm=p.pathline_arrow_length_mm))
        return result if result is not None and result.n_points else None

    def trigger_streamlines(self):
        from .streamline_jobs import streamline_requests, streamline_segmentation

        ws = self.workspace
        if ws.flow_raw is None:
            self.logger("Cannot generate streamlines: need velocity data")
            return False
        p = ws.streamline_params
        if p.seed_region == "segmentation" and streamline_segmentation(ws) is None:
            self.logger("Cannot generate streamlines: segmentation is unavailable")
            return False
        if p.seed_region == "noise_free" and ws.pcmra_render_mask is None:
            self.logger("Cannot generate streamlines: noise-removal mask is unavailable")
            return False
        ws.streamline_seeds = None
        manager = streamline_requests(ws)
        if not manager.cache_is_current():
            ws.streamline_cache.clear()
            manager.invalidate()
            self._render_cycles.pop("streamlines_live", None)
        ws.streamline_active = True
        render_cfg = dict(getattr(ws, "render_settings", {}) or {})
        self.logger(f"Streamlines: region={p.seed_region} distribution={p.seed_distribution} "
                    f"grid_spacing_mm={p.grid_spacing_mm:g} backend={p.integration_backend}")
        for obj in ws.remove_object_by_data_key("streamlines_live"):
            self._remove_actor(obj)
        uid = ws.add_object(name="streamlines", kind=ObjectKind.FLOW,
                      data_key="streamlines_live", visible=True, opacity=1.0, line_width=p.line_width,
                      scalars="Velocity", cmap=configured_metric_style(ws, "streamlines_live")["cmap"],
                      clim=render_cfg.get("streamline_clim"), dynamic=True,
                      show_scalar_bar=bool(render_cfg.get("streamline_show_scalar_bar", True)), scalar_bar_title="Velocity (m/s)",
                      scalar_bar_cfg=dict(render_cfg.get("streamline_bar_cfg", {}) or {}),
                      tube_radius=ws.streamline_params.render_tube_radius(ws.resolution))
        obj = ws.scene_objects[uid]
        if not self.prepare_render_cycles([obj], retry=True):
            ws.streamline_active = False
            self.remove_object(uid)
            return False
        self._render_object(obj)
        self.request_render()
        return True

    def trigger_pathlines(self, plane_indices=None, *, precomputed=None):
        ws = self.workspace
        if ws.flow_raw is None or (ws.streamline_params.pathline_seed_region == "segmentation" and ws.segmask_binary is None and ws.segmask_3d is None):
            self.logger("Cannot generate Pathlines: need velocity and the selected seed region")
            return
        if plane_indices is None:
            plane_indices = list(range(len(ws.planes)))
        valid = sorted({int(idx) for idx in plane_indices if 0 <= int(idx) < len(ws.planes)})
        if not valid:
            self.logger("Cannot generate Pathlines: no valid planes")
            return

        # Pathlines are accumulated per launch plane.  In particular, a
        # single-plane request after an all-plane request must not discard the
        # already integrated planes or their t=0 trajectory/seed caches.
        active = {
            int(idx)
            for idx in ws.active_pathline_plane_indices
            if 0 <= int(idx) < len(ws.planes)
        }
        active.update(valid)
        ws.active_pathline_plane_indices = sorted(active)
        for plane_idx, time_meshes in dict(precomputed or {}).items():
            plane_idx = int(plane_idx)
            if plane_idx not in valid:
                continue
            plane_cache = ws.pathline_cache.setdefault(plane_idx, {})
            plane_cache.update({
                int(time_idx): mesh for time_idx, mesh in dict(time_meshes or {}).items()
            })
        p = ws.streamline_params
        self.logger(f"Pathlines enabled for planes {valid}: region={p.pathline_seed_region} distribution={p.pathline_seed_distribution} grid_spacing_mm={p.pathline_grid_spacing_mm} color_mode={p.pathline_color_mode}")
        for plane_idx in valid:
            group_name = str(getattr(ws.planes[int(plane_idx)], "group_name", "") or "")
            if group_name:
                name = f"pathline {int(plane_idx)}"
                data_key = f"pathline_{group_name}_{int(plane_idx)}"
            else:
                name = f"pathline {int(plane_idx)}"
                data_key = f"pathline_{int(plane_idx)}"
            if any(obj.data_key == data_key for obj in ws.scene_objects.values()):
                continue
            ws.add_object(
                name=name,
                kind=ObjectKind.FLOW,
                data_key=data_key,
                group_name=group_name,
                browser_color=ws.skeleton_params.browser_color_for_group(group_name) if group_name else "",
                visible=True,
                opacity=1.0,
                **pathline_color_style(ws, plane_idx),
                point_size=3., line_width=1.,
                dynamic=True,
                tube_radius=ws.streamline_params.pathline_tube_radius,
            )
        self.sync_from_workspace(rebuild_prefixes=())

    def apply_flow_display_settings(self):
        """Refresh presentation while retaining the integrated trajectory caches."""
        p = self.workspace.streamline_params
        for obj in self.workspace.scene_objects.values():
            if obj.data_key == "streamlines_live":
                obj.line_width, obj.tube_radius = p.line_width, p.render_tube_radius(self.workspace.resolution)
                self.readd_object(obj, refresh_scalar_bar=False)
            else:
                index = _parse_indexed_data_key(obj.data_key, "pathline")
                if index is None:
                    continue
                obj.tube_radius = p.pathline_tube_radius
                for key, value in pathline_color_style(self.workspace, index).items():
                    setattr(obj, key, value)
                self.readd_object(obj, refresh_scalar_bar=False)
        self._refresh_shared_scalar_bar(render=False)
        self.request_render()

    def trigger_plane_streamlines(self, plane_idx):
        self.trigger_pathlines([int(plane_idx)])

    def clear_streamlines(self):
        self.workspace.clear_streamlines()
        self.invalidate_cache("streamlines")
        self.sync_from_workspace()
        self.logger("Streamlines cleared")

    def clear_pathlines(self):
        self.workspace.clear_pathlines()
        self.invalidate_cache("pathline_")
        self.sync_from_workspace()
        self.logger("Pathlines cleared")

    def clear_plane_streamlines(self):
        self.clear_pathlines()

    def find_plane_uid_at_position(self, picked_point):
        ws = self.workspace
        if picked_point is None:
            return None, None
        picked = self.display_to_world_point(picked_point)
        best_uid, best_idx, best_dist = None, None, float("inf")
        org = np.asarray(ws.origin, dtype=float).reshape(3)
        for uid, obj in ws.scene_objects.items():
            if obj.kind != ObjectKind.PLANE or not self._object_visible_in_view(obj):
                continue
            pidx = _parse_indexed_data_key(obj.data_key, "plane")
            if pidx is None:
                continue
            if pidx >= len(ws.planes):
                continue
            center = np.asarray(ws.planes[pidx].center, dtype=float) + org
            d = float(np.linalg.norm(picked - center))
            if d < best_dist:
                best_uid, best_idx, best_dist = uid, pidx, d
        return (best_uid, best_idx) if best_dist <= self.plane_display_size() else (None, None)

    def _plane_uid_at_display_position(self, x, y):
        renderer = self.plotter.renderer
        target = np.asarray([float(x), float(y)], dtype=float)
        clip = renderer.GetActiveCamera().GetCompositeProjectionTransformMatrix(renderer.GetTiledAspectRatio(), 0, 1)
        projection = np.asarray(pv.array_from_vtkmatrix(clip))
        viewport_size = np.array(renderer.GetSize())
        viewport_origin = np.array(renderer.GetOrigin())
        candidates = []
        for uid, obj in self.workspace.scene_objects.items():
            if obj.kind != ObjectKind.PLANE or obj.actor is None:
                continue
            try:
                if not obj.actor.GetVisibility():
                    continue
            except Exception:
                continue
            plane_idx = _parse_indexed_data_key(obj.data_key, "plane")
            if plane_idx is None or not (0 <= plane_idx < len(self.workspace.planes)):
                continue
            plane = self.workspace.planes[plane_idx]
            center = np.asarray(plane.center, dtype=float).reshape(3) + np.asarray(self.workspace.origin, dtype=float).reshape(3)
            normal = np.asarray(plane.normal, dtype=float).reshape(3).copy()
            norm = float(np.linalg.norm(normal))
            if norm <= 1e-12:
                continue
            normal /= norm
            style = self.workspace.render_settings.get("plane_render_cfg", {}).get("outline_style", "ring")
            shown = obj.actor.mapper.dataset.field_data.get("PlaneRim")
            corners = shown if shown is not None else _plane_outline_points(center, normal, self.plane_display_size(), style)
            world = self.world_to_display_points(corners)
            clip_points = world @ projection[:, :3].T + projection[:, 3]
            if np.any(clip_points[:, 3] <= 0):
                continue
            polygon = clip_points[:, :3] / clip_points[:, 3:]
            polygon[:, :2] = viewport_origin + (polygon[:, :2] + 1) * viewport_size / 2
            if not np.all(np.isfinite(polygon)) or np.any((polygon[:, 2] < 0) | (polygon[:, 2] > 1)):
                continue
            edge = np.roll(polygon[:, :2], -1, axis=0) - polygon[:, :2]
            offset = target.reshape(1, 2) - polygon[:, :2]
            cross = edge[:, 0] * offset[:, 1] - edge[:, 1] * offset[:, 0]
            area = abs(np.sum(polygon[:, 0] * np.roll(polygon[:, 1], -1)
                              - polygon[:, 1] * np.roll(polygon[:, 0], -1))) * 0.5
            inside = area > 1.0 and (np.all(cross >= -1e-6) or np.all(cross <= 1e-6))
            fraction = np.clip(np.sum(offset * edge, axis=1) / np.maximum(np.sum(edge * edge, axis=1), 1e-12), 0, 1)
            near_edge = np.min(np.linalg.norm(offset - fraction[:, None] * edge, axis=1)) <= 6.0
            if not (inside or near_edge):
                continue
            center_display = self.world_to_display_point(center)
            renderer.SetWorldPoint(*center_display.tolist(), 1.0)
            renderer.WorldToDisplay()
            center_depth = float(renderer.GetDisplayPoint()[2])
            candidates.append((center_depth, uid, plane_idx))
        if not candidates:
            return None, None
        _depth, uid, plane_idx = min(candidates, key=lambda item: item[0])
        return uid, plane_idx

    def _ensure_shared_click_picking(self):
        if self._shared_pick_obs_id is not None:
            return
        if not hasattr(self.plotter, 'installEventFilter') or self.plotter.iren is None:
            return
        from .plane_picking import PlanePickingFilter
        self._shared_pick_obs_id = PlanePickingFilter(self)
        self.plotter.installEventFilter(self._shared_pick_obs_id)

    def enable_plane_picking(self, callback, *, menu_callback=None):
        self._plane_pick_callback = callback
        self._plane_menu_callback = menu_callback
        self._ensure_shared_click_picking()

    def enable_path_picking(self, callback, *, menu_callback=None):
        self._path_pick_callback = callback
        self._path_menu_callback = menu_callback
        self._ensure_shared_click_picking()
