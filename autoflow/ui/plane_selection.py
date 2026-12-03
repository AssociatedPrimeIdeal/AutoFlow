"""Shared Browser/3D plane selection, context actions and pair measurements."""

from PySide6 import QtCore, QtWidgets

from ..core.models import ObjectKind
from .pressure_comparisons import PAIR_METHODS, PAIR_METHOD_HELP, PressureComparisonMixin


class PlaneSelectionMixin(PressureComparisonMixin):
    def _sync_plane_selection_order(self):
        items = self.tree_objects.selectedItems()
        uids = [item.data(0, QtCore.Qt.UserRole) for item in items
                if item.data(0, QtCore.Qt.UserRole) is not None]
        old = getattr(self, '_plane_selection_order', [])
        order = [uid for uid in old if uid in uids]
        added = [uid for uid in uids if uid not in order]
        current = self.tree_objects.currentItem()
        current_uid = current.data(0, QtCore.Qt.UserRole) if current is not None else None
        if current_uid in added:
            added.remove(current_uid)
            added.append(current_uid)
        order.extend(added)
        self._plane_selection_order = order
        if current in items and current_uid is None:
            return current
        if order:
            return self._find_browser_item_by_uid(order[-1])
        return current if current in items else (items[-1] if items else None)

    def _pressure_pair_indices(self):
        items = self.tree_objects.selectedItems()
        order = getattr(self, '_plane_selection_order', [])
        if len(items) != 2 or len(order) != 2:
            return []
        indices = []
        from .viewer import _parse_indexed_data_key
        for uid in order:
            obj = self.workspace.scene_objects.get(uid)
            if obj is None or obj.kind != ObjectKind.PLANE:
                return []
            index = _parse_indexed_data_key(obj.data_key, 'plane')
            if index is None or not 0 <= index < len(self.workspace.planes):
                return []
            indices.append(index)
        return indices

    def _select_view_plane(self, uid, additive=False):
        if self._edit_mode is not None or self._plane_edit_enabled:
            return
        tree = self.tree_objects
        item = self._find_browser_item_by_uid(uid) if uid else None
        if uid and item is None and uid in self.workspace.scene_objects:
            self._refresh_browser()
            item = self._find_browser_item_by_uid(uid)
        previous = tree.blockSignals(True)
        try:
            if additive:
                for selected in tree.selectedItems():
                    obj = self.workspace.scene_objects.get(selected.data(0, QtCore.Qt.UserRole))
                    if obj is None or obj.kind != ObjectKind.PLANE:
                        selected.setSelected(False)
            else:
                tree.clearSelection()
            if item is not None:
                item.setSelected(not item.isSelected() if additive else True)
                if item.isSelected():
                    tree.setCurrentItem(item, 0, QtCore.QItemSelectionModel.NoUpdate)
                    parent = item.parent()
                    while parent is not None:
                        parent.setExpanded(True)
                        parent = parent.parent()
        finally:
            tree.blockSignals(previous)
        self._on_browser_select()

    def _open_3d_plane_context_menu(self, uid, position):
        if self._edit_mode is not None or self._plane_edit_enabled:
            return
        self._show_plane_context_menu(uid, position)

    def _show_plane_context_menu(self, uid, position):
        obj = self.workspace.scene_objects.get(uid)
        if obj is None or obj.kind != ObjectKind.PLANE:
            return
        previous = getattr(self, '_plane_context_menu', None)
        if previous is not None:
            previous.close()
            previous.deleteLater()
        menu = QtWidgets.QMenu(self)
        self._plane_context_menu = menu
        from .viewer import _parse_indexed_data_key
        index = _parse_indexed_data_key(obj.data_key, 'plane')
        locked = self._plane_edit_enabled or self._edit_mode is not None or self._pipeline_thread is not None
        edit = menu.addAction('Edit Plane', lambda: self._edit_context_plane(uid))
        edit.setEnabled(not locked)
        pressure = menu.addMenu('Calculate Pressure Difference')
        pair = self._pressure_pair_indices()
        available_pair = len(pair) == 2 and index in pair and not locked
        pressure.menuAction().setEnabled(available_pair)
        pressure.menuAction().setToolTip('Select exactly two planes. Direction: first selected minus last selected.')
        pressure.setToolTipsVisible(True)
        for method in PAIR_METHODS:
            action = pressure.addAction(self._pressure_method_label(method))
            action.setData(method)
            action.setToolTip(PAIR_METHOD_HELP[method])
            if available_pair:
                reason = self._pressure_pair_unavailable(pair, method)
                action.setEnabled(not reason)
                if reason:
                    action.setToolTip('Compute Pressure in Advanced Metrics and update both plane metrics.'
                                      if method == 'field' else 'Load velocity data for this method.')
        pressure.triggered.connect(lambda action: self._calculate_plane_pressure_difference(action.data()))
        menu.addSeparator()
        rename = menu.addAction('Rename Plane…', lambda: self._rename_plane(index))
        rename.setObjectName('renamePlane')
        rename.setEnabled(not locked and index is not None)
        reverse = menu.addAction("Reverse Positive Flow Direction", lambda: self._reverse_plane_forward(index))
        reverse.setEnabled(not locked and index is not None)
        menu.addAction('Generate Pathlines for This Plane',
                       lambda: self._trigger_pathlines(plane_indices=[index], selected_plane_idx=index))
        selected = self._selected_plane_indices()
        if len(selected) > 1 and index in selected:
            menu.addAction(f'Generate Pathlines for Selected Planes ({len(selected)})',
                           lambda: self._trigger_pathlines(plane_indices=selected, selected_plane_idx=index))
        menu.addSeparator()
        item = self._find_browser_item_by_uid(uid)
        menu.addAction('Toggle Visibility', lambda: self._toggle_context_plane_visibility(uid))
        menu.addAction('Set Opacity…', lambda: self._set_context_plane_opacity(uid))
        menu.addAction('Reset Opacity (100%)', lambda: self._set_browser_opacity_for_items([item], 1.0))
        menu.addAction('Delete', lambda: self._on_delete_object(context_uid=uid))
        menu.popup(position)
        return menu

    def _rename_plane(self, index):
        if index is None or not 0 <= index < len(self.workspace.planes):
            return
        if self._edit_mode is not None or self._pipeline_running_guard("renaming a plane"):
            return
        from ..plane_io import assign_plane_names

        ws = self.workspace
        assign_plane_names(ws)
        plane = ws.planes[index]
        name, accepted = QtWidgets.QInputDialog.getText(
            self, "Rename Plane", "Name (leave blank to restore default)", text=plane.display_name)
        if not accepted or self.workspace is not ws:
            return
        name = name.strip()
        override = name if name != plane.default_name else ""
        index = next((i for i, item in enumerate(ws.planes) if item is plane), None)
        if index is None or override == plane.name:
            return
        plane.name = override
        self._update_plane_browser_name(index)
        self._refresh_selection_info()
        self._refresh_analysis_panel()
        self.ortho_viewer._update_plane_metric_label()
        try:
            self._persist_plane_outputs(include_pixelwise=False)
        except OSError as exc:
            self._show_blocking_error(f"Could not save the plane name: {exc}", title="Rename Plane")

    def _reverse_plane_forward(self, index):
        if self._pipeline_running_guard("reversing plane flow direction"):
            return
        ws = self.workspace
        if index is None or not 0 <= index < len(ws.planes):
            return
        from ..core.plane_state import invalidate_planes, selected_metric, refresh_plane_consistency
        plane = ws.planes[index]
        if selected_metric(ws, index, current_only=False):
            answer = QtWidgets.QMessageBox.question(self, "Reverse positive direction",
                "Clear this plane’s measurements and recalculate with the opposite forward direction?",
                QtWidgets.QMessageBox.Yes | QtWidgets.QMessageBox.No, QtWidgets.QMessageBox.No)
            if answer != QtWidgets.QMessageBox.Yes:
                return
        if plane.placement.get("reverse_forward"):
            plane.placement.pop("reverse_forward")
        else:
            plane.placement["reverse_forward"] = True
        invalidate_planes(ws, [plane.plane_id], "Positive flow direction changed")
        plane.metrics = {}
        if index < len(ws.derived.plane_metrics):
            ws.derived.plane_metrics[index] = {}
        refresh_plane_consistency(ws)
        self._persist_plane_outputs(include_pixelwise=False)
        self.scene.update_plane_geometry(self._find_uid_by_indexed_data_key("plane", index))
        self._refresh_selection_info()
        self._schedule_plane_calculation(index)

    def _edit_context_plane(self, uid):
        self._select_view_plane(uid)
        self._toggle_selected_plane_edit()

    def _toggle_context_plane_visibility(self, uid):
        item = self._find_browser_item_by_uid(uid)
        obj = self.workspace.scene_objects.get(uid)
        if item is not None and obj is not None:
            self._set_browser_item_visibility(item, not obj.visible)
            self._sync_browser_parent_states(item)
            self._refresh_scene()

    def _set_context_plane_opacity(self, uid):
        obj = self.workspace.scene_objects.get(uid)
        if obj is None:
            return
        value, accepted = QtWidgets.QInputDialog.getDouble(self, 'Set Opacity',
            f'Opacity for {obj.name} (0–100%):', float(obj.opacity) * 100, 0, 100, 1)
        if accepted:
            self._set_browser_opacity_for_items([self._find_browser_item_by_uid(uid)], value / 100)
