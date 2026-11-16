"""Linked slice colours, direction markers and line-based plane rotation."""

import numpy as np
import pyqtgraph as pg
from PySide6 import QtCore, QtGui

SLICE_LINK_COLORS = {'axial': '#52cbbb', 'coronal': '#b19afa', 'sagittal': '#f49a83'}


class PlaneSliceControls:
    def __init__(self, view):
        self.view = view
        self.enabled = False
        self.angle = 0.0
        self.center = np.zeros(2)
        self.endpoints = np.empty((0, 2))
        self._hovered = False
        self.color = SLICE_LINK_COLORS['axial']
        self.line = pg.PlotCurveItem(pen=pg.mkPen(self.color, width=1.7))
        self.handles = pg.ScatterPlotItem(size=9)
        self.guide_specs, self.guides = [], []
        self.angle_label = pg.TextItem(anchor=(0, 1), color=self.color,
            fill=pg.mkBrush(8, 12, 18, 225))
        for item, layer in ((self.line, 38), (self.handles, 48), (self.angle_label, 51)):
            item.setZValue(layer)
            item.setAcceptedMouseButtons(QtCore.Qt.NoButton)
            view.view_box.addItem(item, ignoreBounds=True)
            item.hide()
        view.view_box.rotation_hit_test = self.hit_test
        view.view_box.sigRangeChanged.connect(self.refresh)
        view.view_box.sigResized.connect(self.refresh)
        view.plot.scene().sigMouseMoved.connect(self.hover)
        view.view_box.planeRotationStarted.connect(self.start_angle)
        view.view_box.planeRotationChanged.connect(self.show_angle)
        view.view_box.planeRotationFinished.connect(self.finish_angle)

    def set_geometry(self, enabled, angle):
        self.enabled = bool(enabled)
        self.angle = float(angle)
        self.refresh()
        if not self.enabled:
            self.finish_angle()

    def set_center(self, horizontal, vertical):
        self.center = np.array([horizontal, vertical], dtype=float)
        self.refresh()

    def _clipped_endpoints(self, angle):
        direction = np.array([np.cos(np.radians(angle)), np.sin(np.radians(angle))])
        low, high = -np.inf, np.inf
        for axis, (first, last) in enumerate(self.view.view_box.viewRange()):
            margin = .09*(last-first)
            first, last = first+margin, last-margin
            if abs(direction[axis]) < 1e-10:
                if not first <= self.center[axis] <= last:
                    return np.empty((0, 2))
            else:
                a, b = sorted(((first-self.center[axis])/direction[axis],
                               (last-self.center[axis])/direction[axis]))
                low, high = max(low, a), min(high, b)
        if not np.isfinite(low+high) or low >= high:
            return np.empty((0, 2))
        return self.center + np.array([low, high])[:, None]*direction

    def _draw_link(self, line, markers, endpoints, color):
        box = self.view.view_box
        center = box.mapViewToScene(QtCore.QPointF(*self.center))
        screen = [box.mapViewToScene(QtCore.QPointF(*point)) for point in endpoints]
        lengths = [np.hypot(point.x()-center.x(), point.y()-center.y()) for point in screen]
        inner = [self.center+(point-self.center)*min(1.,17./max(length,1.))
                 for point,length in zip(endpoints,lengths)]
        data = np.array([endpoints[0],inner[0],[np.nan,np.nan],inner[1],endpoints[1]])
        line.setData(data[:,0],data[:,1],connect='finite')
        spots=[]
        for index,endpoint in enumerate(endpoints):
            position=self.center+.72*(endpoint-self.center)
            delta=screen[index]-center
            angle=np.degrees(np.arctan2(delta.y(),delta.x()))
            symbol=QtGui.QPainterPath()
            symbol.moveTo(.6,0);symbol.lineTo(-.4,-.42);symbol.lineTo(-.4,.42);symbol.closeSubpath()
            symbol=QtGui.QTransform().rotate(angle).map(symbol)
            spots.append({'pos':position,'symbol':symbol,'size':11 if self._hovered else 9,
                'pen':pg.mkPen(color,width=1.3),'brush':pg.mkBrush(color if index else (5,8,9,220))})
        markers.setData(spots)

    def refresh(self,*_):
        self._refresh_guides()
        self.endpoints=self._clipped_endpoints(self.angle) if self.enabled else np.empty((0,2))
        if not len(self.endpoints):
            self.line.hide();self.handles.hide()
            self._set_hover(False)
            return
        self._draw_link(self.line,self.handles,self.endpoints,self.color)
        self.line.show();self.handles.show()

    def set_reference_guides(self,specs):
        self.guide_specs=specs
        while len(self.guides)<len(specs):
            line,markers=pg.PlotCurveItem(),pg.ScatterPlotItem()
            for item in (line,markers):
                item.setZValue(36)
                item.setAcceptedMouseButtons(QtCore.Qt.NoButton)
                self.view.view_box.addItem(item,ignoreBounds=True)
            self.guides.append((line,markers))
        self._refresh_guides()

    def _refresh_guides(self):
        for index,(line,markers) in enumerate(self.guides):
            if index>=len(self.guide_specs):
                line.hide();markers.hide()
                continue
            angle,color=self.guide_specs[index]
            endpoints=self._clipped_endpoints(angle)
            if not len(endpoints):
                line.hide();markers.hide()
                continue
            line.setPen(pg.mkPen(color,width=1.1))
            self._draw_link(line,markers,endpoints,color)
            line.show();markers.show()

    def hit_test(self,position):
        box=self.view.view_box
        if not self.enabled or box.contour_editable or box.editable or len(self.endpoints)!=2:
            return False
        center=box.mapViewToScene(QtCore.QPointF(*self.center))
        point=np.array([position.x(),position.y()])
        if np.linalg.norm(point-[center.x(),center.y()])<=18:
            return False
        ends=[box.mapViewToScene(QtCore.QPointF(*endpoint)) for endpoint in self.endpoints]
        first,last=(np.array([value.x(),value.y()]) for value in ends)
        delta=last-first
        fraction=np.clip(np.dot(point-first,delta)/max(np.dot(delta,delta),1e-12),0,1)
        return np.linalg.norm(point-(first+fraction*delta))<=9

    def _set_hover(self,active):
        if self._hovered==bool(active):
            return
        self._hovered=bool(active)
        self.handles.setSize(12 if active else 9)
        self.line.setPen(pg.mkPen('#c7fff5' if active else self.color,width=2.8 if active else 1.7))
        if active:
            self.view.plot.viewport().setCursor(QtCore.Qt.PointingHandCursor)
        else:
            self.view.plot.viewport().unsetCursor()

    def hover(self,position):
        self._set_hover(self.view.view_box._rotating_plane or self.hit_test(position))

    def start_angle(self,*_):
        self._set_hover(True)
        self.show_angle(None,0.0)

    def show_angle(self,_name,angle):
        if not self.enabled:
            return
        self.angle_label.setText(f'{np.degrees(angle):+.1f}°')
        box=self.view.view_box
        center=box.mapViewToScene(QtCore.QPointF(*self.center))
        self.angle_label.setPos(box.mapSceneToView(center+QtCore.QPointF(14,-14)))
        self.angle_label.show()

    def finish_angle(self,*_):
        self.angle_label.hide()
        self._set_hover(False)
