"""One numerical plane job at a time, with latest requests keyed by plane ID."""

from collections import Counter, OrderedDict
from concurrent.futures import ThreadPoolExecutor, wait
import copy
import threading
import numpy as np

from PySide6 import QtCore

from ..task_control import CancellationToken, TaskCancelled, task_scope, check_cancelled


# Each serial worker owns its VTK datasets. The idle queue releases the
# thread and these references after a burst of edits.
_worker_geometry = threading.local()


def calculate_plane(payload, *, reuse_geometry=False):
    if payload.get("track_roi") is not None:
        from .contour_tracking import track_roi_operations

        track = payload["track_roi"]
        updates, missed, note = track_roi_operations(
            payload["plane"], track["mag"], track["spacing"], track["basis"],
            track["reference_frame"], track["polygon"],
        )
        return {"request": payload, "tracked_operations": updates, "tracking_missed": missed, "tracking_note": note}

    from ..algorithms.metrics.planes import compute_plane_metrics
    from ..algorithms.metrics.plane_derived import summarize_plane_derived_metrics, _prepare_plane_tke
    from ..algorithms.metrics.sampling import PlaneSamplingContext
    from ..core.plane_state import plane_signature, requires_manual_contour, has_manual_contour

    plane = payload["plane"]
    data = payload["data"]
    from ..case_types import MeasurementNoiseConfig
    from ..algorithms.noise_removal import build_measurement_noise_mask
    noise_config = MeasurementNoiseConfig.from_dict(data.get("measurement_noise_config", {}))
    noise_mask = data.get("noise_keep_mask") if noise_config.enabled else None
    if noise_mask is None:
        noise_mask, noise_report = build_measurement_noise_mask(data.get("mag"), data["flow"], data.get("venc"), noise_config,
            spacing=data.get("field_spacing", data["spacing"]))
    else:
        noise_report = dict(data.get("measurement_noise_result", {}), enabled=True,
                            parameters=noise_config.to_dict(), scope="plane_flow_velocity")
    contour_note = ''
    contour_labels = {}
    if payload.get('auto_contour'):
        from ..algorithms.plane_contour import automatic_lumen_contours
        operations, contour_note = automatic_lumen_contours(plane,
            None if data['source'] == 'manual_contours' else data['mask'], data['spacing'],
            mag=data.get('mag'), flow=data['flow'], reference=data.get('pcmra'),
            labels=data['labels4'] if data['labels4'] is not None else data['labels3'],
            label_by_phase=contour_labels)
        if not operations and not has_manual_contour(plane):
            return {'request': payload, 'metric': {}, 'contour_note': contour_note}
        operations.update(copy.deepcopy(plane.roi_edit_operations))
        plane.roi_edit_operations = operations
        plane.placement['contour_source'] = 'automatic_lumen'
    sources = tuple(data[key] for key in ("mask", "branches", "labels3", "labels4"))
    all_explicit = all(
        any(op.get('mode') == 'replace' and len(op.get('polygon', [])) >= 3
            for op in plane.roi_edit_operations.get(str(t), []))
        for t in range(data['flow'].shape[3]))
    explicit_only = (requires_manual_contour(plane) and has_manual_contour(plane)) or all_explicit
    key = (payload.get("input_signature"), tuple(data["spacing"]), tuple(data["origin"]),
           int(getattr(plane, "segmentation_label", 0) or 0), explicit_only)
    previous = getattr(_worker_geometry, "entry", None) if reuse_geometry else None
    if previous and previous[0] == key and all(a is b for a, b in zip(previous[1], sources)):
        context = previous[2]
    else:
        if previous:
            previous[2].close()
            del _worker_geometry.entry
        context = PlaneSamplingContext(data["mask"], data["spacing"], data["origin"], [plane],
            branch_labels_3d=data["branches"], segmentation_labels_3d=data["labels3"],
            segmentation_labels_4d=data["labels4"], voxel_centered=True,
            explicit_roi_only=explicit_only)
        if reuse_geometry:
            _worker_geometry.entry = (key, sources, context)
    geometry = copy.copy(plane)
    geometry.geometry_revision = geometry.roi_revision = 0
    if all_explicit:
        geometry.placement = dict(geometry.placement, manual_geometry=False, contour_source='automatic_lumen')
    sample_key = (key, plane_signature(geometry))
    cut_geometry = copy.copy(geometry)
    cut_geometry.roi_edit_operations = {}
    cut_geometry_key = (key, plane_signature(cut_geometry))
    cached = getattr(_worker_geometry, 'flow_entry', None) if reuse_geometry else None
    reuse_flow = bool(payload.get('input_signature') and cached is not None
                      and cached[0] == sample_key and cached[1] is context)
    if reuse_flow:
        # Done changes revision counters, not the already sampled physical cut.
        previous_slices = context.slice_caches.get(cached[2])
        context.slice_caches.clear()
        if previous_slices is not None:
            context.slice_caches[(plane.plane_id, plane.geometry_revision, plane.roi_revision)] = previous_slices
    else:
        reusable_slices = (context.slice_caches.get(cached[2]) if cached is not None
            and cached[1] is context and cached[4] == cut_geometry_key else None)
        context.slice_caches.clear()
        if reusable_slices is not None:
            # Re-resolve temporal dependencies after an ROI change, retaining
            # unchanged observed cut cells and sampling each frame's fields.
            kept = {k: v for k, v in reusable_slices.items() if k not in
                    ('_observed_roi_frames', '_resolved_roi_frames', '_roi_frame_provenance')}
            context.slice_caches[(plane.plane_id, plane.geometry_revision, plane.roi_revision)] = kept
    try:
        if reuse_flow:
            metrics = [dict(cached[3])]
            metrics[0].update(geometry_revision=plane.geometry_revision, roi_revision=plane.roi_revision)
        else:
            metrics = compute_plane_metrics(data["flow"], data["mask"], data["spacing"], data["origin"],
                [plane], RR=data["rr"], branch_labels_3d=data["branches"],
                segmentation_labels_3d=data["labels3"], segmentation_labels_4d=data["labels4"],
                path_info=data["path_info"], forks=data["forks"], paths=data["paths"],
                sampling_context=context, flow_spacing=data.get("field_spacing", data["spacing"]), noise_keep_mask=noise_mask)
            check_cancelled()
        if reuse_geometry and metrics:
            _worker_geometry.flow_entry = (sample_key, context,
                (plane.plane_id, plane.geometry_revision, plane.roi_revision), dict(metrics[0]), cut_geometry_key)
        if not payload.get('preview') and (any(data.get(name) is not None for name in ("tke", "pg", "pressure")) or data.get("wss")):
            tke = data.get('tke')
            if tke is not None:
                tke_key = (payload.get('input_signature'), id(data['mask']), id(tke))
                previous_tke = getattr(_worker_geometry, 'tke_entry', None) if reuse_geometry else None
                if previous_tke is not None and previous_tke[0] == tke_key:
                    tke = previous_tke[1]
                else:
                    tke = _prepare_plane_tke(data['mask'], tke, data.get('field_spacing', data['spacing']))
                    if reuse_geometry and tke.nbytes <= 128 * 1024 ** 2:
                        _worker_geometry.tke_entry = (tke_key, tke)
            summary, _ = summarize_plane_derived_metrics(plane, data['mask'], data['spacing'], data['origin'],
                branch_labels_3d=data['branches'], segmentation_labels_3d=data['labels3'],
                segmentation_labels_4d=data['labels4'], tke_array=tke, _tke_prepared=True,
                pressure_gradient_array=data['pg'], relative_pressure_array=data['pressure'],
                wss_surfaces=data['wss'], pressure_gradient_support_mask=data.get('pressure_support'),
                sampling_context=context, branch_grid=context.branch_grid,
                mask_phase_lookup=context.phase_lookup, support_mesh_cache=context.support_mesh_cache,
                field_spacing=data.get('field_spacing', data['spacing']), include_pixelwise=False)
            if metrics:
                metrics[0].update(summary)
        from ..algorithms.geometry_grid import QUANTITATIVE_POLICY
        metric = dict(metrics[0]) if metrics else {}
        if metric:
            metric.update(roi_geometry_source=data["source"],
                roi_spacing_mm=np.asarray(data["spacing"]).tolist(), roi_geometry_policy=QUANTITATIVE_POLICY,
                measurement_noise=noise_report)
        counts = Counter(contour_labels.values())
        return {"request": payload, "metric": metric, "contour_note": contour_note,
                "contour_label": max(counts, key=counts.get, default=0),
                "measurement_noise_mask": noise_mask, "measurement_noise_result": noise_report}
    finally:
        if reuse_geometry:
            context.trim()
        else:
            context.close()


class _PlaneWorker(QtCore.QObject):
    ready = QtCore.Signal(object)
    failed = QtCore.Signal(str)
    done = QtCore.Signal()

    def __init__(self, payload, token, calculator):
        super().__init__()
        self.payload, self.token, self.calculator = payload, token, calculator

    @QtCore.Slot()
    def run(self):
        try:
            with task_scope(self.token):
                if self.calculator is calculate_plane:
                    sources = self.payload['data'].get('wss') or []
                    if sources:
                        key = (self.payload.get('input_signature'), tuple(
                            (id(surface), surface.GetMTime() if hasattr(surface, 'GetMTime') else None) for surface in sources))
                        previous = getattr(_worker_geometry, 'wss_entry', None)
                        if previous is None or previous[0] != key:
                            owned = [surface.copy(deep=True) if hasattr(surface, 'GetMTime') else copy.deepcopy(surface)
                                     for surface in sources]
                            _worker_geometry.wss_entry = (key, sources, owned)
                        self.payload['data']['wss'] = _worker_geometry.wss_entry[2]
                    result = calculate_plane(self.payload, reuse_geometry=True)
                else:
                    result = self.calculator(self.payload)
                self.token.check()
                self.ready.emit(result)
        except TaskCancelled:
            pass
        except Exception as exc:
            self.failed.emit(f"Plane calculation failed: {type(exc).__name__}: {exc}")
        finally:
            self.done.emit()


class PlaneCalculationQueue(QtCore.QObject):
    ready = QtCore.Signal(object)
    failed = QtCore.Signal(str)
    idle = QtCore.Signal()

    def __init__(self, parent=None, calculator=calculate_plane):
        super().__init__(parent)
        self.calculator = calculator
        self.pending = OrderedDict()
        self.executor = self.future = self.worker = self.token = None
        self.active_id = None
        self._release_timer = QtCore.QTimer(self)
        self._release_timer.setSingleShot(True)
        self._release_timer.setInterval(30_000)
        self._release_timer.timeout.connect(self._release_executor)

    def _release_executor(self):
        if self.executor is not None and not self.is_running:
            self.executor.shutdown(wait=False)
            self.executor = None

    @property
    def is_running(self):
        return self.worker is not None or bool(self.pending)

    def is_tracking(self, plane_id):
        pending = self.pending.get(plane_id)
        if pending is not None and pending.get("track_roi") is not None:
            return True
        return (self.active_id == plane_id and self.worker is not None
                and not self.token.cancelled and self.worker.payload.get("track_roi") is not None)

    def submit(self, payload):
        key = payload.get("job_id") or payload["plane"].plane_id
        self.pending[key] = payload
        if key == self.active_id and self.token is not None:
            self.token.cancel()
        self._start()

    def _start(self):
        if self.worker is not None or not self.pending:
            return
        self.active_id, payload = self.pending.popitem(last=False)
        # Own VTK surfaces in this worker; GUI mappers keep their originals.
        payload = dict(payload, data=dict(payload["data"]))
        payload["data"]["wss"] = list(payload['data'].get('wss') or [])
        self.token = CancellationToken()
        self._release_timer.stop()
        if self.executor is None:
            self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="autoflow-plane")
        self.worker = _PlaneWorker(payload, self.token, self.calculator)
        self.worker.ready.connect(self._deliver)
        self.worker.failed.connect(self._failed)
        self.worker.done.connect(self._finished)
        self.future = self.executor.submit(self.worker.run)

    @QtCore.Slot(object)
    def _deliver(self, result):
        if self.token is not None and not self.token.cancelled:
            self.ready.emit(result)

    @QtCore.Slot(str)
    def _failed(self, message):
        if self.token is not None and not self.token.cancelled:
            self.failed.emit(message)

    @QtCore.Slot()
    def _finished(self):
        self.future = self.worker = self.token = None
        self.active_id = None
        if self.pending:
            self._start()
        else:
            self._release_timer.start()
            self.idle.emit()

    def cancel(self):
        self.pending.clear()
        if self.token is not None:
            self.token.cancel()

    def cancel_plane(self, plane_id):
        self.pending.pop(plane_id, None)
        if self.active_id == plane_id and self.token is not None:
            self.token.cancel()

    def close(self, timeout_ms=10000):
        self.cancel()
        self._release_timer.stop()
        if self.future is not None and wait([self.future], timeout=timeout_ms / 1000).not_done:
            return False
        if self.executor is not None:
            self.executor.shutdown(wait=True)
            self.executor = None
        return True
