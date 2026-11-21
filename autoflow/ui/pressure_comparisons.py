"""Case-local ordered pressure pairs, persistent snapshots and background updates."""

import copy
import hashlib
import json
import os
from pathlib import Path
import uuid

import numpy as np
from PySide6 import QtWidgets

from ..core.plane_state import plane_signature, selected_metric
from ..task_control import TaskCancelled
from .analysis_plotting import analysis_palette, style_analysis_figure

PA_PER_MMHG = 133.322387415


def calculate_pressure_comparison(payload):
    from ..algorithms.metrics.plane_pressure import compute_plane_pressure_difference
    from ..algorithms.plane_distance import plane_centerline_distance
    data = payload['data']
    result = compute_plane_pressure_difference(payload['planes'], payload['metrics'],
        data['mask'], data['spacing'], data['origin'], data['pressure'], data['support'],
        branch_labels=data['branches'], labels3=data['labels3'], labels4=data['labels4'],
        field_spacing=data['field_spacing'])
    result.update(plane_centerline_distance(payload['planes'], data['mask'], data['spacing'],
                                           phase=payload['phase']))
    erosion = payload.get('support_erosion_iters', 0)
    if erosion > 0:
        hint = (f'Support erosion is {erosion}. Set Advanced Metrics → Pressure → Support erosion to 0 '
                'and recompute Pressure to check narrow vessel connections.')
        result['reason_t'] = [reason + '. ' + hint if 'connected pressure reference' in reason else reason
                              for reason in result['reason_t']]
    result['pressure_difference_mmHg_t'] = [None if v is None else v / PA_PER_MMHG
                                            for v in result['pressure_difference_Pa_t']]
    for name in ('mean', 'peak_abs'):
        value = result[name + '_Pa']
        result[name + '_mmHg'] = None if value is None else value / PA_PER_MMHG
    return {'request': payload, 'result': result}


class PressureComparisonMixin:
    def _pressure_history_source(self):
        ws = self.workspace
        return [str(ws.paths.flow_path or ws.paths.segmask_path), str(ws.input_state.source_group or '')]

    def _ensure_pressure_history(self):
        ws = self.workspace
        key = (id(ws), id(ws.derived), bool(ws.data_loaded), str(ws.paths.output_dir), *self._pressure_history_source())
        if key == getattr(self, '_pressure_history_key', None):
            return
        self._pressure_history_key = key
        if getattr(self, '_pressure_jobs', None) is not None:
            self._pressure_jobs.cancel()
        self._pressure_runtime = {}
        self._pressure_attempts = {}
        self._pressure_states = {}
        self._active_pressure_pair = None
        self._plane_pressure_result = None
        if not ws.data_loaded or not (ws.paths.output_dir or ws.paths.flow_path or ws.paths.segmask_path):
            return
        try:
            path = Path(self.pipeline._output_dir(ws, reserve=False)) / 'pressure_comparisons.json'
            saved = json.loads(path.read_text(encoding='utf-8'))
            if saved.get('source') == self._pressure_history_source():
                existing = {record['pair_id'] for record in ws.derived.plane_pressure_comparisons}
                ws.derived.plane_pressure_comparisons.extend(record for record in saved.get('comparisons', [])
                    if isinstance(record, dict) and len(record.get('plane_ids', [])) == 2
                    and record.get('pair_id') and record.get('pair_id') not in existing)
        except FileNotFoundError:
            pass
        except (OSError, ValueError, TypeError) as exc:
            self.log(f'Could not restore pressure comparisons: {exc}')

    def _save_pressure_history(self):
        ws = self.workspace
        if not ws.data_loaded or not (ws.paths.output_dir or ws.paths.flow_path or ws.paths.segmask_path):
            return
        path = Path(self.pipeline._output_dir(ws)) / 'pressure_comparisons.json'
        temporary = path.with_name(path.name + '.' + uuid.uuid4().hex + '.tmp')
        try:
            temporary.write_text(json.dumps(self.pipeline._json_safe({'schema_version': 1,
                'source': self._pressure_history_source(),
                'comparisons': ws.derived.plane_pressure_comparisons}), indent=2, allow_nan=False), encoding='utf-8')
            os.replace(temporary, path)
        except (OSError, ValueError, TypeError) as exc:
            self.log(f'Could not save pressure comparisons: {exc}')
        finally:
            temporary.unlink(missing_ok=True)

    def _pressure_record_indices(self, record):
        lookup = {plane.plane_id: i for i, plane in enumerate(self.workspace.planes)}
        return [lookup[pid] for pid in record['plane_ids'] if pid in lookup]

    def _pressure_plane_name(self, index):
        planes = self.workspace.planes
        name = planes[index].display_name if 0 <= index < len(planes) else ""
        return name or f"Plane {index}"

    def _pressure_parameter_receipt(self):
        ws = self.workspace
        keys = ('pressure_method', 'pressure_gradient_rho', 'pressure_gradient_viscosity',
                'pressure_gradient_smoothing_sigma', 'pressure_gradient_support_erosion_iters',
                'pressure_gradient_use_convective_acceleration')
        return json.dumps({'parameters': {key: getattr(ws.derived_params, key) for key in keys},
            'spacing': np.asarray(ws.resolution).tolist(), 'origin': np.asarray(ws.origin).tolist(),
            'rr_ms': float(ws.rr), 'phase_count': int(ws.time_count())}, sort_keys=True)

    def _pressure_comparison_signature(self, indices=None):
        ws = self.workspace
        if indices is None:
            indices = self._pressure_pair_indices()
        return (id(ws.derived), tuple(plane_signature(ws.planes[i]) for i in indices),
            int(ws.segmentation.revision), id(ws.derived.relative_pressure_array),
            id(ws.derived.pressure_gradient_support_mask),
            ws.derived.artifact_signatures.get('pressure', ''),
            self._pressure_parameter_receipt(),
            tuple(json.dumps({key: value for key, value in (selected_metric(ws, i) or {}).items()
                if key in ('relative_pressure_mean_Pa_t', 'relative_pressure_valid_cell_count_t', 'sample_valid_t')},
                sort_keys=True, default=str) for i in indices),
            'pressure' in ws.input_state.metadata.get('stale_metric_families', []))

    def _pressure_pair_unavailable(self, indices):
        ws = self.workspace
        if len(indices) != 2:
            return 'A compared plane was removed.'
        if 'pressure' in ws.input_state.metadata.get('stale_metric_families', []):
            return 'Pressure parameters changed. Recompute Pressure in Advanced Metrics.'
        if ws.derived.relative_pressure_array is None or ws.derived.pressure_gradient_support_mask is None:
            return 'Saved result; pressure fields are not loaded.'
        if any((selected_metric(ws, i) or {}).get('relative_pressure_mean_Pa_t') is None for i in indices):
            return 'Waiting for current plane pressure metrics.'
        return ''

    def _pressure_payload(self, indices, phase):
        from ..algorithms.geometry_grid import measurement_segmentation
        ws = self.workspace
        geometry = measurement_segmentation(ws, manual_planes=[ws.planes[i] for i in indices])
        if geometry.binary is None:
            raise ValueError('Segmentation is required for pressure sampling.')
        planes = [copy.deepcopy(ws.planes[i]) for i in indices]
        ids = [plane.plane_id for plane in planes]
        pair_id = hashlib.sha256(json.dumps(ids).encode()).hexdigest()[:24]
        return {'job_id': pair_id, 'case_key': self._pressure_history_key,
            'signature': self._pressure_comparison_signature(indices), 'plane_ids': ids,
            'plane_signatures': [plane_signature(plane) for plane in planes],
            'pressure_signature': ws.derived.artifact_signatures.get('pressure', ''),
            'pressure_parameters': self._pressure_parameter_receipt(),
            'segmentation_revision': int(ws.segmentation.revision),
            'support_erosion_iters': int(ws.derived_params.pressure_gradient_support_erosion_iters),
            'planes': planes, 'metrics': [selected_metric(ws, i) for i in indices], 'phase': int(phase),
            'data': {'mask': geometry.binary, 'spacing': geometry.spacing, 'origin': ws.origin.copy(),
                'branches': geometry.branches, 'labels3': geometry.labels_3d, 'labels4': geometry.labels,
                'pressure': ws.derived.relative_pressure_array, 'support': ws.derived.pressure_gradient_support_mask,
                'field_spacing': ws.resolution.copy()}}

    def _accept_pressure_comparison(self, output):
        request, result = output['request'], output['result']
        if request['case_key'] != getattr(self, '_pressure_history_key', None):
            return
        indices = self._pressure_record_indices(request)
        if len(indices) != 2 or request['signature'] != self._pressure_comparison_signature(indices):
            return
        record = {key: copy.deepcopy(request[key]) for key in ('plane_ids', 'plane_signatures',
            'pressure_signature', 'pressure_parameters', 'segmentation_revision')}
        record.update(pair_id=request['job_id'], result=result)
        records = self.workspace.derived.plane_pressure_comparisons
        records[:] = [item for item in records if item['pair_id'] != record['pair_id']] + [record]
        self._pressure_runtime[record['pair_id']] = request['signature']
        self._pressure_states[record['pair_id']] = ''
        self._active_pressure_pair = self._active_pressure_pair or record['pair_id']
        self._save_pressure_history()
        self._refresh_analysis_panel()

    def _pressure_comparison_failed(self, message):
        jobs = self._pressure_jobs
        self._pressure_states[jobs.active_id] = message
        self.log(message)
        self._refresh_analysis_panel()

    def _refresh_pressure_comparisons(self):
        self._ensure_pressure_history()
        ws = self.workspace
        records = ws.derived.plane_pressure_comparisons
        for record in records:
            pair_id = record['pair_id']
            indices = self._pressure_record_indices(record)
            signature = self._pressure_comparison_signature(indices)
            if self._pressure_runtime.get(pair_id) == signature:
                continue
            reason = self._pressure_pair_unavailable(indices)
            if reason:
                geometry_matches = len(indices) == 2 and record['plane_signatures'] == [plane_signature(ws.planes[i]) for i in indices]
                params_match = record.get('pressure_parameters') == self._pressure_parameter_receipt()
                seg_matches = record.get('segmentation_revision') == int(ws.segmentation.revision)
                field_matches = not (record.get('pressure_signature') and ws.derived.artifact_signatures.get('pressure')) or record['pressure_signature'] == ws.derived.artifact_signatures.get('pressure')
                saved = reason.startswith('Saved result') and geometry_matches and params_match and seg_matches and field_matches
                self._pressure_states[pair_id] = reason if saved else 'Stale: ' + reason
                if reason.startswith('Saved result') and not saved:
                    self._pressure_states[pair_id] = 'Stale: plane, segmentation or pressure settings changed.'
                continue
            if self._pressure_attempts.get(pair_id) == signature:
                continue
            self._pressure_attempts[pair_id] = signature
            try:
                payload = self._pressure_payload(indices, record['result'].get('distance_phase', ws.current_t))
            except Exception as exc:
                self._pressure_states[pair_id] = 'Stale: ' + str(exc)
                continue
            if getattr(self, '_pressure_jobs', None) is None:
                from .plane_tasks import PlaneCalculationQueue
                self._pressure_jobs = PlaneCalculationQueue(self, calculator=calculate_pressure_comparison)
                self._pressure_jobs.ready.connect(self._accept_pressure_comparison)
                self._pressure_jobs.failed.connect(self._pressure_comparison_failed)
            self._pressure_states[pair_id] = 'Updating pressure comparison…'
            self._pressure_jobs.submit(payload)
        combo = getattr(self, 'combo_pressure_pair', None)
        if combo is None:
            return
        combo.blockSignals(True)
        combo.clear()
        for record in records:
            indices = self._pressure_record_indices(record)
            title = (' − '.join(self._pressure_plane_name(i) for i in indices)
                     if len(indices) == 2 else 'Removed plane pair')
            combo.addItem(title, record['pair_id'])
        index = combo.findData(self._active_pressure_pair)
        combo.setCurrentIndex(max(0, index) if records else -1)
        combo.setEnabled(bool(records))
        self._active_pressure_pair = combo.currentData()
        combo.blockSignals(False)
        record = next((item for item in records if item['pair_id'] == self._active_pressure_pair), None)
        self._plane_pressure_result = None if record is None else dict(record['result'],
            indices=self._pressure_record_indices(record), pair_id=record['pair_id'])

    def _on_pressure_pair_changed(self, _index=None):
        self._active_pressure_pair = self.combo_pressure_pair.currentData()
        self._refresh_analysis_panel()

    def _calculate_plane_pressure_difference(self):
        if self._plane_edit_enabled or self._pipeline_running_guard('calculating pressure difference'):
            return
        self._ensure_pressure_history()
        indices = self._pressure_pair_indices()
        reason = self._pressure_pair_unavailable(indices)
        if reason:
            QtWidgets.QMessageBox.information(self, 'Pressure Difference', reason +
                '\nCompute current Pressure and plane metrics in Hemodynamics → Advanced Metrics.')
            return
        try:
            payload = self._pressure_payload(indices, self.workspace.current_t)
            output = self._run_modal_task('Pressure Difference', 'Checking pressure support…',
                lambda _progress, _log: calculate_pressure_comparison(payload))
        except TaskCancelled:
            return
        except Exception as exc:
            self.log(f'Pressure difference failed: {exc}')
            QtWidgets.QMessageBox.information(self, 'Pressure Difference', str(exc))
            return
        self._active_pressure_pair = payload['job_id']
        self._accept_pressure_comparison(output)
        self._show_measurements('plane_pressure_difference')

    def _plot_plane_pressure_difference(self):
        result = getattr(self, '_plane_pressure_result', None)
        state = getattr(self, '_pressure_states', {}).get(result.get('pair_id'), '') if result else ''
        if result is None or state.startswith(('Stale:', 'Updating', 'Plane calculation failed')):
            message = state or 'Select two planes, then right-click in Browser → Calculate Pressure Difference.'
            self.label_pwv_status.setText(message)
            self._clear_pwv_axes(message, title='Plane Pressure Difference')
            return
        from .app import _flowrate_display_curve
        values = np.asarray(result['pressure_difference_Pa_t'], dtype=float)
        current = int(np.clip(self.workspace.current_t, 0, max(0, values.size - 1)))
        first, last = result['indices']
        title = ' − '.join(self._pressure_plane_name(i) for i in (first, last))
        if np.any(np.isfinite(values)):
            self.fig_pwv.clear()
            axes = self.fig_pwv.add_subplot(111)
            colors = analysis_palette(self)
            x, y = _flowrate_display_curve(values, order=self._flowrate_spline_order())
            axes.plot(x, y, color=colors['curve'])
            axes.plot(np.arange(values.size), values, color=colors['curve'], marker='o', linestyle='none', markersize=3)
            axes.axhline(0, color=colors['spine'], linewidth=.7)
            axes.axvline(current, color=colors['cursor'], linestyle='--', linewidth=.8)
            axes.set(title=title, xlabel='Cardiac phase', ylabel='Pressure difference (Pa)')
            secondary = axes.secondary_yaxis('right', functions=(lambda pa: pa / PA_PER_MMHG, lambda mmhg: mmhg * PA_PER_MMHG))
            secondary.set_ylabel('mmHg', color=colors['detail_label'])
            secondary.tick_params(colors=colors['detail_label'])
            style_analysis_figure(self)
            self.canvas_pwv.draw_idle()
        else:
            reasons = list(dict.fromkeys(reason for reason in result['reason_t'] if reason))
            self._clear_pwv_axes('\n'.join(reasons) or 'No valid pressure samples.', title=title)
        def number(value):
            return '—' if value is None or not np.isfinite(value) else f'{float(value):.4g}'
        def both(value):
            return '—' if value is None or not np.isfinite(value) else f'{number(value)} Pa / {number(value / PA_PER_MMHG)} mmHg'
        notes = f"{int(np.count_nonzero(result['valid_t']))}/{values.size} phases available"
        distance = result.get('centerline_distance_mm')
        if distance is not None:
            notes += f'\nCentreline distance: {number(distance)} mm (phase {result["distance_phase"]})'
        elif result.get('distance_reason'):
            notes += '\nCentreline distance unavailable: ' + result['distance_reason']
        if values.size and result['reason_t'][current]:
            notes += '\n' + result['reason_t'][current]
        if state:
            notes += '\n' + state
        value = values[current] if values.size else None
        self.label_pwv_status.set_measurement(title, f'Phase {current}', number(value),
            f'Pa / {number(value / PA_PER_MMHG) if value is not None else "—"} mmHg',
            [('Cycle mean', both(result['mean_Pa'])), ('Peak |Δp|', both(result['peak_abs_Pa']))],
            notes=notes, plain_text=f'{title}\nPhase {current}: {both(value)}\nCycle mean: {both(result["mean_Pa"])}\nPeak |Δp|: {both(result["peak_abs_Pa"])}\n{notes}')
