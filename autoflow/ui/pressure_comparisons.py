"""Case-local ordered pressure pairs, persistent snapshots and background updates."""

import copy
import hashlib
import json
import os
from pathlib import Path
import uuid

import numpy as np

from ..core.plane_state import plane_signature, selected_metric
from ..task_control import TaskCancelled
from .analysis_plotting import analysis_palette, style_analysis_figure

PA_PER_MMHG = 133.322387415
PAIR_METHODS = {'field': 'Reconstructed pressure field', 'advective': 'Advective pressure difference',
                'bernoulli': 'Modified Bernoulli', 'virtual_work': 'Local virtual work (experimental)'}
PAIR_METHOD_HELP = {
    'field': 'Compares the reconstructed pressure across both cuts using a shared pressure reference.',
    'advective': 'Estimates the advective component and assumes comparable flow through both cuts.',
    'bernoulli': 'Uses peak velocities normal to the upstream and jet-throat cuts.',
    'virtual_work': 'Experimental estimate from velocity in the connected vessel segment between both cuts.',
}


def calculate_pressure_comparison(payload):
    from ..algorithms.metrics.plane_pressure import compute_plane_pressure_difference
    from ..algorithms.plane_distance import plane_centerline_distance
    data = payload['data']
    method = payload.get('method', 'field')
    if method == 'field':
        result = compute_plane_pressure_difference(payload['planes'], payload['metrics'],
            data['mask'], data['spacing'], data['origin'], data['pressure'], data['support'],
            branch_labels=data['branches'], labels3=data['labels3'], labels4=data['labels4'],
            field_spacing=data['field_spacing'])
        result['reconstruction_method'] = payload.get('reconstruction_method', 'ppe')
    else:
        from ..algorithms.metrics.pressure_pair_methods import compute_velocity_pressure_difference
        result = compute_velocity_pressure_difference(payload['planes'], data, method,
            payload['rho'], payload['viscosity'], payload['rr_ms'])
    result['method'] = method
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
        self._pressure_target_ids = []
        self._pressure_target_method = 'field'
        self._pressure_pending_reason = ''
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

    def _pressure_method_label(self, method, reconstruction=None):
        if method == 'field':
            name = reconstruction or self.workspace.derived_params.pressure_method
            return f'Reconstructed field ({name.upper()})'
        return PAIR_METHODS[method]

    def _pressure_parameter_receipt(self, method='field'):
        ws = self.workspace
        keys = ('pressure_method', 'pressure_gradient_rho', 'pressure_gradient_viscosity',
                'pressure_gradient_smoothing_sigma', 'pressure_gradient_support_erosion_iters',
                'pressure_gradient_use_convective_acceleration')
        if method != 'field':
            from ..algorithms.noise_removal import measurement_noise_parameters
            return json.dumps({'method': method, 'rho': ws.derived_params.pressure_gradient_rho,
                'viscosity': ws.derived_params.pressure_gradient_viscosity if method == 'virtual_work' else None,
                'spacing': np.asarray(ws.resolution).tolist(), 'origin': np.asarray(ws.origin).tolist(),
                'rr_ms': float(ws.rr), 'phases': int(ws.time_count()),
                'noise': measurement_noise_parameters(ws.measurement_noise_params)}, sort_keys=True)
        return json.dumps({'parameters': {key: getattr(ws.derived_params, key) for key in keys},
            'spacing': np.asarray(ws.resolution).tolist(), 'origin': np.asarray(ws.origin).tolist(),
            'rr_ms': float(ws.rr), 'phase_count': int(ws.time_count())}, sort_keys=True)

    def _pressure_comparison_signature(self, indices=None, method='field'):
        ws = self.workspace
        if indices is None:
            indices = self._pressure_pair_indices()
        if method != 'field':
            return (method, id(ws.flow_raw), id(ws.mag_raw), id(ws.segmask_raw), id(ws.segmask_binary),
                    id(ws.segmask_labels), id(ws.segmask_labels_3d), id(ws.segmentation_analysis_binary),
                    id(ws.segmentation_analysis_labels), id(ws.branch_labels), int(ws.segmentation.revision),
                    tuple(np.asarray(ws.venc).reshape(-1)), self._pressure_parameter_receipt(method),
                    tuple(plane_signature(ws.planes[i]) for i in indices))
        return (id(ws.derived), tuple(plane_signature(ws.planes[i]) for i in indices),
            int(ws.segmentation.revision), id(ws.derived.relative_pressure_array),
            id(ws.derived.pressure_gradient_support_mask),
            ws.derived.artifact_signatures.get('pressure', ''),
            self._pressure_parameter_receipt(),
            tuple(json.dumps({key: value for key, value in (selected_metric(ws, i) or {}).items()
                if key in ('relative_pressure_mean_Pa_t', 'relative_pressure_valid_cell_count_t', 'sample_valid_t')},
                sort_keys=True, default=str) for i in indices),
            'pressure' in ws.input_state.metadata.get('stale_metric_families', []))

    def _pressure_pair_unavailable(self, indices, method='field'):
        ws = self.workspace
        if len(indices) != 2:
            return 'A compared plane was removed.'
        if method != 'field':
            return '' if ws.flow_raw is not None else 'Saved result; velocity data are not loaded.'
        if 'pressure' in ws.input_state.metadata.get('stale_metric_families', []):
            return 'Pressure parameters changed. Recompute Pressure in Advanced Metrics.'
        if ws.derived.relative_pressure_array is None or ws.derived.pressure_gradient_support_mask is None:
            return 'Saved result; pressure fields are not loaded.'
        if any((selected_metric(ws, i) or {}).get('relative_pressure_mean_Pa_t') is None for i in indices):
            return 'Waiting for current plane pressure metrics.'
        return ''

    def _pressure_payload(self, indices, phase, method='field'):
        from ..algorithms.geometry_grid import measurement_segmentation
        ws = self.workspace
        geometry = measurement_segmentation(ws, manual_planes=[ws.planes[i] for i in indices])
        if geometry.binary is None:
            raise ValueError('Segmentation is required for pressure sampling.')
        planes = [copy.deepcopy(ws.planes[i]) for i in indices]
        ids = [plane.plane_id for plane in planes]
        identity = ids if method == 'field' else [*ids, method]
        pair_id = hashlib.sha256(json.dumps(identity).encode()).hexdigest()[:24]
        noise_mask = None
        if method != 'field':
            from ..algorithms.noise_removal import ensure_measurement_noise_mask
            noise_mask = ensure_measurement_noise_mask(ws)
        return {'job_id': pair_id, 'case_key': self._pressure_history_key,
            'signature': self._pressure_comparison_signature(indices, method), 'plane_ids': ids, 'method': method,
            'rho': float(ws.derived_params.pressure_gradient_rho), 'rr_ms': float(ws.rr),
            'viscosity': float(ws.derived_params.pressure_gradient_viscosity),
            'reconstruction_method': ws.derived_params.pressure_method,
            'plane_signatures': [plane_signature(plane) for plane in planes],
            'pressure_signature': ws.derived.artifact_signatures.get('pressure', '') if method == 'field' else '',
            'pressure_parameters': self._pressure_parameter_receipt(method),
            'segmentation_revision': int(ws.segmentation.revision),
            'support_erosion_iters': int(ws.derived_params.pressure_gradient_support_erosion_iters),
            'planes': planes, 'metrics': [selected_metric(ws, i) for i in indices], 'phase': int(phase),
            'data': {'mask': geometry.binary, 'spacing': geometry.spacing, 'origin': ws.origin.copy(),
                'branches': geometry.branches, 'labels3': geometry.labels_3d, 'labels4': geometry.labels,
                'pressure': ws.derived.relative_pressure_array, 'support': ws.derived.pressure_gradient_support_mask,
                'field_spacing': ws.resolution.copy(), 'flow': ws.flow_raw, 'noise_mask': noise_mask}}

    def _accept_pressure_comparison(self, output):
        request, result = output['request'], output['result']
        if request['case_key'] != getattr(self, '_pressure_history_key', None):
            return
        indices = self._pressure_record_indices(request)
        if len(indices) != 2 or request['signature'] != self._pressure_comparison_signature(indices, request.get('method', 'field')):
            return
        record = {key: copy.deepcopy(request[key]) for key in ('plane_ids', 'plane_signatures',
            'pressure_signature', 'pressure_parameters', 'segmentation_revision')}
        record.update(pair_id=request['job_id'], method=request.get('method', 'field'), result=result)
        records = self.workspace.derived.plane_pressure_comparisons
        records[:] = [item for item in records if item['pair_id'] != record['pair_id']] + [record]
        self._pressure_runtime[record['pair_id']] = request['signature']
        self._pressure_states[record['pair_id']] = ''
        self._active_pressure_pair = self._active_pressure_pair or record['pair_id']
        self._save_pressure_history()
        self._refresh_analysis_panel()

    def _pressure_comparison_failed(self, message):
        jobs = self._pressure_jobs
        self._pressure_states[jobs.active_id] = 'Stale: ' + message
        self.log(message)
        self._refresh_analysis_panel()

    def _refresh_pressure_comparisons(self):
        self._ensure_pressure_history()
        ws = self.workspace
        records = ws.derived.plane_pressure_comparisons
        for record in records:
            pair_id = record['pair_id']
            indices = self._pressure_record_indices(record)
            method = record.get('method', 'field')
            signature = self._pressure_comparison_signature(indices, method)
            if self._pressure_runtime.get(pair_id) == signature:
                continue
            reason = self._pressure_pair_unavailable(indices, method)
            if reason:
                geometry_matches = len(indices) == 2 and record['plane_signatures'] == [plane_signature(ws.planes[i]) for i in indices]
                params_match = record.get('pressure_parameters') == self._pressure_parameter_receipt(method)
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
                payload = self._pressure_payload(indices, record['result'].get('distance_phase', ws.current_t), method)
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
        # Each ordered pair appears once. Its method selector switches between saved estimates.
        if not self._pressure_target_ids and records:
            initial = next((item for item in records if item['pair_id'] == self._active_pressure_pair), records[0])
            self._pressure_target_ids = initial['plane_ids']
            self._pressure_target_method = initial.get('method', 'field')
        method = self._pressure_target_method
        groups = {}
        for item in records:
            key = tuple(item['plane_ids'])
            if key not in groups or item.get('method', 'field') == method:
                groups[key] = item
        target = tuple(self._pressure_target_ids)
        if target and target not in groups:
            groups[target] = {'plane_ids': list(target), 'pair_id': None}
        combo.blockSignals(True)
        combo.clear()
        for ids, item in groups.items():
            indices = self._pressure_record_indices(item)
            title = (' − '.join(self._pressure_plane_name(i) for i in indices)
                     if len(indices) == 2 else 'Removed plane pair')
            combo.addItem(title, item['pair_id'])
            if ids == target:
                current = combo.count()-1
        combo.setCurrentIndex(current if target else -1)
        combo.setEnabled(bool(groups))
        combo.blockSignals(False)
        selector = self.combo_pressure_method
        selector.blockSignals(True)
        selector.setItemText(0, self._pressure_method_label('field'))
        selector.setCurrentIndex(selector.findData(method))
        selector.setToolTip(PAIR_METHOD_HELP.get(method, ''))
        selector.setEnabled(bool(target))
        selector.blockSignals(False)
        record = groups.get(target)
        if record and (record.get('method', 'field') != method or 'result' not in record):
            record = None
        self._active_pressure_pair = record['pair_id'] if record else None
        self._plane_pressure_result = None if record is None else dict(record['result'],
            indices=self._pressure_record_indices(record), pair_id=record['pair_id'])

    def _on_pressure_pair_changed(self, _index=None):
        pair_id = self.combo_pressure_pair.currentData()
        record = next((item for item in self.workspace.derived.plane_pressure_comparisons
                       if item['pair_id'] == pair_id), None)
        if record:
            self._pressure_target_ids = record['plane_ids']
            self._pressure_target_method = record.get('method', 'field')
            self._pressure_pending_reason = ''
            self._refresh_analysis_panel()

    def _on_pressure_method_changed(self, _index=None):
        self._pressure_target_method = self.combo_pressure_method.currentData() or 'field'
        indices = self._pressure_record_indices({'plane_ids': self._pressure_target_ids})
        record = next((item for item in self.workspace.derived.plane_pressure_comparisons
                       if item['plane_ids'] == self._pressure_target_ids
                       and item.get('method', 'field') == self._pressure_target_method), None)
        if record:
            self._pressure_pending_reason = ''
            self._refresh_analysis_panel()
        else:
            self._run_pressure_pair(indices, self._pressure_target_method)

    def _calculate_plane_pressure_difference(self, method):
        if self._plane_edit_enabled or self._pipeline_running_guard('calculating pressure difference'):
            return
        self._ensure_pressure_history()
        indices = self._pressure_pair_indices()
        if len(indices) != 2:
            return
        self._pressure_target_ids = [self.workspace.planes[i].plane_id for i in indices]
        self._pressure_target_method = method
        self._run_pressure_pair(indices, method)

    def _run_pressure_pair(self, indices, method):
        reason = self._pressure_pair_unavailable(indices, method)
        self._pressure_pending_reason = ''
        if reason:
            self._pressure_pending_reason = ('Compute Pressure and current plane metrics, or select a velocity-based method.'
                                            if method == 'field' and len(indices) == 2 else reason)
            self._show_measurements('plane_pressure_difference')
            return
        try:
            payload = self._pressure_payload(indices, self.workspace.current_t, method)
            output = self._run_modal_task('Pressure Difference', 'Calculating pressure difference…',
                lambda _progress, _log: calculate_pressure_comparison(payload))
        except TaskCancelled:
            self._pressure_pending_reason = 'Pressure calculation cancelled.'
        except Exception as exc:
            self._pressure_pending_reason = str(exc)
            self.log(f'Pressure difference failed: {exc}')
        else:
            self._active_pressure_pair = payload['job_id']
            self._accept_pressure_comparison(output)
        self._show_measurements('plane_pressure_difference')

    def _plot_plane_pressure_difference(self):
        result = getattr(self, '_plane_pressure_result', None)
        state = getattr(self, '_pressure_states', {}).get(result.get('pair_id'), '') if result else ''
        if result is None or state.startswith(('Stale:', 'Updating', 'Plane calculation failed')):
            message = state or getattr(self, '_pressure_pending_reason', '') or 'Select two planes, then right-click in Browser → Calculate Pressure Difference.'
            self.label_pwv_status.setText(message)
            self._clear_pwv_axes('', title='')
            return
        from .app import _flowrate_display_curve
        values_pa = np.asarray(result['pressure_difference_Pa_t'], dtype=float)
        values = values_pa / PA_PER_MMHG
        current = int(np.clip(self.workspace.current_t, 0, max(0, values.size - 1)))
        if np.any(np.isfinite(values)):
            self.fig_pwv.clear()
            axes = self.fig_pwv.add_subplot(111)
            colors = analysis_palette(self)
            x, y = _flowrate_display_curve(values, order=self._flowrate_spline_order())
            axes.plot(x + 1, y, color=colors['curve'])
            axes.plot(np.arange(1, values.size + 1), values, color=colors['curve'],
                      marker='o', linestyle='none', markersize=3)
            axes.axhline(0, color=colors['spine'], linewidth=.7)
            axes.axvline(current + 1, color=colors['cursor'], linestyle='--', linewidth=.8)
            axes.set(xlabel='Cardiac phase', ylabel='Pressure difference (mmHg)')
            style_analysis_figure(self)
            self.canvas_pwv.draw_idle()
        else:
            self._clear_pwv_axes('', title='')

        def number(value):
            return '—' if value is None or not np.isfinite(value) else f'{float(value):.4g}'

        def mmhg(value):
            return number(value / PA_PER_MMHG) if value is not None else '—'

        def both(value):
            return '—' if value is None or not np.isfinite(value) else f'{number(value)} Pa / {mmhg(value)} mmHg'

        notes = []
        available = int(np.count_nonzero(result['valid_t']))
        if available < values.size:
            notes.append(f'{available}/{values.size} valid phases')
        if not available:
            reasons = list(dict.fromkeys(reason for reason in result['reason_t'] if reason))
            notes.extend(reasons or ['No valid pressure samples.'])
        elif result['reason_t'][current]:
            notes.append(result['reason_t'][current])
        if state:
            notes.append(state)

        distance = result.get('centerline_distance_mm')
        distance_details = ''
        if distance is not None:
            phase = result.get('distance_phase')
            distance_details = f'Centreline distance: {number(distance)} mm'
            if phase is not None:
                distance_details += f' (phase {phase + 1})'
        elif result.get('distance_reason'):
            distance_details = 'Centreline distance unavailable: ' + result['distance_reason']

        first, last = result['indices']
        pair = ' − '.join(self._pressure_plane_name(i) for i in (first, last))
        phase_label = f'Phase {current + 1}/{values.size}' if values.size else ''
        value_pa = values_pa[current] if values.size else None
        statistics = [('Cycle mean', result['mean_Pa']), ('Peak |Δp|', result['peak_abs_Pa'])]
        method = self._pressure_method_label(result.get('method', 'field'), result.get('reconstruction_method'))
        report = [pair, f'Method: {method}',
                  f'{phase_label}: {both(value_pa)}' if phase_label else '',
                  *(f'{name}: {both(value)}' for name, value in statistics), *notes, distance_details]
        self.label_pwv_status.set_measurement('', '', mmhg(value_pa), 'mmHg',
            [(name, mmhg(value)) for name, value in statistics], notes='\n'.join(notes),
            plain_text='\n'.join(line for line in report if line), details=distance_details)
