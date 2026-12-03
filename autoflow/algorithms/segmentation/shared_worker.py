"""Persistent grouped inference child. JSON load/run/close; cancellation reaps it."""

import atexit
import contextlib
import json
import os
from pathlib import Path
import queue
import subprocess
import sys
import tempfile
import threading
import time

import numpy as np
from ...task_control import check_cancelled, stop_process


class SharedInferenceWorker:
    def __init__(self, python=None, visible_devices=None):
        self.python = python or sys.executable
        self.visible_devices = visible_devices
        self.process = None
        self.responses = queue.Queue()
        self.lock = threading.RLock()
        self.log = None
        self.request_id = 0
        self.reader = None

    def _start(self):
        if self.process is not None and self.process.poll() is None:
            return
        self.responses = queue.Queue()
        self.log = tempfile.TemporaryFile(mode="w+b")
        env = dict(os.environ, AUTOFLOW_SHARED_WORKER_CHILD="1",
                   AUTOFLOW_SHARED_PARENT_PID=str(os.getpid()),
                   AUTOFLOW_SHARED_RAM_ROOT_PID=str(os.getpid()))
        if self.visible_devices is not None:
            env['CUDA_VISIBLE_DEVICES'] = self.visible_devices
        root = str(Path(__file__).resolve().parents[3])
        env["PYTHONPATH"] = root+os.pathsep+env.get("PYTHONPATH", "")
        options = {"start_new_session": True} if os.name != "nt" else {
            "creationflags": subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.CREATE_NO_WINDOW}
        code = "import sys; sys.path.insert(0, sys.argv.pop(1)); from autoflow.algorithms.segmentation.shared_worker import main; main()"
        self.process = subprocess.Popen([self.python, "-c", code, root], stdin=subprocess.PIPE,
            stdout=subprocess.PIPE, stderr=self.log, text=True, encoding="utf-8", env=env, **options)
        process, responses = self.process, self.responses
        def read():
            for line in process.stdout:
                try:
                    responses.put(json.loads(line))
                except ValueError:
                    continue
            responses.put({"kind": "eof"})
        self.reader = threading.Thread(target=read, name="autoflow-inference-protocol", daemon=True)
        self.reader.start()

    def request(self, kind, payload=None, progress=None):
        with self.lock:
            check_cancelled()
            self._start()
            self.request_id += 1
            request_id = self.request_id
            self.process.stdin.write(json.dumps({"kind": kind, "request_id": request_id, "payload": payload or {}})+"\n")
            self.process.stdin.flush()
            from .ram_budget import ProcessMemoryGuard
            limits = payload or {}
            guard = ProcessMemoryGuard(self.process.pid,
                limits.get('gpu_memory_limit_gb', 24), limits.get('ram_memory_limit_gb', 64),
                cuda=str(limits.get('resolved_device', 'cpu')).startswith('cuda'))
            try:
                while True:
                    check_cancelled()
                    if kind in {'run', 'prepare', 'predict_prepared', 'finalize_prepared'}:
                        guard.check()
                    try:
                        response = self.responses.get(timeout=.1)
                    except queue.Empty:
                        continue
                    if response.get("kind") == "eof":
                        self.log.seek(0)
                        raise RuntimeError("Shared inference worker exited: "+self.log.read().decode("utf-8", errors="replace")[-8000:])
                    if response.get("request_id") != request_id:
                        continue
                    if response["kind"] == "progress":
                        if progress:
                            progress(response["payload"])
                    elif response["kind"] == "error":
                        raise RuntimeError(response['message'] + ('\n' + response['traceback'] if response.get('traceback') else ''))
                    else:
                        result = response.get("payload", {})
                        if kind in {'run', 'prepare', 'predict_prepared', 'finalize_prepared'}:
                            result['memory_limits'] = guard.summary()
                        return result
            except BaseException as exc:
                if isinstance(exc, MemoryError):
                    self.cancel()
                self.close()
                raise

    def load(self, model_path, folds, checkpoint, device):
        return self.request("load", {"model_path": str(model_path), "folds": list(folds), "checkpoint": checkpoint, "device": device})

    def cancel(self):
        # Callable from another thread; never wait on the request lock.
        process = self.process
        if process is not None:
            stop_process(process)

    def close(self):
        process, self.process = self.process, None
        if process is not None:
            try:
                if process.poll() is None:
                    process.stdin.write('{"kind":"close"}\n')
                    process.stdin.flush()
                    process.wait(timeout=2)
            except (OSError, subprocess.TimeoutExpired):
                stop_process(process)
            finally:
                if process.poll() is None:
                    stop_process(process)
                process.stdin.close()
                process.stdout.close()
        if self.reader is not None:
            self.reader.join(timeout=2)
            self.reader = None
        if self.log is not None:
            self.log.close()
            self.log = None


_client = SharedInferenceWorker()
_clients = {}
_request_lock = threading.RLock()
_multi_requests = 0


def close_shared_inference_worker():
    for client in {_client, *_clients.values()}:
        client.close()
    _clients.clear()


atexit.register(close_shared_inference_worker)


def _save_shared_array(path, array, ram_limit_gb=64):
    """Avoid NumPy's slow strided file iterator when one bounded copy fits.

    C/F-contiguous inputs keep their original storage order. Other inputs are
    saved in C order by NumPy already, so the explicit copy preserves the exact
    NPY header and data bytes while bounding its extra RAM by this one array.
    """
    from .ram_budget import ensure_ram_available
    state = ensure_ram_available(16 * 1024 ** 2, 'inference array handoff', limit_gb=ram_limit_gb)
    copied = (not array.flags.c_contiguous and not array.flags.f_contiguous
              and array.nbytes <= state['available_bytes'])
    value = np.ascontiguousarray(array) if copied else array
    np.save(path, value, allow_pickle=False)
    return dict(bytes=int(array.nbytes), layout_copy_bytes=int(array.nbytes) if copied else 0)


def _workers_for_plan(python, device_plan):
    keys = [(str(python), item.get('visible_devices'), item['worker_device']) for item in device_plan]
    for key in list(_clients):
        if key not in keys:
            _clients.pop(key).close()
    result = []
    for key in keys:
        if key not in _clients:
            client = _client if not _clients else SharedInferenceWorker()
            client.close()
            client.python, client.visible_devices = key[0], key[1]
            _clients[key] = client
        result.append(_clients[key])
    return result


def run_shared_inference(mag_nnunet, flow_nnunet, resolution_nnunet, model_path, dataset_json,
        selected_folds, checkpoint_name, resolved_device, label_map, safe_case_id, affine,
        pipeline_script, num_processes_segmentation_export, artifact_prefix, progress_callback, t_total_start, origin=None, python_executable="", gpu_memory_limit_gb=24, ram_memory_limit_gb=64, prediction_mode='all', device_plan=None, artifact_affine=None):
    python = python_executable or sys.executable
    with _request_lock:
        if device_plan is None:
            from .devices import resolve_device_plan
            device_plan = resolve_device_plan(resolved_device)
        # One temporal sample cannot benefit from distributing whole frames.
        if prediction_mode == 'peak_pcmra' or mag_nnunet.shape[-1] == 1:
            device_plan = [max(device_plan, key=lambda item: item.get('free_bytes', 0))]
        elif len(device_plan) > mag_nnunet.shape[-1]:
            device_plan = device_plan[:mag_nnunet.shape[-1]]
        clients = _workers_for_plan(python, device_plan)
        with tempfile.TemporaryDirectory(prefix="autoflow_shared_request_") as directory:
            directory = Path(directory)
            check_cancelled()
            mag_spool = _save_shared_array(directory/'mag.npy', mag_nnunet, ram_memory_limit_gb)
            check_cancelled()
            flow_spool = _save_shared_array(directory/'flow.npy', flow_nnunet, ram_memory_limit_gb)
            payload = {"directory": str(directory), "resolution_nnunet": np.asarray(resolution_nnunet).tolist(),
                "model_path": str(model_path), "dataset_json": dataset_json, "selected_folds": list(selected_folds),
                "checkpoint_name": checkpoint_name, "resolved_device": resolved_device, "label_map": label_map,
                "artifact_affine": None if artifact_affine is None else np.asarray(artifact_affine).tolist(),
                "safe_case_id": safe_case_id, "affine": np.asarray(affine).tolist(), "pipeline_script": str(pipeline_script),
                "gpu_memory_limit_gb": gpu_memory_limit_gb, "ram_memory_limit_gb": ram_memory_limit_gb,
                "prediction_mode": prediction_mode,
                "num_processes_segmentation_export": num_processes_segmentation_export, "artifact_prefix": str(artifact_prefix), "origin": np.asarray(origin if origin is not None else (0, 0, 0)).tolist()}
            try:
                if len(clients) == 1:
                    payload['resolved_device'] = device_plan[0]['worker_device']
                    provenance = clients[0].request('run', payload, progress_callback)
                else:
                    provenance = _run_multidevice(clients, device_plan, payload, directory, progress_callback)
                check_cancelled()
                segmentation = np.load(directory/"result.npy", allow_pickle=False)
            except BaseException:
                for client in clients:
                    client.cancel()
                for client in clients:
                    client.close()
                raise
            provenance["elapsed_sec"] = time.perf_counter()-t_total_start
            provenance['input_spool'] = dict(magnitude=mag_spool, flow=flow_spool)
            provenance['devices'] = device_plan
            provenance['device'] = ('cpu' if device_plan[0]['device'] == 'cpu' else
                'cuda:' + ','.join(item['device'].split(':')[1] for item in device_plan))
            return segmentation, provenance


def _run_multidevice(clients, device_plan, payload, directory, progress):
    """Share one native normalized pool, predict frame chunks, then merge once."""
    from concurrent.futures import ThreadPoolExecutor, wait, FIRST_EXCEPTION
    from contextvars import copy_context
    global _multi_requests
    prepared_directory = directory / 'prepared'
    output_dir = directory / 'predictions'
    output_dir.mkdir()
    preparation = dict(payload, resolved_device=device_plan[0]['worker_device'],
                       prepared_directory=str(prepared_directory), prepare_only=True)
    first = clients[0].request('prepare', preparation, progress)
    from .ram_budget import ensure_ram_available
    ensure_ram_available(len(clients) * 4 * 1024 ** 3, 'parallel GPU worker admission')
    frames = first['selected_frames']
    chunks = [list(map(int, part)) for part in np.array_split(frames, len(clients))]
    results = [None] * len(clients)
    shared = dict(prepared_case=first['prepared_case'], output_dir=str(output_dir),
                  gpu_memory_limit_gb=payload['gpu_memory_limit_gb'],
                  ram_memory_limit_gb=payload['ram_memory_limit_gb'],
                  export_workers=(4 if payload.get('num_processes_segmentation_export') is None
                                  else max(1, int(payload['num_processes_segmentation_export']))),
                  cpu_export_lock=str(directory / 'cpu_export.lock'))
    stopped = threading.Event()
    failures = []
    failure_lock = threading.Lock()
    def predict(index):
        request = dict(shared, frames=chunks[index], resolved_device=device_plan[index]['worker_device'])
        with clients[index].lock:
            if stopped.is_set():
                raise RuntimeError('Parallel inference stopped after another worker failed')
            try:
                return clients[index].request('predict_prepared', request)
            except BaseException as exc:
                with failure_lock:
                    if not failures:
                        failures.append(exc)
                stopped.set()
                raise
    with ThreadPoolExecutor(max_workers=len(clients), thread_name_prefix='autoflow-device') as pool:
        futures = [pool.submit(copy_context().run, predict, index) for index in range(len(clients))]
        try:
            remaining = set(futures)
            next_progress = 0.
            while remaining:
                check_cancelled()
                done, remaining = wait(remaining, timeout=.1, return_when=FIRST_EXCEPTION)
                for future in done:
                    results[futures.index(future)] = future.result()
                now = time.perf_counter()
                if progress is not None and now >= next_progress:
                    observed = sum('.geometry1mm.' not in path.name for path in output_dir.glob('*.nii.gz'))
                    progress(dict(stage='autoseg_inference_progress', current=3, total=5,
                        message=f'Predicting phases on {len(clients)} GPUs ({observed}/{len(frames)} files observed)',
                        detail_current=observed, detail_total=len(frames)))
                    next_progress = now + .5
        except BaseException:
            stopped.set()
            for client in clients:
                client.cancel()
            for future in futures:
                future.cancel()
            if failures:
                raise failures[0]
            raise
    request = dict(shared, directory=str(directory), workers=results,
                   resolved_device=device_plan[0]['worker_device'])
    provenance = clients[0].request('finalize_prepared', request, progress)
    provenance['model_reused'] = bool(first['model_reused'] and all(item['model_reused'] for item in results))
    provenance['shared_preprocessing'] = True
    provenance['planned_runtime_RAM_per_worker_bytes'] = 4 * 1024 ** 3
    provenance['device_frame_chunks'] = [dict(device=item['device'], frames=chunk)
                                        for item, chunk in zip(device_plan, chunks)]
    provenance['worker_pids'] = [client.process.pid for client in clients]
    _multi_requests += 1
    provenance['worker_request_count'] = _multi_requests
    return provenance


def main():
    from .nnunet_grouped import (_generate_nnunet_4d_grouped, _get_predictor,
                                predict_prepared_grouped_case, finalize_prepared_grouped_case)
    def reply(kind, request_id, payload=None, **extra):
        sys.__stdout__.write(json.dumps({"kind": kind, "request_id": request_id, "payload": payload, **extra})+"\n")
        sys.__stdout__.flush()
    requests = 0
    for line in sys.stdin:
        message = json.loads(line)
        if message.get("kind") == "close":
            break
        request_id = message["request_id"]
        payload = message["payload"]
        try:
            with contextlib.redirect_stdout(sys.stderr):
                os.environ['AUTOFLOW_SEGMENTATION_RAM_GB'] = str(payload.get('ram_memory_limit_gb', 64))
                os.environ['AUTOFLOW_SEGMENTATION_GPU_GB'] = str(payload.get('gpu_memory_limit_gb', 24))
                os.environ['AUTOFLOW_CPU_EXPORT_LOCK'] = payload.get('cpu_export_lock', '')
                if message["kind"] == "ping":
                    reply("ready", request_id, {"pid": os.getpid(), "requests": requests})
                    continue
                if message["kind"] == "load":
                    import torch
                    _, reused = _get_predictor(Path(payload["model_path"]), payload["folds"], payload["checkpoint"], torch.device(payload["device"]))
                    reply("loaded", request_id, {"model_reused": reused})
                    continue
                if message['kind'] == 'predict_prepared':
                    result = predict_prepared_grouped_case(payload['prepared_case'], payload['frames'],
                        payload['output_dir'], payload['resolved_device'],
                        gpu_memory_limit_gb=payload.get('gpu_memory_limit_gb', 24),
                        export_workers=payload.get('export_workers', 4))
                    reply('predicted', request_id, result)
                    continue
                if message['kind'] == 'finalize_prepared':
                    segmentation, provenance = finalize_prepared_grouped_case(
                        payload['prepared_case'], payload['output_dir'], payload['workers'],
                        device=payload['resolved_device'])
                    provenance['result_spool'] = _save_shared_array(
                        Path(payload['directory']) / 'result.npy', segmentation,
                        payload.get('ram_memory_limit_gb', 64))
                    reply('result', request_id, provenance)
                    continue
                if message["kind"] not in {'run', 'prepare'}:
                    raise ValueError("Unknown inference command")
                directory = Path(payload.pop("directory"))
                mag = np.load(directory/"mag.npy", mmap_mode="r", allow_pickle=False)
                flow = np.load(directory/"flow.npy", mmap_mode="r", allow_pickle=False)
                payload["model_path"] = Path(payload["model_path"])
                payload["resolution_nnunet"] = np.asarray(payload["resolution_nnunet"])
                payload["affine"] = np.asarray(payload["affine"])
                payload["label_map"] = {int(key): int(value) for key, value in payload["label_map"].items()}
                segmentation, provenance = _generate_nnunet_4d_grouped(mag, flow, **payload,
                    progress_callback=lambda record: reply("progress", request_id, record), t_total_start=time.perf_counter())
                if message['kind'] == 'prepare':
                    del mag, flow
                    reply('prepared', request_id, provenance)
                    continue
                provenance['result_spool'] = _save_shared_array(directory/'result.npy', segmentation,
                    payload.get('ram_memory_limit_gb', 64))
                del segmentation, mag, flow
                requests += 1
                provenance.update(worker_pid=os.getpid(), worker_request_count=requests, experimental=True)
                reply("result", request_id, provenance)
        except Exception as exc:
            import traceback
            traceback.print_exc(file=sys.stderr)
            reply("error", request_id, message=f"{type(exc).__name__}: {exc}", traceback=traceback.format_exc())


if __name__ == "__main__":
    main()
