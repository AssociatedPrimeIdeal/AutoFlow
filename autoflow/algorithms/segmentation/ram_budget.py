"""Shared host-RAM admission budget for grouped inference and its caller."""
from __future__ import annotations

import os
import math
import threading
from contextlib import contextmanager

DEFAULT_RAM_LIMIT_BYTES = 64_000_000_000
RAM_HEADROOM_BYTES = 2 * 1024 ** 3
_CPU_EXPORT_LOCK = threading.RLock()
_CPU_EXPORT_DEPTH = threading.local()


def validate_memory_limits(gpu_gb=24, ram_gb=64):
    gpu_gb, ram_gb = float(gpu_gb), float(ram_gb)
    if not math.isfinite(gpu_gb) or gpu_gb <= 0:
        raise ValueError('GPU memory limit must be a finite positive number of GB')
    if not math.isfinite(ram_gb) or ram_gb * 1e9 <= RAM_HEADROOM_BYTES:
        raise ValueError('RAM limit must be finite and exceed 2 GiB')
    return gpu_gb, ram_gb


def ram_snapshot(limit_gb=None):
    """Count each process once; threads share the same address space.

    Summed RSS intentionally overcounts pages shared between processes. The
    caller and isolated worker share one budget, including worker descendants.
    """
    import psutil

    configured = os.environ.get('AUTOFLOW_SEGMENTATION_RAM_GB', '64') if limit_gb is None else limit_gb
    _, configured = validate_memory_limits(ram_gb=configured)
    limit = int(configured * 1_000_000_000)
    current = psutil.Process()
    root = current
    root_pid = os.environ.get('AUTOFLOW_SHARED_RAM_ROOT_PID')
    if root_pid:
        try:
            candidate = psutil.Process(int(root_pid))
            if candidate.pid in {p.pid for p in current.parents()}:
                root = candidate
        except psutil.NoSuchProcess:
            pass
    processes = {root.pid: root}
    for process in root.children(recursive=True):
        processes[process.pid] = process
    parent_pid = os.environ.get('AUTOFLOW_SHARED_PARENT_PID')
    if os.environ.get('AUTOFLOW_SHARED_WORKER_CHILD') == '1' and parent_pid:
        try:
            parent = psutil.Process(int(parent_pid))
            if current.ppid() == parent.pid:
                processes[parent.pid] = parent
        except psutil.NoSuchProcess:
            pass
    used = 0
    for process in processes.values():
        try:
            used += process.memory_info().rss
        except psutil.NoSuchProcess:
            pass
    system_available = psutil.virtual_memory().available
    return dict(limit_bytes=limit, process_tree_rss_bytes=used,
                system_available_bytes=system_available,
                available_bytes=max(0, min(limit - used - RAM_HEADROOM_BYTES,
                                            system_available - RAM_HEADROOM_BYTES)))


def ensure_ram_available(additional_bytes=0, operation='grouped segmentation', *, limit_gb=None):
    state = ram_snapshot(limit_gb) if limit_gb is not None else ram_snapshot()
    if (state['process_tree_rss_bytes'] > state['limit_bytes']
            or int(additional_bytes) > state['available_bytes']):
        raise MemoryError(
            f'{operation}: shared RAM budget would be exceeded '
            f"({state['process_tree_rss_bytes'] / 1e9:.2f} GB resident, "
            f"{int(additional_bytes) / 1e9:.2f} GB additional, "
            f"{state['limit_bytes'] / 1e9:g} GB limit).")
    return state


@contextmanager
def cpu_export_budget(additional_bytes=0):
    """Serialize large CPU fallbacks across threads and selected GPU workers."""
    with _CPU_EXPORT_LOCK:
        depth = getattr(_CPU_EXPORT_DEPTH, 'value', 0)
        _CPU_EXPORT_DEPTH.value = depth + 1
        handle = None
        locked = False
        try:
            path = os.environ.get('AUTOFLOW_CPU_EXPORT_LOCK', '')
            if path and depth == 0:
                handle = open(path, 'a+b')
                if os.name == 'nt':
                    import msvcrt
                    import time
                    from ...task_control import check_cancelled
                    handle.seek(0);handle.write(b'0');handle.flush()
                    while not locked:
                        check_cancelled()
                        try:
                            handle.seek(0);msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
                            locked = True
                        except OSError:
                            time.sleep(.05)
                else:
                    import fcntl
                    fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
                    locked = True
            ensure_ram_available(additional_bytes, 'CPU segmentation export')
            yield
        finally:
            _CPU_EXPORT_DEPTH.value = depth
            if handle is not None:
                if locked:
                    if os.name == 'nt':
                        handle.seek(0);msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
                    else:
                        fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
                handle.close()


class ProcessMemoryGuard:
    """Watch shared host RSS and per-device memory of owned inference children.

    This is application admission/watchdog control, not an OS resource container.
    NVIDIA process accounting is optional on drivers that report N/A (e.g. WDDM);
    the CUDA allocator guard still applies in the inference process.
    """

    def __init__(self, process_pid, gpu_gb=24, ram_gb=64, *, cuda=True):
        import shutil
        self.gpu_gb, self.ram_gb = validate_memory_limits(gpu_gb, ram_gb)
        self.pid = int(process_pid)
        self.ram_peak = self.gpu_peak = 0
        self.gpu_accounting_available = False
        self.next_ram_check = self.next_gpu_check = 0.
        self.smi = shutil.which('nvidia-smi') if cuda else None

    def check(self):
        import time
        import psutil
        import subprocess
        now = time.monotonic()
        if now >= self.next_ram_check:
            state = ensure_ram_available(operation='segmentation task', limit_gb=self.ram_gb)
            self.ram_peak = max(self.ram_peak, state['process_tree_rss_bytes'])
            self.next_ram_check = now + .25
        if not self.smi or now < self.next_gpu_check:
            return
        self.next_gpu_check = now + 1.
        try:
            root = psutil.Process(self.pid)
            owned = {root.pid, *(p.pid for p in root.children(recursive=True))}
            options = {'creationflags': subprocess.CREATE_NO_WINDOW} if os.name == 'nt' else {}
            query = subprocess.run(
                [self.smi, '--query-compute-apps=gpu_uuid,pid,used_gpu_memory',
                 '--format=csv,noheader,nounits'],
                stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True,
                timeout=.75, **options)
            if query.returncode:
                return
            per_device = {}
            for line in query.stdout.splitlines():
                fields = [x.strip() for x in line.split(',')]
                if len(fields) == 3 and fields[1].isdigit() and int(fields[1]) in owned:
                    try:
                        used = int(float(fields[2]) * 1024 ** 2)
                    except ValueError:
                        continue
                    self.gpu_accounting_available = True
                    per_device[fields[0]] = per_device.get(fields[0], 0) + used
            used = max(per_device.values(), default=0)
            self.gpu_peak = max(self.gpu_peak, used)
            if used > self.gpu_gb * 1e9:
                raise MemoryError(f'Segmentation GPU memory budget exceeded '
                                  f'({used / 1e9:.2f} GB, {self.gpu_gb:g} GB limit)')
        except (OSError, subprocess.TimeoutExpired, psutil.NoSuchProcess):
            pass

    def summary(self):
        return dict(gpu_limit_bytes=int(self.gpu_gb * 1e9),
                    ram_limit_bytes=int(self.ram_gb * 1e9),
                    observed_process_tree_peak_rss_bytes=self.ram_peak,
                    observed_gpu_process_peak_bytes=self.gpu_peak,
                    gpu_process_accounting_available=self.gpu_accounting_available,
                    accounting='caller plus worker descendants; summed RSS',
                    admission_headroom_bytes=RAM_HEADROOM_BYTES,
                    RAM_watchdog_interval_s=.25, GPU_watchdog_interval_s=1.)
