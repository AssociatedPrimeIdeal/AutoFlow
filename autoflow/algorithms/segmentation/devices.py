"""NVIDIA inventory and explicit inference-device selection without GUI CUDA."""
from __future__ import annotations

import csv
import io
import os
import re
import shutil
import subprocess


def detected_cuda_devices(environ=None):
    """Return visible cards from NVIDIA management data, without importing torch."""
    environment = os.environ if environ is None else environ
    executable = shutil.which('nvidia-smi')
    if not executable:
        return []
    options = {'creationflags': subprocess.CREATE_NO_WINDOW} if os.name == 'nt' else {}
    try:
        result = subprocess.run(
            [executable, '--query-gpu=index,uuid,name,memory.total,memory.free',
             '--format=csv,noheader,nounits'],
            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, timeout=2,
            **options)
        if result.returncode:
            return []
        physical = []
        for row in csv.reader(io.StringIO(result.stdout)):
            if len(row) != 5:
                continue
            index, uuid, name, total, free = [x.strip() for x in row]
            physical.append(dict(physical_index=int(index), uuid=uuid, name=name,
                                 total_bytes=int(float(total) * 1024 ** 2),
                                 free_bytes=int(float(free) * 1024 ** 2)))
    except (OSError, ValueError, subprocess.TimeoutExpired):
        return []
    visible = environment.get('CUDA_VISIBLE_DEVICES')
    if visible is not None:
        selected = []
        for token in visible.split(','):
            token = token.strip()
            if not token or token == '-1':
                break
            match = [x for x in physical if str(x['physical_index']) == token
                     or x['uuid'].startswith(token)]
            if len(match) != 1:
                break
            if match[0] not in selected:
                selected.append(match[0])
        physical = selected
    return [dict(card, index=index, device=f'cuda:{index}')
            for index, card in enumerate(physical)]


def parse_device_spec(value):
    token = str(value or 'auto').strip().lower()
    if token == 'cuda_if_available':
        token = 'auto'
    if token in {'auto', 'cpu'}:
        return token
    if token == 'cuda':
        token = 'cuda:0'
    if not re.fullmatch(r'cuda:\d+(?:\s*,\s*\d+)*', token):
        raise ValueError('Device must be auto, cpu, cuda:0, or a GPU list such as cuda:0,2')
    indices = [int(x.strip()) for x in token[5:].split(',')]
    if len(set(indices)) != len(indices):
        raise ValueError('Each GPU may be selected only once')
    return 'cuda:' + ','.join(str(x) for x in indices)


def resolve_device_plan(value='auto'):
    """Bind detected cards by UUID so CUDA ordinal ordering cannot swap cards."""
    specification = parse_device_spec(value)
    cards = detected_cuda_devices()
    if specification == 'cpu':
        return [dict(device='cpu', worker_device='cpu', visible_devices='')]
    if specification == 'auto':
        import torch
        if not torch.cuda.is_available():
            return [dict(device='cpu', worker_device='cpu', visible_devices='')]
        chosen = [max(cards, key=lambda x: (x['free_bytes'], -x['index']))] if cards else []
        indices = [chosen[0]['index']] if chosen else [0]
    else:
        indices = [int(x) for x in specification[5:].split(',')]
    by_index = {x['index']: x for x in cards}
    if cards:
        if any(index not in by_index for index in indices):
            raise ValueError(f'Selected GPU is unavailable; detected IDs: {sorted(by_index)}')
        return [dict(by_index[index], worker_device='cuda:0',
                     visible_devices=by_index[index]['uuid']) for index in indices]
    # Management tools may be absent; the inference interpreter can still
    # validate an explicit CUDA ordinal. The GUI shows no fabricated card names.
    return [dict(device=f'cuda:{index}', worker_device=f'cuda:{index}',
                 visible_devices=None) for index in indices]
