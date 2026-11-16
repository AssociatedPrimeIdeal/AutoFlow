"""Request-local native feature pool shared by explicitly selected GPU workers."""
from __future__ import annotations

import hashlib
import pickle
from pathlib import Path

import numpy as np

from .ram_budget import ensure_ram_available


def model_identity(model_path, selected_folds, checkpoint):
    root = Path(model_path)
    return dict(plans=hashlib.sha256((root / 'plans.json').read_bytes()).hexdigest(),
                dataset=hashlib.sha256((root / 'dataset.json').read_bytes()).hexdigest(),
                checkpoints=[(str(fold), (root / f'fold_{fold}' / checkpoint).stat().st_size,
                              (root / f'fold_{fold}' / checkpoint).stat().st_mtime_ns)
                             for fold in selected_folds])


def save_prepared_case(prepared, directory, samples, metadata, identity):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    sources = prepared['normalized_sources']
    ensure_ram_available(2 * sources[0].nbytes, 'shared native feature file')
    pool_path = directory / 'native_features.npy'
    pool = np.lib.format.open_memmap(pool_path, mode='w+', dtype=np.float32,
                                    shape=(len(sources),) + sources[0].shape)
    for index, source in enumerate(sources):
        pool[index] = source
    pool.flush()
    del pool
    record = {key: value for key, value in prepared.items() if key != 'normalized_sources'}
    record.update(format_version=1, pool_name=pool_path.name, samples=samples,
                  metadata=metadata, model_identity=identity,
                  source_storage='shared_native_memmap')
    path = directory / 'prepared.pkl'
    # This private file is created and consumed inside one owned request folder;
    # external user pickle files are never accepted as segmentation inputs.
    with path.open('wb') as handle:
        pickle.dump(record, handle, protocol=pickle.HIGHEST_PROTOCOL)
    return str(path)


def load_prepared_case(path, identity):
    path = Path(path)
    with path.open('rb') as handle:
        prepared = pickle.load(handle)
    if prepared.get('format_version') != 1 or prepared.get('model_identity') != identity:
        raise ValueError('Prepared temporal inputs do not match the selected model snapshot')
    name = prepared['pool_name']
    if Path(name).name != name:
        raise ValueError('Invalid private feature-pool filename')
    pool = np.load(path.parent / name, mmap_mode='r', allow_pickle=False)
    if (pool.dtype != np.float32 or pool.ndim != 4
            or len(pool) != len(prepared['ordered_sources'])):
        raise ValueError('Invalid shared native feature pool')
    prepared['normalized_sources'] = [pool[index] for index in range(len(pool))]
    return prepared
