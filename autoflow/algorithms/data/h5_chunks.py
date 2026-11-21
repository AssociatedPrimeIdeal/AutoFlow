"""Bounded parallel decoding of large gzip HDF5 datasets."""

from concurrent.futures import ThreadPoolExecutor
from collections import deque
import os
import zlib

import numpy as np

from ...task_control import check_cancelled


def read_compressed_dataset(dataset, max_workers=8, *, dtype=None):
    """Use HDF5 for I/O and decode independent gzip/shuffle chunks in threads.

    Unsupported layouts/filters retain HDF5's normal reader. Only the caller
    touches the h5py handle. A bounded queue of decode batches limits scratch
    memory. File contents are never changed.
    """
    source_dtype = dataset.dtype
    dtype = source_dtype if dtype is None else np.dtype(dtype)
    if (dataset.chunks is None or dataset.compression != "gzip"
            or dataset.fletcher32 or dataset.scaleoffset is not None
            or dataset.dtype.hasobject or dataset.nbytes < 32 * 1024**2
            or not hasattr(dataset.id, "read_direct_chunk")):
        return dataset[...] if dtype == dataset.dtype else dataset.astype(dtype)[...]
    properties = dataset.id.get_create_plist()
    filters = [properties.get_filter(i)[0] for i in range(properties.get_nfilters())]
    if any(value not in (1, 2) for value in filters):
        return dataset[...] if dtype == dataset.dtype else dataset.astype(dtype)[...]
    chunk_shape, itemsize = dataset.chunks, dataset.dtype.itemsize
    chunk_bytes = int(np.prod(chunk_shape)) * itemsize
    chunks = int(np.prod([(size + step - 1) // step for size, step in zip(dataset.shape, chunk_shape)]))
    # Leave small chunks to HDF5's sequential reader and bound decoded scratch.
    workers = max(1, min(int(max_workers), os.cpu_count() or 1, chunks, (32 * 1024**2) // chunk_bytes))
    if workers == 1 or chunk_bytes < 64 * 1024:
        return dataset[...] if dtype == dataset.dtype else dataset.astype(dtype)[...]
    output = np.empty(dataset.shape, dtype=dtype)
    fully_allocated = dataset.id.get_num_chunks() == chunks
    batch_size = min(8, max(1, (16 * 1024**2) // (2 * workers * chunk_bytes)))

    def decode(region, filter_mask, payload):
        for index in reversed(range(len(filters))):
            if filter_mask & (1 << index):
                continue
            if filters[index] == 1:
                payload = zlib.decompress(payload)
            else:
                payload = np.frombuffer(payload, dtype=np.uint8).reshape(itemsize, -1).T.copy().tobytes()
        chunk = np.frombuffer(payload, dtype=source_dtype).reshape(chunk_shape)
        source = tuple(slice(0, part.stop - part.start) for part in region)
        output[region] = chunk[source]

    def decode_batch(batch):
        for entry in batch:
            decode(*entry)

    with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="autoflow-h5") as executor:
        pending, batch = deque(), []
        for region in dataset.iter_chunks():
            check_cancelled()
            offset = tuple(part.start for part in region)
            # Full acquisitions avoid a second HDF5 API call per chunk.
            if not fully_allocated and dataset.id.get_chunk_info_by_coord(offset).byte_offset is None:
                output[region] = dataset.fillvalue
                continue
            filter_mask, payload = dataset.id.read_direct_chunk(offset)
            batch.append((region, filter_mask, payload))
            if len(batch) == batch_size:
                pending.append(executor.submit(decode_batch, batch))
                batch = []
                if len(pending) >= 2 * workers:
                    pending.popleft().result()
        if batch:
            pending.append(executor.submit(decode_batch, batch))
        for future in pending:
            check_cancelled()
            future.result()
    check_cancelled()
    return output
