"""Share native source arrays with the selected NIfTI reader's geometry."""
from __future__ import annotations

import numpy as np


def memory_source_inputs(volumes, affine, directory, plans, write_volume):
    """Read one real NIfTI template, then share equal XYZ->ZYX source arrays.

    Unrecognized readers and inputs retain the complete NIfTI path. A template
    round trip verifies the selected reader's actual orientation and precision;
    no spacing, origin or direction metadata is synthesized here.
    """
    reader_type = plans.image_reader_writer_class
    supported = {
        ('nnunetv2.imageio.simpleitk_reader_writer', 'SimpleITKIO'),
        ('nnunetv2.imageio.nibabel_reader_writer', 'NibabelIO'),
    }
    if (reader_type.__module__, reader_type.__name__) not in supported or not volumes:
        return None, None
    first = next(iter(volumes.values()))
    if any(value.ndim != 3 or value.dtype != np.float32 or value.shape != first.shape
           for value in volumes.values()):
        return None, None
    from .ram_budget import ensure_ram_available
    ensure_ram_available(sum(value.nbytes for value in volumes.values()),
                         'shared in-memory source layout')
    template = directory / 'source_template.nii'
    write_volume(first, affine, template)
    image, properties = reader_type().read_images((str(template),))
    expected = first.transpose(2, 1, 0)[None]
    if (image.dtype != np.float32 or not image.flags.c_contiguous
            or not np.array_equal(image, expected, equal_nan=True)):
        return None, None
    # Match the reader's C layout as well as its values: normalization reductions
    # must see the same iteration order, including flipped input views.
    views = [value.transpose(2, 1, 0) for value in volumes.values()]
    bytes_to_pack = sum(view.nbytes for view in views if not view.flags.c_contiguous)
    if bytes_to_pack >= 64 * 1024**2 and len(views) >= 4:
        # Only copy layout here. Keep normalization and its FP32 reductions serial.
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(max_workers=4) as pool:
            packed = list(pool.map(np.ascontiguousarray, views))
    else:
        packed = [np.ascontiguousarray(view) for view in views]
    return {key: value[None] for key, value in zip(volumes, packed)}, properties
