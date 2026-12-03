"""Patient geometry of the stored [row, column, slice] Dicom2H5 arrays."""
import numpy as np
from nibabel.orientations import io_orientation


_GEOMETRY_TOLERANCE_MM = 0.01


def _attribute(ds, frame, macro, name):
    shared = getattr(ds, "SharedFunctionalGroupsSequence", ())
    for group in (frame, shared[0] if shared else None):
        sequence = getattr(group, macro, ())
        if sequence and hasattr(sequence[0], name):
            return getattr(sequence[0], name)
    return getattr(ds, name, None)


def _frame_order(ds, layout, shape):
    """Mirror the supported converter's three pixel assembly paths."""
    if layout == 0:
        if "philips" in str(ds.Manufacturer).lower():
            key = float(ds[(0x2001, 0x100A)].value)
        else:
            key = float(getattr(ds, "SliceLocation", 0))
        yield key, None
        return
    frames = getattr(ds, "PerFrameFunctionalGroupsSequence", ())
    if not frames or len(frames) != int(ds.NumberOfFrames):
        raise ValueError("Enhanced DICOM has incomplete per-frame geometry")
    if layout == 1:
        # Siemens: one cardiac sequence per slice file, sorted by its key.
        if len(frames) != shape[3]:
            raise ValueError("Enhanced DICOM slice has a different phase count from its H5 array")
        key = int(frames[-1].FrameContentSequence[0].InStackPositionNumber)
        for frame in frames:
            yield key, frame
        return
    if layout != 2:
        raise ValueError(f"Unknown Dicom2H5 frame layout {layout}")
    # Philips: the pinned decoder reshapes to block, slice, phase and selects
    # the first of two magnitude blocks or the last of three velocity blocks.
    velocity = "DelRec" in str(ds.ProtocolName)
    blocks = 3 if velocity else 2
    count = shape[2] * shape[3]
    if len(frames) != blocks * count:
        raise ValueError("Enhanced DICOM volume frame count disagrees with its H5 array")
    start = (blocks - 1) * count if velocity else 0
    for index, frame in enumerate(frames[start:start + count]):
        yield index // shape[3], frame


def _vector(value, length, name):
    result = np.asarray(value, dtype=np.float64)
    if result.shape != (length,) or not np.isfinite(result).all():
        raise ValueError(f"Missing or invalid DICOM {name}; cannot locate the acquired grid")
    return result


def acquisition_geometry(headers, layout, shape):
    """Return a voxel-centre affine and the corresponding native H5 metadata."""
    positions = {}
    frame_corners = []
    row_end, col_end = shape[0] - 1, shape[1] - 1
    indices = np.array([[0, 0], [row_end, 0], [0, col_end], [row_end, col_end]])
    geometry = None
    for ds in headers:
        if (int(ds.Rows), int(ds.Columns)) != tuple(shape[:2]):
            raise ValueError("DICOM row and column counts disagree with the assembled H5 array")
        if str(getattr(ds, "AnatomicalOrientationType", "BIPED")) != "BIPED":
            raise ValueError("Patient RAS conversion requires BIPED anatomical orientation")
        for key, frame in _frame_order(ds, layout, shape):
            iop = _vector(_attribute(ds, frame, "PlaneOrientationSequence", "ImageOrientationPatient"),
                          6, "ImageOrientationPatient")
            spacing = _vector(_attribute(ds, frame, "PixelMeasuresSequence", "PixelSpacing"), 2, "PixelSpacing")
            point = _vector(_attribute(ds, frame, "PlanePositionSequence", "ImagePositionPatient"),
                            3, "ImagePositionPatient")
            if geometry is None:
                if np.any(spacing <= 0) or not np.allclose(iop.reshape(2, 3) @ iop.reshape(2, 3).T,
                                                            np.eye(2), atol=1e-4, rtol=0):
                    raise ValueError("DICOM pixel spacing must be positive and IOP vectors orthonormal")
                geometry = iop, spacing
                single_step = _attribute(ds, frame, "PixelMeasuresSequence", "SpacingBetweenSlices")
                step_source = "SpacingBetweenSlices"
                if single_step is None:
                    single_step = _attribute(ds, frame, "PixelMeasuresSequence", "SliceThickness")
                    step_source = "SingleSliceThickness"
            elif (not np.allclose(iop, geometry[0], atol=1e-4, rtol=0)
                    or not np.allclose(spacing, geometry[1], atol=1e-4, rtol=0)):
                raise ValueError("DICOM frame orientation or pixel spacing changes within one acquisition")
            if not np.isfinite(key):
                raise ValueError("DICOM slice ordering key is nonfinite")
            first = positions.setdefault(key, point)
            if np.linalg.norm(first - point) > _GEOMETRY_TOLERANCE_MM:
                raise ValueError("DICOM frames at the same assembled slice have different patient positions")
            offsets = indices @ np.stack((iop[3:] * spacing[0], iop[:3] * spacing[1]))
            frame_corners.append((key, point + offsets))
    if len(positions) != shape[2] or geometry is None:
        raise ValueError("DICOM slice positions disagree with the number of assembled slices")
    ordered_keys = sorted(positions)
    points = np.array([positions[key] for key in ordered_keys])
    iop, spacing = geometry
    # IOP is commonly rounded in DICOM decimal strings. Restore orthonormal
    # directions, then verify the physical displacement over the full grid.
    column = iop[:3] / np.linalg.norm(iop[:3])
    row = iop[3:] - (iop[3:] @ column) * column
    row /= np.linalg.norm(row)
    normal = np.cross(column, row)
    if len(points) > 1:
        step = (points[-1] - points[0]) / (len(points) - 1)
        expected = points[0] + np.arange(len(points))[:, None] * step
        if (np.max(np.linalg.norm(expected - points, axis=1)) > _GEOMETRY_TOLERANCE_MM
                or abs(normal @ step) < 1e-5):
            raise ValueError("DICOM slice positions do not form a regular 3D affine grid")
        step = normal * (step @ normal)
        centres = points[0] + np.arange(len(points))[:, None] * step
        drift = np.max(np.linalg.norm(centres - points, axis=1))
        if drift > _GEOMETRY_TOLERANCE_MM:
            raise ValueError(f"DICOM slice shear: the orthogonal grid misses slice positions by {drift:.4f} mm")
        step_source = "ImagePositionPatient"
    else:
        distance = float(single_step) if single_step is not None else np.nan
        if not np.isfinite(distance) or distance <= 0:
            raise ValueError("Single-slice DICOM requires finite positive spacing or slice thickness")
        step = normal * distance
    offsets = indices @ np.stack((row * spacing[0], column * spacing[1]))
    corners = {key: points[0] + index * step + offsets for index, key in enumerate(ordered_keys)}
    for key, observed in frame_corners:
        error = np.max(np.linalg.norm(observed - corners[key], axis=1))
        if error > _GEOMETRY_TOLERANCE_MM:
            raise ValueError(f"DICOM orthogonal grid misses frame voxel centres by {error:.4f} mm")
    affine = np.eye(4)
    affine[:3, :3] = np.column_stack((row * spacing[0], column * spacing[1], step))
    affine[:3, 3] = points[0]
    resolution = np.linalg.norm(affine[:3, :3], axis=0)
    rotation_lps = affine[:3, :3] / resolution
    affine[:2, :] *= -1  # Patient LPS to RAS, including translation.
    # The historical image axes label patient posterior as positive AP.
    labels = ("LR", "PA", "FH")
    axes = [labels[int(index)][::int(sign)] for index, sign in io_orientation(affine)]
    return {"StoredAffineRAS": affine, "SpatialOrder": axes, "Resolution": resolution,
            "Origin": affine[:3, 3], "ImageOrientationPatient": iop,
            "SliceDirectionLPS": rotation_lps[:, 2], "RotationMatrix": rotation_lps,
            "SliceSpacingSource": step_source}
