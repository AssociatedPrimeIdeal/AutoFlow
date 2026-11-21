"""Physical geometry shared at the acquisition and import boundaries."""

from dataclasses import dataclass

import numpy as np


CANONICAL_AXES = ('LR', 'AP', 'FH')


def axis_direction(axes):
    """Columns express the stored axis directions in canonical coordinates."""
    axes = tuple(str(axis).strip().upper() for axis in axes)
    direction = np.zeros((3, 3), dtype=float)
    if len(axes) != 3:
        raise ValueError('SpatialOrder must contain three distinct anatomical axes')
    for column, axis in enumerate(axes):
        for row, canonical in enumerate(CANONICAL_AXES):
            if axis in (canonical, canonical[::-1]):
                direction[row, column] = 1 if axis == canonical else -1
                break
        else:
            raise ValueError(f'Unrecognized anatomical axis {axis!r}')
    if np.any(np.count_nonzero(direction, axis=1) != 1):
        raise ValueError('SpatialOrder must contain three distinct anatomical axes')
    return direction


@dataclass(frozen=True, eq=False)
class GridSpec:
    """Map voxel centres to world millimetres with an explicit affine."""

    shape: tuple
    affine: np.ndarray

    def __post_init__(self):
        shape = tuple(int(value) for value in self.shape)
        affine = np.array(self.affine, dtype=float, copy=True)
        if len(shape) != 3 or min(shape) < 1:
            raise ValueError('The spatial grid must have three nonempty axes')
        if (affine.shape != (4, 4) or not np.all(np.isfinite(affine))
                or not np.allclose(affine[3], (0, 0, 0, 1))
                or np.linalg.matrix_rank(affine[:3, :3]) != 3):
            raise ValueError('The spatial affine must be finite and invertible')
        affine.setflags(write=False)
        object.__setattr__(self, 'shape', shape)
        object.__setattr__(self, 'affine', affine)

    @classmethod
    def axis_aligned(cls, shape, spacing, origin, *, axes=CANONICAL_AXES):
        spacing = np.asarray(spacing, dtype=float).reshape(3)
        if np.any(~np.isfinite(spacing) | (spacing <= 0)):
            raise ValueError('Resolution must contain positive finite millimetres')
        affine = np.eye(4, dtype=float)
        affine[:3, :3] = axis_direction(axes) * spacing
        affine[:3, 3] = np.asarray(origin, dtype=float).reshape(3)
        return cls(shape, affine)

    @property
    def spacing(self):
        return np.linalg.norm(self.affine[:3, :3], axis=0)

    @property
    def origin(self):
        return self.affine[:3, 3]

    @property
    def direction(self):
        return self.affine[:3, :3] / self.spacing

    def index_to_world(self, points):
        return np.asarray(points, dtype=float) @ self.affine[:3, :3].T + self.origin

    def world_to_index(self, points):
        return self.world_to_local(points) @ np.linalg.inv(self.affine[:3, :3]).T

    def world_to_local(self, points):
        return np.asarray(points, dtype=float) - self.origin

    def local_to_world(self, points):
        return np.asarray(points, dtype=float) + self.origin

    def transform_from(self, target):
        """Map target voxel indices into this grid's voxel indices."""
        return np.linalg.solve(self.affine, target.affine)

    def matches(self, other, atol=1e-4):
        return self.shape == other.shape and np.allclose(self.affine, other.affine, atol=atol, rtol=0)

    def canonical_origin(self):
        first = np.where(np.min(self.direction, axis=0) < 0,
                         np.asarray(self.shape) - 1, 0)
        return self.index_to_world(first)


def workspace_grid(workspace):
    field = workspace.flow_raw if workspace.flow_raw is not None else workspace.mag_raw
    if field is None:
        raise ValueError('Load a case before using its physical grid')
    return GridSpec.axis_aligned(field.shape[:3], workspace.resolution, workspace.origin)
