"""Velocity-error propagation for uncertainty-weighted pressure integration."""
import numpy as np
from scipy.ndimage import convolve
from scipy.sparse import csr_matrix, diags
from scipy.sparse.linalg import lsmr

from ...task_control import check_cancelled


def gradient_variance(gradient, velocity, support, spacing_m, dt, rho, mu, convection):
    from .pressure import _pressure_stencil
    corrected = velocity.copy()
    shape = support.shape[:3]
    for t in range(support.shape[3]):
        check_cancelled()
        coords = np.array(np.nonzero(support[..., t]))
        size = coords.shape[1]
        if not size:
            continue
        columns, weights = [], []
        for axis, step in enumerate(spacing_m):
            for offset in (-1, 1):
                neighbor = coords.copy()
                neighbor[axis] += offset
                columns.append(3*np.ravel_multi_index(tuple(neighbor), shape) + axis)
                weights.append(np.full(size, offset/(2*step)))
        divergence = csr_matrix((np.concatenate(weights),
            (np.tile(np.arange(size), 6), np.concatenate(columns))), shape=(size, 3*np.prod(shape)))
        values = velocity[..., t, :].astype(float).ravel()
        # Minimum-norm velocity error consistent with the measured divergence.
        error = lsmr(divergence, divergence @ values, atol=1e-8, btol=1e-8)
        if error[1] not in (0, 1, 2, 4, 5):
            raise RuntimeError('WLS divergence correction did not converge.')
        corrected[..., t, :] = (values-error[0]).reshape(shape+(3,))
    indices = np.nonzero(support)
    adjusted = _pressure_stencil(corrected, indices, dt, spacing_m, rho, mu, convection)
    delta = gradient[indices].astype(float) - adjusted
    distance2 = np.sum((np.indices((5, 5, 5))-2)**2, axis=0)
    kernel = (np.exp(-distance2/2)*(distance2 <= 4))[..., None]

    def smooth(array):
        spatial = convolve(array, kernel, mode='constant')
        return spatial + np.exp(-.5)*(np.roll(spatial, 1, axis=3)+np.roll(spatial, -1, axis=3))

    denominator = np.maximum(smooth(support.astype(float)), 1e-12)
    variance = np.empty_like(gradient)
    squared = np.zeros(support.shape, float)
    for axis in range(3):
        check_cancelled()
        squared[indices] = delta[:, axis]**2
        variance[..., axis] = smooth(squared)/denominator
    return variance


def weighted_system(system, variance, face_gradient):
    incidence = system['rhs_operator'].T
    src, dst = system['edge_pairs'].T
    axis = system['edge_axes']
    weights = 1./np.maximum(1., .5*(variance[src, axis].astype(float)+variance[dst, axis]))
    if weights.size:
        weights = np.maximum(weights, 1e-9*weights.mean())
    weighted = incidence.T @ diags(weights, shape=(len(weights), len(weights)))
    keep = np.ones(len(variance))
    keep[system['anchor_indices']] = 0.
    selector = diags(keep)
    matrix = weighted @ incidence
    scale = max(1., matrix.diagonal().max())
    return {'matrix': (selector @ matrix @ selector + diags((1-keep)*scale)).tocsr(),
            'anchor_indices': system['anchor_indices']}, weighted @ face_gradient
