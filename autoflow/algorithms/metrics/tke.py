"""Optional turbulent kinetic energy from measured velocity dispersion."""

import numpy as np
import os
from ...task_control import check_cancelled
from ..surfaces import create_uniform_grid

from ._common import _ensure_mask4d


def compute_tke_array_from_sigma(sigma, rho=1060.0):
    rho = float(rho)
    if not np.isfinite(rho) or rho <= 0:
        raise ValueError('TKE density must be finite and positive (kg/m3)')
    sigma = np.asarray(sigma)
    if sigma.ndim not in (4, 5) or sigma.shape[-1] != 3:
        raise ValueError(f'sigma must be XYZ3 or XYZT3, got {sigma.shape}')
    flat = sigma.reshape(-1, 3)
    result = np.empty(len(flat), dtype=np.float32)
    block_size = max(1, int(os.environ.get("AUTOFLOW_TKE_BLOCK_ROWS", "262144")))
    for start in range(0, len(flat), block_size):
        check_cancelled()
        block = slice(start, start+block_size)
        values = flat[block]
        squared_cm_s = np.einsum("ij,ij->i", values, values, dtype=np.float64)
        result[block] = squared_cm_s * (0.5 * rho / 10000.0)
    return result.reshape(sigma.shape[:-1])


def _prepare_tke_array(mask4d, tke_array=None, sigma=None, rho=1060.0):
    mask4d = _ensure_mask4d(mask4d)
    Nt = int(mask4d.shape[-1])

    if tke_array is None:
        if sigma is None:
            raise ValueError("tke_array or sigma is required")
        tke_array = compute_tke_array_from_sigma(sigma, rho=rho)

    tke_array = np.asarray(tke_array, dtype=np.float32)
    if tke_array.ndim == 3:
        tke_array = tke_array[..., None]
    elif tke_array.ndim != 4:
        raise ValueError(f"tke_array must be XYZ or XYZT, got {tke_array.shape}")
    if tke_array.shape[3] not in (1, Nt):
        raise ValueError(f"tke_array time dimension {tke_array.shape[3]} does not match mask {Nt}")

    if tke_array.shape[:3] != mask4d.shape[:3]:
        raise ValueError('TKE spatial dimensions must match the mask')
    tke_array = np.where(mask4d, tke_array, np.float32(0))
    return tke_array


def compute_tke_metrics(mask4d, spacing, origin=(0, 0, 0), tke_array=None, sigma=None, rho=1060.0):
    mask4d = _ensure_mask4d(mask4d)
    tke_array = _prepare_tke_array(mask4d, tke_array=tke_array, sigma=sigma, rho=rho)
    tke_peak = np.max(tke_array, axis=3)

    TKE = create_uniform_grid(tke_peak, spacing, origin=origin, name="TKE")
    mesh_union = create_uniform_grid(np.max(mask4d > 0, axis=-1), spacing, origin=origin)
    mesh_union = mesh_union.threshold(0.1)
    TKE = mesh_union.sample(TKE)

    return {
        "tke_volume": TKE,
        "tke_array": tke_array,
        "tke_peak": np.asarray(tke_peak, dtype=np.float32),
    }
