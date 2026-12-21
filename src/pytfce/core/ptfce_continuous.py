"""Grid-free exact continuous pTFCE limit sqrt(2 * I(v)) via Lazy-Offset Merge-Tree.

Computes for every positive in-mask voxel v the exact continuous integral

    I(v) = integral_0^{L_v} -log P(Z >= h(L) | c_v(h(L))) dL,

where L(h) = -log(1 - Phi(h)), L_v = L(Z_v), and c_v(h) is the piecewise-constant
size of the 6-connected component containing v at threshold h, under the same
fixed 120x120 log-p LUT used by discrete ptfce / ptfce_exact.
"""

from __future__ import annotations

import math
import time
from typing import Any

import numpy as np
from scipy import integrate, special, stats

from pytfce.core import _empty_result
from pytfce.core.ptfce_baseline import get_or_build_lut
from pytfce.core.smoothness import estimate_smoothness, fwer_z_threshold

_INV_SQRT_2 = 1.0 / math.sqrt(2.0)
_INV_SQRT_2PI = 1.0 / math.sqrt(2.0 * math.pi)
_NEG_LOG_FLOOR = -math.log(1e-300)
_OFFSETS_3D = np.array(
    [[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]],
    dtype=np.intp,
)
_GL_NODES, _GL_WEIGHTS = np.polynomial.legendre.leggauss(12)
_GL_NODES = np.ascontiguousarray(_GL_NODES, dtype=np.float64)
_GL_WEIGHTS = np.ascontiguousarray(_GL_WEIGHTS, dtype=np.float64)


def _load_continuous_kernels():
    """Import Numba continuous merge-tree kernels lazily so base pytfce stays Numba-free."""
    try:
        from . import _continuous_merge_tree_numba as kernels
    except ModuleNotFoundError as exc:
        if exc.name == "numba":
            raise ImportError(
                "ptfce_continuous_limit requires pytfce[accelerated] (numba)"
            ) from exc
        raise
    return kernels


def _precompute_lut_cell_integrals(h_lut_grid: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Precompute exact Delta L_k and Delta F_k = int_{h_k}^{h_{k+1}} h * (phi(h)/sf(h)) dh."""
    nh = len(h_lut_grid)
    l_knots = -special.log_ndtr(-h_lut_grid)
    cell_dl = np.diff(l_knots)
    cell_df = np.empty(nh - 1, dtype=np.float64)

    def _integrand(h: float) -> float:
        log_sf = float(special.log_ndtr(-h))
        log_phi = -0.5 * h * h - 0.5 * math.log(2.0 * math.pi)
        return h * math.exp(log_phi - log_sf)

    for k in range(nh - 1):
        val, _ = integrate.quad(
            _integrand,
            float(h_lut_grid[k]),
            float(h_lut_grid[k + 1]),
            epsabs=1e-14,
            epsrel=1e-13,
        )
        cell_df[k] = val
    return (
        np.ascontiguousarray(cell_dl, dtype=np.float64),
        np.ascontiguousarray(cell_df, dtype=np.float64),
    )


def ptfce_continuous_limit(
    Z: np.ndarray,
    mask: np.ndarray,
    z_est_thr: float = 1.3,
    lut_density: int = 120,
    smooth_override: dict | None = None,
    verbose: bool = False,
) -> dict[str, Any]:
    """Compute grid-free continuous limit logp_cont(v) = sqrt(2 * I(v)) under the fixed LUT."""
    Z = np.asarray(Z, dtype=np.float64)
    mask = np.asarray(mask, dtype=bool)
    Z_clean = np.where(np.isfinite(Z) & mask, Z, 0.0)
    z_max = float(Z_clean.max())
    if z_max <= 0:
        return _empty_result(Z)

    kernels = _load_continuous_kernels()

    t0_total = time.perf_counter()
    smooth_info = (
        smooth_override if smooth_override is not None else estimate_smoothness(Z_clean, mask)
    )
    Rd = smooth_info["Rd"]
    V = smooth_info["V"]
    fwer_thresh = fwer_z_threshold(smooth_info["n_resels"])
    lut = get_or_build_lut(
        V, Rd, z_est_thr, lut_density, max(z_max + 1.0, 12.0), verbose=verbose
    )
    t_lut = time.perf_counter() - t0_total

    log_c_grid = np.ascontiguousarray(lut.grid[0], dtype=np.float64)
    h_lut_grid = np.ascontiguousarray(lut.grid[1], dtype=np.float64)
    neg_table = np.ascontiguousarray(-lut.values, dtype=np.float64)
    cell_dl, cell_df = _precompute_lut_cell_integrals(h_lut_grid)

    t0_sweep = time.perf_counter()
    flat_Z = Z_clean.ravel()
    pos_indices = np.flatnonzero((flat_Z > 0) & mask.ravel())
    pos_values = flat_Z[pos_indices]
    if len(pos_indices) == 0:
        return _empty_result(Z)

    l_est = float(-special.log_ndtr(-z_est_thr))
    i_low_full = 0.5 * l_est * l_est

    integral_flat = np.zeros(flat_Z.shape[0], dtype=np.float64)
    hi_sel = pos_values > z_est_thr
    hi_indices = pos_indices[hi_sel]
    hi_values = pos_values[hi_sel]
    low_indices = pos_indices[~hi_sel]
    low_values = pos_values[~hi_sel]

    if len(low_indices) > 0:
        l_low = -special.log_ndtr(-low_values)
        integral_flat[low_indices] = 0.5 * l_low * l_low

    n_hi = len(hi_indices)
    if n_hi > 0:
        order = np.argsort(-hi_values)
        sorted_flat = hi_indices[order]
        sorted_vals = hi_values[order]
        flat_to_rank = np.full(flat_Z.shape[0], -1, dtype=np.intp)
        flat_to_rank[sorted_flat] = np.arange(n_hi, dtype=np.intp)

        sx, sy, sz = Z.shape
        i_high = kernels.continuous_merge_tree_sweep(
            sorted_vals,
            sorted_flat,
            flat_to_rank,
            sx,
            sy,
            sz,
            float(z_est_thr),
            log_c_grid,
            h_lut_grid,
            neg_table,
            cell_dl,
            cell_df,
            _GL_NODES,
            _GL_WEIGHTS,
            _OFFSETS_3D,
        )
        integral_flat[sorted_flat] = i_low_full + i_high

    t_sweep = time.perf_counter() - t0_sweep

    integral_3d = integral_flat.reshape(Z.shape)
    active_mask = mask & (integral_3d > 0)
    enhanced_logp = np.zeros_like(Z_clean)
    enhanced_logp[active_mask] = np.sqrt(2.0 * integral_3d[active_mask])

    p_enhanced = np.ones_like(Z_clean)
    p_enhanced[active_mask] = np.exp(-enhanced_logp[active_mask])
    p_enhanced = np.clip(p_enhanced, np.finfo(float).tiny, 1.0 - np.finfo(float).eps)

    Z_enhanced = np.zeros_like(Z_clean)
    Z_enhanced[active_mask] = stats.norm.isf(p_enhanced[active_mask])

    t_total = time.perf_counter() - t0_total
    return {
        "p": p_enhanced,
        "logp": enhanced_logp,
        "Z_enhanced": Z_enhanced,
        "integral": integral_3d,
        "smoothness": smooth_info,
        "fwer_z_thresh": fwer_thresh,
        "diagnostics": {
            "sweep_time": round(t_sweep, 6),
            "lut_time": round(t_lut, 6),
            "total_time": round(t_total, 6),
            "n_positive_voxels": len(pos_indices),
            "n_high_voxels": n_hi,
        },
    }
