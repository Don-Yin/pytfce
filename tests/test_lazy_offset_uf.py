"""Tests for Lazy-Offset Merge-Tree UF and grid-free continuous limit sqrt(2I)."""

from __future__ import annotations

import numpy as np
import pytest

from pytfce import ptfce_baseline, ptfce_continuous_limit, ptfce_exact


def test_lazy_uf_matches_baseline_on_matched_grid():
    rng = np.random.default_rng(12345)
    shape = (14, 14, 14)
    mask = np.ones(shape, dtype=bool)
    mask[0, :, :] = False
    smooth = {
        "V": int(mask.sum()),
        "Rd": 300.0,
        "n_resels": 50.0,
        "dLh": 0.1,
        "resel_size": 50.0,
        "fwhm_voxels": [3.5, 3.5, 3.5],
    }
    z = rng.normal(0.5, 2.5, size=shape)
    z[4:7, 4:7, 4:7] = 6.5
    z[9:11, 9:11, 9:11] = 12.2
    pos = (z > 0) & mask

    bl = ptfce_baseline(z, mask, Nh=100, connectivity=6, smooth_override=smooth, verbose=False)
    py_batch = ptfce_exact(
        z, mask, max_thresholds=100, smooth_override=smooth, verbose=False, uf_backend="python", batch_lut=True
    )
    py_scalar = ptfce_exact(
        z, mask, max_thresholds=100, smooth_override=smooth, verbose=False, uf_backend="python", batch_lut=False
    )
    assert np.array_equal(py_batch["Z_enhanced"], py_scalar["Z_enhanced"])
    max_dz = float(np.abs(py_batch["Z_enhanced"][pos] - bl["Z_enhanced"][pos]).max())
    assert max_dz < 1e-12
    assert py_batch["diagnostics"]["uf_algorithm"] == "lazy-offset-merge-tree"
    assert py_batch["diagnostics"]["compression_ratio_high"] > 1.0


def test_lazy_uf_all_below_z_est_thr():
    rng = np.random.default_rng(7)
    shape = (10, 10, 10)
    mask = np.ones(shape, dtype=bool)
    smooth = {"V": 1000, "Rd": 80.0, "n_resels": 15.0}
    z_low = rng.uniform(-1.0, 1.25, size=shape)
    bl = ptfce_baseline(z_low, mask, Nh=100, connectivity=6, smooth_override=smooth, verbose=False)
    ex = ptfce_exact(z_low, mask, max_thresholds=100, smooth_override=smooth, verbose=False, uf_backend="python")
    pos = (z_low > 0) & mask
    assert ex["diagnostics"]["n_high_voxels"] == 0
    assert float(np.abs(ex["Z_enhanced"][pos] - bl["Z_enhanced"][pos]).max()) < 1e-12


def test_continuous_limit_convergence_and_sandwich():
    pytest.importorskip("numba")
    rng = np.random.default_rng(42)
    shape = (12, 12, 12)
    mask = np.ones(shape, dtype=bool)
    smooth = {"V": int(mask.sum()), "Rd": 180.0, "n_resels": 30.0}
    z = rng.normal(0.4, 2.2, size=shape)
    z[4:7, 4:7, 4:7] += 4.0

    cont = ptfce_continuous_limit(z, mask, smooth_override=smooth, verbose=False)
    d200 = ptfce_exact(z, mask, max_thresholds=200, smooth_override=smooth, verbose=False, uf_backend="numba")
    d1000 = ptfce_exact(z, mask, max_thresholds=1000, smooth_override=smooth, verbose=False, uf_backend="numba")

    pos = (z > 0) & mask
    err200 = float(np.sqrt(np.mean((d200["logp"][pos] - cont["logp"][pos]) ** 2)))
    err1000 = float(np.sqrt(np.mean((d1000["logp"][pos] - cont["logp"][pos]) ** 2)))
    # O(1/n): 5x finer grid should cut RMSE by ~5x (allow generous factor > 3.5x on tiny 12^3 field)
    assert err1000 < err200 / 3.5
    assert err1000 < 0.05
