"""Hybrid eTFCE–GRF: Lazy-Offset Merge-Tree Union-Find + analytical GRF p-values.

Replaces the O(nN) repeated connected-component / active-voxel scan with two
exact reductions on the 0D superlevel merge tree:
1. Active-root lazy-offset sweep for thresholds h_j >= z_est_thr: O(K_j) per
   threshold using compensated double-double (Knuth TwoSum, 106-bit) per-node
   offsets to eliminate subtraction cancellation, plus one O(N_hi) final pass.
2. Analytical prefix-sum collapse for thresholds h_j < z_est_thr: marginal tail
   weights independent of cluster size resolved in O(1) per voxel without
   sorting or entering the union-find.
"""

from __future__ import annotations

import math
import time
from typing import Any

import numpy as np
from scipy import stats

from .grf import aggregate_logpvals_vec, pvox_clust
from .ptfce_baseline import get_or_build_lut, pvox_clust_lut
from .smoothness import estimate_smoothness, fwer_z_threshold

_INV_SQRT_2 = 1.0 / math.sqrt(2.0)
_LOG_FLOOR = math.log(1e-300)
_OFFSETS_3D = np.array(
    [[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]],
    dtype=np.intp,
)


def _fill_weights_for_threshold(
    seen_sizes: Any,
    h: float,
    h_rounded: float,
    z_est_thr: float,
    lut: Any,
    V: int,
    Rd: float,
    pvox_cache: dict[tuple[int, float], float],
    weight_sink: Any,
    batch_lut: bool,
) -> None:
    """Populate ``weight_sink[c] = -log(max(pval, 1e-300))`` for distinct sizes *c*."""
    if batch_lut and lut is not None:
        missing_c: list[int] = []
        for c_raw in seen_sizes:
            c = int(c_raw)
            pval = pvox_cache.get((c, h_rounded))
            if pval is None:
                missing_c.append(c)
            else:
                weight_sink[c] = -math.log(pval if pval > 1e-300 else 1e-300)
        if missing_c:
            pts = np.empty((len(missing_c), 2), dtype=np.float64)
            pts[:, 0] = np.log1p(np.asarray(missing_c, dtype=np.float64))
            pts[:, 1] = h
            log_vals = lut(pts)
            for k_m, c in enumerate(missing_c):
                lv = float(log_vals[k_m])
                if lv < _LOG_FLOOR:
                    lv = _LOG_FLOOR
                pval = math.exp(lv)
                if pval > 1.0:
                    pval = 1.0
                pvox_cache[(c, h_rounded)] = pval
                weight_sink[c] = -math.log(pval if pval > 1e-300 else 1e-300)
        return

    for c_raw in seen_sizes:
        c = int(c_raw)
        key = (c, h_rounded)
        pval = pvox_cache.get(key)
        if pval is None:
            if lut is not None:
                pval = pvox_clust_lut(lut, c, h, z_est_thr)
            else:
                pval = pvox_clust(V, Rd, c, h, z_est_thr)
            pvox_cache[key] = pval
        weight_sink[c] = -math.log(pval if pval > 1e-300 else 1e-300)


def _run_high_sweep(
    sorted_vals: np.ndarray,
    sorted_flat: np.ndarray,
    flat_to_rank: np.ndarray,
    h_high: np.ndarray,
    nh_total: int,
    shape: tuple[int, int, int],
    z_est_thr: float,
    lut: Any,
    V: int,
    Rd: float,
    low_sum_all: float,
    compiled: Any,
    batch_lut: bool,
    progress_queue: Any,
) -> tuple[np.ndarray, dict[str, int]]:
    """Run the descending lazy-offset union-find sweep over h_j >= z_est_thr."""
    sx, sy, sz = shape
    n_hi = len(sorted_vals)
    pvox_cache: dict[tuple[int, float], float] = {}
    sum_active_roots_high = 0
    sum_cursor_high = 0
    max_active_roots_high = 0

    if compiled is not None:
        parent = np.arange(n_hi, dtype=np.intp)
        uf_rank = np.zeros(n_hi, dtype=np.intp)
        uf_size = np.ones(n_hi, dtype=np.intp)
        offset_hi = np.zeros(n_hi, dtype=np.float64)
        offset_lo = np.zeros(n_hi, dtype=np.float64)
        active = np.zeros(n_hi, dtype=bool)
        active_roots = np.empty(n_hi, dtype=np.intp)
        root_pos = np.full(n_hi, -1, dtype=np.intp)
        path_buf = np.empty(64, dtype=np.intp)
        seen = np.zeros(n_hi + 1, dtype=bool)
        unique = np.empty(n_hi, dtype=np.intp)
        logp_by_size = np.empty(n_hi + 1, dtype=np.float64)

        cursor = 0
        n_roots = 0
        for step, idx in enumerate(range(len(h_high) - 1, -1, -1)):
            if progress_queue and step % 50 == 0:
                progress_queue.put(
                    {
                        "name": "hybrid-etfce-grf",
                        "current": step,
                        "total": nh_total,
                        "phase": "thresholds",
                    }
                )
            h = float(h_high[idx])
            h_rounded = round(h, 6)
            cursor, n_roots = compiled.activate_lazy(
                sorted_vals,
                sorted_flat,
                flat_to_rank,
                parent,
                uf_rank,
                uf_size,
                offset_hi,
                offset_lo,
                active,
                active_roots,
                root_pos,
                n_roots,
                path_buf,
                _OFFSETS_3D,
                cursor,
                h,
                sx,
                sy,
                sz,
            )
            if n_roots == 0:
                continue
            sum_active_roots_high += n_roots
            sum_cursor_high += cursor
            if n_roots > max_active_roots_high:
                max_active_roots_high = n_roots

            seen_sizes = compiled.collect_root_sizes(
                active_roots, n_roots, uf_size, seen, unique
            )
            _fill_weights_for_threshold(
                seen_sizes,
                h,
                h_rounded,
                z_est_thr,
                lut,
                V,
                Rd,
                pvox_cache,
                logp_by_size,
                batch_lut,
            )
            compiled.accumulate_roots(
                active_roots, n_roots, uf_size, logp_by_size, offset_hi, offset_lo
            )

        accumulator_hi = np.empty(n_hi, dtype=np.float64)
        compiled.resolve_offsets(
            parent, offset_hi, offset_lo, path_buf, n_hi, low_sum_all, accumulator_hi
        )
    else:
        syz = sy * sz
        parent_py = list(range(n_hi))
        uf_rank_py = [0] * n_hi
        uf_size_py = [1] * n_hi
        off_hi = [0.0] * n_hi
        off_lo = [0.0] * n_hi
        active_py = bytearray(n_hi)
        active_roots_py = [0] * n_hi
        root_pos_py = [-1] * n_hi
        path_buf_py = [0] * 64
        s_vals = sorted_vals.tolist()
        s_flat = sorted_flat.tolist()
        ftr = memoryview(flat_to_rank)

        def find_compress(a: int) -> int:
            p = parent_py[a]
            if p == a:
                return a
            gp = parent_py[p]
            if gp == p:
                return p
            depth = 0
            cur = a
            while parent_py[cur] != cur:
                path_buf_py[depth] = cur
                depth += 1
                cur = parent_py[cur]
            root = cur
            for t in range(depth - 2, -1, -1):
                v = path_buf_py[t]
                pv = path_buf_py[t + 1]
                a_hi = off_hi[v]
                b_hi = off_hi[pv]
                s = a_hi + b_hi
                vv = s - a_hi
                e = (a_hi - (s - vv)) + (b_hi - vv)
                tt = (e + off_lo[v]) + off_lo[pv]
                nhi = s + tt
                off_hi[v] = nhi
                off_lo[v] = tt - (nhi - s)
                parent_py[v] = root
            return root

        n_roots = 0

        def union_lazy(a: int, b: int) -> None:
            nonlocal n_roots
            ra = find_compress(a)
            rb = find_compress(b)
            if ra == rb:
                return
            if uf_rank_py[ra] < uf_rank_py[rb]:
                child, new_root = ra, rb
            elif uf_rank_py[ra] > uf_rank_py[rb]:
                child, new_root = rb, ra
            else:
                child, new_root = rb, ra
                uf_rank_py[new_root] += 1
            parent_py[child] = new_root
            uf_size_py[new_root] += uf_size_py[child]

            a_hi = off_hi[child]
            b_hi = -off_hi[new_root]
            s = a_hi + b_hi
            vv = s - a_hi
            e = (a_hi - (s - vv)) + (b_hi - vv)
            tt = (e + off_lo[child]) - off_lo[new_root]
            nhi = s + tt
            off_hi[child] = nhi
            off_lo[child] = tt - (nhi - s)

            pos = root_pos_py[child]
            n_roots -= 1
            last = active_roots_py[n_roots]
            active_roots_py[pos] = last
            root_pos_py[last] = pos
            root_pos_py[child] = -1

        cursor = 0
        for step, idx in enumerate(range(len(h_high) - 1, -1, -1)):
            if progress_queue and step % 50 == 0:
                progress_queue.put(
                    {
                        "name": "hybrid-etfce-grf",
                        "current": step,
                        "total": nh_total,
                        "phase": "thresholds",
                    }
                )
            h = float(h_high[idx])
            h_rounded = round(h, 6)
            while cursor < n_hi and s_vals[cursor] >= h:
                i = cursor
                active_py[i] = 1
                active_roots_py[n_roots] = i
                root_pos_py[i] = n_roots
                n_roots += 1

                fi = s_flat[i]
                xi = fi // syz
                rem = fi - xi * syz
                yi = rem // sz
                zi = rem - yi * sz

                if xi + 1 < sx:
                    ni = ftr[fi + syz]
                    if ni >= 0 and active_py[ni]:
                        union_lazy(i, ni)
                if xi > 0:
                    ni = ftr[fi - syz]
                    if ni >= 0 and active_py[ni]:
                        union_lazy(i, ni)
                if yi + 1 < sy:
                    ni = ftr[fi + sz]
                    if ni >= 0 and active_py[ni]:
                        union_lazy(i, ni)
                if yi > 0:
                    ni = ftr[fi - sz]
                    if ni >= 0 and active_py[ni]:
                        union_lazy(i, ni)
                if zi + 1 < sz:
                    ni = ftr[fi + 1]
                    if ni >= 0 and active_py[ni]:
                        union_lazy(i, ni)
                if zi > 0:
                    ni = ftr[fi - 1]
                    if ni >= 0 and active_py[ni]:
                        union_lazy(i, ni)
                cursor += 1

            if n_roots == 0:
                continue
            sum_active_roots_high += n_roots
            sum_cursor_high += cursor
            if n_roots > max_active_roots_high:
                max_active_roots_high = n_roots

            seen_sizes = {uf_size_py[active_roots_py[k]] for k in range(n_roots)}
            weights_by_size: dict[int, float] = {}
            _fill_weights_for_threshold(
                seen_sizes,
                h,
                h_rounded,
                z_est_thr,
                lut,
                V,
                Rd,
                pvox_cache,
                weights_by_size,
                batch_lut,
            )
            for k in range(n_roots):
                r = active_roots_py[k]
                w = weights_by_size[uf_size_py[r]]
                hi = off_hi[r]
                s = hi + w
                vv = s - hi
                e = (hi - (s - vv)) + (w - vv)
                tt = e + off_lo[r]
                nhi = s + tt
                off_hi[r] = nhi
                off_lo[r] = tt - (nhi - s)

        acc_list = [0.0] * n_hi
        for i in range(n_hi):
            r = find_compress(i)
            if i == r:
                hi, lo = off_hi[i], off_lo[i]
            else:
                a_hi, b_hi = off_hi[i], off_hi[r]
                s = a_hi + b_hi
                vv = s - a_hi
                e = (a_hi - (s - vv)) + (b_hi - vv)
                tt = (e + off_lo[i]) + off_lo[r]
                hi = s + tt
                lo = tt - (hi - s)
            s = hi + low_sum_all
            vv = s - hi
            e = (hi - (s - vv)) + (low_sum_all - vv)
            acc_list[i] = s + (e + lo)
        accumulator_hi = np.asarray(acc_list, dtype=np.float64)

    return accumulator_hi, {
        "sum_active_roots_high": sum_active_roots_high,
        "sum_cursor_high": sum_cursor_high,
        "max_active_roots_high": max_active_roots_high,
        "n_pvox_cache_entries": len(pvox_cache),
    }


def ptfce_exact(
    Z: np.ndarray,
    mask: np.ndarray,
    z_est_thr: float = 1.3,
    lut_density: int = 120,
    use_lut: bool = True,
    max_thresholds: int = 500,
    verbose: bool = True,
    progress_queue=None,
    smooth_override: dict | None = None,
    uf_backend: str = "python",
    batch_lut: bool = True,
) -> dict:
    """Run hybrid eTFCE–GRF via Lazy-Offset Merge-Tree Union-Find + analytical GRF p-values.

    Parameters
    ----------
    max_thresholds : int
        Number of equi-spaced thresholds on the -log(p) scale.
        Default 500 (five times standard pTFCE's 100 thresholds).
    smooth_override : dict or None
        Pre-computed smoothness dict (from residuals). When provided,
        skips the Z-map-based smoothness estimation.
    uf_backend : {"python", "numba", "auto"}
        Union-find execution backend. Both ``python`` and ``numba`` use the
        exact compensated double-double lazy-offset merge-tree algorithm and
        produce bitwise-identical outputs. ``numba`` requires ``pytfce[accelerated]``;
        ``auto`` falls back to Python only when Numba is not installed.
    batch_lut : bool
        When True (default) and ``use_lut`` is True, evaluate missing unique
        cluster sizes per threshold in one vectorized LUT call (bitwise identical
        to scalar ``pvox_clust_lut`` calls).
    """
    if uf_backend not in ("python", "numba", "auto"):
        raise ValueError("uf_backend must be 'python', 'numba', or 'auto'")
    Z = np.asarray(Z, dtype=np.float64)
    mask = np.asarray(mask, dtype=bool)
    Z_clean = np.where(np.isfinite(Z) & mask, Z, 0.0)
    z_max = float(Z_clean.max())

    if z_max <= 0:
        return _empty_result(Z)

    t0_total = time.perf_counter()
    if smooth_override is not None:
        smooth_info = smooth_override
    else:
        smooth_info = estimate_smoothness(Z_clean, mask)
    Rd = smooth_info["Rd"]
    V = smooth_info["V"]
    n_resels = smooth_info["n_resels"]
    fwer_thresh = fwer_z_threshold(n_resels)

    lut = None
    if use_lut:
        h_max_lut = max(z_max + 1.0, 12.0)
        lut = get_or_build_lut(
            V,
            Rd,
            z_est_thr,
            lut_density,
            h_max_lut,
            verbose=verbose and progress_queue is None,
        )
    t_lut = time.perf_counter() - t0_total

    compiled = None
    if uf_backend != "python":
        try:
            from . import _union_find_numba as compiled
        except ModuleNotFoundError as exc:
            if exc.name != "numba":
                raise
            if uf_backend == "numba":
                raise ImportError(
                    "uf_backend='numba' requires pytfce[accelerated]"
                ) from exc

    # ── Build DENSE equi-spaced threshold grid ─────────────────────
    flat_Z = Z_clean.ravel()
    pos_mask = (flat_Z > 0) & mask.ravel()
    pos_indices = np.flatnonzero(pos_mask)
    pos_values = flat_Z[pos_indices]
    n_pos = len(pos_indices)

    if n_pos == 0:
        return _empty_result(Z)

    Nh = max_thresholds

    logp_max = -stats.norm.logsf(z_max)
    logp_grid = np.linspace(0, logp_max, Nh)
    delta = float(logp_grid[1] - logp_grid[0] if Nh > 1 else logp_max)
    h_grid = stats.norm.isf(np.exp(-logp_grid))
    # The logsf/exp/isf round trip can overshoot by one ulp, excluding peaks.
    h_grid[-1] = min(h_grid[-1], z_max)
    h_grid[0] = -1e10

    if verbose and progress_queue is None:
        print(
            f"  [hybrid eTFCE–GRF] Rd={Rd:.1f}, V={V}, Nh={Nh}, "
            f"n_resels={n_resels:.0f}, FWER-Z={fwer_thresh:.3f}"
        )

    # ── Partition at z_est_thr: analytical < z_est_thr + lazy-offset UF >= z_est_thr
    t0_sweep = time.perf_counter()

    m = int(np.searchsorted(h_grid, z_est_thr, side="left"))
    h_low = h_grid[:m]
    h_high = h_grid[m:]

    prefix_low = np.zeros(m + 1, dtype=np.float64)
    running = 0.0
    for j in range(m):
        pval = 0.5 * math.erfc(float(h_low[j]) * _INV_SQRT_2)
        running += -math.log(pval if pval > 1e-300 else 1e-300)
        prefix_low[j + 1] = running
    low_sum_all = float(prefix_low[m])

    brain_acc = np.zeros(flat_Z.shape[0], dtype=np.float64)

    if m < Nh:
        hi_sel = pos_values >= float(h_high[0])
        hi_indices, hi_values = pos_indices[hi_sel], pos_values[hi_sel]
        low_indices, low_values = pos_indices[~hi_sel], pos_values[~hi_sel]
    else:
        hi_indices = np.empty(0, dtype=np.intp)
        hi_values = np.empty(0, dtype=np.float64)
        low_indices, low_values = pos_indices, pos_values

    if len(low_indices) > 0 and m > 0:
        brain_acc[low_indices] = prefix_low[
            np.searchsorted(h_low, low_values, side="right")
        ]

    n_hi = len(hi_indices)
    sweep_stats = {
        "sum_active_roots_high": 0,
        "sum_cursor_high": 0,
        "max_active_roots_high": 0,
        "n_pvox_cache_entries": 0,
    }
    if n_hi > 0 and len(h_high) > 0:
        order = np.argsort(-hi_values)
        sorted_flat = hi_indices[order]
        sorted_vals = hi_values[order]
        flat_to_rank = np.full(flat_Z.shape[0], -1, dtype=np.intp)
        flat_to_rank[sorted_flat] = np.arange(n_hi, dtype=np.intp)

        accumulator_hi, sweep_stats = _run_high_sweep(
            sorted_vals,
            sorted_flat,
            flat_to_rank,
            h_high,
            Nh,
            Z.shape,
            z_est_thr,
            lut,
            V,
            Rd,
            low_sum_all,
            compiled,
            batch_lut,
            progress_queue,
        )
        brain_acc[sorted_flat] = accumulator_hi

    t_sweep = time.perf_counter() - t0_sweep

    # ── Aggregate ────────────────────────────────────────────────────
    brain_acc_3d = brain_acc.reshape(Z.shape)
    active_mask = mask & (brain_acc_3d > 0)
    enhanced_logp = np.zeros_like(Z_clean)
    enhanced_logp[active_mask] = aggregate_logpvals_vec(
        brain_acc_3d[active_mask], delta
    )

    p_enhanced = np.ones_like(Z_clean)
    p_enhanced[active_mask] = np.exp(-enhanced_logp[active_mask])
    p_enhanced = np.clip(p_enhanced, np.finfo(float).tiny, 1.0 - np.finfo(float).eps)

    Z_enhanced = np.zeros_like(Z_clean)
    Z_enhanced[active_mask] = stats.norm.isf(p_enhanced[active_mask])

    if progress_queue:
        progress_queue.put(
            {"name": "hybrid-etfce-grf", "current": Nh, "total": Nh, "phase": "done"}
        )

    t_total = time.perf_counter() - t0_total

    return {
        "p": p_enhanced,
        "logp": enhanced_logp,
        "Z_enhanced": Z_enhanced,
        "smoothness": smooth_info,
        "fwer_z_thresh": fwer_thresh,
        "diagnostics": {
            "sweep_time": round(t_sweep, 6),
            "lut_time": round(t_lut, 6),
            "total_time": round(t_total, 6),
            "uf_backend": "numba" if compiled is not None else "python",
            "uf_algorithm": "lazy-offset-merge-tree",
            "batch_lut": batch_lut,
            "n_positive_voxels": n_pos,
            "n_high_voxels": n_hi,
            "n_thresholds_used": Nh,
            "n_thresholds_high": len(h_high),
            "n_thresholds_low": m,
            "sum_active_roots_high": sweep_stats["sum_active_roots_high"],
            "sum_cursor_high": sweep_stats["sum_cursor_high"],
            "max_active_roots_high": sweep_stats["max_active_roots_high"],
            "compression_ratio_high": (
                sweep_stats["sum_cursor_high"] / sweep_stats["sum_active_roots_high"]
                if sweep_stats["sum_active_roots_high"] > 0
                else 0.0
            ),
            "n_pvox_cache_entries": sweep_stats["n_pvox_cache_entries"],
        },
    }


from pytfce.core import _empty_result  # noqa: E402
