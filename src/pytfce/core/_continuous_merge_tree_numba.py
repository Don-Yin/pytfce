"""Numba kernels for the grid-free exact continuous pTFCE limit sqrt(2 * I(v)).

Imported lazily by ``pytfce.core.ptfce_continuous.ptfce_continuous_limit``.
Reuses the compensated double-double lazy-offset helpers from ``_union_find_numba``.
"""

from __future__ import annotations

import math

import numpy as np
from numba import njit

from ._union_find_numba import _dd_add, _find_compress

_INV_SQRT_2 = 1.0 / math.sqrt(2.0)
_INV_SQRT_2PI = 1.0 / math.sqrt(2.0 * math.pi)
_NEG_LOG_FLOOR = -math.log(1e-300)


@njit(cache=True)
def _hazard_scalar(h):
    """Standard normal hazard rate phi(h) / (1 - Phi(h)), accurate for all h >= 0."""
    if h <= 25.0:
        sf = 0.5 * math.erfc(h * _INV_SQRT_2)
        return (_INV_SQRT_2PI * math.exp(-0.5 * h * h)) / sf
    inv_h = 1.0 / h
    inv_h2 = inv_h * inv_h
    return h + inv_h * (
        1.0 + inv_h2 * (-2.0 + inv_h2 * (10.0 + inv_h2 * (-74.0 + 706.0 * inv_h2)))
    )


@njit(cache=True)
def _neg_logsf_scalar(h):
    """-log(1 - Phi(h)) accurate for all h >= 0."""
    if h <= 25.0:
        return -math.log(0.5 * math.erfc(h * _INV_SQRT_2))
    haz = _hazard_scalar(h)
    return 0.5 * h * h + 0.5 * math.log(2.0 * math.pi) + math.log(haz)


@njit(cache=True)
def _integrate_linear_piece(ha, hb, a, b, gl_nodes, gl_weights):
    """Integrate (a + b * h) * (phi(h) / sf(h)) dh on [ha, hb] via 12-pt Gauss-Legendre."""
    if hb <= ha:
        return 0.0
    dl = _neg_logsf_scalar(hb) - _neg_logsf_scalar(ha)
    if b == 0.0:
        return a * dl
    mid = 0.5 * (ha + hb)
    half = 0.5 * (hb - ha)
    acc = 0.0
    for q in range(len(gl_nodes)):
        hq = mid + half * gl_nodes[q]
        acc += gl_weights[q] * hq * _hazard_scalar(hq)
    return a * dl + b * (half * acc)


@njit(cache=True)
def _integrate_clipped_linear(
    ha, hb, h0, h1, y0, y1, is_full_cell, cell_dl, cell_df, gl_nodes, gl_weights
):
    """Integrate clip(y0 + (y1-y0)/(h1-h0) * (h-h0), 0, _NEG_LOG_FLOOR) dL(h) over [ha, hb]."""
    if hb <= ha:
        return 0.0
    slope = (y1 - y0) / (h1 - h0)
    ya = y0 + slope * (ha - h0)
    yb = y0 + slope * (hb - h0)

    if ya >= _NEG_LOG_FLOOR and yb >= _NEG_LOG_FLOOR:
        dl = cell_dl if is_full_cell else (_neg_logsf_scalar(hb) - _neg_logsf_scalar(ha))
        return _NEG_LOG_FLOOR * dl
    if ya <= 0.0 and yb <= 0.0:
        return 0.0
    if 0.0 <= ya <= _NEG_LOG_FLOOR and 0.0 <= yb <= _NEG_LOG_FLOOR:
        intercept = y0 - slope * h0
        if is_full_cell:
            return intercept * cell_dl + slope * cell_df
        return _integrate_linear_piece(ha, hb, intercept, slope, gl_nodes, gl_weights)

    pts = np.empty(4, dtype=np.float64)
    n_pts = 2
    pts[0] = ha
    pts[1] = hb
    if slope != 0.0:
        h_zero = h0 - y0 / slope
        if ha < h_zero < hb:
            pts[n_pts] = h_zero
            n_pts += 1
        h_ceil = h0 + (_NEG_LOG_FLOOR - y0) / slope
        if ha < h_ceil < hb:
            pts[n_pts] = h_ceil
            n_pts += 1
    for i in range(1, n_pts):
        key = pts[i]
        j = i - 1
        while j >= 0 and pts[j] > key:
            pts[j + 1] = pts[j]
            j -= 1
        pts[j + 1] = key

    total = 0.0
    intercept = y0 - slope * h0
    for i in range(n_pts - 1):
        p0 = pts[i]
        p1 = pts[i + 1]
        if p1 <= p0:
            continue
        ym = y0 + slope * (0.5 * (p0 + p1) - h0)
        if ym >= _NEG_LOG_FLOOR:
            total += _NEG_LOG_FLOOR * (_neg_logsf_scalar(p1) - _neg_logsf_scalar(p0))
        elif ym > 0.0:
            total += _integrate_linear_piece(p0, p1, intercept, slope, gl_nodes, gl_weights)
    return total


@njit(cache=True)
def _integrate_edge_lut(
    c,
    h_lo,
    h_hi,
    log_c_grid,
    h_lut_grid,
    neg_table,
    cell_dl,
    cell_df,
    gl_nodes,
    gl_weights,
):
    """Exact integral of g_LUT(c, h) dL(h) over [h_lo, h_hi] for fixed cluster size *c*."""
    if h_hi <= h_lo:
        return 0.0

    lc = math.log1p(float(c))
    nc = len(log_c_grid)
    c_step = log_c_grid[1] - log_c_grid[0]
    pos_c = (lc - log_c_grid[0]) / c_step
    if pos_c < 0.0:
        ci = 0
        tc = pos_c
    elif pos_c >= nc - 1:
        ci = nc - 2
        tc = pos_c - ci
    else:
        ci = int(pos_c)
        tc = pos_c - ci
    om_tc = 1.0 - tc

    nh = len(h_lut_grid)
    h_min_lut = h_lut_grid[0]
    h_step = h_lut_grid[1] - h_lut_grid[0]

    k_lo = int((h_lo - h_min_lut) / h_step)
    if k_lo < 0:
        k_lo = 0
    elif k_lo > nh - 2:
        k_lo = nh - 2

    k_hi = int((h_hi - h_min_lut) / h_step)
    if k_hi < 0:
        k_hi = 0
    elif k_hi > nh - 2:
        k_hi = nh - 2

    total = 0.0
    for k in range(k_lo, k_hi + 1):
        h0 = h_lut_grid[k]
        h1 = h_lut_grid[k + 1]
        ha = h_lo if k == k_lo else h0
        hb = h_hi if k == k_hi else h1
        if hb <= ha:
            continue
        y0 = om_tc * neg_table[ci, k] + tc * neg_table[ci + 1, k]
        y1 = om_tc * neg_table[ci, k + 1] + tc * neg_table[ci + 1, k + 1]
        is_full = (ha == h0) and (hb == h1)
        total += _integrate_clipped_linear(
            ha, hb, h0, h1, y0, y1, is_full, cell_dl[k], cell_df[k], gl_nodes, gl_weights
        )
    return total


@njit(cache=True)
def _flush_root(
    r,
    h_now,
    uf_size,
    h_prev,
    offset_hi,
    offset_lo,
    log_c_grid,
    h_lut_grid,
    neg_table,
    cell_dl,
    cell_df,
    gl_nodes,
    gl_weights,
):
    """Accumulate exact integral on [h_now, h_prev[r]] into root *r*'s lazy offset."""
    hp = h_prev[r]
    if hp > h_now:
        w = _integrate_edge_lut(
            uf_size[r],
            h_now,
            hp,
            log_c_grid,
            h_lut_grid,
            neg_table,
            cell_dl,
            cell_df,
            gl_nodes,
            gl_weights,
        )
        nhi, nlo = _dd_add(offset_hi[r], offset_lo[r], w, 0.0)
        offset_hi[r] = nhi
        offset_lo[r] = nlo
        h_prev[r] = h_now


@njit(cache=True)
def continuous_merge_tree_sweep(
    sorted_vals,
    sorted_flat,
    flat_to_rank,
    sx,
    sy,
    sz,
    z_est_thr,
    log_c_grid,
    h_lut_grid,
    neg_table,
    cell_dl,
    cell_df,
    gl_nodes,
    gl_weights,
    offsets_3d,
):
    """Single-pass O(N_hi log N_hi) merge-tree sweep computing exact I_high(v)."""
    n_hi = len(sorted_vals)
    syz = sy * sz

    parent = np.arange(n_hi, dtype=np.intp)
    uf_rank = np.zeros(n_hi, dtype=np.intp)
    uf_size = np.ones(n_hi, dtype=np.intp)
    offset_hi = np.zeros(n_hi, dtype=np.float64)
    offset_lo = np.zeros(n_hi, dtype=np.float64)
    h_prev = np.zeros(n_hi, dtype=np.float64)
    active = np.zeros(n_hi, dtype=np.bool_)
    active_roots = np.empty(n_hi, dtype=np.intp)
    root_pos = np.full(n_hi, -1, dtype=np.intp)
    path_buf = np.empty(64, dtype=np.intp)

    n_roots = 0
    for i in range(n_hi):
        h_now = sorted_vals[i]
        active[i] = True
        h_prev[i] = h_now
        active_roots[n_roots] = i
        root_pos[i] = n_roots
        n_roots += 1

        fi = sorted_flat[i]
        xi = fi // syz
        rem = fi - xi * syz
        yi = rem // sz
        zi = rem - yi * sz

        for d in range(6):
            nx = xi + offsets_3d[d, 0]
            ny = yi + offsets_3d[d, 1]
            nz = zi + offsets_3d[d, 2]
            if 0 <= nx < sx and 0 <= ny < sy and 0 <= nz < sz:
                ni = flat_to_rank[nx * syz + ny * sz + nz]
                if ni >= 0 and active[ni]:
                    ra = _find_compress(parent, offset_hi, offset_lo, path_buf, i)
                    rb = _find_compress(parent, offset_hi, offset_lo, path_buf, ni)
                    if ra == rb:
                        continue
                    _flush_root(
                        ra, h_now, uf_size, h_prev, offset_hi, offset_lo,
                        log_c_grid, h_lut_grid, neg_table, cell_dl, cell_df,
                        gl_nodes, gl_weights,
                    )
                    _flush_root(
                        rb, h_now, uf_size, h_prev, offset_hi, offset_lo,
                        log_c_grid, h_lut_grid, neg_table, cell_dl, cell_df,
                        gl_nodes, gl_weights,
                    )
                    if uf_rank[ra] < uf_rank[rb]:
                        child, new_root = ra, rb
                    elif uf_rank[ra] > uf_rank[rb]:
                        child, new_root = rb, ra
                    else:
                        child, new_root = rb, ra
                        uf_rank[new_root] += 1
                    parent[child] = new_root
                    uf_size[new_root] += uf_size[child]
                    nhi, nlo = _dd_add(
                        offset_hi[child], offset_lo[child],
                        -offset_hi[new_root], -offset_lo[new_root],
                    )
                    offset_hi[child] = nhi
                    offset_lo[child] = nlo
                    h_prev[new_root] = h_now

                    pos = root_pos[child]
                    n_roots -= 1
                    last = active_roots[n_roots]
                    active_roots[pos] = last
                    root_pos[last] = pos
                    root_pos[child] = -1

    for k in range(n_roots):
        r = active_roots[k]
        _flush_root(
            r, z_est_thr, uf_size, h_prev, offset_hi, offset_lo,
            log_c_grid, h_lut_grid, neg_table, cell_dl, cell_df,
            gl_nodes, gl_weights,
        )

    i_high = np.empty(n_hi, dtype=np.float64)
    for i in range(n_hi):
        r = _find_compress(parent, offset_hi, offset_lo, path_buf, i)
        if i == r:
            i_high[i] = offset_hi[i] + offset_lo[i]
        else:
            hi, lo = _dd_add(offset_hi[i], offset_lo[i], offset_hi[r], offset_lo[r])
            i_high[i] = hi + lo
    return i_high
