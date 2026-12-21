"""Optional integer union-find kernels for the hybrid eTFCE-GRF sweep.

Imported lazily by ``ptfce_exact(uf_backend="numba"|"auto")``. No GRF,
interpolation, threshold-grid or Q-function arithmetic is compiled here.
No fastmath or parallel reduction: each accumulator receives the original
Python-computed log-p weight, in the original descending-threshold order.
"""

from __future__ import annotations

from numba import njit


@njit(cache=True)
def _find(parent, a):
    root = a
    while parent[root] != root:
        root = parent[root]
    while parent[a] != root:
        previous = parent[a]
        parent[a] = root
        a = previous
    return root


@njit(cache=True)
def _union(parent, uf_rank, uf_size, a, b):
    ra, rb = _find(parent, a), _find(parent, b)
    if ra == rb:
        return
    if uf_rank[ra] < uf_rank[rb]:
        parent[ra] = rb
        uf_size[rb] += uf_size[ra]
    elif uf_rank[ra] > uf_rank[rb]:
        parent[rb] = ra
        uf_size[ra] += uf_size[rb]
    else:
        parent[rb] = ra
        uf_size[ra] += uf_size[rb]
        uf_rank[ra] += 1


@njit(cache=True)
def activate(
    sorted_vals, sorted_flat, flat_to_rank, parent, uf_rank,
    uf_size, active, offsets_3d, cursor, h, sx, sy, sz,
):
    """Activate new voxels, using the unchanged six-neighbour/union order."""
    n = len(sorted_vals)
    while cursor < n and sorted_vals[cursor] >= h:
        i = cursor
        active[i] = True
        fi = sorted_flat[i]
        xi = fi // (sy * sz)
        yi = (fi % (sy * sz)) // sz
        zi = fi % sz
        for d in range(6):
            nx = xi + offsets_3d[d, 0]
            ny = yi + offsets_3d[d, 1]
            nz = zi + offsets_3d[d, 2]
            if 0 <= nx < sx and 0 <= ny < sy and 0 <= nz < sz:
                nf = nx * sy * sz + ny * sz + nz
                ni = flat_to_rank[nf]
                if ni >= 0 and active[ni]:
                    _union(parent, uf_rank, uf_size, i, ni)
        cursor += 1
    return cursor


@njit(cache=True)
def collect_sizes(parent, uf_size, cursor, seen, unique):
    """Return a scratch view of distinct component sizes, resetting flags.

    A byte flag array avoids per-voxel Python set/dict operations and sorting.
    Order differs from Python's set order, but values and cache keys do not.
    """
    n_unique = 0
    for i in range(cursor):
        r = _find(parent, i)
        c = uf_size[r]
        if not seen[c]:
            seen[c] = True
            unique[n_unique] = c
            n_unique += 1
    for k in range(n_unique):
        seen[unique[k]] = False
    return unique[:n_unique]


@njit(cache=True)
def accumulate(parent, uf_size, cursor, logp_by_size, accumulator):
    """Add exactly one precomputed scalar weight to each active voxel."""
    for i in range(cursor):
        r = _find(parent, i)
        c = uf_size[r]
        accumulator[i] += logp_by_size[c]


# ── Compensated double-double Lazy-Offset Merge-Tree UF kernels ───────────────


@njit(cache=True)
def _dd_add(a_hi, a_lo, b_hi, b_lo):
    """Error-free double-double addition via Knuth TwoSum (IEEE-754, fastmath=False)."""
    s = a_hi + b_hi
    v = s - a_hi
    e = (a_hi - (s - v)) + (b_hi - v)
    t = (e + a_lo) + b_lo
    hi = s + t
    lo = t - (hi - s)
    return hi, lo


@njit(cache=True)
def _find_compress(parent, offset_hi, offset_lo, path_buf, a):
    """Find root of *a* with iterative two-pass path compression and offset propagation."""
    p = parent[a]
    if p == a:
        return a
    gp = parent[p]
    if gp == p:
        return p

    depth = 0
    cur = a
    while parent[cur] != cur:
        path_buf[depth] = cur
        depth += 1
        cur = parent[cur]
    root = cur

    for t in range(depth - 2, -1, -1):
        v = path_buf[t]
        pv = path_buf[t + 1]
        nhi, nlo = _dd_add(offset_hi[v], offset_lo[v], offset_hi[pv], offset_lo[pv])
        offset_hi[v] = nhi
        offset_lo[v] = nlo
        parent[v] = root
    return root


@njit(cache=True)
def _union_lazy(
    parent,
    uf_rank,
    uf_size,
    offset_hi,
    offset_lo,
    active_roots,
    root_pos,
    n_roots,
    path_buf,
    a,
    b,
):
    """Union components of *a* and *b* by rank, preserving the lazy-offset invariant."""
    ra = _find_compress(parent, offset_hi, offset_lo, path_buf, a)
    rb = _find_compress(parent, offset_hi, offset_lo, path_buf, b)
    if ra == rb:
        return n_roots

    if uf_rank[ra] < uf_rank[rb]:
        child = ra
        new_root = rb
    elif uf_rank[ra] > uf_rank[rb]:
        child = rb
        new_root = ra
    else:
        child = rb
        new_root = ra
        uf_rank[new_root] += 1

    parent[child] = new_root
    uf_size[new_root] += uf_size[child]
    nhi, nlo = _dd_add(
        offset_hi[child], offset_lo[child], -offset_hi[new_root], -offset_lo[new_root]
    )
    offset_hi[child] = nhi
    offset_lo[child] = nlo

    pos = root_pos[child]
    n_roots -= 1
    last = active_roots[n_roots]
    active_roots[pos] = last
    root_pos[last] = pos
    root_pos[child] = -1
    return n_roots


@njit(cache=True)
def activate_lazy(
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
    offsets_3d,
    cursor,
    h,
    sx,
    sy,
    sz,
):
    """Activate all high-threshold voxels with Z >= h using 6-connectivity."""
    n = len(sorted_vals)
    syz = sy * sz
    while cursor < n and sorted_vals[cursor] >= h:
        i = cursor
        active[i] = True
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
                    n_roots = _union_lazy(
                        parent,
                        uf_rank,
                        uf_size,
                        offset_hi,
                        offset_lo,
                        active_roots,
                        root_pos,
                        n_roots,
                        path_buf,
                        i,
                        ni,
                    )
        cursor += 1
    return cursor, n_roots


@njit(cache=True)
def collect_root_sizes(active_roots, n_roots, uf_size, seen, unique):
    """Collect distinct cluster sizes across the K_j currently active roots in O(K_j)."""
    n_unique = 0
    for k in range(n_roots):
        r = active_roots[k]
        c = uf_size[r]
        if not seen[c]:
            seen[c] = True
            unique[n_unique] = c
            n_unique += 1
    for k in range(n_unique):
        seen[unique[k]] = False
    return unique[:n_unique]


@njit(cache=True)
def accumulate_roots(active_roots, n_roots, uf_size, logp_by_size, offset_hi, offset_lo):
    """Add per-component weight to each active root's compensated lazy offset in O(K_j)."""
    for k in range(n_roots):
        r = active_roots[k]
        w = logp_by_size[uf_size[r]]
        hi = offset_hi[r]
        s = hi + w
        v = s - hi
        e = (hi - (s - v)) + (w - v)
        t = e + offset_lo[r]
        nhi = s + t
        offset_hi[r] = nhi
        offset_lo[r] = t - (nhi - s)


@njit(cache=True)
def resolve_offsets(parent, offset_hi, offset_lo, path_buf, n_hi, low_sum_all, accumulator_hi):
    """Single O(N_hi) final pass resolving each voxel's accumulated log-p weight."""
    for i in range(n_hi):
        r = _find_compress(parent, offset_hi, offset_lo, path_buf, i)
        if i == r:
            hi, lo = offset_hi[i], offset_lo[i]
        else:
            hi, lo = _dd_add(offset_hi[i], offset_lo[i], offset_hi[r], offset_lo[r])
        tot_hi, _ = _dd_add(hi, lo, low_sum_all, 0.0)
        accumulator_hi[i] = tot_hi
