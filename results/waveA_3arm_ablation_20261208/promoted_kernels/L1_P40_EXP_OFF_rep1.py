import torch
import torch.nn as nn
import triton
import triton.language as tl

# ---------------------------------------------------------------------------
# LayerNorm over a very wide normalized block (N = prod(normalized_shape)).
#
# Two pure-Triton kernels:
#   1) _ln_partial_kernel : grid (rows, chunks) - partial sum / sum-of-squares
#      of one chunk of one row.  A (rows x chunks) grid instead of one CTA per
#      row is what recovers memory bandwidth when N is huge.
#   2) _ln_norm_kernel    : grid (rows, chunks) - folds that row's chunk
#      partials into mean/rstd (cheap, L2-resident) and writes
#      y = (x - mean) * rstd * w + b.
#
# Memory addressing never assumes contiguity and never calls contiguous().
# A row's element i lives at  row_off(r) + inner_off(i)  with 64-bit offsets:
#   * inner_off is `i * step` whenever the normalized block is internally
#     strided (the common case, including sliced/transposed outer dims) and
#     falls back to a merged-dimension ladder otherwise,
#   * row_off is either `r * step` or the same ladder over the leading dims.
# Ladder coefficients live in tiny int64 device tables filled once per launch
# by _fill_ladder_kernel, so the steady-state launch keeps a scalar argument
# list and the contiguous case lowers to offset == flat index.
# All reductions, mean/variance and the affine transform run in Triton.
# ---------------------------------------------------------------------------

_MAXG = 8  # ladder groups handled by one _fill_ladder_kernel launch


def _merge_ladder(shape, strides):
    """Merge dims into a minimal (divisor, size, stride) ladder."""
    pairs = [(int(s), int(t)) for s, t in zip(shape, strides) if int(s) != 1]
    if not pairs:
        pairs = [(1, 0)]
    merged = []
    for sz, st in reversed(pairs):  # innermost first
        if merged:
            msz, mst = merged[-1]
            if st == msz * mst:  # adjacent and contiguous -> merge
                merged[-1] = (msz * sz, mst)
                continue
        merged.append((sz, st))
    merged.reverse()  # outermost first
    sizes = tuple(p[0] for p in merged)
    strs = tuple(p[1] for p in merged)
    divs = []
    d = 1
    for sz, _ in reversed(merged):
        divs.append(d)
        d *= sz
    divs.reverse()
    return divs, sizes, strs


def _inner_step(shape, strides):
    """Return t if flat inner index i maps to offset t*i, else None."""
    if len(shape) == 0:
        return 1
    t = int(strides[-1])
    acc = 1
    for s, st in zip(reversed(shape), reversed(strides)):
        if int(s) != 1 and int(st) != acc * t:
            return None
        acc *= int(s)
    return t


def _is_contig(shape, strides):
    acc = 1
    for s, st in zip(reversed(shape), reversed(strides)):
        if int(s) != 1 and int(st) != acc:
            return False
        acc *= int(s)
    return True


@triton.jit
def _ladder_off(idx, tbl, G):
    off = idx.to(tl.int64) * 0
    for t in tl.range(0, G):
        d = tl.load(tbl + 3 * t)
        s = tl.load(tbl + 3 * t + 1)
        st = tl.load(tbl + 3 * t + 2)
        off += ((idx // d) % s) * st
    return off


@triton.jit
def _st3(p, a, b, c):
    tl.store(p + 0, a)
    tl.store(p + 1, b)
    tl.store(p + 2, c)


@triton.jit
def _fill_ladder_kernel(tbl_ptr, START,
                        a0, b0, c0, a1, b1, c1, a2, b2, c2, a3, b3, c3,
                        a4, b4, c4, a5, b5, c5, a6, b6, c6, a7, b7, c7):
    p = tbl_ptr + START * 3
    _st3(p, a0, b0, c0)
    _st3(p + 3, a1, b1, c1)
    _st3(p + 6, a2, b2, c2)
    _st3(p + 9, a3, b3, c3)
    _st3(p + 12, a4, b4, c4)
    _st3(p + 15, a5, b5, c5)
    _st3(p + 18, a6, b6, c6)
    _st3(p + 21, a7, b7, c7)


@triton.jit
def _ln_partial_kernel(x_ptr, psum_ptr, psq_ptr,
                       N, C, BASE, ROW_STEP, ISTEP, row_tbl, in_tbl, G_ROW, G_IN,
                       ROW_MODE: tl.constexpr, IN_MODE: tl.constexpr,
                       BLOCK: tl.constexpr, ITERS: tl.constexpr):
    r = tl.program_id(0)
    c = tl.program_id(1)
    if ROW_MODE == 0:
        row_off = r.to(tl.int64) * ROW_STEP
    else:
        row_off = _ladder_off(r, row_tbl, G_ROW)
    row_off = row_off + BASE
    c_base = c.to(tl.int64) * (BLOCK * ITERS)
    offs = tl.arange(0, BLOCK).to(tl.int64)
    acc = tl.zeros([BLOCK], tl.float32)
    accq = tl.zeros([BLOCK], tl.float32)
    for it in tl.static_range(ITERS):
        i = c_base + (it * BLOCK + offs)
        m = i < N
        if IN_MODE == 0:
            off = row_off + i * ISTEP
        else:
            off = row_off + _ladder_off(i, in_tbl, G_IN)
        x = tl.load(x_ptr + off, mask=m, other=0.0)
        xf = x.to(tl.float32)
        acc += xf
        accq += xf * xf
    s = tl.sum(acc, axis=0)
    q = tl.sum(accq, axis=0)
    o = r.to(tl.int64) * C + c
    tl.store(psum_ptr + o, s)
    tl.store(psq_ptr + o, q)


@triton.jit
def _ln_norm_kernel(x_ptr, w_ptr, b_ptr, y_ptr, psum_ptr, psq_ptr,
                    N, C, EPS, BASE, ROW_STEP, ISTEP, row_tbl, in_tbl, G_ROW, G_IN,
                    w_tbl, G_W, out_tbl, G_OUT,
                    ROW_MODE: tl.constexpr, IN_MODE: tl.constexpr,
                    W_MODE: tl.constexpr, OUT_MODE: tl.constexpr,
                    HAS_AFFINE: tl.constexpr,
                    BLOCK: tl.constexpr, ITERS: tl.constexpr, BLOCK_C: tl.constexpr):
    r = tl.program_id(0)
    c = tl.program_id(1)
    # fold this row's chunk partials into mean / rstd (tiny, L2-resident)
    base = r.to(tl.int64) * C
    cidx = tl.arange(0, BLOCK_C)
    acc = tl.zeros([BLOCK_C], tl.float32)
    accq = tl.zeros([BLOCK_C], tl.float32)
    for start in tl.range(0, C, BLOCK_C):
        idx = start + cidx
        mc = idx < C
        acc += tl.load(psum_ptr + base + idx, mask=mc, other=0.0)
        accq += tl.load(psq_ptr + base + idx, mask=mc, other=0.0)
    inv = 1.0 / N.to(tl.float32)
    mean = tl.sum(acc, axis=0) * inv
    var = tl.sum(accq, axis=0) * inv - mean * mean
    rstd = 1.0 / tl.sqrt(tl.maximum(var, 0.0) + EPS)

    if ROW_MODE == 0:
        row_off = r.to(tl.int64) * ROW_STEP
    else:
        row_off = _ladder_off(r, row_tbl, G_ROW)
    row_off = row_off + BASE
    c_base = c.to(tl.int64) * (BLOCK * ITERS)
    offs = tl.arange(0, BLOCK).to(tl.int64)
    for it in tl.static_range(ITERS):
        i = c_base + (it * BLOCK + offs)
        m = i < N
        if IN_MODE == 0:
            off = row_off + i * ISTEP
        else:
            off = row_off + _ladder_off(i, in_tbl, G_IN)
        x = tl.load(x_ptr + off, mask=m, other=0.0).to(tl.float32)
        y = (x - mean) * rstd
        if HAS_AFFINE:
            if W_MODE == 0:
                woff = i
            else:
                woff = _ladder_off(i, w_tbl, G_W)
            w = tl.load(w_ptr + woff, mask=m, other=0.0).to(tl.float32)
            b = tl.load(b_ptr + woff, mask=m, other=0.0).to(tl.float32)
            y = y * w + b
        if OUT_MODE == 0:
            ooff = r.to(tl.int64) * N + i
        elif OUT_MODE == 1:
            ooff = off
        else:
            ooff = _ladder_off(r.to(tl.int64) * N + i, out_tbl, G_OUT)
        tl.store(y_ptr + ooff, y, mask=m)


# ---------------------------------------------------------------------------
# Fully-contiguous, evenly-divisible fast path.
#
# Eligibility: x, y, weight and bias are all contiguous row-major with the
# same total element count as the normalized block, numel fits in int32 and the
# normalized length splits exactly into per_row_n * block_n * iters_n tiles.
# Everything else falls back to the general ladder kernels above.
#
# _ln_norm_fast folds the row's chunk partials (C values), forms mean/rstd and
# then streams x/w/b tiles through a grouped prefetch: G tiles of x are loaded
# back-to-back before their stores are issued, which keeps G independent DRAM
# requests in flight per warp instead of one.
# ---------------------------------------------------------------------------


@triton.jit
def _ln_norm_fast(x_ptr, w_ptr, b_ptr, y_ptr, psum_ptr, psq_ptr,
                  N, C, EPS,
                  BLOCK: tl.constexpr, ITERS: tl.constexpr,
                  BLOCK_C: tl.constexpr, ALIGN: tl.constexpr):
    r = tl.program_id(0)
    c = tl.program_id(1)
    base = r * C
    cidx = tl.arange(0, BLOCK_C)
    acc = tl.zeros([BLOCK_C], tl.float32)
    accq = tl.zeros([BLOCK_C], tl.float32)
    for start in tl.range(0, C, BLOCK_C):
        idx = start + cidx
        mc = idx < C
        acc += tl.load(psum_ptr + base + idx, mask=mc, other=0.0)
        accq += tl.load(psq_ptr + base + idx, mask=mc, other=0.0)
    inv = 1.0 / N.to(tl.float32)
    mean = tl.sum(acc, axis=0) * inv
    var = tl.sum(accq, axis=0) * inv - mean * mean
    rstd = 1.0 / tl.sqrt(tl.maximum(var, 0.0) + EPS)

    # inner (row-relative) tile index: weight/bias are indexed by it alone
    io = c * (BLOCK * ITERS) + tl.arange(0, BLOCK)
    if ALIGN > 1:
        # chunk base is a multiple of BLOCK and of ALIGN, so the tile is one
        # contiguous, aligned run of BLOCK elements
        io = tl.max_contiguous(tl.multiple_of(io, ALIGN), BLOCK)
    rb = r * N
    for it in tl.static_range(ITERS):
        j = io + it * BLOCK
        p = rb + j
        if ALIGN > 1:
            p = tl.max_contiguous(tl.multiple_of(p, ALIGN), BLOCK)
        xv = tl.load(x_ptr + p).to(tl.float32)
        wv = tl.load(w_ptr + j).to(tl.float32)
        bv = tl.load(b_ptr + j).to(tl.float32)
        tl.store(y_ptr + p, (xv - mean) * rstd * wv + bv)


@triton.jit
def _ln_stats_kernel(psum_ptr, psq_ptr, mean_ptr, rstd_ptr, N, C, EPS,
                     BLOCK_C: tl.constexpr):
    """One CTA per row: fold the C chunk partials into mean / rstd."""
    r = tl.program_id(0)
    base = r * C
    cidx = tl.arange(0, BLOCK_C)
    acc = tl.zeros([BLOCK_C], tl.float32)
    accq = tl.zeros([BLOCK_C], tl.float32)
    for start in tl.range(0, C, BLOCK_C):
        idx = start + cidx
        mc = idx < C
        acc += tl.load(psum_ptr + base + idx, mask=mc, other=0.0)
        accq += tl.load(psq_ptr + base + idx, mask=mc, other=0.0)
    inv = 1.0 / N.to(tl.float32)
    m = tl.sum(acc, axis=0) * inv
    v = tl.sum(accq, axis=0) * inv - m * m
    tl.store(mean_ptr + r, m)
    tl.store(rstd_ptr + r, 1.0 / tl.sqrt(tl.maximum(v, 0.0) + EPS))


@triton.jit
def _ln_norm_chunk(x_ptr, w_ptr, b_ptr, y_ptr, mean_ptr, rstd_ptr,
                   N, ROWS, NC, BLOCK: tl.constexpr, ALIGN: tl.constexpr,
                   REV: tl.constexpr, CS: tl.constexpr,
                   GRP: tl.constexpr):
    """Chunk-major normalize pass.

    One CTA owns one BLOCK-wide slice of the normalized dimension and walks every
    row.  The weight/bias tile is loaded once into registers and reused for all
    rows, so the affine parameters cost one DRAM read and one load instruction
    per element instead of one per row, and the L2 re-read amplification of the
    row-major schedule disappears.
    """
    c = tl.program_id(0)
    if REV:
        c = (NC - 1) - c
    o = c * BLOCK + tl.arange(0, BLOCK)
    if ALIGN > 1:
        o = tl.max_contiguous(tl.multiple_of(o, ALIGN), BLOCK)
    wv = tl.load(w_ptr + o).to(tl.float32)
    bv = tl.load(b_ptr + o).to(tl.float32)
    # x and y may alias as far as the compiler knows, so a plain loop cannot
    # hoist the next row's reads above this row's store.  Carry two rows of x
    # explicitly so the next reads are issued before the store retires.
    last = tl.maximum(ROWS - 1, 0)
    if GRP == 1:
        x0 = tl.load(x_ptr + o)
        x1 = tl.load(x_ptr + tl.minimum(1, last) * N + o)
        for rr in tl.range(0, ROWS):
            p = rr * N + o
            if ALIGN > 1:
                p = tl.max_contiguous(tl.multiple_of(p, ALIGN), BLOCK)
            m = tl.load(mean_ptr + rr)
            s = tl.load(rstd_ptr + rr)
            if CS:
                tl.store(y_ptr + p, (x0 - m) * s * wv + bv,
                         cache_modifier=".cs")
            else:
                tl.store(y_ptr + p, (x0 - m) * s * wv + bv)
            x0 = x1
            x1 = tl.load(x_ptr + tl.minimum(rr + 2, last) * N + o)
    else:
        # Batched schedule: GRP rows of x are read back to back before any of
        # their stores are issued, then the GRP stores go out together.  Longer
        # same-direction DRAM bursts than the per-row read/store interleave.
        for r0 in tl.range(0, ROWS, 4):
            i1 = tl.minimum(r0 + 1, last)
            i2 = tl.minimum(r0 + 2, last)
            i3 = tl.minimum(r0 + 3, last)
            a0 = tl.load(x_ptr + r0 * N + o)
            a1 = tl.load(x_ptr + i1 * N + o)
            a2 = tl.load(x_ptr + i2 * N + o)
            a3 = tl.load(x_ptr + i3 * N + o)
            m0 = tl.load(mean_ptr + r0)
            s0 = tl.load(rstd_ptr + r0)
            m1 = tl.load(mean_ptr + i1)
            s1 = tl.load(rstd_ptr + i1)
            m2 = tl.load(mean_ptr + i2)
            s2 = tl.load(rstd_ptr + i2)
            m3 = tl.load(mean_ptr + i3)
            s3 = tl.load(rstd_ptr + i3)
            p0 = r0 * N + o
            p1 = i1 * N + o
            p2 = i2 * N + o
            p3 = i3 * N + o
            if ALIGN > 1:
                p0 = tl.max_contiguous(tl.multiple_of(p0, ALIGN), BLOCK)
                p1 = tl.max_contiguous(tl.multiple_of(p1, ALIGN), BLOCK)
                p2 = tl.max_contiguous(tl.multiple_of(p2, ALIGN), BLOCK)
                p3 = tl.max_contiguous(tl.multiple_of(p3, ALIGN), BLOCK)
            if CS:
                tl.store(y_ptr + p0, (a0 - m0) * s0 * wv + bv,
                         cache_modifier=".cs")
                tl.store(y_ptr + p1, (a1 - m1) * s1 * wv + bv,
                         cache_modifier=".cs")
                tl.store(y_ptr + p2, (a2 - m2) * s2 * wv + bv,
                         cache_modifier=".cs")
                tl.store(y_ptr + p3, (a3 - m3) * s3 * wv + bv,
                         cache_modifier=".cs")
            else:
                tl.store(y_ptr + p0, (a0 - m0) * s0 * wv + bv)
                tl.store(y_ptr + p1, (a1 - m1) * s1 * wv + bv)
                tl.store(y_ptr + p2, (a2 - m2) * s2 * wv + bv)
                tl.store(y_ptr + p3, (a3 - m3) * s3 * wv + bv)


_BLOCK = 2048
_TARGET_CTAS = 2048


# --- fast-path normalize-pass plan (tunable) ------------------------------
_N_BLOCK = 2048
_N_WARPS = 8
_N_G = 4
_N_ITERS = 16
_N_REV = False
_N_CS = False

# --- chunk-major normalize pass (tunable) ---------------------------------
_C_BLOCK = 2048
_C_WARPS = 8
_C_MAX_ROWS = 64
_C_REV = False
_C_CS = 0
_C_GRP = 4


def _plan_norm(n):
    """Exact tiling of one row: per_row * block * iters == n, else None."""
    block = _N_BLOCK
    if n % block != 0:
        return None
    tiles = n // block
    iters = min(_N_ITERS, tiles)
    while iters > 1 and tiles % iters != 0:
        iters //= 2
    per_row = tiles // iters
    if per_row > 65535:
        return None
    g = min(_N_G, iters)
    while iters % g != 0:
        g //= 2
    return block, iters, per_row, g


def _plan(n, rows):
    block = _BLOCK
    if n < block:
        block = max(16, triton.next_power_of_2(n))
    per_row = max(1, min(triton.cdiv(n, block), triton.cdiv(_TARGET_CTAS, rows)))
    iters = max(1, triton.cdiv(triton.cdiv(n, per_row), block))
    chunk = iters * block
    nchunks = triton.cdiv(n, chunk)
    if block >= 1024:
        warps = 8
    elif block >= 256:
        warps = 4
    else:
        warps = 2
    return block, iters, chunk, nchunks, warps, (n % chunk) != 0


class Model(nn.Module):
    """
    Simple model that performs Layer Normalization.
    """

    def __init__(self, normalized_shape: tuple):
        """
        Initializes the LayerNorm layer.

        Args:
            normalized_shape (tuple): Shape of the input tensor to be normalized.
        """
        super(Model, self).__init__()
        self.ln = nn.LayerNorm(normalized_shape=normalized_shape)
        if isinstance(normalized_shape, int):
            normalized_shape = (normalized_shape,)
        self._nshape = tuple(int(s) for s in normalized_shape)
        n = 1
        for s in self._nshape:
            n *= s
        self._n = n

    # -- layout helpers ----------------------------------------------------
    def _fill(self, groups, device):
        """int64 ladder table on `device` from (div, size, stride) groups."""
        g = list(groups)
        while len(g) % _MAXG != 0:
            g.append((1, 1, 0))  # harmless padding term
        n = len(g)
        tbl = torch.empty((n * 3,), device=device, dtype=torch.int64)
        for start in range(0, n, _MAXG):
            vals = []
            for k in range(_MAXG):
                d, s, t = g[start + k]
                vals.extend((int(d), int(s), int(t)))
            _fill_ladder_kernel[(1,)](tbl, start, *vals, num_warps=1)
        return tbl, n

    def _layout(self, x, y, w, n):
        """Addressing plan from the current shapes / strides."""
        shape = tuple(int(s) for s in x.shape)
        strides = tuple(int(t) for t in x.stride())
        k = len(self._nshape)
        rank = len(shape)
        device = x.device

        # fully contiguous fast path: row r starts at r*n, inner index i at i
        if (_is_contig(shape, strides)
                and _is_contig(tuple(int(s) for s in y.shape),
                               tuple(int(t) for t in y.stride()))
                and (w is None or _is_contig(tuple(int(s) for s in w.shape),
                                             tuple(int(t) for t in w.stride())))):
            return (0, n, x, 0, 0, 1, x, 0, 0, x, 0, 0, x, 0)

        outer_shape = shape[:rank - k]
        outer_strides = strides[:rank - k]
        inner_shape = shape[rank - k:]
        inner_strides = strides[rank - k:]

        # row base offset
        rows = 1
        for s in outer_shape:
            rows *= s
        if rows <= 1:
            row_mode, row_step, row_tbl, g_row = 0, 0, x, 0
        else:
            rdivs, rsizes, rstrs = _merge_ladder(outer_shape, outer_strides)
            if len(rdivs) == 1:
                row_mode, row_step, row_tbl, g_row = 0, rstrs[0], x, 0
            else:
                row_tbl, g_row = self._fill(zip(rdivs, rsizes, rstrs), device)
                row_mode, row_step = 1, 0

        # inner (normalized block) offset
        step = _inner_step(inner_shape, inner_strides)
        if step is not None:
            in_mode, istep, in_tbl, g_in = 0, step, x, 0
        else:
            idivs, isizes, istrs = _merge_ladder(inner_shape, inner_strides)
            in_tbl, g_in = self._fill(zip(idivs, isizes, istrs), device)
            in_mode, istep = 1, 0

        # weight offset (logical inner index -> weight storage)
        if w is None:
            w_mode, w_tbl, g_w = 0, x, 0
        else:
            wshape = tuple(int(s) for s in w.shape)
            wstrides = tuple(int(t) for t in w.stride())
            if _is_contig(wshape, wstrides):
                w_mode, w_tbl, g_w = 0, x, 0
            else:
                wdivs, wsizes, wstrs = _merge_ladder(wshape, wstrides)
                w_tbl, g_w = self._fill(zip(wdivs, wsizes, wstrs), device)
                w_mode = 1

        # output offset
        yshape = tuple(int(s) for s in y.shape)
        ystrides = tuple(int(t) for t in y.stride())
        if (shape, strides) == (yshape, ystrides):
            out_mode, out_tbl, g_out = 1, x, 0
        elif _is_contig(yshape, ystrides):
            out_mode, out_tbl, g_out = 0, x, 0
        else:
            odivs, osizes, ostrs = _merge_ladder(yshape, ystrides)
            out_tbl, g_out = self._fill(zip(odivs, osizes, ostrs), device)
            out_mode = 2

        return (row_mode, row_step, row_tbl, g_row, in_mode, istep, in_tbl,
                g_in, w_mode, w_tbl, g_w, out_mode, out_tbl, g_out)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Applies Layer Normalization to the input tensor.
        """
        n = self._n
        numel = x.numel()
        y = torch.empty_like(x)
        if numel == 0:
            return y
        rows = numel // n
        if rows == 0:
            return y

        w = self.ln.weight
        b = self.ln.bias
        has_affine = (w is not None) and (b is not None)

        (row_mode, row_step, row_tbl, g_row, in_mode, istep, in_tbl, g_in,
         w_mode, w_tbl, g_w, out_mode, out_tbl, g_out) = self._layout(
            x, y, w if has_affine else None, n)
        block, iters, chunk, nchunks, warps, need_mask = _plan(n, rows)
        i64 = numel > 0x7FFFFFFF

        device = x.device
        psum = torch.empty((rows * nchunks,), device=device, dtype=torch.float32)
        psq = torch.empty((rows * nchunks,), device=device, dtype=torch.float32)

        common = dict(N=n, C=nchunks, BASE=0, ROW_STEP=row_step,
                      ISTEP=istep, row_tbl=row_tbl, in_tbl=in_tbl,
                      G_ROW=g_row, G_IN=g_in,
                      ROW_MODE=row_mode, IN_MODE=in_mode)

        # ---- evenly divisible contiguous fast path -----------------------
        nplan = None
        if (not need_mask) and has_affine and (in_mode == 0) and \
                (row_mode == 0) and (out_mode <= 1) and (w_mode == 0) and \
                (istep == 1) and (row_step == n) and (not i64):
            nplan = _plan_norm(n)

        if nplan is not None:
            align = 16 if n % 16 == 0 else (4 if n % 4 == 0 else 1)
            _ln_partial_kernel[(rows, nchunks)](
                x, psum, psq, **common,
                BLOCK=block, ITERS=iters, num_warps=warps)
            if _C_MAX_ROWS > 0 and rows <= _C_MAX_ROWS and \
                    n % _C_BLOCK == 0:
                mean_t = torch.empty((rows,), device=device,
                                     dtype=torch.float32)
                rstd_t = torch.empty((rows,), device=device,
                                     dtype=torch.float32)
                _ln_stats_kernel[(rows,)](
                    psum, psq, mean_t, rstd_t, N=n, C=nchunks,
                    EPS=float(self.ln.eps),
                    BLOCK_C=triton.next_power_of_2(min(nchunks, 1024)),
                    num_warps=4)
                _ln_norm_chunk[(n // _C_BLOCK,)](
                    x, w, b, y, mean_t, rstd_t, N=n, ROWS=rows,
                    NC=n // _C_BLOCK, BLOCK=_C_BLOCK, ALIGN=align,
                    REV=_C_REV, CS=_C_CS, GRP=_C_GRP,
                    num_warps=_C_WARPS)
                return y
            nb, ni, npr, ng = nplan
            _ln_norm_fast[(rows, npr)](
                x, w, b, y, psum, psq, N=n, C=nchunks, EPS=float(self.ln.eps),
                BLOCK=nb, ITERS=ni,
                BLOCK_C=triton.next_power_of_2(min(nchunks, 1024)),
                ALIGN=align,
                num_warps=_N_WARPS)
            return y

        _ln_partial_kernel[(rows, nchunks)](
            x, psum, psq, **common,
            BLOCK=block, ITERS=iters, num_warps=warps)
        _ln_norm_kernel[(rows, nchunks)](
            x, w if has_affine else x, b if has_affine else x, y, psum, psq,
            EPS=float(self.ln.eps), **common,
            w_tbl=w_tbl, G_W=g_w, out_tbl=out_tbl, G_OUT=g_out,
            W_MODE=w_mode, OUT_MODE=out_mode,
            HAS_AFFINE=has_affine,
            BLOCK=block, ITERS=iters,
            BLOCK_C=triton.next_power_of_2(min(nchunks, 1024)),
            num_warps=warps)
        return y


ModelNew = Model
