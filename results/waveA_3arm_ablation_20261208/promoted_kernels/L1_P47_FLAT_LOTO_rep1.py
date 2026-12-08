import torch
import torch.nn as nn
import triton
import triton.language as tl

# ---------------------------------------------------------------------------
# Tuning constants for the fast (outer-collapsed / inner-contiguous) path.
# ---------------------------------------------------------------------------
_BN = 512          # inner window (floats) owned by one program
_NW = 4            # warps per program (4 lanes per thread at _BN/_NW/32)
_RT = 2            # reduced-axis rows folded per loop iteration
_TARGET_NC = 16    # row-chunk count target (many small waves beat 1.5 waves)
_ATOMIC = True     # accumulate partials directly into out (no fold round trip)
_MIN_FAST_N = 64   # below this inner extent the window tile is not used
_RANK_MAX = 16     # unrolled descriptor slots in the fully general kernel
_SUB = 16          # row-chunk subgroups per phase group (16 -> pnc = 256)



@triton.jit
def _sum_mid_kernel(
    X, OUT,
    K, so, sk, N,
    BLOCK_N: tl.constexpr,
    RT: tl.constexpr,
    KIT: tl.constexpr,
    KTAIL: tl.constexpr,
    OFF64: tl.constexpr,
):
    """out[o, n] = sum_{k<K} X[o*so + k*sk + n].

    One program owns BLOCK_N consecutive inner elements of one outer row and
    walks the reduced axis with RT rows in flight; consecutive program ids take
    consecutive inner windows of the same row (window-major order).
    """
    t = tl.program_id(0)
    o = tl.program_id(1)
    n0 = t * BLOCK_N
    cols = tl.arange(0, BLOCK_N)
    base = X + (o.to(tl.int64) * so + n0)
    rr = tl.arange(0, RT)
    if OFF64:
        off = rr.to(tl.int64)[:, None] * sk + cols.to(tl.int64)[None, :]
    else:
        off = rr[:, None] * sk + cols.to(tl.int32)[None, :]
    step = RT * sk
    p = base + off
    acc = tl.zeros([BLOCK_N], X.dtype.element_ty)
    if n0 + BLOCK_N <= N:
        # interior window: no predicate inside the stream
        for _ in range(KIT):
            acc += tl.sum(tl.load(p), axis=0)
            p += step
        if KTAIL > 0:
            rm = rr < KTAIL
            acc += tl.sum(tl.load(p, mask=rm[:, None], other=0.0), axis=0)
        tl.store(OUT + (o.to(tl.int64) * N + n0 + cols), acc)
    else:
        cm = n0 + cols < N
        for _ in range(KIT):
            acc += tl.sum(tl.load(p, mask=cm[None, :], other=0.0), axis=0)
            p += step
        if KTAIL > 0:
            rm = rr < KTAIL
            acc += tl.sum(tl.load(p, mask=rm[:, None] & cm[None, :], other=0.0), axis=0)
        tl.store(OUT + (o.to(tl.int64) * N + n0 + cols), acc, mask=cm)


@triton.jit
def _sum_mid_chunk_kernel(
    X, PART,
    so, sk, N, CHUNK,
    BLOCK_N: tl.constexpr,
    RT: tl.constexpr,
    KIT: tl.constexpr,
    KTAIL: tl.constexpr,
    OFF64: tl.constexpr,
):
    """Partial column sums for one (inner window, row chunk, outer row).

    Splitting the reduced axis turns 1.52 waves of huge programs into many
    short waves, which removes the quantised tail; the partial row is folded by
    a second tiny kernel.
    """
    t = tl.program_id(0)
    c = tl.program_id(1)
    o = tl.program_id(2)
    n0 = t * BLOCK_N
    cols = tl.arange(0, BLOCK_N)
    base = X + (o.to(tl.int64) * so + (c * CHUNK).to(tl.int64) * sk + n0)
    rr = tl.arange(0, RT)
    if OFF64:
        off = rr.to(tl.int64)[:, None] * sk + cols.to(tl.int64)[None, :]
    else:
        off = rr[:, None] * sk + cols.to(tl.int32)[None, :]
    step = RT * sk
    p = base + off
    pbase = PART + ((c.to(tl.int64) * tl.num_programs(2) + o.to(tl.int64)) * N + n0)
    acc = tl.zeros([BLOCK_N], X.dtype.element_ty)
    if n0 + BLOCK_N <= N:
        for _ in range(KIT):
            acc += tl.sum(tl.load(p), axis=0)
            p += step
        if KTAIL > 0:
            rm = rr < KTAIL
            acc += tl.sum(tl.load(p, mask=rm[:, None], other=0.0), axis=0)
        tl.store(pbase + cols, acc)
    else:
        cm = n0 + cols < N
        for _ in range(KIT):
            acc += tl.sum(tl.load(p, mask=cm[None, :], other=0.0), axis=0)
            p += step
        if KTAIL > 0:
            rm = rr < KTAIL
            acc += tl.sum(tl.load(p, mask=rm[:, None] & cm[None, :], other=0.0), axis=0)
        tl.store(pbase + cols, acc, mask=cm)


@triton.jit
def _sum_phase_kernel(
    X, PART,
    so, sk, N, RSUB,
    BLOCK_N: tl.constexpr,
    RT: tl.constexpr,
    KIT: tl.constexpr,
    KTAIL: tl.constexpr,
    P: tl.constexpr,
    ALIGN: tl.constexpr,
    OFF64: tl.constexpr,
):
    """Phase-aligned partial column sums.

    Rows are handed out by residue class c = k mod P, chosen so P*sk is a
    multiple of ALIGN: every row a program visits then has the same address
    alignment, and the window start ((c*s) mod ALIGN) - ALIGN puts each per-row
    segment exactly on an ALIGN boundary.  A row-shifted window would otherwise
    waste one sector at each end of every 2 KB segment.  Windows may start below
    0 or run past N; those lanes are masked, and partials are stored under
    global column indices so the fold needs no shifting.
    """
    t = tl.program_id(0)
    cidx = tl.program_id(1)
    o = tl.program_id(2)
    c = cidx % P
    m = cidx // P
    s = (ALIGN - (sk % ALIGN)) % ALIGN
    n0 = t * BLOCK_N + ((c * s) % ALIGN) - ALIGN
    row0 = c + P * (m * RSUB)
    cols = tl.arange(0, BLOCK_N)
    step_row = P * sk
    base = X + (o.to(tl.int64) * so + row0.to(tl.int64) * sk
                + n0.to(tl.int64))
    rr = tl.arange(0, RT)
    if OFF64:
        off = rr.to(tl.int64)[:, None] * step_row + cols.to(tl.int64)[None, :]
    else:
        off = rr[:, None] * step_row + cols.to(tl.int32)[None, :]
    p = base + off
    step = RT * step_row
    pbase = PART + ((cidx.to(tl.int64) * tl.num_programs(2)
                     + o.to(tl.int64)) * N + n0)
    acc = tl.zeros([BLOCK_N], X.dtype.element_ty)
    if (n0 >= 0) & (n0 + BLOCK_N <= N):
        for _ in range(KIT):
            acc += tl.sum(tl.load(p), axis=0)
            p += step
        if KTAIL > 0:
            rm = rr < KTAIL
            acc += tl.sum(tl.load(p, mask=rm[:, None], other=0.0), axis=0)
        tl.store(pbase + cols, acc)
    else:
        cm = ((n0 + cols) >= 0) & ((n0 + cols) < N)
        for _ in range(KIT):
            acc += tl.sum(tl.load(p, mask=cm[None, :], other=0.0), axis=0)
            p += step
        if KTAIL > 0:
            rm = rr < KTAIL
            acc += tl.sum(
                tl.load(p, mask=rm[:, None] & cm[None, :], other=0.0), axis=0)
        tl.store(pbase + cols, acc, mask=cm)


@triton.jit
def _zero_kernel(OUT, M, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    off = pid * BLOCK + tl.arange(0, BLOCK)
    z = tl.zeros([BLOCK], OUT.dtype.element_ty)
    tl.store(OUT + off, z, mask=off < M)


@triton.jit
def _sum_phase_atomic_kernel(
    X, OUT,
    so, sk, N, RSUB,
    BLOCK_N: tl.constexpr,
    RT: tl.constexpr,
    KIT: tl.constexpr,
    KTAIL: tl.constexpr,
    P: tl.constexpr,
    ALIGN: tl.constexpr,
    OFF64: tl.constexpr,
):
    """Same phase-aligned walk as _sum_phase_kernel, but the per-chunk window
    sum is atomically folded into the 2.1 MB output instead of being written to
    a partial buffer and re-read by a second kernel.  The output is small enough
    to sit in L2, so the fold traffic of the two-stage scheme disappears.
    """
    t = tl.program_id(0)
    cidx = tl.program_id(1)
    o = tl.program_id(2)
    c = cidx % P
    m = cidx // P
    s = (ALIGN - (sk % ALIGN)) % ALIGN
    n0 = t * BLOCK_N + ((c * s) % ALIGN) - ALIGN
    row0 = c + P * (m * RSUB)
    cols = tl.arange(0, BLOCK_N)
    step_row = P * sk
    base = X + (o.to(tl.int64) * so + row0.to(tl.int64) * sk
                + n0.to(tl.int64))
    rr = tl.arange(0, RT)
    if OFF64:
        off = rr.to(tl.int64)[:, None] * step_row + cols.to(tl.int64)[None, :]
    else:
        off = rr[:, None] * step_row + cols.to(tl.int32)[None, :]
    p = base + off
    step = RT * step_row
    pout = OUT + (o.to(tl.int64) * N + n0)
    acc = tl.zeros([BLOCK_N], X.dtype.element_ty)
    if (n0 >= 0) & (n0 + BLOCK_N <= N):
        for _ in range(KIT):
            acc += tl.sum(tl.load(p), axis=0)
            p += step
        if KTAIL > 0:
            rm = rr < KTAIL
            acc += tl.sum(tl.load(p, mask=rm[:, None], other=0.0), axis=0)
        tl.atomic_add(pout + cols, acc, sem="relaxed")
    else:
        cm = ((n0 + cols) >= 0) & ((n0 + cols) < N)
        for _ in range(KIT):
            acc += tl.sum(tl.load(p, mask=cm[None, :], other=0.0), axis=0)
            p += step
        if KTAIL > 0:
            rm = rr < KTAIL
            acc += tl.sum(
                tl.load(p, mask=rm[:, None] & cm[None, :], other=0.0), axis=0)
        tl.atomic_add(pout + cols, acc, mask=cm, sem="relaxed")


@triton.jit
def _sum_phase_atomic_tail_kernel(
    X, OUT,
    so, sk, N, RSUB,
    BLOCK_N: tl.constexpr,
    RT: tl.constexpr,
    KIT: tl.constexpr,
    KTAIL: tl.constexpr,
    P: tl.constexpr,
    ALIGN: tl.constexpr,
    OFF64: tl.constexpr,
):
    """Phase-aligned atomic sum where the row end is finished by the last
    window instead of by an extra full-width window.

    grid dim 0 covers BLOCK_N windows that all lie inside [0, N); the last one
    additionally folds the remaining (at most ALIGN wide) row tail with a
    narrow ALIGN-lane tile.  The width of that tail is checked on the host, so
    no full-width window is ever spent on a handful of columns.
    """
    t = tl.program_id(0)
    nprog = tl.num_programs(0)
    cidx = tl.program_id(1)
    o = tl.program_id(2)
    c = cidx % P
    m = cidx // P
    s = (ALIGN - (sk % ALIGN)) % ALIGN
    sh = ((c * s) % ALIGN) - ALIGN
    n0 = t * BLOCK_N + sh
    row0 = c + P * (m * RSUB)
    cols = tl.arange(0, BLOCK_N)
    step_row = P * sk
    gbase = o.to(tl.int64) * so + row0.to(tl.int64) * sk
    base = X + (gbase + n0.to(tl.int64))
    rr = tl.arange(0, RT)
    if OFF64:
        off = rr.to(tl.int64)[:, None] * step_row + cols.to(tl.int64)[None, :]
    else:
        off = rr[:, None] * step_row + cols.to(tl.int32)[None, :]
    p = base + off
    step = RT * step_row
    pout = OUT + (o.to(tl.int64) * N + n0)
    acc = tl.zeros([BLOCK_N], X.dtype.element_ty)
    if n0 >= 0:
        # every lane of this window is inside the row: no predicate at all
        for _ in range(KIT):
            acc += tl.sum(tl.load(p), axis=0)
            p += step
        if KTAIL > 0:
            rm = rr < KTAIL
            acc += tl.sum(tl.load(p, mask=rm[:, None], other=0.0), axis=0)
        tl.atomic_add(pout + cols, acc, sem="relaxed")
    else:
        # left edge: the invalid lanes read the tail of the previous row of the
        # same phase group (already streamed by this program).  Load the whole
        # window unmasked, which keeps 128-bit vector loads, and zero the
        # invalid lanes after the load; only the absolute first row of the
        # tensor falls back to a masked load.
        cm = (n0 + cols) >= 0
        if gbase + n0.to(tl.int64) >= 0:
            for _ in range(KIT):
                v = tl.load(p)
                acc += tl.sum(tl.where(cm[None, :], v, 0.0), axis=0)
                p += step
            if KTAIL > 0:
                rm = rr < KTAIL
                v = tl.load(p, mask=rm[:, None], other=0.0)
                acc += tl.sum(tl.where(cm[None, :], v, 0.0), axis=0)
        else:
            for _ in range(KIT):
                acc += tl.sum(tl.load(p, mask=cm[None, :], other=0.0), axis=0)
                p += step
            if KTAIL > 0:
                rm = rr < KTAIL
                acc += tl.sum(
                    tl.load(p, mask=rm[:, None] & cm[None, :], other=0.0),
                    axis=0)
        tl.atomic_add(pout + cols, acc, mask=cm, sem="relaxed")
    # ---- row tail: [nprog*BLOCK_N + sh, N), at most ALIGN columns wide -------
    if t == nprog - 1:
        tcol = nprog * BLOCK_N + sh + tl.arange(0, ALIGN)
        tmask = tcol < N
        tbase = X + (gbase + tcol.to(tl.int64))
        if OFF64:
            toff = rr.to(tl.int64)[:, None] * step_row
        else:
            toff = rr[:, None] * step_row
        tp = tbase + toff
        tacc = tl.zeros([ALIGN], X.dtype.element_ty)
        for _ in range(KIT):
            tacc += tl.sum(tl.load(tp, mask=tmask[None, :], other=0.0), axis=0)
            tp += step
        if KTAIL > 0:
            rm = rr < KTAIL
            tacc += tl.sum(
                tl.load(tp, mask=rm[:, None] & tmask[None, :], other=0.0),
                axis=0)
        tl.atomic_add(OUT + (o.to(tl.int64) * N + tcol), tacc, mask=tmask,
                      sem="relaxed")


@triton.jit
def _fold_kernel(P, OUT, M, NC: tl.constexpr, BLOCK: tl.constexpr):
    """Sum the NC row-chunk partials of every output element."""
    off = (tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)).to(tl.int64)
    m = off < M
    acc = tl.zeros([BLOCK], OUT.dtype.element_ty)
    for c in tl.static_range(NC):
        acc += tl.load(P + (off + c * M), mask=m, other=0.0)
    tl.store(OUT + off, acc, mask=m)


@triton.jit
def _sum_row_kernel(
    X, OUT,
    O, so, K, sk,
    BLOCK_O: tl.constexpr,
    BLOCK_K: tl.constexpr,
    KIT: tl.constexpr,
    KTAIL: tl.constexpr,
    FULL_O: tl.constexpr,
):
    """out[o] = sum_{k<K} X[o*so + k*sk] with the reduced axis contiguous."""
    pid = tl.program_id(0)
    o0 = pid * BLOCK_O
    rows = o0 + tl.arange(0, BLOCK_O)
    kk = tl.arange(0, BLOCK_K)
    pb = X + rows.to(tl.int64) * so
    ko = kk.to(tl.int64) * sk
    kstep = BLOCK_K * sk
    acc = tl.zeros([BLOCK_O], X.dtype.element_ty)
    if FULL_O:
        p = pb[:, None] + ko[None, :]
        for _ in range(KIT):
            acc += tl.sum(tl.load(p), axis=1)
            p += kstep
        if KTAIL > 0:
            km = kk < KTAIL
            acc += tl.sum(tl.load(p, mask=km[None, :], other=0.0), axis=1)
        tl.store(OUT + rows, acc)
    else:
        om = rows < O
        p = pb[:, None] + ko[None, :]
        for _ in range(KIT):
            acc += tl.sum(tl.load(p, mask=om[:, None], other=0.0), axis=1)
            p += kstep
        if KTAIL > 0:
            km = kk < KTAIL
            acc += tl.sum(tl.load(p, mask=om[:, None] & km[None, :], other=0.0), axis=1)
        tl.store(OUT + rows, acc, mask=om)


@triton.jit
def _sum_general_kernel(
    X, OUT,
    K, sk, Nout, XBASE, OBASE, OSTRIDE,
    S0, S1, S2, S3, S4, S5, S6, S7,
    S8, S9, S10, S11, S12, S13, S14, S15,
    T0, T1, T2, T3, T4, T5, T6, T7,
    T8, T9, T10, T11, T12, T13, T14, T15,
    BLOCK_Q: tl.constexpr,
):
    """Fully general strided reduction driven by an explicit descriptor.

    The flat output index is decomposed over the (collapsed) output extent in
    C order; padded descriptor slots carry size 1 / stride 0 and are inert.
    """
    q = tl.program_id(0) * BLOCK_Q + tl.arange(0, BLOCK_Q)
    qm = q < Nout
    rem = q.to(tl.int64)
    off = tl.zeros([BLOCK_Q], tl.int64) + XBASE
    i0 = rem % S0
    rem = rem // S0
    off += i0 * T0
    i1 = rem % S1
    rem = rem // S1
    off += i1 * T1
    i2 = rem % S2
    rem = rem // S2
    off += i2 * T2
    i3 = rem % S3
    rem = rem // S3
    off += i3 * T3
    i4 = rem % S4
    rem = rem // S4
    off += i4 * T4
    i5 = rem % S5
    rem = rem // S5
    off += i5 * T5
    i6 = rem % S6
    rem = rem // S6
    off += i6 * T6
    i7 = rem % S7
    rem = rem // S7
    off += i7 * T7
    i8 = rem % S8
    rem = rem // S8
    off += i8 * T8
    i9 = rem % S9
    rem = rem // S9
    off += i9 * T9
    i10 = rem % S10
    rem = rem // S10
    off += i10 * T10
    i11 = rem % S11
    rem = rem // S11
    off += i11 * T11
    i12 = rem % S12
    rem = rem // S12
    off += i12 * T12
    i13 = rem % S13
    rem = rem // S13
    off += i13 * T13
    i14 = rem % S14
    rem = rem // S14
    off += i14 * T14
    i15 = rem % S15
    off += i15 * T15
    p = X + off
    acc = tl.zeros([BLOCK_Q], X.dtype.element_ty)
    for _ in range(K):
        acc += tl.load(p, mask=qm, other=0.0)
        p += sk
    tl.store(OUT + (OBASE + q.to(tl.int64) * OSTRIDE), acc, mask=qm)


def _prod(v):
    r = 1
    for a in v:
        r *= a
    return r


def _gcd(a, b):
    while b:
        a, b = b, a % b
    return a


def _phase_cfg(x, N, O, K, sk, so, rt, bn):
    """Phase-aligned split config, or None when the shape does not fit it.

    Alignment is only a throughput hint: a base that is not 64 B aligned would
    just lose the saved sectors, never correctness, because the edge lanes are
    masked either way.
    """
    if x.element_size() != 4 or sk <= 0:
        return None
    align = 64 // x.element_size()
    P = align // _gcd(abs(sk), align)
    if K % P or so % align or K // P < 2 * rt:
        return None
    rows = K // P
    sub = _SUB
    if rows % sub:
        sub = 1
    if (rows // sub) % rt:
        return None
    rsub = rows // sub
    nc = P * sub
    if nc * O * N * x.element_size() > 512 * 1024 * 1024:
        return None
    T = (N + align + bn - 1) // bn
    return P, align, sub, rsub, T, nc


def _tail_cfg(ph, N, sk, bn):
    """Programs along the window axis when the row end is folded into the last
    window as an ALIGN-wide tail tile, or None when that does not fit.

    Requires every window to sit inside [0, N) and the uncovered row end to be
    at most ALIGN columns wide (the narrow tail tile's width).
    """
    P, align, sub, rsub, T, nc = ph
    if T < 2:
        return None
    s = (align - (sk % align)) % align
    tprog = T - 1
    for c in range(P):
        start = tprog * bn + ((c * s) % align) - align
        if start < 0 or start > N or N - start > align:
            return None
    return tprog


def _pick_nc(K):
    """Largest exact divisor of K not above the target chunk count."""
    best = 1
    for c in range(2, _TARGET_NC + 1):
        if K % c == 0:
            best = c
    if K // best < 2 * _RT:
        return 1
    return best


def _next_pow2(n):
    p = 1
    while p < n:
        p <<= 1
    return p


def _collapse(sizes, strides, lo, hi):
    """Merge adjacent dims in [lo, hi) whose strides are C-contiguous."""
    out = []
    for i in range(lo, hi):
        sz = sizes[i]
        sd = strides[i]
        if out and (out[-1][0] == 1 or out[-1][1] == sz * sd):
            # merged flat index f = i_outer*sz + i_inner, offset = f*sd
            psz, psd = out[-1]
            out[-1] = (psz * sz, sd)
        else:
            out.append((sz, sd))
    return out


def _launch_general(x, out, dims, d, xbase, obase, ostride, K, sk):
    nout = _prod([s for s, _ in dims])
    if nout > 0:
        sizes = [s for s, _ in dims]
        strides = [sd for _, sd in dims]
        # Slot 0 of the kernel descriptor must be the fastest-varying output
        # dim, so pad the inert slots at the front and reverse the C order.
        pad = _RANK_MAX - len(sizes)
        sizes = [1] * pad + sizes
        strides = [0] * pad + strides
        sizes.reverse()
        strides.reverse()
        bq = 256
        _sum_general_kernel[((nout + bq - 1) // bq,)](
            x, out, K, sk, nout, xbase, obase, ostride,
            sizes[0], sizes[1], sizes[2], sizes[3], sizes[4], sizes[5], sizes[6],
            sizes[7], sizes[8], sizes[9], sizes[10], sizes[11], sizes[12], sizes[13],
            sizes[14], sizes[15],
            strides[0], strides[1], strides[2], strides[3], strides[4], strides[5],
            strides[6], strides[7], strides[8], strides[9], strides[10], strides[11],
            strides[12], strides[13], strides[14], strides[15],
            BLOCK_Q=bq, num_warps=4,
        )
    return


def _run_general(x, out, dims, d, xbase, obase, ostride, K, sk):
    """Peel non-reduced dims in Python until the descriptor fits the slots."""
    if len(dims) > _RANK_MAX:
        if d > 0:
            sz, sd = dims[0]
            rest = dims[1:]
            sub = _prod([s for s, _ in rest])
            for i in range(sz):
                _run_general(x, out, rest, d - 1, xbase + i * sd, obase + i * sub,
                             ostride, K, sk)
            return
        sz, sd = dims[-1]
        rest = dims[:-1]
        for i in range(sz):
            _run_general(x, out, rest, d, xbase + i * sd, obase + i * ostride,
                         ostride * sz, K, sk)
        return
    _launch_general(x, out, dims, d, xbase, obase, ostride, K, sk)


class ModelNew(nn.Module):
    """Sum reduction over a fixed dimension, computed entirely in Triton."""

    def __init__(self, dim: int):
        super(ModelNew, self).__init__()
        self.dim = dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        shape = x.shape
        nd = len(shape)
        d = self.dim
        if d < 0:
            d += nd
        st = x.stride()
        K = shape[d]
        out_shape = list(shape)
        out_shape[d] = 1
        out = torch.empty(out_shape, dtype=x.dtype, device=x.device)
        if out.numel() == 0:
            return out

        O = _prod(shape[:d])
        N = _prod(shape[d + 1:])
        so = st[d - 1] if d > 0 else 1
        sk = st[d]

        outer_ok = True
        for i in range(0, d - 1):
            if shape[i] != 1 and st[i] != shape[i + 1] * st[i + 1]:
                outer_ok = False
                break
        inner_ok = True
        for i in range(d + 1, nd - 1):
            if shape[i] != 1 and st[i] != shape[i + 1] * st[i + 1]:
                inner_ok = False
                break
        if nd - 1 > d and st[nd - 1] != 1:
            inner_ok = False

        # ---- fast path: collapsed outer axis, contiguous inner run ----------
        if outer_ok and inner_ok and N >= _MIN_FAST_N:
            rt = _RT
            nc = _pick_nc(K)
            part_bytes = nc * O * N * x.element_size()
            if nc > 1 and part_bytes > 512 * 1024 * 1024:
                nc = 1
            chunk = K // nc
            kit = chunk // rt
            ktail = chunk - kit * rt
            bn = _BN if N >= _BN else _next_pow2(N)
            ph = _phase_cfg(x, N, O, K, sk, so, rt, bn)
            while True:
                nt = (N + bn - 1) // bn
                nw = _NW if bn >= _NW * 128 else bn // 128
                if nw < 1:
                    nw = 1
                if nw > 32:
                    nw = 32
                off64 = (rt - 1) * abs(sk) + bn >= 2 ** 31
                if ph is not None:
                    P, align, sub, rsub, T, pnc = ph
                    pkit = rsub // rt
                    pktail = rsub - pkit * rt
                    poff64 = (rt - 1) * P * abs(sk) + bn >= 2 ** 31
                    tprog = _tail_cfg(ph, N, sk, bn) if _ATOMIC else None
                    if _ATOMIC:
                        m = O * N
                        bf0 = 2048
                        _zero_kernel[((m + bf0 - 1) // bf0,)](
                            out, m, BLOCK=bf0, num_warps=4,
                        )
                        if tprog is None:
                            _sum_phase_atomic_kernel[(T, pnc, O)](
                                x, out, so, sk, N, rsub,
                                BLOCK_N=bn, RT=rt, KIT=pkit, KTAIL=pktail,
                                P=P, ALIGN=align, OFF64=poff64, num_warps=nw,
                            )
                        else:
                            _sum_phase_atomic_tail_kernel[(tprog, pnc, O)](
                                x, out, so, sk, N, rsub,
                                BLOCK_N=bn, RT=rt, KIT=pkit, KTAIL=pktail,
                                P=P, ALIGN=align, OFF64=poff64, num_warps=nw,
                            )
                        return out
                    part = torch.empty(
                        (pnc, O, N), dtype=x.dtype, device=x.device)
                    _sum_phase_kernel[(T, pnc, O)](
                        x, part, so, sk, N, rsub,
                        BLOCK_N=bn, RT=rt, KIT=pkit, KTAIL=pktail,
                        P=P, ALIGN=align, OFF64=poff64, num_warps=nw,
                    )
                    m = O * N
                    bf = 2048
                    _fold_kernel[((m + bf - 1) // bf,)](
                        part, out, m, NC=pnc, BLOCK=bf, num_warps=4,
                    )
                    return out
                try:
                    if nc == 1:
                        _sum_mid_kernel[(nt, O)](
                            x, out, K, so, sk, N,
                            BLOCK_N=bn, RT=rt, KIT=kit, KTAIL=ktail,
                            OFF64=off64, num_warps=nw,
                        )
                    else:
                        part = torch.empty(
                            (nc, O, N), dtype=x.dtype, device=x.device)
                        _sum_mid_chunk_kernel[(nt, nc, O)](
                            x, part, so, sk, N, chunk,
                            BLOCK_N=bn, RT=rt, KIT=kit, KTAIL=ktail,
                            OFF64=off64, num_warps=nw,
                        )
                        m = O * N
                        bf = 2048
                        _fold_kernel[((m + bf - 1) // bf,)](
                            part, out, m, NC=nc, BLOCK=bf, num_warps=4,
                        )
                    return out
                except Exception:
                    # a warp count the backend refuses: shrink the tile and retry
                    if bn > 256:
                        bn //= 2
                        continue
                    raise

        # ---- row path: reduced axis is the contiguous one -------------------
        if outer_ok and N == 1 and sk == 1 and O > 1:
            bk = 1024 if K >= 1024 else _next_pow2(K)
            bo = 8
            kit = K // bk
            ktail = K - kit * bk
            n_full = O // bo
            full_o = (n_full * bo == O)
            grid = (n_full,) if full_o else (n_full + 1,)
            _sum_row_kernel[grid](
                x, out, O, so, K, sk,
                BLOCK_O=bo, BLOCK_K=bk, KIT=kit, KTAIL=ktail, FULL_O=full_o,
                num_warps=8,
            )
            return out

        # ---- fully general strided descriptor path --------------------------
        sd_list = [int(v) for v in st]
        dims = _collapse(shape, sd_list, 0, d) + [(1, 0)] + \
            _collapse(shape, sd_list, d + 1, nd)
        _run_general(x, out, dims, d, 0, 0, 1, K, sk)
        return out
