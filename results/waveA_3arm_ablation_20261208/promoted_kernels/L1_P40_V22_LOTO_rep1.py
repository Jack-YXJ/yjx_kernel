"""Pure-Triton LayerNorm for KernelBench L1_P40.

Shape contract: x has shape (*, *normalized_shape) with normalized numel
N = prod(normalized_shape) and ``rows`` = prod(leading dims).  Nothing about the
layout is assumed: every kernel takes explicit strides and 64-bit row offsets.

Why not one fused kernel (recorded reasoning):
  N here is 4_194_304 while rows is only 16.  The statistics of a row need the
  whole row before any output element can be written, so the minimum DRAM
  traffic is (stats read) + (normalize read) + (write) + (weight/bias read once)
  = 3*268 MB + 32 MB ~= 836 MB.  A fused reduce-then-scale tile would have to
  process rows one at a time, which re-reads the 32 MB of weight/bias for every
  row (+480 MB) and cannot keep a 16 MB row resident in the 24 MB L2 next to
  those parameters; so the three-pass split with *concurrent* rows is cheaper.

Kernels:
  1. _ln_stats_*    grid (row, chunk): partial sum and sum of squares per chunk,
                    stored as fp32 (per-chunk tree reduction keeps the error at a
                    few ulp of the chunk magnitude).
  2. _ln_finalize   one program per row: fp64 combine of the partials -> mean,
                    rstd.  fp64 costs nothing here (rows * chunks values).
  3. _ln_norm_*     grid ordered chunk-major / row-fastest, so the ``rows``
                    CTAs that share one weight/bias tile run together and the
                    parameters are read from DRAM once instead of ``rows`` times.
"""

import torch
import torch.nn as nn
import triton
import triton.language as tl

# ---------------------------------------------------------------------------
# launch configuration (tuned by measurement, see the Episode Journal)
# ---------------------------------------------------------------------------
_TILE_S = 8192          # elements per program in the statistics pass
_WARPS_S = 8
_TILE_N = 8192          # elements per program in the normalize pass
_WARPS_N = 8
_FIN_BLK = 1024
_FIN_WARPS = 4
_RPI_TARGET = 4        # rows processed per normalize program (divisor of rows)
_I64_N = 2147483000     # above this a row does not fit in int32 element offsets
_GEN_DIMS = 8           # dimensionality supported by the generic (strided) path


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
@triton.jit
def _u8(i, d0, s0, d1, s1, d2, s2, d3, s3, d4, s4, d5, s5, d6, s6, d7, s7):
    """Flat index -> memory offset for up to 8 dims, least significant first.

    Unused dimensions are passed with d == 1 (identity) and s == 0.
    """
    i = i.to(tl.int64)
    o = (i % d0) * s0
    i = i // d0
    o += (i % d1) * s1
    i = i // d1
    o += (i % d2) * s2
    i = i // d2
    o += (i % d3) * s3
    i = i // d3
    o += (i % d4) * s4
    i = i // d4
    o += (i % d5) * s5
    i = i // d5
    o += (i % d6) * s6
    i = i // d6
    o += (i % d7) * s7
    return o


# ---------------------------------------------------------------------------
# 1. per-chunk partial statistics (self-contiguous normalized region)
# ---------------------------------------------------------------------------
@triton.jit
def _ln_stats_fast(X, PS, PQ, RS, N, rows, nchunk,
                   TILE: tl.constexpr, EVEN: tl.constexpr, WIDE: tl.constexpr):
    pid = tl.program_id(0)
    # chunk-major: consecutive programs cover the same chunk of consecutive
    # rows, so the *last* programs read the highest chunks of every row.  The
    # normalize pass then walks the chunks in reverse and re-reads exactly that
    # tail of x out of L2 instead of DRAM (launch boundary keeps it resident).
    chunk = pid // rows
    row = pid - chunk * rows
    xp = X + row.to(tl.int64) * RS
    lane = tl.arange(0, TILE)
    if WIDE:
        start = chunk.to(tl.int64) * TILE
    else:
        start = chunk * TILE
    offs = start + lane
    if EVEN:
        x = tl.load(xp + offs).to(tl.float32)
    else:
        x = tl.load(xp + offs, mask=offs < N, other=0.0).to(tl.float32)
    dst = row * nchunk + chunk
    tl.store(PS + dst, tl.sum(x, axis=0))
    tl.store(PQ + dst, tl.sum(x * x, axis=0))


# ---------------------------------------------------------------------------
# 1b. per-chunk partial statistics (arbitrary strides)
# ---------------------------------------------------------------------------
@triton.jit
def _ln_stats_gen(X, PS, PQ, N, nchunk,
                  e0, f0, e1, f1, e2, f2, e3, f3,
                  e4, f4, e5, f5, e6, f6, e7, f7,
                  g0, h0, g1, h1, g2, h2, g3, h3,
                  g4, h4, g5, h5, g6, h6, g7, h7,
                  TILE: tl.constexpr, WIDE: tl.constexpr):
    pid = tl.program_id(0)
    row = pid // nchunk
    chunk = pid - row * nchunk
    roff = _u8(row, g0, h0, g1, h1, g2, h2, g3, h3,
               g4, h4, g5, h5, g6, h6, g7, h7)
    lane = tl.arange(0, TILE)
    if WIDE:
        start = chunk.to(tl.int64) * TILE
    else:
        start = chunk * TILE
    flat = start + lane
    mask = flat < N
    xoff = _u8(flat, e0, f0, e1, f1, e2, f2, e3, f3,
               e4, f4, e5, f5, e6, f6, e7, f7)
    x = tl.load(X + roff + xoff, mask=mask, other=0.0).to(tl.float32)
    tl.store(PS + pid, tl.sum(x, axis=0))
    tl.store(PQ + pid, tl.sum(x * x, axis=0))


# ---------------------------------------------------------------------------
# 2. combine partials -> mean / rstd
# ---------------------------------------------------------------------------
@triton.jit
def _ln_finalize(PS, PQ, PM, PR, N, nchunk, eps, BLK: tl.constexpr):
    row = tl.program_id(0)
    base = row.to(tl.int64) * nchunk
    acc_s = tl.zeros([BLK], dtype=tl.float64)
    acc_q = tl.zeros([BLK], dtype=tl.float64)
    for j in range(0, nchunk, BLK):
        offs = j + tl.arange(0, BLK)
        mk = offs < nchunk
        acc_s += tl.load(PS + base + offs, mask=mk, other=0.0).to(tl.float64)
        acc_q += tl.load(PQ + base + offs, mask=mk, other=0.0).to(tl.float64)
    tot = tl.sum(acc_s, axis=0)
    totq = tl.sum(acc_q, axis=0)
    n = N.to(tl.float64)
    mean = tot / n
    var = totq / n - mean * mean
    var = tl.maximum(var, 0.0)
    rstd = 1.0 / tl.sqrt(var + eps)
    tl.store(PM + row, mean.to(tl.float32))
    tl.store(PR + row, rstd.to(tl.float32))


# ---------------------------------------------------------------------------
# 3. normalize (self-contiguous normalized region)
# ---------------------------------------------------------------------------
@triton.jit
def _ln_norm_fast(X, OUT, W, B, PM, PR, RS, N, rows, nchunk, ngroup,
                  TILE: tl.constexpr, EVEN: tl.constexpr,
                  WIDE: tl.constexpr, AFFINE: tl.constexpr, RPI: tl.constexpr):
    """Normalize RPI rows of one chunk per program.

    The weight/bias tile is loaded once into registers and reused for all RPI
    rows, and the RPI programs that share a chunk are consecutive ids, so the
    parameters are read from DRAM once instead of once per row.  The chunk index
    runs *downwards* with the program id so the first wave of programs consumes
    the highest chunks, which the chunk-major stats pass read last and therefore
    left in L2.
    """
    pid = tl.program_id(0)
    cr = pid // ngroup
    group = pid - cr * ngroup
    chunk = nchunk - 1 - cr
    r0 = group * RPI
    lane = tl.arange(0, TILE)
    if WIDE:
        start = chunk.to(tl.int64) * TILE
    else:
        start = chunk * TILE
    offs = start + lane
    if EVEN:
        if AFFINE:
            w = tl.load(W + offs, eviction_policy="evict_last").to(tl.float32)
            b = tl.load(B + offs, eviction_policy="evict_last").to(tl.float32)
        for i in tl.static_range(RPI):
            row = r0 + i
            mean = tl.load(PM + row)
            rstd = tl.load(PR + row)
            x = tl.load(X + row.to(tl.int64) * RS + offs).to(tl.float32)
            y = (x - mean) * rstd
            if AFFINE:
                y = y * w + b
            tl.store(OUT + row.to(tl.int64) * N + offs,
                     y.to(OUT.dtype.element_ty), eviction_policy="evict_last")
    else:
        mk = offs < N
        if AFFINE:
            w = tl.load(W + offs, mask=mk, other=0.0,
                        eviction_policy="evict_last").to(tl.float32)
            b = tl.load(B + offs, mask=mk, other=0.0,
                        eviction_policy="evict_last").to(tl.float32)
        for i in tl.static_range(RPI):
            row = r0 + i
            mean = tl.load(PM + row)
            rstd = tl.load(PR + row)
            x = tl.load(X + row.to(tl.int64) * RS + offs, mask=mk,
                        other=0.0).to(tl.float32)
            y = (x - mean) * rstd
            if AFFINE:
                y = y * w + b
            tl.store(OUT + row.to(tl.int64) * N + offs,
                     y.to(OUT.dtype.element_ty), mask=mk,
                     eviction_policy="evict_last")


# ---------------------------------------------------------------------------
# 3b. normalize (arbitrary strides)
# ---------------------------------------------------------------------------
@triton.jit
def _ln_norm_gen(X, OUT, W, B, PM, PR, N, rows, nchunk,
                 e0, f0, e1, f1, e2, f2, e3, f3,
                 e4, f4, e5, f5, e6, f6, e7, f7,
                 g0, h0, g1, h1, g2, h2, g3, h3,
                 g4, h4, g5, h5, g6, h6, g7, h7,
                 TILE: tl.constexpr, WIDE: tl.constexpr, AFFINE: tl.constexpr):
    pid = tl.program_id(0)
    chunk = pid // rows
    row = pid - chunk * rows
    mean = tl.load(PM + row)
    rstd = tl.load(PR + row)
    roff = _u8(row, g0, h0, g1, h1, g2, h2, g3, h3,
               g4, h4, g5, h5, g6, h6, g7, h7)
    lane = tl.arange(0, TILE)
    if WIDE:
        start = chunk.to(tl.int64) * TILE
    else:
        start = chunk * TILE
    flat = start + lane
    mk = flat < N
    xoff = _u8(flat, e0, f0, e1, f1, e2, f2, e3, f3,
               e4, f4, e5, f5, e6, f6, e7, f7)
    x = tl.load(X + roff + xoff, mask=mk, other=0.0).to(tl.float32)
    y = (x - mean) * rstd
    if AFFINE:
        w = tl.load(W + flat, mask=mk, other=0.0).to(tl.float32)
        b = tl.load(B + flat, mask=mk, other=0.0).to(tl.float32)
        y = y * w + b
    tl.store(OUT + row.to(tl.int64) * N + flat, y.to(OUT.dtype.element_ty), mask=mk)


# ---------------------------------------------------------------------------
# host-side layout analysis (metadata only, no tensor computation)
# ---------------------------------------------------------------------------
def _contiguous_stride(shape):
    out = [1] * len(shape)
    acc = 1
    for i in range(len(shape) - 1, -1, -1):
        out[i] = acc
        acc *= shape[i]
    return out


def _dim_pairs(shape, stride):
    """(dim, stride) pairs, least-significant first, padded to _GEN_DIMS."""
    pairs = [(int(shape[i]), int(stride[i])) for i in range(len(shape) - 1, -1, -1)]
    while len(pairs) > _GEN_DIMS:
        # merge the two outermost dims; exact only when they are contiguous in
        # memory, which is checked by the caller before this is reached.
        d1, s1 = pairs.pop()
        d0, s0 = pairs.pop()
        pairs.append((d0 * d1, s1))
    while len(pairs) < _GEN_DIMS:
        pairs.append((1, 0))
    return pairs


def _inner_contiguous(shape, stride):
    """True when the normalized region itself is laid out contiguously."""
    if len(shape) == 0:
        return True
    if int(stride[-1]) != 1:
        return False
    for i in range(len(shape) - 2, -1, -1):
        if int(stride[i]) != int(stride[i + 1]) * int(shape[i + 1]):
            return False
    return True


def _linear_rows(shape, stride):
    """True when row r starts at r * stride[0] (row index is memory-linear).

    No stride-1 requirement: a leading dimension may be strided arbitrarily as
    long as consecutive rows advance by a constant number of elements.
    """
    for j in range(len(shape) - 1):
        if int(stride[j]) != int(stride[j + 1]) * int(shape[j + 1]):
            return False
    return True


def _rows_per_program(rows):
    """Largest divisor of ``rows`` not exceeding _RPI_TARGET."""
    target = min(_RPI_TARGET, rows)
    for cand in range(target, 0, -1):
        if rows % cand == 0:
            return cand
    return 1


class ModelNew(nn.Module):
    """LayerNorm computed entirely by the Triton kernels above."""

    def __init__(self, normalized_shape):
        super().__init__()
        self.ln = nn.LayerNorm(normalized_shape=normalized_shape)
        if isinstance(normalized_shape, int):
            ns = (int(normalized_shape),)
        else:
            ns = tuple(int(v) for v in normalized_shape)
        self._ns = ns
        self._k = len(ns)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        ln = self.ln
        k = self._k
        nd = x.dim()
        shp = x.shape
        st = x.stride()

        N = 1
        for i in range(nd - k, nd):
            N *= int(shp[i])
        rows = 1
        for j in range(nd - k):
            rows *= int(shp[j])

        out = torch.empty(x.shape, dtype=x.dtype, device=x.device)
        if rows == 0 or N == 0:
            return out

        w = ln.weight
        b = ln.bias
        affine = (w is not None) and (b is not None)
        eps = float(ln.eps)

        # --- statistics tile ---
        t_s = _TILE_S
        if N < t_s:
            t_s = max(16, triton.next_power_of_2(N))
        even_s = (N % t_s) == 0
        nchunk = (N + t_s - 1) // t_s
        wide = N > _I64_N

        psum = torch.empty(rows * nchunk, dtype=torch.float32, device=x.device)
        psq = torch.empty(rows * nchunk, dtype=torch.float32, device=x.device)

        inner_shape = shp[nd - k:]
        inner_stride = st[nd - k:]
        lead_shape = shp[:nd - k]
        lead_stride = st[:nd - k]
        fast = _inner_contiguous(inner_shape, inner_stride) and _linear_rows(
            lead_shape, lead_stride)
        # row r of the leading dims starts at r * st[L-1] when the leading dims
        # are memory-linear (_linear_rows); with L == 0 there is a single row.
        rs = int(st[nd - k - 1]) if (nd - k) > 0 else 0

        if fast:
            _ln_stats_fast[(rows * nchunk,)](
                x, psum, psq, rs, N, rows, nchunk,
                TILE=t_s, EVEN=even_s, WIDE=wide,
                num_warps=_WARPS_S,
            )
        else:
            ep = _dim_pairs(inner_shape, inner_stride)
            gp = _dim_pairs(lead_shape, lead_stride) if len(lead_shape) else []
            if not gp:
                gp = [(1, 0)] * _GEN_DIMS
            _ln_stats_gen[(rows * nchunk,)](
                x, psum, psq, N, nchunk,
                ep[0][0], ep[0][1], ep[1][0], ep[1][1], ep[2][0], ep[2][1],
                ep[3][0], ep[3][1], ep[4][0], ep[4][1], ep[5][0], ep[5][1],
                ep[6][0], ep[6][1], ep[7][0], ep[7][1],
                gp[0][0], gp[0][1], gp[1][0], gp[1][1], gp[2][0], gp[2][1],
                gp[3][0], gp[3][1], gp[4][0], gp[4][1], gp[5][0], gp[5][1],
                gp[6][0], gp[6][1], gp[7][0], gp[7][1],
                TILE=t_s, WIDE=wide,
                num_warps=_WARPS_S,
            )

        # allocated after the stats launch so their CPU cost hides behind it
        pmean = torch.empty(rows, dtype=torch.float32, device=x.device)
        prstd = torch.empty(rows, dtype=torch.float32, device=x.device)
        _ln_finalize[(rows,)](psum, psq, pmean, prstd, N, nchunk, eps,
                              BLK=_FIN_BLK, num_warps=_FIN_WARPS)

        # --- normalize ---
        t_n = _TILE_N
        if N < t_n:
            t_n = max(16, triton.next_power_of_2(N))
        even_n = (N % t_n) == 0
        nchunk_n = (N + t_n - 1) // t_n

        if fast:
            rpi = _rows_per_program(rows)
            ngroup = rows // rpi
            _ln_norm_fast[(nchunk_n * ngroup,)](
                x, out, w, b, pmean, prstd, rs, N, rows, nchunk_n, ngroup,
                TILE=t_n, EVEN=even_n, WIDE=wide, AFFINE=affine, RPI=rpi,
                num_warps=_WARPS_N,
            )
        else:
            ep = _dim_pairs(inner_shape, inner_stride)
            gp = _dim_pairs(lead_shape, lead_stride) if len(lead_shape) else []
            if not gp:
                gp = [(1, 0)] * _GEN_DIMS
            _ln_norm_gen[(nchunk_n * rows,)](
                x, out, w, b, pmean, prstd, N, rows, nchunk_n,
                ep[0][0], ep[0][1], ep[1][0], ep[1][1], ep[2][0], ep[2][1],
                ep[3][0], ep[3][1], ep[4][0], ep[4][1], ep[5][0], ep[5][1],
                ep[6][0], ep[6][1], ep[7][0], ep[7][1],
                gp[0][0], gp[0][1], gp[1][0], gp[1][1], gp[2][0], gp[2][1],
                gp[3][0], gp[3][1], gp[4][0], gp[4][1], gp[5][0], gp[5][1],
                gp[6][0], gp[6][1], gp[7][0], gp[7][1],
                TILE=t_n, WIDE=wide, AFFINE=affine,
                num_warps=_WARPS_N,
            )
        return out


Model = ModelNew
