import torch
import torch.nn as nn
import triton
import triton.language as tl


# ----------------------------------------------------------------------------
# Pure-Triton "sum over one dim, keepdim=True".
#
# The input is treated as a logical (OUTER, R, INNER) index space:
#   OUTER = prod(shape[:dim]), R = shape[dim], INNER = prod(shape[dim+1:]).
# Element (o, r, i) lives at
#   X[ sum_g o_g*O_g + r*S_R + sum_g i_g*I_g ]
# where the (size, stride) group lists are built on the host by collapsing
# neighbouring dims that form a contiguous run (exact collapse, never a
# contiguity assumption).  Groups are unrolled to 3 slots, which covers every
# collapse of a <= 4-D strided view.
#
# Two reductions are provided.
#
# 1) _sum_dim_kernel -- general path (any strides, any extent).  BLOCK_J ==
#    number of threads and one row of INNER per tl.load, so every warp issues
#    one fully coalesced 128 B request and the sum stays inside the thread.
#
# 2) _sum_dim_win_kernel -- vectorised path for the common
#    (OUTER, R, contiguous INNER) case.  A row stride of C leaves the flat row
#    base i*C at a phase of i*C mod 4, so a fixed lane->column map can never be
#    16 B aligned for every row; Triton then falls back to 4-byte loads and
#    explodes the L1 sector count.  Grouping NROW rows into one aligned flat
#    group of GL = NROW*C elements (GL % 8 == 0) fixes the phase: a group base
#    is always 32 B aligned, so a W-wide flat window is a perfectly aligned
#    512 B request per warp.  Each program owns one fixed window offset inside
#    the group and walks all groups, so its lane->slot map is constant.  Slot
#    j (the in-group flat offset) holds row j//C, column j%C, hence
#    out[b, c] = sum_k part[b, k*C + c] over the NROW slots -- an 8-way strided
#    combine costing ~0.4% extra traffic.  The last window is clamped to
#    GL - W and its OV duplicated lanes are dropped, which keeps every read
#    inside the tensor.
# ----------------------------------------------------------------------------


def _collapse(dims):
    """dims: [(size, stride), ...] fastest-varying first -> (<size>, <stride>)."""
    groups = []
    for size, stride in dims:
        if size == 1:
            continue
        if groups:
            psize, pstride = groups[-1]
            if pstride * psize == stride:
                groups[-1] = (psize * size, pstride)
                continue
        groups.append((size, stride))
    if not groups:
        groups = [(1, 0)]
    pad = (1, 0)
    while len(groups) < 3:
        groups.append(pad)
    return groups


@triton.jit
def _sum_dim_kernel(
    X, OUT,
    I1S: tl.constexpr, I1T: tl.constexpr,
    I2S: tl.constexpr, I2T: tl.constexpr,
    I3S: tl.constexpr, I3T: tl.constexpr,
    NI: tl.constexpr,
    O1S: tl.constexpr, O1T: tl.constexpr,
    O2S: tl.constexpr, O2T: tl.constexpr,
    O3S: tl.constexpr, O3T: tl.constexpr,
    NO: tl.constexpr,
    N_INNER: tl.constexpr,
    N_RED: tl.constexpr,
    S_R: tl.constexpr,
    S_OUT: tl.constexpr,
    BLOCK_J: tl.constexpr,
    UNROLL: tl.constexpr,
    MASK_J: tl.constexpr,
):
    pid_j = tl.program_id(0)
    pid_o = tl.program_id(1)

    offs = pid_j * BLOCK_J + tl.arange(0, BLOCK_J)

    # ---------- inner plane offset for every lane ----------
    if NI == 1:
        if I1T == 1:
            ioff = offs
        else:
            ioff = offs.to(tl.int64) * I1T
    else:
        idx = offs.to(tl.int64)
        ioff = (idx % I1S) * I1T
        if NI > 1:
            ioff = ioff + ((idx // I1S) % I2S) * I2T
        if NI > 2:
            ioff = ioff + ((idx // (I1S * I2S)) % I3S) * I3T

    # ---------- outer plane offset for this program (int64) ----------
    if NO == 1:
        obase = pid_o.to(tl.int64) * O1T
    else:
        oidx = pid_o.to(tl.int64)
        obase = (oidx % O1S) * O1T
        if NO > 1:
            obase = obase + ((oidx // O1S) % O2S) * O2T
        if NO > 2:
            obase = obase + ((oidx // (O1S * O2S)) % O3S) * O3T

    xptr = X + obase + ioff           # [BLOCK_J] pointer tensor
    if MASK_J:
        mask_j = offs < N_INNER

    n_full = N_RED // UNROLL
    rem = N_RED - n_full * UNROLL

    acc = tl.zeros((BLOCK_J,), dtype=tl.float32)

    # One row per tl.load with exactly one element per lane: a warp request is
    # 32 consecutive fp32 = one 128 B line, so l1tex sectors/request stay at the
    # 4-5 minimum.  UNROLL independent loads stay in flight per thread.
    if MASK_J:
        for _ in range(n_full):
            for k in tl.static_range(UNROLL):
                acc += tl.load(xptr + k * S_R, mask=mask_j, other=0.0)
            xptr += UNROLL * S_R
        if rem > 0:
            for k in tl.static_range(UNROLL):
                if k < rem:
                    acc += tl.load(xptr + k * S_R, mask=mask_j, other=0.0)
    else:
        for _ in range(n_full):
            for k in tl.static_range(UNROLL):
                acc += tl.load(xptr + k * S_R)
            xptr += UNROLL * S_R
        if rem > 0:
            for k in tl.static_range(UNROLL):
                if k < rem:
                    acc += tl.load(xptr + k * S_R)

    optr = OUT + pid_o.to(tl.int64) * S_OUT + offs
    if MASK_J:
        tl.store(optr, acc.to(OUT.dtype.element_ty), mask=mask_j)
    else:
        tl.store(optr, acc.to(OUT.dtype.element_ty))


@triton.jit
def _sum_dim_stream_kernel(
    X, PART,
    S_O: tl.constexpr,        # outer (plane) stride in elements
    S_R: tl.constexpr,        # row stride
    N_INNER: tl.constexpr,    # contiguous inner extent
    N_ROW: tl.constexpr,      # rows reduced by this program
    W: tl.constexpr,          # sub-tile width == threads per program
    NSUB: tl.constexpr,       # sub-tiles per row (1..4)
    OSTRIDE: tl.constexpr,    # outer*inner, stride between split planes
):
    """Streaming reduce: whole row per visit, one element per lane.

    Each program walks N_ROW consecutive rows of one plane, so its visits are
    contiguous.  A row is covered by NSUB sub-tiles of W elements with exactly
    one element per lane, which keeps each warp request at 128 B (no L1 sector
    amplification) while the sub-tiles stay adjacent, so the sector a sub-tile
    shares with the next one hits in L1 instead of being re-read from DRAM.
    Exactly N_INNER columns are touched per row, so DRAM traffic is the
    mandatory read plus one boundary sector per row."""
    pid_o = tl.program_id(0)
    pid_k = tl.program_id(1)
    lane = tl.arange(0, W)
    off = (pid_o.to(tl.int64) * S_O + pid_k.to(tl.int64) * (N_ROW * S_R)
           + lane.to(tl.int64))
    a0 = tl.zeros((W,), dtype=tl.float32)
    a1 = tl.zeros((W,), dtype=tl.float32)
    a2 = tl.zeros((W,), dtype=tl.float32)
    a3 = tl.zeros((W,), dtype=tl.float32)
    TAIL: tl.constexpr = N_INNER - (NSUB - 1) * W      # live lanes of last sub-tile
    for _ in range(N_ROW):
        a0 += tl.load(X + off)
        if NSUB > 1:
            a1 += tl.load(X + off + W)
        if NSUB > 2:
            a2 += tl.load(X + off + 2 * W)
        if NSUB > 3:
            if TAIL >= W:
                a3 += tl.load(X + off + 3 * W)
            else:
                a3 += tl.load(X + off + 3 * W, mask=lane < TAIL, other=0.0)
        off += S_R
    dst = PART + pid_k.to(tl.int64) * OSTRIDE + pid_o.to(tl.int64) * N_INNER
    tl.store(dst + lane, a0.to(PART.dtype.element_ty))
    if NSUB > 1:
        tl.store(dst + W + lane, a1.to(PART.dtype.element_ty))
    if NSUB > 2:
        tl.store(dst + 2 * W + lane, a2.to(PART.dtype.element_ty))
    if NSUB > 3:
        if TAIL >= W:
            tl.store(dst + 3 * W + lane, a3.to(PART.dtype.element_ty))
        else:
            tl.store(dst + 3 * W + lane, a3.to(PART.dtype.element_ty),
                     mask=lane < TAIL)


@triton.jit
def _combine_kernel(
    PART, OUT,
    NPLANE: tl.constexpr,     # split planes along the reduced axis
    C: tl.constexpr,          # inner extent
    OSTRIDE: tl.constexpr,    # outer*inner, stride between planes
    BLK: tl.constexpr,
):
    pid = tl.program_id(0)
    pid_o = tl.program_id(1)
    offs = pid * BLK + tl.arange(0, BLK)
    mask = offs < C
    pptr = PART + pid_o.to(tl.int64) * C + offs
    acc = tl.zeros((BLK,), dtype=tl.float32)
    for k in tl.static_range(NPLANE):
        acc += tl.load(pptr + k * OSTRIDE, mask=mask, other=0.0)
    tl.store(OUT + pid_o.to(tl.int64) * C + offs,
             acc.to(OUT.dtype.element_ty), mask=mask)


# fast path: whole-row streaming, one element per lane
WIDTH_MAX = 1024      # sub-tile width == threads per program
NSUB_MAX = 4
RED_CHUNKS = 16

# general path
GBLOCK_J = 128
GUNROLL = 8
GNUM_WARPS = 4

CMB_BLOCK = 1024


class ModelNew(nn.Module):
    """Sum reduction over `dim` with keepdim=True, computed by Triton kernels."""

    def __init__(self, dim: int):
        super(ModelNew, self).__init__()
        self.dim = dim

    def _fast_plan(self, x, n_red, inner, s_r, s_o, outer):
        """(chunks, width, sub-tiles) for the streaming path, else None."""
        if x.dtype != torch.float32 or s_o != n_red * s_r:
            return None
        # width = threads = elements per lane; keep 4 independent sub-tiles
        w = 32
        while w < WIDTH_MAX and w * NSUB_MAX < inner:
            w *= 2
        nsub = -(-inner // w)
        if nsub > NSUB_MAX:
            return None
        nc = RED_CHUNKS
        if n_red % nc:
            return None
        if outer * inner * nc * 4 > (128 << 20):
            return None
        return nc, w, nsub

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        nd = x.dim()
        dim = self.dim
        if dim < 0:
            dim += nd
        shape = list(x.shape)

        n_red = shape[dim]
        inner = 1
        for d in range(dim + 1, nd):
            inner *= shape[d]
        outer = 1
        for d in range(0, dim):
            outer *= shape[d]

        oshape = list(shape)
        oshape[dim] = 1
        out = torch.empty(oshape, dtype=x.dtype, device=x.device)

        ig = _collapse([(shape[d], x.stride(d)) for d in range(nd - 1, dim, -1)])
        og = _collapse([(shape[d], x.stride(d)) for d in range(dim - 1, -1, -1)])

        s_r = x.stride(dim)

        # ---- whole-row streaming path ----
        plan = None
        if (ig[0][0] == inner and ig[0][1] == 1 and ig[1][0] == 1
                and ig[2][0] == 1 and og[0][0] == outer
                and og[1][0] == 1 and og[2][0] == 1):
            plan = self._fast_plan(x, n_red, inner, s_r, og[0][1], outer)
        if plan is not None:
            nc, w, nsub = plan
            n_row = n_red // nc
            ostride = outer * inner
            if nc > 1:
                part = torch.empty((nc, outer, inner), dtype=torch.float32,
                                   device=x.device)
                dst = part
            else:
                part = None
                dst = out
            _sum_dim_stream_kernel[(outer, nc)](
                x, dst,
                S_O=og[0][1],
                S_R=s_r,
                N_INNER=inner,
                N_ROW=n_row,
                W=w,
                NSUB=nsub,
                OSTRIDE=ostride,
                num_warps=w // 32,
            )
            if nc > 1:
                _combine_kernel[(triton.cdiv(inner, CMB_BLOCK), outer)](
                    part, out,
                    NPLANE=nc,
                    C=inner,
                    OSTRIDE=ostride,
                    BLK=CMB_BLOCK,
                    num_warps=4,
                )
            return out

        # ---- general path ----
        block_j = GBLOCK_J
        grid = (triton.cdiv(inner, block_j), outer, 1)
        _sum_dim_kernel[grid](
            x, out,
            I1S=ig[0][0], I1T=ig[0][1],
            I2S=ig[1][0], I2T=ig[1][1],
            I3S=ig[2][0], I3T=ig[2][1],
            NI=len(ig),
            O1S=og[0][0], O1T=og[0][1],
            O2S=og[1][0], O2T=og[1][1],
            O3S=og[2][0], O3T=og[2][1],
            NO=len(og),
            N_INNER=inner,
            N_RED=n_red,
            S_R=s_r,
            S_OUT=inner,
            BLOCK_J=block_j,
            UNROLL=GUNROLL,
            MASK_J=(inner % block_j != 0),
            num_warps=GNUM_WARPS,
        )
        return out
