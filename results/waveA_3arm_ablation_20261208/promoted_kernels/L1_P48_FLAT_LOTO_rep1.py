"""Pure-Triton mean reduction over one dimension (KernelBench L1_P48).

The operator is a middle-dimension mean: for the fixed workload
x = (128, 4096, 4095) fp32 contiguous and dim = 1, it reads 8.588 GB and
writes 2.1 MB, so the only thing that matters is achieved read bandwidth.

One program owns a BLOCK-wide window of output columns and walks the whole
reduced axis serially, so every input element is read exactly once and the
per-column accumulators stay thread-local (one output column per thread, no
cross-lane reduce).  The reduced axis can optionally be split over
``_RSPLIT`` programs whose partial sums are folded by a second tiny kernel,
which raises the program count without touching the access pattern.

The kernel takes explicit input strides, uses int64 offsets, and decomposes
the outer/inner flat indices with mixed-radix arithmetic over the collapsed
stride groups, so any positive shape and any strided layout works without
calling ``contiguous``.
"""

import torch
import torch.nn as nn
import triton
import triton.language as tl

_MAXD = 8


@triton.jit
def _flat_offset(idx,
                 n0, s0, n1, s1, n2, s2, n3, s3,
                 n4, s4, n5, s5, n6, s6, n7, s7):
    """Mixed-radix flat-index -> memory offset for one collapsed dim group.

    The pairs are given most-significant dimension first, matching the
    row-major flat index of the group.  Size-1 slots are skipped because
    their index is always zero.
    """
    rem = idx.to(tl.int64)
    off = tl.zeros(idx.shape, dtype=tl.int64)
    if n0 > 1:
        off += (rem % n0) * s0
        rem = rem // n0
    if n1 > 1:
        off += (rem % n1) * s1
        rem = rem // n1
    if n2 > 1:
        off += (rem % n2) * s2
        rem = rem // n2
    if n3 > 1:
        off += (rem % n3) * s3
        rem = rem // n3
    if n4 > 1:
        off += (rem % n4) * s4
        rem = rem // n4
    if n5 > 1:
        off += (rem % n5) * s5
        rem = rem // n5
    if n6 > 1:
        off += (rem % n6) * s6
        rem = rem // n6
    if n7 > 1:
        off += (rem % n7) * s7
        rem = rem // n7
    return off


@triton.jit
def _mean_dim_kernel(x_ptr, part_ptr, N, inner, inv_r, nb,
                     s_r: tl.constexpr,
                     RPC: tl.constexpr,
                     on0, ot0, on1, ot1, on2, ot2, on3, ot3,
                     on4, ot4, on5, ot5, on6, ot6, on7, ot7,
                     in0, it0, in1, it1, in2, it2, in3, it3,
                     in4, it4, in5, it5, in6, it6, in7, it7,
                     BLOCK: tl.constexpr,
                     UNROLL: tl.constexpr,
                     ACC_DT: tl.constexpr):
    pid = tl.program_id(0)
    # Column windows vary fastest so that consecutive programs cover
    # consecutive memory; the reduced-axis chunk is the slow axis.
    b = pid % nb
    chunk = pid // nb
    n = b * BLOCK + tl.arange(0, BLOCK)
    mask = n < N

    n64 = n.to(tl.int64)
    i_idx = n64 % inner
    o_idx = n64 // inner
    base = _flat_offset(o_idx,
                        on0, ot0, on1, ot1, on2, ot2, on3, ot3,
                        on4, ot4, on5, ot5, on6, ot6, on7, ot7)
    base += _flat_offset(i_idx,
                         in0, it0, in1, it1, in2, it2, in3, it3,
                         in4, it4, in5, it5, in6, it6, in7, it7)
    ptr = x_ptr + base + chunk.to(tl.int64) * (RPC * s_r)

    if UNROLL == 4:
        a0 = tl.zeros([BLOCK], dtype=ACC_DT)
        a1 = tl.zeros([BLOCK], dtype=ACC_DT)
        a2 = tl.zeros([BLOCK], dtype=ACC_DT)
        a3 = tl.zeros([BLOCK], dtype=ACC_DT)
        p = ptr
        for _ in range(0, RPC, 4):
            a0 += tl.load(p, mask=mask, other=0.0).to(ACC_DT)
            a1 += tl.load(p + s_r, mask=mask, other=0.0).to(ACC_DT)
            a2 += tl.load(p + 2 * s_r, mask=mask, other=0.0).to(ACC_DT)
            a3 += tl.load(p + 3 * s_r, mask=mask, other=0.0).to(ACC_DT)
            p += 4 * s_r
        acc = (a0 + a1) + (a2 + a3)
    elif UNROLL == 2:
        a0 = tl.zeros([BLOCK], dtype=ACC_DT)
        a1 = tl.zeros([BLOCK], dtype=ACC_DT)
        p = ptr
        for _ in range(0, RPC, 2):
            a0 += tl.load(p, mask=mask, other=0.0).to(ACC_DT)
            a1 += tl.load(p + s_r, mask=mask, other=0.0).to(ACC_DT)
            p += 2 * s_r
        acc = a0 + a1
    else:
        acc = tl.zeros([BLOCK], dtype=ACC_DT)
        p = ptr
        for _ in range(0, RPC, 1):
            acc += tl.load(p, mask=mask, other=0.0).to(ACC_DT)
            p += s_r

    res = acc * inv_r
    tl.store(part_ptr + chunk.to(tl.int64) * N + n,
             res.to(part_ptr.dtype.element_ty), mask=mask)


@triton.jit
def _combine_kernel(part_ptr, out_ptr, N,
                    NCH: tl.constexpr, BLOCK: tl.constexpr):
    """Fold the reduced-axis chunk partials (exact divisor => plain sum)."""
    pid = tl.program_id(0)
    n = pid * BLOCK + tl.arange(0, BLOCK)
    mask = n < N
    acc = tl.zeros([BLOCK], dtype=tl.float32)
    for c in tl.static_range(NCH):
        acc += tl.load(part_ptr + c * N + n, mask=mask, other=0.0).to(tl.float32)
    tl.store(out_ptr + n, acc.to(out_ptr.dtype.element_ty), mask=mask)


def _collapse(pairs):
    """Merge adjacent contiguous dimensions of one dim group (major..minor)."""
    pairs = [(int(sz), int(st)) for sz, st in pairs if sz > 1]
    merged = []
    for size, stride in reversed(pairs):  # minor first
        if merged and merged[-1][1] == stride * size:
            merged[-1] = (merged[-1][0] * size, stride)
        else:
            merged.append((size, stride))
    merged.reverse()
    if len(merged) > _MAXD:
        raise NotImplementedError("dim group deeper than %d dims" % _MAXD)
    return merged


def _mean_dim(x, dim, block, unroll, num_warps, rsplit):
    nd = x.dim()
    if dim < 0:
        dim += nd
    shape = list(x.shape)
    strides = list(x.stride())

    r_ext = shape[dim]
    s_r = strides[dim]
    out_shape = shape[:dim] + shape[dim + 1:]

    inner = 1
    for s in shape[dim + 1:]:
        inner *= s
    outer = 1
    for s in shape[:dim]:
        outer *= s
    n_out = outer * inner

    outer_pairs = _collapse([(shape[k], strides[k]) for k in range(dim)])
    inner_pairs = _collapse([(shape[k], strides[k])
                             for k in range(dim + 1, nd)])
    outer_pairs += [(1, 0)] * (_MAXD - len(outer_pairs))
    inner_pairs += [(1, 0)] * (_MAXD - len(inner_pairs))
    o_args = [v for p in outer_pairs for v in p]
    i_args = [v for p in inner_pairs for v in p]

    out = torch.empty(out_shape, dtype=x.dtype, device=x.device)
    if out.numel() == 0:
        return out

    acc_dt = tl.float64 if x.dtype == torch.float64 else tl.float32

    nch = 1
    if rsplit > 1 and r_ext % rsplit == 0 and (r_ext // rsplit) % unroll == 0:
        nch = rsplit
    rpc = r_ext // nch
    nb = triton.cdiv(n_out, block)

    if nch == 1:
        part = out
    else:
        part = torch.empty((nch, n_out), dtype=x.dtype, device=x.device)
    _mean_dim_kernel[(nb * nch,)](
        x, part, n_out, inner, 1.0 / r_ext, nb,
        s_r,
        rpc,
        *o_args, *i_args,
        BLOCK=block,
        UNROLL=unroll,
        ACC_DT=acc_dt,
        num_warps=num_warps,
    )
    if nch > 1:
        cblock = 256
        _combine_kernel[(triton.cdiv(n_out, cblock),)](
            part, out, n_out, NCH=nch, BLOCK=cblock, num_warps=8)
    return out


# BLOCK must equal 32*_WARPS: exactly one output column per thread.  Any
# wider tile makes Triton hand several elements per thread, and its scalar
# (never provably aligned) loads then spread one warp request over several
# 128B lines: the profile showed 13.5 sectors requested per warp load
# instead of 4.  One element per thread restores a fully coalesced 128B
# request per instruction.
_WARPS = 8
_BLOCK = 32 * _WARPS
_UNROLL = 4
# Split the reduced axis over this many programs (raises the program count
# without changing the access pattern); only used on an exact divisor.
_RSPLIT = 4


class ModelNew(nn.Module):
    """Mean reduction over ``dim`` implemented as a single pure-Triton pass."""

    def __init__(self, dim: int):
        super(ModelNew, self).__init__()
        self.dim = dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        r_ext = x.shape[self.dim if self.dim >= 0 else self.dim + x.dim()]
        if r_ext % 4 == 0:
            unroll = _UNROLL if _UNROLL in (1, 2, 4) else 4
        elif r_ext % 2 == 0:
            unroll = 2
        else:
            unroll = 1
        block = _BLOCK
        return _mean_dim(x, self.dim, block, unroll, _WARPS, _RSPLIT)
