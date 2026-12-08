import torch
import torch.nn as nn
import triton
import triton.language as tl


# ---------------------------------------------------------------------------
# Pure-Triton sum reduction over one dimension.
#
# The reduction is described as (outer, R, inner) with element strides
# (s_o, s_r, s_i):   offset(o, r, i) = o * s_o + r * s_r + i * s_i
#
# Fast path: both groups collapse to a single affine stride.  Each program owns
# one contiguous inner window (one element per lane along the innermost run,
# ROWS reduce steps in flight per thread) and, when the reduce dimension is
# split, one contiguous chunk of rows.  Splits are combined with atomic adds
# into a Triton-zeroed output; the split count is chosen to make the number of
# CTA waves integral, which removes the fractional last wave.
#
# Generic path: stride groups that do not collapse are decoded from the digits
# of the flat output position, so nothing beyond the declared sizes/strides is
# assumed.  All offsets are 64-bit and inputs are never made contiguous.
# ---------------------------------------------------------------------------


@triton.jit
def _sum_dim_affine_kernel(
    x_ptr,
    out_ptr,
    s_o,            # element stride of the outer index
    s_r,            # element stride of the reduced index
    s_i,            # element stride of the inner index
    R,              # reduced length
    INNER,          # number of inner positions (output columns)
    o_stride,       # output row stride in elements (output is contiguous)
    chunk,          # rows per split program
    nt_outer,       # tiles_per_row * outer_size (program-id decomposition)
    ntiles,         # tiles per row (program-id decomposition)
    BLOCK_I: tl.constexpr,
    ROWS: tl.constexpr,
    ACC_DTYPE: tl.constexpr,
    INNER_CONTIG: tl.constexpr,
    ATOMIC: tl.constexpr,
    OFF32: tl.constexpr,
    COL_GUARD: tl.constexpr,
):
    pid = tl.program_id(0)
    pid_k = pid // nt_outer            # split index (slowest varying)
    rest = pid % nt_outer
    pid_o = rest // ntiles             # outer index
    pid_i = rest % ntiles              # inner tile (fastest varying)

    tile0 = pid_i * BLOCK_I
    # Shift the window (never clamp per lane) so the column index stays a
    # contiguous ramp: a clamped index loses Triton's contiguity analysis and
    # with it the coalesced warp layout.  The leftmost lanes of a shifted tile
    # only re-read columns owned by the previous tile and are not stored.
    start = tl.minimum(tile0, tl.maximum(INNER - BLOCK_I, 0))
    cols = start + tl.arange(0, BLOCK_I)
    cmask = (cols < INNER) & (cols >= tile0)

    r0 = pid_k * chunk
    nrow = tl.minimum(R - r0, chunk)
    acc = tl.zeros([ROWS, BLOCK_I], dtype=ACC_DTYPE)

    if OFF32:
        # One int64 scalar base pointer per program; every per-element offset
        # stays in int32 (range checked at plan time).  Halves the address
        # register footprint of the reduction step and keeps the accumulate
        # loop free of 64-bit adds.
        # Strides may arrive specialised (constant) when Triton can fold them,
        # so rely on int32 tensor promotion instead of an explicit cast.
        sr = s_r
        if INNER_CONTIG:
            col_off = tl.max_contiguous(cols, BLOCK_I)
        else:
            col_off = cols * s_i
        rows32 = tl.arange(0, ROWS)
        off = (rows32 * sr)[:, None] + col_off[None, :]
        pbase = x_ptr + (pid_o.to(tl.int64) * s_o + r0.to(tl.int64) * s_r)
        nfull = nrow // ROWS
        step = ROWS * sr
        for it in tl.range(0, nfull):
            if COL_GUARD:
                acc += tl.load(pbase + off + it * step,
                               mask=cmask[None, :], other=0).to(ACC_DTYPE)
            else:
                acc += tl.load(pbase + off + it * step).to(ACC_DTYPE)
        rem = nrow - nfull * ROWS
        if rem > 0:
            rmask = rows32[:, None] < rem
            if COL_GUARD:
                rmask = rmask & cmask[None, :]
            acc += tl.load(pbase + off + nfull * step, mask=rmask, other=0).to(ACC_DTYPE)
    else:
        if INNER_CONTIG:
            col_idx = tl.max_contiguous(cols, BLOCK_I)
            base = pid_o.to(tl.int64) * s_o + col_idx.to(tl.int64)
        else:
            base = pid_o.to(tl.int64) * s_o + cols.to(tl.int64) * s_i
        rows = tl.arange(0, ROWS).to(tl.int64)[:, None]
        ptr = x_ptr + (base[None, :] + rows * s_r)
        ptr += r0.to(tl.int64) * s_r

        nfull = nrow // ROWS
        step = ROWS * s_r
        for _ in tl.range(0, nfull):
            if COL_GUARD:
                acc += tl.load(ptr, mask=cmask[None, :], other=0).to(ACC_DTYPE)
            else:
                acc += tl.load(ptr).to(ACC_DTYPE)
            ptr += step
        rem = nrow - nfull * ROWS
        if rem > 0:
            rmask = tl.arange(0, ROWS)[:, None] < rem
            if COL_GUARD:
                rmask = rmask & cmask[None, :]
            acc += tl.load(ptr, mask=rmask, other=0).to(ACC_DTYPE)

    res = tl.sum(acc, axis=0).to(out_ptr.dtype.element_ty)
    out_off = pid_o.to(tl.int64) * o_stride + cols.to(tl.int64)
    if ATOMIC:
        tl.atomic_add(out_ptr + out_off, res, mask=cmask)
    else:
        tl.store(out_ptr + out_off, res, mask=cmask)


@triton.jit
def _sum_dim_generic_kernel(
    x_ptr,
    out_ptr,
    s_r,
    R,
    OUT_N,
    INNER,
    os0, os1, os2, os3,
    od0, od1, od2, od3,
    is0, is1, is2, is3,
    id0, id1, id2, id3,
    NOD: tl.constexpr,
    NID: tl.constexpr,
    BLOCK_I: tl.constexpr,
    ROWS: tl.constexpr,
    ACC_DTYPE: tl.constexpr,
):
    pid = tl.program_id(0)
    pos = pid * BLOCK_I + tl.arange(0, BLOCK_I)
    pmask = pos < OUT_N
    pos = tl.minimum(pos, OUT_N - 1)

    o = pos // INNER
    i = pos - o * INNER
    off = tl.zeros([BLOCK_I], dtype=tl.int64)
    orem = o.to(tl.int64)
    irem = i.to(tl.int64)
    # digits are supplied innermost first
    if NOD > 0:
        off += (orem % os0) * od0
        orem //= os0
    if NOD > 1:
        off += (orem % os1) * od1
        orem //= os1
    if NOD > 2:
        off += (orem % os2) * od2
        orem //= os2
    if NOD > 3:
        off += (orem % os3) * od3
        orem //= os3
    if NID > 0:
        off += (irem % is0) * id0
        irem //= is0
    if NID > 1:
        off += (irem % is1) * id1
        irem //= is1
    if NID > 2:
        off += (irem % is2) * id2
        irem //= is2
    if NID > 3:
        off += (irem % is3) * id3
        irem //= is3

    rows = tl.arange(0, ROWS).to(tl.int64)[:, None]
    ptr = x_ptr + (off[None, :] + rows * s_r)

    acc = tl.zeros([ROWS, BLOCK_I], dtype=ACC_DTYPE)
    nfull = R // ROWS
    step = ROWS * s_r
    for _ in tl.range(0, nfull):
        acc += tl.load(ptr, mask=pmask[None, :], other=0).to(ACC_DTYPE)
        ptr += step
    rem = R - nfull * ROWS
    if rem > 0:
        rmask = (tl.arange(0, ROWS)[:, None] < rem) & pmask[None, :]
        acc += tl.load(ptr, mask=rmask, other=0).to(ACC_DTYPE)

    res = tl.sum(acc, axis=0).to(out_ptr.dtype.element_ty)
    tl.store(out_ptr + pos.to(tl.int64), res, mask=pmask)


@triton.jit
def _zero_kernel(out_ptr, n, BLOCK: tl.constexpr):
    off = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    zero = tl.zeros([BLOCK], dtype=out_ptr.dtype.element_ty)
    tl.store(out_ptr + off.to(tl.int64), zero, mask=off < n)


# ---------------------------------------------------------------------------
# Launch planning: depends on shape / dtype / layout / device, never on values
# ---------------------------------------------------------------------------

_MAXD = 4          # stride digits per group handled by the generic kernel
_MAX_FREE = 2 * _MAXD

# Scheduling constants of the target part (A30, sm_80, GA100 die): 56 SMs and
# 2048 resident threads per SM.  They only feed the split heuristic, which
# changes performance but never results.
_SMS = 56
_THREADS_PER_SM = 2048
# Tuning probe: None derives the reduce-dimension split from the heuristic above.
_FORCE_SPLIT = None
# Column-tile width cap in elements and rows kept in flight per program.
_BLOCK_I_CAP = 1024
_ROWS = 8
_THREADS = 1024


def _collapse(dims):
    """Merge neighbouring (size, stride) pairs that already form one affine run."""
    out = []
    for size, stride in dims:
        if out and out[-1][1] == stride * size:
            out[-1] = (out[-1][0] * size, stride)
        else:
            out.append((size, stride))
    return out


def _prod(dims):
    n = 1
    for size, _ in dims:
        n *= size
    return n


def _acc_dtype(dtype):
    """Accumulator type; the store casts to the output pointer's element type."""
    if dtype.is_complex:
        raise NotImplementedError("complex reductions are not supported")
    if dtype == torch.float64:
        return tl.float64
    if dtype.is_floating_point:
        return tl.float32
    return tl.int64                 # integer / bool inputs accumulate in int64


def _out_dtype(dtype):
    if dtype.is_floating_point:
        return dtype
    if dtype.is_complex:
        raise NotImplementedError("complex reductions are not supported")
    return torch.int64


def _pick_split(ctas, num_warps, R, rows):
    """Split the reduce dimension by K to make the CTA wave count integral.

    Cost model is scheduling only: equal-duration CTAs, residency bounded by the
    per-SM warp/thread limits, so the loss is the last fractional wave.
    """
    per_sm = max(1, min(32, _THREADS_PER_SM // (32 * num_warps)))
    waves = ctas / (_SMS * per_sm)
    best_k, best_cost = 1, None
    for k in range(1, 33):
        if R // k < 2 * rows:
            break
        cost = -(-(waves * k) // 1) / k
        if best_cost is None or cost < best_cost - 1e-9:
            best_k, best_cost = k, cost
    return best_k


def _launch_affine(x, out, outer_dims, inner_dims, outer, inner, R, s_r, split_override=None):
    acc_dtype = _acc_dtype(x.dtype)
    s_o = outer_dims[0][1] if outer_dims else 0
    s_i = inner_dims[0][1] if inner_dims else 0

    block_i = min(_BLOCK_I_CAP, triton.next_power_of_2(inner))
    num_warps = max(1, min(_THREADS // 32, block_i // 32))
    rows = _ROWS if R >= _ROWS else max(1, triton.next_power_of_2(R))
    ntiles = -(-inner // block_i)
    ctas = ntiles * outer

    if split_override is not None:
        split = split_override
    else:
        split = 1
        if acc_dtype is not tl.int64 and x.dtype in (torch.float32, torch.float64):
            split = _FORCE_SPLIT if _FORCE_SPLIT is not None else _pick_split(ctas, num_warps, R, rows)
    chunk = -(-R // split)

    # int32 element offsets are safe only when every offset inside one program
    # fits in int32; otherwise fall back to the int64 pointer tile.
    reach = (chunk * abs(s_r) + (rows - 1) * abs(s_r) + (block_i - 1) * abs(s_i))
    off32 = (reach < 2 ** 31 - 1 and abs(s_r) < 2 ** 31 and abs(s_i) < 2 ** 31
             and inner < 2 ** 31)

    if split > 1:
        n = out.numel()
        _zero_kernel[(triton.cdiv(n, 1024),)](out, n, BLOCK=1024)

    _sum_dim_affine_kernel[(ctas * split,)](          
        x, out,
        s_o, s_r, s_i,
        R, inner, inner, chunk, ntiles * outer, ntiles,
        BLOCK_I=block_i, ROWS=rows,
        ACC_DTYPE=acc_dtype,
        INNER_CONTIG=s_i == 1,
        ATOMIC=split > 1,
        OFF32=off32,
        # A tile wider than the inner run cannot keep every lane inside the row
        # with the shifted-window trick alone, so those shapes mask the loads.
        COL_GUARD=block_i > inner,
        num_warps=num_warps,
    )


def _launch_generic(x, out, dim, free_dims):
    acc_dtype = _acc_dtype(x.dtype)
    R = x.shape[dim]
    s_r = x.stride(dim)
    nid = min(len(free_dims), _MAXD)
    o_dims = list(reversed(free_dims[:len(free_dims) - nid]))
    i_dims = list(reversed(free_dims[len(free_dims) - nid:]))
    inner_eff = _prod(i_dims)

    osz = [p[0] for p in o_dims] + [1] * (_MAXD - len(o_dims))
    ost = [p[1] for p in o_dims] + [0] * (_MAXD - len(o_dims))
    isz = [p[0] for p in i_dims] + [1] * (_MAXD - len(i_dims))
    ist = [p[1] for p in i_dims] + [0] * (_MAXD - len(i_dims))

    out_n = out.numel()
    block_i = 128
    rows = 4 if R >= 4 else max(1, triton.next_power_of_2(R))
    _sum_dim_generic_kernel[(triton.cdiv(out_n, block_i),)](
        x, out,
        s_r, R, out_n, inner_eff,
        osz[0], osz[1], osz[2], osz[3],
        ost[0], ost[1], ost[2], ost[3],
        isz[0], isz[1], isz[2], isz[3],
        ist[0], ist[1], ist[2], ist[3],
        NOD=len(o_dims), NID=len(i_dims),
        BLOCK_I=block_i, ROWS=rows,
        ACC_DTYPE=acc_dtype,
        num_warps=4,
    )


def _free_dims(x, dim):
    return _collapse([(s, st) for d, (s, st) in enumerate(zip(x.shape, x.stride()))
                      if d != dim and s != 1])


def _dispatch(x, out, dim, split_override=None):
    outer_dims = _collapse([(s, st) for s, st in zip(x.shape[:dim], x.stride()[:dim]) if s != 1])
    inner_dims = _collapse([(s, st) for s, st in zip(x.shape[dim + 1:], x.stride()[dim + 1:])
                            if s != 1])
    R = x.shape[dim]
    s_r = x.stride(dim)
    if len(outer_dims) <= 1 and len(inner_dims) <= 1:
        _launch_affine(x, out, outer_dims, inner_dims,
                       _prod(outer_dims), _prod(inner_dims), R, s_r, split_override)
        return

    free = _free_dims(x, dim)
    depth = 0
    src, dst, cur = x, out, dim
    while len(free) > _MAX_FREE:          # very deep tensors: peel leading free dims
        pick = next(d for d, (s, st) in enumerate(zip(src.shape, src.stride()))
                    if d != cur and s != 1)
        size = src.shape[pick]
        for i in range(size):
            sub_x, sub_out = src.select(pick, i), dst.select(pick, i)
            _dispatch(sub_x, sub_out, cur - (1 if pick < cur else 0), split_override)
        return
    _launch_generic(x, out, dim, free)


def _sum_dim(x, dim):
    ndim = x.dim()
    dims = [dim] if isinstance(dim, int) else list(dim)
    dims = sorted((d + ndim if d < 0 else d) for d in dims)
    src = x
    for d in dims:
        shape = list(src.shape)
        shape[d] = 1
        out = torch.empty(shape, dtype=_out_dtype(src.dtype), device=src.device)
        _dispatch(src, out, d)
        src = out
    return src


class Model(nn.Module):
    """
    Simple model that performs sum reduction over a specified dimension.
    """

    def __init__(self, dim: int):
        """
        Initializes the model with the dimension to reduce over.

        Args:
            dim (int): Dimension to reduce over.
        """
        super(Model, self).__init__()
        self.dim = dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Applies sum reduction over the specified dimension.

        Args:
            x (torch.Tensor): Input tensor of shape (..., dim, ...).

        Returns:
            torch.Tensor: Output tensor after sum reduction, shape (..., 1, ...).
        """
        return _sum_dim(x, self.dim)


batch_size = 128
dim1 = 4096
dim2 = 4095
reduce_dim = 1


def get_inputs():
    x = torch.rand(batch_size, dim1, dim2)
    return [x]


def get_init_inputs():
    return [reduce_dim]


ModelNew = Model
