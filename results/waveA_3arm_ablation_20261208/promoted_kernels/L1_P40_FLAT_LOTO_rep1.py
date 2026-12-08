import torch
import torch.nn as nn
import triton
import triton.language as tl


# ---------------------------------------------------------------------------
# Pure-Triton LayerNorm over a large trailing "normalized block".
#
# Layout model: the input is viewed as (M, S) where M is the product of the
# leading (non-normalized) dims and S is the product of normalized_shape dims.
# No contiguity is assumed: element offsets are rebuilt from explicit 64-bit
# strides with a small unrolled multi-index chain.
#
# Three kernels:
#   1) _ln_partial  : streaming per-(row, chunk) sum and sum-of-squares partials
#   2) _ln_combine  : folds the partials of one row into mean / rstd
#   3) _ln_norm     : column-tile normalize.  The grid runs over feature tiles
#                     and the 16 (M) rows are looped *inside* the program, so
#                     weight and bias are read exactly once for the whole
#                     tensor instead of once per row (this alone removes
#                     M * 2 * S * 4 bytes of DRAM traffic).
# ---------------------------------------------------------------------------


@triton.jit
def _foff(idx, NDIM: tl.constexpr,
          D0: tl.constexpr, D1: tl.constexpr, D2: tl.constexpr, D3: tl.constexpr,
          S0: tl.constexpr, S1: tl.constexpr, S2: tl.constexpr, S3: tl.constexpr):
    """offset of logical index ``idx``; dims are outermost-first, so the
    innermost (last) dim must be peeled off first."""
    if NDIM == 1:
        off = idx * S0
    elif NDIM == 2:
        off = (idx % D1) * S1 + (idx // D1) * S0
    elif NDIM == 3:
        r = idx // D2
        off = (idx % D2) * S2 + (r % D1) * S1 + (r // D1) * S0
    else:
        r = idx // D3
        r2 = r // D2
        off = (idx % D3) * S3 + (r % D2) * S2 + (r2 % D1) * S1 + (r2 // D1) * S0
    return off


@triton.jit
def _ln_partial(X, PSUM, PSSQ, S,
                CHUNK: tl.constexpr, ITERS: tl.constexpr, EVEN: tl.constexpr,
                RNDIM: tl.constexpr,
                RD0: tl.constexpr, RD1: tl.constexpr, RD2: tl.constexpr, RD3: tl.constexpr,
                RS0: tl.constexpr, RS1: tl.constexpr, RS2: tl.constexpr, RS3: tl.constexpr,
                FNDIM: tl.constexpr,
                FD0: tl.constexpr, FD1: tl.constexpr, FD2: tl.constexpr, FD3: tl.constexpr,
                FS0: tl.constexpr, FS1: tl.constexpr, FS2: tl.constexpr, FS3: tl.constexpr,
                BLOCK: tl.constexpr):
    pidc = tl.program_id(0)
    m = tl.program_id(1)
    roff = _foff(m.to(tl.int64), RNDIM, RD0, RD1, RD2, RD3, RS0, RS1, RS2, RS3)
    start = pidc.to(tl.int64) * CHUNK
    lanes = tl.arange(0, BLOCK)
    acc_s = tl.zeros([BLOCK], tl.float32)
    acc_q = tl.zeros([BLOCK], tl.float32)
    for i in range(ITERS):
        f = start + i * BLOCK + lanes
        fo = _foff(f, FNDIM, FD0, FD1, FD2, FD3, FS0, FS1, FS2, FS3)
        if EVEN:
            v = tl.load(X + roff + fo).to(tl.float32)
        else:
            v = tl.load(X + roff + fo, mask=f < S, other=0.0).to(tl.float32)
        acc_s += v
        acc_q += v * v
    out = m.to(tl.int64) * tl.num_programs(0) + pidc
    tl.store(PSUM + out, tl.sum(acc_s, 0))
    tl.store(PSSQ + out, tl.sum(acc_q, 0))


@triton.jit
def _ln_combine(PSUM, PSSQ, MEAN, RSTD, NCHUNK, S, eps,
                BLOCK_C: tl.constexpr, EVEN_C: tl.constexpr):
    m = tl.program_id(0)
    lanes = tl.arange(0, BLOCK_C)
    base = m * NCHUNK
    if EVEN_C:
        ps = tl.load(PSUM + base + lanes)
        pq = tl.load(PSSQ + base + lanes)
    else:
        msk = lanes < NCHUNK
        ps = tl.load(PSUM + base + lanes, mask=msk, other=0.0)
        pq = tl.load(PSSQ + base + lanes, mask=msk, other=0.0)
    tot = tl.sum(ps, 0)
    totq = tl.sum(pq, 0)
    n = S.to(tl.float32)
    mean = tot / n
    var = totq / n - mean * mean
    rstd = 1.0 / tl.sqrt(var + eps)
    tl.store(MEAN + m, mean)
    tl.store(RSTD + m, rstd)


@triton.jit
def _ln_norm(X, Y, W, B, MEAN, RSTD, S, NROW,
             RNDIM: tl.constexpr,
             RD0: tl.constexpr, RD1: tl.constexpr, RD2: tl.constexpr, RD3: tl.constexpr,
             RS0: tl.constexpr, RS1: tl.constexpr, RS2: tl.constexpr, RS3: tl.constexpr,
             FNDIM: tl.constexpr,
             FD0: tl.constexpr, FD1: tl.constexpr, FD2: tl.constexpr, FD3: tl.constexpr,
             FS0: tl.constexpr, FS1: tl.constexpr, FS2: tl.constexpr, FS3: tl.constexpr,
             WNDIM: tl.constexpr,
             WD0: tl.constexpr, WD1: tl.constexpr, WD2: tl.constexpr, WD3: tl.constexpr,
             WS0: tl.constexpr, WS1: tl.constexpr, WS2: tl.constexpr, WS3: tl.constexpr,
             BLOCK: tl.constexpr, EVEN: tl.constexpr):
    pid = tl.program_id(0)
    f = pid.to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    fo = _foff(f, FNDIM, FD0, FD1, FD2, FD3, FS0, FS1, FS2, FS3)
    wo = _foff(f, WNDIM, WD0, WD1, WD2, WD3, WS0, WS1, WS2, WS3)
    if EVEN:
        w = tl.load(W + wo, eviction_policy="evict_first")
        b = tl.load(B + wo, eviction_policy="evict_first")
    else:
        msk = f < S
        w = tl.load(W + wo, mask=msk, other=0.0, eviction_policy="evict_first")
        b = tl.load(B + wo, mask=msk, other=0.0, eviction_policy="evict_first")
    w = w.to(tl.float32)
    b = b.to(tl.float32)
    npair = NROW // 2
    for p in range(npair):
        ma = 2 * p
        mb = ma + 1
        mma = ma.to(tl.int64)
        mmb = mb.to(tl.int64)
        oa = _foff(mma, RNDIM, RD0, RD1, RD2, RD3, RS0, RS1, RS2, RS3) + fo
        ob = _foff(mmb, RNDIM, RD0, RD1, RD2, RD3, RS0, RS1, RS2, RS3) + fo
        mua = tl.load(MEAN + ma)
        rsa = tl.load(RSTD + ma)
        mub = tl.load(MEAN + mb)
        rsb = tl.load(RSTD + mb)
        if EVEN:
            xa = tl.load(X + oa)
            xb = tl.load(X + ob)
        else:
            xa = tl.load(X + oa, mask=f < S, other=0.0)
            xb = tl.load(X + ob, mask=f < S, other=0.0)
        ya = (xa.to(tl.float32) - mua) * rsa * w + b
        yb = (xb.to(tl.float32) - mub) * rsb * w + b
        if EVEN:
            tl.store(Y + mma * S + f, ya, eviction_policy="evict_last")
            tl.store(Y + mmb * S + f, yb, eviction_policy="evict_last")
        else:
            tl.store(Y + mma * S + f, ya, mask=f < S, eviction_policy="evict_last")
            tl.store(Y + mmb * S + f, yb, mask=f < S, eviction_policy="evict_last")
    if NROW != 2 * npair:
        ml = 2 * npair
        mml = ml.to(tl.int64)
        mul = tl.load(MEAN + ml)
        rsl = tl.load(RSTD + ml)
        if EVEN:
            xl = tl.load(X + _foff(mml, RNDIM, RD0, RD1, RD2, RD3, RS0, RS1, RS2, RS3) + fo)
        else:
            xl = tl.load(X + _foff(mml, RNDIM, RD0, RD1, RD2, RD3, RS0, RS1, RS2, RS3) + fo,
                         mask=f < S, other=0.0)
        yl = (xl.to(tl.float32) - mul) * rsl * w + b
        if EVEN:
            tl.store(Y + mml * S + f, yl, eviction_policy="evict_last")
        else:
            tl.store(Y + mml * S + f, yl, mask=f < S, eviction_policy="evict_last")


# ---------------------------------------------------------------------------
# host side
# ---------------------------------------------------------------------------

_MAX_DIMS = 4


def _merge(shape, strides):
    """Merge adjacent dims that form a contiguous run; drop size-1 dims."""
    dims = []
    sts = []
    for d, s in zip(shape, strides):
        if d == 1:
            continue
        dims.append(int(d))
        sts.append(int(s))
    i = len(dims) - 2
    while i >= 0:
        if sts[i] == sts[i + 1] * dims[i + 1]:
            dims[i + 1] = dims[i] * dims[i + 1]
            dims.pop(i)
            sts.pop(i)
        i -= 1
    if len(dims) > _MAX_DIMS:
        # last resort: merging is only possible where strides agree; if the
        # tensor is fully contiguous the loop above already collapsed it.
        raise NotImplementedError("too many non-mergeable dims for strided access")
    if len(dims) == 0:  # scalar / all size-1
        dims, sts = [1], [0]
    pad_d = dims + [1] * (_MAX_DIMS - len(dims))
    pad_s = sts + [0] * (_MAX_DIMS - len(sts))
    return len(dims), pad_d, pad_s


def _pow2(x):
    p = 1
    while p < x:
        p *= 2
    return p


class ModelNew(nn.Module):
    def __init__(self, normalized_shape):
        super(ModelNew, self).__init__()
        self.ln = nn.LayerNorm(normalized_shape=normalized_shape)
        if isinstance(normalized_shape, int):
            normalized_shape = (normalized_shape,)
        self.norm_shape = tuple(int(d) for d in normalized_shape)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        k = len(self.norm_shape)
        nd = x.dim()
        lead_shape = tuple(x.shape[: nd - k])
        lead_strides = tuple(x.stride()[: nd - k])
        blk_shape = tuple(x.shape[nd - k:])
        blk_strides = tuple(x.stride()[nd - k:])

        M = 1
        for d in lead_shape:
            M *= int(d)
        S = 1
        for d in blk_shape:
            S *= int(d)

        rnd, rd, rs = _merge(lead_shape, lead_strides)
        fnd, fd, fs = _merge(blk_shape, blk_strides)
        wnd, wd, ws = _merge(blk_shape, tuple(self.ln.weight.stride()))
        bnd, bd, bs = _merge(blk_shape, tuple(self.ln.bias.stride()))

        xflat = x
        y = torch.empty(x.shape, dtype=x.dtype, device=x.device)

        # ---- reduce partials -------------------------------------------------
        BLOCK_R = 2048
        ntile = (S + BLOCK_R - 1) // BLOCK_R
        nchunk = max(1, min(ntile, (1024 + M - 1) // M))
        chunk = ((S + nchunk - 1) // nchunk + BLOCK_R - 1) // BLOCK_R * BLOCK_R
        nchunk = (S + chunk - 1) // chunk
        iters = chunk // BLOCK_R
        even_r = (nchunk * chunk == S)
        psum = torch.empty(M * nchunk, dtype=torch.float32, device=x.device)
        pssq = torch.empty(M * nchunk, dtype=torch.float32, device=x.device)
        _ln_partial[(nchunk, M)](
            xflat, psum, pssq, S,
            chunk, iters, even_r,
            rnd, rd[0], rd[1], rd[2], rd[3], rs[0], rs[1], rs[2], rs[3],
            fnd, fd[0], fd[1], fd[2], fd[3], fs[0], fs[1], fs[2], fs[3],
            BLOCK=BLOCK_R, num_warps=8,
        )

        # ---- fold partials into mean / rstd ----------------------------------
        mean = torch.empty(M, dtype=torch.float32, device=x.device)
        rstd = torch.empty(M, dtype=torch.float32, device=x.device)
        block_c = _pow2(nchunk)
        _ln_combine[(M,)](psum, pssq, mean, rstd, nchunk, S, float(self.ln.eps),
                          BLOCK_C=block_c, EVEN_C=(block_c == nchunk), num_warps=4)

        # ---- normalize -------------------------------------------------------
        BLOCK_F = 2048
        nf = (S + BLOCK_F - 1) // BLOCK_F
        _ln_norm[(nf,)](
            xflat, y, self.ln.weight, self.ln.bias, mean, rstd, S, M,
            rnd, rd[0], rd[1], rd[2], rd[3], rs[0], rs[1], rs[2], rs[3],
            fnd, fd[0], fd[1], fd[2], fd[3], fs[0], fs[1], fs[2], fs[3],
            wnd, wd[0], wd[1], wd[2], wd[3], ws[0], ws[1], ws[2], ws[3],
            BLOCK=BLOCK_F, EVEN=(nf * BLOCK_F == S), num_warps=8,
        )
        return y


class Model(nn.Module):
    def __init__(self, normalized_shape):
        super(Model, self).__init__()
        self.ln = nn.LayerNorm(normalized_shape=normalized_shape)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.ln(x)


batch_size = 16
features = 64
dim1 = 256
dim2 = 256


def get_inputs():
    x = torch.rand(batch_size, features, dim1, dim2)
    return [x]


def get_init_inputs():
    return [(features, dim1, dim2)]
