import torch
import torch.nn as nn
import triton
import triton.language as tl


# ---------------------------------------------------------------------------
# Pure-Triton 1D average pooling.
#
#   out[b, c, o] = (1 / KS) * sum_{k < KS} x[b, c, o*STRIDE - PAD + k]
#
# out-of-range taps contribute 0 (AvgPool1d count_include_pad=True, so the
# divisor is always KS).  Nothing is ever materialised through PyTorch: only
# torch.empty for the result plus two Triton kernels below.
#
#  * _avgpool1d_scan_kernel  (STRIDE == 1, small KS)
#      Outputs are grouped in KS-sized blocks aligned to the input.  With
#          A[i, j] = v[G_i + j]            (G_i = (g0 + i) * KS - PAD)
#      a window [j, j + KS) is exactly  "suffix of row i from j" + "prefix of
#      row i + 1 below j", so one contiguous (R1, KP) tile, one cumsum along the
#      contiguous axis and one in-tile row shift replace KS shifted loads per
#      output.  Traffic per input element is one load + one store.
#
#  * _avgpool1d_kernel  (general STRIDE)
#      One row-tile per program, accumulate the KS taps with masked loads.
#
# Strides are constexpr so the alignment/divisibility analysis can still
# vectorise; row bases are built in int64 only when the tensor span needs it.
#
# Interior fast path: with the grid axis 0 over group blocks and axes 1/2 over
# rows, a program whose whole tile lies inside the input and inside the output
# range loads with no mask at all (the shifted-window tiles are contiguous), so
# the predicate arithmetic and the predicated loads disappear for ~99% of
# programs.
# ---------------------------------------------------------------------------


@triton.jit
def _avgpool1d_scan_kernel(
    x_ptr,
    y_ptr,
    L_in,
    L_out,
    C,
    n_rows,
    S0: tl.constexpr,
    S1: tl.constexpr,
    S2: tl.constexpr,
    T0: tl.constexpr,
    T1: tl.constexpr,
    T2: tl.constexpr,
    KS: tl.constexpr,
    KP: tl.constexpr,
    PAD: tl.constexpr,
    R: tl.constexpr,
    R1: tl.constexpr,
    ROWY: tl.constexpr,
    I64: tl.constexpr,
    XDENSE: tl.constexpr,
    YDENSE: tl.constexpr,
    SCALE: tl.constexpr,
):
    """Single-load grouped scan with an in-tile row shift.

    One program owns R consecutive groups (R * KS outputs) and loads ONCE the
    (R1, KP) tile  T[i, j] = v[(g0 + i) * KS - PAD + j],  R1 = R + 1 rows, so
    every input element of the covered span is fetched exactly once.  Writing
    P[i, j] = sum_{k < j} T[i, k] and Tot[i] = sum_k T[i, k]:

        out[i, j] = (Tot[i] - P[i, j]) + P[i + 1, j]

    The second term is the *next group's* exclusive prefix, which lives one row
    further down the very same tile, so it is produced by an in-tile row shift
    (tl.gather) instead of a second, almost fully overlapping global load.
    """
    gb = tl.program_id(0)
    row = tl.program_id(1) + tl.program_id(2) * ROWY
    row = tl.minimum(row, n_rows - 1)

    b = row // C
    c = row - b * C

    if I64:
        if XDENSE:
            xoff = row.to(tl.int64) * S1
        else:
            xoff = b.to(tl.int64) * S0 + c.to(tl.int64) * S1
        if YDENSE:
            yoff = row.to(tl.int64) * T1
        else:
            yoff = b.to(tl.int64) * T0 + c.to(tl.int64) * T1
    else:
        if XDENSE:
            xoff = row * S1
        else:
            xoff = b * S0 + c * S1
        if YDENSE:
            yoff = row * T1
        else:
            yoff = b * T0 + c * T1
    xp = x_ptr + xoff
    yp = y_ptr + yoff

    ii = tl.arange(0, R1)
    jj = tl.arange(0, KP)
    kvalid = jj[None, :] < KS
    rmask = ii[:, None] < R

    if I64:
        g0 = gb.to(tl.int64) * R
    else:
        g0 = gb * R
    col = (g0 + ii)[:, None] * KS + jj[None, :]
    ia = col - PAD

    # Unmasked-load condition: the whole (possibly KP-padded) tile is inside the
    # input and every stored output index is inside the output row.
    istart = g0 * KS - PAD
    iend = istart + (R1 - 1) * KS + KP
    oend = (g0 + R) * KS

    full = (istart >= 0) & (iend <= L_in) & (oend <= L_out)
    if full:
        tv = tl.load(xp + ia * S2)
        if KP != KS:
            tv = tl.where(kvalid, tv, 0.0)
    else:
        ma = kvalid & (ia >= 0) & (ia < L_in)
        tv = tl.load(xp + ia * S2, mask=ma, other=0.0)

    tv = tv.to(tl.float32)
    pre = tl.cumsum(tv, axis=1) - tv      # P[i, j] = sum_{k < j} T[i, k]
    tot = tl.sum(tv, axis=1)              # Tot[i]

    # row shift: row i needs the prefix of row i + 1 (clamped; those rows' own
    # outputs are masked, so the clamped value is never stored)
    idx = tl.minimum(ii + 1, R1 - 1)
    idx2 = tl.broadcast_to(idx[:, None], (R1, KP))
    nxt = tl.gather(pre, idx2, 0)         # P[i + 1, j]

    res = (tot[:, None] - pre + nxt) * SCALE

    if full:
        if KP == KS:
            tl.store(yp + col * T2, res.to(y_ptr.dtype.element_ty), mask=rmask)
        else:
            tl.store(yp + col * T2, res.to(y_ptr.dtype.element_ty), mask=rmask & kvalid)
    else:
        omask = rmask & kvalid & (col < L_out)
        tl.store(yp + col * T2, res.to(y_ptr.dtype.element_ty), mask=omask)


@triton.jit
def _avgpool1d_kernel(
    x_ptr,
    y_ptr,
    L_in,
    L_out,
    C,
    n_cb,
    S0: tl.constexpr,
    S1: tl.constexpr,
    S2: tl.constexpr,
    T0: tl.constexpr,
    T1: tl.constexpr,
    T2: tl.constexpr,
    KS: tl.constexpr,
    STRIDE: tl.constexpr,
    PAD: tl.constexpr,
    BLOCK: tl.constexpr,
    I64: tl.constexpr,
    SCALE: tl.constexpr,
):
    pid = tl.program_id(0)
    row = pid // n_cb
    cb = pid - row * n_cb

    b = row // C
    c = row - b * C
    xbase = b.to(tl.int64) * S0 + c.to(tl.int64) * S1
    ybase = b.to(tl.int64) * T0 + c.to(tl.int64) * T1
    xp = x_ptr + xbase
    yp = y_ptr + ybase

    col = cb * BLOCK + tl.arange(0, BLOCK)
    omask = col < L_out
    idx = col * STRIDE - PAD

    acc = tl.zeros((BLOCK,), dtype=tl.float32)
    if KS <= 64:
        for k in tl.static_range(KS):
            i = idx + k
            m = omask & (i >= 0) & (i < L_in)
            if I64:
                off = i.to(tl.int64) * S2
            else:
                off = i * S2
            acc += tl.load(xp + off, mask=m, other=0.0).to(tl.float32)
    else:
        # Keep huge reduction windows compilable: no unrolling of the tap loop.
        for k in tl.range(0, KS, loop_unroll_factor=1):
            i = idx + k
            m = omask & (i >= 0) & (i < L_in)
            if I64:
                off = i.to(tl.int64) * S2
            else:
                off = i * S2
            acc += tl.load(xp + off, mask=m, other=0.0).to(tl.float32)

    if I64:
        ooff = col.to(tl.int64) * T2
    else:
        ooff = col * T2
    tl.store(yp + ooff, (acc * SCALE).to(y_ptr.dtype.element_ty), mask=omask)


# ---------------------------------------------------------------------------
# launch configuration
# ---------------------------------------------------------------------------

_GA_R = 64            # scan path: tile rows per program (power of two); groups = R1 - 1
_SCAN_MAX_KS = 64     # larger KS uses the general accumulate path
_MAX_GRID_Y = 65535   # CUDA grid axis limit used for the row decomposition


def _ga_warps(r, kp):
    """One warp per 512 tile elements: measured best on the target GPU."""
    tile = r * kp
    if tile <= 512:
        return 1
    return min(8, tile // 512)


def _span(shape, strides):
    return 1 + sum((int(s) - 1) * abs(int(st)) for s, st in zip(shape, strides))


def _pick_block(l_out):
    block = 2048
    while block > 128 and block >= 4 * l_out:
        block //= 2
    return block


def _pick_warps(block):
    return min(8, max(2, block // 256))


class ModelNew(nn.Module):
    """1D average pooling computed by a single fused pure-Triton kernel."""

    def __init__(self, kernel_size: int, stride: int = 1, padding: int = 0):
        super(ModelNew, self).__init__()
        self.kernel_size = int(kernel_size)
        self.stride = int(kernel_size) if stride is None else int(stride)
        self.padding = int(padding)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        k = self.kernel_size
        st = self.stride
        p = self.padding
        shape = tuple(int(v) for v in x.shape)
        nd = len(shape)
        if nd < 2:
            raise ValueError("avg_pool1d expects a 2D or 3D input")
        l_in = shape[-1]
        l_out = (l_in + 2 * p - k) // st + 1
        if l_out <= 0:
            raise ValueError("output size must be positive")

        out_shape = shape[:-1] + (l_out,)
        y = torch.empty(out_shape, device=x.device, dtype=x.dtype)

        xs = tuple(int(v) for v in x.stride())
        ys = tuple(int(v) for v in y.stride())

        if nd == 3:
            n_rows = shape[0] * shape[1]
            chan = shape[1]
            s0, s1, s2 = xs
            t0, t1, t2 = ys
        elif nd == 2:
            n_rows = shape[0]
            chan = shape[0]
            s0, s1, s2 = 0, xs[0], xs[1]
            t0, t1, t2 = 0, ys[0], ys[1]
        else:
            if not all(xs[i] == xs[i + 1] * shape[i + 1] for i in range(nd - 2)):
                raise ValueError("leading dims must be dense for rank > 3 input")
            n_rows = 1
            for v in shape[:-1]:
                n_rows *= v
            chan = 1
            s0, s1, s2 = xs[-2], 0, xs[-1]
            t0, t1, t2 = ys[-2], 0, ys[-1]

        # row_base == row * S1 whenever the row axis is dense in the input/output
        xdense = (s0 == chan * s1) or (s0 == 0)
        ydense = (t0 == chan * t1) or (t0 == 0)

        # Keep a margin so the int32 tile-end arithmetic (istart + R1*KS + KP)
        # can never wrap for a tensor whose span is just below 2**31.
        lim = 0x7FFF0000
        i64 = _span(shape, xs) > lim or _span(out_shape, ys) > lim
        scale = 1.0 / k

        if st == 1 and k <= _SCAN_MAX_KS:
            kp = triton.next_power_of_2(k)
            n_groups = (l_out + k - 1) // k
            r1 = min(_GA_R, triton.next_power_of_2(n_groups + 1))
            r = r1 - 1
            n_g = (n_groups + r - 1) // r
            warps = _ga_warps(r1, kp)
            rowy = min(n_rows, _MAX_GRID_Y)
            rowz = (n_rows + rowy - 1) // rowy
            _avgpool1d_scan_kernel[(n_g, rowy, rowz)](
                x,
                y,
                l_in,
                l_out,
                chan,
                n_rows,
                S0=s0,
                S1=s1,
                S2=s2,
                T0=t0,
                T1=t1,
                T2=t2,
                KS=k,
                KP=kp,
                PAD=p,
                R=r,
                R1=r1,
                ROWY=rowy,
                I64=i64,
                XDENSE=xdense,
                YDENSE=ydense,
                SCALE=scale,
                num_warps=warps,
                num_stages=1,
            )
            return y

        block = _pick_block(l_out)
        warps = _pick_warps(block)
        n_cb = (l_out + block - 1) // block
        _avgpool1d_kernel[(n_rows * n_cb,)](
            x,
            y,
            l_in,
            l_out,
            chan,
            n_cb,
            S0=s0,
            S1=s1,
            S2=s2,
            T0=t0,
            T1=t1,
            T2=t2,
            KS=k,
            STRIDE=st,
            PAD=p,
            BLOCK=block,
            I64=i64,
            SCALE=scale,
            num_warps=warps,
            num_stages=1,
        )
        return y
