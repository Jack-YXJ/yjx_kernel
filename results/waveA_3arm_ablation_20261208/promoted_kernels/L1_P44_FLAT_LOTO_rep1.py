import torch
import torch.nn as nn
import triton
import triton.language as tl


# ---------------------------------------------------------------------------
# Pure-Triton 1D average pooling (kernel_size K, stride S, padding P,
# count_include_pad=True, ceil_mode=False):
#
#   out[n, c, i] = (1/K) * sum_{k=0}^{K-1} xpad[n, c, i*S - P + k]
#
# Fused 1-read / 1-write stream.  Tiles never cross a row boundary because the
# implicit zero padding lives at both ends of every row.
#
# Two interior formulations are available:
#
#   * FOLD (used when S == 1 and K is a multiple of 4): the output index is
#     written as i = o0 + 4*g + s with s in [0,4), so one 4-wide group of the
#     inputs serves four consecutive windows.  With
#         u1[g,s] = x[b + 4g + s],  uH[g,s] = x[b + 4g + 4H + s],
#         uL[g,s] = x[b + 4g + K + s]      (b = o0 - P)
#     the window splits exactly into
#         out = (C1 - pin1 + u1) + sum_H C_H + (pinL - uL)
#     where C are the group sums and pin the inclusive running sums along the
#     4-wide minor axis.  That needs K/4 + 1 loads of the tile instead of K
#     (the K=8 window costs 3 loads instead of 8) at identical DRAM traffic,
#     and the running sums live in registers (the minor axis is thread-local).
#
#   * VEC, the plain formulation: sum over K shifted loads of the whole tile.
#
# Boundary tiles of every row always take a fully masked path.
# ---------------------------------------------------------------------------

_BLOCK = 256
_WARPS = 1
_STORE_EVICT = "evict_last"
_FOLD = True


@triton.jit
def _avgpool1d_kernel(
    x_ptr,
    y_ptr,
    in_len,
    out_len,
    Y_RS: tl.constexpr,        # output row stride (contiguous rows of `y`)
    XS: tl.constexpr,          # innermost (length-dim) stride of x
    X_BASE: tl.constexpr,      # constant element offset into x (exotic layouts)
    Y_BASE: tl.constexpr,      # constant element offset into y
    K: tl.constexpr,
    S: tl.constexpr,
    P: tl.constexpr,
    INV_K: tl.constexpr,
    ACC: tl.constexpr,
    Y_DTYPE: tl.constexpr,
    BLOCK: tl.constexpr,
    WIDE: tl.constexpr,
    EVICT: tl.constexpr,
    FOLD: tl.constexpr,
    FG: tl.constexpr,          # BLOCK // 4, number of 4-wide groups per tile
    FMID: tl.constexpr,        # K // 4, number of full 4-wide input groups
    N0: tl.constexpr,
    N1: tl.constexpr,
    N2: tl.constexpr,
    N3: tl.constexpr,
    R0: tl.constexpr,
    R1: tl.constexpr,
    R2: tl.constexpr,
    R3: tl.constexpr,
    ND: tl.constexpr,
):
    pid = tl.program_id(0)
    row = tl.program_id(1)

    # 64-bit row offset for the input: decompose the row-major leading index
    # over the (at most four) non-collapsible leading groups.
    r = row.to(tl.int64)
    x_off = (r % N0) * R0
    q = r // N0
    if ND >= 2:
        x_off += (q % N1) * R1
        q = q // N1
    if ND >= 3:
        x_off += (q % N2) * R2
        q = q // N2
    if ND >= 4:
        x_off += q * R3
    # `y` is freshly allocated and contiguous, so its row offset is linear.
    y_off = r * Y_RS

    x_row = x_ptr + (X_BASE + x_off)
    y_row = y_ptr + (Y_BASE + y_off)

    if WIDE:
        o0 = pid.to(tl.int64) * BLOCK
    else:
        o0 = pid * BLOCK

    lo = o0 * S - P
    hi = (o0 + (BLOCK - 1)) * S - P + (K - 1)
    if (lo >= 0) and (hi < in_len) and (o0 + BLOCK <= out_len):
        if FOLD:
            # ---- interior tile, 4-wide group fold: K/4 + 1 loads --------
            g = tl.arange(0, FG)[:, None]
            s4 = tl.arange(0, 4)[None, :]
            if WIDE:
                loc = g.to(tl.int64) * 4 + s4.to(tl.int64)
            else:
                loc = g * 4 + s4
            xidx = (o0 - P) + loc
            u1 = tl.load(x_row + xidx * XS).to(ACC)
            c1 = tl.sum(u1, axis=1)[:, None]
            p1 = tl.cumsum(u1, axis=1)
            cm = tl.zeros([FG, 1], dtype=ACC)
            for h in tl.static_range(1, FMID):
                um = tl.load(x_row + (xidx + 4 * h) * XS).to(ACC)
                cm += tl.sum(um, axis=1)[:, None]
            ul = tl.load(x_row + (xidx + K) * XS).to(ACC)
            pl = tl.cumsum(ul, axis=1)
            accf = (c1 - p1 + u1) + cm + (pl - ul)
            tl.store(
                y_row + (o0 + loc),
                (accf * INV_K).to(Y_DTYPE),
                eviction_policy=EVICT,
            )
        else:
            # ---- interior tile, K shifted loads: no masks, no predicates --
            o = tl.arange(0, BLOCK)
            if WIDE:
                o = o.to(tl.int64)
            o += o0
            base = o * S - P
            accv = tl.zeros([BLOCK], dtype=ACC)
            for k in tl.static_range(K):
                accv += tl.load(x_row + (base + k) * XS).to(ACC)
            tl.store(y_row + o, (accv * INV_K).to(Y_DTYPE), eviction_policy=EVICT)
    else:
        # ---- boundary tile: fully masked ------------------------------
        o = tl.arange(0, BLOCK)
        if WIDE:
            o = o.to(tl.int64)
        o += o0
        m = o < out_len
        base = o * S - P
        accm = tl.zeros([BLOCK], dtype=ACC)
        for k in tl.static_range(K):
            j = base + k  # index space, independent of the memory stride
            v = tl.load(
                x_row + j * XS,
                mask=m & (j >= 0) & (j < in_len),
                other=0.0,
            )
            accm += v.to(ACC)
        tl.store(y_row + o, (accm * INV_K).to(Y_DTYPE), mask=m, eviction_policy=EVICT)


def _next_pow2(n):
    p = 1
    while p < n:
        p <<= 1
    return p


def _compact(shape, strides):
    """Collapse adjacent (size, stride) pairs that form a row-major chain.

    Returns a list ordered innermost-first.
    """
    out = []
    for s, t in zip(reversed(shape), reversed(strides)):
        if out:
            ps, pt = out[-1]
            if t == pt * ps:
                out[-1] = (ps * s, pt)
                continue
        out.append((s, t))
    return out


class ModelNew(nn.Module):
    """Pure-Triton equivalent of nn.AvgPool1d(kernel_size, stride, padding)."""

    def __init__(self, kernel_size: int, stride: int = 1, padding: int = 0):
        super().__init__()
        if stride is None:
            stride = kernel_size
        self.kernel_size = int(kernel_size)
        self.stride = int(stride)
        self.padding = int(padding)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        K = self.kernel_size
        S = self.stride
        P = self.padding
        L = x.shape[-1]
        out_len = (L + 2 * P - K) // S + 1
        if out_len <= 0:
            raise RuntimeError("avg_pool1d: non-positive output size")

        y = torch.empty(x.shape[:-1] + (out_len,), device=x.device, dtype=x.dtype)

        lead_shape = list(x.shape[:-1])
        numel = 1
        for s in lead_shape:
            numel *= s
        if numel == 0:
            return y

        groups = _compact(lead_shape, list(x.stride()[:-1]))
        inner = groups[:4]
        outer = groups[4:]  # only for exotic (>4 non-collapsible leading dims)

        pad_g = [(1, 1)] * 4
        for i, g in enumerate(inner):
            pad_g[i] = g
        (n0, r0), (n1, r1), (n2, r2), (n3, r3) = pad_g
        nd = max(1, len(inner))
        rows = 1
        for s, _t in inner:
            rows *= s

        y_rs = y.stride(-2) if y.dim() >= 2 else 1

        block = _BLOCK
        if out_len < block:
            block = max(64, _next_pow2(out_len))
        warps = _WARPS if block == _BLOCK else max(4, min(_WARPS, block // 512))
        ntiles = (out_len + block - 1) // block

        acc = tl.float64 if x.dtype == torch.float64 else tl.float32
        y_dtype = acc
        wide = (x.numel() > 2**31 - 1) or (y.numel() > 2**31 - 1)

        # The fold path needs a unit stride and a window that splits into whole
        # 4-wide groups.  Everything else takes the generic masked/vector path,
        # so any positive K/S/P and any layout stays correct.
        fold = bool(_FOLD) and S == 1 and K % 4 == 0 and K >= 4 and block % 4 == 0
        fg = block // 4
        fmid = K // 4

        # Leading dims beyond the four innermost groups (only reachable for an
        # input with >4 non-collapsible leading dims): one launch per outer
        # combination with exact constant base offsets.  `outer` is ordered
        # innermost-first, so outer[0] varies fastest in the row-major order.
        combos = [(0, 0)]  # (x element offset, row-major outer index)
        mult = 1
        for s, t in outer:
            combos = [
                (cx + i * t, cov + i * mult)
                for (cx, cov) in combos
                for i in range(s)
            ]
            mult *= s

        for x_base, cov in combos:
            _avgpool1d_kernel[(ntiles, rows)](
                x,
                y,
                L,
                out_len,
                Y_RS=y_rs,
                XS=x.stride(-1),
                X_BASE=x_base,
                Y_BASE=cov * rows * y_rs,
                K=K,
                S=S,
                P=P,
                INV_K=1.0 / K,
                ACC=acc,
                Y_DTYPE=y_dtype,
                BLOCK=block,
                WIDE=wide,
                EVICT=_STORE_EVICT,
                FOLD=fold,
                FG=fg,
                FMID=fmid,
                N0=n0,
                N1=n1,
                N2=n2,
                N3=n3,
                R0=r0,
                R1=r1,
                R2=r2,
                R3=r3,
                ND=nd,
                num_warps=warps,
            )
        return y
