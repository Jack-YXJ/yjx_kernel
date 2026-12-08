import torch
import torch.nn as nn
import triton
import triton.language as tl

# ---------------------------------------------------------------------------
# Fused single-pass 1D average pooling (KernelBench L1_P44).
#
# The reference computes, for every output position i,
#     y[i] = (1/K) * sum_{k=0..K-1} x[i*S + k - P]      (zero padded)
# so a fused kernel needs exactly one read of x and one write of y: 4.295 GB
# for the benchmark shape, i.e. a ~5.24 ms floor at the ~820 GB/s that a 1:1
# read+write stream reaches on this A30 (mixed-stream-bandwidth-ceiling-a30).
#
# Structure:
#   * grid = (column chunks, rows); chunk index fastest so consecutive
#     programs stream contiguous addresses (chunk-fastest-grid-order).
#   * interior chunks take a mask-free path -- no lane-varying predicate, so
#     the loads stay vectorized (masked-load-scalarization-signature); only
#     row edges use the masked path.
#   * K static shifted loads from one 16 B aligned base pointer, split over
#     two independent accumulators for load-level parallelism
#     (streaming-read-mlp-over-occupancy).
#   * evict_last on the output store, the one cache hint that consistently
#     helps a 1:1 stream (store-evict-last-mixed-stream).
#   * explicit strides, int64 row offsets, arbitrary leading dims, no torch
#     computation, no autotune.
# ---------------------------------------------------------------------------

_BLOCK = 256
_WARPS = 1
_MAXLEAD = 6


@triton.jit
def _pool_generic(x_ptr, y_ptr, off_x, off_y, start, out_len, in_len, xls,
                  K: tl.constexpr, S: tl.constexpr, P: tl.constexpr,
                  BLOCK: tl.constexpr):
    """Masked fallback: any stride, any chunk position."""
    offs = tl.arange(0, BLOCK)
    oidx = start + offs
    omask = oidx < out_len
    if S == 1:
        iidx = oidx
    else:
        iidx = oidx * S
    acc = tl.zeros([BLOCK], dtype=tl.float32)
    for k in tl.static_range(K):
        pos = iidx + (k - P)
        m = omask & (pos >= 0) & (pos < in_len)
        acc += tl.load(x_ptr + off_x + pos * xls, mask=m, other=0.0).to(tl.float32)
    tl.store(y_ptr + off_y + oidx, (acc * (1.0 / K)).to(y_ptr.dtype.element_ty),
             mask=omask)


@triton.jit
def _fold_tile(x_ptr, y_ptr, xoff, yoff, start, out_len, in_len,
               K: tl.constexpr, P: tl.constexpr, BLOCK: tl.constexpr,
               PAD: tl.constexpr):
    """One 16 B aligned group-fold tile, optional zero padding in registers.

    Every thread owns one whole K group, so both scans are thread-local.  With
    PAD the window may reach past a row's ends: the load itself stays unmasked
    (hence vectorized) and the padded elements are zeroed after the load, which
    is exact because a padded element contributes to exactly the outputs whose
    window leaves the row.
    """
    gi = tl.arange(0, BLOCK // K)
    gj = tl.arange(0, K)
    idx = gi[:, None] * K + gj[None, :]
    fb = x_ptr + xoff
    t0 = tl.load(fb + idx).to(tl.float32)
    t1 = tl.load(fb + (idx + K)).to(tl.float32)
    if PAD:
        e0 = start - P + idx
        t0 = tl.where((e0 >= 0) & (e0 < in_len), t0, 0.0)
        e1 = e0 + K
        t1 = tl.where((e1 >= 0) & (e1 < in_len), t1, 0.0)
    facc = tl.cumsum(t0, 1, True) + (tl.cumsum(t1, 1) - t1)
    tl.store(y_ptr + yoff + idx,
             (facc * (1.0 / K)).to(y_ptr.dtype.element_ty),
             eviction_policy="evict_last")


@triton.jit
def _avgpool1d_k(
    x_ptr, y_ptr,
    in_len, out_len, xn,
    xls,
    l1, l2, l3, l4, l5, l6,
    xa1, xa2, xa3, xa4, xa5, xa6,
    ya1, ya2, ya3, ya4, ya5, ya6,
    K: tl.constexpr, S: tl.constexpr, P: tl.constexpr,
    BLOCK: tl.constexpr, NDLEAD: tl.constexpr, XLS1: tl.constexpr,
    FOLD: tl.constexpr,
):
    pid_c = tl.program_id(0)
    pid_r = tl.program_id(1)

    # flat leading index -> element offset, in 64-bit.
    r = pid_r
    rx = 0
    ry = 0
    if NDLEAD >= 1:
        q = r % l1
        rx = q.to(tl.int64) * (xa1)
        ry = q.to(tl.int64) * (ya1)
        r = r // l1
    if NDLEAD >= 2:
        q = r % l2
        rx = rx + q.to(tl.int64) * xa2
        ry = ry + q.to(tl.int64) * ya2
        r = r // l2
    if NDLEAD >= 3:
        q = r % l3
        rx = rx + q.to(tl.int64) * xa3
        ry = ry + q.to(tl.int64) * ya3
        r = r // l3
    if NDLEAD >= 4:
        q = r % l4
        rx = rx + q.to(tl.int64) * xa4
        ry = ry + q.to(tl.int64) * ya4
        r = r // l4
    if NDLEAD >= 5:
        q = r % l5
        rx = rx + q.to(tl.int64) * xa5
        ry = ry + q.to(tl.int64) * ya5
        r = r // l5
    if NDLEAD >= 6:
        rx = rx + r.to(tl.int64) * xa6
        ry = ry + r.to(tl.int64) * ya6

    start = pid_c * BLOCK
    offs = tl.arange(0, BLOCK)

    full = (start + BLOCK) <= out_len
    if S == 1:
        lo = start - P
        hi = start + BLOCK - 1 + (K - 1) - P
    else:
        lo = start * S - P
        hi = (start + BLOCK - 1) * S + (K - 1) - P
    interior = full & (lo >= 0) & (hi < in_len)

    if XLS1:
        if interior:
            base = x_ptr + rx + start * S - P
            if FOLD:
                # Two 16 B aligned tiles per K-window: y = suffix(T0) +
                # prefix(T1), built with thread-local scans only.
                _fold_tile(x_ptr, y_ptr, (rx // 4) * 4 + (start * S - P),
                           (ry // 4) * 4 + start, start, out_len, in_len,
                           K, P, BLOCK, False)
            else:
                if K == 1:
                    acc = tl.load(base + offs * S).to(tl.float32)
                else:
                    acc0 = tl.zeros([BLOCK], dtype=tl.float32)
                    acc1 = tl.zeros([BLOCK], dtype=tl.float32)
                    for k in tl.static_range(K // 2):
                        acc0 += tl.load(base + (k + offs * S))
                    for k in tl.static_range(K - K // 2):
                        acc1 += tl.load(base + (K // 2 + k + offs * S))
                    acc = acc0 + acc1
                tl.store(y_ptr + ry + start + offs,
                         (acc * (1.0 / K)).to(y_ptr.dtype.element_ty),
                         eviction_policy="evict_last")
        elif FOLD:
            # Row-edge chunk of a row whose window still lands inside x's
            # storage: the same vectorized fold, zero padding in registers.
            # Only the tensor's very first and very last chunk take the
            # masked path, so the 2.33x-slower scalarized path is off the
            # hot grid (measured 12258 us when it covered every chunk).
            if full & (rx + lo >= 0) & (rx + hi < xn):
                _fold_tile(x_ptr, y_ptr, (rx // 4) * 4 + (start * S - P),
                           (ry // 4) * 4 + start, start, out_len, in_len,
                           K, P, BLOCK, True)
            else:
                _pool_generic(x_ptr, y_ptr, rx, ry, start, out_len, in_len,
                              xls, K, S, P, BLOCK)
        else:
            _pool_generic(x_ptr, y_ptr, rx, ry, start, out_len, in_len, xls,
                          K, S, P, BLOCK)
    else:
        _pool_generic(x_ptr, y_ptr, rx, ry, start, out_len, in_len, xls,
                      K, S, P, BLOCK)


def _collapse(sizes, stride_sets):
    """Group leading dims that are contiguous in *every* listed stride set.

    x and y are grouped jointly on purpose: collapsed independently they can end
    up with a different number of groups, which makes a single row-index
    decomposition impossible.  Iteration starts at the innermost leading dim and
    merges an outer dim only when it continues the same stride pattern in both
    tensors, so every group carries one x stride and one y stride.
    """
    per_dim = list(zip(*[list(s) for s in stride_sets]))
    groups = []
    cur_size = None
    cur_sts = None
    for sz, sts in zip(reversed(sizes), reversed(per_dim)):
        sts = tuple(int(s) for s in sts)
        if cur_size is None:
            cur_size, cur_sts = sz, sts
        elif all(st == cst * cur_size for st, cst in zip(sts, cur_sts)):
            cur_size *= sz
        else:
            groups.append((cur_size, cur_sts))
            cur_size, cur_sts = sz, sts
    if cur_size is not None:
        groups.append((cur_size, cur_sts))
    return groups


class ModelNew(nn.Module):
    """1D average pooling computed by a single fused Triton pass."""

    def __init__(self, kernel_size: int, stride: int = 1, padding: int = 0):
        super(ModelNew, self).__init__()
        self.kernel_size = int(kernel_size)
        self.stride = int(kernel_size if stride is None else stride)
        self.padding = int(padding)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        K = self.kernel_size
        S = self.stride
        P = self.padding
        in_len = int(x.shape[-1])
        out_len = (in_len + 2 * P - K) // S + 1
        lead = tuple(int(d) for d in x.shape[:-1])
        if out_len <= 0:
            return torch.empty(lead + (0,), dtype=x.dtype, device=x.device)
        y = torch.empty(lead + (out_len,), dtype=x.dtype, device=x.device)
        if int(y.numel()) == 0:
            return y
        self._run(x, y, 0, in_len, out_len, K, S, P)
        return y

    # -- launch helpers ----------------------------------------------------
    def _run(self, x, y, dim, in_len, out_len, K, S, P):
        lead = tuple(int(d) for d in x.shape[dim:-1])
        groups = []
        if lead:
            groups = _collapse(lead, [x.stride()[dim:-1], y.stride()[dim:-1]])
        nrows = 1
        for sz, _ in groups:
            nrows *= sz
        if len(groups) > _MAXLEAD or nrows > 65535:
            # Rare: many non-collapsible leading dims.  Peel the outermost one
            # with basic indexing (a view, no data movement) and recurse.
            outer = lead[0]
            for o in range(outer):
                idx = (slice(None),) * dim + (o,)
                self._run(x[idx], y[idx], dim, in_len, out_len, K, S, P)
            return
        self._launch(x, y, groups, in_len, out_len, K, S, P)

    def _launch(self, x, y, groups, in_len, out_len, K, S, P):
        ls = [1] * 6
        xs = [0] * 6
        ys = [0] * 6
        for i in range(min(6, len(groups))):
            sz, sts = groups[i]
            ls[i] = int(sz)
            xs[i] = int(sts[0])
            ys[i] = int(sts[1])
        nrows = 1
        for sz, _ in groups:
            nrows *= sz
        xls = int(x.stride(-1))
        fold = (S == 1 and xls == 1 and K in (4, 8, 16)
                and _BLOCK % K == 0
                and int(x.storage_offset()) % 4 == 0
                and all(sts[0] % 4 == 0 for _, sts in groups)
                and all(sts[1] % 4 == 0 for _, sts in groups))
        grid = (triton.cdiv(out_len, _BLOCK), nrows)
        _avgpool1d_k[grid](
            x, y,
            in_len, out_len, int(x.numel()),
            xls,
            ls[0], ls[1], ls[2], ls[3], ls[4], ls[5],
            xs[0], xs[1], xs[2], xs[3], xs[4], xs[5],
            ys[0], ys[1], ys[2], ys[3], ys[4], ys[5],
            K=K, S=S, P=P,
            BLOCK=_BLOCK,
            NDLEAD=max(1, len(groups)),
            XLS1=(xls == 1),
            FOLD=fold,
            num_warps=_WARPS,
            num_stages=1,
        )
