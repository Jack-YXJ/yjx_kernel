"""Tanh-approximation GELU (KernelBench L1_P88) as a single pure-Triton pass.

Reference semantics (from minGPT / BERT):
    y = 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))

Using sigmoid(z) = 0.5 * (1 + tanh(z/2)) the same function is
    y = x * sigmoid(2 * sqrt(2/pi) * (x + 0.044715 x^3))
      = x / (1 + exp(-2*sqrt(2/pi)*(x + 0.044715 x^3)))
so one exp2 and one fast division per element are enough.  The exponent is
folded into base-2 constants:
    k1 = -2*log2(e)*sqrt(2/pi) = -2.302208198144325
    k2 = k1*0.044715            = -0.1029432395800235
    y  = x / (1 + exp2(k1*x + k2*x^3))
Numerically this is within ~1.2e-7 absolute of the fp32 eager chain, and it
saturates correctly (exp2 -> +-inf gives y -> 0 / x).

Perf note: at 8192x8192 fp32 the op is purely DRAM bound (536.9 MB of
unavoidable traffic), so the kernel is tuned for achieved bandwidth.  Measured
on the A30 (see the Episode Journal): 1024 elements / 8 warps per program with
128-bit vectorized accesses and `cache_modifier=".cg"` on the load (streaming
reads that skip L1) reaches ~834 GB/s, ~89% of the 933 GB/s product peak.
Note `.cg` cannot be combined with `eviction_policy` on sm_80 (ptxas rejects
the combination), and forcing both policies measured slower.

The kernel is a pure streaming elementwise pass: 1 read + 1 write, fully
vectorized, dispatched on the *logical* layout, so arbitrary positive shapes
and arbitrary (possibly non-contiguous) strides are supported without ever
materializing a contiguous copy of the input.
"""

import math

import torch
import torch.nn as nn
import triton
import triton.language as tl

_LN2_E = 1.4426950408889634
_SQRT_2_OVER_PI = math.sqrt(2.0 / math.pi)
_CUBIC = 0.044715
_K1 = -2.0 * _LN2_E * _SQRT_2_OVER_PI           # -2.302208198144325
_K2 = _K1 * _CUBIC                              # -0.1029432395800235


@triton.jit
def _gelu(xf):
    # k1*x + k2*x^3 with k1 = -2*log2(e)*sqrt(2/pi), k2 = k1*0.044715
    e = tl.exp2(xf * (-2.302208198144325 - 0.1029432395800235 * xf * xf))
    return tl.fdiv(xf, 1.0 + e)


# ---------------------------------------------------------------- kernels ---
@triton.jit
def _gelu_flat(x_ptr, y_ptr, n, BLOCK: tl.constexpr, EVEN: tl.constexpr):
    """Contiguous fast path: flat 1-D logical order == memory order."""
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    if EVEN:
        x = tl.load(x_ptr + offs, cache_modifier=".cg")
        tl.store(y_ptr + offs, _gelu(x.to(tl.float32)),
                 eviction_policy="evict_last")
    else:
        m = offs < n
        x = tl.load(x_ptr + offs, mask=m, other=0.0, cache_modifier=".cg")
        tl.store(y_ptr + offs, _gelu(x.to(tl.float32)), mask=m,
                 eviction_policy="evict_last")


@triton.jit
def _gelu_2d(x_ptr, y_ptr, rows, cols, rs, cs, BLOCK: tl.constexpr):
    """Logical (rows, cols) layout with a uniform row stride.

    The output is contiguous, so its offset equals the logical flat index.
    """
    pid = tl.program_id(0).to(tl.int64)
    idx = pid * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
    m = idx < rows * cols
    r = idx // cols
    c = idx - r * cols
    x = tl.load(x_ptr + (r * rs + c * cs), mask=m, other=0.0,
                eviction_policy="evict_first")
    tl.store(y_ptr + idx, _gelu(x.to(tl.float32)), mask=m,
             eviction_policy="evict_first")


@triton.jit
def _gelu_nd(x_ptr, y_ptr, n, base, d0, s0, d1, s1, d2, s2, d3, s3,
             d4, s4, d5, s5, d6, s6, d7, s7, RANK: tl.constexpr,
             BLOCK: tl.constexpr):
    """Fully general path: <= 8 collapsed dims, 64-bit index decomposition.

    Dimensions are given outermost-first and padded with (size=1, stride=0),
    which contributes nothing to the computed offset.
    """
    pid = tl.program_id(0).to(tl.int64)
    offs = pid * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
    m = offs < n
    rem = offs
    i = rem % d7
    rem = rem // d7
    xoff = i * s7
    if RANK > 6:
        i = rem % d6
        rem = rem // d6
        xoff += i * s6
    if RANK > 5:
        i = rem % d5
        rem = rem // d5
        xoff += i * s5
    if RANK > 4:
        i = rem % d4
        rem = rem // d4
        xoff += i * s4
    if RANK > 3:
        i = rem % d3
        rem = rem // d3
        xoff += i * s3
    if RANK > 2:
        i = rem % d2
        rem = rem // d2
        xoff += i * s2
    if RANK > 1:
        i = rem % d1
        rem = rem // d1
        xoff += i * s1
    i = rem % d0
    xoff += i * s0
    x = tl.load(x_ptr + (base + xoff), mask=m, other=0.0,
                eviction_policy="evict_first")
    tl.store(y_ptr + offs, _gelu(x.to(tl.float32)), mask=m,
             eviction_policy="evict_first")


# ------------------------------------------------------------- dispatching ---
def _collapse(shape, strides):
    """Merge adjacent dimensions that are already dense (row-major) in memory.

    Returns dims ordered outermost-first.  Size-1 dims carry no information and
    are dropped.
    """
    dims = [(int(s), int(st)) for s, st in zip(shape, strides) if int(s) != 1]
    out = []
    for size, st in reversed(dims):
        if out and st == out[-1][1] * out[-1][0]:
            out[-1] = (out[-1][0] * size, out[-1][1])
        else:
            out.append((size, st))
    out.reverse()
    return out


def _pow2_le(v):
    b = 1
    while b * 2 <= v:
        b *= 2
    return b


# Tuned for the large streaming case: 4 elements per thread (one 128-bit
# access) and 256 threads per program measured best on the A30 among
# 512/1024/2048/4096 element blocks with 4 and 8 warps.
_BLOCK_BIG = 1024
_WARPS_BIG = 8


def _flat_cfg(n):
    """(block size, warps) for the contiguous streaming kernel."""
    if n >= (1 << 22):
        return _BLOCK_BIG, _WARPS_BIG
    block = min(_pow2_le(max(n, 1)), 1024)
    warps = 1
    while warps < 8 and warps * 128 < block:
        warps *= 2
    return block, warps


def _run_flat(x, y, n):
    block, warps = _flat_cfg(n)
    _gelu_flat[((n + block - 1) // block,)](x, y, n, BLOCK=block,
                                           EVEN=(n % block == 0),
                                           num_warps=warps)


def _run_2d(x, y, dims, n):
    cols, cs = dims[-1]
    if len(dims) == 2:
        rows, rs = dims[0]
    else:
        rows, rs = 1, 0
    block = min(_pow2_le(max(n, 1)), 1024)
    warps = 4 if block >= 512 else 1
    _gelu_2d[((n + block - 1) // block,)](x, y, rows, cols, rs, cs,
                                         BLOCK=block, num_warps=warps)


def _run_nd_one(x, y, dims, n, base):
    pad = list(dims) + [(1, 0)] * (8 - len(dims))
    args = []
    for size, st in pad:
        args.append(int(size))
        args.append(int(st))
    block = min(_pow2_le(max(n, 1)), 1024)
    warps = 4 if block >= 512 else 1
    _gelu_nd[((n + block - 1) // block,)](x, y, n, base, *args,
                                         RANK=len(dims), BLOCK=block,
                                         num_warps=warps)


def _run_nd(x, y, dims, n):
    if len(dims) <= 8:
        _run_nd_one(x, y, dims, n, 0)
        return
    outer = dims[:-8]
    inner = dims[-8:]
    inner_n = 1
    for size, _ in inner:
        inner_n *= size
    counters = [0] * len(outer)
    base = 0
    while True:
        _run_nd_one(x, y, inner, inner_n, base)
        k = len(outer) - 1
        while k >= 0:
            counters[k] += 1
            base += outer[k][1]
            if counters[k] < outer[k][0]:
                break
            base -= outer[k][1] * outer[k][0]
            counters[k] = 0
            k -= 1
        if k < 0:
            break


class ModelNew(nn.Module):
    """GELU with the tanh approximation, evaluated in one Triton pass."""

    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        shape = tuple(int(s) for s in x.shape)
        y = torch.empty(shape, dtype=x.dtype, device=x.device)
        n = 1
        for s in shape:
            n *= s
        if n == 0:
            return y

        dims = _collapse(shape, x.stride())
        if not dims:
            dims = [(1, 1)]

        if len(dims) == 1:
            size, st = dims[0]
            if st == 1 and n < (1 << 31):
                _run_flat(x, y, n)
            else:
                _run_2d(x, y, [(1, 0), (size, st)], n)
        elif len(dims) == 2:
            _run_2d(x, y, dims, n)
        else:
            _run_nd(x, y, dims, n)
        return y
