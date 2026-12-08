import torch
import torch.nn as nn
import triton
import triton.language as tl

# From https://github.com/karpathy/minGPT/blob/master/mingpt/model.py
#
# GELU (tanh / Google BERT form), fused into one streaming Triton kernel:
#   y = 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))
# The eager reference launches ~8 memory-bound elementwise kernels (several GB of
# DRAM traffic); this does exactly one read and one write of the tensor.

# sqrt(2/pi), the cubic coefficient, and -2*log2(e), all constexpr for the JIT.
_SQRT_2_OVER_PI = tl.constexpr(0.7978845608028654)
_CUBIC_COEFF = tl.constexpr(0.044715)
_NEG_TWO_LOG2E = tl.constexpr(-2.8853900817779268)

# Contiguous-path launch shape (elements per program / warps per program).
_BLOCK = 1024
_WARPS = 8


@triton.jit
def _gelu_tanh(x):
    """tanh-GELU in fp32; tanh(z) = sign(z) * (1 - e) / (1 + e), e = exp2(-2 log2e |z|)."""
    z = _SQRT_2_OVER_PI * (x + _CUBIC_COEFF * x * x * x)
    az = tl.abs(z)
    e = tl.math.exp2(az * _NEG_TWO_LOG2E)
    t = (1.0 - e) / (1.0 + e)
    t = tl.where(z < 0.0, -t, t)
    return 0.5 * x * (1.0 + t)


@triton.jit
def _gelu_flat_kernel(x_ptr, y_ptr, n, n_full, BLOCK: tl.constexpr):
    """Contiguous fast path: full blocks are mask-free (128-bit vectors), one masked tail."""
    pid = tl.program_id(0)
    offs = pid.to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    if pid < n_full:
        x = tl.load(x_ptr + offs)
        tl.store(y_ptr + offs, _gelu_tanh(x), eviction_policy="evict_last")
    else:
        m = offs < n
        x = tl.load(x_ptr + offs, mask=m)
        tl.store(y_ptr + offs, _gelu_tanh(x), mask=m, eviction_policy="evict_last")


@triton.jit
def _gelu_strided_kernel(x_ptr, y_ptr, x_base, y_base, n,
                         R0, R1, R2, R3, R4, R5,
                         S0, S1, S2, S3, S4, S5,
                         NDIM: tl.constexpr, BLOCK: tl.constexpr):
    """Stride-general path: logical flat index -> per-dim div/mod, int64 offsets.

    x_base / y_base are int64 element offsets contributed by dims folded on the host.
    """
    pid = tl.program_id(0)
    offs = pid.to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    m = offs < n
    rem = offs
    xo = tl.zeros([BLOCK], dtype=tl.int64) + x_base
    if NDIM > 0:
        xo += (rem % R0) * S0
        rem = rem // R0
    if NDIM > 1:
        xo += (rem % R1) * S1
        rem = rem // R1
    if NDIM > 2:
        xo += (rem % R2) * S2
        rem = rem // R2
    if NDIM > 3:
        xo += (rem % R3) * S3
        rem = rem // R3
    if NDIM > 4:
        xo += (rem % R4) * S4
        rem = rem // R4
    if NDIM > 5:
        xo += (rem % R5) * S5
    x = tl.load(x_ptr + xo, mask=m)
    tl.store(y_ptr + y_base + offs, _gelu_tanh(x), mask=m, eviction_policy="evict_last")


def _collapse(shape, strides):
    """Merge adjacent dims that are contiguous in memory (host metadata only).

    Row-major dims (d0,s0),(d1,s1) merge into (d0*d1, s1) iff s0 == d1*s1.
    """
    dims = [(int(sz), int(st)) for sz, st in zip(shape, strides) if int(sz) != 1]
    out = []
    for sz, st in reversed(dims):
        if out and st == out[-1][0] * out[-1][1]:
            nsz, nst = out.pop()
            out.append((sz * nsz, nst))
        else:
            out.append((sz, st))
    out.reverse()
    return out


class ModelNew(nn.Module):
    """Fused single-pass tanh-GELU."""

    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        y = torch.empty(x.shape, dtype=x.dtype, device=x.device)
        n = x.numel()
        if n == 0:
            return y
        if x.is_contiguous():
            n_full = n // _BLOCK
            grid = (n_full + (1 if n % _BLOCK else 0),)
            _gelu_flat_kernel[grid](x, y, n, n_full, BLOCK=_BLOCK, num_warps=_WARPS)
            return y
        plan = _collapse(x.shape, x.stride())
        block = 1024
        tail = plan[-6:]
        lead = plan[:-6]
        ndim = len(tail)
        rev = list(reversed(tail))
        rs = [sz for sz, _ in rev] + [1] * 6
        ss = [st for _, st in rev] + [0] * 6
        inner = 1
        for sz, _ in tail:
            inner *= sz
        grid = (triton.cdiv(inner, block),)
        if not lead:
            _gelu_strided_kernel[grid](
                x, y, 0, 0, inner,
                rs[0], rs[1], rs[2], rs[3], rs[4], rs[5],
                ss[0], ss[1], ss[2], ss[3], ss[4], ss[5],
                NDIM=ndim, BLOCK=block, num_warps=4,
            )
            return y
        # Exotic case (>6 non-mergeable dims): fold the leading dims into scalar offsets.
        lead_sizes = [sz for sz, _ in lead]
        lead_strides = [st for _, st in lead]
        idx = [0] * len(lead_sizes)
        while True:
            x_base = 0
            y_base = 0
            y_mult = 1
            for k in range(len(lead_sizes) - 1, -1, -1):
                x_base += idx[k] * lead_strides[k]
                y_base += idx[k] * y_mult
                y_mult *= lead_sizes[k]
            y_base *= inner
            _gelu_strided_kernel[grid](
                x, y, x_base, y_base, inner,
                rs[0], rs[1], rs[2], rs[3], rs[4], rs[5],
                ss[0], ss[1], ss[2], ss[3], ss[4], ss[5],
                NDIM=ndim, BLOCK=block, num_warps=4,
            )
            k = len(idx) - 1
            while k >= 0:
                idx[k] += 1
                if idx[k] < lead_sizes[k]:
                    break
                idx[k] = 0
                k -= 1
            if k < 0:
                break
        return y


batch_size = 8192
dim = 8192


def get_inputs():
    return [torch.rand(batch_size, dim)]


def get_init_inputs():
    return []
