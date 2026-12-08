import torch
import torch.nn as nn
import triton
import triton.language as tl

# Bound as tl.constexpr objects (not annotations): annotated module-level constants
# raise "Cannot access global variable from within @jit'ed function" on this Triton.
LOG2E = tl.constexpr(1.4426950408889634)
INV_SQRT2 = tl.constexpr(0.7071067811865476)
NEG_BIG = tl.constexpr(-3.0e38)

# ---- measured tile configuration ---------------------------------------------
# The GEMM produces the TRANSPOSED output tile (BLOCK_N x BLOCK_M) so that both
# dot operands are contiguous along the reduction axis in memory:
#   A = weight tile (BLOCK_N, BLOCK_K), k contiguous   (native (N,K) layout)
#   B = staged act tile (BLOCK_K, BLOCK_M), m contiguous (staged (K,M) layout)
# Staging only the small activation (32 MB) instead of the 256 MB weight is what
# makes the transposed orientation cheaper than the natural one.
BLOCK_M = 64
BLOCK_N = 64
BLOCK_K = 32
NUM_WARPS = 4
NUM_STAGES = 3
BT = 64      # transpose tile for the activation staging
MT = 64      # normalize tile over M
NTILE = 64   # normalize tile over N
ROWS = 16    # rows folded per partial-fold program (64 CTAs at M=1024, not 8)
FOLD = 128   # partial fold block (covers the whole N-tile row in one pass)


@triton.jit
def _gelu(x):
    # gelu(z) = 0.5 z (1 + erf(z/sqrt2)), with erf via the branch-free
    # Abramowitz & Stegun 7.1.28 rational form (|abs err| <= 1.5e-7 for all z,
    # odd-symmetric by construction) instead of libdevice erff, whose
    # range-split branches are expensive in a 4096-element register epilogue.
    z = x * INV_SQRT2
    s = tl.abs(z)
    t = 1.0 / (1.0 + 0.3275911 * s)
    poly = t * (0.254829592 + t * (-0.284496736 + t * (1.421413741 + t * (-1.453152027 + t * 1.061405429))))
    e = tl.exp2(-s * s * LOG2E)
    er = 1.0 - poly * e
    return 0.5 * x * (1.0 + tl.where(z < 0, -er, er))


@triton.jit
def _transpose_mk_km_kernel(X, XT, M, K, sxm, sxk, BT: tl.constexpr, EVEN: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_k = tl.program_id(1)
    offs_m = pid_m * BT + tl.arange(0, BT)
    offs_k = pid_k * BT + tl.arange(0, BT)
    src = X + offs_m[:, None].to(tl.int64) * sxm + offs_k[None, :].to(tl.int64) * sxk
    dst = XT + offs_k[:, None].to(tl.int64) * M + offs_m[None, :].to(tl.int64)
    if EVEN:
        tl.store(dst, tl.trans(tl.load(src, eviction_policy="evict_first")))
    else:
        mask = (offs_m[:, None] < M) & (offs_k[None, :] < K)
        t = tl.load(src, mask=mask, other=0.0, eviction_policy="evict_first")
        tl.store(dst, tl.trans(t), mask=(offs_k[:, None] < K) & (offs_m[None, :] < M))


@triton.jit
def _gemm_gelu_logits_t_kernel(
    XT, W, B, LOGT, PM, PS,
    M, N, K,
    stk, stm,                # staged activation strides: k, m
    swn, swk,                # weight strides: n, k
    sbn,                     # bias stride
    NT,                      # number of N tiles = cdiv(N, BLOCK_N)
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
    EVEN_M: tl.constexpr, EVEN_N: tl.constexpr, EVEN_K: tl.constexpr,
):
    pid = tl.program_id(0)
    num_pid_m = tl.cdiv(M, BM)
    num_pid_n = tl.cdiv(N, BN)
    # consecutive program ids cover every M tile of one N tile first, so the
    # weight tile of that N tile is shared by num_pid_m consecutive CTAs (L2).
    pid_m = pid % num_pid_m
    pid_n = pid // num_pid_m

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    a_ptrs = W + offs_n[:, None].to(tl.int64) * swn + offs_k[None, :].to(tl.int64) * swk
    b_ptrs = XT + offs_k[:, None].to(tl.int64) * stk + offs_m[None, :].to(tl.int64) * stm

    acc = tl.zeros((BN, BM), dtype=tl.float32)
    if EVEN_M and EVEN_N and EVEN_K:
        for _ in tl.range(0, K // BK):
            a = tl.load(a_ptrs)
            b = tl.load(b_ptrs)
            acc = tl.dot(a, b, acc, input_precision="ieee")
            a_ptrs += BK * swk
            b_ptrs += BK * stk
    else:
        nk = tl.cdiv(K, BK)
        for kk in tl.range(0, nk):
            krem = K - kk * BK
            am = offs_k[None, :] < krem
            bm = offs_k[:, None] < krem
            if not EVEN_N:
                am = am & (offs_n[:, None] < N)
            if not EVEN_M:
                bm = bm & (offs_m[None, :] < M)
            a = tl.load(a_ptrs, mask=am, other=0.0)
            b = tl.load(b_ptrs, mask=bm, other=0.0)
            acc = tl.dot(a, b, acc, input_precision="ieee")
            a_ptrs += BK * swk
            b_ptrs += BK * stk

    bias = tl.load(B + offs_n.to(tl.int64) * sbn, mask=offs_n < N, other=0.0)
    g = _gelu(acc + bias[:, None])
    if not EVEN_N:
        g = tl.where(offs_n[:, None] < N, g, NEG_BIG)

    # softmax is over N, which is the tile's row axis here
    col_max = tl.max(g, axis=0)
    col_sum = tl.sum(tl.exp2((g - col_max[None, :]) * LOG2E), axis=0)

    # coalesced store into the (N,M) staging buffer: m is the fast axis
    out_ptrs = LOGT + offs_n[:, None].to(tl.int64) * M + offs_m[None, :].to(tl.int64)
    if EVEN_M and EVEN_N:
        tl.store(out_ptrs, g)
    else:
        tl.store(out_ptrs, g, mask=(offs_n[:, None] < N) & (offs_m[None, :] < M))

    part_offs = offs_m.to(tl.int64) * NT + pid_n
    if EVEN_M:
        tl.store(PM + part_offs, col_max)
        tl.store(PS + part_offs, col_sum)
    else:
        pmask = offs_m < M
        tl.store(PM + part_offs, col_max, mask=pmask)
        tl.store(PS + part_offs, col_sum, mask=pmask)


@triton.jit
def _fold_partials_kernel(
    PM, PS, MF, SF,
    M, NT,
    ROWS: tl.constexpr, FOLD: tl.constexpr,
):
    offs_r = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    rmask = offs_r < M
    base = offs_r.to(tl.int64) * NT
    m = tl.full((ROWS,), NEG_BIG, tl.float32)
    s = tl.zeros((ROWS,), tl.float32)
    for t0 in tl.range(0, NT, FOLD):
        offs_t = t0 + tl.arange(0, FOLD)
        tmask = offs_t < NT
        mask = rmask[:, None] & tmask[None, :]
        pm = tl.load(PM + base[:, None] + offs_t[None, :], mask=mask, other=NEG_BIG)
        ps = tl.load(PS + base[:, None] + offs_t[None, :], mask=mask, other=0.0)
        mn = tl.maximum(m, tl.max(pm, axis=1))
        s = s * tl.exp2((m - mn) * LOG2E) + tl.sum(ps * tl.exp2((pm - mn[:, None]) * LOG2E), axis=1)
        m = mn
    tl.store(MF + offs_r, m, mask=rmask)
    tl.store(SF + offs_r, s, mask=rmask)


@triton.jit
def _norm_t_kernel(
    LOGT, MF, SF, OUT,
    M, N,
    MT: tl.constexpr, NTILE: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * MT + tl.arange(0, MT)
    offs_n = pid_n * NTILE + tl.arange(0, NTILE)
    mmask = offs_m < M
    nmask = offs_n < N

    src = LOGT + offs_n[:, None].to(tl.int64) * M + offs_m[None, :].to(tl.int64)
    # the staged logits are a single-use stream: keep them from displacing
    # anything in L2 (they are 33.5 MB against a 24 MB L2 anyway).
    g = tl.load(src, mask=nmask[:, None] & mmask[None, :], other=NEG_BIG,
                eviction_policy="evict_first")
    mrow = tl.load(MF + offs_m, mask=mmask, other=0.0)
    srow = tl.load(SF + offs_m, mask=mmask, other=1.0)

    gt = tl.trans(g)                       # (MT, NTILE): m rows, n fast axis
    r = tl.exp2((gt - mrow[:, None]) * LOG2E) / srow[:, None]

    # 1R+1W mixed stream: evict_last on the store is the one measured win for
    # this shape on the A30 (experience:store-evict-last-mixed-stream@1).
    dst = OUT + offs_m[:, None].to(tl.int64) * N + offs_n[None, :].to(tl.int64)
    tl.store(dst, r, mask=mmask[:, None] & nmask[None, :], eviction_policy="evict_last")


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super(ModelNew, self).__init__()
        # Same RNG consumption/distribution as nn.Linear.reset_parameters, but as
        # raw parameters: nn.Linear itself is rejected by the HardGate.
        bound = in_features ** -0.5
        self.weight = nn.Parameter(
            torch.empty(out_features, in_features).uniform_(-bound, bound)
        )
        self.bias = nn.Parameter(torch.empty(out_features).uniform_(-bound, bound))

    def forward(self, x):
        w = self.weight
        b = self.bias
        M, K = x.shape
        N = w.shape[0]
        dev = x.device
        xt = torch.empty((K, M), device=dev, dtype=x.dtype)
        logt = torch.empty((N, M), device=dev, dtype=x.dtype)
        out = torch.empty((M, N), device=dev, dtype=x.dtype)
        nt = triton.cdiv(N, BLOCK_N)
        pm = torch.empty((M, nt), device=dev, dtype=torch.float32)
        ps = torch.empty((M, nt), device=dev, dtype=torch.float32)
        mf = torch.empty((M,), device=dev, dtype=torch.float32)
        sf = torch.empty((M,), device=dev, dtype=torch.float32)

        _transpose_mk_km_kernel[(triton.cdiv(M, BT), triton.cdiv(K, BT))](
            x, xt, M, K, x.stride(0), x.stride(1),
            BT=BT, EVEN=(M % BT == 0 and K % BT == 0),
            num_warps=4, num_stages=1,
        )
        _gemm_gelu_logits_t_kernel[(triton.cdiv(M, BLOCK_M) * nt,)](
            xt, w, b, logt, pm, ps,
            M, N, K,
            xt.stride(0), xt.stride(1),
            w.stride(0), w.stride(1),
            b.stride(0),
            nt,
            BM=BLOCK_M, BN=BLOCK_N, BK=BLOCK_K,
            EVEN_M=(M % BLOCK_M == 0), EVEN_N=(N % BLOCK_N == 0), EVEN_K=(K % BLOCK_K == 0),
            num_warps=NUM_WARPS, num_stages=NUM_STAGES,
        )
        _fold_partials_kernel[(triton.cdiv(M, ROWS),)](
            pm, ps, mf, sf,
            M, nt,
            ROWS=ROWS, FOLD=FOLD,
            num_warps=4, num_stages=1,
        )
        _norm_t_kernel[(triton.cdiv(M, MT), triton.cdiv(N, NTILE))](
            logt, mf, sf, out,
            M, N,
            MT=MT, NTILE=NTILE,
            num_warps=4, num_stages=1,
        )
        return out
