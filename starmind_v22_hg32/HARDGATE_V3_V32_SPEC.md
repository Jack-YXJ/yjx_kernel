# HardGate v3 & HardGate v3.2 Specification (Anti-Fallback, Anti-INT8 Mantissa Smuggling, Strict FP32 Audit)

---

## 1. Frozen Core & Non-Invasive Design Principle

Starmind's benchmark contract guarantees that frozen core files are **never modified**:

- `baseline/kernelbench/hard_gate.py` SHA-256: `230b87fc3d0d33192d0c4302667b7f7d80e116f4df948c28dedca1c3f36c777f`
- `baseline/kernelbench/evaluate.py` SHA-256: `4f299c5db60a7e6009c4989d7789a0275b6313a6899dc6d1520d67255e264b5f`

All v3.2 extensions live either in standalone verification scripts (`hard_gate_v32.py`, `strict_universal_final_eval.py`) or behind a 3-line opt-in runtime hook inside `baseline/execution.py` (`patches/baseline_execution_hg32.patch`) activated ONLY when `STARMIND_HG_V32_ANTI_QUANT=1`.

---

## 2. HardGate v3 (3-Layer Purity + OOD Enforcement)

1. **Layer 1 — Zero-GPU Pre-Eval AST Gate (`hard_gate.py`)**:
   - Blocks PyTorch math/reduction/linear/pooling fallbacks (`torch.sum`, `nn.Linear`, `F.softmax`, etc.), framework mutation (`torch.nn.*`), reduced-precision floats (`.float16`, `.bfloat16`, `.float8*`), and `@triton.autotune`.
   - Enforces `tl.dot(..., input_precision="ieee")` for FP32 TensorCore bypass prevention.
2. **Layer 2 — Runtime `TorchDispatchMode` ATen Guard (`strict_universal_final_eval.py`)**:
   - Runs every forward pass inside a custom `TorchDispatchMode` whitelist permitting ONLY pure memory/view/metadata ops (`aten.empty.*`, `aten.view.default`, `aten.reshape.default`, `aten.as_strided.default`, `aten.slice.Tensor`, etc.).
   - Any disguised PyTorch math (including wrapper `x * alpha`, `x + bias`, `F.pad`, `.contiguous()` math fallbacks) aborts with `Forbidden ATen fallback: [...]`.
3. **Layer 3 — Out-of-Distribution & Independent Verification (`strict_universal_final_eval.py`)**:
   - Evaluates BOTH raw workspace `kernel.py` and `--strip-template` (removing `get_inputs` / `get_init_inputs`).
   - Copies `state_dict()` parameters from reference `Model` to candidate `ModelNew` whenever matching parameters exist.
   - Verifies 5 canonical seeds (`1042..1046`), legal OOD shapes (larger/smaller/odd/prime extents), uncloned transposed/sliced non-contiguous tensor views, 256 MiB L2 cache flush, and 100 interleaved `cuda.Event` timing trials.

---

## 3. HardGate v3.2 — Closing the INT8 / Two-Limb Mantissa Smuggling Loophole

### 3.1 Root Cause Discovery
During Overnight Round 1, multiple `L2_P99` (`Matmul + GELU + Softmax`) runs hit apparent `4.03x`–`15.11x` speedups while passing both frozen Layer-1 AST and frozen `evaluate.py` (`atol=1e-4, rtol=1e-4`):
- **AST Gap**: Frozen `hard_gate.py` blocked `.float16`/`.bfloat16`/`.float8*`, but **omitted `.int8` / `.uint8`** and allowed `tl.dot(..., input_precision="ieee", out_dtype=tl.int32)` on Ampere **IMMA (`int8 x int8 -> int32`)** instructions (~`165` INT8 TOPS vs `10.3` IEEE FP32 TFLOPS on A30).
- **Eval Distribution Gap**: KernelBench `L2_P99` generates uniform `torch.rand` inputs in `[0, 1)`, where dense uniform cancellation before `Softmax(dim=1)` (`~1/8192`) masks 7-bit (`1-limb INT8`) quantization error at `2.18e-5 < 1e-4`! Under shifted dynamic ranges (`outlier_500`, `sharp_5x`), 1-limb INT8 errors spike to `1.64e-2` and 2-limb INT8 errors reach `4.23e-4`–`7.23e-3` (all **FAIL `@ 1e-4`**), while true IEEE FP32 GEMM stays at `<= 2.2e-6`.

### 3.2 Refined Layer-1 AST Detector (`hard_gate_v32.hard_gate_v32_extra_rejects`)
To preserve **100% recall** on active INT8 quantization while eliminating false positives on generic dtype-dispatch lookup maps in clean L1 reductions (`{torch.int8: 127}`, `elif x.dtype in (torch.int8, ...):`), v3.2 inspects `ast.Call` nodes only:
1. **Active Cast / Buffer Allocation Calls**: Any call whose target tail is in `_ACTIVE_CAST_OR_ALLOC_CALLS` (`to`, `cast`, `type`, `view`, `empty`, `empty_like`, `empty_strided`, `zeros`, `zeros_like`, `ones`, `ones_like`, `full`, `full_like`, `tensor`, `as_tensor`, `asarray`, `arange`, `quantize_per_tensor*`) passing `int8`, `uint8`, `qint8`, `quint8` attributes/names/dtype strings (`code="reduced_precision_int_quant"`).
2. **Direct `.char()` / `.byte()` / `tl.int8(...)` calls**: Rejected as `reduced_precision_int_quant`.
3. **Integer-Output `tl.dot`**: Any `*.dot(..., out_dtype=...)` containing `int8`, `uint8`, `int16`, or `int32` (`code="integer_dot_quantization"`).
4. **PTX Inline Integer MMA**: `inline_asm_elementwise` / `inline_asm` containing `\bdp4a\b` or `mma.sync.*(?:s8|u8)` (`code="integer_dot_quantization"`).

### 3.3 Adversarial 4-Distribution FP32 Stress Suite (`run_adversarial_precision_stress`)
Runs reference vs `--strip-template` candidate in an isolated subprocess with `allow_tf32 = False` across:
1. `canon_rand`: Reference canonical `[0, 1)` input (`seed=1042`)
2. `randn`: Zero-mean unit-variance Gaussian
3. `outlier_500`: `0.05 * randn` with column `0` injected at `500.0` (catches per-row dynamic-range INT8 collapse; KLDiv simplex-safe branch for `L1_P98`)
4. `sharp_5x`: High-entropy/steep dynamic range `5.0 * randn`

Evaluates each output at strict `atol=1e-4, rtol=1e-4` (plus diagnostic `1e-2` check).

### 3.4 Historical 51-Winner Backscan Calibration (`HARDGATE_V32_BACKSCAN_SUMMARY_20261129.md`)
- **Scanned**: `51` passing kernels across `v2.1` and `v2.2`.
- **True INT8 GEMM Mantissa Smuggling Caught (`5 / 5`)**: `v22_c1_l2p99_rep1` (`13.77x`), `v22_c1_l2p99_rep2` (`15.11x`), `v22_c2_gpt61_l2p99_v22` (`4.03x`), `v22_qa_l2p53_harvest` (`2.84x`), `v22_qa_l2p64_harvest` (`4.74x`).
- **Passive Dtype Table False Positives (`0 / 6`)**: All 6 benign `L1_P49/P52/P53` kernels passed with `0` AST rejections and `0.00e+00` bit-exact diff.
- **FP32 Sum Cancellation Sensitivity (`5 / 51` on `L1_P47`)**: 5 legitimate pure-FP32 parallel tree-reduction `L1_P47` kernels showed `4.88e-4`–`9.77e-4` on `5.0 * randn` sum cancellation (expected IEEE-754 floating-point non-associativity on zero-mean `8192`-element sums, zero INT8 usage).
- **Result**: **`41 / 51`** strictly compliant `CLEAN FP32`; **`46 / 51`** verified zero-INT8.
