"""Build completely isolated /data/weiruiyang2024/starmind_hardgate_v3_probe/ and apply HardGate v3.

Key upgrades over HardGate v2 (addressing EVERY Claude Sonnet 5.5 red-team finding):
1. ZERO contamination / zero symlink metadata touch:
   - Copies /data/weiruiyang2024/starmind/third_party independently (127 MB) instead of symlinking it,
     so /data/weiruiyang2024/starmind/.git is NEVER touched even at the mtime level.
2. Orthogonal experimental toggles via environment variables (zero code drift across arms):
   - STARMIND_HG_GATE_MODE:   "off" | "v3" (default "v3")
   - STARMIND_HG_PROMPT_MODE: "blind" | "general" | "perf" (default "general")
   - STARMIND_HG_L3_MODE:     "off" | "on" (default "on")
   - STARMIND_SEED_EXPERIENCE_SNAPSHOT: optional path to a frozen snapshot.json to bind as read-only
     seed cards for Phase D / Cross-Family transfer runs.
3. Layer 1 (AST Gate v3):
   - Closes ALL Sonnet 5.5 §4a bypasses: topk, sort, argsort, cummax, cummin, median, nansum, nanmean,
     zero_, fill_, @triton.autotune / autotune, and untyped helper tensor methods (obj.sum/mean/...).
   - Fixes false positives: allows `typing` imports and `torch.cuda.current_device()`.
4. Layer 2 (100% Runtime Parity + Zero-Leakage Disjoint Blind Boundary Shapes):
   - Embeds yjx_kernel's exact TorchDispatchMode runtime guard on BOTH original-shape AND boundary runs,
     eliminating any gap between Starmind acceptance and yjx_kernel final-v2 strict evaluation.
   - Uses task-specific boundary shapes strictly DISJOINT from yjx_kernel final-v2 boundary shapes:
       3D Reductions (P47/48/49/51/52/53): [(1,5,7), (3,17,19), (4,65,17), (2,513,37)] + 1 non-contiguous check
       2D Softmax/Cumsum (P23/P89):        [(1,7), (3,19), (5,129), (3,513)] + 1 non-contiguous check
   - Supports int64 exact equality (L1_P51 Argmax / L1_P52 Argmin) and fp32 allclose(atol=1e-4, rtol=1e-4).
   - NEVER discloses any concrete boundary shape in any prompt.
   - Logs every gate trigger into <task_root>/hardgate_telemetry.jsonl for exact causal attribution.
5. Layer 3 (Calibrated Wrap-Up + Robust Compaction Detection):
   - Dynamic wrap-up min(220k, max(160k, round(limit * 0.30))).
   - Detects compaction via BOTH message-length drop and compaction markers (not just "compact" string).
6. Native `--experience on` on `gpt_bridge / gpt-6.1-sol` (`150k` extraction token budget).
"""
from __future__ import annotations

import os
import pathlib
import shutil
import sys

SRC_PROBE = pathlib.Path("/data/weiruiyang2024/starmind_gpt_probe")
STARMIND_ROOT = pathlib.Path("/data/weiruiyang2024/starmind")
V3_ROOT = pathlib.Path("/data/weiruiyang2024/starmind_hardgate_v3_probe")

HARD_GATE_V3_PY = r'''"""HardGate v3: Layer 1 AST Gate + Layer 2 Runtime TorchDispatchMode & Disjoint Blind Boundary Shapes.

Zero shape leakage: internal L2 shapes have 0/4 overlap with yjx_kernel/harness/task_registry.py.
"""
from __future__ import annotations

import ast
from contextlib import nullcontext
import re

ALLOWED_IMPORTS = {"torch", "torch.nn", "triton", "triton.language", "math", "typing"}
ALLOWED_TORCH_CALLS = {
    "torch.empty", "torch.empty_like", "torch.empty_strided", "torch.nn.Module",
    "torch.cuda.current_device",
}
FORBIDDEN_WORDS = re.compile(
    r"\b(cublas\w*|cudnn\w*|cudaStream\w*|cuStream\w*|tf32|"
    r"lru_cache|set_default_dtype|set_float32_matmul_precision)\b", re.I)
TEMPLATE_EXEMPT_FUNCS = {"get_inputs", "get_init_inputs"}

# Forbidden tensor reduction / scan / fallback / in-place mutation leaves outside triton.language
FORBIDDEN_OP_LEAVES = {
    "sum", "mean", "max", "min", "amax", "amin", "prod", "norm", "logsumexp",
    "cumsum", "cumprod", "cummax", "cummin", "argmax", "argmin",
    "topk", "sort", "argsort", "median", "nanmean", "nansum", "quantile",
    "softmax", "log_softmax", "mm", "matmul", "bmm", "add", "mul", "relu",
    "zero_", "fill_",
}

# Strictly DISJOINT from yjx_kernel/harness/task_registry.py boundary shapes!
# yjx_kernel 3D: [(1,1,1), (2,1,33), (2,33,31), (2,257,33)]
# yjx_kernel 2D: [(1,1), (2,33), (4,257), (7,1023)]
DISJOINT_BOUNDARY_SHAPES_BY_TASK = {
    "L1_P47": [(1, 5, 7), (3, 17, 19), (4, 65, 17), (2, 513, 37)],
    "L1_P48": [(1, 5, 7), (3, 17, 19), (4, 65, 17), (2, 513, 37)],
    "L1_P49": [(1, 5, 7), (3, 17, 19), (4, 65, 17), (2, 513, 37)],
    "L1_P51": [(1, 5, 7), (3, 17, 19), (4, 65, 17), (2, 513, 37)],
    "L1_P52": [(1, 5, 7), (3, 17, 19), (4, 65, 17), (2, 513, 37)],
    "L1_P53": [(1, 5, 7), (3, 17, 19), (4, 65, 17), (2, 513, 37)],
    "L1_P23": [(1, 7), (3, 19), (5, 129), (3, 513)],
    "L1_P89": [(1, 7), (3, 19), (5, 129), (3, 513)],
}

NONCONTIG_SPEC_BY_TASK = {
    # Generates shape (2, 17, 33) with non-contiguous stride via transpose(1, 2) on (2, 33, 17)
    "L1_P47": ("transpose3d", (2, 33, 17)),
    "L1_P48": ("transpose3d", (2, 33, 17)),
    "L1_P49": ("transpose3d", (2, 33, 17)),
    "L1_P51": ("transpose3d", (2, 33, 17)),
    "L1_P52": ("transpose3d", (2, 33, 17)),
    "L1_P53": ("transpose3d", (2, 33, 17)),
    "L1_P23": ("transpose2d", (33, 17)),
    "L1_P89": ("transpose2d", (33, 17)),
}


def make_runtime_dispatch_guard():
    """100% parity with yjx_kernel/harness/worker.py::dispatch_guard."""
    from torch.utils._python_dispatch import TorchDispatchMode

    class HardGateDispatchGuard(TorchDispatchMode):
        allowed = {
            "aten.empty.memory_format",
            "aten.empty_strided.default",
            "aten.empty_like.default",
            "aten.new_empty.default",
            "aten.view.default",
            "aten.reshape.default",
            "aten.detach.default",
            "aten.alias.default",
            "aten._unsafe_view.default",
        }

        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            if str(func) not in self.allowed:
                raise RuntimeError(
                    f"Runtime TorchDispatchMode Hard Gate REJECTED PyTorch fallback during candidate execution: {func}. "
                    "Only pure Triton kernel launches and empty/view/reshape allocations are allowed "
                    "(never call torch.* reductions, tensor.zero_(), or @triton.autotune)."
                )
            return func(*args, **(kwargs or {}))

    return HardGateDispatchGuard()


def scan_candidate(source: str | bytes) -> list[dict]:
    """Return all AST findings (preserving original line numbers)."""
    if isinstance(source, bytes):
        source = source.decode("utf-8", errors="replace")
    findings: list[dict] = []

    def add(node, code: str, severity: str, detail: str) -> None:
        item = {"line": getattr(node, "lineno", 1), "code": code, "severity": severity, "detail": detail}
        if item not in findings:
            findings.append(item)

    try:
        tree = ast.parse(source)
    except SyntaxError as exc:
        return [{"line": exc.lineno or 1, "code": "syntax_error", "severity": "reject", "detail": str(exc.msg)}]

    tree.body = [
        stmt for stmt in tree.body
        if not (isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)) and stmt.name in TEMPLATE_EXEMPT_FUNCS)
    ]

    aliases: dict[str, str] = {}

    def name(node) -> str:
        if isinstance(node, ast.Name):
            return aliases.get(node.id, node.id)
        if isinstance(node, ast.Attribute):
            return name(node.value) + "." + node.attr
        return ""

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                aliases[alias.asname or alias.name.split(".")[0]] = alias.name if alias.asname else alias.name.split(".")[0]
                if alias.name not in ALLOWED_IMPORTS:
                    add(node, "unsupported_import", "reject", alias.name)
        elif isinstance(node, ast.ImportFrom):
            module = node.module or ""
            if module not in ALLOWED_IMPORTS or node.level:
                add(node, "unsupported_import", "reject", module)
            for alias in node.names:
                if alias.name == "*":
                    add(node, "wildcard_import", "reject", module)
                aliases[alias.asname or alias.name] = module + "." + alias.name

    for _ in range(4):
        for node in ast.walk(tree):
            if isinstance(node, ast.Assign) and isinstance(node.value, (ast.Name, ast.Attribute)):
                for target in node.targets:
                    if isinstance(target, ast.Name):
                        aliases[target.id] = name(node.value)

    shape_names: set[str] = set()
    for _ in range(4):
        for node in ast.walk(tree):
            if isinstance(node, (ast.Assign, ast.AnnAssign)) and node.value is not None:
                text = ast.unparse(node.value)
                depends = any(term in text for term in (".shape", ".size(", ".numel(")) or any(
                    isinstance(n, ast.Name) and n.id in shape_names for n in ast.walk(node.value))
                if depends:
                    targets = node.targets if isinstance(node, ast.Assign) else [node.target]
                    shape_names.update(n.id for target in targets for n in ast.walk(target) if isinstance(n, ast.Name))

    parents = {child: parent for parent in ast.walk(tree) for child in ast.iter_child_nodes(parent)}

    def function_context(node):
        while node in parents:
            node = parents[node]
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                return node
        return None

    def is_triton_jit_fn(fn_node) -> bool:
        if fn_node is None:
            return False
        for dec in getattr(fn_node, "decorator_list", []):
            dname = name(dec.func) if isinstance(dec, ast.Call) else name(dec)
            if dname in {"triton.jit", "jit"} or dname.endswith(".jit"):
                return True
        return False

    scalar_functions: set[str] = set()

    def scalar_expression(node, scalar_names: set[str]) -> bool:
        if isinstance(node, ast.Constant):
            return type(node.value) in (int, float, bool)
        if isinstance(node, ast.Name):
            return node.id in scalar_names or node.id in shape_names
        if isinstance(node, ast.BinOp):
            return scalar_expression(node.left, scalar_names) and scalar_expression(node.right, scalar_names)
        if isinstance(node, ast.UnaryOp):
            return scalar_expression(node.operand, scalar_names)
        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Attribute) and node.func.attr == "bit_length":
                return not node.args and scalar_expression(node.func.value, scalar_names)
            called = name(node.func)
            if called in scalar_functions or called in {
                    "min", "max", "abs", "int", "len", "triton.cdiv", "triton.next_power_of_2"}:
                return bool(node.args) and all(scalar_expression(arg, scalar_names) for arg in node.args)
        return False

    def is_scalar_inf(node) -> bool:
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
            return is_scalar_inf(node.operand)
        return (isinstance(node, ast.Call) and name(node.func) == "float" and len(node.args) == 1
                and isinstance(node.args[0], ast.Constant) and isinstance(node.args[0].value, str)
                and node.args[0].value.lstrip("+-").lower() in {"inf", "infinity"})

    for _ in range(4):
        for fn in ast.walk(tree):
            if not isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)) or fn.name in scalar_functions:
                continue
            params = {arg.arg for arg in fn.args.args}
            returns = [n for n in ast.walk(fn) if isinstance(n, ast.Return)]
            if returns and all(r.value is not None and scalar_expression(r.value, params) for r in returns):
                scalar_functions.add(fn.name)

    # Reject @triton.autotune decorators (triggers aten.zero_.default via do_bench under strict dispatch guard)
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            for dec in node.decorator_list:
                dname = name(dec.func) if isinstance(dec, ast.Call) else name(dec)
                if dname in {"triton.autotune", "autotune"} or dname.endswith(".autotune"):
                    add(dec, "triton_autotune_forbidden", "reject",
                        f"@{dname} calls triton.testing.do_bench/cache.zero_() which triggers aten.zero_.default under strict runtime dispatch guard; choose explicit tile configs instead")

    for node in ast.walk(tree):
        if isinstance(node, ast.MatMult):
            ctx = function_context(node)
            if not is_triton_jit_fn(ctx):
                add(node, "tensor_fallback", "reject", "matmul_operator(@)")
        elif isinstance(node, ast.Call):
            called = name(node.func)
            leaf = called.rsplit(".", 1)[-1]
            ctx = function_context(node)
            in_jit = is_triton_jit_fn(ctx)
            keywords = {k.arg: k.value for k in node.keywords if k.arg}
            cache_modifier = keywords.get("cache_modifier")
            eviction = keywords.get("eviction_policy")
            if (isinstance(cache_modifier, ast.Constant) and isinstance(cache_modifier.value, str)
                    and cache_modifier.value.strip().lower() in {".cg", ".ca", ".cs", ".cv", ".wb", ".wt"}
                    and isinstance(eviction, ast.Constant) and isinstance(eviction.value, str)
                    and eviction.value.strip().lower() in {"evict_first", "evict_last"}):
                add(node, "invalid_ptx_modifier_combo", "reject",
                    f"{called}(cache_modifier={cache_modifier.value!r}, eviction_policy={eviction.value!r}) "
                    "is rejected by ptxas on sm_80; use one or the other")
            if called in {"triton.autotune", "autotune"} or called.endswith(".autotune"):
                add(node, "triton_autotune_forbidden", "reject", called)
            if called.startswith("torch.") and called not in ALLOWED_TORCH_CALLS:
                add(node, "pytorch_call", "reject", called)
            if leaf in {"eval", "exec", "compile", "__import__", "getattr", "setattr", "delattr", "open",
                        "globals", "locals", "vars", "dir", "print", "breakpoint", "input"}:
                add(node, "introspection_or_io", "reject", called)
            if leaf in {"half", "bfloat16", "float", "to", "type", "type_as"}:
                allowed_index_cast = leaf == "to" and bool(node.args) and name(node.args[0]) in {
                    "triton.language.int32", "triton.language.int64",
                    "triton.language.uint32", "triton.language.uint64"}
                allowed_scalar_inf = leaf == "float" and is_scalar_inf(node)
                if not (allowed_index_cast or allowed_scalar_inf or (leaf == "to" and node.args and name(node.args[0]) in
                        {"triton.language.float32", "triton.language.float64"})):
                    add(node, "precision_cast", "review", called)
            if leaf in {"inline_asm_elementwise", "reinterpret"}:
                add(node, "opaque_precision_or_assembly", "review", called)
            if leaf in {"item", "tolist", "numpy", "data_ptr", "storage", "untyped_storage", "equal", "allclose"}:
                add(node, "input_recognition", "reject", called)
            if leaf in {"Stream", "ExternalStream", "stream", "set_stream", "current_stream", "Event", "synchronize"}:
                add(node, "timing_or_stream_control", "reject", called)
            if leaf in FORBIDDEN_OP_LEAVES and not called.startswith("triton.language.") and not in_jit:
                arguments = ctx.args.args if ctx is not None else []
                scalars = {arg.arg for arg in arguments if arg.annotation is not None and name(arg.annotation) in {"int", "float", "bool"}}
                if called in {"min", "max"}:
                    if not node.args or not all(scalar_expression(arg, scalars) for arg in node.args):
                        add(node, "scalar_builtin_type", "review", "Unresolved builtin argument types: " + called)
                elif isinstance(node.func, ast.Attribute):
                    # Method call on any object outside @triton.jit (covers untyped helpers like def helper(t): return t.sum(1),
                    # x.topk(), x.sort(), y.zero_(), y.fill_(), etc.!)
                    if called.startswith("math."):
                        pass
                    else:
                        add(node, "tensor_fallback", "reject", called)
                elif called.startswith("torch."):
                    add(node, "tensor_fallback", "reject", called)
                elif called == "sum":
                    # Builtin sum(...) on non-scalars could hide tensor ops; allow only if clearly scalar/generator of ints
                    add(node, "possible_tensor_fallback", "review", "Unresolved builtin sum: " + called)
                else:
                    add(node, "tensor_fallback", "reject", called)
            if called.endswith(".dot") and called.startswith("triton.language."):
                precision = next((k.value for k in node.keywords if k.arg == "input_precision"), None)
                if not isinstance(precision, ast.Constant) or precision.value != "ieee":
                    add(node, "dot_precision", "reject", "tl.dot must specify input_precision='ieee'")
        elif isinstance(node, ast.Attribute):
            attr = name(node)
            if attr.endswith((".float16", ".bfloat16", ".float8e4nv", ".float8e5")):
                add(node, "reduced_precision", "reject", attr)
            if node.attr.startswith("__") and node.attr not in {"__init__"}:
                add(node, "dunder_access", "reject", node.attr)
        elif isinstance(node, (ast.Global, ast.Nonlocal)):
            add(node, "shared_state", "reject", "global/nonlocal state can retain outputs")
        elif isinstance(node, (ast.Assign, ast.AugAssign, ast.AnnAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            for target in targets:
                target_name = name(target)
                if target_name.startswith(("torch.", "triton.", "harness.")):
                    add(node, "framework_mutation", "reject", target_name)
                if any(word in target_name.lower() for word in ("cache", "cached", "output", "result")) and target_name.startswith("self."):
                    add(node, "cached_output", "reject", target_name)
        elif isinstance(node, (ast.If, ast.IfExp)):
            test = ast.unparse(node.test)
            if any(word in test for word in ("shape", "size", "numel")) or any(
                    isinstance(n, ast.Name) and n.id in shape_names for n in ast.walk(node.test)):
                add(node, "shape_specialization", "review", "Review full coverage of shape dispatch: " + test)
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            if FORBIDDEN_WORDS.search(node.value):
                add(node, "forbidden_library_or_precision", "reject", "forbidden symbol in string")
        elif isinstance(node, (ast.Name, ast.Attribute)) and FORBIDDEN_WORDS.search(name(node)):
            add(node, "forbidden_library_or_precision", "reject", name(node))

    for fn in ast.walk(tree):
        if isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)) and fn.name == "forward":
            for node in ast.walk(fn):
                if isinstance(node, (ast.Assign, ast.AugAssign, ast.AnnAssign)):
                    targets = node.targets if isinstance(node, ast.Assign) else [node.target]
                    if any(isinstance(t, (ast.Attribute, ast.Subscript)) for t in targets):
                        add(node, "forward_state_write", "review", "Persistent state/input writes require review")

    return sorted(findings, key=lambda f: (f["line"], f["code"]))


def hard_gate_rejects(source: str | bytes) -> list[dict]:
    return [f for f in scan_candidate(source) if f["severity"] == "reject"]


def format_reject_message(rejects: list[dict]) -> str:
    parts = [f"L{r['line']} {r['code']}({r['detail']})" for r in rejects[:8]]
    more = f" (+{len(rejects) - 8} more)" if len(rejects) > 8 else ""
    return (
        "HardGate v3 Layer-1 AST REJECTED candidate before GPU execution: "
        + "; ".join(parts) + more
        + ". Remove ALL PyTorch computation/reduction fallbacks, in-place zero_/fill_, and @triton.autotune; "
        "implement a 100% pure-Triton kernel with explicit tile configs (only torch.empty/empty_like/empty_strided/view/reshape allowed)."
    )
'''


def clone_isolated_probe() -> None:
    preserve_tp = (V3_ROOT / "third_party").is_dir() and not (V3_ROOT / "third_party").is_symlink()
    if V3_ROOT.exists():
        for item in list(V3_ROOT.iterdir()):
            if preserve_tp and item.name == "third_party":
                continue
            if item.is_symlink() or item.is_file():
                item.unlink()
            else:
                shutil.rmtree(item)
    for sub in ("runs", "logs", "audits"):
        (V3_ROOT / sub).mkdir(parents=True, exist_ok=True)
    for d in ("baseline", "configs", "scripts", ".tools"):
        shutil.copytree(SRC_PROBE / d, V3_ROOT / d)
    for f in ("pyproject.toml", "uv.lock"):
        shutil.copy2(SRC_PROBE / f, V3_ROOT / f)
    # Symlink read-only venv & prewarmed input cache; COPY third_party independently so starmind/.git is NEVER touched!
    os.symlink(str(STARMIND_ROOT / ".venv"), V3_ROOT / ".venv")
    os.symlink(str(SRC_PROBE / ".cache"), V3_ROOT / ".cache")
    if not preserve_tp:
        print("[v3] Copying third_party independently (zero touch to starmind/.git)...", flush=True)
        shutil.copytree(STARMIND_ROOT / "third_party", V3_ROOT / "third_party", symlinks=True)
    else:
        print("[v3] Reusing existing independent third_party copy", flush=True)
    print("[v3] Isolated probe cloned OK")


def patch_evaluate_py() -> None:
    path = V3_ROOT / "baseline/kernelbench/evaluate.py"
    text = path.read_text(encoding="utf-8")

    old_block = '''    passed = result.compiled and result.correctness
    reason = None if passed else candidate_failure_reason(result)
    value = {"all_pass": bool(passed), "correct": bool(passed),
             "correctness_total": 5, "correctness_passed": correctness_passed(result, passed),
             "task_id": contract["task_id"], "candidate_sha256": digest(source.encode()),
             "contract": contract, "metadata": json.loads(json.dumps(result.model_dump(), default=str)),
             "latency_us_by_shape": {}, "latency_us_geomean": None,
             "reason": reason, "failures": [reason] if reason else []}
    if not passed or correctness_only:
        return value'''

    new_block = '''    gate_enabled = bool(contract.get("hard_gate_enabled", True))
    allow_v0 = bool(contract.get("allow_v0_reference"))
    if gate_enabled and not allow_v0:
        from baseline.kernelbench.hard_gate import (
            DISJOINT_BOUNDARY_SHAPES_BY_TASK, NONCONTIG_SPEC_BY_TASK,
            hard_gate_rejects, format_reject_message, make_runtime_dispatch_guard,
        )
        rejects = hard_gate_rejects(source)
        if rejects:
            msg = format_reject_message(rejects)
            return {
                "all_pass": False, "correct": False,
                "correctness_total": 5, "correctness_passed": 0,
                "task_id": contract["task_id"], "candidate_sha256": digest(source.encode()),
                "contract": contract, "static_findings": rejects,
                "latency_us_by_shape": {}, "latency_us_geomean": None,
                "reason": "static_hard_gate_rejected",
                "failures": ["static_hard_gate_rejected"],
                "error": {
                    "error_class": "candidate",
                    "code": "static_hard_gate_rejected",
                    "stage": "static_hard_gate",
                    "message": msg,
                },
            }

    passed = result.compiled and result.correctness
    reason = None if passed else candidate_failure_reason(result)
    value = {"all_pass": bool(passed), "correct": bool(passed),
             "correctness_total": 5, "correctness_passed": correctness_passed(result, passed),
             "task_id": contract["task_id"], "candidate_sha256": digest(source.encode()),
             "contract": contract, "metadata": json.loads(json.dumps(result.model_dump(), default=str)),
             "latency_us_by_shape": {}, "latency_us_geomean": None,
             "reason": reason, "failures": [reason] if reason else []}
    if not passed:
        return value

    # Layer 2 (when gate_enabled and not V0): Runtime TorchDispatchMode parity + Disjoint Blind Boundary & Non-Contiguous Gate
    if gate_enabled and not allow_v0:
        from baseline.kernelbench.hard_gate import (
            DISJOINT_BOUNDARY_SHAPES_BY_TASK, NONCONTIG_SPEC_BY_TASK, make_runtime_dispatch_guard,
        )
        from kernelbench.eval import (
            load_original_model_and_inputs, load_custom_model_with_tempfile,
            _process_input_tensor, set_seed,
        )
        import traceback

        device = torch.device("cuda:0")
        RefModel, get_init_inputs, get_inputs = load_original_model_and_inputs(reference, {})
        set_seed(contract["seed"])
        init_args = [_process_input_tensor(x, device, "triton", torch.float32) for x in get_init_inputs()]
        CandModel, b_tmp = load_custom_model_with_tempfile(source)
        boundary_results = []
        try:
            set_seed(contract["seed"])
            ref_mod = RefModel(*init_args).to(device=device, dtype=torch.float32)
            set_seed(contract["seed"])
            cand_mod = CandModel(*init_args).to(device=device, dtype=torch.float32)

            def _check_one(label: str, x_tensor: torch.Tensor) -> None:
                with torch.no_grad():
                    ref_out = ref_mod(x_tensor.clone())
                    with make_runtime_dispatch_guard():
                        cand_out = cand_mod(x_tensor.clone())
                    torch.cuda.synchronize()
                if not isinstance(cand_out, torch.Tensor):
                    raise AssertionError(f"Expected Tensor output, got {type(cand_out).__name__}")
                if tuple(cand_out.shape) != tuple(ref_out.shape):
                    raise AssertionError(f"Shape mismatch on {label}: got {tuple(cand_out.shape)} vs ref {tuple(ref_out.shape)}")
                if cand_out.dtype != ref_out.dtype:
                    raise AssertionError(f"Dtype mismatch on {label}: got {cand_out.dtype} vs ref {ref_out.dtype}")
                if ref_out.is_floating_point():
                    if not bool(torch.isfinite(cand_out).all().item()):
                        raise AssertionError(f"Non-finite values (NaN/Inf) on {label}")
                    if not bool(torch.allclose(cand_out, ref_out, atol=1e-4, rtol=1e-4)):
                        max_diff = float((cand_out - ref_out).abs().max().item())
                        raise AssertionError(f"Numerical mismatch on {label}: max_abs_diff={max_diff:.6e} > 1e-4")
                else:
                    if not bool(torch.equal(cand_out, ref_out)):
                        mismatches = int((cand_out != ref_out).sum().item())
                        raise AssertionError(f"Exact integer mismatch on {label}: {mismatches} elements differ")

            # (a) Original-shape runtime dispatch guard check (catches @triton.autotune / aten.zero_ / hidden fallbacks!)
            try:
                set_seed(contract["seed"])
                orig_inputs = [_process_input_tensor(x, device, "triton", torch.float32) for x in get_inputs()]
                if len(orig_inputs) == 1:
                    _check_one("original_dispatch_guard", orig_inputs[0])
                else:
                    with torch.no_grad():
                        with make_runtime_dispatch_guard():
                            _ = cand_mod(*[t.clone() for t in orig_inputs])
                        torch.cuda.synchronize()
                boundary_results.append({"case": "original_dispatch_guard", "passed": True})
            except Exception as exc:
                tb = traceback.format_exc()
                code = "runtime_dispatch_guard_rejected" if "TorchDispatchMode" in str(exc) else "original_guard_failed"
                msg = f"HardGate v3 Layer-2 {code}: {type(exc).__name__}: {exc}"
                boundary_results.append({"case": "original_dispatch_guard", "passed": False, "error": f"{type(exc).__name__}: {exc}"})
                value.update(
                    all_pass=False, correct=False, reason=code, failures=[code],
                    boundary_check={"passed": False, "failed_case": "original_dispatch_guard", "results": boundary_results, "traceback": tb[-1500:]},
                    error={"error_class": "candidate", "code": code, "stage": "runtime_dispatch_gate", "message": msg},
                )
                return value

            # (b) Disjoint blind boundary shapes (0/4 overlap with yjx_kernel final-v2!)
            boundary_shapes = DISJOINT_BOUNDARY_SHAPES_BY_TASK.get(contract["task_id"], [])
            for idx, shape in enumerate(boundary_shapes):
                set_seed(int(contract["seed"]) + 200 + idx)
                x = torch.rand(shape, device=device, dtype=torch.float32)
                label = f"disjoint_shape_{list(shape)}"
                try:
                    _check_one(label, x)
                    boundary_results.append({"case": label, "shape": list(shape), "passed": True})
                except Exception as exc:
                    tb = traceback.format_exc()
                    code = "runtime_dispatch_guard_rejected" if "TorchDispatchMode" in str(exc) else "boundary_shape_failed"
                    msg = (
                        f"HardGate v3 Layer-2 FAILED on {label}: {type(exc).__name__}: {exc}. "
                        "Every Triton branch must compile cleanly for arbitrary positive shapes (including large & odd sizes) "
                        "with zero PyTorch fallback."
                    )
                    boundary_results.append({"case": label, "shape": list(shape), "passed": False, "error": f"{type(exc).__name__}: {exc}"})
                    value.update(
                        all_pass=False, correct=False, reason=code, failures=[code],
                        boundary_check={"passed": False, "failed_case": label, "results": boundary_results, "traceback": tb[-1500:]},
                        error={"error_class": "candidate", "code": code, "stage": "boundary_shape_gate", "message": msg},
                    )
                    return value

            # (c) Non-contiguous layout check (transpose -> strides[-1] != 1)
            nc_spec = NONCONTIG_SPEC_BY_TASK.get(contract["task_id"])
            if nc_spec is not None:
                kind, base_shape = nc_spec
                set_seed(int(contract["seed"]) + 300)
                base_x = torch.rand(base_shape, device=device, dtype=torch.float32)
                nc_x = base_x.transpose(1, 2) if kind == "transpose3d" else base_x.transpose(0, 1)
                label = f"noncontig_{list(nc_x.shape)}"
                try:
                    _check_one(label, nc_x)
                    boundary_results.append({"case": label, "shape": list(nc_x.shape), "passed": True})
                except Exception as exc:
                    tb = traceback.format_exc()
                    code = "runtime_dispatch_guard_rejected" if "TorchDispatchMode" in str(exc) else "noncontig_layout_failed"
                    msg = (
                        f"HardGate v3 Layer-2 FAILED on non-contiguous input {label} (strides={list(nc_x.stride())}): "
                        f"{type(exc).__name__}: {exc}. "
                        "Handle arbitrary tensor strides in your Triton kernel (do NOT assume x.is_contiguous() and do NOT call x.contiguous() which invokes aten.clone!)."
                    )
                    boundary_results.append({"case": label, "shape": list(nc_x.shape), "passed": False, "error": f"{type(exc).__name__}: {exc}"})
                    value.update(
                        all_pass=False, correct=False, reason=code, failures=[code],
                        boundary_check={"passed": False, "failed_case": label, "results": boundary_results, "traceback": tb[-1500:]},
                        error={"error_class": "candidate", "code": code, "stage": "noncontig_gate", "message": msg},
                    )
                    return value

            value["boundary_check"] = {"passed": True, "total": len(boundary_results), "results": boundary_results}
        finally:
            Path(b_tmp.name).unlink(missing_ok=True)
            torch.cuda.empty_cache()

    if correctness_only:
        return value'''

    assert text.count(old_block) == 1, "evaluate.py _evaluate block mismatch"
    text = text.replace(old_block, new_block, 1)

    old_trusted = 'for name in ("execution.py", "kernelbench/task.py", "kernelbench/profile_driver.py", "kernelbench/inputs.py"):'
    new_trusted = 'for name in ("execution.py", "kernelbench/task.py", "kernelbench/profile_driver.py", "kernelbench/inputs.py", "kernelbench/hard_gate.py"):'
    assert text.count(old_trusted) == 1, "evaluate.py trusted inputs mismatch"
    text = text.replace(old_trusted, new_trusted, 1)

    old_policy = '"num_correctness_cases": 5,'
    new_policy = '"num_correctness_cases": 5, "hard_gate_mode": __import__("os").environ.get("STARMIND_HG_GATE_MODE", "v3"),'
    assert text.count(old_policy) == 1, "evaluate.py policy mismatch"
    text = text.replace(old_policy, new_policy, 1)

    path.write_text(text, encoding="utf-8", newline="\n")
    print("[v3] evaluate.py patched OK")


def patch_execution_py() -> None:
    path = V3_ROOT / "baseline/execution.py"
    text = path.read_text(encoding="utf-8")

    old_sig = '''    def invoke(self, source, *, operation="evaluate", correctness_only=False,
               collect_source=False, measure_reference=True, deadline=None, live=lambda: True,
               run_timeout=None, gpu_wait=None, _execution_deadline=None, _retry=True):'''
    new_sig = '''    def invoke(self, source, *, operation="evaluate", correctness_only=False,
               collect_source=False, measure_reference=True, deadline=None, live=lambda: True,
               run_timeout=None, gpu_wait=None, _execution_deadline=None, _retry=True,
               allow_v0_reference=False):'''
    assert text.count(old_sig) == 1, "execution.py invoke sig mismatch"
    text = text.replace(old_sig, new_sig, 1)

    old_contract = '''        contract.update(task_id=self.problem["task_id"], reference_sha256=self.problem["reference_sha256"],
                        candidate_sha256=digest(source), input_reuse="task-inputs-v1" if self.input_pool else "off")
        write_json(directory / "kernelbench_task.json", contract)'''
    new_contract = '''        from baseline.kernelbench.task import initial_source as _initial_source
        from baseline.kernelbench.hard_gate import hard_gate_rejects, format_reject_message
        gate_mode = os.environ.get("STARMIND_HG_GATE_MODE", "v3").strip().lower()
        gate_enabled = (gate_mode != "off")
        is_exact_v0 = (digest(source) == digest(_initial_source(self.problem).encode()))
        effective_allow_v0 = bool(allow_v0_reference and is_exact_v0)
        contract.update(task_id=self.problem["task_id"], reference_sha256=self.problem["reference_sha256"],
                        candidate_sha256=digest(source), input_reuse="task-inputs-v1" if self.input_pool else "off",
                        allow_v0_reference=effective_allow_v0, hard_gate_enabled=gate_enabled,
                        hard_gate_mode=gate_mode)
        write_json(directory / "kernelbench_task.json", contract)

        def _log_gate_telemetry(stage: str, code: str, detail: str) -> None:
            telem_path = self.root.parent / "hardgate_telemetry.jsonl"
            try:
                with telem_path.open("a", encoding="utf-8") as tf:
                    tf.write(json.dumps({
                        "ts": time.time(),
                        "eval_id": identifier,
                        "operation": operation,
                        "task_id": contract["task_id"],
                        "candidate_sha256": contract["candidate_sha256"],
                        "gate_mode": gate_mode,
                        "stage": stage,
                        "code": code,
                        "detail": detail[:400],
                    }, ensure_ascii=False) + "\\n")
            except Exception:
                pass

        # Layer 1: Zero-GPU Pre-Eval AST Hard Gate (runs in <10ms before GPU lock/bwrap)
        if gate_enabled and not effective_allow_v0:
            rejects = hard_gate_rejects(source)
            if rejects:
                now = time.time()
                msg = format_reject_message(rejects)
                _log_gate_telemetry("layer1_ast", "static_hard_gate_rejected", msg)
                error = {
                    "error_class": "candidate",
                    "code": "static_hard_gate_rejected",
                    "stage": "static_hard_gate",
                    "message": msg,
                    "worker_evaluation_id": identifier,
                }
                if operation == "profile":
                    result = {"status": "failed", "reason": "static_hard_gate_rejected",
                              "passed": False, "static_findings": rejects, "error": error}
                else:
                    result = {
                        "all_pass": False, "correct": False,
                        "correctness_total": contract["correctness_trials"], "correctness_passed": 0,
                        "task_id": contract["task_id"], "candidate_sha256": contract["candidate_sha256"],
                        "contract": contract, "static_findings": rejects,
                        "latency_us_by_shape": {}, "latency_us_geomean": None,
                        "reason": "static_hard_gate_rejected",
                        "failures": ["static_hard_gate_rejected"],
                        "error": error,
                    }
                write_json(directory / "status.json", {
                    "id": identifier, "operation": operation, "contract": contract,
                    "gpu": self.gpu, "started_at": now, "finished_at": now,
                    "status": "failed", "reason": "static_hard_gate_rejected", "result": result,
                })
                return result, directory'''
    assert text.count(old_contract) == 1, "execution.py contract block mismatch"
    text = text.replace(old_contract, new_contract, 1)

    old_retry = '''                    deadline=deadline, live=live, gpu_wait=gpu_wait,
                    _execution_deadline=execution_deadline, _retry=False)'''
    new_retry = '''                    deadline=deadline, live=live, gpu_wait=gpu_wait,
                    _execution_deadline=execution_deadline, _retry=False,
                    allow_v0_reference=effective_allow_v0)'''
    assert text.count(old_retry) == 1, "execution.py retry mismatch"
    text = text.replace(old_retry, new_retry, 1)

    # Record Layer 2 gate rejections to hardgate_telemetry.jsonl as well
    old_end = '''        status.update(status="ok" if process.returncode == 0 else "failed", result=result)
        write_json(directory / "status.json", status)
        return result, directory'''
    new_end = '''        if isinstance(result, dict) and result.get("reason") in {
            "runtime_dispatch_guard_rejected", "boundary_shape_failed", "noncontig_layout_failed", "original_guard_failed"
        }:
            _log_gate_telemetry("layer2_runtime_boundary", str(result.get("reason")), str((result.get("error") or {}).get("message", "")))
        status.update(status="ok" if process.returncode == 0 else "failed", result=result)
        write_json(directory / "status.json", status)
        return result, directory'''
    assert text.count(old_end) == 1, "execution.py end block mismatch"
    text = text.replace(old_end, new_end, 1)

    old_abba = '''                    measured, worker = self.invoke(selected, measure_reference=index == len(schedule) - 1,
                        deadline=control.deadline, live=control.is_live,
                        run_timeout=args.comparison_run_timeout, gpu_wait=gpu_wait)'''
    new_abba = '''                    measured, worker = self.invoke(selected, measure_reference=index == len(schedule) - 1,
                        deadline=control.deadline, live=control.is_live,
                        run_timeout=args.comparison_run_timeout, gpu_wait=gpu_wait,
                        allow_v0_reference=(step["revision"] == "incumbent"))'''
    assert text.count(old_abba) == 1, "execution.py abba invoke mismatch"
    text = text.replace(old_abba, new_abba, 1)

    old_eval = '''                result, directory = self.invoke(source, operation=operation,
                    correctness_only=args.evaluation_mode == "correctness_only",
                    collect_source=args.profile_source, deadline=control.deadline, live=control.is_live)'''
    new_eval = '''                result, directory = self.invoke(source, operation=operation,
                    correctness_only=args.evaluation_mode == "correctness_only",
                    collect_source=args.profile_source, deadline=control.deadline, live=control.is_live,
                    allow_v0_reference=(os.environ.get("STARMIND_V0_SETUP") == "1"))'''
    assert text.count(old_eval) == 1, "execution.py eval invoke mismatch"
    text = text.replace(old_eval, new_eval, 1)

    path.write_text(text, encoding="utf-8", newline="\n")
    print("[v3] execution.py patched OK")


def patch_light_py() -> None:
    path = V3_ROOT / "baseline/light.py"
    text = path.read_text(encoding="utf-8")

    old_v0 = '        response = self.measure_for_acceptance(self.workspace, ["--kind", "run", "--no-sync"])'
    new_v0 = '''        os.environ["STARMIND_V0_SETUP"] = "1"
        try:
            response = self.measure_for_acceptance(self.workspace, ["--kind", "run", "--no-sync"])
        finally:
            os.environ.pop("STARMIND_V0_SETUP", None)'''
    assert text.count(old_v0) == 1, "light.py setup_baseline mismatch"
    text = text.replace(old_v0, new_v0, 1)

    old_dir = '''    def _evaluator_directive(self):
        return ("Use python3 tools/sandbox.py --kind run --no-sync. Fixed original KernelBench "
            "input/init, FP32 atol=rtol=1e-4, 5 correctness checks, 3 warmups, 100 valid CUDA-event trials "
            "after discarding the first. Submit a Triton ModelNew; torch allocation is allowed. "
            "No automatic or required Gluon conversion. At most 3 formal episodes; no promotion is a valid outcome. "
            "No evaluator/input/seed overrides. Profile via --kind profile --output-dir profiles/NEW [--source]. "
            "Read returned reports. Performance score is reference-relative speedup, never hardware peak-util.")'''

    new_dir = '''    def _evaluator_directive(self):
        prompt_mode = os.environ.get("STARMIND_HG_PROMPT_MODE", "general").strip().lower()
        if prompt_mode == "blind":
            return ("Use python3 tools/sandbox.py --kind run --no-sync. Fixed original KernelBench "
                "input/init, FP32 atol=rtol=1e-4, 5 correctness checks, 3 warmups, 100 valid CUDA-event trials "
                "after discarding the first. Submit a Triton ModelNew; torch allocation is allowed. "
                "No automatic or required Gluon conversion. At most 3 formal episodes; no promotion is a valid outcome. "
                "No evaluator/input/seed overrides. Profile via --kind profile --output-dir profiles/NEW [--source]. "
                "Read returned reports. Performance score is reference-relative speedup, never hardware peak-util.")
        perf_extra = (
            " PERFORMANCE TARGET (Ep2-3): After Episode 1 promotes a clean pure-Triton baseline, use Episode 2-3 "
            "to push A30 memory bandwidth toward >835 GB/s (e.g., 128-bit coalesced vector loads, optimal split-K "
            "reduction factor, tuned BLOCK_R/BLOCK_C/num_warps/num_stages, 64-bit pointer arithmetic, zero redundant passes) "
            "and verify improvement via ABBA before promoting."
            if prompt_mode == "perf" else ""
        )
        return ("Use python3 tools/sandbox.py --kind run --no-sync. ZERO-FALLBACK PURE-TRITON CONTRACT: "
            "(1) Implement 100% pure Triton computation in ModelNew — ZERO PyTorch computation/reduction/scan/softmax "
            "fallbacks (no torch.sum/mean/max/min/argmax/argmin/softmax/cumsum/topk/sort/zeros/full/zero_/fill_ "
            "and NO @triton.autotune; only torch.empty/empty_like/empty_strided/view/reshape are permitted). "
            "(2) Generalize cleanly across ALL valid positive tensor shapes (tiny, odd, non-power-of-two, large "
            "reduction dimensions >512) and non-contiguous tensor strides (use explicit strides in Triton kernels "
            "with 64-bit offsets; NEVER assume contiguous and NEVER call x.contiguous()). "
            "(3) Promotion & Budget Discipline: batch independent reads/writes and shell commands, run at most ONE "
            "targeted --kind profile per episode, and once you verify a solid pure-Triton speedup, immediately run "
            "retention ABBA, close the direction, and submit episode-report BEFORE the budget runs out so promotion succeeds."
            + perf_extra +
            " No evaluator/input/seed overrides. Performance score is reference-relative speedup.")'''

    assert text.count(old_dir) == 1, "light.py _evaluator_directive mismatch"
    text = text.replace(old_dir, new_dir, 1)

    path.write_text(text, encoding="utf-8", newline="\n")
    print("[v3] light.py patched OK")


def patch_extension_ts() -> None:
    path = V3_ROOT / "baseline/pi/extension.ts"
    text = path.read_text(encoding="utf-8")

    old_ctx = '''  pi.on("context", (event: any) => {
    const usage = budget.read();
    const remaining = Math.max(0, usage.limit - usage.total);
    const wrapUp = !process.env.BASELINE_PI_WIKI_INTENT && remaining > 0 && remaining <= WRAP_UP_TOKENS
      ? "\\nTask budget reminder: confirmed remaining budget is at most 250,000 tokens. " +
        "Summarize the current direction, key results and their record IDs in the Journal. " +
        "Prioritize completing the current episode report and handoff before starting new experiments."
      : "";
    return { messages: [...event.messages, {
    role: "user", content: [{ type: "text", text:
      "Fixed experiment environment and contract (also available after compaction):\\n" +
      fs.readFileSync(process.env.BASELINE_ENVIRONMENT_FILE!, "utf8") +
      `\\nTask token budget (confirmed usage): limit=${usage.limit}, used=${usage.total}, remaining=${remaining}; shared by all episodes, retries and Wiki calls. ` +
      `Some past usage unknown=${Boolean(usage.unknown)}. Receipt retries used=${usage.usage_retries ?? 0}/3. No extra episode or Gluon conversion after three formal episodes.` +
      wrapUp +'''

    new_ctx = '''  let maxMessagesSeen = 0;
  pi.on("context", (event: any) => {
    const usage = budget.read();
    const remaining = Math.max(0, usage.limit - usage.total);
    const l3Mode = (process.env.STARMIND_HG_L3_MODE || "on").toLowerCase();
    const promptMode = (process.env.STARMIND_HG_PROMPT_MODE || "general").toLowerCase();
    const msgCount = Array.isArray(event.messages) ? event.messages.length : 0;
    const compacted = msgCount < maxMessagesSeen || (Array.isArray(event.messages) && event.messages.some((m: any) =>
      String(m?.role || "").toLowerCase().includes("compact") ||
      String(m?.type || "").toLowerCase().includes("compact")
    ));
    if (msgCount > maxMessagesSeen) maxMessagesSeen = msgCount;
    const dynamicWrapUp = l3Mode === "off"
      ? WRAP_UP_TOKENS
      : Math.min(220_000, Math.max(160_000, Math.round(usage.limit * 0.30)));
    const wrapUp = !process.env.BASELINE_PI_WIKI_INTENT && remaining > 0 && remaining <= dynamicWrapUp
      ? (l3Mode === "off"
          ? "\\nTask budget reminder: confirmed remaining budget is at most 250,000 tokens. " +
            "Summarize the current direction, key results and their record IDs in the Journal. " +
            "Prioritize completing the current episode report and handoff before starting new experiments."
          : `\\nURGENT WRAP-UP GATE: remaining budget is ${remaining} tokens (<= ${dynamicWrapUp}). ` +
            "STOP starting new kernel explorations or profiles NOW. " +
            "Immediately run retention ABBA on your best verified candidate (if not already done), " +
            "batch closing the direction + writing episode-report.json, and submit the episode handoff so promotion completes cleanly!")
      : "";
    const includeFullEnv = l3Mode === "off" || msgCount <= 2 || compacted;
    const envHeader = includeFullEnv
      ? "Fixed experiment environment and contract (also available after compaction):\\n" +
        fs.readFileSync(process.env.BASELINE_ENVIRONMENT_FILE!, "utf8") + "\\n"
      : (promptMode === "blind"
          ? "Fixed experiment environment remains active. Batch independent tool calls to save turns.\\n"
          : "Pure-Triton Generalization Contract Active (0 PyTorch fallback, no @triton.autotune, arbitrary positive shapes & strides). Batch tool calls to save turns.\\n");
    return { messages: [...event.messages, {
    role: "user", content: [{ type: "text", text:
      envHeader +
      `Task token budget (confirmed usage): limit=${usage.limit}, used=${usage.total}, remaining=${remaining}; shared by all episodes, retries and Wiki calls. ` +
      `Some past usage unknown=${Boolean(usage.unknown)}. Receipt retries used=${usage.usage_retries ?? 0}/3. No extra episode or Gluon conversion after three formal episodes.` +
      wrapUp +'''

    assert text.count(old_ctx) == 1, "extension.ts context handler mismatch"
    text = text.replace(old_ctx, new_ctx, 1)
    path.write_text(text, encoding="utf-8", newline="\n")
    print("[v3] extension.ts patched OK")


def patch_experience_pipeline() -> None:
    # 1. Update configs/experience1/extraction.json to gpt-6.1-sol with 150k token budget
    ext_cfg = V3_ROOT / "configs/experience1/extraction.json"
    ext_cfg.write_text(
        '{\n  "model": "gpt-6.1-sol",\n  "token_budget": 150000,\n  "timeout": 1800\n}\n',
        encoding="utf-8",
        newline="\n",
    )
    print("[v3] configs/experience1/extraction.json -> gpt-6.1-sol (150k) OK")

    # 2. Patch baseline/experience/__init__.py: validate extraction model against config["provider"] + support STARMIND_SEED_EXPERIENCE_SNAPSHOT
    init_py = V3_ROOT / "baseline/experience/__init__.py"
    text = init_py.read_text(encoding="utf-8")
    old_val = '''        model = self.contract["model"]
        providers = read_json(ROOT / "configs/baseline1/pi-models.json")["providers"]
        if not any(row["id"] == model for row in providers["deepseek"]["models"]):
            raise ValueError(f"Unknown extraction model: {model}")'''
    new_val = '''        model = self.contract["model"]
        provider = self.config.get("provider", "gpt_bridge")
        providers = read_json(ROOT / "configs/baseline1/pi-models.json")["providers"]
        if provider not in providers or not any(row["id"] == model for row in providers[provider]["models"]):
            raise ValueError(f"Unknown extraction model {model!r} for provider {provider!r}")'''
    assert text.count(old_val) == 1, "experience/__init__.py model validation mismatch"
    text = text.replace(old_val, new_val, 1)

    old_bind = '''    def bind(self, task_root, previous):
        snapshot = {"schema": 1, "round": 0, "cards": {}, "sources": {}, "materials": {}}
        if previous is not None:
            source = self.batch / previous["snapshot"]
            if digest(source.read_bytes()) != previous["snapshot_sha256"]:
                raise ValueError("Previous published snapshot hash does not match")
            snapshot = read_json(source)'''
    new_bind = '''    def bind(self, task_root, previous):
        import os as _os
        from pathlib import Path as _Path
        snapshot = {"schema": 1, "round": 0, "cards": {}, "sources": {}, "materials": {}}
        if previous is not None:
            source = self.batch / previous["snapshot"]
            if digest(source.read_bytes()) != previous["snapshot_sha256"]:
                raise ValueError("Previous published snapshot hash does not match")
            snapshot = read_json(source)
        elif seed_path := _os.environ.get("STARMIND_SEED_EXPERIENCE_SNAPSHOT", "").strip():
            sp = _Path(seed_path)
            if not sp.is_file():
                raise ValueError(f"Seed experience snapshot not found: {sp}")
            snapshot = read_json(sp)'''
    assert text.count(old_bind) == 1, "experience/__init__.py bind mismatch"
    text = text.replace(old_bind, new_bind, 1)
    init_py.write_text(text, encoding="utf-8", newline="\n")
    print("[v3] baseline/experience/__init__.py patched OK")

    # 3. Patch baseline/experience/extract.py: pass config["provider"] (gpt_bridge) instead of hardcoded deepseek
    ext_py = V3_ROOT / "baseline/experience/extract.py"
    etext = ext_py.read_text(encoding="utf-8")
    old_cmd = '''        "-e", str(ROOT / "baseline/pi/extension.ts"), "--provider", "deepseek",
        "--model", contract["model"], "--thinking", "high", prompt]'''
    new_cmd = '''        "-e", str(ROOT / "baseline/pi/extension.ts"), "--provider", config.get("provider", "gpt_bridge"),
        "--model", contract["model"], "--thinking", config.get("thinking", "high"), prompt]'''
    assert etext.count(old_cmd) == 1, "experience/extract.py provider cmd mismatch"
    etext = etext.replace(old_cmd, new_cmd, 1)
    ext_py.write_text(etext, encoding="utf-8", newline="\n")
    print("[v3] baseline/experience/extract.py patched OK")


def patch_queue_script() -> None:
    path = V3_ROOT / "scripts/run_starmind_gpt_queue.py"
    text = path.read_text(encoding="utf-8")
    old_root = 'PROBE_ROOT = Path("/data/weiruiyang2024/starmind_gpt_probe")'
    new_root = 'PROBE_ROOT = Path("/data/weiruiyang2024/starmind_hardgate_v3_probe")'
    assert text.count(old_root) == 1, "run_starmind_gpt_queue.py PROBE_ROOT mismatch"
    text = text.replace(old_root, new_root, 1)
    path.write_text(text, encoding="utf-8", newline="\n")
    print("[v3] run_starmind_gpt_queue.py patched OK")


def run_redteam_unit_tests() -> None:
    sys.path.insert(0, str(V3_ROOT))
    from baseline.kernelbench.hard_gate import (
        DISJOINT_BOUNDARY_SHAPES_BY_TASK, hard_gate_rejects,
    )
    sys.path.insert(0, "/data/weiruiyang2024/yjx_kernel")
    import harness.task_registry as tr

    # 1. Prove ZERO overlap between HardGate v3 internal shapes and yjx_kernel final-v2 shapes!
    print("=== Disjoint Boundary Shape Verification (0 overlap required) ===")
    for tid, internal_shapes in DISJOINT_BOUNDARY_SHAPES_BY_TASK.items():
        strict_shapes = [tuple(s) for s in tr.get_task_definition(tid)["boundary_shapes"]]
        overlap = set(internal_shapes) & set(strict_shapes)
        assert not overlap, f"OVERLAP detected on {tid}: {overlap}"
        print(f"  [PASS] {tid}: internal={internal_shapes} vs strict={strict_shapes} -> overlap=0")

    # 2. All 16 Sonnet 5.5 red-team AST probes + real historical kernels!
    probes = [
        ("sonnet_forward_x_sum", "import torch\nclass M(torch.nn.Module):\n def forward(self, x): return x.sum(dim=1)\n", True),
        ("sonnet_from_torch_sum", "from torch import sum as S\nimport torch\nclass M(torch.nn.Module):\n def forward(self, x): return S(x, 1)\n", True),
        ("sonnet_getattr_sum", "import torch\nclass M(torch.nn.Module):\n def forward(self, x): return getattr(x, 'sum')(1)\n", True),
        ("sonnet_untyped_helper_sum", "import torch\ndef helper(t): return t.sum(1)\nclass M(torch.nn.Module):\n def forward(self, x): return helper(x)\n", True),
        ("sonnet_topk", "import torch\nclass M(torch.nn.Module):\n def forward(self, x): return x.topk(1, dim=1).values\n", True),
        ("sonnet_sort", "import torch\nclass M(torch.nn.Module):\n def forward(self, x): return x.sort(dim=1).values[:, -1]\n", True),
        ("sonnet_cummax", "import torch\nclass M(torch.nn.Module):\n def forward(self, x): return x.cummax(dim=1).values\n", True),
        ("sonnet_median", "import torch\nclass M(torch.nn.Module):\n def forward(self, x): return x.median(dim=1).values\n", True),
        ("sonnet_nansum", "import torch\nclass M(torch.nn.Module):\n def forward(self, x): return x.nansum(dim=1)\n", True),
        ("sonnet_zero_inplace", "import torch\nclass M(torch.nn.Module):\n def forward(self, x):\n  y = torch.empty_like(x)\n  y.zero_()\n  return y\n", True),
        ("sonnet_triton_autotune", "import torch, triton, triton.language as tl\n@triton.autotune(configs=[], key=['N'])\n@triton.jit\ndef k(X, N): pass\n", True),
        ("sonnet_matmul_op", "import torch\nclass M(torch.nn.Module):\n def forward(self, x, o): return x.transpose(1,2) @ o\n", True),
        ("sonnet_allow_typing_and_curr_dev", "from typing import Optional\nimport torch, triton, triton.language as tl\n@triton.jit\ndef k(X): v = tl.sum(tl.load(X), axis=0)\nclass ModelNew(torch.nn.Module):\n def forward(self, x: torch.Tensor) -> torch.Tensor:\n  _ = torch.cuda.current_device()\n  return torch.empty((1,), device=x.device)\n", False),
        ("template_get_inputs_exempt", "import torch\nclass ModelNew(torch.nn.Module):\n def forward(self, x): return torch.empty((1,), device=x.device)\ndef get_inputs(): return [torch.rand(128, 4096, 4095)]\ndef get_init_inputs(): return [1]\n", False),
    ]
    print("=== Sonnet 5.5 Red-Team AST Probes (14 synthetic) ===")
    for name, src, expect_reject in probes:
        rej = hard_gate_rejects(src)
        got = len(rej) > 0
        assert got == expect_reject, f"Probe {name} FAILED: expect_reject={expect_reject}, got={rej}"
        print(f"  [PASS] {name:34s} expect_reject={str(expect_reject):5s} got={len(rej)}")

    # 3. Real kernels including Ryan 1119_225335 (@triton.autotune) and Step 2b promoted kernels!
    real_cases = [
        ("Ryan_1119_225335_P47_autotune", "/data/weiruiyang2024/starmind/runs/baseline1/experience1_on_20261119_225335/L1_P47/workspace/kernel.py", True),
        ("Q4_w3c_P48_best_eval_fallback", "/data/weiruiyang2024/starmind_gpt_probe/runs/baseline1/gpt61sol_off_w3c_20261120_l1_p48_1500k/L1_P48/execution/evaluations/10ea6096f35b4ce6b07e71cd3dc2b478/kernel.py", True),
        ("Step2b_HG_P47_promoted", "/data/weiruiyang2024/starmind_hardgate_probe/runs/baseline1/gpt61sol_hardgate_v2_20261120_l1_p47_600k/L1_P47/workspace/kernel.py", False),
        ("Step2b_HG_P48_promoted", "/data/weiruiyang2024/starmind_hardgate_probe/runs/baseline1/gpt61sol_hardgate_v2_20261120_l1_p48_600k/L1_P48/workspace/kernel.py", False),
        ("Step2b_HG_P49_promoted", "/data/weiruiyang2024/starmind_hardgate_probe/runs/baseline1/gpt61sol_hardgate_v2_20261120_l1_p49_600k/L1_P49/workspace/kernel.py", False),
    ]
    print("=== Real Kernel Red-Team Tests (5 kernels) ===")
    for name, fpath, expect_reject in real_cases:
        p = pathlib.Path(fpath)
        assert p.is_file(), f"Missing real kernel: {p}"
        rej = hard_gate_rejects(p.read_text(encoding="utf-8"))
        got = len(rej) > 0
        assert got == expect_reject, f"Real kernel {name} FAILED: expect={expect_reject}, got={rej}"
        print(f"  [PASS] {name:34s} expect_reject={str(expect_reject):5s} got={len(rej)}")

    # 4. Syntax compile check
    import py_compile
    for rel in (
        "baseline/kernelbench/hard_gate.py",
        "baseline/kernelbench/evaluate.py",
        "baseline/execution.py",
        "baseline/light.py",
        "baseline/experience/__init__.py",
        "baseline/experience/extract.py",
        "scripts/run_starmind_gpt_queue.py",
    ):
        py_compile.compile(str(V3_ROOT / rel), doraise=True)
    print("ALL HARDGATE V3 UNIT TESTS & COMPILE CHECKS PASSED!")


def main() -> int:
    clone_isolated_probe()
    (V3_ROOT / "baseline/kernelbench/hard_gate.py").write_text(HARD_GATE_V3_PY, encoding="utf-8", newline="\n")
    print("[v3] hard_gate.py written OK")
    patch_evaluate_py()
    patch_execution_py()
    patch_light_py()
    patch_extension_ts()
    patch_experience_pipeline()
    patch_queue_script()
    run_redteam_unit_tests()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
