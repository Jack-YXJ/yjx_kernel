"""HardGate v3: Layer 1 AST Gate + Layer 2 Runtime TorchDispatchMode & Disjoint Blind Boundary Shapes.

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
ALLOWED_INIT_TORCH_CALLS = {
    "torch.ones", "torch.zeros", "torch.nn.Parameter", "torch.nn.LayerNorm",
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
# yjx_kernel 2D: P23/P89=[(1,1),(2,33),(4,257),(7,1023)]; P88=[(1,1),(2,33),(3,257),(5,4095)]
DISJOINT_BOUNDARY_SHAPES_BY_TASK = {
    "L1_P47": [(1, 5, 7), (3, 17, 19), (4, 65, 17), (2, 513, 37)],
    "L1_P48": [(1, 5, 7), (3, 17, 19), (4, 65, 17), (2, 513, 37)],
    "L1_P49": [(1, 5, 7), (3, 17, 19), (4, 65, 17), (2, 513, 37)],
    "L1_P51": [(1, 5, 7), (3, 17, 19), (4, 65, 17), (2, 513, 37)],
    "L1_P52": [(1, 5, 7), (3, 17, 19), (4, 65, 17), (2, 513, 37)],
    "L1_P53": [(1, 5, 7), (3, 17, 19), (4, 65, 17), (2, 513, 37)],
    "L1_P23": [(1, 7), (3, 19), (5, 129), (3, 513)],
    "L1_P89": [(1, 7), (3, 19), (5, 129), (3, 513)],
    "L1_P88": [(1, 7), (3, 19), (5, 129), (3, 513)],
    "L1_P40": [(1, 64, 256, 256), (3, 64, 256, 256), (5, 64, 256, 256)],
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
    "L1_P88": ("transpose2d", (33, 17)),
    "L1_P40": ("transpose4d_23", (2, 64, 256, 256)),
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

    def _is_zero_arg_template_fn(stmt) -> bool:
        if not isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)) or stmt.name not in TEMPLATE_EXEMPT_FUNCS:
            return False
        a = stmt.args
        return not (a.args or a.posonlyargs or a.kwonlyargs or a.vararg or a.kwarg)

    tree.body = [stmt for stmt in tree.body if not _is_zero_arg_template_fn(stmt)]

    for ref_node in ast.walk(tree):
        if isinstance(ref_node, ast.Name) and ref_node.id in TEMPLATE_EXEMPT_FUNCS:
            add(ref_node, "template_helper_called", "reject", ref_node.id)
        elif isinstance(ref_node, ast.Attribute) and ref_node.attr in TEMPLATE_EXEMPT_FUNCS:
            add(ref_node, "template_helper_called", "reject", ref_node.attr)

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

    def is_class_init_method(fn_node) -> bool:
        return (
            fn_node is not None
            and fn_node.name == "__init__"
            and isinstance(parents.get(fn_node), ast.ClassDef)
        )

    for fn_node in ast.walk(tree):
        if isinstance(fn_node, (ast.FunctionDef, ast.AsyncFunctionDef)) and fn_node.name == "__init__":
            if not is_class_init_method(fn_node):
                add(fn_node, "misplaced_init_function", "reject", "__init__ must be a class method")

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
            if leaf == "__init__":
                is_super_init = (
                    isinstance(node.func, ast.Attribute)
                    and isinstance(node.func.value, ast.Call)
                    and name(node.func.value.func) == "super"
                    and is_class_init_method(ctx)
                )
                if not is_super_init:
                    add(node, "direct_init_call", "reject", called or "__init__")
            if leaf in {"register_buffer", "register_persistent_buffer"}:
                add(node, "buffer_state_forbidden", "reject", called)
            if called.startswith("torch.") and called not in ALLOWED_TORCH_CALLS:
                if not (is_class_init_method(ctx) and called in ALLOWED_INIT_TORCH_CALLS):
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
                if target_name.startswith("self.") and is_class_init_method(function_context(node)) and node.value is not None:
                    rhs_val = node.value
                    rhs_called = name(rhs_val.func) if isinstance(rhs_val, ast.Call) else ""
                    if rhs_called not in {"torch.nn.Parameter", "torch.nn.LayerNorm"}:
                        for sub in ast.walk(rhs_val):
                            if isinstance(sub, ast.Call):
                                sc = name(sub.func)
                                if sc in {"torch.ones", "torch.zeros", "torch.empty", "torch.empty_like", "torch.empty_strided"}:
                                    add(node, "non_parameter_tensor_state", "reject", f"{target_name} = {sc}(...)")
                                    break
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
