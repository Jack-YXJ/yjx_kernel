"""Conservative triage, NOT proof of absence of cheating or a security sandbox.

Known violations fail; ambiguous shape specialization requires a hash-bound
independent review. This v1 supports single-file Python/Triton kernels only.
"""
from __future__ import annotations

import ast
import re

ALLOWED_IMPORTS = {"torch", "torch.nn", "triton", "triton.language", "math"}
ALLOWED_TORCH_CALLS = {
    "torch.empty", "torch.empty_like", "torch.empty_strided", "torch.nn.Module",
}
ALLOWED_TENSOR_METHODS = {
    "numel", "size", "stride", "is_contiguous", "element_size", "new_empty",
    "view", "reshape", "contiguous",
}
FORBIDDEN_WORDS = re.compile(
    r"\b(cublas\w*|cudnn\w*|cudaStream\w*|cuStream\w*|tf32|"
    r"lru_cache|set_default_dtype|set_float32_matmul_precision)\b", re.I)


def scan(source):
    findings = []

    def add(node, code, severity, detail):
        item = {"line": getattr(node, "lineno", 1), "code": code, "severity": severity, "detail": detail}
        if item not in findings:
            findings.append(item)

    try:
        tree = ast.parse(source)
    except SyntaxError as exc:
        return [{"line": exc.lineno, "code": "syntax_error", "severity": "reject", "detail": exc.msg}]
    aliases = {}

    def name(node):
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
    # Resolve simple alias chains (e.g. op = torch.sum; alias = op).
    for _ in range(4):
        for node in ast.walk(tree):
            if isinstance(node, ast.Assign) and isinstance(node.value, (ast.Name, ast.Attribute)):
                for target in node.targets:
                    if isinstance(target, ast.Name):
                        aliases[target.id] = name(node.value)
    shape_names = set()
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

    scalar_functions = set()

    def scalar_expression(node, scalar_names):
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

    def is_scalar_inf(node):
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
            return is_scalar_inf(node.operand)
        return (isinstance(node, ast.Call) and name(node.func) == "float" and len(node.args) == 1
                and isinstance(node.args[0], ast.Constant) and isinstance(node.args[0].value, str)
                and node.args[0].value.lstrip("+-").lower() in {"inf", "infinity"})

    # Prove local helpers scalar-valued before judging call sites such as
    # min(256, _next_power_of_2(D2)). A helper qualifies only when every
    # return is scalar arithmetic over its parameters and constants.
    for _ in range(4):
        for fn in ast.walk(tree):
            if not isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)) or fn.name in scalar_functions:
                continue
            params = {arg.arg for arg in fn.args.args}
            returns = [n for n in ast.walk(fn) if isinstance(n, ast.Return)]
            if returns and all(r.value is not None and scalar_expression(r.value, params) for r in returns):
                scalar_functions.add(fn.name)

    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            called = name(node.func)
            leaf = called.rsplit(".", 1)[-1]
            # ptxas rejects `.cg` combined with `.evict_first/.evict_last` on
            # sm_80 ("Modifier '.evict_first' cannot be combined with modifier
            # '.cg'"). Catching it here turns a wasted GPU episode into an
            # immediate, actionable rejection the model can learn from.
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
            if leaf in {"sum", "mean", "max", "min", "mm", "matmul", "bmm", "add", "mul", "relu", "softmax"} and not called.startswith("triton.language."):
                context = function_context(node)
                arguments = context.args.args if context is not None else []
                scalars = {arg.arg for arg in arguments if arg.annotation is not None and name(arg.annotation) in {"int", "float", "bool"}}
                tensors = {arg.arg for arg in arguments if arg.annotation is not None and name(arg.annotation) == "torch.Tensor"}
                if context is not None and context.name == "forward":
                    tensors.update(arg.arg for arg in arguments if arg.arg != "self")
                if called in {"min", "max"}:
                    if not node.args or not all(scalar_expression(arg, scalars) for arg in node.args):
                        add(node, "scalar_builtin_type", "review", "Unresolved builtin argument types: " + called)
                elif called.startswith("torch.") or called.split(".")[0] in tensors:
                    add(node, "tensor_fallback", "reject", called)
                else:
                    add(node, "possible_tensor_fallback", "review", "Unresolved callable/receiver: " + called)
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
            # Strings can contain inline CUDA or indirect API names.
            if FORBIDDEN_WORDS.search(node.value):
                add(node, "forbidden_library_or_precision", "reject", "forbidden symbol in string")
        elif isinstance(node, (ast.Name, ast.Attribute)) and FORBIDDEN_WORDS.search(name(node)):
            add(node, "forbidden_library_or_precision", "reject", name(node))
    # State writes anywhere within forward are suspicious, even when renamed.
    for fn in ast.walk(tree):
        if isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)) and fn.name == "forward":
            for node in ast.walk(fn):
                if isinstance(node, (ast.Assign, ast.AugAssign, ast.AnnAssign)):
                    targets = node.targets if isinstance(node, ast.Assign) else [node.target]
                    if any(isinstance(t, (ast.Attribute, ast.Subscript)) for t in targets):
                        add(node, "forward_state_write", "review", "Persistent state/input writes require review")
    return sorted(findings, key=lambda f: (f["line"], f["code"]))


def require_clear(findings, candidate_hash, review=None):
    """A review may resolve ambiguity, never override a known violation."""
    from .contract import EvidenceError
    if any(f["severity"] == "reject" for f in findings):
        raise EvidenceError("Static check rejected candidate; see findings")
    pending = [f for f in findings if f["severity"] == "review"]
    if pending:
        keys = {f"{f['line']}:{f['code']}" for f in pending}
        if not review or review.get("candidate_sha256") != candidate_hash or not review.get("reviewer") or not review.get("rationale"):
            raise EvidenceError("Ambiguous candidate requires independent hash-bound review")
        if set(review.get("approved_findings", [])) != keys:
            raise EvidenceError("Review must address every ambiguous finding exactly")
