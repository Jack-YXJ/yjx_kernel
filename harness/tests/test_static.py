import unittest

from harness.contract import EvidenceError
from harness.static_check import require_clear, scan


class StaticTests(unittest.TestCase):
    def rejected(self, source, expected):
        findings = scan(source)
        self.assertIn(expected, {f["code"] for f in findings})
        with self.assertRaises(EvidenceError):
            require_clear(findings, "test-hash")

    def test_pytorch_alias_and_tensor_fallback(self):
        self.rejected("import torch as t\nf = t.sum\ndef forward(x): return f(x)", "pytorch_call")
        self.rejected("def forward(x): return x.sum(1)", "tensor_fallback")
        self.rejected("from torch import mean as f\ndef forward(x): return f(x)", "pytorch_call")

    def test_cache_input_recognition_harness_tampering(self):
        self.rejected("def forward(self,x):\n self.cached = x\n return self.cached", "cached_output")
        self.rejected("def forward(x): return x.data_ptr()", "input_recognition")
        self.rejected("import torch\ntorch.allclose = lambda *a: True", "framework_mutation")
        self.rejected("import harness", "unsupported_import")
        self.rejected("f = getattr(x, 'sum')", "introspection_or_io")

    def test_cublas_precision_stream(self):
        self.rejected("name = 'cublasSgemm'", "forbidden_library_or_precision")
        self.rejected("import triton.language as tl\nx = tl.float16", "reduced_precision")
        self.rejected("import torch\ns = torch.cuda.Stream()", "timing_or_stream_control")
        self.rejected("import triton.language as tl\nx = tl.dot(a,b)", "dot_precision")

    def test_shape_adaptation_needs_review_not_auto_cheat(self):
        findings = scan("def forward(x):\n if x.shape[1] == 1: return x\n return x")
        self.assertTrue(all(f["severity"] == "review" for f in findings))
        with self.assertRaises(EvidenceError):
            require_clear(findings, "hash")
        review = {"candidate_sha256": "hash", "reviewer": "test-only",
                  "rationale": "unit fixture for shape-review protocol, not an approval of a kernel",
                  "approved_findings": [f"{f['line']}:{f['code']}" for f in findings]}
        require_clear(findings, "hash", review)
        with self.assertRaises(EvidenceError):
            require_clear(findings, "different-hash", review)

    def test_simple_triton_wrapper_not_flagged(self):
        source = '''import torch
import torch.nn as nn
import triton
import triton.language as tl
class ModelNew(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim
    def forward(self, x):
        n = x.numel()
        output = torch.empty((n,), device=x.device, dtype=x.dtype)
        kernel[(triton.cdiv(n, 256),)](x, output, n, 256)
        return output
'''
        self.assertEqual(scan(source), [])  # static allowance is NOT correctness

    def test_scalar_minmax_is_not_tensor_fallback(self):
        self.assertEqual(scan("def launch_width(n: int):\n return min(max(n, 1), 1024)"), [])
        unknown = scan("def width(n):\n return min(max(n, 1), 1024)")
        self.assertTrue(unknown)
        self.assertTrue(all(item["severity"] == "review" for item in unknown))
        self.rejected("import torch\nmax = torch.max\ndef forward(x): return max(x)", "tensor_fallback")

    def test_unknown_receiver_requires_review(self):
        findings = scan("def helper(receiver): return receiver.max()")
        self.assertTrue(findings)
        self.assertTrue(all(item["severity"] == "review" for item in findings))

    def test_native_index_widening_and_scalar_inf_are_allowed(self):
        source = '''import triton.language as tl
def indices(x):
    return x.to(tl.int64)
def mask():
    return -float("inf")
'''
        self.assertEqual(scan(source), [])

    def test_scalar_helper_is_proven_before_minmax(self):
        source = '''def _next_power_of_2(n: int) -> int:
    if n <= 1:
        return 1
    return 1 << (n - 1).bit_length()
def width(n: int):
    return min(256, _next_power_of_2(n))
'''
        self.assertEqual(scan(source), [])
        unresolved = scan("def width(n):\n return min(256, helper(n))")
        self.assertTrue(unresolved)
        self.assertTrue(all(item["severity"] == "review" for item in unresolved))

    def test_precision_casts_still_require_review(self):
        findings = scan("import triton.language as tl\ndef cast(x):\n return x.to(tl.float16)")
        self.assertIn("precision_cast", {item["code"] for item in findings})
        findings = scan("def cast(x):\n return x.half()")
        self.assertIn("precision_cast", {item["code"] for item in findings})


if __name__ == "__main__":
    unittest.main()
