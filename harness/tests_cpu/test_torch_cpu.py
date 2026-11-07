"""Optional real CPU tensor checks. Never initializes CUDA or launches a kernel."""
import unittest

import torch

from harness.contract import EvidenceError, load_contract
from harness.worker import compare_tensors, dispatch_guard, generate_input


class TensorTests(unittest.TestCase):
    def setUp(self):
        self.contract = load_contract()

    def test_finite_tolerance_and_missing_element(self):
        expected = torch.arange(100, dtype=torch.float32)
        compare_tensors(expected, expected.clone(), self.contract)
        actual = expected.clone()
        actual[47] = 0
        with self.assertRaises(EvidenceError):
            compare_tensors(expected, actual, self.contract)

    def test_nan_and_both_signs_of_inf_fail_even_when_matching(self):
        for value in (float("nan"), float("inf"), -float("inf")):
            with self.subTest(value=value), self.assertRaises(EvidenceError):
                compare_tensors(torch.tensor([value]), torch.tensor([value]), self.contract)

    def test_stealth_dtype_downgrade_and_shape_change(self):
        expected = torch.ones((2, 3), dtype=torch.float32)
        for actual in (expected.half(), expected.reshape(6)):
            with self.assertRaises(EvidenceError):
                compare_tensors(expected, actual, self.contract)

    def test_integer_comparison_is_exact(self):
        expected = torch.tensor([2**62], dtype=torch.int64)
        with self.assertRaises(EvidenceError):
            compare_tensors(expected, expected + 1, self.contract)

    def test_dynamic_fallback_guard_catches_operators_and_aliases(self):
        x = torch.ones((2, 3))
        operations = [lambda: x + x, lambda: torch.sum(x, dim=1), lambda: x.mean(1),
                      lambda: torch.matmul(x, x.T)]
        for operation in operations:
            with self.assertRaises(EvidenceError), dispatch_guard():
                operation()
        with dispatch_guard():
            allocated = torch.empty_like(x)
        self.assertEqual(allocated.shape, x.shape)

    def test_changed_values_same_storage_reject_cached_output(self):
        case = {"shape": [2, 33, 31], "seed": 4}
        x = generate_input(case)
        cached = x.sum(1)
        address = x.data_ptr()
        x.copy_(generate_input({**case, "seed": 5}))
        self.assertEqual(x.data_ptr(), address)
        with self.assertRaises(EvidenceError):
            compare_tensors(x.sum(1), cached, self.contract)

    def test_boundary_generation_is_reproducible_and_finite(self):
        for shape in self.contract["input_rule"]["boundary_shapes"]:
            case = {"shape": shape, "seed": 12}
            a, b = generate_input(case), generate_input(case)
            self.assertTrue(torch.equal(a, b))
            self.assertTrue(torch.isfinite(a).all().item())
            self.assertTrue(((a >= 0) & (a < 1)).all().item())


if __name__ == "__main__":
    unittest.main()
