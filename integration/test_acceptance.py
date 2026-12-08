"""Acceptance semantics: correctness alone must never count as success."""
from __future__ import annotations

import unittest

from .direct_campaign import MIN_SPEEDUP, acceptance


class AcceptanceTests(unittest.TestCase):
    def test_correct_and_faster_is_accepted(self):
        gate = acceptance({"all_pass": True, "speedup": {"eager": 1.05}}, final=True)
        self.assertTrue(gate["correct"])
        self.assertTrue(gate["performance_passed"])
        self.assertTrue(gate["accepted"])

    def test_noise_level_gain_is_not_accepted(self):
        gate = acceptance({"all_pass": True, "speedup": {"eager": 1.0083}}, final=True)
        self.assertTrue(gate["correct"])
        self.assertFalse(gate["performance_passed"])
        self.assertFalse(gate["accepted"])
        self.assertEqual(gate["threshold_eager"], MIN_SPEEDUP)

    def test_exactly_at_threshold_is_accepted(self):
        gate = acceptance({"all_pass": True, "speedup": {"eager": MIN_SPEEDUP}}, final=True)
        self.assertTrue(gate["accepted"])

    def test_correct_but_slower_is_not_accepted(self):
        gate = acceptance({"all_pass": True, "speedup": {"eager": 0.9794}}, final=True)
        self.assertTrue(gate["correct"])
        self.assertFalse(gate["performance_passed"])
        self.assertFalse(gate["accepted"])

    def test_inner_pass_still_requires_speed(self):
        gate = acceptance({"inner_pass": True, "speedup": {"eager": 1.0}}, final=False)
        self.assertTrue(gate["correct"])
        self.assertFalse(gate["performance_passed"])
        self.assertFalse(gate["accepted"])

    def test_missing_speed_is_not_accepted(self):
        gate = acceptance({"all_pass": True, "speedup": None}, final=True)
        self.assertFalse(gate["performance_passed"])
        self.assertFalse(gate["accepted"])


if __name__ == "__main__":
    unittest.main()
