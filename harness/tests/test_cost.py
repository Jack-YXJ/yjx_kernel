import csv
import multiprocessing
import tempfile
import unittest
from concurrent.futures import ProcessPoolExecutor
from decimal import Decimal
from pathlib import Path

from harness.cost import BudgetError, Ledger, Price, UsageMissing

TEST_ROOT = Path(__file__).parent / ".tmp"
# Artificial UNIT TEST tariff. This is not a price for any real provider/model.
PRICE = Price("unit-test-fixture", "1", "1", "synthetic tariff for arithmetic tests only", "test-fixture")


def reserve_in_process(path, index):
    ledger = Ledger(path)
    try:
        reservation = ledger.reserve(condition="test", task=str(index), price=PRICE,
                                     max_input_tokens=1_000_000, max_output_tokens=1_000_000)
        return reservation.request_id
    except BudgetError:
        return None


class CostTests(unittest.TestCase):
    def setUp(self):
        TEST_ROOT.mkdir(exist_ok=True)
        self.temp = tempfile.TemporaryDirectory(dir=TEST_ROOT)
        self.addCleanup(self.temp.cleanup)
        self.path = Path(self.temp.name) / "cost.sqlite3"

    def ledger(self, opening="0"):
        return Ledger(self.path, opening_spend_usd=opening, opening_evidence="unit-test initial balance")

    def reserve(self, ledger, **kwargs):
        return ledger.reserve(condition="C0", task="test-only", price=PRICE,
                              max_input_tokens=1_000_000, max_output_tokens=1_000_000, **kwargs)

    def test_history_and_price_must_be_explicit(self):
        with self.assertRaises(BudgetError):
            Ledger(self.path)
        self.assertFalse(self.path.exists())
        with self.assertRaises(ValueError):
            Price("unknown", "1", "2", "", "today")
        with self.assertRaises(ValueError):
            Ledger(self.path, opening_spend_usd="0", opening_evidence="test", cap_usd="26.01")

    def test_reserved_before_callback_and_settled_after(self):
        ledger = self.ledger()
        observed = []

        def invoke(reservation):
            observed.append(ledger.snapshot()["exposure_usd"])
            self.assertEqual(reservation.max_output_tokens, 1_000_000)
            return (10, 20)  # adapter fixture, no network/model call

        ledger.call(invoke=invoke, usage=lambda response: response, condition="C0", task="fixture", price=PRICE,
                    max_input_tokens=1_000_000, max_output_tokens=1_000_000)
        self.assertEqual(observed, ["2"])
        self.assertEqual(Decimal(ledger.snapshot()["actual_request_cost_usd"]), Decimal("0.00003"))
        with ledger.csv_path.open(encoding="utf-8", newline="") as file:
            rows = list(csv.DictReader(file))
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["input_tokens"], "10")
        self.assertEqual(rows[0]["status"], "settled")

    def test_concurrent_processes_cannot_exceed_26(self):
        ledger = self.ledger()
        with ProcessPoolExecutor(max_workers=6, mp_context=multiprocessing.get_context("spawn")) as pool:
            outcomes = list(pool.map(reserve_in_process, [str(self.path)] * 24, range(24)))
        self.assertEqual(sum(x is not None for x in outcomes), 13)
        self.assertEqual(ledger.snapshot()["exposure_usd"], "26")
        with ledger.csv_path.open(encoding="utf-8", newline="") as file:
            rows = list(csv.DictReader(file))
        self.assertEqual(len(rows), 13)
        self.assertEqual(len({r["request_id"] for r in rows}), 13)
        self.assertTrue(all(r["cost_usd"] == "" and r["status"] == "reserved" for r in rows))

    def test_missing_usage_is_not_zero_and_blocks_all_conditions(self):
        ledger = self.ledger()
        reservation = self.reserve(ledger)
        with self.assertRaises(UsageMissing):
            ledger.settle(reservation.request_id, input_tokens=None, output_tokens=None)
        self.assertEqual(ledger.snapshot()["exposure_usd"], "2")
        self.assertIsNone(ledger.snapshot()["actual_request_cost_usd"])
        with self.assertRaises(BudgetError):
            Ledger(self.path).reserve(condition="C3", task="other", price=PRICE, max_input_tokens=1, max_output_tokens=1)
        ledger.settle(reservation.request_id, input_tokens=12, output_tokens=13)
        self.assertFalse(ledger.snapshot()["blocked"])

    def test_callback_exception_blocks_without_logging_secret(self):
        ledger = self.ledger()

        def fail(_reservation):
            raise ConnectionError("PRIVATE_SECRET_TEST_MARKER")

        with self.assertRaises(ConnectionError):
            ledger.call(invoke=fail, usage=lambda x: x, condition="C1", task="fixture", price=PRICE,
                        max_input_tokens=100, max_output_tokens=100)
        self.assertTrue(ledger.snapshot()["blocked"])
        self.assertNotIn("PRIVATE_SECRET_TEST_MARKER", ledger.csv_path.read_text(encoding="utf-8"))

    def test_over_budget_never_calls_provider(self):
        ledger = self.ledger("25")
        calls = []
        with self.assertRaises(BudgetError):
            ledger.call(invoke=lambda r: calls.append(r), usage=lambda x: (0, 0), condition="C2", task="fixture", price=PRICE,
                        max_input_tokens=1_000_000, max_output_tokens=1_000_000)
        self.assertEqual(calls, [])

    def test_duplicate_request_and_double_settle_rejected(self):
        ledger = self.ledger()
        reservation = self.reserve(ledger, request_id="same")
        with self.assertRaises(BudgetError):
            self.reserve(ledger, request_id="same")
        ledger.settle(reservation.request_id, input_tokens=10, output_tokens=10)
        with self.assertRaises(BudgetError):
            ledger.settle(reservation.request_id, input_tokens=0, output_tokens=0)

    def test_crash_reservation_survives_reopen(self):
        ledger = self.ledger("24")
        self.reserve(ledger)
        reopened = Ledger(self.path)
        self.assertEqual(reopened.snapshot()["exposure_usd"], "26")
        with self.assertRaises(BudgetError):
            self.reserve(reopened)
        with self.assertRaises(BudgetError):
            Ledger(self.path, opening_spend_usd="0", opening_evidence="attempted reset")

    def test_bound_violation_preserves_actual_and_blocks(self):
        ledger = self.ledger()
        reservation = self.reserve(ledger)
        with self.assertRaises(BudgetError):
            ledger.settle(reservation.request_id, input_tokens=2_000_000, output_tokens=1_000_000)
        self.assertEqual(ledger.snapshot()["actual_request_cost_usd"], "3")
        self.assertTrue(ledger.snapshot()["blocked"])

    def test_nan_negative_and_rounding(self):
        for amount in ("NaN", "Infinity", "-1", 1.1):
            with self.subTest(amount=amount), self.assertRaises(ValueError):
                Price("fixture", amount, "1", "unit-test", "fixture")
        tiny = Price("fixture", "0.000001", "0.000001", "unit-test", "fixture")
        self.assertEqual(tiny.charge(1, 0), 1)  # round UP, never free fractional nanodollars


if __name__ == "__main__":
    unittest.main()
