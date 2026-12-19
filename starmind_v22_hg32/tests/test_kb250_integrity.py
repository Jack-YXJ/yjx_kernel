"""Contract tests for the dispatcher and read-only accounting."""
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts/starmind_v22_20261208"))
import kb250_integrity as check
import run_kb250_unattended_campaign as runner


class TestIntegrity(unittest.TestCase):
    def test_retry_only_before_spending(self):
        self.assertTrue(check.retry_safe({}, {"total": 0}))
        for entry in ({"total": 100}, {"inflight": {"id": 1}}, {"unknown": True}, {"retry_pending": True}):
            self.assertFalse(check.retry_safe({}, entry))
        self.assertFalse(check.retry_safe({"usage_status": "retry_exhausted"}, {}))
        self.assertFalse(check.retry_safe({"budget": {"total": 1}}, {}))
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "pi-state").mkdir()
            (root / "pi-state/budget.json").write_text('{"total":0}')
            (root / "budget.json").write_text('{"total":1}')
            self.assertEqual(check.agent_budget(root)["total"], 1)

    def test_failed_receipt_is_not_agent_defeat(self):
        r = {"task_id": "L3_P11", "status": "failed", "infra_invalid": False, "audit": {
            "starmind_result": {"status": "failed", "stop_reason": "model_usage_retry_exhausted"}}}
        self.assertEqual(check.classify(r, None, {}), "receipt_unresolved")
        r.update(status="completed", recovered_fast_102=True)
        r["audit"]["starmind_result"] = {"status": "completed", "promotions": 0}
        self.assertEqual(check.classify(r, "partial", {}), "eligible")
        r["fast_102"] = True
        self.assertEqual(check.classify(r, "partial", {}), "conflicting_success")
        r["task_id"] = "L2_P80"
        self.assertEqual(check.classify(r, "confirmed", {}), "degenerate")

    def test_pairing_keeps_zero_promotion_and_separates_cohorts(self):
        w = dict(task_id="L1_P1", arm=check.ARMS[0], stage=1, rep=1, fast=False,
                 flags=[], classification="eligible", cohort="current")
        e = dict(w, arm=check.ARMS[1], fast=True)
        self.assertEqual(check.pairs([w, e], primary=True)["evo_only"], 1)
        for change in (dict(rep=2), dict(stage=2), dict(cohort="earlier"), dict(cohort="transition"),
                       dict(flags=["evo_bank_mismatch"]), dict(classification="degenerate"), dict(seed=77)):
            self.assertEqual(check.pairs([w, dict(e, **change)], primary=True)["n"], 0)
        self.assertEqual(check.pairs([w, dict(e, cohort="earlier")], primary=False)["n"], 1)

    def test_actual_card_access_is_distinct_from_selection(self):
        r = {"experience_usage": {"loaded_cards": ["human@3", "online@1"]},
             "route_receipt": {"selected_from_evo": []}}
        result = check.exposure(r, {"online": {}}, {"human"}, {"cards": {"human": {}, "online": {}}})
        self.assertEqual(result["loaded"], ["online"])
        self.assertEqual(result["selected"], [])
        self.assertEqual(check.loaded_ids({"loaded_card_ids": ["a", "a@1"]}), ["a"])

    def test_ownership_plan_and_sticky_fuse(self):
        with tempfile.TemporaryDirectory() as td, patch.object(runner, "estimate_spend_usd", return_value={"estimated_usd": 0}):
            root = Path(td)
            h = root / "human.json"
            h.write_text('{"cards":{}}')
            j = {"id": "L1_P1__WIKI_STATIC", "task_id": "L1_P1", "wave": 1, "stage": 1,
                 "arm": check.ARMS[0], "rep": 1, "protocol": "v24_clean"}
            store = runner.CampaignStore(root, h, [j], 255, protocol="v24_clean")
            store.init_manifest()
            store._op(lambda m: m.update(cost_fuse_triggered=True))
            self.assertIsNone(store.claim_next("a", 0, "test"))
            store._op(lambda m: m.update(cost_fuse_triggered=False))
            self.assertEqual(store.claim_next("a", 0, "test"), j)
            with self.assertRaises(RuntimeError):
                store.finish_job(j["id"], {"worker_id": "stale"})
            store.finish_job(j["id"], dict(j, worker_id="a", status="completed"))
            with self.assertRaises(RuntimeError):
                store.finish_job(j["id"], {"worker_id": "a"})
            bad = runner.CampaignStore(root, h, [dict(j, wave=2)], 255, protocol="v24_clean")
            with self.assertRaises(RuntimeError):
                bad.init_manifest()
            h.write_text('{"cards":{"new":{}}}')
            changed = runner.CampaignStore(root, h, [j], 255, protocol="v24_clean")
            with self.assertRaises(RuntimeError):
                changed.init_manifest()

    def test_manifest_barrier_and_full_audit(self):
        j = dict(arm=check.ARMS[1], task_id="L2_P41", wave=2, stage=1, rep=1)
        r = dict(status="completed", fast_102=True, executed_wave=2, executed_evo_bank_sha256="sha",
                 route_receipt={"evo_bank_sha256": "sha"}, audit={"universal_final_stripped": {
                 "task_id": "L2_P41", "contract_id": check.FINAL_AUDIT_CONTRACT}})
        self.assertTrue(check.publication_ok(j, r))
        for change in (dict(status="failed"), dict(executed_wave=1), dict(fast_102=False),
                       dict(infra_invalid=True), dict(executed_evo_bank_sha256="other")):
            self.assertFalse(check.publication_ok(j, dict(r, **change)))


if __name__ == "__main__":
    unittest.main()
