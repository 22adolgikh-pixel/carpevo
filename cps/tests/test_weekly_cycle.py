"""Unit tests for T-118: weekly teacher->student cycle orchestrator."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from cps.tools import weekly_cycle as wc


class TestWeeklyCycleT118(unittest.TestCase):
    def test_split_proposals_conformal_and_audit(self):
        model = {"queues": {"repeats": {"threshold": 0.9}, "symmetry": {"threshold": None}}}
        props = [{"id": f"p{i}", "queue": "repeats", "score": 0.95} for i in range(100)]
        props.append({"id": "low", "queue": "repeats", "score": 0.4})
        props.append({"id": "sym", "queue": "symmetry", "score": 0.99})

        res = wc.split_proposals_conformal(props, model, audit_frac=0.05, seed=1)
        self.assertEqual(len(res["review_queue"]), 2)
        self.assertGreater(len(res["audit_sample"]), 0)
        self.assertEqual(len(res["auto_accept"]) + len(res["audit_sample"]), 100)

    def test_promotion_gate(self):
        prev = {"T1": {"f1": [0.60, 0.50, 0.70]}, "T5": {"le1": [0.70, 0.60, 0.80]}}
        better = {"T1": {"f1": [0.68, 0.55, 0.78]}, "T5": {"le1": [0.70, 0.60, 0.80]}}
        ok, info = wc.check_promotion_gate(prev, better)
        self.assertTrue(ok)
        self.assertIn("T1.f1", info["improved"])

        worse = {"T1": {"f1": [0.68, 0.55, 0.78]}, "T5": {"le1": [0.45, 0.35, 0.55]}}
        ok2, info2 = wc.check_promotion_gate(prev, worse)
        self.assertFalse(ok2)
        self.assertIn("T5.le1", info2["regressed"])

    def test_run_cycle_end_to_end(self):
        with tempfile.TemporaryDirectory() as td:
            gp = Path(td) / "growth.jsonl"
            res = wc.run_cycle(
                pred_path="cps/tools/bench/preds/latif_hist.jsonl",
                label="test_week",
                gold_path="cps/tools/bench/gold.json",
                growth_path=str(gp),
                write_growth=True,
            )
            self.assertTrue(res["promote"])
            self.assertTrue(gp.exists())
            lines = gp.read_text(encoding="utf-8").strip().splitlines()
            self.assertEqual(len(lines), 1)


if __name__ == "__main__":
    unittest.main()
