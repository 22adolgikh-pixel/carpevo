"""Unit tests for T-109: twin-safe splits, SupCon positive classes, and T2/T3 evaluation."""
from __future__ import annotations

import unittest

import numpy as np

from cps import metric_learning as ML


class TestMetricLearningT109(unittest.TestCase):
    def test_twin_safe_splits_never_leak(self):
        cards = [
            {"id": "r1", "same_group": "g1", "marks": [{"id": "m1", "status": "confirmed", "box": [0, 0, 0.2, 0.2], "motif": "buta"}]},
            {"id": "r2", "same_group": "g1", "marks": [{"id": "m2", "status": "confirmed", "box": [0, 0, 0.2, 0.2], "motif": "buta"}]},
            {"id": "r3", "same": [{"id": "r4"}], "marks": []},
            {"id": "r4", "marks": []},
            {"id": "r5", "marks": []},
            {"id": "r6", "marks": []},
        ]
        # Excluding r1 must also exclude its twin r2
        tr, dv = ML.build_twin_safe_splits(cards, leak_exclude={"r1"}, dev_frac=0.35, seed=1)
        self.assertNotIn("r1", tr)
        self.assertNotIn("r2", tr)
        self.assertNotIn("r1", dv)
        self.assertNotIn("r2", dv)
        # r3 and r4 must stay in the exact same split
        self.assertEqual("r3" in tr, "r4" in tr)
        self.assertEqual("r3" in dv, "r4" in dv)

    def test_t3_retrieval_and_t2_knn(self):
        emb = {
            "a1": np.array([1.0, 0.0, 0.0], dtype=np.float32),
            "a2": np.array([0.98, 0.2, 0.0], dtype=np.float32),
            "b1": np.array([0.0, 1.0, 0.0], dtype=np.float32),
            "c1": np.array([0.0, 0.0, 1.0], dtype=np.float32),
        }
        gold_t3 = [{"rid": "a1", "positives": ["a2"]}]
        m3, rows3 = ML.eval_t3_retrieval(emb, gold_t3, top_k=3)
        self.assertEqual(m3["hit1"], 1.0)
        self.assertEqual(m3["mAP"], 1.0)
        self.assertEqual(rows3[0]["ranking"][0], "a2")

        Q = np.array([[0.99, 0.1, 0.0], [0.0, 0.99, 0.1]], dtype=np.float32)
        R = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float32)
        q_items = [{"rid": "q1", "group": "g1", "motif": "buta"}, {"rid": "q2", "group": "g2", "motif": "gol"}]
        m2, rows2 = ML.eval_t2_knn(Q, q_items, R, ["buta", "gol"], k=2)
        self.assertEqual(m2["top1"], 1.0)
        self.assertEqual(rows2[0]["top3"][0], "buta")


if __name__ == "__main__":
    unittest.main()
