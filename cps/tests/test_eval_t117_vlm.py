"""Unit tests for T-117: VLM falsification benchmark harness."""
from __future__ import annotations

import json
import unittest

from cps.tools import eval_t117_vlm as VLM


class TestEvalT117Vlm(unittest.TestCase):
    def test_parse_and_verdict_falsification(self):
        vocab = ["buta", "gol", "qarmaq", "bulud"]
        raw = '```json\n{"top3": ["Buta", "unknown_xyz", "GOL"], "composition_note": "repeating"}\n```'
        self.assertEqual(VLM.parse_vlm_top3(raw, vocab), ["buta", "gol"])

        items = [
            {"rid": "r1", "group": "g1", "motif": "buta"},
            {"rid": "r2", "group": "g2", "motif": "gol"},
            {"rid": "r3", "group": "g3", "motif": "qarmaq"},
            {"rid": "r4", "group": "g4", "motif": "bulud"},
        ]
        # 1/4 = 25% < 30% -> falsified for motif naming
        res = VLM.evaluate_t2_vlm(
            items,
            vocab,
            lambda it, _p: json.dumps({"top3": ["buta", "gol", "qarmaq"]}),
            model_id="gemini-2.5-flash",
        )
        self.assertEqual(res["top1"], 0.25)
        self.assertEqual(res["verdict"], "frame_and_composition_only")


if __name__ == "__main__":
    unittest.main()
