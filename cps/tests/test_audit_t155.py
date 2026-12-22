"""Tests for T-155 reproducible audit script (`cps/tools/audit_t155_recolor_schemefit.py`)."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from cps.tools import audit_t155_recolor_schemefit as AUD


class TestAuditT155(unittest.TestCase):
    def test_run_audit_synthetic_is_deterministic(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            data_dir = root / "cps" / "data"
            (data_dir / "rugs").mkdir(parents=True)
            (data_dir / "work").mkdir(parents=True)
            (data_dir / "rug_rect").mkdir(parents=True)
            (data_dir / "rug_img").mkdir(parents=True)
            (root / "cps" / "pixel_schemes_bundle_v2.json").write_text('{"items": []}', encoding="utf-8")

            pool_path = data_dir / "showcase_pool.json"
            pool_path.write_text(json.dumps({
                "pilot_ids": ["r1"],
                "items": [{"rid": "r1", "pilot": True, "school": "guba"}],
            }), encoding="utf-8")
            (data_dir / "rugs" / "r1.json").write_text(json.dumps({
                "id": "r1",
                "school": "guba",
                "w": 1200,
                "h": 1600,
                "layout": {"quad": [[0, 0], [1, 0], [1, 1], [0, 1]], "quad_status": "confirmed"},
                "marks": [],
            }), encoding="utf-8")

            md1 = root / "out1.md"
            js1 = root / "out1.json"
            md2 = root / "out2.md"
            js2 = root / "out2.json"

            a1 = AUD.run_audit(repo_root=root, data_dir=data_dir, out_md=md1, out_json=js1, fit_limit=0)
            a2 = AUD.run_audit(repo_root=root, data_dir=data_dir, out_md=md2, out_json=js2, fit_limit=0)

            self.assertEqual(a1, a2)
            self.assertEqual(md1.read_text(encoding="utf-8"), md2.read_text(encoding="utf-8"))
            self.assertEqual(a1["recolors"]["total_rug_files"], 1)
            self.assertEqual(a1["showcase"]["pilot_count"], 1)
            self.assertIn("T-155 Audit", md1.read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
