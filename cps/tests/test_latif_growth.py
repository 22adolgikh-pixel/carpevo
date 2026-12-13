"""Unit tests for T-119: Latif weekly growth dashboard (/api/latif/growth + /latif-ai)."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from fastapi import FastAPI
from fastapi.testclient import TestClient

from cps import latif_growth, studio_extensions


class TestLatifGrowthT119(unittest.TestCase):
    def test_load_and_render_growth_html(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "latif_growth.jsonl"
            p.write_text(
                json.dumps({
                    "date": "2026-12-09",
                    "label": "week0",
                    "bench": {
                        "T1": {"n": 99, "f1": [0.594, 0.396, 0.796]},
                        "T5": {"n": 30, "le1": [0.7, 0.533, 0.833]},
                    },
                    "ops": {"auto_accept_coverage": 0.12, "kerimov_5plus": 37},
                }) + "\n",
                encoding="utf-8",
            )
            summary = latif_growth.get_growth_summary(path=str(p))
            self.assertEqual(summary["count"], 1)
            self.assertEqual(summary["latest"]["label"], "week0")
            for lang in ("ru", "en", "az"):
                html_out = latif_growth.render_growth_html(summary, lang=lang)
                self.assertIn("<svg", html_out)
                self.assertIn("59.4%", html_out)
                self.assertIn("12.0%", html_out)

    def test_api_latif_growth_endpoint(self):
        with tempfile.TemporaryDirectory() as td:
            data_dir = Path(td) / "data"
            work_dir = Path(td) / "work"
            rugs_dir = data_dir / "rugs"
            data_dir.mkdir()
            work_dir.mkdir()
            rugs_dir.mkdir()
            app = FastAPI()
            studio_extensions.install_extensions(app, str(data_dir), str(work_dir), d_rugs=str(rugs_dir))
            client = TestClient(app)
            r = client.get("/api/latif/growth")
            self.assertEqual(r.status_code, 200)
            j = r.json()
            self.assertIn("rows", j)
            self.assertIn("bench_specs", j)
            self.assertIn("ops_specs", j)


if __name__ == "__main__":
    unittest.main()
