"""Unit tests for Wave 5 Track A1 (school_suggest, quad_uncertainty, runner) & Track C1 (scheme wool.png)."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from fastapi import FastAPI
from fastapi.testclient import TestClient

from cps import studio_extensions
from cps.carpetpedia_app import create_carpetpedia_app
from cps.tools.colab import run_wave4_all


class TestWave5TrackA1AndC1(unittest.TestCase):
    def test_school_suggest_and_quad_uncertainty(self):
        with tempfile.TemporaryDirectory() as td:
            data_dir = Path(td) / "data"
            work_dir = Path(td) / "work"
            rugs_dir = data_dir / "rugs"
            data_dir.mkdir(); work_dir.mkdir(); rugs_dir.mkdir()
            (rugs_dir / "r1.json").write_text(json.dumps({
                "id": "r1",
                "w": 600,
                "h": 900,
                "layout": {"field": {"x": 0.15, "y": 0.15, "w": 0.7, "h": 0.7}},
                "marks": [{"zone": "field", "motif": "buta"}],
            }), encoding="utf-8")

            app = FastAPI()
            studio_extensions.install_extensions(app, str(data_dir), str(work_dir), d_rugs=str(rugs_dir))
            client = TestClient(app)

            r_sch = client.get("/api/rugs/r1/school_suggest")
            self.assertEqual(r_sch.status_code, 200)
            self.assertIn("model_present", r_sch.json())

            q1 = [[0.1, 0.1], [0.9, 0.1], [0.9, 0.9], [0.1, 0.9]]
            q2 = [[0.18, 0.1], [0.9, 0.1], [0.9, 0.9], [0.1, 0.9]]
            r_unc = client.post("/api/rugs/r1/quad_uncertainty", json={"quads": [q1, q2]})
            self.assertEqual(r_unc.status_code, 200)
            self.assertTrue(r_unc.json()["needs_manual_review"])

    def test_merge_preds_helper(self):
        with tempfile.TemporaryDirectory() as td:
            p1 = Path(td) / "a.jsonl"
            p2 = Path(td) / "b.jsonl"
            out = Path(td) / "merged.jsonl"
            p1.write_text('{"task":"T2","rid":"r1"}\n', encoding="utf-8")
            p2.write_text('{"task":"T5","rid":"r2"}\n', encoding="utf-8")
            n = run_wave4_all.merge_preds([str(p1), str(p2)], str(out))
            self.assertEqual(n, 2)
            self.assertEqual(len(out.read_text(encoding="utf-8").strip().splitlines()), 2)

    def test_carpetpedia_scheme_wool_png(self):
        db_path = Path("data/carpetpedia_v1.sqlite")
        if not db_path.exists():
            self.skipTest("carpetpedia_v1.sqlite not present")
        app = create_carpetpedia_app(db_path=db_path)
        client = TestClient(app)
        # Find a publishable scheme from DB
        import sqlite3
        con = sqlite3.connect(str(db_path))
        row = con.execute("SELECT id FROM schemes WHERE publishable_svg = 1 LIMIT 1").fetchone()
        con.close()
        if not row:
            self.skipTest("no publishable_svg scheme in db")
        fid = row[0]
        r = client.get(f"/sxem/{fid}/wool.png?palette=karabakh&age=0.2")
        self.assertEqual(r.status_code, 200)
        self.assertEqual(r.headers["content-type"], "image/png")
        self.assertTrue(r.content.startswith(b"\x89PNG"))


if __name__ == "__main__":
    unittest.main()
