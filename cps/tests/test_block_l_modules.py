"""Unit tests for Block L (T-076..T-085): Latif MLP, 7 articles, batch export, Loom, Atlas, bands /m, sitemap, health check."""
from __future__ import annotations

import io
import json
import tempfile
import unittest
import zipfile
from pathlib import Path

from fastapi import FastAPI
from fastapi.testclient import TestClient

from cps import (
    bands_micro,
    batch_export,
    carpetpedia_extensions,
    editorial_engine,
    latif_registry,
    loom_sandbox,
    school_atlas,
    studio_extensions,
)
from cps.tools.health_data_check import run_health_check


class TestBlockLModules(unittest.TestCase):
    def test_t077_all_seven_articles_valid_and_noindex(self):
        arts = editorial_engine.load_articles()
        self.assertGreaterEqual(len(arts), 7)
        smap = editorial_engine.load_sources_map()
        for a in arts:
            self.assertEqual(editorial_engine.validate_article(a, smap), [], a.get("slug"))

    def test_t078_batch_export_zip(self):
        sch = [
            {"id": "t09_f03", "name": "Quş", "table": 9, "fig": 3, "w": 4, "h": 4, "rows": ["1111", "1221", "1221", "1111"], "palette": ["#000000", "#a62c28", "#efe6d2"]},
        ]
        blob = batch_export.build_batch_export_zip(sch, pack_name="unit_pack")
        with zipfile.ZipFile(io.BytesIO(blob)) as zf:
            names = set(zf.namelist())
            self.assertIn("svg/t09_f03.svg", names)
            self.assertIn("json/t09_f03.json", names)
            self.assertIn("catalog.csv", names)
            self.assertIn("ATTRIBUTION.txt", names)
            self.assertIn("table 9", zf.read("ATTRIBUTION.txt").decode("utf-8"))

    def test_t079_loom_sandbox_svg_and_t080_atlas(self):
        svg = loom_sandbox.generate_loom_svg(school="guba_indigo", medallions=3, border_pct=18, motif_style="octagon")
        self.assertIn("<svg", svg)
        self.assertIn("layer-kunc", svg)
        self.assertIn("<path", svg)

        atlas = school_atlas.build_atlas_data()
        self.assertEqual(atlas["total_schools"], 7)

    def test_t082_bands_micro_queue_and_vote(self):
        with tempfile.TemporaryDirectory() as td:
            rdir = Path(td) / "rugs"
            rdir.mkdir()
            lpath = Path(td) / "bands.jsonl"
            (rdir / "r1.json").write_text(json.dumps({
                "id": "r1", "school": "guba",
                "layout": {"field": {"x": 0.15, "y": 0.15, "w": 0.7, "h": 0.7}},
            }), encoding="utf-8")

            nxt = bands_micro.next_bands_item(str(rdir), str(lpath))
            self.assertFalse(nxt["done"])
            self.assertEqual(nxt["item"]["id"], "r1")

            # Invalid ring count rejected
            bad = bands_micro.submit_bands_vote("r1", cuts=[0.2, 0.8], rings=["main"], d_rugs=str(rdir), log_path=str(lpath))
            self.assertFalse(bad["ok"])

            ok = bands_micro.submit_bands_vote("r1", cuts=[0.2, 0.8], rings=["stripe", "main", "minor"], who="tester", d_rugs=str(rdir), log_path=str(lpath))
            self.assertTrue(ok["ok"])
            saved = json.loads((rdir / "r1.json").read_text(encoding="utf-8"))
            self.assertEqual(saved["layout"]["bands"]["status"], "ok")
            self.assertTrue(bands_micro.next_bands_item(str(rdir), str(lpath))["done"])

    def test_t076_t078_t079_t080_t082_t085_fastapi_routes(self):
        with tempfile.TemporaryDirectory() as td:
            data_dir = Path(td) / "data"
            work_dir = Path(td) / "work"
            rugs_dir = data_dir / "rugs"
            rugs_dir.mkdir(parents=True)
            work_dir.mkdir(parents=True)
            (rugs_dir / "r1.json").write_text(json.dumps({
                "id": "r1", "layout": {"field": {"x": 0.2, "y": 0.2, "w": 0.6, "h": 0.6}},
            }), encoding="utf-8")
            (work_dir / "s1.json").write_text(json.dumps({
                "id": "s1", "matrix": {"w": 4, "h": 4, "rows": ["1111", "1221", "1221", "1111"]},
                "palette": ["#1f3152", "#a62c28", "#efe6d2"],
            }), encoding="utf-8")

            app = FastAPI()
            studio_extensions.install_extensions(app, str(data_dir), str(work_dir), d_rugs=str(rugs_dir))
            carpetpedia_extensions.install_carpetpedia_extensions(app, data_dir=str(data_dir))
            c = TestClient(app)

            # T-076 Latif registry
            lat = c.get("/api/latif/status")
            self.assertEqual(lat.status_code, 200)
            self.assertEqual(lat.json()["brand"], "Latif")

            # T-078 Pro batch export
            pk = c.post("/api/export/pack.zip", json={"ids": ["s1"]})
            self.assertEqual(pk.status_code, 200)
            self.assertEqual(pk.headers["content-type"], "application/zip")

            # T-079 Loom Sandbox
            self.assertEqual(c.get("/loom").status_code, 200)
            self.assertEqual(c.get("/en/loom").status_code, 200)
            self.assertEqual(c.get("/api/loom/generate.svg?school=karabakh&medallions=3").status_code, 200)

            # T-080 Atlas
            self.assertEqual(c.get("/atlas").status_code, 200)
            self.assertEqual(c.get("/ru/atlas").status_code, 200)
            self.assertEqual(c.get("/api/atlas/schools").json()["total_schools"], 7)

            # T-082 Bands /m
            self.assertEqual(c.get("/api/micro/bands_next").status_code, 200)

            # T-085 Dynamic sitemap excludes review articles
            sm = c.get("/sitemap-dynamic.xml")
            self.assertEqual(sm.status_code, 200)
            self.assertIn("https://carpets.wiki/atlas", sm.text)
            self.assertNotIn("xalca-strukturu-dekonstruksiya", sm.text)

    def test_t083_health_check_zero_errors(self):
        with tempfile.TemporaryDirectory() as td:
            res = run_health_check(report_path=str(Path(td) / "health.md"))
            self.assertEqual(res["errors"], [])
            self.assertGreaterEqual(res["articles_checked"], 7)


if __name__ == "__main__":
    unittest.main()
