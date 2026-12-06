"""Unit tests for T-020, T-031, T-069, T-070, T-071, T-072 (FastAPI + core)."""
from __future__ import annotations

import io
import json
import tempfile
import unittest
import zipfile
from pathlib import Path

from fastapi import FastAPI
from fastapi.testclient import TestClient

from cps import carpetpedia_extensions, editorial_engine, latif_registry, scheme_passport, studio_extensions, touchdesigner_export
from cps.tools.t028_diacritic_audit import run_diacritic_audit


class TestEditorialEngineT020(unittest.TestCase):
    def test_starter_articles_pass_strict_provenance_validation(self):
        arts = editorial_engine.load_articles()
        self.assertGreaterEqual(len(arts), 2)
        smap = editorial_engine.load_sources_map()
        for a in arts:
            errs = editorial_engine.validate_article(a, smap)
            self.assertEqual(errs, [], f"Article {a.get('slug')} errors: {errs}")
            html_az, noindex = editorial_engine.render_article_page(a, "az", smap)
            self.assertTrue(noindex)  # status=review must be noindex
            self.assertIn("dec-layer", html_az)
            self.assertIn("noindex,follow", html_az)

    def test_validator_rejects_book_without_page_and_published_without_editor(self):
        bad = {
            "slug": "bad-art",
            "status": "published",
            "verified_by": "",
            "title": {"az": "Halı testi", "en": "Тест кириллицы", "ru": "Тест"},
            "summary": {"az": "a", "en": "b", "ru": "c"},
            "sections": [{
                "heading": {"az": "h", "en": "h", "ru": "h"},
                "body": {"az": "b", "en": "b", "ru": "b"},
                "citations": [{"source_id": "src:kerimov_vol1", "locator": ""}],
            }],
        }
        errs = editorial_engine.validate_article(bad)
        joined = "\n".join(errs)
        self.assertIn("verified_by", joined)
        self.assertIn("Cyrillic", joined)
        self.assertIn("Turkish stop-word", joined)
        self.assertIn("missing page/table locator", joined)


class TestTouchDesignerBundleT031(unittest.TestCase):
    def test_zip_bundle_contains_all_td_files(self):
        sch = {"w": 6, "h": 4, "rows": ["112211", "123321", "123321", "112211"], "palette": ["#000000", "#1f3152", "#a62c28", "#efe6d2"]}
        blob = touchdesigner_export.build_td_bundle_zip(sch, slug="test_gol")
        with zipfile.ZipFile(io.BytesIO(blob)) as zf:
            names = set(zf.namelist())
            for req in ("manifest.json", "pattern.svg", "geometry.json", "palette.csv", "instances.csv", "td_loader.py", "README.md"):
                self.assertIn(req, names)
            man = json.loads(zf.read("manifest.json").decode("utf-8"))
            self.assertEqual(man["knots_w"], 6)
            self.assertEqual(man["knots_h"], 4)
            self.assertEqual(man["instance_count"], 24)


class TestLatifAndPassportAndRoutes(unittest.TestCase):
    def test_latif_registry_and_scheme_passport(self):
        st = latif_registry.get_latif_status()
        self.assertEqual(st["brand"], "Latif")
        self.assertGreaterEqual(st["components_count"], 6)

        idx = scheme_passport.SchemePassportIndex()
        res = idx.query(limit=20)
        self.assertGreater(res["total_indexed"], 1000)

    def test_diacritic_audit_runs_on_1060_entries(self):
        with tempfile.TemporaryDirectory() as td:
            rep = Path(td) / "rep.md"
            res = run_diacritic_audit(report_path=str(rep))
            self.assertEqual(res["total"], 1060)
            self.assertGreater(res["exact_dups"], 0)
            self.assertTrue(rep.exists())

    def test_fastapi_routes_studio_and_carpetpedia(self):
        with tempfile.TemporaryDirectory() as td:
            app = FastAPI()
            data_dir = Path(td) / "data"
            work_dir = Path(td) / "work"
            rugs_dir = data_dir / "rugs"
            rugs_dir.mkdir(parents=True)
            work_dir.mkdir(parents=True)
            (rugs_dir / "r1.json").write_text(json.dumps({"id": "r1", "school": "guba"}), encoding="utf-8")
            (work_dir / "s1.json").write_text(json.dumps({
                "id": "s1",
                "matrix": {"w": 4, "h": 4, "rows": ["1111", "1221", "1221", "1111"]},
                "palette": ["#1f3152", "#a62c28", "#efe6d2"],
            }), encoding="utf-8")

            studio_extensions.install_extensions(app, str(data_dir), str(work_dir), d_rugs=str(rugs_dir))
            carpetpedia_extensions.install_carpetpedia_extensions(app, data_dir=str(data_dir))
            c = TestClient(app)

            self.assertEqual(c.get("/api/latif/status").status_code, 200)
            self.assertEqual(c.get("/api/schemes/passport?limit=10").status_code, 200)
            self.assertEqual(c.get("/api/gold/fringe_suspects").status_code, 200)
            td_r = c.get("/api/patterns/s1/td_bundle.zip")
            self.assertEqual(td_r.status_code, 200)
            self.assertEqual(td_r.headers["content-type"], "application/zip")

            self.assertEqual(c.get("/api/articles").status_code, 200)
            self.assertEqual(c.get("/meqale").status_code, 200)
            self.assertEqual(c.get("/meqale/xalca-strukturu-dekonstruksiya").status_code, 200)
            self.assertEqual(c.get("/en/articles/xalca-strukturu-dekonstruksiya").status_code, 200)
            self.assertEqual(c.get("/ru/articles/xalca-strukturu-dekonstruksiya").status_code, 200)
            self.assertEqual(c.get("/latif").status_code, 200)
            self.assertEqual(c.get("/en/latif").status_code, 200)
            self.assertEqual(c.get("/ru/latif").status_code, 200)


if __name__ == "__main__":
    unittest.main()
