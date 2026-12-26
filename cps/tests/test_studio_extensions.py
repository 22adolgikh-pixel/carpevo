"""Unit tests for T-016, T-019, T-053, T-056, T-057, T-058, T-061, T-062, T-063, T-064, T-067."""
from __future__ import annotations

import json
import tempfile
import unittest

from PIL import Image
from pathlib import Path

from fastapi import FastAPI
from fastapi.testclient import TestClient

from cps import band_zone, gold_gaps, studio_extensions, translation_queue


class TestBandZoneT058(unittest.TestCase):
    def test_field_border_and_corner_classification(self):
        rug = {
            "id": "r1",
            "layout": {
                "field": {"x": 0.2, "y": 0.2, "w": 0.6, "h": 0.6},
                "bands": {"cuts": [0.25, 0.75], "rings": ["stripe", "main", "minor"]},
            },
        }
        self.assertEqual(band_zone.classify_box_zone({"x": 0.4, "y": 0.4, "w": 0.1, "h": 0.1}, rug)["zone"], "field")
        self.assertEqual(band_zone.classify_box_zone({"x": 0.05, "y": 0.05, "w": 0.05, "h": 0.05}, rug)["zone"], "kunc")
        self.assertEqual(band_zone.classify_box_zone({"x": 0.45, "y": 0.08, "w": 0.1, "h": 0.04}, rug)["zone"], "ana_hashiye")
        self.assertEqual(band_zone.classify_box_zone({"x": 0.45, "y": 0.18, "w": 0.1, "h": 0.01}, rug)["zone"], "medaxil")
        self.assertEqual(band_zone.classify_box_zone({"x": 0.45, "y": 0.01, "w": 0.1, "h": 0.01}, rug)["zone"], "kicik_hashiye")

    def test_missing_field_returns_unknown(self):
        res = band_zone.classify_box_zone({"x": 0.4, "y": 0.4, "w": 0.1, "h": 0.1}, {"id": "r0", "layout": {}})
        self.assertEqual(res["zone"], "unknown")


class TestTranslationQueueT016(unittest.TestCase):
    def test_human_only_verification_and_audit_log(self):
        with tempfile.TemporaryDirectory() as td:
            dpath = Path(td) / "dictionary.json"
            lpath = Path(td) / "reviews.jsonl"
            dpath.write_text(json.dumps([
                {"id": "buta", "type": "ornament", "az": "Buta", "en": "Buta", "ru": "Бута", "translation_status": "draft"},
                {"id": "gol", "type": "ornament", "az": "Göl", "en": "Gol", "ru": "Гёль", "translation_status": "verified"},
            ]), encoding="utf-8")

            nxt = translation_queue.next_translation_item(str(dpath), str(lpath))
            self.assertFalse(nxt["done"])
            self.assertEqual(nxt["item"]["id"], "buta")

            # Script/bot reviewer is rejected
            bad = translation_queue.submit_translation_vote("buta", "approve", "script", dict_path=str(dpath), log_path=str(lpath))
            self.assertFalse(bad["ok"])

            # Human reviewer succeeds
            ok = translation_queue.submit_translation_vote(
                "buta", "edit", "aynur_az", az="Buta", en="Boteh / Buta", ru="Бута",
                dict_path=str(dpath), log_path=str(lpath),
            )
            self.assertTrue(ok["ok"])
            self.assertEqual(ok["status"], "verified")

            nxt2 = translation_queue.next_translation_item(str(dpath), str(lpath))
            self.assertTrue(nxt2["done"])


class TestGoldGapsT062(unittest.TestCase):
    def test_gold_gaps_finds_deficit(self):
        with tempfile.TemporaryDirectory() as td:
            rdir = Path(td) / "rugs"
            rdir.mkdir()
            (rdir / "r1.json").write_text(json.dumps({"id": "r1", "school": "nakhchivan", "frame": "whole"}), encoding="utf-8")
            (rdir / "r2.json").write_text(json.dumps({"id": "r2", "school": "guba", "gold": True, "frame": "whole"}), encoding="utf-8")
            res = gold_gaps.compute_gold_gaps(str(rdir), dict_path="cps/models/dictionary.json")
            self.assertGreater(res["summary"]["total_deficit_schools"], 0)
            self.assertIn("r1", res["priority_rug_ids"])


class TestStudioExtensionsRouterT067(unittest.TestCase):
    def test_all_extension_endpoints(self):
        with tempfile.TemporaryDirectory() as td:
            data_dir = Path(td) / "data"
            work_dir = Path(td) / "work"
            rugs_dir = data_dir / "rugs"
            data_dir.mkdir()
            work_dir.mkdir()
            rugs_dir.mkdir()

            (rugs_dir / "r100.json").write_text(json.dumps({
                "id": "r100",
                "school": "guba",
                "composition": "cici",
                "file_name": "guba_01.jpg",
                "source_id": "azcarpetmuseum",
                "layout": {"field": {"x": 0.2, "y": 0.2, "w": 0.6, "h": 0.6}},
                "marks": [{"id": "m1", "box": [0.3, 0.3, 0.2, 0.2], "status": "confirmed", "scheme": "t001_f01"}],
            }), encoding="utf-8")
            # T-156: эталону нужны фото с кропом и существующая схема
            (data_dir / "rug_img").mkdir(exist_ok=True)
            Image.new("RGB", (400, 400), (150, 40, 40)).save(data_dir / "rug_img" / "r100.jpg")
            (work_dir / "t001_f01.json").write_text(json.dumps({
                "id": "t001_f01", "matrix": {"w": 2, "h": 2, "rows": ["01", "10"]}, "palette": ["#fff", "#111"]}), encoding="utf-8")

            app = FastAPI()
            studio_extensions.install_extensions(app, str(data_dir), str(work_dir), d_rugs=str(rugs_dir))
            client = TestClient(app)

            # T-053
            r = client.get("/api/rugs/display_names")
            self.assertEqual(r.status_code, 200)
            self.assertIn("r100", r.json()["items"])

            # T-056 & T-057
            r = client.get("/api/scheme_tags")
            self.assertEqual(r.status_code, 200)
            r = client.get("/api/micro/kinship_next")
            self.assertEqual(r.status_code, 200)

            # T-019 guest invites
            inv = client.post("/api/expert/invites", json={"display_name": "Prof. Aliyev", "regions": ["caucasus"]})
            self.assertEqual(inv.status_code, 200)
            tok = inv.json()["token"]
            ver = client.get(f"/api/expert/verify?token={tok}")
            self.assertEqual(ver.status_code, 200)
            self.assertEqual(ver.json()["mode"], "expertise_only")
            bad = client.get("/api/expert/verify?token=wrong")
            self.assertEqual(bad.status_code, 403)

            # T-058
            bz = client.post("/api/rugs/r100/box_zone", json={"x": 0.4, "y": 0.4, "w": 0.1, "h": 0.1})
            self.assertEqual(bz.status_code, 200)
            self.assertEqual(bz.json()["zone"], "field")

            # T-061, T-062, T-063, T-071
            self.assertEqual(client.get("/api/twins/canonical").status_code, 200)
            self.assertEqual(client.get("/api/gold/gaps").status_code, 200)
            self.assertEqual(client.get("/api/incubator/clusters").status_code, 200)
            fr = client.get("/api/gold/fringe_suspects")
            self.assertEqual(fr.status_code, 200)
            self.assertIn("truncated_count", fr.json())

            # T-088: exercise the real endpoint with a tiny deterministic bank.
            from unittest.mock import patch
            import numpy as np
            from cps import wool_scheme_search as wss

            path = Path(td) / 'bank.npz'
            np.savez(path, ids=np.array(['fixture']), bank=np.ones((1, 1, 768), dtype=np.float32))
            with patch.object(wss, 'get_searcher', return_value=wss.WoolSchemeSearcher(path)):
                ws = client.post("/api/rugs/r100/wool_suggest", json={"box": [0.3, 0.3, 0.2, 0.2], "emb_768": [0.01] * 768})
                self.assertEqual(ws.status_code, 200)
                self.assertEqual(ws.json()['count'], 1)
            with patch.object(wss, 'get_searcher', return_value=wss.WoolSchemeSearcher(Path(td)/'missing', Path(td)/'missing2')):
                ws = client.post("/api/rugs/r100/wool_suggest", json={})
                self.assertEqual(ws.status_code, 503)
                self.assertEqual(ws.json()['error'], 'wool_mlp_bank_missing')
            rb = client.post("/api/rugs/r100/refine_box", json={"box": [0.3, 0.3, 0.2, 0.2], "scheme_id": "missing_id"})
            self.assertIn(rb.status_code, (404, 501))

            # T-097 recolor ML export & T-101 auto_decompose & /roadmap
            rs = client.post(
                "/api/rugs/r100/recolor_save",
                json={"scheme": "t001_f01", "mark_id": "m1", "verified": True, "rows": ["01", "10"], "palette": ["#ffffff", "#111111"], "who": "tester"},
            )
            self.assertEqual(rs.status_code, 200)
            self.assertTrue(rs.json()["saved"])
            ad = client.post("/api/rugs/r100/auto_decompose", json={})
            self.assertIn(ad.status_code, (200, 404, 501))
            rm = client.get("/roadmap")
            self.assertEqual(rm.status_code, 200)
            self.assertIn("Visual Roadmap", rm.text)


if __name__ == "__main__":
    unittest.main()
