"""Unit tests for Wave 7 T-138 (Revision Center tabs) and T-139 (Showcase Pool & 7-point checklist)."""
from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

from fastapi import FastAPI
from fastapi.testclient import TestClient
from PIL import Image

CPS_DIR = Path(__file__).resolve().parents[1]
if str(CPS_DIR) not in sys.path:
    sys.path.insert(0, str(CPS_DIR))


def _rect_layout(with_zones: bool = True) -> dict:
    lay = {
        "quad": [[0.05, 0.05], [0.95, 0.05], [0.95, 0.95], [0.05, 0.95]],
        "quad_status": "confirmed",
    }
    if with_zones:
        lay["field"] = {"status": "confirmed", "curves": [[[0.2, 0.2], [0.8, 0.2], [0.8, 0.8], [0.2, 0.8]]]}
        lay["bands"] = {"status": "confirmed", "cuts": [0.1, 0.2]}
    return lay


def _make_revision_app(td: str):
    os.environ["CPS_NO_SCHED"] = "1"
    data_dir = Path(td) / "data"
    work_dir = Path(td) / "work"
    rugs_dir = data_dir / "rugs"
    img_dir = data_dir / "rug_img"
    for p in (data_dir, work_dir, rugs_dir, img_dir):
        p.mkdir(parents=True, exist_ok=True)

    # Work scheme for recolor testing
    (work_dir / "t01_f01.json").write_text(json.dumps({
        "id": "t01_f01",
        "meta": {"name_az": "Buta", "translation": "Бута", "motif": "buta"},
        "palette": ["#f5f0e6", "#9a2b25"],
        "matrix": {"w": 4, "h": 4, "rows": ["0110", "1111", "1111", "0110"]},
    }), encoding="utf-8")

    # Small synthetic JPEG for SchemeFit preview on rug_hi_a
    im = Image.new("RGB", (240, 240), (165, 48, 42))
    im.save(img_dir / "rug_hi_a.jpg", format="JPEG")

    # 1. Fully Showcase-ready Hi-Res rectified rug (Karabakh)
    (rugs_dir / "rug_hi_a.json").write_text(json.dumps({
        "id": "rug_hi_a",
        "title": "Karabakh Dragon HiRes",
        "school": "karabakh",
        "school_by": "human",
        "museum": "Azerbaijan Carpet Museum",
        "size": "200x140",
        "w": 1600,
        "h": 1200,
        "frame": "whole",
        "layout": _rect_layout(True),
        "showcase_desc": {"status": "draft", "ru": "Антикварный карабахский ковёр с крупными медальонами и растительным орнаментом."},
        "marks": [
            {
                "id": "m_hi_1",
                "box": [0.25, 0.25, 0.4, 0.4],
                "zone": "field",
                "status": "confirmed",
                "certainty": "sure",
                "motif": "buta",
                "scheme": "t01_f01",
            },
        ],
    }), encoding="utf-8")

    # 2. Twin candidate Hi-Res rectified rug (missing museum, has school_suggest Baku vs Shirvan)
    (rugs_dir / "rug_hi_b.json").write_text(json.dumps({
        "id": "rug_hi_b",
        "title": "Baku or Shirvan Carpet",
        "w": 1400,
        "h": 1100,
        "frame": "whole",
        "layout": _rect_layout(False),
        "same": [{"id": "rug_hi_a", "score": 82}],
        "school_suggest": {
            "school": "baku",
            "confidence": 0.46,
            "probs": {"baku": 0.46, "shirvan": 0.43, "guba": 0.11},
            "top3": [{"school": "baku", "p": 0.46}, {"school": "shirvan", "p": 0.43}, {"school": "guba", "p": 0.11}],
        },
        "marks": [
            {
                "id": "m_hi_2",
                "box": [0.1, 0.1, 0.3, 0.3],
                "zone": "border",
                "status": "confirmed",
                "scheme": "t01_f01",
            },
        ],
    }), encoding="utf-8")

    # 3. Clear Guba Hi-Res rectified rug with T-115 suggestion
    (rugs_dir / "rug_hi_c.json").write_text(json.dumps({
        "id": "rug_hi_c",
        "title": "Quba Perepedil HiRes",
        "w": 1500,
        "h": 1200,
        "frame": "whole",
        "layout": _rect_layout(True),
        "school_suggest": {
            "school": "guba",
            "confidence": 0.91,
            "probs": {"guba": 0.91, "shirvan": 0.06, "baku": 0.03},
            "top3": [{"school": "guba", "p": 0.91}, {"school": "shirvan", "p": 0.06}, {"school": "baku", "p": 0.03}],
        },
        "marks": [],
    }), encoding="utf-8")

    # 4. Low-res / unrectified rug — must be excluded by default rect_hires=1
    (rugs_dir / "rug_low.json").write_text(json.dumps({
        "id": "rug_low",
        "title": "LowRes Unrectified",
        "w": 640,
        "h": 480,
        "frame": "whole",
        "layout": {},
        "same": [{"id": "rug_hi_a", "score": 70}],
        "school_suggest": {
            "school": "shirvan",
            "confidence": 0.78,
            "top3": [{"school": "shirvan", "p": 0.78}],
        },
        "marks": [
            {
                "id": "m_low_1",
                "box": [0.2, 0.2, 0.3, 0.3],
                "zone": "field",
                "status": "confirmed",
                "scheme": "t01_f01",
            },
        ],
    }), encoding="utf-8")

    # twin_pairs.json entry for rug_hi_a ~ rug_hi_b and rug_hi_a ~ rug_low
    (data_dir / "twin_pairs.json").write_text(json.dumps({
        "rug_hi_a~rug_hi_b": {"n": 64, "cov": 0.89, "why": ["sift", "inv"]},
        "rug_hi_a~rug_low": {"n": 40, "cov": 0.65, "why": ["sift"]},
    }), encoding="utf-8")

    import studio_extensions as SE
    app = FastAPI()
    SE.install_extensions(app, str(data_dir), str(work_dir))
    return app, data_dir, rugs_dir


class TestRevisionCenterAndShowcase(unittest.TestCase):
    def test_t138_twins_filter_and_bulk_actions(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            app, _, rugs_dir = _make_revision_app(td)
            client = TestClient(app)

            # Default rect_hires=1 shows only rug_hi_a ~ rug_hi_b
            r_def = client.get("/api/revision/twins")
            self.assertEqual(r_def.status_code, 200)
            body = r_def.json()
            self.assertTrue(body["ok"])
            self.assertTrue(body["rect_hires"])
            self.assertEqual(len(body["pairs"]), 1)
            pair = body["pairs"][0]
            self.assertEqual({pair["a"], pair["b"]}, {"rug_hi_a", "rug_hi_b"})
            self.assertGreaterEqual(pair["sim_pct"], 85.0)
            self.assertEqual(pair["status"], "pending")

            # rect_hires=0 includes low-res pair too
            r_all = client.get("/api/revision/twins?rect_hires=0")
            self.assertEqual(r_all.status_code, 200)
            self.assertEqual(len(r_all.json()["pairs"]), 2)

            # Bulk "same" marks symmetrical same_ok & propagates empty museum field
            r_same = client.post("/api/revision/twins/bulk", json={
                "action": "same",
                "pairs": [{"a": "rug_hi_a", "b": "rug_hi_b"}],
            })
            self.assertEqual(r_same.status_code, 200)
            self.assertEqual(r_same.json()["updated"], 1)

            rb = json.loads((rugs_dir / "rug_hi_b.json").read_text(encoding="utf-8"))
            self.assertTrue(rb["same_ok"]["rug_hi_a"]["ok"])
            self.assertEqual(rb["museum"], "Azerbaijan Carpet Museum")

            # Pending drops to 0, resolved becomes 1
            r_after = client.get("/api/revision/twins").json()
            self.assertEqual(r_after["counts"]["pending"], 0)
            self.assertEqual(r_after["counts"]["resolved"], 1)

            # Bulk "diff" on low-res pair works cleanly
            r_diff = client.post("/api/revision/twins/bulk", json={
                "action": "diff",
                "pairs": [{"a": "rug_hi_a", "b": "rug_low"}],
            })
            self.assertEqual(r_diff.status_code, 200)
            r_res = client.get("/api/revision/twins?rect_hires=0&status=resolved").json()
            self.assertEqual(len(r_res["pairs"]), 2)

            # Invalid action returns 400
            self.assertEqual(
                client.post("/api/revision/twins/bulk", json={"action": "bogus", "pairs": [{"a": "rug_hi_a", "b": "rug_hi_b"}]}).status_code,
                400,
            )

    def test_t138_schools_t115_baku_shirvan_and_bulk_confirm(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            app, _, rugs_dir = _make_revision_app(td)
            client = TestClient(app)

            # Default rect_hires=1 returns rug_hi_b and rug_hi_c (excludes rug_low)
            r_pend = client.get("/api/revision/schools")
            self.assertEqual(r_pend.status_code, 200)
            d = r_pend.json()
            self.assertEqual(d["counts"]["pending"], 2)
            self.assertEqual(d["counts"]["baku_shirvan"], 1)
            rids = {it["rid"] for it in d["items"]}
            self.assertEqual(rids, {"rug_hi_b", "rug_hi_c"})

            # Filter baku_shirvan isolates rug_hi_b
            r_bs = client.get("/api/revision/schools?filter=baku_shirvan")
            self.assertEqual(r_bs.status_code, 200)
            bs_items = r_bs.json()["items"]
            self.assertEqual([x["rid"] for x in bs_items], ["rug_hi_b"])
            self.assertTrue(bs_items[0]["is_baku_shirvan"])
            self.assertAlmostEqual(bs_items[0]["p_baku"], 0.46)
            self.assertAlmostEqual(bs_items[0]["p_shirvan"], 0.43)

            # rect_hires=0 exposes rug_low too
            self.assertEqual(client.get("/api/revision/schools?rect_hires=0").json()["counts"]["pending"], 3)

            # Bulk confirm without explicit school uses T-115 top suggestion
            r_ok = client.post("/api/revision/schools/bulk", json={
                "items": [{"rid": "rug_hi_b", "school": "shirvan"}, {"rid": "rug_hi_c"}],
            })
            self.assertEqual(r_ok.status_code, 200)
            self.assertEqual(r_ok.json()["updated"], 2)

            rb = json.loads((rugs_dir / "rug_hi_b.json").read_text(encoding="utf-8"))
            rc = json.loads((rugs_dir / "rug_hi_c.json").read_text(encoding="utf-8"))
            self.assertEqual(rb["school"], "shirvan")
            self.assertEqual(rc["school"], "guba")
            self.assertEqual(client.get("/api/revision/schools").json()["counts"]["pending"], 0)
            conf_resp = client.get("/api/revision/schools?filter=confirmed").json()
            self.assertGreaterEqual(conf_resp["counts"]["confirmed"], 2)
            self.assertTrue({"rug_hi_b", "rug_hi_c"}.issubset({x["rid"] for x in conf_resp["items"]}))

    def test_t138_recolors_schemefit_and_bulk_etalon(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            app, data_dir, rugs_dir = _make_revision_app(td)
            client = TestClient(app)

            r_list = client.get("/api/revision/recolors")
            self.assertEqual(r_list.status_code, 200)
            d = r_list.json()
            # Only rectified hi-res marks (rug_hi_a/m_hi_1 and rug_hi_b/m_hi_2), excludes rug_low
            self.assertEqual(d["counts"]["pending"], 2)
            by_key = {(it["rid"], it["mark_id"]): it for it in d["items"]}
            self.assertIn(("rug_hi_a", "m_hi_1"), by_key)
            self.assertIn(("rug_hi_b", "m_hi_2"), by_key)

            it_a = by_key[("rug_hi_a", "m_hi_1")]
            self.assertIn("/api/patterns/t01_f01/pbr_preview.png", it_a["pbr_img"])
            self.assertTrue(it_a["preview"]["palette"])
            self.assertTrue(it_a["preview"]["rows"])

            # rect_hires=0 includes rug_low/m_low_1
            self.assertEqual(client.get("/api/revision/recolors?rect_hires=0").json()["counts"]["pending"], 3)

            # Bulk "etalon" on rug_hi_a + "bad" on rug_hi_b
            r_et = client.post("/api/revision/recolors/bulk", json={
                "action": "etalon",
                "verified": True,
                "items": [{
                    "rid": "rug_hi_a",
                    "mark_id": "m_hi_1",
                    "scheme": "t01_f01",
                    "palette": it_a["preview"]["palette"],
                    "rows": it_a["preview"]["rows"],
                }],
            })
            self.assertEqual(r_et.status_code, 200)
            self.assertEqual(r_et.json()["updated"], 1)

            r_bad = client.post("/api/revision/recolors/bulk", json={
                "action": "bad",
                "items": [{"rid": "rug_hi_b", "mark_id": "m_hi_2", "scheme": "t01_f01"}],
            })
            self.assertEqual(r_bad.status_code, 200)
            self.assertEqual(r_bad.json()["updated"], 1)

            # Verify etalons JSONL and saved rug mark
            et_lines = (data_dir / "recolor_etalons.jsonl").read_text(encoding="utf-8").strip().splitlines()
            self.assertEqual(len(et_lines), 1)
            self.assertEqual(json.loads(et_lines[0])["rid"], "rug_hi_a")

            ra = json.loads((rugs_dir / "rug_hi_a.json").read_text(encoding="utf-8"))
            self.assertTrue(ra["marks"][0]["recolor"]["rows"])

            after = client.get("/api/revision/recolors").json()
            self.assertEqual(after["counts"]["pending"], 0)
            self.assertEqual(after["counts"]["etalon"], 1)
            self.assertEqual(after["counts"]["bad"], 1)

    def test_t139_showcase_pool_and_7_point_checklist(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            app, data_dir, _ = _make_revision_app(td)
            client = TestClient(app)

            # Initially empty
            r0 = client.get("/api/showcase/pool")
            self.assertEqual(r0.status_code, 200)
            self.assertEqual(r0.json()["total"], 0)

            # Add rug_hi_a (almost ready: 6/7 before recolor) and rug_hi_c (incomplete: 3/7)
            r_add = client.post("/api/showcase/pool", json={"action": "add", "rid": "rug_hi_a", "pilot": True})
            self.assertEqual(r_add.status_code, 200)
            self.assertEqual(r_add.json()["total"], 1)
            it_a = r_add.json()["items"][0]
            self.assertEqual(len(it_a["checklist"]), 7)
            self.assertEqual(it_a["done_steps"], 5)  # steps 1,2,3,4,6 done; 5 (recolor) & 7 (ready) pending
            self.assertFalse(it_a["ready"])
            self.assertEqual(it_a["next_todo"]["key"], "recolor_pbr")
            self.assertTrue(it_a["pilot"])

            # Save recolor etalon for rug_hi_a -> checklist jumps to 7/7 (100% ready!)
            client.post("/api/revision/recolors/bulk", json={
                "action": "etalon",
                "verified": True,
                "items": [{"rid": "rug_hi_a", "mark_id": "m_hi_1", "scheme": "t01_f01",
                           # T-156: сервер не достраивает эталон сам — только то, что проверил человек
                           "palette": ["#f5f0e6", "#9a2b25"], "rows": ["0110", "1111", "1111", "0110"]}],
            })
            # Add rug_hi_c too
            r_add2 = client.post("/api/showcase/pool", json={"action": "add", "rid": "rug_hi_c"})
            self.assertEqual(r_add2.status_code, 200)
            pool_view = r_add2.json()
            self.assertEqual(pool_view["total"], 2)
            self.assertEqual(pool_view["ready_count"], 1)
            self.assertEqual(set(pool_view["pool_ids"]), {"rug_hi_a", "rug_hi_c"})

            by_rid = {x["rid"]: x for x in pool_view["items"]}
            self.assertTrue(by_rid["rug_hi_a"]["ready"])
            self.assertEqual(by_rid["rug_hi_a"]["done_steps"], 7)
            self.assertEqual(by_rid["rug_hi_a"]["readiness_pct"], 100)
            self.assertIsNone(by_rid["rug_hi_a"]["next_todo"])

            self.assertFalse(by_rid["rug_hi_c"]["ready"])
            self.assertEqual(by_rid["rug_hi_c"]["done_steps"], 2)  # rect_hires + layout_zones

            # School filter
            r_kar = client.get("/api/showcase/pool?school=karabakh").json()
            self.assertEqual([x["rid"] for x in r_kar["items"]], ["rug_hi_a"])

            # Verify showcase_pool.json persisted cleanly
            saved_pool = json.loads((data_dir / "showcase_pool.json").read_text(encoding="utf-8"))
            self.assertEqual(len(saved_pool["items"]), 2)

            # Remove rug_hi_c
            r_rm = client.post("/api/showcase/pool", json={"action": "remove", "rid": "rug_hi_c"})
            self.assertEqual(r_rm.status_code, 200)
            self.assertEqual(r_rm.json()["pool_ids"], ["rug_hi_a"])

            # Missing rug returns 404
            self.assertEqual(
                client.post("/api/showcase/pool", json={"action": "add", "rid": "no_such_rug"}).status_code,
                404,
            )

    def test_t148_showcase_legacy_bounds_rings_and_publish_mode(self) -> None:
        import showcase_pool as SP
        legacy_rug = {
            "id": "cm_open_sample",
            "title": "Garagashli rug",
            "school": "guba",
            "license": "CC BY-SA 3.0",
            "w": 1200,
            "h": 1800,
            "frame": "whole",
            "layout": {
                "quad": [[0.05, 0.05], [0.95, 0.05], [0.95, 0.95], [0.05, 0.95]],
                "quad_status": "confirmed",
                "status": "edited",
                "bounds": [{"ix": 0.18, "iy": 0.11}],
                "rings": ["border", "field"],
            },
            "marks": [],
        }
        self.assertFalse(SP.evaluate_rug_checklist(legacy_rug)["open_license"])
        legacy_rug["url"] = "https://example.org/legacy-rug"
        ev = SP.evaluate_rug_checklist(legacy_rug)
        by_key = {c["key"]: c for c in ev["checklist"]}
        self.assertTrue(by_key["rect_hires"]["done"])
        self.assertTrue(by_key["layout_zones"]["done"])
        self.assertTrue(ev["open_license"])
        self.assertEqual(ev["publish_mode"], "open_photo")

        closed_rug = dict(legacy_rug, id="azcm_closed", license="Нац. музей ковра (только анализ)")
        ev_closed = SP.evaluate_rug_checklist(closed_rug)
        self.assertFalse(ev_closed["open_license"])
        self.assertEqual(ev_closed["publish_mode"], "reconstruction_2_5d")

    def test_t138_motif_reconcile_exposes_rect_hires_flag(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            app, _, _ = _make_revision_app(td)
            client = TestClient(app)
            body = client.get("/api/motifs/reconcile").json()
            crops = body["groups"][0]["crops"]
            by_rid = {c["rid"]: c for c in crops}
            self.assertTrue(by_rid["rug_hi_a"]["is_rect_hires"])
            self.assertFalse(by_rid["rug_low"]["is_rect_hires"])

    def test_studio_html_has_revision_center_tabs_and_showcase_filter(self) -> None:
        html = (CPS_DIR / "index.html").read_text(encoding="utf-8")
        for token in (
            "Центр ревизии",
            "['motifs','Узоры и схемы']",
            "['twins','Двойники']",
            "['schools','Школы']",
            "['recolors','Раскраски']",
            "['showcase','⭐ Витрина']",
            'id="rcnRectHiresChk"',
            "rectHires:true",
            "rcnBindShiftSelect",
            "/api/revision/twins",
            "/api/revision/twins/bulk",
            "/api/revision/schools",
            "/api/revision/schools/bulk",
            "/api/revision/recolors",
            "/api/revision/recolors/bulk",
            "/api/showcase/pool",
            "✓ Тот же",
            "✗ Другой",
            "Баку vs Ширван",
            "✓ Принять выбранные (T-115)",
            "rcnRcGood",  # T-156: пакетная кнопка «Похоже»
            "data-rc-ref",  # T-156: поштучное «В эталон»
            "🧶 2.5D ворс",
            'id="rgShowcaseBtn"',
            "async function showcaseLoad(",
            "R.fshowcase",
            "Что осталось:",
        ):
            self.assertIn(token, html, f"missing T-138/T-139 token in cps/index.html: {token}")


if __name__ == "__main__":
    unittest.main()
