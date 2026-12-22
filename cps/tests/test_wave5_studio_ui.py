"""Unit tests for Wave 5 T-126 (wide pattern panel, filter, likes, families),
T-127 (recolor tools, symmetry, repeat/prev apply, scheme variants, live mission counter),
and T-128 (Step 3 right panel polish, multi-select variant, merged cross-carpet search).
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

from fastapi import FastAPI
from fastapi.testclient import TestClient

CPS_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = CPS_DIR.parent
if str(CPS_DIR) not in sys.path:
    sys.path.insert(0, str(CPS_DIR))


def _make_full_test_app(td: str):
    os.environ["CPS_NO_SCHED"] = "1"
    data_dir = Path(td) / "data"
    work_dir = Path(td) / "work"
    rugs_dir = data_dir / "rugs"
    img_dir = data_dir / "rug_img"
    out_dir = data_dir / "out"
    for p in (data_dir, work_dir, rugs_dir, img_dir, out_dir):
        p.mkdir(parents=True, exist_ok=True)

    # Minimal work scheme
    sch = {
        "id": "t01_f01",
        "meta": {"name_az": "Buta", "motif": "buta"},
        "palette": ["#f5f0e6", "#8c2f24", "#1f3152"],
        "matrix": {
            "w": 4,
            "h": 4,
            "rows": ["0110", "1221", "1221", "0110"],
        },
    }
    (work_dir / "t01_f01.json").write_text(json.dumps(sch), encoding="utf-8")

    # Minimal rug card
    (rugs_dir / "rug_test_1.json").write_text(json.dumps({
        "id": "rug_test_1",
        "title": "Test Rug 1",
        "w": 200,
        "h": 300,
        "marks": [
            {
                "id": "m1",
                "box": [0.1, 0.1, 0.2, 0.2],
                "zone": "field",
                "status": "confirmed",
                "scheme": "t01_f01",
                "group": "m1",
                "variant": "color",
            }
        ],
    }), encoding="utf-8")

    (rugs_dir / "rug_test_2.json").write_text(json.dumps({
        "id": "rug_test_2",
        "title": "Test Rug 2",
        "w": 200,
        "h": 300,
        "marks": [
            {
                "id": "m2",
                "box": [0.2, 0.2, 0.2, 0.2],
                "zone": "field",
                "status": "confirmed",
                "scheme": "t01_f01",
                "group": "m2",
                "recolor": {
                    "palette": ["#ffffff", "#aa1122"],
                    "rows": ["0110", "1111", "1111", "0110"],
                    "by": "tester",
                    "t": 1700000000,
                },
            }
        ],
    }), encoding="utf-8")

    import rugs as RUGS
    app = FastAPI()
    RUGS.install(app, str(data_dir), str(work_dir))
    return app, data_dir, rugs_dir


class TestWave5StudioUI(unittest.TestCase):
    def test_t126_kinship_families_and_passport(self) -> None:
        from cps.scheme_passport import SchemePassportIndex, build_scheme_families

        kinship = json.loads((CPS_DIR / "models" / "scheme_kinship.json").read_text(encoding="utf-8"))
        built = build_scheme_families(kinship)
        families = built["families"]
        family_of = built["family_of"]

        self.assertGreater(len(families), 100)
        self.assertEqual(len(family_of), kinship["scheme_count"])
        # No mega-chain component > 12 members
        self.assertLessEqual(max(len(f["members"]) for f in families.values()), 12)
        multi = [f for f in families.values() if len(f["members"]) > 1]
        self.assertGreater(len(multi), 20)

        idx = SchemePassportIndex(repo_root=REPO_ROOT)
        passports = idx.load()
        self.assertIn("t01_f01", passports)
        self.assertTrue(passports["t01_f01"]["is_bw"])
        self.assertIsNotNone(passports["t01_f01"]["family_id"])
        self.assertGreaterEqual(len(passports["t01_f01"]["family_members"]), 2)

    def test_t126_likes_and_families_endpoints(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            app, data_dir, _ = _make_full_test_app(td)
            client = TestClient(app)

            # Scheme families endpoint
            rf = client.get("/api/scheme_families")
            self.assertEqual(rf.status_code, 200)
            jf = rf.json()
            self.assertGreater(jf["family_count"], 100)
            self.assertGreater(jf["multi_family_count"], 20)
            self.assertIn("t01_f01", jf["family_of"])

            # Scheme likes endpoints
            r0 = client.get("/api/schemes/likes")
            self.assertEqual(r0.status_code, 200)
            self.assertEqual(r0.json()["ids"], [])

            # Toggle on
            r1 = client.post("/api/schemes/t01_f01/like", json={})
            self.assertEqual(r1.status_code, 200)
            self.assertTrue(r1.json()["liked"])
            self.assertEqual(r1.json()["ids"], ["t01_f01"])

            # Explicit add second scheme
            r2 = client.post("/api/schemes/t01_f02/like", json={"on": True})
            self.assertEqual(r2.status_code, 200)
            self.assertTrue(r2.json()["liked"])
            self.assertEqual(set(r2.json()["ids"]), {"t01_f01", "t01_f02"})

            # Toggle off first
            r3 = client.post("/api/schemes/t01_f01/like", json={"on": False})
            self.assertEqual(r3.status_code, 200)
            self.assertFalse(r3.json()["liked"])
            self.assertEqual(r3.json()["ids"], ["t01_f02"])

            likes_file = data_dir / "scheme_likes.json"
            self.assertTrue(likes_file.exists())

    def test_t127_recolor_save_last_recolor_and_scheme_variants(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            app, data_dir, _ = _make_full_test_app(td)
            client = TestClient(app)

            # Fallback last_recolor from rug_test_2 mark when jsonl doesn't exist yet
            rl0 = client.get("/api/schemes/t01_f01/last_recolor", params={"exclude_rid": "rug_test_1", "exclude_mark": "m1"})
            self.assertEqual(rl0.status_code, 200)
            self.assertTrue(rl0.json()["found"])
            self.assertEqual(rl0.json()["rid"], "rug_test_2")

            # Baseline mission count
            m0 = client.get("/api/micro/mission").json()
            rc_goal0 = next(g for g in m0["goals"] if g["id"] == "recolor")

            # T-156: эталону нужно фото с непустым кропом
            from PIL import Image
            Image.new("RGB", (400, 400), (150, 40, 40)).save(data_dir / "rug_img" / "rug_test_1.jpg")

            # Save recolor -> returns live etalon_count matching /api/micro/mission
            rs = client.post("/api/rugs/rug_test_1/recolor_save", json={
                "mark_id": "m1",
                "scheme": "t01_f01",
                "verified": True,  # T-156
                "box": [0.1, 0.1, 0.2, 0.2],
                "angle": 90,
                "flip": 0,
                "palette": ["#f5f0e6", "#991122"],
                "rows": ["0110", "1111", "1111", "0110"],
                "who": "hydrogen",
            })
            self.assertEqual(rs.status_code, 200)
            js = rs.json()
            self.assertTrue(js["ok"])
            self.assertEqual(js["etalon_count"], rc_goal0["done"] + 1)

            m1 = client.get("/api/micro/mission").json()
            rc_goal1 = next(g for g in m1["goals"] if g["id"] == "recolor")
            self.assertEqual(rc_goal1["done"], js["etalon_count"])

            # Now last_recolor from another rug picks up the new jsonl entry
            rl1 = client.get("/api/schemes/t01_f01/last_recolor", params={"exclude_rid": "rug_test_2", "exclude_mark": "m2"})
            self.assertEqual(rl1.status_code, 200)
            self.assertTrue(rl1.json()["found"])
            self.assertEqual(rl1.json()["rid"], "rug_test_1")
            self.assertEqual(rl1.json()["angle"], 90)

            # Create local scheme variant linked to parent scheme
            rv = client.post("/api/scheme_variants", json={
                "parent_id": "t01_f01",
                "name": "Бута с двойным крючком",
                "palette": ["#ffffff", "#8c2f24"],
                "rows": ["0110", "1001", "1001", "0110"],
                "rid": "rug_test_1",
                "mark_id": "m1",
            })
            self.assertEqual(rv.status_code, 200)
            jv = rv.json()
            self.assertTrue(jv["ok"])
            vid = jv["variant"]["id"]
            self.assertEqual(jv["variant"]["parent_id"], "t01_f01")
            self.assertTrue(vid.startswith("t01_f01_v"))

            # List variants by parent_id
            rv_list = client.get("/api/scheme_variants", params={"parent_id": "t01_f01"})
            self.assertEqual(rv_list.status_code, 200)
            self.assertEqual(rv_list.json()["count"], 1)
            self.assertEqual(rv_list.json()["variants"][0]["id"], vid)

            # Verify /api/schemes/{sid}/recolors returns both etalon and variant
            rc_list = client.get("/api/schemes/t01_f01/recolors")
            self.assertEqual(rc_list.status_code, 200)
            rc_items = rc_list.json()["items"]
            self.assertGreaterEqual(len(rc_items), 2)
            self.assertTrue(any(it["kind"] == "variant" for it in rc_items))
            self.assertTrue(any(it["kind"] == "etalon" for it in rc_items))

            # Variant matrix is resolvable via /api/schemes/{vid}/matrix
            rm = client.get(f"/api/schemes/{vid}/matrix")
            self.assertEqual(rm.status_code, 200)
            self.assertEqual(rm.json()["rows"], ["0110", "1001", "1001", "0110"])

    def test_t128_variant_multiselect_and_recolor_persistence(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            app, _, _ = _make_full_test_app(td)
            client = TestClient(app)

            # 1. Combined "color,detail" (also reversed "detail,color" & list)
            for raw_var, expected in [
                ("color", "color"),
                ("detail", "detail"),
                ("", ""),
                ("color,detail", "color,detail"),
                ("detail,color", "color,detail"),
                (["detail", "color"], "color,detail"),
                ("unknown_val", ""),
            ]:
                r = client.post("/api/rugs/rug_test_1", json={
                    "marks": [{
                        "id": "m1",
                        "box": [0.1, 0.1, 0.2, 0.2],
                        "zone": "field",
                        "status": "confirmed",
                        "scheme": "t01_f01",
                        "scheme_variant": "t01_f01_v1",
                        "variant": raw_var,
                        "recolor": {"palette": ["#ffffff", "#112233"], "rows": ["01", "10"]},
                    }]
                })
                self.assertEqual(r.status_code, 200)
                mk = r.json()["marks"][0]
                self.assertEqual(mk["variant"], expected)
                self.assertEqual(mk["scheme_variant"], "t01_f01_v1")
                self.assertEqual(mk["recolor"]["palette"], ["#ffffff", "#112233"])

    def test_global_heavy_status_endpoint_and_header_indicator(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            app, _, _ = _make_full_test_app(td)
            client = TestClient(app)
            r = client.get("/api/heavy")
            self.assertEqual(r.status_code, 200)
            j = r.json()
            self.assertIn("elapsed_s", j)
            self.assertIn("ui_elapsed_s", j)
            self.assertIn("bg_tasks", j)
            self.assertIsInstance(j["bg_tasks"], list)

        html = (CPS_DIR / "index.html").read_text(encoding="utf-8")
        self.assertIn('id="srvBusy"', html)
        self.assertIn("pollHeavyStatus", html)
        self.assertIn("fmtHeavyDur", html)

    def test_studio_html_contains_t126_t127_t128_controls(self) -> None:
        html = (CPS_DIR / "index.html").read_text(encoding="utf-8")

        # T-126: Wide panel 460-500px, compact filter, likes, families
        self.assertIn("#rgEditV.step-patterns{grid-template-columns:480px minmax(0,1fr) 300px}", html)
        self.assertIn('data-pflt="field"', html)
        self.assertIn('data-pflt="border"', html)
        self.assertIn('data-pflt="fav"', html)
        self.assertIn('id="rgFamTog"', html)
        self.assertIn("/api/scheme_families", html)
        self.assertIn("/api/schemes/likes", html)
        self.assertIn("rgschlike", html)

        # T-127: Recolor tools, symmetry, repeat/prev apply, variant, live mission counter
        for token in (
            'data-rcm="eraser"',
            'data-rcm="rect"',
            'data-rcm="pick"',
            'data-rcm="px"',
            'data-rcsym="h"',
            'data-rcsym="v"',
            'data-rcsym="4"',
            'id="rcSaveBtn"',
            'id="rcPrevRecolorBtn"',
            'id="rcSaveVariantBtn"',
            'id="rcMissionBar"',
            'id="rcColorMap"',
            'id="rcSchemeList"',
            'id="rcPrevMark"',
            'id="rcNextMark"',
            'id="rcRot90"',
            'id="rcFlipH"',
            'id="rcBoxRefine"',
            'id="rcSameMarks"',
            "syncDims",
            "/api/scheme_variants",
            "/last_recolor",
            "/recolors",
        ):
            self.assertIn(token, html)

        # T-128: 1-row orient without word 'положение', inline zone, multi-select variant, merged search
        self.assertNotIn("положение ${m.angle", html)
        self.assertIn(".rgorient{display:flex;align-items:center;gap:4px;flex-wrap:nowrap", html)
        self.assertIn('class="rgnmrow"', html)
        self.assertIn('id="rgZone" class="rgzonesel"', html)
        self.assertIn("varToggle", html)
        self.assertIn('data-mskind="exact"', html)
        self.assertIn('data-mskind="shape"', html)
        self.assertIn('data-mskind="both"', html)
        self.assertNotIn("tb('rgShapeAll'", html)


if __name__ == "__main__":
    unittest.main()
