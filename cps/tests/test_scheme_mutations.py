"""Unit tests for Wave 8 T-143 (Scheme Variants / Mutations + from-scratch fillers)
and T-145 (Figma-style coral #FF6B63 pixel-art logo preloader in header).
"""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from fastapi import FastAPI
from fastapi.testclient import TestClient

CPS_DIR = Path(__file__).resolve().parents[1]
if str(CPS_DIR) not in sys.path:
    sys.path.insert(0, str(CPS_DIR))


def _make_mutations_test_app(td: str):
    os.environ["CPS_NO_SCHED"] = "1"
    data_dir = Path(td) / "data"
    work_dir = Path(td) / "work"
    rugs_dir = data_dir / "rugs"
    img_dir = data_dir / "rug_img"
    out_dir = data_dir / "out"
    for p in (data_dir, work_dir, rugs_dir, img_dir, out_dir):
        p.mkdir(parents=True, exist_ok=True)

    # Parent work scheme (4x4) with motif & name
    (work_dir / "t01_f01.json").write_text(json.dumps({
        "id": "t01_f01",
        "meta": {"name_az": "Buta", "translation": "Бута", "motif": "buta"},
        "palette": ["#f5f0e6", "#8c2f24", "#1f3152"],
        "matrix": {
            "w": 4,
            "h": 4,
            "rows": ["0110", "1221", "1221", "0110"],
        },
    }), encoding="utf-8")

    (rugs_dir / "rug_m1.json").write_text(json.dumps({
        "id": "rug_m1",
        "title": "Karabakh Test Rug",
        "school": "karabakh",
        "marks": [
            {
                "id": "mk1",
                "box": [0.1, 0.1, 0.25, 0.25],
                "zone": "field",
                "status": "proposed",
                "motif": "buta",
                "scheme": "t01_f01",
                "group": "mk1",
            }
        ],
    }), encoding="utf-8")

    import rugs as RUGS
    app = FastAPI()
    RUGS.install(app, str(data_dir), str(work_dir))
    return app, data_dir, rugs_dir


class TestSchemeMutationsAndLogoPreloader(unittest.TestCase):
    def test_t143_mutation_tags_diff_pct_and_inheritance(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            app, data_dir, _ = _make_mutations_test_app(td)
            client = TestClient(app)

            # 1. Identical matrix & palette -> 0.0% diff
            r_same = client.post("/api/scheme_variants", json={
                "parent_id": "t01_f01",
                "palette": ["#f5f0e6", "#8c2f24", "#1f3152"],
                "rows": ["0110", "1221", "1221", "0110"],
                "who": "hydrogen",
            })
            self.assertEqual(r_same.status_code, 200)
            v_same = r_same.json()["variant"]
            self.assertEqual(v_same["diff_pct"], 0.0)
            self.assertEqual(v_same["parent_id"], "t01_f01")
            self.assertEqual(v_same["parent_name"], "Buta")
            self.assertEqual(v_same["motif"], "buta")
            self.assertIsNotNone(v_same["family_id"])
            self.assertIn("Buta", v_same["name"])

            # 2. Color-only recolor -> auto-detects "color", computes diff_pct > 0
            r_col = client.post("/api/scheme_variants", json={
                "parent_id": "t01_f01",
                "name": "Синяя бута",
                "palette": ["#f5f0e6", "#114488", "#1f3152"],
                "rows": ["0110", "1221", "1221", "0110"],
            })
            self.assertEqual(r_col.status_code, 200)
            v_col = r_col.json()["variant"]
            self.assertEqual(v_col["mutation_tags"], ["color"])
            self.assertEqual(v_col["diff_pct"], 50.0)  # 8 of 16 cells (index 1) changed color

            # 3. Resized grid (proportion + outline)
            r_prop = client.post("/api/scheme_variants", json={
                "parent_id": "t01_f01",
                "name": "Вытянутая бута",
                "palette": ["#f5f0e6", "#8c2f24", "#1f3152"],
                "rows": ["01100", "12210", "12210", "01100", "00000"],
            })
            self.assertEqual(r_prop.status_code, 200)
            v_prop = r_prop.json()["variant"]
            self.assertEqual(v_prop["w"], 5)
            self.assertEqual(v_prop["h"], 5)
            self.assertIn("proportion", v_prop["mutation_tags"])
            self.assertEqual(v_prop["diff_pct"], 36.0)  # 9 out of 25 cells outside 4x4

            # 4. Explicit mutation_tags preserved in canonical order
            r_exp = client.post("/api/scheme_variants", json={
                "parent_id": "t01_f01",
                "mutation_tags": ["detail", "outline", "unknown_tag"],
                "palette": ["#f5f0e6", "#8c2f24", "#1f3152"],
                "rows": ["0110", "1001", "1221", "0110"],
            })
            self.assertEqual(r_exp.status_code, 200)
            v_exp = r_exp.json()["variant"]
            self.assertEqual(v_exp["mutation_tags"], ["outline", "detail"])
            self.assertGreater(v_exp["diff_pct"], 0.0)

            # Verify stored in data/scheme_variants.json
            saved = json.loads((data_dir / "scheme_variants.json").read_text(encoding="utf-8"))
            self.assertEqual(len(saved), 4)

    def test_t143_standalone_custom_filler_parent_id_null(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            app, _, _ = _make_mutations_test_app(td)
            client = TestClient(app)

            r_new = client.post("/api/scheme_variants", json={
                "parent_id": None,
                "name": "Ромбик-филлер",
                "palette": ["#f5f0e6", "#8c2f24"],
                "rows": ["010", "111", "010"],
                "who": "hydrogen",
            })
            self.assertEqual(r_new.status_code, 200)
            v = r_new.json()["variant"]
            self.assertTrue(v["id"].startswith("custom_v"))
            self.assertIsNone(v["parent_id"])
            self.assertIsNone(v["diff_pct"])
            self.assertEqual(v["mutation_tags"], ["custom"])
            self.assertEqual((v["w"], v["h"]), (3, 3))

            # Filter standalone variants
            r_list = client.get("/api/scheme_variants", params={"standalone": 1})
            self.assertEqual(r_list.status_code, 200)
            self.assertEqual(r_list.json()["count"], 1)
            self.assertEqual(r_list.json()["variants"][0]["id"], v["id"])

            # Matrix and 2.5D PBR preview endpoints work for standalone variant
            rm = client.get(f"/api/schemes/{v['id']}/matrix")
            self.assertEqual(rm.status_code, 200)
            self.assertEqual(rm.json()["rows"], ["010", "111", "010"])

            rp = client.get(f"/api/patterns/{v['id']}/pbr_preview.png?long_side=128")
            self.assertEqual(rp.status_code, 200)
            self.assertTrue(rp.content.startswith(b"\x89PNG\r\n\x1a\n"))

            # Delete variant
            rd = client.delete(f"/api/scheme_variants/{v['id']}")
            self.assertEqual(rd.status_code, 200)
            self.assertEqual(client.get("/api/scheme_variants", params={"standalone": 1}).json()["count"], 0)

    def test_t143_rugs_save_all_5_mutation_tags_and_reconcile_1click_apply(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            app, _, rugs_dir = _make_mutations_test_app(td)
            client = TestClient(app)

            # Save mark with all 5 mutation tags
            r_save = client.post("/api/rugs/rug_m1", json={
                "marks": [{
                    "id": "mk1",
                    "box": [0.1, 0.1, 0.25, 0.25],
                    "zone": "field",
                    "status": "proposed",
                    "motif": "buta",
                    "scheme": "t01_f01",
                    "variant": ["custom", "proportion", "outline", "color", "detail", "invalid"],
                }]
            })
            self.assertEqual(r_save.status_code, 200)
            self.assertEqual(r_save.json()["marks"][0]["variant"], "color,outline,detail,proportion,custom")

            # Create a variant under t01_f01 and a standalone custom variant
            rv = client.post("/api/scheme_variants", json={
                "parent_id": "t01_f01",
                "name": "Красная бута 2",
                "palette": ["#f5f0e6", "#aa1122", "#1f3152"],
                "rows": ["0110", "1221", "1221", "0110"],
            })
            vid = rv.json()["variant"]["id"]
            client.post("/api/scheme_variants", json={
                "parent_id": None,
                "name": "Точечный филлер",
                "palette": ["#f5f0e6", "#1f3152"],
                "rows": ["01", "10"],
            })

            # Reconcile returns variants directly under parent scheme + standalone_variants
            rec = client.get("/api/motifs/reconcile").json()
            self.assertTrue(rec["ok"])
            self.assertEqual(len(rec["standalone_variants"]), 1)
            g = next(x for x in rec["groups"] if x["scheme_id"] == "t01_f01")
            self.assertEqual(len(g["variants"]), 1)
            self.assertEqual(g["variants"][0]["id"], vid)
            self.assertIn("pbr_preview.png", g["variants"][0]["pbr_img"])
            self.assertEqual(g["variants"][0]["mutation_tags"], ["color"])

            # 1-click apply variant in Reconcile
            act = client.post("/api/motifs/reconcile/action", json={
                "rid": "rug_m1",
                "mark_id": "mk1",
                "action": "confirm",
                "scheme": "t01_f01",
                "scheme_variant": vid,
            })
            self.assertEqual(act.status_code, 200)
            mk = act.json()["mark"]
            self.assertEqual(mk["status"], "confirmed")
            self.assertEqual(mk["scheme_variant"], vid)
            self.assertEqual(mk["variant"], "color")
            self.assertEqual(mk["recolor"]["palette"], ["#f5f0e6", "#aa1122", "#1f3152"])

            disk_rug = json.loads((rugs_dir / "rug_m1.json").read_text(encoding="utf-8"))
            self.assertEqual(disk_rug["marks"][0]["scheme_variant"], vid)

    def test_t143_and_t145_studio_html_controls_and_pixel_preloader(self) -> None:
        html = (CPS_DIR / "index.html").read_text(encoding="utf-8")

        # T-143 UI tokens in cps/index.html
        for token in (
            'id="rcRowMinus"',
            'id="rcRowPlus"',
            'id="rcColMinus"',
            'id="rcColPlus"',
            'id="rcRowsN"',
            'id="rcColsN"',
            'id="rcNewCustomBtn"',
            'id="rgNewCustomBtn"',
            'id="rcMutTags"',
            'id="rcDiffBadge"',
            "data-rcmtag=",
            "rugVariantsLoad",
            "rugVariantsSubHtml",
            "rugApplyVariantClick",
            "rgschvar",
            'id="rcnVarsBar"',
            "data-rcn-applyvar=",
            "pbr_preview.png",
        ):
            self.assertIn(token, html)

        # T-145 Figma coral #FF6B63 pixel-art logo preloader & header context
        self.assertIn('id="cpsLogoBox"', html)
        self.assertIn('id="cpsLogoSvg"', html)
        self.assertIn('shape-rendering="crispEdges"', html)
        self.assertIn("#FF6B63", html)
        self.assertRegex(html, r'id="appVer"[^>]*>v\d+\.\d+<')
        self.assertIn("hdctx-stack", html)
        self.assertIn("CPS_LOGO_PALETTES", html)
        self.assertIn("CPS_LOGO_MOTIFS", html)
        self.assertIn("cpsLogoPreloaderSync", html)
        self.assertIn("activeJobs", html)

        # Parse-check inline JS with macOS jsc if available
        jsc = "/System/Library/Frameworks/JavaScriptCore.framework/Versions/A/Helpers/jsc"
        if Path(jsc).exists():
            scripts = re.findall(r"<script[^>]*>([\s\S]*?)</script>", html)
            for sc in scripts:
                if not sc.strip():
                    continue
                with tempfile.NamedTemporaryFile("w", suffix=".js", delete=False) as tf:
                    tf.write(sc)
                    tp = tf.name
                try:
                    chk = f'try {{ new Function(read({tp!r})); }} catch(e) {{ print("ERR:" + e); quit(1); }}'
                    res = subprocess.run([jsc, "-e", chk], capture_output=True, text=True)
                    self.assertEqual(res.returncode, 0, msg=res.stdout + res.stderr)
                finally:
                    os.unlink(tp)


if __name__ == "__main__":
    unittest.main()
