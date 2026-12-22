"""Unit tests for Wave 5 T-120 (/m Start Hub & Mission), T-121 (scheme_match), and T-122 (recolor)."""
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
REPO_ROOT = CPS_DIR.parent
if str(CPS_DIR) not in sys.path:
    sys.path.insert(0, str(CPS_DIR))


def _make_test_app(td: str):
    os.environ["CPS_NO_SCHED"] = "1"
    data_dir = Path(td) / "data"
    work_dir = Path(td) / "work"
    rugs_dir = data_dir / "rugs"
    img_dir = data_dir / "rug_img"
    out_dir = data_dir / "out"
    for p in (data_dir, work_dir, rugs_dir, img_dir, out_dir):
        p.mkdir(parents=True, exist_ok=True)

    # Create one minimal work scheme (for /sxem/{fid}/wool.png & SchemeFit v3)
    sch = {
        "id": "t01_f01",
        "meta": {"name_az": "Buta", "motif": "buta"},
        "palette": ["#f5f0e6", "#8c2f24", "#1f3152"],
        "matrix": {
            "w": 6,
            "h": 6,
            "rows": [
                "001100",
                "012210",
                "122221",
                "122221",
                "012210",
                "001100",
            ],
        },
    }
    (work_dir / "t01_f01.json").write_text(json.dumps(sch), encoding="utf-8")

    # Create sample carpet image
    im = Image.new("RGB", (240, 320), (160, 48, 36))
    for y in range(60, 140):
        for x in range(60, 140):
            im.putpixel((x, y), (31, 49, 82))
    im.save(img_dir / "rug_r1.jpg", format="JPEG")
    im.save(img_dir / "rug_r2.jpg", format="JPEG")

    # Rug 1: rectified, confirmed mark WITHOUT scheme and WITHOUT comp (for scheme_match & name without comp)
    (rugs_dir / "rug_r1.json").write_text(json.dumps({
        "id": "rug_r1",
        "title": "Test Quba Rug",
        "w": 240,
        "h": 320,
        "auto": {"frame": "whole", "conf": 0.9},
        "layout": {
            "quad": [[0.05, 0.05], [0.95, 0.05], [0.95, 0.95], [0.05, 0.95]],
            "quad_status": "confirmed",
        },
        "marks": [
            {
                "id": "m_sm1",
                "box": [0.25, 0.25, 0.30, 0.25],
                "zone": "field",
                "status": "confirmed",
                "group": "g_sm1",
                "by": "studio",
            }
        ],
    }), encoding="utf-8")

    # Rug 2: rectified, confirmed mark WITH scheme (for recolor)
    (rugs_dir / "rug_r2.json").write_text(json.dumps({
        "id": "rug_r2",
        "title": "Test Karabakh Rug",
        "w": 240,
        "h": 320,
        "auto": {"frame": "whole", "conf": 0.9},
        "layout": {
            "quad": [[0.05, 0.05], [0.95, 0.05], [0.95, 0.95], [0.05, 0.95]],
            "quad_status": "confirmed",
        },
        "marks": [
            {
                "id": "m_rc1",
                "box": [0.25, 0.25, 0.30, 0.25],
                "zone": "field",
                "status": "confirmed",
                "scheme": "t01_f01",
                "group": "g_rc1",
                "by": "studio",
            }
        ],
    }), encoding="utf-8")

    import rugs
    app = FastAPI()
    rugs.install(app, str(data_dir), str(work_dir))
    return app, data_dir, rugs_dir


class TestMicroMission(unittest.TestCase):
    def test_mission_endpoints_and_queues(self):
        with tempfile.TemporaryDirectory() as td:
            app, data_dir, rugs_dir = _make_test_app(td)
            client = TestClient(app)

            # 1. T-120: GET /api/micro/mission returns 3 goals & 3 sections
            r_m0 = client.get("/api/micro/mission")
            self.assertEqual(r_m0.status_code, 200)
            m0 = r_m0.json()
            self.assertEqual(len(m0["goals"]), 3)
            self.assertEqual([g["id"] for g in m0["goals"]], ["scheme_match", "ecl", "recolor"])
            self.assertEqual([g["target"] for g in m0["goals"]], [100, 98, 15])
            self.assertEqual([s["id"] for s in m0["sections"]], ["priority", "mech", "theory"])
            self.assertEqual(m0["left"]["scheme_match"], 1)
            self.assertEqual(m0["left"]["recolor"], 1)
            # Name queue must NOT be blocked when comp is missing
            self.assertGreaterEqual(m0["left"]["name"], 1)

            # 2. T-120: /api/micro/next?k=name returns card even without comp
            r_nm = client.get("/api/micro/next?k=name&n=4")
            self.assertEqual(r_nm.status_code, 200)
            nm_tasks = [t for t in r_nm.json()["tasks"] if t["type"] == "name"]
            self.assertEqual(len(nm_tasks), 1)
            self.assertTrue(nm_tasks[0]["opts"])

            # 3. T-121: /sxem/{fid}/wool.png works in Studio
            r_w = client.get("/sxem/t01_f01/wool.png")
            self.assertEqual(r_w.status_code, 200)
            self.assertEqual(r_w.headers["content-type"], "image/png")
            self.assertTrue(r_w.content.startswith(b"\x89PNG"))

            # 4. T-121: scheme_match queue & answer updates mark + micro.jsonl + mission count
            r_sm = client.get("/api/micro/next?k=scheme_match&n=4&rect_only=1")
            self.assertEqual(r_sm.status_code, 200)
            sm_tasks = [t for t in r_sm.json()["tasks"] if t["type"] == "scheme_match"]
            self.assertEqual(len(sm_tasks), 1)
            task = sm_tasks[0]
            self.assertEqual(task["rid"], "rug_r1")
            self.assertEqual(task["mark_id"], "m_sm1")
            self.assertGreaterEqual(len(task["cands"]), 1)
            chosen_sid = task["cands"][0]["id"]

            r_ans = client.post("/api/micro/answer", json={
                "type": "scheme_match",
                "rid": "rug_r1",
                "mark_id": "m_sm1",
                "a": "0",
                "scheme": chosen_sid,
            })
            self.assertEqual(r_ans.status_code, 200)
            self.assertTrue(r_ans.json()["ok"])

            rug1 = json.loads((rugs_dir / "rug_r1.json").read_text(encoding="utf-8"))
            self.assertEqual(rug1["marks"][0]["scheme"], chosen_sid)
            self.assertEqual(rug1["marks"][0]["by"], "micro")
            self.assertTrue((data_dir / "micro.jsonl").exists())

            # 5. T-122: recolor queue & answer ("etalon" -> recolor_etalons.jsonl + mission count)
            # Now BOTH rug_r1 (just matched in scheme_match) and rug_r2 have confirmed marks with schemes!
            r_rc = client.get("/api/micro/next?k=recolor&n=4&rect_only=1")
            self.assertEqual(r_rc.status_code, 200)
            rc_tasks = [t for t in r_rc.json()["tasks"] if t["type"] == "recolor"]
            self.assertEqual(len(rc_tasks), 2)
            rtask = next(t for t in rc_tasks if t["rid"] == "rug_r2")
            self.assertEqual(rtask["mark_id"], "m_rc1")
            self.assertIn("rows", rtask["preview"])
            self.assertIn("palette", rtask["preview"])

            r_rc_ans = client.post("/api/micro/answer", json={
                "type": "recolor",
                "rid": "rug_r2",
                "mark_id": "m_rc1",
                "a": "etalon",
                "verified": True,  # T-156: эталон только после явной проверки
                "scheme_id": "t01_f01",
                "box": rtask["box"],
                "palette": rtask["preview"]["palette"],
                "rows": rtask["preview"]["rows"],
            })
            self.assertEqual(r_rc_ans.status_code, 200)
            self.assertEqual(r_rc_ans.json()["applied"], "recolor:etalon")

            # Also verify "bad" verdict logs to micro.jsonl without writing to recolor_etalons.jsonl
            other_task = next(t for t in rc_tasks if t["rid"] == "rug_r1")
            r_rc_bad = client.post("/api/micro/answer", json={
                "type": "recolor",
                "rid": "rug_r1",
                "mark_id": other_task["mark_id"],
                "a": "bad",
                "scheme_id": other_task["scheme"],
            })
            self.assertEqual(r_rc_bad.status_code, 200)
            self.assertEqual(r_rc_bad.json()["applied"], "recolor:bad")

            et_lines = (data_dir / "recolor_etalons.jsonl").read_text(encoding="utf-8").strip().splitlines()
            self.assertEqual(len(et_lines), 1)
            self.assertEqual(json.loads(et_lines[0])["rid"], "rug_r2")

            # Mission counters & retrain meters updated
            m1 = client.get("/api/micro/mission").json()
            self.assertIsInstance(m1.get("retrain"), list)
            self.assertGreaterEqual(len(m1["retrain"]), 1)
            g_by_id = {g["id"]: g for g in m1["goals"]}
            self.assertGreaterEqual(g_by_id["scheme_match"]["done"], 1)
            self.assertGreaterEqual(g_by_id["recolor"]["done"], 1)

    def test_m_html_has_mission_hub_and_wave5_cards(self):
        html = (CPS_DIR / "m.html").read_text(encoding="utf-8")
        for needle in (
            'id="startHub"',
            'id="menuBtn"',
            "missionGoBtn",
            "Генеральная линия",
            "showSchemeMatch",
            "showRecolor",
            "/api/micro/mission",
            "В эталон",
            "Поправить в Студии",
            "window.open('/?rug='",
            'target="_blank" rel="noopener"',
            "#ecg .tl img{position:static",
            'id="hubRetrain"',
            "body.from-hub #rt",
            "Очередь пуста",
        ):
            self.assertIn(needle, html)

        idx_html = (CPS_DIR / "index.html").read_text(encoding="utf-8")
        for needle in (
            "hasPre",
            "srRoleOf",
            "gans[_-]?ruedin",
            "Сопоставить с Керимовым",
        ):
            self.assertIn(needle, idx_html)

        # Config file in repo root must be valid JSON
        cfg = json.loads((REPO_ROOT / "data" / "micro_mission.json").read_text(encoding="utf-8"))
        self.assertEqual([g["target"] for g in cfg["goals"]], [100, 98, 15])


if __name__ == "__main__":
    unittest.main()
