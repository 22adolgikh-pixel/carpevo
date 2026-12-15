"""Unit tests for T-129 (Latif Next-Action Engine, 7 retrain meters, mission auto-transition) & T-132 (Baku vs Shirvan focus queue)."""
from __future__ import annotations

import json
import os
import sys
import tempfile
import time
import unittest
from pathlib import Path

from fastapi import FastAPI
from fastapi.testclient import TestClient
from PIL import Image

CPS_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = CPS_DIR.parent
if str(CPS_DIR) not in sys.path:
    sys.path.insert(0, str(CPS_DIR))

from cps import latif_next_actions as LNA


def _setup_temp_studio(td: str):
    os.environ["CPS_NO_SCHED"] = "1"
    data_dir = Path(td) / "data"
    work_dir = Path(td) / "work"
    rugs_dir = data_dir / "rugs"
    img_dir = data_dir / "rug_img"
    out_dir = data_dir / "out"
    for p in (data_dir, work_dir, rugs_dir, img_dir, out_dir):
        p.mkdir(parents=True, exist_ok=True)

    im = Image.new("RGB", (180, 240), (140, 45, 35))
    im.save(img_dir / "rug_bs_1.jpg", format="JPEG")
    im.save(img_dir / "rug_bs_2.jpg", format="JPEG")
    im.save(img_dir / "rug_kb_1.jpg", format="JPEG")

    # Rug 1: T-115 strongly confused between baku (0.44) and shirvan (0.42)
    (rugs_dir / "rug_bs_1.json").write_text(json.dumps({
        "id": "rug_bs_1",
        "title": "Ambiguous Baku/Shirvan Carpet 1",
        "w": 180,
        "h": 240,
        "school_suggest": {
            "school": "baku",
            "confidence": 0.44,
            "top3": [{"school": "baku", "p": 0.44}, {"school": "shirvan", "p": 0.42}, {"school": "guba", "p": 0.14}],
            "probs": {"baku": 0.44, "shirvan": 0.42, "guba": 0.14},
        },
    }), encoding="utf-8")

    # Rug 2: Slight edge (0.49 vs 0.36) -> still ambiguous baku/shirvan, larger margin
    (rugs_dir / "rug_bs_2.json").write_text(json.dumps({
        "id": "rug_bs_2",
        "title": "Ambiguous Baku/Shirvan Carpet 2",
        "w": 180,
        "h": 240,
        "school_suggest": {
            "school": "shirvan",
            "confidence": 0.49,
            "top3": [{"school": "shirvan", "p": 0.49}, {"school": "baku", "p": 0.36}, {"school": "guba", "p": 0.15}],
            "probs": {"shirvan": 0.49, "baku": 0.36, "guba": 0.15},
        },
    }), encoding="utf-8")

    # Rug 3: Clear Karabakh (should NOT appear in baku_shirvan focus queue)
    (rugs_dir / "rug_kb_1.json").write_text(json.dumps({
        "id": "rug_kb_1",
        "title": "Clear Karabakh Carpet",
        "w": 180,
        "h": 240,
        "school": "karabakh",
        "school_suggest": {
            "school": "karabakh",
            "confidence": 0.91,
            "top3": [{"school": "karabakh", "p": 0.91}, {"school": "tabriz", "p": 0.06}, {"school": "ganja", "p": 0.03}],
            "probs": {"karabakh": 0.91, "tabriz": 0.06, "ganja": 0.03},
        },
    }), encoding="utf-8")

    import rugs
    app = FastAPI()
    rugs.install(app, str(data_dir), str(work_dir))
    return app, data_dir, rugs_dir


class TestLatifNextActionsAndBakuShirvan(unittest.TestCase):
    def test_7_retrain_meters_and_next_actions_engine(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            data_dir = root / "data"
            models_dir = root / "models"
            (data_dir / "rugs").mkdir(parents=True)
            models_dir.mkdir(parents=True)
            (data_dir / "rugs" / "r1.json").write_text("{}", encoding="utf-8")

            now = time.time()
            # Trained timestamps in the past
            (models_dir / "frame_v2.json").write_text(json.dumps({"t": now - 1000}), encoding="utf-8")
            (models_dir / "school_struct_v1.json").write_text(json.dumps({"t": now - 1000, "classes": ["baku", "shirvan"]}), encoding="utf-8")
            # Simulate wave5_batch_suggestions older than weights
            batch_p = data_dir / "wave5_batch_suggestions.json"
            batch_p.write_text(json.dumps({"rugs": {"r1": {"school_suggest": {"probs": {"baku": 0.45, "shirvan": 0.43}}}}}), encoding="utf-8")
            os.utime(batch_p, (now - 2000, now - 2000))

            # Log 45 sch answers -> exceeds default 40 threshold
            with (data_dir / "micro.jsonl").open("w", encoding="utf-8") as f:
                for i in range(45):
                    f.write(json.dumps({"t": int(now - 500 + i), "u": "op", "type": "sch", "rid": f"r{i}", "a": "baku"}) + "\n")
                for i in range(5):
                    f.write(json.dumps({"t": int(now - 500 + i), "u": "op", "type": "frame", "rid": f"f{i}", "a": "whole"}) + "\n")

            # Add 15/15 recolor etalons (no calibration yet)
            with (data_dir / "recolor_etalons.jsonl").open("w", encoding="utf-8") as f:
                for i in range(15):
                    f.write(json.dumps({"rid": f"r{i}", "mark_id": f"m{i}", "scheme_id": "s1", "rows": ["01", "10"], "palette": ["#fff", "#000"], "ts": int(now - 200 + i)}) + "\n")

            res = LNA.build_next_actions(data_dir=data_dir, models_dir=models_dir)
            self.assertEqual(res["models_count"], 7)
            keys = [m["k"] for m in res["meters"]]
            self.assertEqual(keys, ["frame", "quad", "tw", "scheme_match", "recolor", "name", "sch"])

            by_k = {m["k"]: m for m in res["meters"]}
            self.assertTrue(by_k["sch"]["ready"])
            self.assertEqual(by_k["sch"]["new"], 45)
            self.assertTrue(by_k["recolor"]["ready"])
            self.assertEqual(by_k["recolor"]["new"], 15)
            self.assertFalse(by_k["frame"]["ready"])
            self.assertEqual(by_k["frame"]["new"], 5)

            act_ids = [a["id"] for a in res["actions"]]
            self.assertIn("calibrate_schemefit", act_ids)
            self.assertIn("retrain_sch", act_ids)
            self.assertIn("wave5_batch_run", act_ids)
            self.assertIn("focus_baku_shirvan", act_ids)
            self.assertIn("collect_frame", act_ids)

            # Colab/CLI retrain actions must NOT link to /m; they expose cmd instead
            retrain_sch = next(a for a in res["actions"] if a["id"] == "retrain_sch")
            self.assertIsNone(retrain_sch.get("url"))
            self.assertIn("train_t115_school.py", retrain_sch.get("cmd") or "")

            # Mission auto-transition before vs after calibration
            base_goals = [
                {"id": "scheme_match", "queue": "scheme_match", "label": "S", "done": 10, "target": 100, "left": 5},
                {"id": "recolor", "queue": "recolor", "label": "Эталоны", "done": 15, "target": 15, "left": 3},
            ]
            mc = LNA.load_micro_counts(data_dir / "micro.jsonl")
            g_pre, tr_pre = LNA.apply_mission_auto_transition(base_goals, data_dir=data_dir, models_dir=models_dir, mc=mc, left={"recolor": 3})
            rc_pre = [g for g in g_pre if g["id"] == "recolor"][0]
            self.assertTrue(rc_pre["completed"])
            self.assertEqual(rc_pre["next_action"]["id"], "calibrate_schemefit")
            self.assertEqual(tr_pre[0]["status"], "ready_to_calibrate")

            # After calibration saved -> auto-switches to 50 auto-recolors verification stage
            (models_dir / "schemefit_calib_v1.json").write_text(json.dumps({"v": 1, "trained_ts": now, "n_etalons": 15}), encoding="utf-8")
            g_post, tr_post = LNA.apply_mission_auto_transition(base_goals, data_dir=data_dir, models_dir=models_dir, mc=mc, left={"recolor": 3})
            rc_post = [g for g in g_post if g["id"] == "recolor_verify"][0]
            self.assertEqual(rc_post["target"], 50)
            self.assertEqual(rc_post["stage"], 2)
            self.assertEqual(tr_post[0]["status"], "switched")

    def test_api_endpoints_and_baku_shirvan_focus_queue(self):
        with tempfile.TemporaryDirectory() as td:
            app, data_dir, _ = _setup_temp_studio(td)
            client = TestClient(app)

            # 1. /api/latif/models exposes all 7 models
            r_mod = client.get("/api/latif/models")
            self.assertEqual(r_mod.status_code, 200)
            mod_keys = [m["k"] for m in r_mod.json()["models"]]
            self.assertEqual(mod_keys, ["frame", "quad", "tw", "scheme_match", "recolor", "name", "sch"])

            # 2. /api/latif/next_actions detects baku_shirvan count=2 and returns actions
            r_na = client.get("/api/latif/next_actions")
            self.assertEqual(r_na.status_code, 200)
            na = r_na.json()
            self.assertEqual(na["models_count"], 7)
            self.assertEqual(na["baku_shirvan_count"], 2)
            focus_acts = [a for a in na["actions"] if a["id"] == "focus_baku_shirvan"]
            self.assertEqual(len(focus_acts), 1)
            self.assertIn("sch_focus=baku_shirvan", focus_acts[0]["url"])

            # 3. /api/micro/mission returns 7 retrain meters + next_actions + sch_baku_shirvan count
            r_ms = client.get("/api/micro/mission")
            self.assertEqual(r_ms.status_code, 200)
            ms = r_ms.json()
            self.assertEqual(len(ms["retrain"]), 7)
            self.assertEqual(ms["left"]["sch_baku_shirvan"], 2)
            self.assertTrue(len(ms["next_actions"]) >= 1)

            # 4. T-132: /api/micro/next?k=sch&sch_focus=baku_shirvan serves only ambiguous Baku/Shirvan rugs, sorted by margin
            r_bs = client.get("/api/micro/next?k=sch&sch_focus=baku_shirvan&n=6")
            self.assertEqual(r_bs.status_code, 200)
            tasks = [t for t in r_bs.json()["tasks"] if t["type"] == "sch"]
            self.assertEqual([t["rid"] for t in tasks], ["rug_bs_1", "rug_bs_2"])
            self.assertEqual(tasks[0]["sch_focus"], "baku_shirvan")
            self.assertEqual([o["v"] for o in tasks[0]["opts"][:2]], ["baku", "shirvan"])

            # 4b. T-130: POST /api/latif/calibrate_schemefit starts background job & /status returns completion
            r_cal = client.post("/api/latif/calibrate_schemefit", json={"sync": 1})
            self.assertEqual(r_cal.status_code, 200)
            self.assertTrue(r_cal.json()["ok"])
            r_bg = client.post("/api/latif/calibrate_schemefit", json={})
            self.assertEqual(r_bg.status_code, 200)
            self.assertTrue(r_bg.json()["ok"])
            r_st = client.get("/api/latif/calibrate_schemefit/status")
            self.assertEqual(r_st.status_code, 200)
            self.assertTrue(r_st.json()["ok"])

            # 5. UI HTML widgets present in /m and Studio
            m_html = (CPS_DIR / "m.html").read_text(encoding="utf-8")
            self.assertIn("Что нужно Latif прямо сейчас", m_html)
            self.assertIn("baku_shirvan", m_html)
            idx_html = (CPS_DIR / "index.html").read_text(encoding="utf-8")
            self.assertIn("Что нужно Latif прямо сейчас", idx_html)
            self.assertIn("/api/latif/next_actions", idx_html)


if __name__ == "__main__":
    unittest.main()
