"""Unit tests for Wave 6 T-137 (search tools comparison from eval_out/ + T-105 Wave 5 recheck)."""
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


def _make_t137_app(td: str):
    os.environ["CPS_NO_SCHED"] = "1"
    data_dir = Path(td) / "data"
    work_dir = Path(td) / "work"
    rugs_dir = data_dir / "rugs"
    for p in (data_dir, work_dir, rugs_dir):
        p.mkdir(parents=True, exist_ok=True)
    import studio_extensions as SE
    app = FastAPI()
    SE.install_extensions(app, str(data_dir), str(work_dir))
    return app, data_dir, rugs_dir


class TestSearchCompareAndT105Recheck(unittest.TestCase):
    def test_search_compare_reads_real_eval_out_metrics(self) -> None:
        import latif_search_compare as LSC

        res = LSC.build_search_comparison(REPO_ROOT)
        self.assertTrue(res["ok"])
        sec_ids = [s["id"] for s in res["sections"]]
        self.assertEqual(sec_ids, ["scheme_bridge", "motif_naming", "repeat_detection"])

        by_id = {s["id"]: s for s in res["sections"]}
        bridge_text = json.dumps(by_id["scheme_bridge"], ensure_ascii=False)
        self.assertIn("63.2%", bridge_text)   # Wool MLP v1 OOF Hit@1
        self.assertIn("48.5%", bridge_text)   # T-108+T-113 scheme_top1
        self.assertIn("50.0%", bridge_text)   # T-108 unseen_scheme_top1

        naming_text = json.dumps(by_id["motif_naming"], ensure_ascii=False)
        self.assertIn("80.2%", naming_text)   # T-109 LoRA SupCon top1

        repeat_text = json.dumps(by_id["repeat_detection"], ensure_ascii=False)
        self.assertIn("0.365", repeat_text)   # T-107 SAM3 point F1
        self.assertIn("59.4%", repeat_text)   # T1 OpenCV F1

        for sec in res["sections"]:
            for row in sec["rows"]:
                self.assertTrue(row.get("when_to_use"), f"missing when_to_use for {row.get('tool')}")
                self.assertTrue(row.get("source"), f"missing source for {row.get('tool')}")

    def test_t105_wave5_recheck_handles_missing_and_unlocked_predictions(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            app, data_dir, rugs_dir = _make_t137_app(td)
            client = TestClient(app)

            # 1) Endpoint /api/latif/search_compare works
            r_sc = client.get("/api/latif/search_compare")
            self.assertEqual(r_sc.status_code, 200)
            self.assertEqual(len(r_sc.json()["sections"]), 3)

            # 2) Without wave5_batch_suggestions.json -> awaiting_batch cleanly
            r_wait = client.get("/api/latif/t105_recheck")
            self.assertEqual(r_wait.status_code, 200)
            wait_body = r_wait.json()
            self.assertEqual(wait_body["status"], "awaiting_batch")
            self.assertFalse(wait_body["has_suggestions"])
            self.assertFalse(wait_body["any_unlocked"])

            # 3) Write synthetic leak_exclude + 550 rugs with high-score confirmed matches
            # (LTT with alpha=0.02, delta=0.05 and Bonferroni 10 grid steps needs >= 263 error-free
            # calibration samples: 460/550 high-confidence items gives >270 in 60% cal split)
            # plus low-score misses, plus an excluded cluster rug that must be ignored.
            leak_file = Path(td) / "leak.json"
            leak_file.write_text(json.dumps({"test_clusters": ["rug_leak_0"]}), encoding="utf-8")

            sugg_rugs = {}
            (rugs_dir / "rug_leak_0.json").write_text(json.dumps({
                "id": "rug_leak_0",
                "marks": [{"id": "ml", "status": "confirmed", "motif": "wrong", "scheme": "wrong", "confirmed_at": 10}],
            }), encoding="utf-8")
            sugg_rugs["rug_leak_0"] = {
                "marks": {
                    "ml": {
                        "motif_cands": [{"motif": "buta", "score": 0.99}],
                        "scheme_cands": [{"id": "t01_f01", "score": 0.99}],
                    }
                }
            }

            # 460 high-confidence correct + 90 lower-confidence errors spread uniformly in time
            for i in range(550):
                rid = f"rug_{i:03d}"
                is_high = i < 460
                score = 0.92 - (i % 5) * 0.01 if is_high else 0.42
                motif_actual = "buta" if is_high else "wrong_motif"
                scheme_actual = "t99_f01" if is_high else "wrong_scheme"
                ts = 1000 + ((i * 37) % 550)
                (rugs_dir / f"{rid}.json").write_text(json.dumps({
                    "id": rid,
                    "school": "shirvan" if is_high else "guba",
                    "updated": ts,
                    "marks": [{
                        "id": f"m_{i}",
                        "status": "confirmed",
                        "motif": motif_actual,
                        "scheme": scheme_actual,
                        "confirmed_at": ts,
                    }],
                }), encoding="utf-8")
                sugg_rugs[rid] = {
                    "school_suggest": {"school": "shirvan", "score": score},
                    "marks": {
                        f"m_{i}": {
                            "motif_cands": [{"motif": "buta", "score": score}],
                            "scheme_cands": [{"id": "t99_f01", "score": score}],
                        }
                    },
                }

            sugg_file = data_dir / "wave5_batch_suggestions.json"
            sugg_file.write_text(json.dumps({
                "v": 1,
                "t": 1797300000,
                "models": {"t109": "lora_supcon", "t108": "dinov3_bridge"},
                "rugs": sugg_rugs,
            }), encoding="utf-8")

            rep_file = Path(td) / "recheck.md"
            r_post = client.post("/api/latif/t105_recheck", json={
                "leak_path": str(leak_file),
                "out_report": str(rep_file),
            })
            self.assertEqual(r_post.status_code, 200, r_post.text)
            body = r_post.json()
            self.assertTrue(body["has_suggestions"])
            self.assertEqual(body["skipped_excluded"], 1)
            self.assertTrue(body["any_unlocked"])
            self.assertEqual(body["status"], "unlocked")

            q109 = body["queues"]["t109_motif"]
            q108 = body["queues"]["t108_scheme"]
            self.assertEqual(q109["n_labeled"], 550)
            self.assertIsNotNone(q109["temporal"]["threshold"])
            self.assertEqual(q109["temporal"]["errors_test"], 0)
            self.assertGreater(q109["temporal"]["coverage_test"], 0.5)
            self.assertIsNotNone(q108["temporal"]["threshold"])
            self.assertEqual(q108["temporal"]["errors_test"], 0)
            self.assertTrue(rep_file.exists())
            self.assertIn("T-105 Wave 5 Recheck", rep_file.read_text(encoding="utf-8"))

    def test_studio_html_has_search_compare_and_t105_ui(self) -> None:
        html = (CPS_DIR / "index.html").read_text(encoding="utf-8")
        for token in (
            'id="ltSearchCompare"',
            "Сравнение инструментов поиска (eval_out/)",
            "/api/latif/search_compare",
            "/api/latif/t105_recheck",
            'id="ltT105Btn"',
            "r.when_to_use",
            "когда каким инструментом пользоваться",
        ):
            self.assertIn(token, html, f"missing T-137 UI token: {token}")


if __name__ == "__main__":
    unittest.main()
