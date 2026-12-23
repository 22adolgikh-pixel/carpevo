import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image

from cps import scheme_fit as SF
from cps.tools import calibrate_schemefit as CS


def _make_sample(root: Path, idx: int) -> dict:
    img_dir = root / "rug_img"
    work_dir = root / "work"
    img_dir.mkdir(parents=True, exist_ok=True)
    work_dir.mkdir(parents=True, exist_ok=True)

    arr = np.zeros((32, 32, 3), dtype=np.uint8)
    arr[:, :16] = [180, 40, 40]
    arr[:, 16:] = [30, 50, 140]
    Image.fromarray(arr).save(img_dir / f"r_{idx}.png")

    sch = {
        "id": f"s_{idx}",
        "w": 4,
        "h": 4,
        "palette": ["#b42828", "#1e328c"],
        "matrix": {"rows": ["0011", "0011", "0011", "0011"]},
    }
    (work_dir / f"s_{idx}.json").write_text(json.dumps(sch), encoding="utf-8")
    return {
        "rid": f"r_{idx}",
        "mark_id": f"m_{idx}",
        "scheme_id": f"s_{idx}",
        "box": [0.0, 0.0, 1.0, 1.0],
        "rows": ["0011", "0011", "0011", "0011"],
        "palette": ["#b42828", "#1e328c"],
        "purpose": "reference",
        "verified": True,
        "ts": 1700000000 + idx,
    }


class TestT166SchemeFitResponse(unittest.TestCase):
    def test_no_gain_reports_deployed_params_and_keeps_existing_model(self):
        """Контроль T-164 с ошибками [4,4] и [0,6]: при отсутствии выигрыша
        params == model.params (deployed), а ранее принятая модель не затирается."""
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            et = root / "recolor_etalons.jsonl"
            recs = [_make_sample(root, i) for i in range(2)]
            et.write_text("\n".join(json.dumps(r) for r in recs), encoding="utf-8")

            base = dict(SF.DEFAULT_CALIB)
            cand = dict(base, merge_de=10.0)
            model_p = root / "schemefit_calib_v1.json"
            report_p = root / "report.md"

            # 1. Нет сохранённой модели -> сохраняется DEFAULT_CALIB, params == model.params
            with patch.object(CS, "_candidate_configs", return_value=[base, cand]), \
                 patch.object(CS, "_eval_sample", side_effect=[(4.0, 4.0), (4.0, 4.0), (0.0, 0.0), (6.0, 6.0)]):
                res1 = CS.run_calibration(
                    etalons_path=et, work_dir=root / "work", img_dir=root / "rug_img",
                    rect_dir=root / "rug_rect", out_model=model_p, out_report=report_p,
                )
            self.assertFalse(res1["improved"])
            self.assertEqual(res1["status"], "checked_default_optimal")
            saved1 = json.loads(model_p.read_text(encoding="utf-8"))
            self.assertEqual(res1["params"], saved1["params"])
            self.assertEqual(res1["best_candidate_params"]["merge_de"], 10.0)
            self.assertEqual(res1["deployed_params"]["merge_de"], base["merge_de"])
            self.assertIn("## Deployed Parameters", report_p.read_text(encoding="utf-8"))
            self.assertIn("## Best Full-Set Candidate", report_p.read_text(encoding="utf-8"))

            # 2. Ранее принятая модель на диске не затирается при отсутствии выигрыша
            accepted = dict(base, merge_de=14.0)
            model_p.write_text(json.dumps({"v": 1, "params": accepted, "n_etalons": 2}), encoding="utf-8")
            with patch.object(CS, "_candidate_configs", return_value=[base, cand]), \
                 patch.object(CS, "_eval_sample", side_effect=[(4.0, 4.0), (4.0, 4.0), (0.0, 0.0), (6.0, 6.0)]):
                res2 = CS.run_calibration(
                    etalons_path=et, work_dir=root / "work", img_dir=root / "rug_img",
                    rect_dir=root / "rug_rect", out_model=model_p, out_report=report_p,
                )
            self.assertFalse(res2["improved"])
            self.assertFalse(res2["saved"])
            self.assertEqual(res2["status"], "not_improved_kept_existing")
            self.assertEqual(res2["params"]["merge_de"], 14.0)
            self.assertEqual(json.loads(model_p.read_text(encoding="utf-8"))["params"]["merge_de"], 14.0)

            # 3. force_save=True явно перезаписывает модель лучшим кандидатом
            with patch.object(CS, "_candidate_configs", return_value=[base, cand]), \
                 patch.object(CS, "_eval_sample", side_effect=[(4.0, 4.0), (4.0, 4.0), (0.0, 0.0), (6.0, 6.0)]):
                res3 = CS.run_calibration(
                    etalons_path=et, work_dir=root / "work", img_dir=root / "rug_img",
                    rect_dir=root / "rug_rect", out_model=model_p, out_report=report_p, force_save=True,
                )
            self.assertTrue(res3["saved"])
            self.assertEqual(res3["params"]["merge_de"], 10.0)
            self.assertEqual(json.loads(model_p.read_text(encoding="utf-8"))["params"]["merge_de"], 10.0)

    def test_improved_updates_model_and_reports_candidate(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            et = root / "recolor_etalons.jsonl"
            recs = [_make_sample(root, i) for i in range(2)]
            et.write_text("\n".join(json.dumps(r) for r in recs), encoding="utf-8")

            base = dict(SF.DEFAULT_CALIB)
            cand = dict(base, merge_de=12.0)
            model_p = root / "schemefit_calib_v1.json"
            report_p = root / "report.md"

            with patch.object(CS, "_candidate_configs", return_value=[base, cand]), \
                 patch.object(CS, "_eval_sample", side_effect=[(6.0, 6.0), (6.0, 6.0), (2.0, 2.0), (2.0, 2.0)]):
                res = CS.run_calibration(
                    etalons_path=et, work_dir=root / "work", img_dir=root / "rug_img",
                    rect_dir=root / "rug_rect", out_model=model_p, out_report=report_p,
                )
            self.assertTrue(res["improved"])
            self.assertTrue(res["saved"])
            self.assertEqual(res["status"], "calibrated")
            self.assertEqual(res["params"]["merge_de"], 12.0)
            self.assertEqual(json.loads(model_p.read_text(encoding="utf-8"))["params"]["merge_de"], 12.0)


if __name__ == "__main__":
    unittest.main()
