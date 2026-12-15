"""Unit tests for T-130: SchemeFit LOO calibration & schemefit_calib_v1.json loading."""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

CPS_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = CPS_DIR.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from cps import scheme_fit as SF
from cps.tools import calibrate_schemefit as CS


def _make_synthetic_etalon(td: Path, idx: int):
    # 3-layer scheme with two mirror-symmetric body pockets (left vs right) whose real wool shades
    # differ by ΔE ≈ 15 (less than default merge_de=18.0, so default merges them into a wrong average,
    # whereas calibrated merge_de=10.0 keeps both distinct shades).
    rows = [
        "................",
        ".11111....11111.",
        ".12221....12221.",
        ".12221....12221.",
        ".12221....12221.",
        ".11111....11111.",
        "................",
    ]
    scheme = {
        "id": f"syn_{idx}",
        "w": 16,
        "h": 7,
        "rows": rows,
        "palette": ["#ffffff", "#1a1a1a", "#b8b8b8"],
    }
    work_dir = td / "work"
    img_dir = td / "rug_img"
    work_dir.mkdir(parents=True, exist_ok=True)
    img_dir.mkdir(parents=True, exist_ok=True)

    (work_dir / f"syn_{idx}.json").write_text(json.dumps({
        "id": f"syn_{idx}",
        "palette": scheme["palette"],
        "matrix": {"w": 16, "h": 7, "rows": rows},
    }), encoding="utf-8")

    bg = np.array([232, 222, 198], dtype=np.uint8)
    outline = np.array([28, 30, 38], dtype=np.uint8)
    left_fill = np.array([205, 165, 65], dtype=np.uint8)
    right_fill = np.array([185, 140, 62], dtype=np.uint8)

    mat = SF.parse_scheme_matrix(scheme)
    img = np.zeros((7 * 4, 16 * 4, 3), dtype=np.uint8)
    gt_rows = []
    for y in range(7):
        row_chars = []
        for x in range(16):
            v = int(mat[y, x])
            if v == 0:
                col = bg
                row_chars.append("0")
            elif v == 1:
                col = outline
                row_chars.append("1")
            else:
                if x < 8:
                    col = left_fill
                    row_chars.append("2")
                else:
                    col = right_fill
                    row_chars.append("3")
            img[y * 4:(y + 1) * 4, x * 4:(x + 1) * 4] = col
        gt_rows.append("".join(row_chars))

    rid = f"rug_cal_{idx}"
    Image.fromarray(img).save(img_dir / f"{rid}.png", format="PNG")
    return {
        "rid": rid,
        "mark_id": f"m_{idx}",
        "scheme_id": f"syn_{idx}",
        "box": [0.0, 0.0, 1.0, 1.0],
        "palette": ["#e8dec6", "#1c1e26", "#cda541", "#b98c3e"],
        "rows": gt_rows,
        "ts": 1796800000 + idx,
    }


class TestSchemeFitCalibrationT130(unittest.TestCase):
    def test_load_calibration_fallback_and_override(self):
        with tempfile.TemporaryDirectory() as td:
            missing = Path(td) / "nonexistent.json"
            cfg_def = SF.load_calibration(missing, force_reload=True)
            self.assertEqual(cfg_def["merge_de"], 18.0)
            self.assertEqual(cfg_def["thin_pct"], 65.0)

            p = Path(td) / "schemefit_calib_v1.json"
            p.write_text(json.dumps({
                "v": 1,
                "params": {"merge_de": 22.0, "thin_pct": 85.0, "outline_dark_bias": 0.70},
            }), encoding="utf-8")
            cfg_loaded = SF.load_calibration(p, force_reload=True)
            self.assertEqual(cfg_loaded["merge_de"], 22.0)
            self.assertEqual(cfg_loaded["thin_pct"], 85.0)
            self.assertEqual(cfg_loaded["outline_dark_bias"], 0.70)
            self.assertEqual(cfg_loaded["palette_min_de"], 14.0)

    def test_loo_calibration_improves_de00_and_writes_model_and_report(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            et_path = root / "recolor_etalons.jsonl"
            records = [_make_synthetic_etalon(root, i) for i in range(4)]
            with et_path.open("w", encoding="utf-8") as f:
                for r in records:
                    f.write(json.dumps(r) + "\n")

            out_model = root / "models" / "schemefit_calib_v1.json"
            out_report = root / "eval_out" / "t130_schemefit_calib.md"
            res = CS.run_calibration(
                etalons_path=et_path,
                work_dir=root / "work",
                img_dir=root / "rug_img",
                rect_dir=root / "rect",
                out_model=out_model,
                out_report=out_report,
            )
            self.assertTrue(res["ok"])
            self.assertEqual(res["n_etalons"], 4)
            self.assertTrue(res["improved"])
            self.assertTrue(res["saved"])
            self.assertLess(res["loo_mean_de00"], res["baseline_mean_de00"])
            self.assertTrue(out_model.exists())
            self.assertTrue(out_report.exists())

            rep_txt = out_report.read_text(encoding="utf-8")
            self.assertIn("T-130 SchemeFit Leave-One-Out Calibration Report", rep_txt)
            self.assertIn("Before Mean", rep_txt)

            # Verify scheme_fit picks up calibrated params cleanly
            loaded = SF.load_calibration(out_model, force_reload=True)
            img = np.asarray(Image.open(root / "rug_img" / "rug_cal_0.png").convert("RGB"))
            scheme = json.loads((root / "work" / "syn_0.json").read_text(encoding="utf-8"))
            sch_in = {"id": "syn_0", "w": 12, "h": 8, "rows": scheme["matrix"]["rows"], "palette": scheme["palette"]}
            fit = SF.fit_scheme_to_crop(img, sch_in, split_regions=True, calib=loaded)
            self.assertEqual(fit["calib_used"]["thin_pct"], loaded["thin_pct"])
            # Reset cache back to repo default
            SF.load_calibration(SF.CALIB_PATH, force_reload=True)

    def test_insufficient_etalons_graceful(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            res = CS.run_calibration(
                etalons_path=root / "missing.jsonl",
                out_model=root / "m.json",
                out_report=root / "rep.md",
            )
            self.assertTrue(res["ok"])
            self.assertEqual(res["status"], "insufficient_etalons")
            self.assertFalse(res["improved"])
            self.assertFalse((root / "m.json").exists())
            self.assertTrue((root / "rep.md").exists())

    def test_rug_rect_and_manual_mark_recolor_fallback(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            recs = [_make_synthetic_etalon(root, i) for i in range(3)]
            # Move images to rug_rect/ and store recolor directly on rugs/*.json marks
            rug_rect = root / "rug_rect"
            rugs_dir = root / "rugs"
            rug_rect.mkdir(parents=True)
            rugs_dir.mkdir(parents=True)
            for r in recs:
                src_img = root / "rug_img" / f"{r['rid']}.png"
                src_img.rename(rug_rect / f"{r['rid']}.png")
                (rugs_dir / f"{r['rid']}.json").write_text(json.dumps({
                    "id": r["rid"],
                    "marks": [{
                        "id": r["mark_id"],
                        "scheme": r["scheme_id"],
                        "box": r["box"],
                        "recolor": {"palette": r["palette"], "rows": r["rows"], "t": r["ts"]},
                    }],
                }), encoding="utf-8")

            res = CS.run_calibration(
                etalons_path=root / "nonexistent.jsonl",
                work_dir=root / "work",
                img_dir=root / "rug_img",
                rect_dir=rug_rect,
                rugs_dir=rugs_dir,
                out_model=root / "m.json",
                out_report=root / "r.md",
            )
            self.assertTrue(res["ok"])
            self.assertEqual(res["n_etalons"], 3)
            self.assertTrue(res["improved"])


if __name__ == "__main__":
    unittest.main()
