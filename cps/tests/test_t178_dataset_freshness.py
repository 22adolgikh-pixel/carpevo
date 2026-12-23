import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from cps import latif_next_actions as LNA
from cps.tools import calibrate_schemefit as CS


def _setup_fixture(root: Path, *, n_verified: int = 15):
    work = root / "work"
    img_dir = root / "rug_img"
    rect_dir = root / "rug_rect"
    rugs_dir = root / "rugs"
    for d in (work, img_dir, rect_dir, rugs_dir):
        d.mkdir(parents=True, exist_ok=True)

    arr = np.zeros((32, 32, 3), dtype=np.uint8)
    arr[:, :16] = [180, 40, 40]
    arr[:, 16:] = [30, 50, 140]
    Image.fromarray(arr).save(rect_dir / "r0.png")

    sch = {
        "id": "s0",
        "w": 4,
        "h": 4,
        "palette": ["#b42828", "#1e328c"],
        "matrix": {"rows": ["0011", "0011", "0011", "0011"]},
    }
    (work / "s0.json").write_text(json.dumps(sch), encoding="utf-8")

    marks = [
        {"id": f"m{i}", "scheme": "s0", "box": [0.0, 0.0, 1.0, 1.0]}
        for i in range(n_verified + 1)
    ]
    entries = [
        {
            "rid": "r0",
            "mark_id": f"m{i}",
            "scheme_id": "s0",
            "box": [0.0, 0.0, 1.0, 1.0],
            "rows": ["0011", "0011", "0011", "0011"],
            "palette": ["#b42828", "#1e328c"],
            "purpose": "reference",
            "verified": True,
            "space": "rect",
            "ts": 1700000000,
        }
        for i in range(n_verified)
    ]
    return work, img_dir, rect_dir, rugs_dir, marks, entries, sch


class TestT178DatasetFreshness(unittest.TestCase):
    def test_mixed_cases_stay_fresh_after_calibration(self):
        for case in ("control", "manual", "legacy", "missing_scheme"):
            with self.subTest(case=case), tempfile.TemporaryDirectory() as td:
                root = Path(td)
                work, img_dir, rect_dir, rugs_dir, marks, entries, _ = _setup_fixture(root)
                log = root / "recolor_etalons.jsonl"
                if case == "manual":
                    marks[15]["recolor"] = {"rows": ["0011", "0011", "0011", "0011"], "palette": ["#b42828", "#1e328c"], "t": 1700000000}
                if case == "legacy":
                    leg = dict(entries[0], mark_id="m15")
                    leg.pop("purpose")
                    leg.pop("verified")
                    entries.append(leg)
                if case == "missing_scheme":
                    entries.append(dict(entries[0], mark_id="m15", scheme_id="absent"))
                    marks[15]["scheme"] = "absent"

                (rugs_dir / "r0.json").write_text(json.dumps({"id": "r0", "marks": marks}), encoding="utf-8")
                log.write_text("".join(json.dumps(e) + "\n" for e in entries), encoding="utf-8")

                model_p = root / "schemefit_calib_v1.json"
                res = CS.run_calibration(
                    etalons_path=log, work_dir=work, img_dir=img_dir, rect_dir=rect_dir, rugs_dir=rugs_dir,
                    verified_only=(case != "manual"), out_model=model_p, out_report=root / "rep.md",
                )
                state = LNA._schemefit_freshness(root, root)
                self.assertTrue(state["calib_fresh"], f"case={case} should stay fresh immediately after calibration")
                if case == "manual":
                    self.assertEqual(res["n_etalons"], 16)
                    self.assertEqual(state["et_total"], 16)
                elif case == "legacy":
                    self.assertEqual(res["n_etalons"], 15)
                    self.assertEqual(state["skip_reasons"].get("legacy_excluded_verified_only"), 1)
                elif case == "missing_scheme":
                    self.assertEqual(res["n_etalons"], 15)
                    self.assertEqual(state["skip_reasons"].get("no_scheme"), 1)

    def test_mutation_same_count_and_scheme_appearing_invalidate(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            work, img_dir, rect_dir, rugs_dir, marks, entries, sch = _setup_fixture(root)
            entries.append(dict(entries[0], mark_id="m15", scheme_id="absent"))
            marks[15]["scheme"] = "absent"
            log = root / "recolor_etalons.jsonl"
            (rugs_dir / "r0.json").write_text(json.dumps({"id": "r0", "marks": marks}), encoding="utf-8")
            log.write_text("".join(json.dumps(e) + "\n" for e in entries), encoding="utf-8")
            model_p = root / "schemefit_calib_v1.json"
            CS.run_calibration(
                etalons_path=log, work_dir=work, img_dir=img_dir, rect_dir=rect_dir, rugs_dir=rugs_dir,
                verified_only=True, out_model=model_p, out_report=root / "rep.md",
            )
            self.assertTrue(LNA._schemefit_freshness(root, root)["calib_fresh"])

            # 1. Изменение палитры при том же количестве (15) и том же ts -> устаревает
            mutated = list(entries)
            mutated[0] = dict(mutated[0], palette=["#cc0000", "#0000cc"])
            log.write_text("".join(json.dumps(e) + "\n" for e in mutated), encoding="utf-8")
            self.assertFalse(LNA._schemefit_freshness(root, root)["calib_fresh"])

            # Вернём исходный журнал -> снова актуально
            log.write_text("".join(json.dumps(e) + "\n" for e in entries), encoding="utf-8")
            self.assertTrue(LNA._schemefit_freshness(root, root)["calib_fresh"])

            # 2. Ранее отсутствующая схема появилась -> снова устаревает (15 -> 16)
            absent = dict(sch, id="absent")
            (work / "absent.json").write_text(json.dumps(absent), encoding="utf-8")
            st = LNA._schemefit_freshness(root, root)
            self.assertFalse(st["calib_fresh"])
            self.assertEqual(st["et_total"], 16)

    def test_revoke_and_recheck_without_infinite_loop(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            work, img_dir, rect_dir, rugs_dir, marks, entries, _ = _setup_fixture(root, n_verified=16)
            log = root / "recolor_etalons.jsonl"
            (rugs_dir / "r0.json").write_text(json.dumps({"id": "r0", "marks": marks[:16]}), encoding="utf-8")
            log.write_text("".join(json.dumps(e) + "\n" for e in entries), encoding="utf-8")
            model_p = root / "schemefit_calib_v1.json"
            CS.run_calibration(
                etalons_path=log, work_dir=work, img_dir=img_dir, rect_dir=rect_dir, rugs_dir=rugs_dir,
                verified_only=True, out_model=model_p, out_report=root / "rep.md",
            )
            self.assertTrue(LNA._schemefit_freshness(root, root)["calib_fresh"])

            # Отзыв одного эталона (16 -> 15) -> устаревает
            with log.open("a", encoding="utf-8") as f:
                f.write(json.dumps(dict(entries[0], purpose="revoked", ts=1700000050)) + "\n")
            self.assertFalse(LNA._schemefit_freshness(root, root)["calib_fresh"])

            # Повторный прогон калибровки -> снова актуально
            CS.run_calibration(
                etalons_path=log, work_dir=work, img_dir=img_dir, rect_dir=rect_dir, rugs_dir=rugs_dir,
                verified_only=True, out_model=model_p, out_report=root / "rep.md",
            )
            self.assertTrue(LNA._schemefit_freshness(root, root)["calib_fresh"])

    def test_legacy_model_without_fingerprint_compatible(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            log = root / "recolor_etalons.jsonl"
            recs = [
                {
                    "rid": "r0", "mark_id": f"m{i}", "scheme_id": "s0",
                    "rows": ["01", "10"], "palette": ["#ffffff", "#000000"],
                    "purpose": "reference", "verified": True, "ts": 1700000000,
                }
                for i in range(16)
            ]
            log.write_text("".join(json.dumps(r) + "\n" for r in recs), encoding="utf-8")
            (root / "schemefit_calib_v1.json").write_text(
                json.dumps({"n_etalons": 16, "trained_ts": 1700000010, "params": {"merge_de": 18}}),
                encoding="utf-8",
            )
            self.assertTrue(LNA._schemefit_freshness(root, root)["calib_fresh"])
            with log.open("a", encoding="utf-8") as f:
                f.write(json.dumps(dict(recs[0], purpose="revoked", ts=1700000030)) + "\n")
            self.assertFalse(LNA._schemefit_freshness(root, root)["calib_fresh"])


if __name__ == "__main__":
    unittest.main()
