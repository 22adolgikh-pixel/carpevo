import json
import tempfile
import unittest
from pathlib import Path

from cps import latif_next_actions as LNA
from cps import recolor_etalons as RE
from cps import showcase_pool as SP
from cps.tools import calibrate_schemefit as CAL


def _base_record(**kw):
    rec = {
        "rid": "azcm_72",
        "mark_id": "m0",
        "scheme_id": "t40_f03",
        "purpose": "reference",
        "verified": True,
        "rows": ["01", "10"],
        "palette": ["#ffffff", "#1a1a1a"],
        "ts": 1700000000,
    }
    rec.update(kw)
    return rec


class TestT170MissionAndLegacy(unittest.TestCase):
    def test_empty_palette_cannot_complete_step5(self):
        with tempfile.TemporaryDirectory() as td:
            log = Path(td) / "recolor_etalons.jsonl"
            log.write_text(json.dumps(_base_record(palette=[], rows=[])), encoding="utf-8")
            self.assertEqual(len(CAL.load_etalons_multi([log])), 0)
            rids = RE.load_state([log]).rids()
            self.assertEqual(rids, set())
            chk = SP.evaluate_rug_checklist({"marks": [], "layout": {"bounds": [0, 1]}}, rid="azcm_72", etalon_rids=rids)
            step5 = next(s for s in chk["checklist"] if s["key"] == "recolor_pbr")
            self.assertFalse(step5["done"])

    def test_mission_excludes_empty_record(self):
        with tempfile.TemporaryDirectory() as td:
            log = Path(td) / "recolor_etalons.jsonl"
            log.write_text(json.dumps(_base_record(ts=1000, rows=[], palette=[])), encoding="utf-8")
            self.assertEqual(LNA.load_recolor_etalon_timestamps([log]), [])

    def test_newest_revision_across_logs(self):
        with tempfile.TemporaryDirectory() as td:
            p1 = Path(td) / "a.jsonl"
            p2 = Path(td) / "b.jsonl"
            # Explicit records: newer ts=20 in p1, older ts=10 in p2
            p1.write_text(json.dumps(_base_record(ts=20)) + "\n", encoding="utf-8")
            p2.write_text(json.dumps(_base_record(ts=10)) + "\n", encoding="utf-8")
            self.assertEqual(CAL.load_etalons_multi([p1, p2])[0]["ts"], 20)
            self.assertEqual(CAL.load_etalons_multi([p2, p1])[0]["ts"], 20)

            # Legacy records (no purpose): newer ts=200 must win regardless of file order
            leg_new = _base_record(mark_id="m_leg", ts=200)
            leg_old = _base_record(mark_id="m_leg", ts=100)
            leg_new.pop("purpose")
            leg_old.pop("purpose")
            p1.write_text(json.dumps(leg_new) + "\n", encoding="utf-8")
            p2.write_text(json.dumps(leg_old) + "\n", encoding="utf-8")
            self.assertEqual(CAL.load_etalons_multi([p1, p2])[0]["ts"], 200)
            self.assertEqual(CAL.load_etalons_multi([p2, p1])[0]["ts"], 200)

    def test_replacement_invalidates_mission(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            log = root / "recolor_etalons.jsonl"
            log.write_text(
                "\n".join(json.dumps(_base_record(ts=1700000020, mark_id=str(i))) for i in range(15)),
                encoding="utf-8",
            )
            model = {"n_etalons": 15, "trained_ts": 1700000010, "params": CAL.SF.DEFAULT_CALIB}
            (root / "schemefit_calib_v1.json").write_text(json.dumps(model), encoding="utf-8")
            goals, _ = LNA.apply_mission_auto_transition(
                [{"id": "recolor", "done": 15, "target": 15}],
                data_dir=root,
                models_dir=root,
                mc={},
                left={},
            )
            self.assertEqual(goals[0]["id"], "recolor")

    def test_revocation_history_preserved(self):
        with tempfile.TemporaryDirectory() as td:
            log = Path(td) / "recolor_etalons.jsonl"
            rec_ref = _base_record(ts=10, purpose="reference")
            rec_rev = _base_record(ts=20, purpose="revoked")
            log.write_text(json.dumps(rec_ref) + "\n" + json.dumps(rec_rev) + "\n", encoding="utf-8")
            st = RE.load_state([log])
            self.assertIn(("azcm_72", "m0"), st.decided)
            self.assertIn(("azcm_72", "m0"), st.revoked)
            self.assertEqual(st.records, [])
            self.assertEqual(st.rids(), set())

    def test_t172_build_next_actions_agrees_with_mission_on_replacement_and_equal_ts(self):
        """T-172: apply_mission_auto_transition и build_next_actions согласованы при замене,
        одинаковом ts, переобучении без выигрыша (#65) и чтении второго журнала."""
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            cps_data = root / "cps" / "data"
            sec_data = root / "data"
            cps_data.mkdir(parents=True)
            sec_data.mkdir(parents=True)

            log1 = cps_data / "recolor_etalons.jsonl"
            log2 = sec_data / "recolor_etalons.jsonl"
            log1.write_text(
                "\n".join(json.dumps(_base_record(ts=1700000020, mark_id=str(i))) for i in range(15)),
                encoding="utf-8",
            )
            model_p = root / "schemefit_calib_v1.json"

            # 1. Замена с сохранением n=15: ts=1700000020 > trained_ts=1700000010 -> оба пути требуют калибровку
            model_p.write_text(
                json.dumps({"v": 1, "n_etalons": 15, "trained_ts": 1700000010, "params": CAL.SF.DEFAULT_CALIB}),
                encoding="utf-8",
            )
            goals, _ = LNA.apply_mission_auto_transition(
                [{"id": "recolor", "done": 15, "target": 15}],
                data_dir=cps_data, models_dir=root, mc={}, left={},
            )
            na = LNA.build_next_actions(data_dir=cps_data, models_dir=root, mc={}, left={})
            self.assertEqual(goals[0]["id"], "recolor")
            self.assertFalse(na["schemefit_calibrated"])
            self.assertIn("calibrate_schemefit", [a["id"] for a in na["actions"]])

            # 2. Одинаковые метки времени (trained_ts == 1700000020) и переобучение без выигрыша (#65)
            model_p.write_text(
                json.dumps({
                    "v": 1, "n_etalons": 15, "trained_ts": 1700000020,
                    "improved": False, "status": "checked_default_optimal",
                    "params": CAL.SF.DEFAULT_CALIB,
                }),
                encoding="utf-8",
            )
            goals_eq, _ = LNA.apply_mission_auto_transition(
                [{"id": "recolor", "done": 15, "target": 15}],
                data_dir=cps_data, models_dir=root, mc={}, left={},
            )
            na_eq = LNA.build_next_actions(data_dir=cps_data, models_dir=root, mc={}, left={})
            self.assertEqual(goals_eq[0]["id"], "recolor_verify")
            self.assertTrue(na_eq["schemefit_calibrated"])

            # 3. Замена во втором журнале (data/recolor_etalons.jsonl) с ts=1700000030 -> оба пути снова требуют калибровку
            log2.write_text(json.dumps(_base_record(ts=1700000030, mark_id="0")), encoding="utf-8")
            goals_2nd, _ = LNA.apply_mission_auto_transition(
                [{"id": "recolor", "done": 15, "target": 15}],
                data_dir=cps_data, models_dir=root, mc={}, left={},
            )
            na_2nd = LNA.build_next_actions(data_dir=cps_data, models_dir=root, mc={}, left={})
            self.assertEqual(goals_2nd[0]["id"], "recolor")
            self.assertFalse(na_2nd["schemefit_calibrated"])

    def test_t176_revoke_after_training_and_no_infinite_loop(self):
        """T-176: отзыв 16 -> 15 после обучения инвалидирует модель в обеих функциях
        (в обоих журналах); повторная калибровка без выигрыша снимает устаревание."""
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            cps_data = root / "cps" / "data"
            sec_data = root / "data"
            cps_data.mkdir(parents=True)
            sec_data.mkdir(parents=True)

            log1 = cps_data / "recolor_etalons.jsonl"
            log2 = sec_data / "recolor_etalons.jsonl"
            records = [_base_record(ts=1700000000, mark_id=str(i)) for i in range(16)]
            log1.write_text("".join(json.dumps(r) + "\n" for r in records), encoding="utf-8")

            model_p = root / "schemefit_calib_v1.json"
            model_p.write_text(
                json.dumps({"v": 1, "n_etalons": 16, "trained_ts": 1700000010, "params": CAL.SF.DEFAULT_CALIB}),
                encoding="utf-8",
            )

            # 1. До отзыва модель актуальна
            goals0, _ = LNA.apply_mission_auto_transition(
                [{"id": "recolor", "done": 16, "target": 15}],
                data_dir=cps_data, models_dir=root, mc={}, left={},
            )
            na0 = LNA.build_next_actions(data_dir=cps_data, models_dir=root, mc={}, left={})
            self.assertEqual(goals0[0]["id"], "recolor_verify")
            self.assertTrue(na0["schemefit_calibrated"])

            # 2. Отзыв в основном журнале (16 -> 15) после обучения
            with log1.open("a", encoding="utf-8") as f:
                f.write(json.dumps(dict(records[0], purpose="revoked", ts=1700000030)) + "\n")
            goals1, _ = LNA.apply_mission_auto_transition(
                [{"id": "recolor", "done": 15, "target": 15}],
                data_dir=cps_data, models_dir=root, mc={}, left={},
            )
            na1 = LNA.build_next_actions(data_dir=cps_data, models_dir=root, mc={}, left={})
            self.assertEqual(goals1[0]["id"], "recolor")
            self.assertFalse(na1["schemefit_calibrated"])
            self.assertIn("calibrate_schemefit", [a["id"] for a in na1["actions"]])

            # 3. Переобучение на 15 образцах без выигрыша -> старый отзыв не вызывает бесконечный цикл
            model_p.write_text(
                json.dumps({
                    "v": 1, "n_etalons": 15, "trained_ts": 1700000040,
                    "improved": False, "status": "checked_default_optimal",
                    "params": CAL.SF.DEFAULT_CALIB,
                }),
                encoding="utf-8",
            )
            goals2, _ = LNA.apply_mission_auto_transition(
                [{"id": "recolor", "done": 15, "target": 15}],
                data_dir=cps_data, models_dir=root, mc={}, left={},
            )
            na2 = LNA.build_next_actions(data_dir=cps_data, models_dir=root, mc={}, left={})
            self.assertEqual(goals2[0]["id"], "recolor_verify")
            self.assertTrue(na2["schemefit_calibrated"])

            # 4. Отзыв во втором журнале (data/recolor_etalons.jsonl) снова инвалидирует модель
            log2.write_text(json.dumps(dict(records[1], purpose="revoked", ts=1700000050)) + "\n", encoding="utf-8")
            goals3, _ = LNA.apply_mission_auto_transition(
                [{"id": "recolor", "done": 14, "target": 15}],
                data_dir=cps_data, models_dir=root, mc={}, left={},
            )
            na3 = LNA.build_next_actions(data_dir=cps_data, models_dir=root, mc={}, left={})
            self.assertEqual(goals3[0]["id"], "recolor")
            self.assertFalse(na3["schemefit_calibrated"])


if __name__ == "__main__":
    unittest.main()
