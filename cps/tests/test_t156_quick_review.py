"""T-156: быстрая оценка раскрасок не меняет эталоны и готовность; эталон — только явный и поштучный."""
from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from fastapi import FastAPI
from fastapi.testclient import TestClient
from PIL import Image

CPS_DIR = Path(__file__).resolve().parents[1]
for p in (str(CPS_DIR), str(CPS_DIR / "tools")):
    if p not in sys.path:
        sys.path.insert(0, p)

import recolor_etalons as RE  # noqa: E402

ROWS = ["0110", "1221", "1221", "0110"]
PAL = ["#f5f0e6", "#9a2b25", "#1f3152"]
REV = "/api/revision/recolors"


def _app(data: Path, work: Path):
    os.environ["CPS_NO_SCHED"] = "1"
    import rugs
    app = FastAPI()
    rugs.install(app, str(data), str(work))
    return app


class Base(unittest.TestCase):
    N = 10

    def setUp(self):
        self.td = tempfile.TemporaryDirectory()
        root = Path(self.td.name)
        self.data, self.work = root / "data", root / "work"
        for d in (self.data / "rugs", self.data / "rug_img", self.data / "out", self.work):
            d.mkdir(parents=True)
        (self.work / "t01_f01.json").write_text(json.dumps({
            "id": "t01_f01", "meta": {"name_az": "Buta"}, "palette": PAL,
            "matrix": {"w": 4, "h": 4, "rows": ROWS}}), encoding="utf-8")
        rgb = np.full((600, 600, 3), (165, 48, 42), np.uint8)
        rgb[180:420, 180:420] = (31, 49, 82)
        rgb[260:340, 260:340] = (230, 220, 200)
        marks = [{"id": f"m{i}", "box": [0.2 + i * 0.005, 0.2, 0.55, 0.55], "zone": "field",
                  "status": "confirmed", "scheme": "t01_f01"} for i in range(self.N)]
        Image.fromarray(rgb).save(self.data / "rug_img" / "r1.jpg", quality=95)
        self.rug_path = self.data / "rugs" / "r1.json"
        self.rug_path.write_text(json.dumps({
            "id": "r1", "title": "Synthetic", "w": 1600, "h": 1200, "frame": "whole",
            "layout": {"quad": [[0, 0], [1, 0], [1, 1], [0, 1]], "quad_status": "confirmed"},
            "marks": marks}), encoding="utf-8")
        self.client = TestClient(_app(self.data, self.work))

    def tearDown(self):
        self.td.cleanup()

    # --- helpers ---
    def items(self, status="pending"):
        return self.client.get(REV, params={"status": status, "rect_hires": 0}).json()

    def review(self, items, action="quick.accept", batch="b1", **kw):
        body = {"batch": batch, "action": action, "items": [
            {"rid": i["rid"], "mark_id": i["mark_id"], "scheme": i["scheme"], "ver": i["ver"],
             "prev": (i.get("review") or {}).get("id")} for i in items], **kw}
        return self.client.post(REV + "/review", json=body)

    def etalon_lines(self):
        p = self.data / "recolor_etalons.jsonl"
        return [json.loads(x) for x in p.read_text(encoding="utf-8").split("\n") if x] if p.exists() else []

    def calib_keys(self):
        """Что реально увидит калибратор (оба источника)."""
        import calibrate_schemefit as CS
        recs = CS.load_etalons_multi([self.data / "recolor_etalons.jsonl"])
        keys = [(r["rid"], r["mark_id"]) for r in recs]
        state = RE.load_state([self.data / "recolor_etalons.jsonl"])
        keys += [(r["rid"], r["mark_id"]) for r in CS._scan_rugs_manual_recolors(self.data / "rugs")
                 if (r["rid"], r["mark_id"]) not in state.decided and (r["rid"], r["mark_id"]) not in keys]
        return keys

    def mission(self):
        m = self.client.get("/api/micro/mission").json()
        return next(g for g in m["goals"] if g["id"] == "recolor")["done"], m["left"]["recolor"]

    def step5(self):
        import showcase_pool as SHP
        r = json.loads(self.rug_path.read_text(encoding="utf-8"))
        ev = SHP.evaluate_rug_checklist(
            r, rid="r1", etalon_rids=SHP.load_recolor_etalon_rids(self.data),
            decided_pairs=SHP.load_recolor_decided_pairs(self.data))
        return next(c for c in ev["checklist"] if c["key"] == "recolor_pbr")["done"]

    def save_reference(self, mark="m0", palette=PAL, rows=ROWS, **kw):
        return self.client.post("/api/rugs/r1/recolor_save", json={
            "mark_id": mark, "scheme": "t01_f01", "palette": palette, "rows": rows, "verified": True, **kw})

    def save_marks(self, recolor_by_id):
        r = json.loads(self.rug_path.read_text(encoding="utf-8"))
        for m in r["marks"]:
            if m["id"] in recolor_by_id:
                m["recolor"] = recolor_by_id[m["id"]]
        res = self.client.post("/api/rugs/r1", json={"marks": r["marks"]})
        self.assertEqual(res.status_code, 200, res.text)
        return {m["id"]: m for m in json.loads(self.rug_path.read_text(encoding="utf-8"))["marks"]}


class QuickReview(Base):
    def test_seven_of_ten_change_nothing_but_the_queue(self):
        before = self.items()
        self.assertEqual(before["counts"]["pending"], 10)
        self.assertTrue(all(i["rateable"] for i in before["items"]))
        card, mission, ready = self.rug_path.read_bytes(), self.mission(), self.step5()

        res = self.review(before["items"][:7]).json()
        self.assertEqual((res["saved"], res["failed"]), (7, 0))
        after = self.items()
        self.assertEqual((after["counts"]["pending"], after["counts"]["accepted"]), (3, 7))
        self.assertEqual(after["counts"]["match_share"], 1.0)
        self.assertEqual(self.etalon_lines(), [])
        self.assertEqual(self.rug_path.read_bytes(), card)
        self.assertEqual(self.calib_keys(), [])
        self.assertEqual(self.mission(), mission)
        self.assertFalse(ready)
        self.assertFalse(self.step5())

    def test_retry_undo_and_late_replay(self):
        items = self.items()["items"][:3]
        self.review(items)
        again = self.review(items).json()
        self.assertEqual((again["saved"], again["duplicates"]), (0, 3))
        # F5 / перезапуск сервера: состояние и кнопка отмены на месте
        self.client = TestClient(_app(self.data, self.work))
        state = self.items()
        self.assertEqual(state["counts"]["accepted"], 3)
        self.assertEqual(state["undo"], {"batch": "b1", "n": 3})
        undone = self.client.post(REV + "/review/undo", json={"batch": "b1"}).json()
        self.assertEqual(undone["undone"], 3)
        late = self.review(items).json()  # запрос, застрявший в сети
        self.assertEqual(late["saved"], 0)
        self.assertEqual(self.items()["counts"]["pending"], 10)
        self.assertIsNone(self.items()["undo"])

    def test_two_tabs_conflict_keeps_first_decision(self):
        stale = self.items()["items"][:1]
        self.review(stale, batch="tabA")
        res = self.review(stale, action="quick.fix", batch="tabB", reason="outline").json()
        self.assertEqual(res["results"][0]["error"], "conflict")
        self.assertEqual(self.items("accepted")["counts"]["accepted"], 1)
        fresh = self.items("accepted")["items"]  # после обновления вкладки B замена разрешена
        self.assertEqual(self.review(fresh, action="quick.fix", batch="tabB2", reason="outline").json()["saved"], 1)
        undo_old = self.client.post(REV + "/review/undo", json={"batch": "tabA"}).json()
        self.assertEqual(undo_old["results"][0]["error"], "superseded")

    def test_partial_failure_retries_only_failed(self):
        items = self.items()["items"][:4]
        good = items[2]["ver"]
        items[2]["ver"] = "q1-stale"
        res = self.review(items).json()
        self.assertEqual((res["saved"], res["failed"]), (3, 1))
        self.assertEqual(res["results"][2]["error"], "stale_version")
        self.assertEqual(self.items()["counts"]["pending"], 7)
        items[2]["ver"] = good
        self.assertEqual(self.review(items[2:3], batch="b2").json()["saved"], 1)

    def test_fix_shape_skip_give_no_readiness(self):
        it = self.items()["items"]
        self.review(it[0:1], action="quick.fix", batch="f", reason="color")
        self.review(it[1:2], action="shape", batch="s")
        self.review(it[2:3], action="skip", batch="k")
        c = self.items()["counts"]
        self.assertEqual((c["fix"], c["shape"], c["skipped"], c["pending"]), (1, 1, 1, 8))
        self.assertEqual(c["match_share"], 0.0)  # пропуск в долю не входит
        self.assertEqual(self.items()["items"][-1]["status"], "skipped")  # вернётся в конце
        self.assertEqual((self.etalon_lines(), self.calib_keys(), self.step5()), ([], [], False))

    def test_new_input_version_returns_pair_and_keeps_history(self):
        self.review(self.items()["items"][:1])
        r = json.loads(self.rug_path.read_text(encoding="utf-8"))
        r["marks"][0]["box"][1] += 0.05
        self.rug_path.write_text(json.dumps(r), encoding="utf-8")
        self.client = TestClient(_app(self.data, self.work))
        self.assertEqual(self.items()["counts"]["pending"], 10)
        log = (self.data / "recolor_reviews.jsonl").read_text(encoding="utf-8").strip().split("\n")
        self.assertEqual(len(log), 1)

    def test_bad_requests(self):
        it = self.items()["items"][:1]
        self.assertEqual(self.review(it, action="etalon").status_code, 400)
        self.assertEqual(self.review(it, reason="color").status_code, 400)  # причина только у quick.fix
        self.assertEqual(self.review(it, batch="").status_code, 400)


class Reference(Base):
    def test_one_at_a_time_and_only_verified(self):
        it = self.items()["items"][:2]
        payload = [{"rid": "r1", "mark_id": i["mark_id"], "scheme": "t01_f01",
                    "palette": i["preview"]["palette"], "rows": i["preview"]["rows"]} for i in it]
        bulk = lambda items, **kw: self.client.post(REV + "/bulk", json={"action": "etalon", "items": items, **kw})
        self.assertEqual(bulk(payload, verified=True).json()["error"], "etalon_one_at_a_time")
        self.assertEqual(bulk(payload[:1]).json()["error"], "not_verified")
        self.assertEqual(self.client.post("/api/rugs/r1/recolor_save", json={
            "mark_id": "m0", "scheme": "t01_f01", "palette": PAL, "rows": ROWS}).json()["error"], "not_verified")
        micro = self.client.post("/api/micro/answer", json={
            "type": "recolor", "rid": "r1", "mark_id": "m0", "a": "etalon", "scheme_id": "t01_f01",
            "palette": PAL, "rows": ROWS})
        self.assertEqual(micro.status_code, 400)
        self.assertEqual(self.save_reference(rows=["09"]).json()["error"], "bad_rows")
        self.assertEqual(self.etalon_lines(), [])
        ok = bulk(payload[:1], verified=True)
        self.assertEqual(ok.status_code, 200, ok.text)
        self.assertEqual(self.calib_keys(), [("r1", "m0")])

    def test_one_sample_replace_and_revoke(self):
        self.assertEqual(self.save_reference().status_code, 200)
        self.save_marks({"m0": {"palette": PAL, "rows": ROWS[::-1]}})  # тот же образец из двух источников
        self.assertEqual(self.calib_keys(), [("r1", "m0")])
        self.assertEqual(self.mission()[0], 1)
        fixed = ["2112", "1001", "1001", "2112"]
        self.assertEqual(self.save_reference(rows=fixed).json()["verified_count"], 1)
        state = RE.load_state([self.data / "recolor_etalons.jsonl"])
        self.assertEqual([r["rows"] for r in state.records], [fixed])
        self.assertEqual(len(self.etalon_lines()), 2)  # история сохранена
        self.assertTrue(self.step5())

        res = self.client.post("/api/rugs/r1/recolor_revoke", json={"mark_id": "m0", "scheme": "t01_f01"})
        self.assertEqual(res.status_code, 200, res.text)
        self.assertEqual((self.calib_keys(), self.mission()[0], self.step5()), ([], 0, False))
        self.assertEqual(len(self.etalon_lines()), 3)
        self.assertFalse(self.client.get("/api/schemes/t01_f01/recolors").json()["items"])
        self.assertEqual(self.mission()[1], 10)  # пара снова в очереди /m

    def test_two_reference_events_and_calibrator_reads_them(self):
        import calibrate_schemefit as CS
        self.save_reference("m0")
        self.save_reference("m1")
        root = Path(self.td.name)
        res = CS.run_calibration(
            etalons_path=self.data / "recolor_etalons.jsonl", work_dir=self.work,
            img_dir=self.data / "rug_img", rect_dir=self.data / "none", rugs_dir=self.data / "rugs",
            out_model=root / "model.json", out_report=root / "report.md", verified_only=True)
        self.assertEqual((res["n_etalons"], res["n_verified"], res["n_legacy"]), (2, 2, 0))


class ProjectPaletteAndLegacy(Base):
    LEGACY = {"palette": ["#000000", "#ffffff"], "rows": ["01", "10"]}

    def seed(self):
        """Данные, записанные до T-156: назначения нет."""
        r = json.loads(self.rug_path.read_text(encoding="utf-8"))
        r["marks"][0]["recolor"] = dict(self.LEGACY)
        self.rug_path.write_text(json.dumps(r), encoding="utf-8")
        RE.append_jsonl(self.data / "recolor_etalons.jsonl",
                        {"rid": "r1", "mark_id": "m1", "scheme_id": "t01_f01", "ts": 1, **self.LEGACY})
        self.client = TestClient(_app(self.data, self.work))

    def test_legacy_still_counts_and_is_reported_apart(self):
        self.seed()
        self.assertEqual(sorted(self.calib_keys()), [("r1", "m0"), ("r1", "m1")])
        c = self.items("all")["counts"]
        self.assertEqual((c["etalon"], c["legacy"], c["verified"]), (2, 2, 0))
        self.assertTrue(self.step5())

    def test_style_is_not_an_etalon_and_survives_resave(self):
        style = {"palette": PAL, "rows": ROWS}
        marks = self.save_marks({"m2": style})
        self.assertEqual(marks["m2"]["recolor"]["purpose"], "style")
        marks = self.save_marks({})  # обычное повторное сохранение карточки
        self.assertEqual(marks["m2"]["recolor"]["purpose"], "style")
        marks = self.save_marks({"m2": {**style, "purpose": "reference"}})  # клиент не назначает эталон
        self.assertEqual(marks["m2"]["recolor"]["purpose"], "style")
        self.assertEqual((self.calib_keys(), self.etalon_lines(), self.step5()), ([], [], False))
        self.assertEqual(self.mission(), (0, 10))
        marks = self.save_marks({"m2": {"revert": True}})
        self.assertNotIn("recolor", marks["m2"])

    def test_style_over_legacy_keeps_it_and_reverts(self):
        self.seed()
        self.save_marks({"m0": {"palette": PAL, "rows": ROWS}})
        self.assertIn(("r1", "m0"), self.calib_keys())
        import calibrate_schemefit as CS
        got = CS._scan_rugs_manual_recolors(self.data / "rugs")
        self.assertEqual(got[0]["palette"], self.LEGACY["palette"])
        marks = self.save_marks({"m0": {"revert": True}})
        self.assertEqual(marks["m0"]["recolor"], self.LEGACY)


class Rollback(Base):
    def test_rollback_hides_style_and_revoked_from_old_code(self):
        sys.path.insert(0, str(CPS_DIR / "tools"))
        import recolor_rollback as RB
        item = next(i for i in self.items()["items"] if i["mark_id"] == "m1")
        res = self.client.post(REV + "/bulk", json={"action": "etalon", "verified": True, "items": [
            {"rid": "r1", "mark_id": "m1", "scheme": "t01_f01",
             "palette": item["preview"]["palette"], "rows": item["preview"]["rows"]}]})
        self.assertEqual(res.status_code, 200, res.text)  # пишет и JSONL, и mark.recolor
        self.assertEqual(self.save_reference("m2").status_code, 200)
        self.client.post("/api/rugs/r1/recolor_revoke", json={"mark_id": "m2", "scheme": "t01_f01"})
        self.save_marks({"m3": {"palette": PAL, "rows": ROWS}})
        before = (self.rug_path.read_bytes(), (self.data / "recolor_etalons.jsonl").read_bytes())

        dry = RB.rollback(self.data)
        self.assertEqual((self.rug_path.read_bytes(), (self.data / "recolor_etalons.jsonl").read_bytes()), before)
        self.assertEqual(dry["jsonl_after"], 1)

        rep = RB.rollback(self.data, apply=True)
        # старый код: любой mark.recolor и любая строка JSONL считаются эталоном
        marks = json.loads(self.rug_path.read_text(encoding="utf-8"))["marks"]
        self.assertEqual([m["id"] for m in marks if m.get("recolor")], ["m1"])
        self.assertNotIn("purpose", marks[1]["recolor"])
        self.assertEqual([r["mark_id"] for r in self.etalon_lines()], ["m1"])
        backup = Path(rep["backup"])
        self.assertEqual((backup / "rugs" / "r1.json").read_bytes(), before[0])
        self.assertEqual((backup / "recolor_etalons.jsonl").read_bytes(), before[1])


if __name__ == "__main__":
    unittest.main()
