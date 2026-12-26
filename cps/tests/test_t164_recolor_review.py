"""T-164. Synthetic only. T164_STRICT=1 exposes known failures on 240ab23."""
import inspect
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from PIL import Image

from cps import knot_scale, revision_center as rc, showcase_pool as pool
from cps.tools import calibrate_schemefit as cal


def fixed_in_168_169(test):
    if "rect_resolver" in inspect.signature(cal.run_calibration).parameters:
        return test
    return defect(test)


def fixed_in_156(test):
    return test if hasattr(pool, 'load_recolor_decided_pairs') else defect(test)


def defect(test):
    return test if os.getenv("T164_STRICT") == "1" else unittest.expectedFailure(test)


class ReviewFixture(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.rugs = self.root / "rugs"
        self.work = self.root / "work"
        self.rect = self.root / "rug_rect"
        for path in (self.rugs, self.work, self.rect):
            path.mkdir()
        self.log = self.root / "recolor_etalons.jsonl"
        self.card = self.rugs / "r.json"
        self.paths = dict(data_dir=self.root, rugs_dir=self.rugs, work_dir=self.work)
        self.paint = dict(rows=["000000", "011110", "010010", "010010", "011110", "000000"],
                          palette=["#ffffff", "#000000"])
        self.scheme = self.work / "s.json"
        self.scheme.write_text(json.dumps(dict(matrix=self.paint, palette=self.paint["palette"])))
        self.rug = dict(id="r", marks=[dict(id=f"m{i}", scheme="s", status="confirmed",
                                            box=[0, 0, 1, 1]) for i in range(10)])
        self.card.write_text(json.dumps(self.rug))
        self.record = dict(rid="r", mark_id="m0", scheme_id="s", box=[0, 0, 1, 1], **self.paint)
        image = Image.new("RGB", (36, 36), "#ac3030")
        image.paste("#184794", (6, 6, 30, 30))
        image.save(self.rect / "r.png")
        image.save(self.root / "raw.png")
        self.enterContext(patch.object(rc, "_FIT_CACHE", {}))
        self.enterContext(patch.object(cal.SF, "_CALIB_CACHE", dict(path=None, mtime=None, params=None)))
        self.enterContext(patch.object(cal.SF, "CALIB_PATH", self.root / "absent.json"))
        self.enterContext(patch.object(cal.SF, "load_dyes", return_value=[]))
        self.enterContext(patch.object(cal, "_load_bundle_schemes", return_value={}))

    def run_fit(self, **kwargs):
        return cal.run_calibration(**kwargs, etalons_path=self.log, work_dir=self.work,
                                   img_dir=self.root / "missing", rect_dir=self.rect,
                                   rugs_dir=self.rugs, out_model=self.root / "model.json",
                                   out_report=self.root / "report.md")

    def ready(self):
        result = pool.evaluate_rug_checklist(json.loads(self.card.read_text()),
                                             etalon_rids=pool.load_recolor_etalon_rids(self.root),
                                             **({'decided_pairs': pool.load_recolor_decided_pairs(self.root)}
                                                if hasattr(pool, 'load_recolor_decided_pairs') else {}))
        return next(s["done"] for s in result["checklist"] if s["num"] == 5)

    def queue(self, limit=0):
        return rc.build_recolor_items(**self.paths, rect_hires=False, fit_limit=limit,
                                      img_path_fn=lambda _: str(self.root / "raw.png"))

    def manual(self):
        self.rug["marks"][0]["recolor"] = self.paint
        self.card.write_text(json.dumps(self.rug))


class Review(ReviewFixture):
    def test_empty(self):
        self.assertFalse(self.ready())
        self.assertEqual(self.run_fit()["n_etalons"], 0)
        self.assertEqual(self.queue()["counts"]["pending"], 10)

    def test_legacy_jsonl_and_double_source(self):
        self.log.write_text((json.dumps(self.record) + "\n") * 2)
        self.assertEqual(self.run_fit()["n_etalons"], 1)
        self.manual()
        self.assertEqual(len(cal._scan_rugs_manual_recolors(self.rugs)), 1)
        self.assertEqual(self.run_fit()["n_etalons"], 1)
        self.assertTrue(self.ready())

    def test_legacy_manual_only(self):
        self.manual()
        self.assertEqual(cal.load_etalons_multi([self.log]), [])
        self.assertEqual(self.run_fit()["n_etalons"], 1)
        self.assertTrue(self.ready())

    def test_missing_photo(self):
        self.log.write_text(json.dumps(self.record))
        (self.rect / "r.png").unlink()
        self.assertEqual(self.run_fit()["skipped_reasons"], {"no_image": 1})

    def test_real_preview(self):
        self.assertEqual(self.queue(1)["items"][0]["preview"]["source"], "schemefit")

    @defect
    def test_empty_palette_cannot_complete_step5(self):
        self.log.write_text(json.dumps(dict(self.record, palette=[], rows=[])))
        self.assertEqual(self.run_fit()["n_etalons"], 0)
        self.assertFalse(self.ready())

    @fixed_in_168_169
    def test_missing_source_scheme_cannot_train_on_target(self):
        self.scheme.unlink()
        self.log.write_text(json.dumps(self.record))
        self.assertEqual(self.run_fit()["n_etalons"], 0)

    @fixed_in_156
    def test_cache_must_allow_fit_after_budget_limit(self):
        self.assertEqual(self.queue(0)["items"][0]["preview"]["source"], "scheme_base")
        self.assertEqual(self.queue(1)["items"][0]["preview"]["source"], "schemefit")

    @fixed_in_156
    def test_bulk_base_previews_cannot_create_references(self):
        items = self.queue()["items"]
        selected = [items[i] for i in (0, 2, 3, 5, 6, 8, 9)]
        payload = [dict(rid=x["rid"], mark_id=x["mark_id"], scheme=x["scheme"],
                        rows=x["preview"]["rows"], palette=x["preview"]["palette"])
                   for x in selected]
        code, result = rc.apply_recolors_bulk(**self.paths, action="etalon", items=payload)
        self.assertIn(code, (200, 400, 409, 422), result)
        self.assertEqual((self.queue()["counts"]["pending"], self.ready(),
                          len(cal.load_etalons_multi([self.log])),
                          len(cal._scan_rugs_manual_recolors(self.rugs))), (10, False, 0, 0))

    @defect
    def test_newest_revision_across_logs(self):
        other = self.root / "older.jsonl"
        self.log.write_text(json.dumps(dict(self.record, ts=20)))
        other.write_text(json.dumps(dict(self.record, ts=10)))
        self.assertEqual(cal.load_etalons_multi([self.log, other])[0]["ts"], 20)

    def test_loo_without_gain(self):
        self.log.write_text("\n".join(json.dumps(dict(self.record, mark_id=m)) for m in ("m0", "m1")))
        result = self.run_fit()
        self.assertEqual(result["n_etalons"], 2)
        self.assertFalse(result["improved"])
        self.assertEqual(result["baseline_mean_de00"], result["loo_mean_de00"])


    @fixed_in_156
    def test_one_reference_does_not_hide_siblings(self):
        self.log.write_text(json.dumps(dict(self.record, purpose="reference", verified=True)))
        self.assertEqual(self.queue()["counts"]["pending"], 9)

    @fixed_in_156
    def test_style_is_excluded(self):
        self.paint["purpose"] = "style"
        self.manual()
        self.assertEqual((self.run_fit()["n_etalons"], self.ready(),
                          self.queue()["counts"]["pending"]), (0, False, 10))

    @defect
    def test_mission_excludes_empty_record(self):
        self.log.write_text(json.dumps(dict(self.record, ts=1000, rows=[], palette=[])))
        self.assertEqual(rc.LNA.load_recolor_etalon_timestamps([self.log]), [])

    @defect
    def test_replacement_invalidates_mission(self):
        self.log.write_text("\n".join(json.dumps(dict(self.record, ts=1700000020, mark_id=str(i)))
                                      for i in range(15)))
        model = dict(n_etalons=15, trained_ts=1700000010, params=cal.SF.DEFAULT_CALIB)
        (self.root / "schemefit_calib_v1.json").write_text(json.dumps(model))
        goals, _ = rc.LNA.apply_mission_auto_transition(
            [dict(id="recolor", done=15, target=15)], data_dir=self.root,
            models_dir=self.root, mc={}, left={})
        self.assertEqual(goals[0]["id"], "recolor")

    @defect
    def test_api_reports_deployed_parameters(self):
        # Controlled scores: full winner differs from default but loses in LOO.
        self.log.write_text("\n".join(json.dumps(dict(self.record, mark_id=m)) for m in ("m0", "m1")))
        base = cal.SF.DEFAULT_CALIB
        with patch.object(cal, "_candidate_configs", return_value=[base, dict(base, merge_de=10)]), \
             patch.object(cal, "_eval_sample", side_effect=[(4, 4), (4, 4), (0, 0), (6, 6)]):
            result = self.run_fit()
        self.assertFalse(result["improved"])
        model = json.loads((self.root / "model.json").read_text())
        self.assertEqual(result["params"], model["params"])


class Contract(ReviewFixture):
    """T-156 v1, 95e55d7. No simulated responses."""
    url = "/api/revision/recolors"

    def run_fit(self, **kwargs):
        # Use the same raw image the API received, without falling back to rect.
        return super().run_fit(raw_resolver=lambda _: self.root / "raw.png", **kwargs)

    def setUp(self):
        super().setUp()
        from fastapi import FastAPI
        from fastapi.testclient import TestClient
        from cps import studio_extensions as se
        app = FastAPI()
        router = se.install_extensions(app, str(self.root), str(self.work),
                                       img_path_fn=lambda _: str(self.root / "raw.png"),
                                       rect_path_fn=lambda _: str(self.rect / "r.png"))
        if not any(route.path == self.url + "/review" for route in router.routes):
            if os.getenv("T164_REQUIRE_API") == "1":
                self.fail("T-156 review endpoint missing")
            self.skipTest("T-156 review endpoint missing")
        self.client = self.enterContext(TestClient(app))
        self.original = self.card.read_bytes()
        items = self.pending()["items"]
        self.assertEqual(len(items), 10)
        self.items = []
        for i in (0, 2, 3, 5, 6, 8, 9):
            x = items[i]
            self.assertTrue(x["rateable"])
            self.items.append(dict(rid="r", mark_id=x["mark_id"], scheme=x["scheme"],
                                   ver=x["ver"], prev=None, rows=x["preview"]["rows"],
                                   palette=x["preview"]["palette"]))

    def pending(self):
        res = self.client.get(self.url + "?rect_hires=0&status=pending")
        self.assertEqual(res.status_code, 200, res.text)
        return res.json()

    def post(self, path, **body):
        res = self.client.post(path, json=body)
        self.assertEqual(res.status_code, 200, res.text)
        return res.json()

    def vote(self, batch, items, action="quick.accept"):
        return self.post(self.url + "/review", batch=batch, action=action, items=items)

    def isolated(self):
        self.assertEqual(self.card.read_bytes(), self.original)
        self.assertFalse(self.log.exists() and self.log.read_bytes())
        self.assertEqual(rc.LNA.load_recolor_etalon_timestamps([self.log]), [])
        self.assertEqual(self.run_fit()["n_etalons"], 0)
        self.assertFalse(self.ready())

    def test_seven_retry_undo(self):
        self.assertEqual(self.vote("b1", self.items)["saved"], 7)
        self.assertEqual(self.vote("b1", self.items)["saved"], 0)
        state = self.pending()
        self.assertEqual({x["mark_id"] for x in state["items"]}, {"m1", "m4", "m7"})
        self.assertEqual(state["undo"]["n"], 7)
        events = (self.root / "recolor_reviews.jsonl").read_text().splitlines()
        self.assertEqual([json.loads(e)["action"] for e in events], ["quick.accept"] * 7)
        self.isolated()
        self.assertEqual(self.post(self.url + "/review/undo", batch="b1")["undone"], 7)
        self.assertEqual(len(self.pending()["items"]), 10)
        self.isolated()

    def test_partial_failure_retry_and_conflict(self):
        bad = dict(self.items[0], ver="q1-0000000000000000")
        res = self.vote("b2", [bad] + self.items[1:])
        self.assertEqual((res["saved"], res["failed"]), (6, 1))
        self.assertIn("stale_version", [r.get("error") for r in res["results"]])
        self.assertEqual(len(self.pending()["items"]), 4)
        self.assertEqual(self.vote("b3", self.items[:1])["saved"], 1)
        conflict = self.vote("b4", self.items[:1], "quick.fix")
        self.assertEqual(conflict["results"][0]["error"], "conflict")
        self.assertEqual(len(self.pending()["items"]), 3)
        self.isolated()

    def test_non_reference_actions(self):
        for i, action in enumerate(("skip", "shape", "quick.fix")):
            self.assertEqual(self.vote(f"n{i}", [self.items[i]], action)["saved"], 1)
            self.isolated()

    def test_new_input_reopens_pair(self):
        self.assertEqual(self.vote("b5", self.items[:1])["saved"], 1)
        self.assertEqual(len(self.pending()["items"]), 9)
        self.rug["marks"][0]["box"] = [0, 0, .9, 1]
        self.card.write_text(json.dumps(self.rug))
        items = self.pending()["items"]
        self.assertEqual(len(items), 10)
        self.assertNotEqual(items[0]["ver"], self.items[0]["ver"])

    def test_reference_replacement_revoke(self):
        self.manual()
        body = dict(self.items[0], verified=True, scheme_id="s", box=[0, 0, 1, 1])
        self.post("/api/rugs/r/recolor_save", **body)
        self.assertEqual(self.run_fit()["n_etalons"], 1)
        self.assertTrue(self.ready())
        self.post("/api/rugs/r/recolor_save", **dict(body, palette=["#002244", "#882211"]))
        self.assertEqual(self.run_fit()["n_etalons"], 1)
        self.post("/api/rugs/r/recolor_revoke", mark_id="m0", scheme="s")
        self.assertEqual(self.run_fit()["n_etalons"], 0)
        self.assertFalse(self.ready())
        self.assertGreaterEqual(len(self.log.read_text().splitlines()), 3)


    @fixed_in_168_169
    def test_rect_reference_requires_rect(self):
        (self.rect / "r.png").unlink()
        body = dict(self.items[0], verified=True, scheme_id="s", rect=True, box=[.25, .25, .5, .5])
        res = self.client.post("/api/rugs/r/recolor_save", json=body)
        self.assertIn(res.status_code, (400, 409, 422), res.text)
        self.assertFalse(self.log.exists())

    def test_quick_with_existing_references(self):
        entries = [dict(self.record, mark_id=m, purpose="reference", space="raw", ts=1)
                   for m in ("m1", "m4")]
        self.log.write_text("".join(json.dumps(e) + "\n" for e in entries))
        before = self.log.read_bytes()
        result = self.run_fit()
        self.assertEqual(result["n_etalons"], 2)
        self.assertTrue(self.ready())
        self.assertEqual(self.vote("existing", self.items)["saved"], 7)
        self.assertEqual(self.run_fit(), result)
        self.assertTrue(self.ready())
        self.assertEqual(self.log.read_bytes(), before)
        self.assertEqual(self.card.read_bytes(), self.original)


@unittest.skipUnless(hasattr(pool, "load_recolor_decided_pairs"), "requires T-156")
class Recovery(ReviewFixture):
    def setUp(self):
        super().setUp()
        self.raw = self.root / "rug_img"
        self.raw.mkdir()
        Image.new("RGB", (80, 40), "red").save(self.raw / "r.png")
        Image.new("RGB", (40, 80), "blue").save(self.rect / "r.png")

    def crop(self, space=None, **kwargs):
        rec = dict(self.record, box=[.25, .25, .5, .5], space=space)
        return cal._resolve_crop_and_carpet(rec, self.raw, self.rect, **kwargs)[0]

    @fixed_in_168_169
    def test_raw_cli(self):
        self.assertEqual(self.crop("raw").shape, (20, 40, 3))

    def test_raw_resolver_and_legacy(self):
        crop = self.crop("raw", raw_resolver=lambda rid: self.raw / "r.png")
        self.assertEqual(crop.shape, (20, 40, 3))
        self.assertEqual(crop[0, 0].tolist(), [255, 0, 0])
        for space in ("rect", None):
            self.assertEqual(self.crop(space).shape, (40, 20, 3))

    @fixed_in_168_169
    def test_raw_missing(self):
        (self.raw / "r.png").unlink()
        self.assertTrue(self.crop("raw", raw_resolver=lambda rid: None) is None)

    @fixed_in_168_169
    def test_rect_missing(self):
        (self.rect / "r.png").unlink()
        self.assertTrue(self.crop("rect") is None)

    def test_verified_only_legacy(self):
        self.manual()
        self.assertEqual(self.run_fit(verified_only=True)["n_etalons"], 0)
        self.log.write_text(json.dumps(dict(self.record, purpose="reference", space="rect")))
        self.assertEqual(self.run_fit(verified_only=True)["n_etalons"], 1)

    @fixed_in_168_169
    def test_verified_only_missing_scheme(self):
        self.log.write_text(json.dumps(dict(self.record, purpose="reference", space="rect")))
        self.scheme.unlink()
        self.assertEqual(self.run_fit(verified_only=True)["n_etalons"], 0)

    @fixed_in_168_169
    def test_rollback_two_logs(self):
        from cps.tools import recolor_rollback as rb
        from cps import recolor_etalons as re
        primary = self.root / "copy/cps/data"
        secondary = self.root / "copy/data"
        primary.mkdir(parents=True)
        secondary.mkdir()
        logs = [d / self.log.name for d in (primary, secondary)]
        logs[0].write_text(json.dumps(dict(rid="r", mark_id="m0", scheme_id="s",
                                           purpose="revoked", ts=2)))
        logs[1].write_text(json.dumps(dict(self.record, ts=1)))
        self.assertEqual(re.load_state(logs).records, [])
        rb.rollback(primary, apply=True)
        # The old loader admits every record containing rows and palette.
        active = [r for r in re.read_jsonl(logs) if r.get("rows") and r.get("palette")]
        self.assertEqual(len(active), 0)

    def test_backup_inventory_and_rollback_roundtrip(self):
        from cps import backup
        from cps.tools import recolor_rollback as rb
        import shutil
        reviews = self.root / "recolor_reviews.jsonl"
        reviews.write_text('{"event":"review","id":"sample"}\n')
        self.rug["marks"][0]["recolor"] = dict(self.paint, purpose="style", base=self.paint)
        self.rug["marks"][1]["recolor"] = dict(self.paint, purpose="reference")
        self.card.write_text(json.dumps(self.rug))
        self.log.write_text("".join(json.dumps(dict(self.record, mark_id="m1", purpose=p, ts=i)) + "\n"
                                    for i, p in enumerate(("reference", "revoked"), 1)))
        files = [self.card, self.log, reviews]
        before = [p.read_bytes() for p in files]
        mirror = self.root / "mirror"
        for item in backup.ITEMS:
            backup._mirror(self.root / item, mirror / item)
        self.assertTrue((mirror / "rugs/r.json").exists())
        # Public mirror must not contain private review journals.
        self.assertFalse(any((mirror / p.name).exists() for p in files[1:]))
        rb.rollback(self.root)
        self.assertEqual([p.read_bytes() for p in files], before)
        saved = Path(rb.rollback(self.root, apply=True)["backup"])
        marks = json.loads(self.card.read_text())["marks"]
        self.assertEqual(marks[0]["recolor"], self.paint)
        self.assertNotIn("recolor", marks[1])
        self.assertEqual(self.log.read_bytes(), b"")
        for path in files[:2]:
            shutil.copy2(saved / path.relative_to(self.root), path)
        self.assertEqual([p.read_bytes() for p in files], before)


class Controls(unittest.TestCase):
    def test_broken_line_hidden_by_median(self):
        pal = ["#ffffff", "#000000"]
        line = ["000010000"] * 9
        broken = line.copy()
        broken[4] = "000000000"
        mean, median = cal.scheme_de00(line, pal, broken, pal)
        self.assertGreater(mean, 1)
        self.assertLess(mean, 1.3)
        self.assertEqual(median, 0)

    def test_field_autocorrelation_alias(self):
        import numpy as np
        from cps.field_lattice import autocorrelation_2d
        tile = np.random.default_rng(164).normal(size=(15, 12, 1))
        field = np.tile(tile, (8, 8, 1))
        corr = autocorrelation_2d(field)
        for dx, dy in ((12, 0), (24, 0), (0, 15), (0, 30)):
            self.assertAlmostEqual(float(corr[120 + dy, 96 + dx]), 1, places=5)
        self.assertLess(abs(float(corr[120, 102])), .1)
        self.assertFalse(autocorrelation_2d(np.ones_like(field)).any())

    @defect
    def test_two_cell_border(self):
        from cps.rug_assembler import assemble_rug
        tile = dict(rows=["01", "10"], palette=["#ffffff", "#000000"])
        try:
            result = assemble_rug(16, 16, border_scheme=tile)
        except ValueError as exc:
            self.fail(str(exc))
        self.assertEqual([len(row) for row in result["rows"]], [16] * 16)

    def test_axes_and_rotation(self):
        mark = dict(status="confirmed", scheme="s", box=[0, 0, .6, .4], angle=90)
        info = knot_scale.compute_rug_px_per_knot(dict(marks=[mark]), 100, 100,
                                                 schemes_map={"s": (8, 20)})
        self.assertEqual((info["kx"], info["ky"]), (3, 5))
        box = knot_scale.expected_box_px((8, 20), info, angle=90)
        self.assertEqual((box["w_px"], box["h_px"]), (60, 40))


if __name__ == "__main__":
    unittest.main()
