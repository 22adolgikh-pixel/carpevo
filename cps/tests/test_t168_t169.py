"""T-168: координаты и строгий отбор. T-169: приватная копия, восстановление, откат с двумя журналами."""
from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from PIL import Image

CPS_DIR = Path(__file__).resolve().parents[1]
for p in (str(CPS_DIR), str(CPS_DIR / "tools")):
    if p not in sys.path:
        sys.path.insert(0, p)

import calibrate_schemefit as CS  # noqa: E402
import recolor_backup as BK  # noqa: E402
import recolor_etalons as RE  # noqa: E402
import recolor_rollback as RB  # noqa: E402

PAINT = {"rows": ["01", "10"], "palette": ["#ffffff", "#000000"]}


def jsonl(*recs):
    return "".join(json.dumps(r) + "\n" for r in recs)


class Tmp(unittest.TestCase):
    def setUp(self):
        td = tempfile.TemporaryDirectory()
        self.addCleanup(td.cleanup)
        self.root = Path(td.name).resolve()


class Coordinates(Tmp):
    def setUp(self):
        super().setUp()
        self.raw, self.rect = self.root / "rug_img", self.root / "rug_rect"
        for d, size, colour in ((self.raw, (80, 40), "red"), (self.rect, (40, 80), "blue")):
            d.mkdir()
            Image.new("RGB", size, colour).save(d / "r.png")

    def crop(self, space, **kw):
        rec = {"rid": "r", "box": [0.25, 0.25, 0.5, 0.5], "space": space}
        return CS._resolve_crop_and_carpet(rec, self.raw, self.rect, **kw)[0]

    def test_each_space_reads_only_its_image(self):
        self.assertEqual(self.crop("raw").shape, (20, 40, 3))
        self.assertEqual(self.crop("rect").shape, (40, 20, 3))
        self.assertEqual(self.crop(None).shape, (40, 20, 3))  # старые записи — как раньше

    def test_missing_image_is_not_replaced(self):
        (self.raw / "r.png").unlink()
        self.assertIsNone(self.crop("raw"))
        self.assertIsNone(self.crop("raw", raw_resolver=lambda _: None))
        (self.rect / "r.png").rename(self.raw / "r.png")
        self.assertIsNone(self.crop("rect"))
        self.assertIsNone(self.crop("rect", rect_resolver=lambda _: None))

    def test_missing_source_scheme_is_skipped_with_reason(self):
        rec = dict(PAINT, rid="r", scheme_id="none", box=[0, 0, 1, 1])
        reasons = {}
        self.assertIsNone(CS._prepare_sample(rec, self.root, self.raw, self.rect, {}, skip_reasons=reasons))
        self.assertEqual(reasons, {"no_scheme": 1})


class Recovery(Tmp):
    """Раскладка репозитория: cps/data + data (второй журнал) + cps/models."""

    def setUp(self):
        super().setUp()
        self.data, self.second = self.root / "repo" / "cps" / "data", self.root / "repo" / "data"
        for d in (self.data / "rugs", self.data / "rug_img", self.data / "work", self.second,
                  self.data.parent / "models"):
            d.mkdir(parents=True)
        self.log, self.log2 = self.data / BK.LOG, self.second / BK.LOG
        rec = dict(PAINT, rid="r", scheme_id="s", box=[0, 0, 1, 1])
        self.log.write_text(jsonl(dict(rec, mark_id="m0", purpose="revoked", ts=2)))
        self.log2.write_text(jsonl(dict(rec, mark_id="m0", ts=1), dict(rec, mark_id="m1", ts=1)))
        (self.data / "recolor_reviews.jsonl").write_text(jsonl({"event": "review", "id": "rv", "rid": "r"}))
        marks = [{"id": f"m{i}", "scheme": "s", "box": [0, 0, 1, 1], "recolor": dict(PAINT)} for i in range(2)]
        marks.append({"id": "m2", "scheme": "s", "recolor": dict(PAINT, purpose="style")})
        self.card = self.data / "rugs" / "r.json"
        self.card.write_text(json.dumps({"id": "r", "marks": marks}))
        Image.new("RGB", (8, 8), "red").save(self.data / "rug_img" / "r.jpg")
        (self.data / "work" / "s.json").write_text("{}")
        (self.data.parent / "models" / "schemefit_calib_v1.json").write_text("{}")
        self.files = [self.card, self.log, self.log2]
        self.before = [p.read_bytes() for p in self.files]
        self.backup = self.root / "backup"

    def old_sample(self):
        """Правило старого загрузчика: оба журнала и mark.recolor, всё с rows и palette."""
        keys = {r["mark_id"] for r in RE.read_jsonl([self.log, self.log2]) if r.get("rows") and r.get("palette")}
        card = json.loads(self.card.read_text())
        return keys | {m["id"] for m in card["marks"] if (m.get("recolor") or {}).get("rows")}

    def test_two_logs_and_private_backup(self):
        rep = RB.rollback(self.data, apply=True, backup_dir=self.backup)
        self.assertEqual(self.old_sample(), {"m1"})
        for rel in ("rugs/r.json", BK.LOG, "_repo_data/" + BK.LOG, "recolor_reviews.jsonl",
                    "rug_img/r.jpg", "work/s.json", "_models/schemefit_calib_v1.json"):
            self.assertTrue((Path(rep["backup"]) / rel).is_file(), rel)
        self.assertEqual((self.backup / "rugs" / "r.json").read_bytes(), self.before[0])
        again = RB.rollback(self.data, apply=True)
        self.assertEqual((again["files"], again["backup"]), (0, None))

    def test_interrupted_apply_resumes_from_saved_plan(self):
        real, n = RB._write, []

        def failing(path, text):
            if path in (self.card, self.log, self.log2):
                n.append(path)
                if len(n) == 2:
                    raise KeyboardInterrupt
            real(path, text)

        with patch.object(RB, "_write", failing):
            with self.assertRaises(KeyboardInterrupt):
                RB.rollback(self.data, apply=True, backup_dir=self.backup)
        self.assertTrue((self.data / RB.PENDING).exists())
        self.assertTrue(RB.rollback(self.data)["pending"])
        self.assertTrue(RB.rollback(self.data, apply=True)["resumed"])
        self.assertEqual(self.old_sample(), {"m1"})
        self.assertFalse((self.data / RB.PENDING).exists())

    def test_restore_into_empty_directory(self):
        BK.snapshot(self.data, self.backup)
        RB.rollback(self.data, apply=True, backup_dir=self.root / "other")
        target = self.root / "restored"
        BK.restore(self.backup, target)
        got = [target / p.relative_to(self.root / "repo") for p in self.files]
        self.assertEqual([p.read_bytes() for p in got], self.before)
        self.assertEqual(RE.load_state(RE.log_paths(target / "cps" / "data" / BK.LOG)).revoked, {("r", "m0")})
        with self.assertRaises(ValueError):
            BK.restore(self.backup, target)  # не в пустую папку

    def test_t177_interrupt_repeat_and_unrelated_part(self):
        out = self.root / "out"
        (out / "copy.part").mkdir(parents=True)
        (out / "copy.part" / "keep.txt").write_text("x")
        (out / "root.part").mkdir()
        (out / "root.part" / "keep.txt").write_text("x")
        real = BK.shutil.copy2
        for dest, run in ((out / "copy", lambda: BK.snapshot(self.data, out / "copy")),
                          (out / "root", lambda: BK.restore(out / "copy", out / "root"))):
            calls = []

            def dies_on_second(src, dst):
                calls.append(src)
                if len(calls) == 2:
                    raise KeyboardInterrupt
                return real(src, dst)

            with patch.object(BK.shutil, "copy2", dies_on_second):
                with self.assertRaises(KeyboardInterrupt):
                    run()
            self.assertFalse(dest.exists())
            self.assertEqual(list(out.glob(".*.part-*")), [])
            run()
            with self.assertRaises(ValueError):
                run()
        for name in ("copy.part", "root.part"):
            self.assertEqual((out / name / "keep.txt").read_text(), "x")

    def test_t177_reconstruction_projects_are_in_private_backup(self):
        (self.data / "recon").mkdir()
        (self.data / "rug_rect").mkdir()
        project = {"v": 1, "rid": "q", "rev": 3, "history": [{"rect": {}, "frame": {}, "scale": {}}]}
        (self.data / "recon" / "q.json").write_text(json.dumps(project))
        (self.data / "rugs" / "q.json").write_text(json.dumps({"id": "q", "marks": []}))  # раскрасок нет
        for rel in ("rug_img/q.jpg", "rug_rect/q.jpg", "rug_rect/q.q.json"):
            (self.data / rel).write_bytes(b"x")
        BK.snapshot(self.data, self.backup)
        BK.restore(self.backup, self.root / "restored")
        got = self.root / "restored" / "cps" / "data"
        for rel in ("recon/q.json", "rugs/q.json", "rug_img/q.jpg", "rug_rect/q.jpg", "rug_rect/q.q.json"):
            self.assertEqual((got / rel).read_bytes(), (self.data / rel).read_bytes(), rel)

    def test_damaged_or_public_backup_is_refused(self):
        BK.snapshot(self.data, self.backup)
        (self.backup / "rugs" / "r.json").write_text("{}")
        with self.assertRaises(RuntimeError):
            BK.restore(self.backup, self.root / "restored")
        (self.root / "public" / ".git").mkdir(parents=True)
        with self.assertRaises(ValueError):
            BK.snapshot(self.data, self.root / "public" / "copy")

    def test_reference_old_code_would_misread_needs_consent(self):
        (self.data / "rug_rect").mkdir()
        Image.new("RGB", (8, 8), "blue").save(self.data / "rug_rect" / "r.jpg")
        rec = dict(PAINT, rid="r", mark_id="m1", scheme_id="s", box=[0, 0, 1, 1], purpose="reference",
                   space="raw", ts=5)
        self.log.write_text(self.log.read_text() + jsonl(rec))
        before = [p.read_bytes() for p in self.files]
        self.assertEqual([e["why"] for e in RB.rollback(self.data)["excluded"]], ["raw_box_would_use_rect"])
        with self.assertRaises(RuntimeError):
            RB.rollback(self.data, apply=True, backup_dir=self.backup)
        self.assertEqual([p.read_bytes() for p in self.files], before)
        RB.rollback(self.data, apply=True, backup_dir=self.backup, allow_excluded=True)
        self.assertEqual(self.old_sample(), set())


if __name__ == "__main__":
    unittest.main()
