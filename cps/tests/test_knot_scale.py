"""T-038: оценка плотности узлов без данных в паспорте (`cps/knot_scale.py`, `cps/tools/build_knot_density.py`)."""
from __future__ import annotations

import unittest

from cps import knot_scale as ks
from cps.tools import build_knot_density as bkd


class TestPassportParse(unittest.TestCase):
    def test_density_forms(self) -> None:
        self.assertEqual(ks.passport_density({"technique": "ворсовый, 40×45 узлов на 10 см"})[:2], (40.0, 45.0))
        self.assertEqual(ks.passport_density({"notes": "ilmə sıxlığı 35x35"})[:2], (35.0, 35.0))
        w, l, _ = ks.passport_density({"cat": {"text": "Плотность 160 000 узлов на м²."}})
        self.assertAlmostEqual(w, 40.0, delta=0.1)
        w, _, _ = ks.passport_density({"notes": "approx. 100 kpsi"})
        self.assertAlmostEqual(w, 39.4, delta=0.2)
        w, _, _ = ks.passport_density({"notes": "1600 knots/dm²"})
        self.assertAlmostEqual(w, 40.0, delta=0.1)

    def test_size_is_not_density(self) -> None:
        self.assertIsNone(ks.passport_density({"notes": "размер 120×190 см, узел симметричный"}))
        self.assertIsNone(ks.passport_density({"technique": "", "notes": ""}))

    def test_size_forms(self) -> None:
        self.assertEqual(ks.passport_size_cm({"size": "190×120 см"}), (120.0, 190.0))
        self.assertEqual(ks.passport_size_cm({"size": "1,2 x 1,9 m"}), (120.0, 190.0))
        self.assertEqual(ks.passport_size_cm({"cat": {"text": "Size 4'6\" x 6'2\""}}), (137, 188))
        self.assertIsNone(ks.passport_size_cm({}))


class TestTable(unittest.TestCase):
    def setUp(self) -> None:
        self.T, self.ev = bkd.build()

    def test_evidence_and_schools(self) -> None:
        P = self.T["pile"]
        self.assertGreater(P["all"]["n"], 200)
        # Газах грубее Губа-Ширвана — известная разница школ (Керимов, Мурадов)
        self.assertLess(P["group"]["ganja-gazakh"]["w"][1], P["group"]["guba-shirvan"]["w"][1])
        # безворсовые в ворсовую статистику не попадают
        self.assertTrue(any(e["kind"] == "flat" and e["w"] >= 60 for e in self.ev))
        self.assertGreater(self.T["flat"]["all"]["w"][1], P["all"]["w"][1])

    def test_kerimov_text(self) -> None:
        t = "Размер от 110×220 см до 130×200 см; плотность от 40×40 до 50×50 узлов на дециметр (160 000–250 000 узлов на м²); ворс 4,7 мм."
        self.assertEqual(bkd.density_pairs(t), [(40, 40), (50, 50)])
        self.assertEqual(bkd.size_pairs(t), [(110, 220), (130, 200)])
        self.assertEqual(bkd.density_pairs("узлов (55 рядов на дециметр по длине и 35 по ширине)."), [(35, 55)])
        self.assertEqual(bkd.density_pairs("Плотность 60–360 тыс. узлов на м², очень редко 400 тыс."), [(24.5, 24.5), (60.0, 60.0)])


class TestEstimate(unittest.TestCase):
    def setUp(self) -> None:
        self.T, _ = bkd.build()

    def test_fallback_levels(self) -> None:
        self.assertEqual(ks.density_estimate({"technique": "40×40 узлов на 10 см"}, self.T)["level"], 1)
        self.assertEqual(ks.density_estimate({"composition": "zeyve"}, self.T)["level"], 2)
        self.assertEqual(ks.density_estimate({"school": "gazakh"}, self.T)["level"], 3)
        self.assertEqual(ks.density_estimate({}, self.T)["level"], 4)
        g = ks.density_estimate({"school": "gazakh"}, self.T)["w"]; q = ks.density_estimate({"school": "guba"}, self.T)["w"]
        self.assertLess(g, q)

    def test_school_from_composition(self) -> None:
        e = ks.density_estimate({"composition": "no-such-type-xyz", "school": ""}, self.T)
        self.assertEqual(e["level"], 4)
        e = ks.density_estimate({"composition": "zeyve"}, self.T)
        self.assertTrue(30 <= e["w"] <= 55, e)

    def test_flatweave_separate(self) -> None:
        e = ks.density_estimate({"technique": "безворсовый: зили", "school": "karabakh"}, self.T)
        self.assertTrue(e["flat"]); self.assertIn("безворсовый", e["how"])

    def test_selection_from_density(self) -> None:
        r = {"composition": "zeyve", "size": "120×180 см"}
        e = ks.selection_knots(r, [0.4, 0.4, 0.2, 0.2], W=800, H=1200, T=self.T)
        # 24 × 36 см при ~40–50 узлах на 10 см
        self.assertTrue(80 <= e["w"] <= 140, e); self.assertTrue(120 <= e["h"] <= 220, e)
        self.assertLess(e["w_rng"][0], e["w"]); self.assertGreater(e["w_rng"][1], e["w"])
        self.assertEqual(e["level"], 2)

    def test_selection_landscape_photo(self) -> None:
        r = {"school": "gazakh", "size": "150×220 см"}
        up = ks.selection_knots(r, [0, 0, 1, 0.1], W=1000, H=1467, T=self.T)     # полоса поперёк ковра
        side = ks.selection_knots(r, [0, 0, 0.1, 1], W=1467, H=1000, T=self.T)  # та же полоса, ковёр лёжа
        self.assertAlmostEqual(up["w"], side["h"], delta=1.0)

    def test_measured_scale_wins(self) -> None:
        e = ks.selection_knots({"school": "gazakh"}, [0, 0, 0.1, 0.1], W=1000, H=1500, px_per_knot=(5.0, 4.0), T=self.T)
        self.assertEqual(e["level"], 0); self.assertAlmostEqual(e["w"], 20.0); self.assertAlmostEqual(e["h"], 37.5)
        e = ks.selection_knots({"knots": 200}, [0, 0, 0.5, 0.1], W=1000, H=1500, T=self.T)
        self.assertEqual(e["level"], 0); self.assertAlmostEqual(e["w"], 100.0)

    def test_size_factor(self) -> None:
        est = {"w": 40, "h": 40, "level": 1}
        self.assertGreater(ks.size_factor(est, (42, 38)), ks.size_factor(est, (75, 75)))
        self.assertEqual(ks.size_factor(est, (100, 100)), 1.0)
        self.assertLess(ks.size_factor(est, (200, 200)), 1.0)
        self.assertEqual(ks.size_factor(est, (20, 80)), ks.size_factor(est, (80, 20)))     # поворот
        weak = dict(est, level=4)
        self.assertLess(abs(ks.size_factor(weak, (200, 200)) - 1), abs(ks.size_factor(est, (200, 200)) - 1))


class TestScaleStatusAndReport(unittest.TestCase):
    def test_scale_status(self) -> None:
        self.assertEqual(ks.scale_status({"marks": [{"scheme": "t04_f01", "status": "proposed"}]})["lvl"], 0)
        self.assertEqual(ks.scale_status({"marks": [{"scheme": "t04_f01", "status": "rejected"}], "size": "120×180 см"})["lvl"], 1)
        self.assertEqual(ks.scale_status({"knots": 210})["lvl"], 0)
        self.assertEqual(ks.scale_status({"composition": "zeyve", "school": "guba"})["lvl"], 2)

    def test_pool_report(self) -> None:
        T, _ = bkd.build()
        rugs = [{"id": "a", "marks": [{"scheme": "x"}], "w": 900, "h": 1400},
                {"id": "b", "size": "130×200 см", "school": "gazakh", "w": 900, "h": 1400},
                {"id": "c", "composition": "chelebi", "w": 900, "h": 1400}]
        rep = ks.pool_report(rugs, T)
        self.assertEqual(rep["counts"], {**rep["counts"], "rugs": 3, "measured": 1, "size_only": 1, "need_element": 1})
        self.assertEqual(rep["rows"][0]["id"], "c")
        self.assertIn("Нужен элемент", ks.report_md(rep))

    def test_png_wh_and_quad(self) -> None:
        import os, struct, tempfile, zlib
        p = os.path.join(tempfile.mkdtemp(), "s.png")
        ihdr = struct.pack(">IIBBBBB", 37, 52, 8, 2, 0, 0, 0)
        with open(p, "wb") as f:
            f.write(b"\x89PNG\r\n\x1a\n" + struct.pack(">I", 13) + b"IHDR" + ihdr + struct.pack(">I", zlib.crc32(b"IHDR" + ihdr)))
        self.assertEqual(ks.png_wh(p), (37, 52))
        self.assertEqual(ks.quad_box([[0.1, 0.2], [0.9, 0.2], [0.9, 0.8], [0.1, 0.8]]), [0.1, 0.2, 0.8, 0.6000000000000001])


if __name__ == "__main__":
    unittest.main()
