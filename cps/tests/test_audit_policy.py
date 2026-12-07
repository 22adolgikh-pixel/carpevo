"""T-035: политика автоприёма (cps/audit_policy.py) на реальных моделях проекта."""
import json, os, sys, unittest

HERE = os.path.dirname(os.path.abspath(__file__))
CPS = os.path.dirname(HERE)
sys.path.insert(0, CPS)
import audit_policy as AP


def _items(name):
    return json.load(open(os.path.join(CPS, "models", name), encoding="utf-8"))["items"]


BAD_AF = ["azr_antique_ganja_rug35_gendje", "azr_XVIIIc_azerbaijan_embroidery_medallion_safavid_garden_motif", "azr_early_shirvan_rug22",
          "azr_azerbaijan_silk_embroidery_textile_18th_century_victoria_alb", "azr_early_shirvan_rug7a_shield_palmette_carpet", "azr_antique_kazak_prayer_rug14"]


class TestAqSafe(unittest.TestCase):
    def test_threshold_and_garbage(self):
        self.assertTrue(AP.aq_safe({"s": 0.002}))
        self.assertFalse(AP.aq_safe({"s": 0.00201}))
        for bad in (None, {}, {"s": None}, {"s": "x"}): self.assertFalse(AP.aq_safe(bad))

    def test_only_a_small_part_of_384_is_safe(self):
        it = _items("auto_quad_tier_a.json")
        safe = [k for k, v in it.items() if AP.aq_safe(v)]
        self.assertEqual(len(it), 384)
        self.assertTrue(5 <= len(safe) <= 40, len(safe))      # калибровка: ~15 ковров


class TestAfPriority(unittest.TestCase):
    def test_four_of_six_known_errors_land_in_top_group(self):
        it = _items("auto_field_consensus.json")
        top = {k for k, v in it.items() if AP.af_priority(k, v) >= 3}
        self.assertEqual(sum(1 for b in BAD_AF if b in top), 4)
        self.assertLess(len(top) / len(it), 0.2)

    def test_features(self):
        self.assertEqual(AP.af_priority("x_rug", {"t": "tier_s", "b": [0.2, 0.2, 0.8, 0.8]}), 0)
        self.assertEqual(AP.af_priority("x_embroidery", {"t": "tier_a", "b": [0.02, 0.2, 0.8, 0.8]}), 3 + 1 + 2 + 2)
        self.assertEqual(AP.af_priority("x_rug", None), 0)


class TestAfDeviation(unittest.TestCase):
    F = {"w": 1000, "h": 2000, "curves": {"left": [100] * 5, "right": [100] * 5, "top": [200] * 5, "bot": [200] * 5}}

    def test_zero_when_equal(self):
        d = AP.af_deviation(self.F, {"b": [0.1, 0.1, 0.9, 0.9]})
        self.assertEqual(d["max_abs"], 0.0)

    def test_machine_larger_is_positive(self):
        d = AP.af_deviation(self.F, {"b": [0.05, 0.1, 0.9, 0.9]})        # левый край машины на 5 % ширины левее человека
        self.assertEqual(d["left"], 5.0)                                  # меньшая сторона = 1000
        d = AP.af_deviation(self.F, {"b": [0.1, 0.1, 0.95, 0.9]})        # правый край машины правее
        self.assertEqual(d["right"], 5.0)

    def test_none_when_not_comparable(self):
        for F, it in ((None, {"b": [0, 0, 1, 1]}), ({"w": 1, "h": 1}, {"b": [0, 0, 1, 1]}), (self.F, {"b": [0, 0, 1]})):
            self.assertIsNone(AP.af_deviation(F, it))


class TestFringeGuard(unittest.TestCase):
    def test_symmetric_borders_pass_aq_safe(self):
        # top=0.12, bot=0.11 -> tb_asym ~ 8.7% < 20%
        fa = AP.fringe_asymmetry([0.15, 0.12, 0.85, 0.89])
        self.assertIsNotNone(fa)
        self.assertFalse(fa["fringe_suspect"])
        self.assertTrue(AP.aq_safe({"s": 0.001}, field_box=[0.15, 0.12, 0.85, 0.89]))

    def test_asymmetric_fringe_blocks_aq_safe_even_with_low_smax(self):
        # top=0.035, bot=0.160 (like azr_kuba_shield27) -> tb_asym ~ 128% >= 20%
        fa = AP.fringe_asymmetry([0.14, 0.035, 0.86, 0.84])
        self.assertIsNotNone(fa)
        self.assertTrue(fa["fringe_suspect"])
        self.assertEqual(fa["kind"], "truncated_end")
        self.assertFalse(AP.aq_safe({"s": 0.0005}, field_box=[0.14, 0.035, 0.86, 0.84]))


class TestWiredIntoRugs(unittest.TestCase):
    def test_rugs_uses_policy(self):
        with open(os.path.join(CPS, "rugs.py"), encoding="utf-8") as fh:
            src = fh.read()
        self.assertIn("import audit_policy as AP", src)
        self.assertIn("AP.af_priority(", src)


if __name__ == "__main__":
    unittest.main()
