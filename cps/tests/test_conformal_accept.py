"""T-105: Learn-Then-Test порог держит ошибку и честно выключается, когда данных мало."""
import random
import unittest

from cps import conformal_accept as ca


class TestLTT(unittest.TestCase):
    def test_binom_cdf(self):
        self.assertAlmostEqual(ca.binom_cdf(0, 10, 0.5), 0.5 ** 10)
        self.assertAlmostEqual(ca.binom_cdf(10, 10, 0.3), 1.0)

    def test_cp_upper(self):
        self.assertAlmostEqual(ca.cp_upper(0, 149), 1 - 0.05 ** (1 / 149), places=3)

    def test_threshold_controls_error(self):
        rng = random.Random(0)
        # чем выше балл, тем реже ошибка; выше 0.9 ошибок ~0.5 %
        def sample(n):
            out = []
            for _ in range(n):
                s = rng.random()
                p_err = 0.005 if s > 0.9 else 0.4 * (1 - s)
                out.append((s, int(rng.random() > p_err)))
            return out
        viol = found = 0
        for _ in range(20):
            cal, test = sample(10000), sample(10000)
            thr = ca.ltt_threshold([s for s, _ in cal], [o for _, o in cal], alpha=0.02, delta=0.05)
            if thr is None:  # процедура консервативна: иногда лучше выключить, чем рискнуть
                continue
            found += 1
            acc = [o for s, o in test if s >= thr["threshold"]]
            if acc and 1 - sum(acc) / len(acc) > 0.02:
                viol += 1
        self.assertGreaterEqual(found, 15)
        self.assertLessEqual(viol, 2)  # δ = 5 % плюс запас на шум теста

    def test_small_or_bad_queue_disabled(self):
        self.assertIsNone(ca.ltt_threshold([0.9] * 50, [1] * 50))  # мало данных
        self.assertIsNone(ca.ltt_threshold([i / 500 for i in range(500)], [i % 2 for i in range(500)]))  # 50 % ошибок

    def test_accept(self):
        m = {"queues": {"repeats": {"threshold": 0.9}, "sym": {"threshold": None}}}
        self.assertTrue(ca.accept(m, "repeats", 0.95))
        self.assertFalse(ca.accept(m, "repeats", 0.5))
        self.assertFalse(ca.accept(m, "sym", 0.99))

    def test_registry_includes_conformal(self):
        from cps import latif_registry as lr
        st = lr.get_latif_status()
        self.assertIn("conformal_accept", st)
        self.assertEqual(st["conformal_accept"].get("alpha"), 0.02)
        self.assertIn("repeats", st["conformal_accept"].get("queues", {}))


if __name__ == "__main__":
    unittest.main()
