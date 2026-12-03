"""Unit tests for Gold Pool traffic-light classifier (`T-036`)."""
from __future__ import annotations

import unittest

from cps.tools.build_gold_pool import build_gold_pool, classify_traffic_light


class TestGoldPool(unittest.TestCase):
    def test_traffic_light_rules(self) -> None:
        self.assertEqual(classify_traffic_light("CC0", "met", frame="whole")[1], "green")
        self.assertEqual(classify_traffic_light("CC BY-SA 4.0", "wikimedia", frame="whole")[1], "green")
        self.assertEqual(classify_traffic_light("", "book:kerimov_1983", frame="whole")[1], "yellow")
        self.assertEqual(classify_traffic_light("restricted", "Gans-Ruedin 1986", publishable_hint=False)[1], "red")
        self.assertEqual(classify_traffic_light("CC0", "wikimedia", frame="detail")[1], "red")
        self.assertEqual(classify_traffic_light("CC0", "wikimedia", frame="whole", min_dim=400)[1], "red")

    def test_build_gold_pool_produces_green_yellow_red(self) -> None:
        res = build_gold_pool(write=False)
        c = res["counts"]
        self.assertGreater(c["green"], 300)
        self.assertGreater(c["yellow"], 100)
        self.assertGreater(c["red"], 10)
        self.assertGreater(c["gold_eligible_green"], 300)


if __name__ == "__main__":
    unittest.main()
