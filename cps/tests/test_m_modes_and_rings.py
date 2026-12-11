"""Unit tests for `/m` Mechanics/Expertise split, priorities, and SVG retrain donuts (`T-018`)."""
from __future__ import annotations

import re
import unittest
from pathlib import Path

from playwright.sync_api import sync_playwright

REPO_ROOT = Path(__file__).resolve().parents[2]
M_HTML_PATH = REPO_ROOT / "cps" / "m.html"


class TestMobileModesAndRings(unittest.TestCase):
    def test_m_html_structure_modes_and_svg_donuts(self) -> None:
        html = M_HTML_PATH.read_text(encoding="utf-8")
        self.assertIn('id="modes"', html)
        self.assertIn(">Механика<", html)   # v12.94: без эмодзи (Figma 27:875)
        self.assertIn(">Экспертиза<", html)
        self.assertNotIn("💀 Архив", html)
        self.assertIn("кучи ⭐", html)
        self.assertNotIn("💀 край", html)
        self.assertIn("rt-donut", html)

        # Verify all inline <script> blocks in m.html parse cleanly in Chromium & render donuts/chips
        scripts = re.findall(r"<script>(.*?)</script>", html, re.S)
        self.assertGreaterEqual(len(scripts), 1)
        main_js = scripts[-1]

        with sync_playwright() as p:
            browser = p.chromium.launch()
            page = browser.new_page()
            errors: list[str] = []
            page.on("pageerror", lambda e: errors.append(str(e)))
            # Load m.html with mocked /api/micro/next
            page.route(
                "http://localhost:9999/m*",
                lambda route: route.fulfill(status=200, content_type="text/html; charset=utf-8", body=html),
            )
            page.route(
                "http://localhost:9999/i18n.js",
                lambda route: route.fulfill(status=200, content_type="application/javascript", body=""),
            )
            page.route(
                "**/api/micro/next*",
                lambda route: route.fulfill(
                    status=200,
                    content_type="application/json",
                    body='{"tasks":[],"me":{"today":5,"acc":98},"left":{"frame":12,"quad":4,"tw":0,"ecl":3,"edge":1},"ans":{"frame":2},"retrain":[{"k":"frame","name":"Кадр","new":18,"need":50,"since":"v12.70","ready":false},{"k":"quad","name":"Углы","new":50,"need":50,"since":"v12.70","ready":true}]}',
                ),
            )
            page.goto("http://localhost:9999/m?k=frame")
            page.wait_for_selector("#chips button", timeout=5000)
            page.wait_for_selector("#rt .rt-donut", timeout=5000)

            res = page.evaluate(
                """() => ({
                    modes: [...document.querySelectorAll('#modes button')].map(b => b.textContent),
                    chips: [...document.querySelectorAll('#chips button')].map(b => ({k: b.dataset.k, cls: b.className, txt: b.textContent})),
                    donuts: document.querySelectorAll('#rt .rt-donut').length,
                    bars: document.querySelectorAll('#rt .bar i').length
                })"""
            )
            browser.close()

        self.assertEqual(errors, [], f"JS errors in m.html: {errors}")
        self.assertEqual(len(res["modes"]), 2)
        self.assertEqual(res["donuts"], 2)
        self.assertEqual(res["bars"], 2)
        # Active queues (frame=12, quad=4) must sort before empty queues (tw=0)
        chip_keys = [c["k"] for c in res["chips"]]
        self.assertLess(chip_keys.index("frame"), chip_keys.index("tw"))


if __name__ == "__main__":
    unittest.main()
