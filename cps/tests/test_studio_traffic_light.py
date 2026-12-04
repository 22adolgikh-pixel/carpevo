"""Unit tests for Studio Gold Pool button & traffic-light filter (`T-037`)."""
from __future__ import annotations

import re
import unittest
from pathlib import Path

from playwright.sync_api import sync_playwright

REPO_ROOT = Path(__file__).resolve().parents[2]
INDEX_HTML = REPO_ROOT / "cps" / "index.html"


class TestStudioTrafficLight(unittest.TestCase):
    def test_studio_html_has_gold_btn_traffic_light_and_valid_js(self) -> None:
        html = INDEX_HTML.read_text(encoding="utf-8")
        self.assertIn('id="rgGoldBtn"', html)
        self.assertIn('class="rgtl-badge"', html)
        self.assertIn('data-traffic="', html)
        self.assertIn("data-grade=", html)

        scripts = re.findall(r"<script>(.*?)</script>", html, re.S)
        self.assertGreaterEqual(len(scripts), 1)

        with sync_playwright() as p:
            browser = p.chromium.launch()
            page = browser.new_page()
            errors: list[str] = []
            page.on("pageerror", lambda e: errors.append(str(e)))
            page.set_content("<html><body></body></html>")
            for sc in scripts:
                page.evaluate("(code) => { new Function(code); }", sc)
            browser.close()
        self.assertEqual(errors, [], f"JS syntax/runtime errors: {errors}")


if __name__ == "__main__":
    unittest.main()
