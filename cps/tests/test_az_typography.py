"""Unit tests for Azerbaijani-Latin typography (`T-004`)."""
from __future__ import annotations

import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]


class TestAzTypography(unittest.TestCase):
    def test_shared_font_css_defines_noto_stack(self) -> None:
        css = (REPO_ROOT / "cps" / "fonts_az.css").read_text(encoding="utf-8")
        self.assertIn("--font-sans", css)
        self.assertIn("--font-serif", css)
        self.assertIn("Noto Sans", css)
        self.assertIn("Noto Serif", css)

    def test_html_templates_use_noto_az_stack(self) -> None:
        for rel in ("cps/index.html", "site/template.html"):
            html = (REPO_ROOT / rel).read_text(encoding="utf-8")
            self.assertIn("Noto+Sans", html, f"{rel} must load Noto Sans")
            self.assertIn("Noto+Serif", html, f"{rel} must load Noto Serif")
            self.assertIn("var(--font-sans)", html, f"{rel} must use --font-sans")
            self.assertIn("var(--font-serif)", html, f"{rel} must use --font-serif")
            self.assertNotIn("font-family:Georgia", html, f"{rel} must not use raw Georgia")
            self.assertNotIn("font-family: Georgia", html, f"{rel} must not use raw Georgia")

    def test_glyph_fixture_covers_all_az_chars_and_svg(self) -> None:
        html = (REPO_ROOT / "cps" / "tests" / "fixtures" / "az_glyphs_test.html").read_text(encoding="utf-8")
        for ch in "ƏəĞğİiIıÖöŞşÜüÇç":
            self.assertIn(ch, html)
        self.assertIn("<svg", html)
        self.assertIn("<canvas", html)


if __name__ == "__main__":
    unittest.main()
