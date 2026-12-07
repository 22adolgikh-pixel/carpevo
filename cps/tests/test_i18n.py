"""Unit tests & CI linter for i18n framework (`T-006`)."""
from __future__ import annotations

import json
import unittest
from pathlib import Path

from cps.i18n import (
    DEFAULT_LANG,
    I18N_DIR,
    PUBLIC_TEMPLATE_PATH,
    SUPPORTED_LANGS,
    lint_public_template,
    load_i18n,
    render_public_page,
)

try:
    from fastapi.testclient import TestClient
    from cps.public_app import app as public_app
except ImportError:
    TestClient = None
    public_app = None

REPO_ROOT = Path(__file__).resolve().parents[2]


class TestI18nFramework(unittest.TestCase):
    def test_i18n_bundles_have_identical_keys_and_nonempty_values(self) -> None:
        bundles = {lang: load_i18n(lang) for lang in SUPPORTED_LANGS}
        base_keys = set(bundles[DEFAULT_LANG].keys())
        self.assertGreaterEqual(len(base_keys), 30)
        for lang, b in bundles.items():
            self.assertEqual(set(b.keys()), base_keys, f"Key mismatch in i18n/{lang}.json")
            for k, v in b.items():
                self.assertTrue(isinstance(v, str) and v.strip(), f"Empty value for {lang}:{k}")

    def test_public_template_has_zero_hardcoded_russian(self) -> None:
        issues = lint_public_template(PUBLIC_TEMPLATE_PATH)
        self.assertEqual(issues, [], f"Hardcoded Cyrillic found in public template: {issues}")

    def test_public_routes_serve_correct_html_lang(self) -> None:
        if TestClient is not None and public_app is not None:
            client = TestClient(public_app)
            for path, expected_lang in (("/", "az"), ("/en/", "en"), ("/ru/", "ru")):
                resp = client.get(path)
                self.assertEqual(resp.status_code, 200)
                html_text = resp.text
                self.assertIn(f'<html lang="{expected_lang}">', html_text)
                self.assertIn('hreflang="az"', html_text)
                self.assertIn('hreflang="en"', html_text)
                self.assertIn('hreflang="ru"', html_text)
            home = client.get("/").text
        else:
            for expected_lang in ("az", "en", "ru"):
                html_text = render_public_page(expected_lang)
                self.assertIn(f'<html lang="{expected_lang}">', html_text)
                self.assertIn('hreflang="az"', html_text)
                self.assertIn('hreflang="en"', html_text)
                self.assertIn('hreflang="ru"', html_text)
            home = render_public_page("az")

        # Default `/` must use Azerbaijani title & no Russian
        self.assertIn("carpets.wiki", home)
        self.assertNotIn("Карпетпедия", home)
        self.assertNotIn("Karpetpediya", home)
        self.assertNotIn("Carpetpedia", home)

    def test_studio_html_has_az_default_and_i18n_switcher(self) -> None:
        for rel in ("cps/index.html", "cps/m.html"):
            html = (REPO_ROOT / rel).read_text(encoding="utf-8")
            self.assertIn('<html lang="az">', html, f"{rel} must default to lang=az")
            self.assertIn('id="langSel"', html, f"{rel} must include langSel switcher")
            self.assertIn('src="/i18n.js"', html, f"{rel} must load /i18n.js")

    def test_i18n_js_in_chromium(self) -> None:
        from playwright.sync_api import sync_playwright

        js_code = (REPO_ROOT / "cps" / "i18n.js").read_text(encoding="utf-8")
        az_bundle = load_i18n("az")
        with sync_playwright() as p:
            browser = p.chromium.launch()
            page = browser.new_page()
            page.set_content('<html lang="ru"><body><span data-i18n="nav.patterns">Узоры</span></body></html>')
            page.add_script_tag(content=js_code)
            res = page.evaluate(
                """(bundle) => {
                    window.CPS_I18N.setBundle('az', bundle);
                    return {
                        lang: document.documentElement.lang,
                        text: document.querySelector('[data-i18n]').textContent,
                        t: window.CPS_I18N.t('action.export_svg')
                    };
                }""",
                az_bundle,
            )
            browser.close()
        self.assertEqual(res["lang"], "az")
        self.assertEqual(res["text"], "Naxışlar")
        self.assertEqual(res["t"], "SVG yüklə")


if __name__ == "__main__":
    unittest.main()
