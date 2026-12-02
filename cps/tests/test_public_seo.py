"""Unit tests for public Carpetpedia SEO (`sitemap.xml`, `robots.txt`, meta/OG/hreflang) (`T-012`)."""
from __future__ import annotations

import unittest
import xml.etree.ElementTree as ET

from cps.i18n import build_robots_txt, build_sitemap_xml, render_public_page


class TestPublicSEO(unittest.TestCase):
    def test_sitemap_xml_valid_and_includes_locales_and_showcase(self) -> None:
        xml_str = build_sitemap_xml()
        root = ET.fromstring(xml_str)
        ns = "{http://www.sitemaps.org/schemas/sitemap/0.9}"
        locs = [el.text for el in root.findall(f"{ns}url/{ns}loc")]
        self.assertIn("https://carpets.wiki/", locs)
        self.assertIn("https://carpets.wiki/en/", locs)
        self.assertIn("https://carpets.wiki/ru/", locs)
        # 3 base + 30 showcase * 3 locales = 93 URLs
        self.assertGreaterEqual(len(locs), 93)

    def test_robots_txt_allows_crawling_and_points_to_sitemap(self) -> None:
        txt = build_robots_txt()
        self.assertIn("Allow: /", txt)
        self.assertIn("Sitemap: https://carpets.wiki/sitemap.xml", txt)

    def test_public_html_has_seo_meta_and_og(self) -> None:
        for lang in ("az", "en", "ru"):
            html = render_public_page(lang)
            self.assertIn('<meta name="description"', html)
            self.assertIn('property="og:title"', html)
            self.assertIn('rel="canonical"', html)
            self.assertIn('hreflang="x-default"', html)


if __name__ == "__main__":
    unittest.main()
