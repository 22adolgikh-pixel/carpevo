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
        # Only editor-published, non-rights-blocked entities are listed (T-013):
        # no 404s and no unreviewed content in the sitemap.
        import json
        from pathlib import Path
        bundle = json.loads(
            (Path(__file__).resolve().parents[2] / "data" / "showcase_30.json").read_text(encoding="utf-8")
        )
        published = {c["slug"] for c in bundle["carpets"] if c["status"] == "published"}
        blocked = set(bundle.get("publication_blocked", {}).get("motifs", []))
        for loc in locs:
            if loc.endswith("/"):
                continue  # list pages (/xalca/, /en/naxis/ ...) are always listed
            slug = loc.rsplit("/", 1)[-1]
            if "/xalca/" in loc:
                self.assertIn(slug, published)
            if "/naxis/" in loc:
                self.assertNotIn(f"motif:{slug}", blocked)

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
