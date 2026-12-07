"""Tests for public Carpetpedia entity pages (`T-010`)."""
from __future__ import annotations

import json
import re
import tempfile
import unittest
from html.parser import HTMLParser
from pathlib import Path

from cps import public_pages as pp

_CYR = re.compile(r"[Ѐ-ӿ]")


class _Head(HTMLParser):
    def __init__(self):
        super().__init__()
        self.links, self.metas, self.ld, self._in_ld, self.html_lang, self.h2 = [], [], [], False, None, 0

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        if tag == "html":
            self.html_lang = a.get("lang")
        if tag == "link":
            self.links.append(a)
        if tag == "meta":
            self.metas.append(a)
        if tag == "script" and a.get("type") == "application/ld+json":
            self._in_ld = True
        if tag == "h2":
            self.h2 += 1

    def handle_endtag(self, tag):
        if tag == "script":
            self._in_ld = False

    def handle_data(self, data):
        if self._in_ld:
            self.ld.append(json.loads(data))


def _parse(page: str) -> _Head:
    h = _Head()
    h.feed(page)
    return h


class TestPublicPages(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pages = dict(pp.all_pages())
        cls.data = pp.load_site_data()

    def test_all_entities_in_all_languages(self):
        for lang in ("az", "en", "ru"):
            for kind in pp.SECTIONS:
                self.assertIn(pp.path_for(kind, None, lang), self.pages)
                for slug in self.data[kind]:
                    self.assertIn(pp.path_for(kind, slug, lang), self.pages)
        self.assertTrue(self.data["carpet"] and self.data["motif"] and self.data["school"] and self.data["source"])

    def test_head_seo_and_size(self):
        for path, page in self.pages.items():
            self.assertLess(len(page.encode("utf-8")), 100_000, path)
            h = _parse(page)
            lang = "en" if path.startswith("/en/") else "ru" if path.startswith("/ru/") else "az"
            self.assertEqual(h.html_lang, lang, path)
            hreflangs = {l.get("hreflang") for l in h.links if l.get("rel") == "alternate"}
            self.assertEqual(hreflangs, {"az", "en", "ru", "x-default"}, path)
            canon = [l["href"] for l in h.links if l.get("rel") == "canonical"]
            self.assertEqual(canon, [pp.BASE_URL + path], path)
            props = {m.get("property") for m in h.metas}
            self.assertTrue({"og:title", "og:url", "og:type"} <= props, path)
            self.assertEqual(len(h.ld), 1, path)
            self.assertEqual(h.ld[0]["@context"], "https://schema.org")

    def test_entity_pages_separate_physical_and_attributions(self):
        for kind in ("carpet", "motif"):
            for slug in self.data[kind]:
                for lang in ("az", "en", "ru"):
                    page = self.pages[pp.path_for(kind, slug, lang)]
                    self.assertIn('id="h-phys"', page)
                    self.assertIn('id="h-attr"', page)
        ld = _parse(self.pages[pp.path_for("carpet", next(iter(self.data["carpet"])), "en")]).ld[0]
        self.assertEqual(ld["@type"], "VisualArtwork")
        ld = _parse(self.pages[pp.path_for("motif", next(iter(self.data["motif"])), "en")]).ld[0]
        self.assertEqual(ld["@type"], "DefinedTerm")

    def test_unreviewed_pages_are_noindex_with_note(self):
        for kind in ("carpet", "motif"):
            for slug, ent in self.data[kind].items():
                page = self.pages[pp.path_for(kind, slug, "az")]
                robots = [m["content"] for m in _parse(page).metas if m.get("name") == "robots"][0]
                if pp.is_indexable(kind, ent):
                    self.assertEqual(robots, "index,follow")
                else:
                    self.assertEqual(robots, "noindex,follow")
                    self.assertIn('class="review"', page)

    def test_no_cyrillic_ui_in_az_and_en_pages(self):
        # Russian entity names may legitimately appear (names block / ru alias); UI chrome must not.
        for path, page in self.pages.items():
            if path.startswith("/ru/"):
                continue
            body = page.split("<main", 1)[1]
            header = page.split("<main", 1)[0].split("<body>", 1)[1]
            self.assertIsNone(_CYR.search(header), path)
            if path.endswith("/") or "/xalca/" in path:
                self.assertIsNone(_CYR.search(body), path)

    def test_a11y_and_unique_titles(self):
        # T-012 prep: skip link + focus style on every page; <title> unique within a language for indexed+noindexed pages
        titles = {}
        for path, page in self.pages.items():
            self.assertIn('class="skip" href="#main"', page, path)
            self.assertIn('<main id="main">', page, path)
            self.assertIn("a:focus-visible", page, path)
            lang = path.split("/")[1] if path.split("/")[1] in ("en", "ru") else "az"
            ttl = page.split("<title>", 1)[1].split("</title>", 1)[0]
            titles.setdefault((lang, ttl), []).append(path)
        dup = {k: v for k, v in titles.items() if len(v) > 1}
        self.assertEqual(dup, {})

    def test_blocked_motifs_not_served(self):
        for mid in self.data["blocked"]:
            self.assertNotIn(mid.split(":", 1)[1], self.data["motif"])

    def test_static_build(self):
        with tempfile.TemporaryDirectory() as d:
            n = pp.build_static(Path(d))
            # entity + list pages + language homes + static companion hubs (atlas, loom, latif, roadmap)
            self.assertGreaterEqual(n, len(self.pages) + 2)
            for home in ("en", "ru"):
                self.assertTrue((Path(d) / home / "index.html").exists())
            for hub in ("atlas", "loom", "latif", "roadmap"):
                self.assertTrue((Path(d) / hub / "index.html").exists())
            self.assertFalse((Path(d) / "index.html").exists(), "landing page must not be overwritten by default")
            self.assertTrue((Path(d) / "sitemap.xml").exists() and (Path(d) / "robots.txt").exists())
            self.assertTrue((Path(d) / "xalca" / "index.html").exists())
            slug = next(iter(self.data["motif"]))
            self.assertTrue((Path(d) / "en" / "naxis" / f"{slug}.svg").exists())


class TestPublicRoutes(unittest.TestCase):
    def test_routes(self):
        try:
            from fastapi.testclient import TestClient
            from cps.public_app import create_public_app
        except ImportError:  # fastapi not installed locally; CI installs it
            self.skipTest("fastapi not installed")
        c = TestClient(create_public_app())
        data = pp.load_site_data()
        cs = next(iter(data["carpet"]))
        ms = next(iter(data["motif"]))
        for url in ("/xalca/", "/en/naxis/", "/ru/mekteb/", "/menbe/", f"/xalca/{cs}", f"/en/xalca/{cs}",
                    f"/ru/naxis/{ms}", f"/naxis/{ms}.svg", f"/en/naxis/{ms}.json"):
            r = c.get(url)
            self.assertEqual(r.status_code, 200, url)
        self.assertEqual(c.get("/xalca/does-not-exist").status_code, 404)
        self.assertEqual(c.get(f"/naxis/{ms}.svg").headers["content-type"], "image/svg+xml")


if __name__ == "__main__":
    unittest.main()


class TestDeploySiteUpToDate(unittest.TestCase):
    """T-012: carpets.wiki serves the folder cps/deploy/site (nginx container). It must equal a fresh static build."""

    def test_committed_site_equals_fresh_build(self):
        import tempfile
        from pathlib import Path
        from cps import public_pages as pp
        deploy = Path(pp.REPO_ROOT) / "cps" / "deploy" / "site"
        with tempfile.TemporaryDirectory() as d:
            pp.build_static(Path(d))
            stale = []
            for f in sorted(Path(d).rglob("*")):
                if f.is_file():
                    rel = f.relative_to(d)
                    cur = deploy / rel
                    if not cur.exists() or cur.read_bytes() != f.read_bytes():
                        stale.append(str(rel))
        self.assertEqual(stale, [], "cps/deploy/site is out of date: run `python3 -m cps.public_pages build cps/deploy/site`")
        self.assertTrue((deploy / "index.html").exists(), "landing page must stay in place")

    def test_every_sitemap_url_is_served(self):
        import re
        from pathlib import Path
        from cps import public_pages as pp
        deploy = Path(pp.REPO_ROOT) / "cps" / "deploy" / "site"
        for u in re.findall(r"<loc>([^<]+)</loc>", (deploy / "sitemap.xml").read_text(encoding="utf-8")):
            path = u.replace(pp.BASE_URL, "").strip("/")
            self.assertTrue((deploy / path / "index.html").exists(), u)
        self.assertIn("Sitemap: https://carpets.wiki/sitemap.xml", (deploy / "robots.txt").read_text(encoding="utf-8"))
