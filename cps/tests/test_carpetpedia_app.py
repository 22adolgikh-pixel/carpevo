import os
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

from fastapi.testclient import TestClient
from cps.carpetpedia_app import create_carpetpedia_app


class TestCarpetpediaApp(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory()
        cls.db_path = Path(cls._tmp.name) / "test_carpetpedia.sqlite"
        cls.app = create_carpetpedia_app(cls.db_path)
        cls.client = TestClient(cls.app)

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    def test_01_bootstrap_counts(self):
        r = self.client.get("/health")
        self.assertEqual(r.status_code, 200)
        c = r.json()["counts"]
        self.assertEqual(c["concepts"], 1060)
        self.assertEqual(c["schemes"], 1183)
        self.assertGreaterEqual(c["carpets"], 549)
        self.assertGreaterEqual(c["schools"], 9)
        self.assertGreaterEqual(c["sources"], 50)

    def test_02_i18n_home_and_seo(self):
        for path in ("/", "/en/", "/ru/"):
            r = self.client.get(path)
            self.assertEqual(r.status_code, 200)
            self.assertIn('hreflang="az"', r.text)
            self.assertIn('hreflang="en"', r.text)
            self.assertIn('hreflang="ru"', r.text)
            self.assertIn('rel="canonical"', r.text)

        self.assertEqual(self.client.get("/robots.txt").status_code, 200)
        sm = self.client.get("/sitemap.xml")
        self.assertEqual(sm.status_code, 200)
        self.assertIn("<urlset", sm.text)

    def test_03_cross_lingual_search(self):
        for q in ("buta", "gol", "гёль", "Qarabağ"):
            r = self.client.get(f"/axtar?q={q}")
            self.assertEqual(r.status_code, 200)
            self.assertNotIn("Heç nə tapılmadı.", r.text, f"Expected results for {q}")

    def test_04_entity_pages_and_svg_export(self):
        # Concept detail
        rc = self.client.get("/naxis/buta")
        self.assertEqual(rc.status_code, 200)
        self.assertIn("application/ld+json", rc.text)

        # Carpet detail (separated blocks)
        carpets = self.app.state.db.list_carpets(limit=1)
        slug = carpets[0]["slug"]
        rk = self.client.get(f"/xalca/{slug}")
        self.assertEqual(rk.status_code, 200)
        self.assertIn('id="h-phys"', rk.text)
        self.assertIn('id="h-attr"', rk.text)

        # Clean <path> SVG + JSON export
        rs = self.client.get("/sxem/t01_f01.svg")
        self.assertEqual(rs.status_code, 200)
        self.assertIn("image/svg+xml", rs.headers["content-type"])
        self.assertIn("<path", rs.text)
        rj = self.client.get("/sxem/t01_f01.json")
        self.assertEqual(rj.status_code, 200)
        self.assertIn("palette", rj.json())

    def test_05_auth_favorites_and_ugc_premoderation(self):
        # Register regular user
        reg = self.client.post(
            "/register",
            data={"email": "user@carpets.wiki", "username": "weaver1", "password": "secret123"},
            follow_redirects=False,
        )
        self.assertEqual(reg.status_code, 303)

        # Toggle favorite
        fav = self.client.post("/api/favorites/toggle", data={"entity_type": "concept", "entity_id": "buta"})
        self.assertEqual(fav.status_code, 200)
        self.assertTrue(fav.json()["favorited"])

        # Proposal without source_ref must fail (T-013)
        bad_prop = self.client.post(
            "/api/proposals",
            data={"entity_type": "concept", "entity_id": "buta", "field": "meaning_en", "proposed_value": "Paisley motif", "source_ref": "  "},
        )
        self.assertEqual(bad_prop.status_code, 400)

        # Valid proposal enters pending queue
        good_prop = self.client.post(
            "/api/proposals",
            data={"entity_type": "concept", "entity_id": "buta", "field": "meaning_en", "proposed_value": "Almond / paisley motif", "source_ref": "Kerimov 1961, vol. I, p. 42"},
        )
        self.assertEqual(good_prop.status_code, 200)
        pid = good_prop.json()["id"]

        # Regular user cannot access moderation
        self.assertEqual(self.client.get("/moderation").status_code, 403)

        # Create editor and log in
        self.app.state.db.create_user("editor@carpets.wiki", "editor1", "editor123", role="editor")
        self.client.post("/login", data={"login": "editor1", "password": "editor123"}, follow_redirects=False)
        mod = self.client.get("/moderation")
        self.assertEqual(mod.status_code, 200)
        self.assertIn("Almond / paisley motif", mod.text)

        # Approve proposal -> updates concept in SQLite
        dec = self.client.post(f"/api/moderation/{pid}/decide", data={"decision": "approved"})
        self.assertEqual(dec.status_code, 200)
        updated = self.app.state.db.get_concept("buta")
        self.assertEqual(updated["meaning_en"], "Almond / paisley motif")

    def test_06_wiki_template_fonts_themes_and_links(self):
        # Home has Noto Sans/Serif fonts, theme toggle, and wiki sidebar
        r = self.client.get("/")
        self.assertEqual(r.status_code, 200)
        self.assertIn("Noto+Sans", r.text)
        self.assertIn("Noto+Serif", r.text)
        self.assertIn("cpToggleTheme()", r.text)
        self.assertIn('data-theme="dark"', r.text)
        self.assertIn('<nav class="side"', r.text)
        for forbidden in ("carpetpedia", "карпетпедия", "carpet dna", "ковровое днк", "xalça dnt"):
            self.assertNotIn(forbidden, r.text.lower())

        # Concept page links to schools and sources
        rc = self.client.get("/naxis/buta")
        self.assertEqual(rc.status_code, 200)
        self.assertIn('class="infobox"', rc.text)
        self.assertIn('/mekteb/qarabag', rc.text)

        # School page links to carpets and patterns
        rs = self.client.get("/mekteb/qarabag")
        self.assertEqual(rs.status_code, 200)
        self.assertIn('/xalca/', rs.text)
        self.assertIn('/naxis/', rs.text)

        # Carpet page links to school and related patterns
        carpets = self.app.state.db.list_carpets_for_school("qarabag", limit=1)
        self.assertTrue(len(carpets) >= 1)
        rk = self.client.get(f"/xalca/{carpets[0]['slug']}")
        self.assertEqual(rk.status_code, 200)
        self.assertIn('/mekteb/qarabag', rk.text)
        self.assertIn('/naxis/', rk.text)

    def test_07_prefix_routing(self):
        r = self.client.get("/", headers={"X-Forwarded-Prefix": "/wiki"})
        self.assertEqual(r.status_code, 200)
        self.assertIn('href="/wiki/naxis/"', r.text)
        self.assertIn('action="/wiki/axtar"', r.text)

    def test_08_invite_gate_and_requests(self):
        prev = os.environ.get("CARPETPEDIA_GATE_MODE")
        os.environ["CARPETPEDIA_GATE_MODE"] = "invite"
        try:
            anon = TestClient(self.app)
            # Anonymous user gets the invite/login gate
            g = anon.get("/")
            self.assertEqual(g.status_code, 200)
            self.assertIn("/invite-request", g.text)
            self.assertIn("/login", g.text)
            self.assertIn("/latif-ai", g.text)
            self.assertIn("/studio", g.text)
            self.assertIn('name="occupation"', g.text)
            self.assertIn('name="contact"', g.text)
            self.assertNotIn('<nav class="side"', g.text)

            # /latif-ai and /studio are publicly readable in invite mode, while /naxis/ is gated
            self.assertEqual(anon.get("/latif-ai").status_code, 200)
            self.assertEqual(anon.get("/studio").status_code, 200)
            naxis_anon = anon.get("/naxis/")
            self.assertEqual(naxis_anon.status_code, 200)
            self.assertIn("/login", naxis_anon.text)
            self.assertNotIn('<nav class="side"', naxis_anon.text)

            # Submit invite request
            ir = anon.post(
                "/invite-request",
                data={"name": "Leyla Aliyeva", "email": "leyla@example.org", "affiliation": "Carpet Museum", "note": "Research"},
                follow_redirects=False,
            )
            self.assertEqual(ir.status_code, 303)

            # Registration without invite code is blocked in invite mode
            bad_reg = anon.post(
                "/register",
                data={"email": "leyla@example.org", "username": "leyla", "password": "password123", "invite_code": "INVALID"},
                follow_redirects=False,
            )
            self.assertEqual(bad_reg.status_code, 403)

            # Editor approves invite request (self.client is logged in as editor1)
            invs = self.app.state.db.list_invite_requests(status="pending")
            self.assertTrue(len(invs) >= 1)
            dec = self.client.post(f"/api/moderation/invites/{invs[0]['id']}/decide", data={"decision": "approved"})
            self.assertEqual(dec.status_code, 200)
            code = dec.json()["invite_code"]
            self.assertTrue(code.startswith("CP-"))

            # Now user can register with the invite code and access the wiki
            ok_reg = anon.post(
                "/register",
                data={"email": "leyla@example.org", "username": "leyla", "password": "password123", "invite_code": code},
                follow_redirects=False,
            )
            self.assertEqual(ok_reg.status_code, 303)
            authed_home = anon.get("/")
            self.assertEqual(authed_home.status_code, 200)
            self.assertIn('<nav class="side"', authed_home.text)
        finally:
            if prev is None:
                os.environ.pop("CARPETPEDIA_GATE_MODE", None)
            else:
                os.environ["CARPETPEDIA_GATE_MODE"] = prev

    def test_07_latif_ai_page(self):
        for path in ("/latif-ai", "/en/latif-ai", "/ru/latif-ai"):
            r = self.client.get(path)
            self.assertEqual(r.status_code, 200)
            self.assertIn("Latif AI", r.text)
            self.assertIn('hreflang="az"', r.text)
            self.assertIn('hreflang="en"', r.text)
            self.assertIn('hreflang="ru"', r.text)
            self.assertIn("application/ld+json", r.text)
        sm = self.client.get("/sitemap.xml")
        self.assertIn("/latif-ai</loc>", sm.text)


if __name__ == "__main__":
    unittest.main()
