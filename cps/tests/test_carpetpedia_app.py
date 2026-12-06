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


if __name__ == "__main__":
    unittest.main()
