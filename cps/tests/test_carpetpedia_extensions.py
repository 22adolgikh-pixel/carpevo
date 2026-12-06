"""Unit tests for T-021, T-022, T-032, T-059 (carpets.wiki extensions)."""
from __future__ import annotations

import tempfile
import unittest

from fastapi import FastAPI
from fastapi.testclient import TestClient

from cps.carpetpedia_extensions import install_carpetpedia_extensions


class TestCarpetpediaExtensions(unittest.TestCase):
    def setUp(self):
        self.td = tempfile.TemporaryDirectory()
        self.app = FastAPI()
        install_carpetpedia_extensions(self.app, data_dir=self.td.name)
        self.client = TestClient(self.app)

    def tearDown(self):
        self.td.cleanup()

    def test_t021_ugc_premoderation_and_audit_log(self):
        # Restricted/missing license must fail
        bad = self.client.post("/api/ugc/photo", json={"title": "Test", "license": "proprietary", "source_note": "book"})
        self.assertEqual(bad.status_code, 400)

        # Valid open license -> pending_review
        ok = self.client.post("/api/ugc/photo", json={
            "title": "Quba Çiçi",
            "school": "quba",
            "license": "CC-BY-4.0",
            "source_note": "Museum archive inv #12",
        })
        self.assertEqual(ok.status_code, 200)
        self.assertEqual(ok.json()["submission"]["status"], "pending_review")

        log = self.client.get("/api/audit-log")
        self.assertEqual(log.status_code, 200)
        self.assertEqual(log.json()["count"], 1)
        self.assertEqual(self.client.get("/contribute").status_code, 200)
        self.assertEqual(self.client.get("/en/audit-log").status_code, 200)

    def test_t022_quiz_and_puzzle(self):
        q = self.client.get("/api/quiz/question?lang=az")
        self.assertEqual(q.status_code, 200)
        self.assertIn("options", q.json())
        self.assertEqual(self.client.get("/quiz").status_code, 200)
        self.assertEqual(self.client.get("/en/puzzle").status_code, 200)
        self.assertEqual(self.client.get("/ru/puzzle").status_code, 200)

    def test_t032_methodology_and_pro(self):
        for path in ("/methodology", "/en/methodology", "/ru/methodology", "/pro", "/en/pro", "/ru/pro"):
            r = self.client.get(path)
            self.assertEqual(r.status_code, 200, path)

    def test_t059_naxis_facets(self):
        r = self.client.get("/api/naxis/facets")
        self.assertEqual(r.status_code, 200)
        self.assertIn("items", r.json())
        self.assertEqual(self.client.get("/naxis/filter").status_code, 200)


if __name__ == "__main__":
    unittest.main()
