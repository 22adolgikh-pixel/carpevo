"""Unit tests for `/api/open/export/{id}.svg|.json` and Studio export UI (`T-008`)."""
from __future__ import annotations

import json
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path

from cps.vector_export import _load_pattern_source, export_pattern_vector, install_export_routes

REPO_ROOT = Path(__file__).resolve().parents[2]

try:
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
except ImportError:
    FastAPI = None
    TestClient = None


class TestVectorExportAPI(unittest.TestCase):
    def test_pattern_source_and_export_headers(self) -> None:
        if FastAPI is not None and TestClient is not None:
            app = FastAPI()
            install_export_routes(app)
            client = TestClient(app)

            r_svg = client.get("/api/open/export/t09_f01.svg")
            self.assertEqual(r_svg.status_code, 200)
            self.assertIn("image/svg+xml", r_svg.headers.get("content-type", ""))
            self.assertIn("t09_f01.svg", r_svg.headers.get("content-disposition", ""))
            self.assertIn("max-age=", r_svg.headers.get("cache-control", ""))
            root = ET.fromstring(r_svg.text)
            self.assertEqual(root.attrib.get("data-slug"), "t09_f01")

            r_json = client.get("/api/open/export/t09_f01.json")
            self.assertEqual(r_json.status_code, 200)
            self.assertIn("application/json", r_json.headers.get("content-type", ""))
            self.assertIn("t09_f01.json", r_json.headers.get("content-disposition", ""))
            pat = r_json.json()
            self.assertEqual(pat["schema"], "carpets.wiki/pattern/v1")

            r_404 = client.get("/api/open/export/nonexistent_id.svg")
            self.assertEqual(r_404.status_code, 404)
        else:
            src = _load_pattern_source("t09_f01")
            self.assertIsNotNone(src)
            svg_str, pat = export_pattern_vector(src)
            root = ET.fromstring(svg_str)
            self.assertEqual(root.attrib.get("data-slug"), "t09_f01")
            self.assertEqual(pat["schema"], "carpets.wiki/pattern/v1")

    def test_studio_html_has_export_buttons_and_layer_preview(self) -> None:
        html = (REPO_ROOT / "cps" / "index.html").read_text(encoding="utf-8")
        self.assertIn("/api/open/export/", html)
        self.assertIn('data-i18n="action.export_svg"', html)
        self.assertIn('data-i18n="action.export_json"', html)
        self.assertIn('id="btnLayerPreview"', html)
        self.assertIn('id="layerPreviewBox"', html)


if __name__ == "__main__":
    unittest.main()
