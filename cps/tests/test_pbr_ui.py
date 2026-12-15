"""Unit tests for Wave 6 T-134 (#alertBox stack + Latif AI badges) and T-135 (2.5D PBR Wool Pile UI & API)."""
from __future__ import annotations

import io
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from fastapi import FastAPI
from fastapi.testclient import TestClient
from PIL import Image

CPS_DIR = Path(__file__).resolve().parents[1]
if str(CPS_DIR) not in sys.path:
    sys.path.insert(0, str(CPS_DIR))


def _make_pbr_test_app(td: str):
    os.environ["CPS_NO_SCHED"] = "1"
    data_dir = Path(td) / "data"
    work_dir = Path(td) / "work"
    rugs_dir = data_dir / "rugs"
    for p in (data_dir, work_dir, rugs_dir):
        p.mkdir(parents=True, exist_ok=True)

    (work_dir / "t01_f01.json").write_text(json.dumps({
        "id": "t01_f01",
        "meta": {"name_az": "Buta", "motif": "buta"},
        "palette": ["#f5f0e6", "#a62c28", "#1f3152"],
        "matrix": {
            "w": 6,
            "h": 6,
            "rows": ["011110", "122221", "120021", "120021", "122221", "011110"],
        },
    }), encoding="utf-8")

    import studio_extensions as SE
    app = FastAPI()
    SE.install_extensions(app, str(data_dir), str(work_dir))
    return app


class TestPbrUIAndStackAlerts(unittest.TestCase):
    def test_pbr_render_matrix_returns_valid_25d_png_and_respects_age_and_relief(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            app = _make_pbr_test_app(td)
            client = TestClient(app)

            payload_fresh = {
                "rows": [".11.", "1221", "1221", ".11."],
                "palette": ["#efe6d2", "#a62c28", "#1f3152"],
                "age": 0.0,
                "relief": 3.2,
                "long_side": 160,
            }
            r_fresh = client.post("/api/pbr/render_matrix", json=payload_fresh)
            self.assertEqual(r_fresh.status_code, 200)
            self.assertEqual(r_fresh.headers["content-type"], "image/png")
            self.assertTrue(r_fresh.content.startswith(b"\x89PNG\r\n\x1a\n"))

            im_fresh = Image.open(io.BytesIO(r_fresh.content)).convert("RGB")
            arr_fresh = np.asarray(im_fresh, dtype=np.float32)
            self.assertGreaterEqual(max(im_fresh.size), 128)
            # 2.5D normal-map shading must produce non-uniform tonal depth across the pile
            self.assertGreater(float(arr_fresh.std()), 8.0)

            # Antique age=0.95 flattens pile & shifts tone noticeably
            r_old = client.post("/api/pbr/render_matrix", json={**payload_fresh, "age": 0.95})
            self.assertEqual(r_old.status_code, 200)
            arr_old = np.asarray(Image.open(io.BytesIO(r_old.content)).convert("RGB"), dtype=np.float32)
            self.assertEqual(arr_fresh.shape, arr_old.shape)
            self.assertGreater(float(np.abs(arr_fresh - arr_old).mean()), 1.0)

            # Different relief changes normal-map Lambert shading contrast
            r_flat = client.post("/api/pbr/render_matrix", json={**payload_fresh, "relief": 0.4})
            self.assertEqual(r_flat.status_code, 200)
            arr_flat = np.asarray(Image.open(io.BytesIO(r_flat.content)).convert("RGB"), dtype=np.float32)
            self.assertGreater(float(np.abs(arr_fresh - arr_flat).mean()), 0.5)

    def test_pbr_render_matrix_validation_and_pattern_preview_endpoint(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            app = _make_pbr_test_app(td)
            client = TestClient(app)

            bad = client.post("/api/pbr/render_matrix", json={"rows": [], "palette": ["#fff"]})
            self.assertEqual(bad.status_code, 400)
            self.assertEqual(bad.json()["error"], "rows_and_palette_required")

            prev = client.get("/api/patterns/t01_f01/pbr_preview.png?long_side=160&age=0.2&relief=2.8")
            self.assertEqual(prev.status_code, 200)
            self.assertEqual(prev.headers["content-type"], "image/png")
            self.assertTrue(prev.content.startswith(b"\x89PNG\r\n\x1a\n"))

            miss = client.get("/api/patterns/does_not_exist/pbr_preview.png")
            self.assertEqual(miss.status_code, 404)

    def test_t134_stack_preloader_and_ai_badges_in_studio_and_m(self) -> None:
        idx_html = (CPS_DIR / "index.html").read_text(encoding="utf-8")
        m_html = (CPS_DIR / "m.html").read_text(encoding="utf-8")

        # T-134: Universal #alertBox stack + independent .cpsAlert.busy + timer + stHint non-blocking
        for token in (
            "function stTask(",
            "function stTaskDone(",
            "const _AL_TASKS=new Map()",
            "cpsAlert busy",
            'class="tm"',
            "B.insertBefore(el,firstBusy)",
            "const aiMark=",
            'data-latif-ai=',
            "id=\"rgAutoDecomp\"",
        ):
            self.assertIn(token, idx_html)
        self.assertNotIn("if(B.querySelector('.cpsAlert.err,.cpsAlert.busy'))return;", idx_html)

        # AI badges on Studio & /m tools
        self.assertGreaterEqual(idx_html.count("aiMark("), 10)
        self.assertIn("function aiMark(", m_html)
        self.assertGreaterEqual(m_html.count("aiMark("), 7)

    def test_t135_pbr_controls_in_studio_html(self) -> None:
        idx_html = (CPS_DIR / "index.html").read_text(encoding="utf-8")
        for token in (
            "/api/pbr/render_matrix",
            "pbr_preview.png",
            "openPbrPreview",
            'id="rcPbrBtn"',
            'id="rcPbrAge"',
            'id="rcPbrImg"',
            'id="pixPbrBtn"',
            'id="rgMarkPbrBtn"',
            "🧶 2.5D ворс",
        ):
            self.assertIn(token, idx_html)


if __name__ == "__main__":
    unittest.main()
