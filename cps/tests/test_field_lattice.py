"""Unit tests for T-110: 2D translational lattice prior on rectified carpet fields."""
from __future__ import annotations

import unittest

import cv2
import numpy as np

from cps import field_lattice as FL


def _make_motif_tile(w: int = 36, h: int = 36) -> np.ndarray:
    tile = np.full((h, w, 3), (35, 45, 135), dtype=np.uint8)
    cv2.ellipse(tile, (w // 2, h // 2), (w // 4, h // 3), 0, 0, 360, (220, 200, 140), -1)
    cv2.circle(tile, (w // 2, h // 2), 4, (40, 120, 60), -1)
    return tile


class TestFieldLatticeT110(unittest.TestCase):
    def test_rectangular_lattice_and_candidates(self):
        rng = np.random.default_rng(42)
        tile = _make_motif_tile(40, 40)
        field = np.tile(tile, (5, 4, 1))
        noise = rng.integers(-6, 7, size=field.shape, dtype=np.int16)
        field = np.clip(field.astype(np.int16) + noise, 0, 255).astype(np.uint8)

        lat = FL.estimate_field_lattice(field)
        self.assertTrue(lat["has_lattice"], lat)
        self.assertGreater(lat["score"], 0.4)

        seed = [0.02, 0.02, 0.21, 0.16]
        cands = FL.generate_lattice_candidates(seed, lat)
        # 4x5 grid = 20 cells minus 1 seed -> ~19 candidates
        self.assertGreaterEqual(len(cands), 15)

        scored = FL.score_symmetry_with_lattice(
            [[0.27, 0.02, 0.21, 0.16], [0.14, 0.11, 0.21, 0.16]],
            lat,
            seed,
        )
        self.assertTrue(scored[0]["on_lattice"])
        self.assertFalse(scored[1]["on_lattice"])

    def test_staggered_brick_lattice(self):
        field = np.full((240, 240, 3), (35, 45, 135), dtype=np.uint8)
        for row in range(6):
            y = 20 + row * 38
            x_off = 24 if row % 2 else 4
            for col in range(5):
                x = x_off + col * 44
                if x + 22 < 240 and y + 22 < 240:
                    cv2.circle(field, (x + 11, y + 11), 9, (220, 200, 140), -1)
        lat = FL.estimate_field_lattice(field)
        self.assertTrue(lat["has_lattice"], lat)
        cands = FL.generate_lattice_candidates([4 / 240, 20 / 240, 22 / 240, 22 / 240], lat)
        self.assertGreaterEqual(len(cands), 18)

    def test_medallion_field_has_no_lattice(self):
        field = np.full((224, 180, 3), (35, 45, 135), dtype=np.uint8)
        cv2.ellipse(field, (90, 112), (48, 70), 0, 0, 360, (210, 180, 110), -1)
        cv2.ellipse(field, (90, 112), (24, 38), 0, 0, 360, (40, 90, 160), -1)
        lat = FL.estimate_field_lattice(field)
        self.assertFalse(lat["has_lattice"], lat)

    def test_api_rug_lattice_endpoint(self):
        import json, tempfile
        from pathlib import Path
        from fastapi import FastAPI
        from fastapi.testclient import TestClient
        from cps import studio_extensions

        with tempfile.TemporaryDirectory() as td:
            data_dir = Path(td) / "data"
            work_dir = Path(td) / "work"
            rugs_dir = data_dir / "rugs"
            data_dir.mkdir(); work_dir.mkdir(); rugs_dir.mkdir()
            img_path = Path(td) / "r1.jpg"
            cv2.imwrite(str(img_path), np.tile(_make_motif_tile(40, 40), (5, 4, 1)))
            (rugs_dir / "r1.json").write_text(json.dumps({
                "id": "r1",
                "layout": {"field": {"x": 0.0, "y": 0.0, "w": 1.0, "h": 1.0}},
            }), encoding="utf-8")
            app = FastAPI()
            studio_extensions.install_extensions(
                app, str(data_dir), str(work_dir), d_rugs=str(rugs_dir),
                rect_path_fn=lambda rid: str(img_path) if rid == "r1" else None,
            )
            client = TestClient(app)
            r = client.post("/api/rugs/r1/lattice", json={"seed_box": [0.02, 0.02, 0.21, 0.16]})
            self.assertEqual(r.status_code, 200)
            j = r.json()
            self.assertTrue(j["lattice"]["has_lattice"])
            self.assertGreaterEqual(len(j["candidates"]), 15)


if __name__ == "__main__":
    unittest.main()
