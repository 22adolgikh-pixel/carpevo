import unittest
import numpy as np

from cps.scheme_fit import fit_scheme_to_crop, parse_scheme_matrix


class TestSchemeFitT045(unittest.TestCase):
    def _make_asymmetric_scheme(self):
        # Asymmetric L-shape with 3 layers (0=bg, 1=outline, 2=body)
        rows = [
            "............",
            "..1111......",
            "..1221......",
            "..1221......",
            "..12211111..",
            "..12222221..",
            "..11111111..",
            "............",
        ]
        return {
            "id": "test_asym",
            "name": "Asym Test",
            "w": 12,
            "h": 8,
            "rows": rows,
            "palette": ["#ffffff", "#1a1a1a", "#b8b8b8"],
            "palette_names": ["фон", "обводка", "тело 1"],
        }

    def _render_synthetic_crop(self, scheme, rot_k=0, flip_h=False):
        mat = parse_scheme_matrix(scheme)
        if flip_h:
            mat = np.fliplr(mat)
        mat = np.rot90(mat, k=rot_k)
        # Recolor with carpet palette: bg=ivory, outline=dark_blue, body=madder_red
        cmap = {
            0: np.array([235, 225, 200], dtype=np.uint8),
            1: np.array([30, 42, 85], dtype=np.uint8),
            2: np.array([168, 50, 40], dtype=np.uint8),
        }
        h, w = mat.shape
        img = np.zeros((h * 4, w * 4, 3), dtype=np.uint8)
        for y in range(h):
            for x in range(w):
                img[y * 4:(y + 1) * 4, x * 4:(x + 1) * 4] = cmap[int(mat[y, x])]
        return img

    def test_fit_recovers_rotation_and_recolors(self):
        scheme = self._make_asymmetric_scheme()
        # Rotate crop 90 deg CCW -> fit_scheme_to_crop should recover orientation and match colors
        crop = self._render_synthetic_crop(scheme, rot_k=1, flip_h=False)
        res = fit_scheme_to_crop(crop, scheme, allow_mirror=True)
        self.assertGreater(res["fit_score"], 0.85)
        self.assertEqual(res["fitted_scheme"]["w"], crop.shape[1] // 4)
        self.assertEqual(res["fitted_scheme"]["h"], crop.shape[0] // 4)

        pmap = {p["index"]: p for p in res["palette_map"]}
        from cps.scheme_fit import _hex_to_rgb
        self.assertLess(np.linalg.norm(np.array(_hex_to_rgb(pmap[0]["fitted_hex"])) - np.array([235, 225, 200])), 15)
        self.assertLess(np.linalg.norm(np.array(_hex_to_rgb(pmap[1]["fitted_hex"])) - np.array([30, 42, 85])), 15)
        self.assertLess(np.linalg.norm(np.array(_hex_to_rgb(pmap[2]["fitted_hex"])) - np.array([168, 50, 40])), 15)
        self.assertEqual(pmap[2]["dye_id"], "qirmizi")


if __name__ == "__main__":
    unittest.main()
