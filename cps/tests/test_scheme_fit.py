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

    def test_refine_box_snaps_shifted_rough_box(self):
        from cps.scheme_fit import refine_box_with_scheme
        scheme = self._make_asymmetric_scheme()
        crop = self._render_synthetic_crop(scheme, rot_k=0, flip_h=False)
        # Place motif inside a larger ivory carpet canvas
        canvas = np.full((160, 200, 3), np.array([235, 225, 200], dtype=np.uint8), dtype=np.uint8)
        canvas[60:60 + crop.shape[0], 70:70 + crop.shape[1]] = crop
        gt_box = [70 / 200, 60 / 160, crop.shape[1] / 200, crop.shape[0] / 160]
        # Give a deliberately shifted rough box (simulating xfind off-center hit)
        rough_box = [gt_box[0] - 0.04, gt_box[1] + 0.03, gt_box[2], gt_box[3]]
        res = refine_box_with_scheme(canvas, rough_box, scheme, pad_frac=0.25)
        rb = res["refined_box"]
        # Refined center must be much closer to GT center than rough center
        err_rough = abs((rough_box[0] + rough_box[2] / 2) - (gt_box[0] + gt_box[2] / 2)) + abs((rough_box[1] + rough_box[3] / 2) - (gt_box[1] + gt_box[3] / 2))
        err_ref = abs((rb[0] + rb[2] / 2) - (gt_box[0] + gt_box[2] / 2)) + abs((rb[1] + rb[3] / 2) - (gt_box[1] + gt_box[3] / 2))
        self.assertLess(err_ref, err_rough * 0.5)
        self.assertGreater(res["fit"]["fit_score"], 0.80)

    def test_split_regions_recovers_separate_pocket_colors_from_3layer_bw(self):
        from cps.scheme_fit import fit_scheme_to_crop, parse_scheme_matrix
        # 3-layer B&W scheme with two disconnected body blobs (top-left and bottom-right)
        rows = [
            "................",
            ".111111.........",
            ".122221.........",
            ".122221.........",
            ".122221.........",
            ".111111.........",
            ".........111111.",
            ".........122221.",
            ".........122221.",
            ".........122221.",
            ".........122221.",
            ".........111111.",
            "................",
        ]
        scheme = {"id": "two_blobs", "w": 16, "h": 13, "rows": rows, "palette": ["#ffffff", "#1a1a1a", "#b8b8b8"]}
        # Render synthetic crop where blob 1 is red and blob 2 is bright gold
        crop = np.full((13 * 4, 16 * 4, 3), np.array([30, 42, 85], dtype=np.uint8), dtype=np.uint8)
        mat = parse_scheme_matrix(scheme)
        for y in range(13):
            for x in range(16):
                if mat[y, x] == 1:
                    crop[y * 4:(y + 1) * 4, x * 4:(x + 1) * 4] = [20, 20, 20]
                elif mat[y, x] == 2:
                    col = [180, 40, 40] if y < 6 else [220, 180, 50]
                    crop[y * 4:(y + 1) * 4, x * 4:(x + 1) * 4] = col
        res = fit_scheme_to_crop(crop, scheme, allow_mirror=False, max_shift=0, split_regions=True)
        self.assertGreaterEqual(len(res["fitted_scheme"]["palette"]), 4)
        self.assertGreater(res["fit_score"], 0.90)


if __name__ == "__main__":
    unittest.main()
