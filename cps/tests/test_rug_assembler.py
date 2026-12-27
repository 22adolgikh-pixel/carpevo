import unittest
import numpy as np

from cps.rug_assembler import assemble_rug
from cps.vector_export import export_pattern_vector


class TestRugAssemblerT046(unittest.TestCase):
    def test_assemble_full_rug_and_export_svg(self):
        field_el = {
            "id": "el_gol",
            "w": 8,
            "h": 8,
            "rows": [
                "..1111..",
                ".122221.",
                "12233221",
                "12333321",
                "12333321",
                "12233221",
                ".122221.",
                "..1111..",
            ],
            "palette": ["#6e1f1d", "#efe6d2", "#223656", "#cfa03f"],
        }
        border_el = {
            "id": "b_medaxil",
            "w": 6,
            "h": 6,
            "rows": [
                "111111",
                "001100",
                "012210",
                "012210",
                "001100",
                "111111",
            ],
            "palette": ["#223656", "#efe6d2", "#a83228"],
        }
        res = assemble_rug(
            w_knots=64,
            h_knots=96,
            field_box=(0.15, 0.12, 0.85, 0.88),
            field_elements=[
                {"box": [0.35, 0.25, 0.30, 0.20], "scheme": field_el},
                {"box": [0.35, 0.55, 0.30, 0.20], "scheme": field_el},
            ],
            border_scheme=border_el,
            field_bg_hex="#6e1f1d",
            rug_id="test_assembled",
        )
        self.assertEqual(res["w"], 64)
        self.assertEqual(res["h"], 96)
        self.assertEqual(len(res["rows"]), 96)
        self.assertEqual(len(res["rows"][0]), 64)
        self.assertEqual(res["placed_elements"], 2)

        svg, pat = export_pattern_vector(res)
        self.assertIn("<svg", svg)
        self.assertIn("<path", svg)
        self.assertIn("geometry", pat)

    def test_t167_thin_borders_2_3_4_and_rectangular_grid(self):
        """T-167: тонкая кайма 2, 3, 4 клетки, прямоугольная сетка, углы и сохранность поля."""
        field_el = {
            "id": "el_dot",
            "w": 4,
            "h": 4,
            "rows": ["0110", "1221", "1221", "0110"],
            "palette": ["#6e1f1d", "#efe6d2", "#223656"],
        }
        thin_border = {
            "id": "b_thin",
            "w": 3,
            "h": 2,
            "rows": ["101", "010"],
            "palette": ["#223656", "#cfa03f"],
        }

        W, H = 60, 80  # прямоугольная сетка
        for bw_x, bw_y in [(2, 2), (3, 3), (4, 4), (3, 2), (2, 4)]:
            fx0 = bw_x / W
            fy0 = bw_y / H
            field_box = (fx0, fy0, 1.0 - fx0, 1.0 - fy0)
            elems = [{"box": [0.35, 0.40, 0.30, 0.20], "scheme": field_el}]

            res_with_b = assemble_rug(
                w_knots=W, h_knots=H, field_box=field_box,
                field_elements=elems, border_scheme=thin_border, field_bg_hex="#6e1f1d",
            )
            res_no_b = assemble_rug(
                w_knots=W, h_knots=H, field_box=field_box,
                field_elements=elems, border_scheme=None, field_bg_hex="#6e1f1d",
            )

            self.assertEqual(res_with_b["w"], W)
            self.assertEqual(res_with_b["h"], H)
            self.assertEqual(len(res_with_b["rows"]), H)
            self.assertEqual(len(res_with_b["rows"][0]), W)

            # Углы (künc) и стороны заполнены индексом каймы (не равны 0 везде)
            corner_tl = [res_with_b["rows"][y][:bw_x] for y in range(bw_y)]
            corner_br = [res_with_b["rows"][y][W - bw_x:] for y in range(H - bw_y, H)]
            self.assertTrue(any(ch != "0" for row in corner_tl for ch in row))
            self.assertTrue(any(ch != "0" for row in corner_br for ch in row))

            # Центральное поле не затронуто каймой (сравниваем по итоговым hex-цветам)
            pal_b = res_with_b["palette"]
            pal_n = res_no_b["palette"]
            for y in range(bw_y, H - bw_y):
                row_b = [pal_b[int(ch, 36)] if ch != "." else pal_b[0] for ch in res_with_b["rows"][y][bw_x : W - bw_x]]
                row_n = [pal_n[int(ch, 36)] if ch != "." else pal_n[0] for ch in res_no_b["rows"][y][bw_x : W - bw_x]]
                self.assertEqual(row_b, row_n)


if __name__ == "__main__":
    unittest.main()
