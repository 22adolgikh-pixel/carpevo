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


if __name__ == "__main__":
    unittest.main()
