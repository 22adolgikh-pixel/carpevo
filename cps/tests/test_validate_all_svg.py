"""Unit test for T-065 SVG purity validator."""
from __future__ import annotations

import unittest

from cps.tools.validate_all_svg import validate_svg_text


class TestValidateAllSvgT065(unittest.TestCase):
    def test_valid_path_svg_passes(self):
        svg = '<svg xmlns="http://www.w3.org/2000/svg"><desc>Kerimov vol 1</desc><path d="M0 0 L10 10 Z" fill="#991b1b"/></svg>'
        self.assertEqual(validate_svg_text(svg, "ok.svg"), [])

    def test_pixel_rect_and_dye_claim_fail(self):
        svg = '<svg xmlns="http://www.w3.org/2000/svg"><rect width="1" height="1"/><rect width="1" height="1"/><rect width="1" height="1"/><path d="M0 0" data-dye="iron-tannin"/></svg>'
        errs = validate_svg_text(svg, "bad.svg")
        self.assertEqual(len(errs), 2)


if __name__ == "__main__":
    unittest.main()
