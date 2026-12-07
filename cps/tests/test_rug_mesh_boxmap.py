import os
import sys
import unittest
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import rug_mesh  # noqa: E402


class TestRugMeshBoxmap(unittest.TestCase):
    def test_roundtrip_with_edge_fix(self):
        img = np.zeros((1200, 900, 3), np.uint8)
        quad = [[0.11, 0.08], [0.89, 0.09], [0.88, 0.91], [0.10, 0.92]]
        fix = {
            "v": 2,
            "c": [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]],
            "top": [[0.5, 0.035]],
            "bot": [[0.5, 1.04]],
            "left": [[-0.035, 0.5]],
            "right": [[1.035, 0.5]],
            "mode": "smooth",
        }
        _, info = rug_mesh.mesh_rectify_safe(img, quad, side=800, fix=fix)
        fwd, back = rug_mesh.mesh_boxmap(info["geo"], info["curves"], quad, info.get("edge2d"))
        for box in ([0.20, 0.18, 0.12, 0.14], [0.45, 0.42, 0.15, 0.20], [0.72, 0.75, 0.10, 0.12]):
            ph = back(box)
            rt = fwd(ph)
            # Center point round-trip must be sub-pixel (~0.2%)
            self.assertAlmostEqual(box[0] + box[2] / 2, rt[0] + rt[2] / 2, delta=0.003)
            self.assertAlmostEqual(box[1] + box[3] / 2, rt[1] + rt[3] / 2, delta=0.003)
            # AABB round-trip (double AABB over 4% curved warp) within 3%
            for a, b in zip(box, rt):
                self.assertAlmostEqual(a, b, delta=0.03)


if __name__ == "__main__":
    unittest.main()
