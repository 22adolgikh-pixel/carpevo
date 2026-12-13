"""Unit tests for T-115: structural carpet school features and classifier."""
from __future__ import annotations

import unittest

import numpy as np

from cps import school_struct as SS


def _synth_rug(rid: str, school: str, rng: np.random.Generator):
    if school == "guba":
        img = np.full((96, 96, 3), (120, 50, 40), dtype=np.uint8)  # indigo-blue dominant
        marks = [{"zone": "field", "motif": "piramid"}, {"zone": "ana_hashiye", "motif": "qarmaq"}]
        aspect = (500, 800)
    elif school == "karabakh":
        img = np.full((96, 96, 3), (40, 40, 175), dtype=np.uint8)  # madder-red dominant
        marks = [{"zone": "field", "motif": "gol"}, {"zone": "ana_hashiye", "motif": "bulud"}]
        aspect = (600, 900)
    else:
        img = np.full((96, 96, 3), (180, 195, 210), dtype=np.uint8)  # ivory/gold dominant
        marks = [{"zone": "field", "motif": "buta"}, {"zone": "kunc", "motif": "lachek"}]
        aspect = (700, 700)
    noise = rng.integers(-10, 11, size=img.shape, dtype=np.int16)
    img = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    rug = {
        "id": rid,
        "w": aspect[0],
        "h": aspect[1],
        "layout": {"field": {"x": 0.15, "y": 0.15, "w": 0.7, "h": 0.7}, "bands": {"rings": ["main", "minor"]}},
        "marks": marks,
    }
    return rug, img


class TestSchoolStructT115(unittest.TestCase):
    def test_fit_predict_and_serialize(self):
        rng = np.random.default_rng(7)
        vocab = ["piramid", "qarmaq", "gol", "bulud", "buta", "lachek"]
        X, y = [], []
        for idx in range(30):
            sch = ("guba", "karabakh", "baku")[idx % 3]
            rug, img = _synth_rug(f"r{idx}", sch, rng)
            X.append(SS.extract_structural_features(rug, image_bgr=img, motif_vocab=vocab))
            y.append(sch)

        clf = SS.SchoolStructClassifier().fit(np.vstack(X), y, motif_vocab=vocab)
        reloaded = SS.SchoolStructClassifier.from_dict(clf.to_dict())

        for sch in ("guba", "karabakh", "baku"):
            rug, img = _synth_rug("test_" + sch, sch, rng)
            x = SS.extract_structural_features(rug, image_bgr=img, motif_vocab=vocab)
            pred = reloaded.predict(x)
            self.assertEqual(pred["school"], sch)
            self.assertGreater(pred["confidence"], 0.5)


if __name__ == "__main__":
    unittest.main()
