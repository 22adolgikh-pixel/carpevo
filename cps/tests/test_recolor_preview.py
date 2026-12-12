"""recolor_preview раньше падал 500: вызывал несуществующую SF.fit_and_recolor."""
import json, os, sys, unittest
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
import numpy as np
import scheme_fit as SF


class RecolorPreview(unittest.TestCase):
    def test_entrypoint_exists(self):
        self.assertFalse(hasattr(SF, 'fit_and_recolor'))
        self.assertTrue(callable(SF.fit_scheme_to_crop))

    def test_fit_returns_fields_used_by_endpoint(self):
        b = json.load(open(os.path.join(os.path.dirname(__file__), '..', 'pixel_schemes_bundle_v2.json')))
        it = b.get('items', b)
        sc = list(it.values())[0] if isinstance(it, dict) else it[0]
        m = sc.get('matrix', sc)
        rgb = (np.random.RandomState(1).rand(90, 80, 3) * 255).astype('uint8')
        r = SF.fit_scheme_to_crop(rgb, m, carpet_palette=SF.extract_carpet_palette(rgb, k_max=7), split_regions=True)
        self.assertIn('fit_score', r)
        self.assertTrue(r['fitted_scheme']['rows'])
        self.assertIn('rot_deg', r['orientation'])


if __name__ == '__main__':
    unittest.main()
