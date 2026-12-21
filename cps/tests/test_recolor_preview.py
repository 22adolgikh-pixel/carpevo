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

    def test_multi_repeat_preview_wiring(self):
        with open(os.path.join(os.path.dirname(__file__), '..', 'pixel_schemes_bundle_v2.json'), encoding='utf-8') as f:
            b = json.load(f)
        it = b.get('items', b)
        sc = list(it.values())[0] if isinstance(it, dict) else it[0]
        m = sc.get('matrix', sc)
        rng = np.random.RandomState(2)
        base = (rng.rand(60, 60, 3) * 255).astype('uint8')
        crops = [base, np.clip(base.astype('int16') + rng.randint(-8, 9, base.shape), 0, 255).astype('uint8')]
        cpal = SF.extract_carpet_palette(base, k_max=7)
        r = SF.fit_scheme_multi_repeat(crops, m, carpet_palette=cpal, split_regions=True)
        self.assertIn('fit_score', r)
        self.assertTrue(r['fitted_scheme']['rows'])
        repeats_used = sum(1 for rf in (r.get('repeat_fits') or []) if rf.get('used'))
        self.assertGreaterEqual(repeats_used, 1)
        self.assertEqual(r.get('n_repeats'), 2)
        self.assertIn('palette_spread_de', r)


if __name__ == '__main__':
    unittest.main()
