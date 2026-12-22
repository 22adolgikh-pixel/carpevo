import unittest
from cps.repeat_refs import _variant_refs


class VariantRefs(unittest.TestCase):
    def test_duplicate_does_not_shift_ids(self):
        seed, other = [0, 0, .1, .1], [.5, .5, .1, .1]
        pairs = _variant_refs([seed, seed], [seed, other], ['a', 'b', 'c', 'd'])
        self.assertEqual(list(pairs), [(seed, 'c'), (other, 'd')])

    def test_seed_only(self):
        self.assertEqual(list(_variant_refs(None, ['v'], ['a', 'b'])), [('v', 'b')])

    def test_missing_id_does_not_claim_seed(self):
        self.assertEqual(list(_variant_refs(['s'], ['v'], ['a'])), [('v', '')])
