import unittest
from unittest.mock import patch
from cps.repeat_guard import guarded_repeats


class GuardTest(unittest.TestCase):
    a, b = [0, 0, .1, .1], [.6, .6, .1, .1]

    @patch("cps.repeat_guard.rr.find_hybrid_repeats")
    def test_retry_preserves_joint_and_exclusions(self, search):
        joint, primary = {'cands': [1, 2]}, {'cands': [3]}
        search.side_effect = [joint, primary]
        result = guarded_repeats(None, self.a, boxes=[self.a, self.b], ref_ids=['a','b'],
                                 exclude=[self.b], limit=2)
        self.assertEqual(result['cands'], [3])
        self.assertIs(result['alternate_joint'], joint)
        retry = search.call_args.kwargs
        self.assertEqual(retry['boxes'], [self.a])
        self.assertEqual(retry['ref_ids'], ['a'])
        self.assertIn(self.b, retry['exclude'])

    @patch("cps.repeat_guard.rr.find_hybrid_repeats")
    def test_no_unnecessary_retry(self, search):
        search.return_value = {'cands': [1]}
        for options in (dict(boxes=[self.a]), dict(boxes=[self.a,self.b], cand_embs=[1]),
                        dict(boxes=[self.a,self.b], limit=2)):
            guarded_repeats(None, self.a, **dict({'limit': 1}, **options))
        self.assertEqual(search.call_count, 3)

    @patch("cps.repeat_guard.rr.find_hybrid_repeats")
    def test_empty_or_saturated_retry_keeps_original(self, search):
        joint = {'cands': [1]}
        for retry in ([], [2]):
            search.side_effect = [joint, {'cands': retry}]
            self.assertIs(guarded_repeats(None, self.a, variant_boxes=[self.b], limit=1), joint)
