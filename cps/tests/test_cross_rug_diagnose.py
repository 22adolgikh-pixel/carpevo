import unittest
from PIL import Image
import numpy as np

from cps.tools.cross_rug_diagnose import (descriptor,features,pairs,rank,
                                          suppress,validation_pairs)
from cps.tools.cross_rug_locate import nms
from cps.tools.cross_rug_scan import locate


class Diagnostics(unittest.TestCase):
    def test_control_disjoint(self):
        original={q['group'] for pair in pairs() for q in pair}
        control=list(validation_pairs())
        self.assertEqual(len(control),34)
        self.assertFalse(original.intersection(q['group'] for pair in control for q in pair))

    def test_descriptor_equivalence(self):
        a=np.random.default_rng(0).integers(0,256,(31,50),dtype=np.uint8)
        np.testing.assert_allclose(descriptor(a),features(Image.fromarray(a))[1][0])

    def test_suppression(self):
        peaks=[(.9,[0,0,.5,.5]),(.8,[.15,0,.5,.5]),(.1,[.8,.8,.2,.2])]
        self.assertEqual(suppress(peaks),nms(peaks,160))
        self.assertEqual(suppress(peaks,.65),peaks)
        self.assertIsNone(rank([],peaks[0][1]))
        self.assertEqual(rank(peaks,peaks[2][1]),3)

    def test_known_location(self):
        a=np.random.default_rng(5).integers(0,256,(120,120),dtype=np.uint8)
        patch=a[24:48,36:60].copy()
        results=locate(patch,a,limit=10)
        self.assertEqual(results[0]['box'],[.3,.2,.2,.2])

    def test_flat_query(self):
        self.assertEqual(locate(np.zeros((12,12),np.uint8),np.zeros((64,64),np.uint8)),[])
