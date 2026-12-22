import unittest
from PIL import Image
import numpy as np

from cps.tools.cross_rug_eval import evaluate,features,scores
from cps.tools.cross_rug_locate import nms
from cps.tools.cross_rug_pairs import pairs


class CrossRugTests(unittest.TestCase):
    def test_no_group_or_self_leakage(self):
        rows = [dict(rid=r, group=g, scheme=s) for r,g,s in [
            ('a','x','s'),('a','z','s'),('b','x','s'),('c','y','t'),
            ('d','v','u'),('e','w','s')]]
        sim = np.zeros((6,6))
        sim[0] = [1,1,1,.9,.8,.7]
        report = evaluate(rows,sim)
        self.assertEqual(report['tested'],4)
        self.assertEqual(report['hits'],[3,4])

    def test_rotation_and_mirror(self):
        a = np.random.default_rng(15).integers(0,256,(48,48),dtype='uint8')
        for x,y in zip(features(Image.fromarray(a)),features(Image.fromarray(np.rot90(a[:,::-1])))):
            self.assertAlmostEqual(float(scores(np.stack([x,y]))[0,1].max()),1,places=5)

    def test_disjoint_pairs(self):
        jobs = list(pairs())
        self.assertEqual(len(jobs),76)
        for a,b in jobs:
            self.assertNotEqual(a['group'],b['group'])
            self.assertNotEqual(a['rid'],b['rid'])

    def test_overlap(self):
        a,b = [0,0,.2,.2],[.5,.6,.2,.2]
        self.assertEqual(nms([(1,a),(.9,a),(.8,b)],2),[(1,a),(.8,b)])
