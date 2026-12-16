import unittest
import numpy as np
from training.revision_v22 import carry_range as t


class RangePractice(unittest.TestCase):
    def test_limits(self):
        for b in np.linspace(-12,12,241):
            dx,p=t.perturb(b,'both')
            self.assertEqual(t.perturb(b,'anchor'),[0.,0.])
            self.assertEqual(t.perturb(b,'x'),[dx,0.])
            self.assertEqual(t.perturb(b,'pitch'),[0.,p])
            self.assertTrue(abs(b+dx)<=12 and -4.5<=dx<=0 and p==7.5)
        for b in (12.00001,-12.00001,np.inf,np.nan):
            self.assertIsNone(t.perturb(b,'x'))

    def test_plan(self):
        rows=t.assign(t.load(t.PLAN))
        self.assertEqual(len(set(x for group in t.film(rows) for x in group)),32)
        self.assertEqual(len({r['group'] for r in rows}),6)
        self.assertEqual(len({r['slot'] for r in rows}),96)
        self.assertEqual(sum(r['layout']=='IO' for r in rows),48)
        for k in {r['match'] for r in rows}:
            self.assertEqual({r['arm'] for r in rows if r['match']==k},set(t.ARMS))
