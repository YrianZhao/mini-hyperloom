import unittest
from fractions import Fraction
from mh2.wave_attribution import values,contributions,choices,LEGAL
from mh2.wave_audit import chance,greedy

def case(flat):
    return dict(waves=['ABCDEF','FEDCAB','CEADBF','CAFEDB'],capacity=3840,
                hits={k:[9 if flat else int(k)] for k in LEGAL})

def decisions(code,invalid=False):
    return [dict(step=i+1,previous=code[:i],choice=d,valid=not invalid or d!='0',reason='ok',
                 allowed=len(choices(code[:i]))) for i,d in enumerate(code)]

class TestValues(unittest.TestCase):
    def test_fixed(self):
        tree=values(case(True))
        self.assertTrue(all(v==9 for v in tree['uniform'].values()))
        self.assertTrue(all(v==9 for v in tree['greedy'].values()))
    def test_total(self):
        c=case(False)
        tree=values(c)
        self.assertEqual(tree['uniform'][''],sum(int(k)*chance(k) for k in LEGAL))
        self.assertEqual(tree['greedy'][''],int(greedy(c['waves'],c['capacity'],0)))
        for code in ('0000','1000','0321','6022','0200'):
            totals,parts=contributions(decisions(code,True),tree)
            for mode in tree:
                self.assertAlmostEqual(totals[mode+'_valid']+totals[mode+'_fallback'],int(code)-tree[mode][''])
                self.assertEqual(sum(Fraction(r[mode+'_exact']) for r in parts),int(code)-tree[mode][''])
    def test_single_option(self):
        tree=values(case(False))
        code=next(k for k in LEGAL if len(choices(k[:3]))==1)
        _,parts=contributions(decisions(code),tree)
        self.assertFalse(parts[-1]['free'])
        self.assertEqual(parts[-1]['greedy'],0)
        self.assertEqual(parts[-1]['uniform'],0)
        bad=decisions(code)
        bad[-1]['allowed']+=1
        with self.assertRaises(AssertionError):contributions(bad,tree)
