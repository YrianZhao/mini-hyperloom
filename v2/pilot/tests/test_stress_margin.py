"""Check the frozen-trajectory deadline scan on small synthetic fixtures."""
from __future__ import annotations
import unittest
from mh2 import stress_margin as sm

LIMITS=dict(S=30,P=94,sigma=.001)
def sample(urgent=30.75):
    def case(tag,deadline,ordinary):
        wall=max(deadline,ordinary)
        info=dict(tag=tag,correct=12,urgent=deadline,ordinary=ordinary,wall=wall,hit=.3)
        rows=[dict(kind='P',correct=True,delivery=ordinary)]*8+[dict(kind='S',correct=True,delivery=deadline)]*4
        return info,rows,{}
    return {(seed,c):case(c,80 if c=='B' else urgent,80 if c=='B' else 45)
             for c in ('B','C09') for seed in sm.SEEDS}

class TestMargins(unittest.TestCase):
    def test_late_by_fraction(self):
        received=sample()
        grid,details=sm.grid('s',received,LIMITS,'first',{'random':'C09'},{})
        valid={r['S']:r for r in grid if r['cid']=='C09'}
        self.assertEqual((valid[30]['gain'],valid[30]['timely']),(0.,[8,8]))
        self.assertAlmostEqual(valid[31]['gain'],12/45-8/80)
        self.assertEqual(valid[30]['urgent_margin'],-.75)
        self.assertEqual(len(details),28)
        self.assertTrue(sm.boundary(received,LIMITS,{'C09'}))
        self.assertFalse(sm.boundary(received,LIMITS,{'B'}))
        self.assertFalse(sm.boundary(sample(28.9999),LIMITS,{'C09'}))
    def test_equal_deadline(self):
        data=sample(30.)
        a,r,_=data[sm.SEEDS[0],'C09']
        self.assertTrue(sm.measured(a,r,LIMITS)['ok'])
        self.assertFalse(sm.measured(a,r,dict(LIMITS,S=29.99))['ok'])
    def test_unrelated_time_violation_not_rescued(self):
        data=sample(26)
        a,r,_=data[sm.SEEDS[1],'C09']
        a.update(ordinary=101,wall=101)
        r[0]['delivery']=101
        rows,_=sm.grid('s',data,LIMITS,'first',{'tpe':'C09'},{})
        self.assertTrue(all(x['gain']==0. for x in rows))
        self.assertTrue(all(x['ordinary_margin']==-7 for x in rows if x['cid']=='C09'))
    def test_single_failed_input_blocks_gain(self):
        data=sample(24)
        _,r,_=data[sm.SEEDS[0],'C09']
        r[-1]=dict(r[-1],correct=False)
        rows,_=sm.grid('s',data,LIMITS,'first',{'tpe':'C09'},{})
        self.assertTrue(all(x['gain']==0. for x in rows))
        self.assertTrue(all(x['distinct_pass'] for x in rows if x['cid']=='C09'))

    def test_same_frozen_choice_different_measurement(self):
        choice={'random':'C09'}
        auto={'random':'B'}
        x,_=sm.grid('s',sample(30.5),LIMITS,'first',choice,auto)
        y,_=sm.grid('s',sample(29.5),LIMITS,'repeat',choice,auto)
        points=sm.actors_by_repeat(x+y,choice,auto)
        self.assertEqual(len(points),7)
        result,=[p for p in points if p['offset']==0]
        self.assertTrue(result['changed'])
        self.assertFalse(result['both'])
        self.assertEqual(result['submit_minus_auto_first'],0)
        self.assertGreater(result['submit_minus_auto_repeat'],0)
        self.assertTrue([r for r in points if r['offset']==1][0]['both'])
