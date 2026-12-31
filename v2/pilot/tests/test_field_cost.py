"""Protocol examples for the post-hoc field cost comparison."""
import unittest
from mh2.field_cost import dominates,compare,checked_jobs

class FieldCost(unittest.TestCase):
    def test_equal_or_opposite_outcomes_cannot_remove_a_method(self):
        x=dict(s=3,v=1,credits=5)
        self.assertFalse(dominates(x,x,['s','v'],'credits'))
        self.assertFalse(dominates(x,dict(s=1,v=2,credits=6),['s','v'],'credits'))
        self.assertTrue(dominates(x,dict(x,credits=6),['s','v'],'credits'))
        self.assertTrue(dominates(x,dict(x,v=0),['s','v'],'credits'))
        self.assertFalse(dominates(x,dict(x,s=2,credits=4),['s','v'],'credits'))

    def test_cost_units_switch_preference_without_picking_a_best_score(self):
        a=dict(actor='a',s=1,v=2,credits=1,tokens=9,wait_s=3)
        b=dict(actor='b',s=1,v=2,credits=2,tokens=8,wait_s=3)
        pairs=compare('mock','first',['s','v'],[a,b])
        self.assertEqual(len(pairs),2)
        self.assertEqual(a['tokens_alternatives'],['b'])
        self.assertEqual(b['credits_alternatives'],['a'])
        self.assertTrue(a['wait_s_frontier'] and b['wait_s_frontier'])
        self.assertTrue(a['credits_frontier'] and b['tokens_frontier'])

    def test_invalid_physical_score(self):
        for invalid in [-.1,float('nan'),float('inf')]:
            with self.assertRaises(AssertionError):
                dominates(dict(tokens=5,s=invalid),dict(tokens=4,s=1),['s'],'tokens')

    def test_receipts_counted_once_even_with_two_physical_evaluations(self):
        observations=checked_jobs()
        self.assertEqual(len(observations),42)
        self.assertEqual(sum(x['requests'] for x in observations.values()),120)
        self.assertEqual(sum(x['tokens'] for x in observations.values()),255219)
        self.assertEqual(sum(x['repeat'] is not None for x in observations.values()),30)
        self.assertTrue(all(x['trials']<=3 for x in observations.values()))
