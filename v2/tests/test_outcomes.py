import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from itertools import product
from outcomes import outcome,usage_pair,summarize_usage,analyze,MAIN,CAPPED,MODELS,LEVELS,TASKS

def sample(**changes):
    row=dict(band='primary',tag='v8a',task='docs',effort='high',mode='adaptive',method=MODELS[0],
             oracle=5,best_seen=4,auto_kept=2,kept=0,accepted=False,valid_submit=True,id='C01',
             search_feasible=True,heldout_ok=True,reasons=[],invalid=0,truncated=0,usage_missing=0,
             total=50,completion=20,reasoning=12,est_credits=0.3)
    row.update(changes)
    return row

class Outcomes(unittest.TestCase):
    def test_proposal_and_automatic_baseline(self):
        from contrasts import checked_plans,REF
        best=dict(timely=4,ms=4)
        empty=[dict(step=k,codes=None,ok=False) for k in range(1,4)]
        info=dict(legal=0,feasible=0,selected=list(REF),optimal_score=True)
        result=checked_plans(empty,best,info)
        self.assertTrue(result['default_only_optimal'])
        self.assertFalse(result['explicitly_optimal'])
        row=dict(step=2,codes=['1111','1222'],ok=True,timely=6,ms=6)
        seq=[empty[0],row,dict(row,step=3)]
        result=checked_plans(seq,best,dict(info,legal=2,feasible=2))
        self.assertEqual((result['first_optimal_step'],result['distinct_feasible_new']),(2,1))
        self.assertTrue(result['later_optimal'])
        self.assertTrue(result['selected_default'])
        self.assertFalse(result['default_only_optimal'])
        with self.assertRaises(AssertionError):
            checked_plans(seq,dict(best,timely=3),dict(info,legal=2,feasible=2))

    def test_static_default_counts_all_ties(self):
        from analysis_round import against_default
        rows=[dict(x=a,d=b) for a,b in [(0,0),(1,1),(2,1),(3,1),(0,2)]]
        stats=against_default(rows,'x','d')
        self.assertEqual((stats['d_wins'],stats['d_ties'],stats['d_losses']),(2,2,1))
        self.assertAlmostEqual(stats['d_gap'],.2)
        self.assertEqual(stats['d_mean'],1)

    def test_first_block(self):
        self.assertEqual(outcome(sample(best_seen=0,oracle=0,auto_kept=0)),'unavailable')
        self.assertEqual(outcome(sample(best_seen=0,auto_kept=0,id='B')),'not_sampled')
        self.assertEqual(outcome(sample(valid_submit=False,id='B')),'invalid_submit')
        self.assertEqual(outcome(sample(id='B')),'stayed')
        self.assertEqual(outcome(sample(heldout_ok=False)),'constraints')
        self.assertEqual(outcome(sample()),'threshold')
        self.assertEqual(outcome(sample(accepted=True,kept=2)),'passed')
        with self.assertRaises(AssertionError):outcome(sample(kept=2))
    def test_missing_excluded_only_for_usage(self):
        win=sample(accepted=True,kept=2,total=55)
        a=usage_pair(win,sample())
        b=usage_pair(sample(usage_missing=1),win)
        c=usage_pair(sample(),sample())
        d=usage_pair(sample(),win)
        self.assertIsNone(b['total_diff'])
        s=summarize_usage([a,b,c,d])
        self.assertEqual((s['more_win'],s['equal_tie'],s['less_loss'],s['missing']),(1,1,1,1))
        self.assertEqual(s['mean_gap_reported'],0)
        self.assertEqual(s['mean_gap_all'],-.5)
        self.assertIsNone(summarize_usage([b])['mean_gap_reported'])
    def test_all_conditions(self):
        data=[sample(band='primary' if tag in MAIN else 'cap',tag=tag,task=t,method=m,effort=l)
              for tag,t,m,l in product(MAIN+CAPPED,TASKS,MODELS,LEVELS)]
        with TemporaryDirectory() as d:
            groups,pairs=analyze(data,Path(d))
        self.assertTrue(all(row['threshold']==row['rescued']==16 for row in groups))
        self.assertTrue(all(row['equal_tie']==16 for row in pairs))
