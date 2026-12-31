import unittest
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory
from blocks import MAIN
from decisions import MAIN as TASKS
from mh2.zhipu import MODELS,LEVELS
from diagnostics import pair,order_status,analyze

def one(tag,task,m,l,best,kept):
    return dict(tag=tag,task=task,method=m,effort=l,mode='adaptive',oracle=10,
                budget=6,baseline=(0,0),point=(1,1),kept=kept,best_seen=best,auto_kept=best)

class Diagnostics(unittest.TestCase):
    def test_decomposition(self):
        a=one('s8a','docs','p','high',9,1)
        b=one('s8a','docs','q','high',6,3)
        r=pair(a,b)
        self.assertEqual((r['best_gap'],r['submission_advantage'],r['gap']),(3,-5,-2))
        self.assertEqual(order_status([0,1,-1]),'reverses')
        self.assertEqual(order_status([1,1,0]),'ahead_or_tie')
        self.assertEqual(order_status([0,0,0]),'always_tie')
    def test_matrix(self):
        rows=[one(t+suffix,task,m,l,4,4 if t=='v8a' and m==MODELS[2] else 0)
              for t,task,m,l in product(MAIN,TASKS,MODELS,LEVELS)
              for suffix in (('','m2','m3') if l=='high' else ('',))]
        with TemporaryDirectory() as d:
            stats,orders=analyze(rows,Path(d),True)
        self.assertEqual(len(orders),48)
        vals=[x for x in stats if x['view']=='omit' and x['a']==MODELS[2] and x['b']==MODELS[0]]
        self.assertEqual(len(vals),4)
        self.assertEqual(next(v['gap'] for v in vals if v['value']=='v8a'),0)
        self.assertEqual(max(v['n'] for v in vals),12)
