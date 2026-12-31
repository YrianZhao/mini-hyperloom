import unittest
from collections import Counter
from itertools import product
from types import SimpleNamespace
from mh2 import submit_control as c,submit_report as r

class SameObservation(unittest.TestCase):
    def test_design(self):
        plan=c.schedule()
        self.assertEqual(plan,c.schedule())
        self.assertEqual(len(plan),108)
        self.assertEqual(Counter(x['variant'] for x in plan)['M'],27)
        self.assertEqual(Counter(x['variant'] for x in plan)['H'],27)
        self.assertEqual(len({x['variant'] for x in plan}),8)
        for i in range(12):
            block=plan[9*i:9*i+9]
            self.assertEqual(len({z['variant'] for z in block}),1)
            self.assertEqual({(z['model'],z['effort']) for z in block},set(product(c.MODELS,c.LEVELS)))
        for position in range(3):
            self.assertEqual(Counter(z['variant'].split('-')[position] for z in plan[54:]),dict.fromkeys(c.CANDIDATES,18))
    def test_known_prompt(self):
        if not c.PLAN.exists():self.skipTest('needs private evidence')
        ep=c.setup('v',3)
        ev=c.evidence(ep)
        self.assertEqual(c.plan(ep,ev),c.read(c.PLAN))
        for code,l in [('H','high'),('M','max')]:
            job=next(q for q in c.schedule() if (q['variant'],q['model'],q['effort'])==(code,'glm-5.4',l))
            record=c.lines(c.journal('v',f'glm-5.4_{l}_adaptive',4))[-1]
            original=dict(record,job=job,evidence=c.digest(ev[code][:2]))
            self.assertTrue(c.draw(original,ev)['valid'])
            with self.assertRaises(AssertionError):c.draw(dict(original,evidence='unmatched'),ev)
        for k,(msgs,tools,order) in ev.items():
            self.assertTrue('submit' in msgs[-1]['content'])
            self.assertEqual(tools[0]['function']['parameters']['properties']['id']['enum'],['B']+order)
            self.assertNotIn('2122',msgs[-1]['content'])
    def test_paired_only(self):
        rows=[]
        for q in c.schedule()[:18]:
            high=q['effort']=='high'
            rows.append(dict(**q,evidence='fixed',task='history',ok=True,chosen='C29' if high else 'C15',
                       finish='tool_calls',valid=True,position=1,est_credits=.1,completion=10,total=30,seconds=1))
        rows[12]['ok']=False
        rows[12]['chosen']=None
        sums,cmp=r.aggregate(rows,{('first','C29'):.1})
        self.assertEqual((len(sums),len(cmp)),(9,18))
        self.assertEqual(sum(x['paired'] for x in rows),9)
        self.assertEqual(sum(x['C29'] for x in sums),3)
        self.assertTrue(all(x['mean_repeat'] is None for x in sums))
        self.assertTrue(all(x['mean_first']==.1 if x['effort']=='high' else x['mean_first'] is None for x in sums))
        self.assertEqual([x['only_right'] for x in cmp if x['left'].endswith(' max') and x['right'].endswith(' high')],[1]*3)
        rows[1]['evidence']='mixed'
        with self.assertRaises(AssertionError):r.aggregate(rows,{})
    def test_deterministic_reference(self):
        ep=SimpleNamespace(score={k:dict(G=z,max_tail=t,ok=True) for k,z,t in
            [('C10',.10,.55),('C15',.22,.9),('C29',.21,.55)]},best=lambda _: 'C15')
        controls=r.controls(ep)
        self.assertEqual([x['cid'] for x in controls if x['most_slack']],['C29'])
        self.assertEqual([x['cid'] for x in controls if x['highest_g']],['C15'])
