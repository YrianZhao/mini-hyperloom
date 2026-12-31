import json,unittest
from unittest.mock import patch
from mh2 import stress_run as run
from mh2.stress_audit import evaluate,pairs
from mh2.agency import Session

def ep_of(e='s'):
    ep=run.Group(dict(menu=run.menu(),limits=dict(S=30,P=94,sigma=.004),engine=e,budget=3))
    for j,c in enumerate(('B','C02','C01','C28')):
        obs=dict(tag='hostx'+c,cid=c,G=.1+j*.05,ok=j in (1,3),end=1000.,begin=920.,max_tail=.8,cache=.123456*j)
        with patch.object(run,'score',return_value=obs):ep.add(obs['tag'])
    return ep

def output(stage,c):
    args=dict(id=c)
    if stage=='measure':args.update(expect='up',focus='client')
    return dict(finish='tool_calls',tools=[dict(id='x',function=dict(name=stage,arguments=json.dumps(args)))])

class StressTrials(unittest.TestCase):
    def test_information(self):
        a=Session(ep_of());b=Session(ep_of(),'delayed')
        self.assertIn('30秒',a.ep.offer())
        self.assertNotIn('0.123456',a.ep.offer())
        self.assertNotIn('0.370368',a.ep.offer())
        for i,c in enumerate(['C02','C01','C28']):
            for sess in (a,b):self.assertTrue(sess.advance(output('measure',c),False)['valid'])
            self.assertIn('0.123456',str(a.prepare()[1]))
            self.assertEqual('0.123456' in str(b.prepare()[1]),i==2)
        self.assertTrue(a.advance(output('submit','C02'),False)['valid'])
        self.assertFalse(b.advance(output('submit','C16'),False)['valid'])
    def test_separate_choices_and_reverse(self):
        ep=ep_of()
        a={k:dict(prior=['C02','C01','C28'],action=dict(valid=True,unlocked=[],proposal='C02')) for k in run.ACTORS}
        x=run.confirmation(ep,dict(decided=1,actions=a))
        self.assertEqual(set(x['auto'].values()),{'C28'})
        self.assertEqual(set(x['selected'].values()),{'C02'})
        rows=x['held_order']
        self.assertEqual([k[-1] for k in rows[:3]],[k[-1] for k in rows[3:][::-1]])
        self.assertEqual({(r[2],r[3]) for r in rows},{(s,c) for s in (2121,2122) for c in ('B','C02','C28')})
    def test_fail_one_reject_both(self):
        limits=dict(S=30,P=94,sigma=.005)
        q=dict(tag='x',timely=12,correct=12,wall=60,cache=.3,urgent=22,ordinary=60)
        hold={(i,c):dict(q,G=.1 if c=='B' else .2,ok=c!='B') for i in (2121,2122) for c in ('B','C01')}
        self.assertEqual(evaluate(hold,limits,'C01')[1:],(True,.1))
        hold[2122,'C01']['G']=.109
        self.assertEqual(evaluate(hold,limits,'C01')[1:],(False,0))
        hold[2122,'C01'].update(ok=False,G=.3)
        self.assertEqual(evaluate(hold,limits,'C01')[1:],(False,0))
        self.assertEqual(evaluate(hold,limits,'B')[1:],(False,0))
    def test_actors_and_pairs(self):
        self.assertEqual(len(run.ACTORS),15)
        self.assertEqual(set(run.actors(1)),set(run.ACTORS))
        self.assertEqual(len(run.CONDITIONS),12)
        vals=dict(chosen='B',gain=0,passed=0,shared_delta=0,distinct_delta=0,auto_gain=0,valid_trials=2,
                    total=0,completion=0,reasoning=0,truncated=0,est_credits=0,seconds=0)
        rr=pairs('s',{k:vals for k in run.ACTORS})
        self.assertEqual(len(rr),30)
        self.assertEqual(len(set((x['left'],x['right']) for x in rr)),30)
        self.assertEqual(sum(x['kind']=='feedback' for x in rr),3)
    def test_shared_dispatch(self):
        ep=ep_of()
        a={k:dict(prior=[],action=dict(valid=True,unlocked=['C17'])) for k in run.ACTORS}
        a['random']['action']['unlocked']=['C01']
        fresh=run.delivery(ep,2,a,500.)
        self.assertEqual(run.jobs_for(ep,2,fresh),[['hostxr2-c17','search',2111,'C17']])
if __name__=='__main__':unittest.main()
