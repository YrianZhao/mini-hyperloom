"""Check a paired engine replay, using synthetic scores and no model calls."""
from __future__ import annotations
import unittest
from types import SimpleNamespace
from mh2 import crossover as cx
from mh2 import crossover_audit as audit
from mh2.agency import Session
from mh2.arc_audit import official_input
from mh2.episode import Episode

def source():
    cfg=cx.menu()
    points=audit.ALL
    score={name:dict(G=.1*(i+1),ok=i>1,end=42,tag='do-not-send',urgent=9,ordinary=11,
                     cache=.5,max_tail=.5) for i,name in enumerate(points)}
    x=SimpleNamespace(score=score,cal=dict(S=64,P=87,sigma=.001),config=cfg,
             visible={name:dict(cid=name,G=q['G'],ok=q['ok']) for name,q in score.items()})
    x.best=lambda seen:Episode.best(x,seen)
    return x

def fake(ep):
    s=Session(ep);raw=[]
    for idx,c in enumerate(['K1','K2','K2'],1):
        st,msg,tool=s.prepare()
        args=dict(id=c)
        if st=='measure':args.update(expect='up',focus='cache')
        v=dict(model=cx.MODELS[0],actual=cx.MODELS[0],status=200,effort='high',max_tokens=4800,seconds=.8,
               utc=f'2026-12-29T14:15:0{idx}+00:00',finish='tool_calls',
               tools=[dict(type='function',id='job'+str(idx),function=dict(name=st,arguments=cx.pack(args)))])
        v['input_hash']=official_input(v,msg,tool)
        raw.append(dict(episode=ep.key,step=idx,stage=st,response=v,
               recorded=f'2026-12-29T14:15:0{idx}.950+00:00',action=s.advance(v)))
    return raw

class TestTransfer(unittest.TestCase):
    def test_latin(self):
        for k in cx.POINTS:
            self.assertEqual({cx.rename(i)[k] for i in range(8)},set(cx.POOL))
        for i in range(8):
            self.assertEqual(cx.rename(i)['B'],'B')
            self.assertEqual(set(cx.rename(i).values()),set(audit.ALL))
        self.assertEqual(len(set(cx.jobs('primary')+cx.jobs('effort'))),96)
    def test_blind(self):
        src=source();target=source()
        old=cx.Transfer(src,target,3,False).offer()
        with_history=cx.Transfer(src,target,3,True).offer()
        self.assertTrue(with_history.startswith(old))
        self.assertNotIn('vLLM',old)
        self.assertIn('vLLM',with_history)
        for x in ['do-not-send',*cx.POOL]:self.assertNotIn(x,with_history)
        target.visible['C09']['G']=500
        self.assertEqual(with_history,cx.Transfer(src,target,3,True).offer())
        self.assertEqual(old,cx.Transfer(src,target,3,False).offer())
        src.score['C34']['G']=400
        self.assertNotEqual(with_history,cx.Transfer(src,target,3,True).offer())
        self.assertEqual(old,cx.Transfer(src,target,3,False).offer())
    def test_feedback(self):
        ep=cx.Transfer(source(),source(),3,True)
        j=(3,cx.MODELS[0],'high',True)
        raw=fake(ep)
        s,bad=cx.recover(ep,j,raw)
        self.assertEqual((s.seen,s.proposal,bad),(['K1','K2'],'K2',0))
        ep.visible['K1']['G']=800
        with self.assertRaises(AssertionError):cx.recover(ep,j,raw)
    def test_ineligible(self):
        ep=source()
        self.assertEqual(audit.reward(ep.score,ep.cal,'C01')['gain'],0)
        self.assertGreater(audit.reward(ep.score,ep.cal,'C06')['gain'],0)
        ep.cal['sigma']=1.
        self.assertEqual(audit.reward(ep.score,ep.cal,'C06')['gain'],0)
    def test_paired_on_same_alias(self):
        rows=[]
        for i,h in [(0,1),(1,0),(2,0),(2,1)]:
            rows.append(dict(turn=i,model=cx.MODELS[0],effort='high',hint=bool(h),
               first_ok=False,legal=2,valid_submit=True,auto='B',first='C01',copied=True,first_gain=.002,
               optimum=False,search_gain=.01*h+i,validation_gain=None,submit_gain=.1,submitted_validation=None,
               total=11,est_credits=.008,seconds=9,truncated=0))
        sums,pairs,detail=audit.summaries(rows)
        p,=[q for q in pairs if q['field']=='search_gain']
        self.assertEqual((p['matched'],p['higher']),(1,1))
        self.assertAlmostEqual(p['mean_diff'],.01)
        self.assertTrue(all(k['turn']==2 for k in detail))
        self.assertFalse(any(k['field']=='validation_gain' for k in detail))
if __name__=='__main__':unittest.main()
