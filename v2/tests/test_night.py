import asyncio,json,copy,time,unittest
from unittest.mock import patch
from pathlib import Path
from mh2 import client
from mh2.common import *
from mh2.guard import free
from mh2.bank import gate_tuple
from mh2.fixture import fake_call,fake_bank
from mh2.agency import Session,classify
from mh2.episode import Episode,TASKS,traditional
from mh2.workload import offsets
from mh2.arc_audit import rational_ref
from mh2.measure import summarise

class GuardTests(unittest.TestCase):
    def test_deadline(self):
        self.assertTrue(start_ok(360, GPU_STOP-430))
        for t in [GPU_STOP-410,GPU_STOP,GPU_STOP+100]:
            self.assertFalse(start_ok(360,t))
        self.assertFalse(start_ok(MAX_RUN+1, GPU_STOP-10000))
    def test_shared(self):
        card=dict(identity=True,compute_empty=True,all_empty=True,util=0,temp=40,used=1,total=49140,mode='Default')
        self.assertTrue(free(card))
        for change in (dict(identity=False),dict(compute_empty=False),dict(all_empty=False),dict(temp=87),dict(used=42),dict(util=3)):
            self.assertFalse(free({**card,**change}))

class BatchTests(unittest.TestCase):
    def test_serving(self):
        self.assertTrue(client.accept('999 \n','999','stop',None))
        self.assertFalse(client.accept('999','999','length',None))
        self.assertFalse(client.accept('999','999','stop','timeout'))
        self.assertFalse(client.accept('999\ncode','999','stop',None))
        with self.assertRaises(ValueError):summarise(dict(rows=[],wall=1,n=10))
    def test_clock(self):
        for k in ('steady','burst','scatter'):
            t=offsets(k,100,20)
            self.assertEqual(t[0],0)
            self.assertEqual(len(set(t)),100)
            self.assertEqual(sorted(t),t)
            self.assertAlmostEqual(t[40],1 if k=='burst' else 2)
        self.assertLess(client.priority(dict(id=1,offset=0,ids=[0]*90),'short',.8,None),
                        client.priority(dict(id=2,offset=.7,ids=[0]),'short',.8,None))
    def test_no_lookahead(self):
        active=0
        peak=0
        async def fake(session,item,pos,origin):
            nonlocal active,peak
            active+=1;peak=max(peak,active)
            start=time.perf_counter()-origin
            await asyncio.sleep(.005)
            active-=1
            return dict(id=item['id'],sent=start,pos=pos,offset=item['offset'])
        tasks=[dict(id=i,group=i%2,offset=0 if i<4 else .03,ids=[0]*(6-i)) for i in range(6)]
        with patch('mh2.client.request',fake):
            rows,wall=asyncio.run(client.dispatch(None,tasks,2,'short'))
        self.assertEqual([r['id'] for r in rows],list(range(6)))
        self.assertEqual([r['pos'] for r in rows[:2]],[3,2])
        self.assertGreaterEqual(wall,.03)
        self.assertTrue(all(r['sent']>=r['offset'] for r in rows))
        self.assertEqual(peak,2)
    def test_gate(self):
        base=dict(n=100,correct=99,G=10,bad=[0],groups={'P':dict(p95=100,timeouts=0)},errors=0,truncated=0)
        c=dict(limits={'P':110},sd=.1)
        # Rejected 3B-style tail regression, despite a positive throughput delta.
        fast=dict(base,G=12,groups={'P':dict(p95=138.75,timeouts=0)})
        self.assertFalse(gate_tuple(fast,base,'shared',c)['accepted'])
        self.assertTrue(gate_tuple(dict(base,G=10.5),base,'shared',c)['accepted'])
        self.assertFalse(gate_tuple(dict(base,G=10.49),base,'shared',c)['accepted'])
        swap=gate_tuple(dict(base,bad=[1]),base,'shared',c)
        self.assertEqual((swap['new_wrong'],swap['fixed']),([1],[0]))
        self.assertFalse(gate_tuple(dict(base,correct=96,G=30),base,'shared',c)['accepted'])
        self.assertFalse(gate_tuple(dict(base,G=30,truncated=1),base,'shared',c)['accepted'])
    def test_bad_effective(self):
        with self.assertRaises(RuntimeError):client.verify_effective(dict(profile=0,engine='s'),{'seq':9})

class ProtocolTests(unittest.TestCase):
    def test_agent(self):
        ep=Episode(fake_bank(),'docs',budget=3)
        s=Session(ep)
        a=s.advance(fake_call('measure',id='C01',focus='cache',expect='up'),False)
        self.assertTrue(a['valid'])
        stage,messages,tools=s.prepare()
        self.assertEqual(messages[-2]['role'],'tool')
        self.assertEqual(messages[-2]['tool_call_id'],'mock-id')
        self.assertFalse(s.advance(fake_call('measure',id='C01',focus='check',expect='up'),False)['valid'])
        self.assertFalse(s.advance(fake_call('measure',id='../invalid',focus='check',expect='flat'),False)['valid'])
        self.assertEqual(s.prepare()[0],'submit')
        self.assertFalse(s.advance(fake_call('submit',id='C09'),False)['valid'])
        self.assertTrue(s.done)
        self.assertIsNone(s.proposal)
        self.assertEqual(s.seen,['C01'])
        self.assertEqual(ep.outcome(s.seen,None)['kept'],0)
        with self.assertRaises(ValueError):s.prepare()
    def test_no_feedback(self):
        ep=Episode(fake_bank(),'shared',budget=4)
        s=Session(ep,'batch')
        bad=s.advance(fake_call('batch',ids=['C01','C01','invalid','C02']),False)
        self.assertFalse(bad['valid'])
        self.assertEqual(s.seen,['C01','C02'])
    def test_malformed(self):
        s=Session(Episode(fake_bank(),'traffic',budget=2))
        self.assertFalse(s.advance(dict(tools=[],finish='stop'),False)['valid'])
        self.assertFalse(s.advance(fake_call('exec',command='x'),False)['valid'])
        s.advance(fake_call('submit',id='B'),False)
        self.assertTrue(s.done)
        self.assertEqual(s.proposal,'B')
    def test_causality(self):
        for task in TASKS:
            b=fake_bank()
            ep=Episode(b,task)
            e2=Episode(copy.deepcopy(b),task)
            for cid in ep.points:
                e2.visible[cid]['data']={'unseen':-1}
                e2.score[cid]['G']=1e6
            self.assertEqual(e2.offer(),ep.offer())
            self.assertEqual(Session(ep).prepare(),Session(e2).prepare())
            for name in ('rule','random','tpe'):
                a=traditional(ep,name)
                self.assertEqual(a,traditional(ep,name))
                self.assertEqual(len(set(a['seen'])),ep.budget)
                self.assertIn(a['proposal'],['B']+a['seen'])
                self.assertNotIn('B',a['seen'])
                self.assertEqual(a['seen'][0],traditional(e2,name)['seen'][0])
    def test_archival(self):
        for c in read('night/plans/arc.json'):
            self.assertEqual(c['gold'],rational_ref(c))

if __name__=='__main__':unittest.main()
