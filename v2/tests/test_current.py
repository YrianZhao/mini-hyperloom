import unittest,datetime,copy,itertools
from collections import Counter
from pathlib import Path
from mh2.common import GPU_STOP,API_STOP,TERMINATE,LOCAL_STOP,start_ok,read,digest
from mh2.episode import Episode
from mh2.fixture import fake_bank
from mh2.guard import free
from mh2.accounting import elapsed,maximum_overlap
from sequence import parse
from coverage_audit import expected
from blocks import MAIN,CROSS,PILOT,BLOCKS,actual
from expansion import view,REPLAY,MENUS,CAPPED,LIVE
from matched import CARD_PAIRS,percent
from contrasts import contrasts,summarize,part
from utilization import overlap
from mh2.zhipu import MODELS
from decisions import MAIN as TASKS
from decisions import RequestGate
from unittest.mock import patch

class Admission(unittest.TestCase):
    def test_rate_guard(self):
        gate=RequestGate()
        with patch('decisions.transport',return_value={'status':429,'wait':'900'}) as call, \
             patch('decisions.time.time',return_value=API_STOP-3600), \
             patch('decisions.time.sleep'):
            gate.configure(['1','12','3'])
            result=gate('fixture','fixture')
            self.assertEqual(result['status'],429)
            self.assertEqual(gate.blocked_until,API_STOP-2700)
            with self.assertRaisesRegex(RuntimeError,'cooldown'):gate('fixture','fixture')
            self.assertEqual(call.call_count,1)
            with self.assertRaises(AssertionError):gate.configure(['4','15','1'])

    def test_clock(self):
        tz=datetime.timezone(datetime.timedelta(hours=8))
        for n,k in zip((API_STOP,GPU_STOP,TERMINATE,LOCAL_STOP),('0815','0825','0830','0855')):
            self.assertEqual(datetime.datetime.fromtimestamp(n,tz).strftime('%Y%m%d%H%M'),'20261231'+k)
        self.assertTrue(start_ok(900,now=GPU_STOP-966))
        self.assertFalse(start_ok(900,now=GPU_STOP-965))
        self.assertFalse(start_ok(901,now=GPU_STOP-10000))
        self.assertFalse(start_ok(100,now=GPU_STOP+1))

    def test_gpu(self):
        base=dict(identity=True,all_empty=True,compute_empty=True,used=1,util=0,temp=50,total=49140,mode='Default')
        self.assertTrue(free(base))
        for k,v in dict(identity=False,all_empty=False,compute_empty=False,used=17,util=1,temp=76,total=24000,mode='Exclusive').items():
            self.assertFalse(free({**base,k:v}),k)

    def test_serial(self):
        good=[dict(run=name,stage=stage,exit=0) for name in ('a','b') for stage in ('admit','return')]
        self.assertEqual(parse(good,['a','b']),'done')
        for i in range(len(good)):self.assertEqual(parse(good[:i],['a','b']),'active')
        self.assertEqual(parse([good[0],dict(good[1],exit=1)],['a','b']),'failed')
        for xs in (good[1:],good+good,good[::-1],good[2:]):
            with self.assertRaises(ValueError):parse(xs,['a','b'])

    def test_card_hours(self):
        t=[(3,9),(7,10),(9,11)]
        self.assertEqual(maximum_overlap(t),2)
        self.assertEqual(elapsed(t),8)
        self.assertEqual(sum(b-a for a,b in t),11)
        self.assertEqual(sum(overlap(a,b,5,10) for a,b in t),8)

class Design(unittest.TestCase):
    def test_matrix(self):
        rows=list(expected().values())
        self.assertEqual(len(rows),768)
        self.assertEqual(sum(r['expected'] for r in rows),3852)
        self.assertEqual(Counter(r['model'] for r in rows),Counter({m:256 for m in MODELS}))
        self.assertEqual({x['tag'] for x in rows},set(REPLAY+LIVE))
        self.assertFalse(set(CROSS)&set(r['tag'] for r in rows))
        controls=[r for r in rows if r['tag'] in MAIN and r['phase']=='main']
        self.assertEqual(len(controls),48)
        self.assertTrue(all(x['expected']==7 and x['effort']=='high' for x in controls))

    def test_matches(self):
        self.assertEqual(len(CARD_PAIRS),5)
        self.assertEqual({x for pair in CARD_PAIRS for x in pair},set(BLOCKS)-{'v8c','s8c'})
        self.assertEqual(percent(2,1),100)
        self.assertEqual(percent(1,2),-50)
        self.assertIsNone(percent(None,1))
        self.assertIsNone(percent(3,0))
        for k in MAIN:
            f=read('night/jobs/'+k+'all.json')['jobs']
            g=read('night/jobs/'+k+'xall.json')['jobs']
            self.assertEqual(len(f),32)
            self.assertEqual([dict(j,run=j['run'].replace(k,k+'x',1)) for j in f],g)
        for tag in BLOCKS:
            jobs=actual(tag)
            self.assertEqual(len(jobs),31)
            invalid=read('night/plans/invalid-launch.json')
            self.assertFalse({name for j,name in jobs}&invalid.keys())

    def test_controlled_views(self):
        d=fake_bank(); d['meta'].update(tag='v8a',source={})
        for field in d['bank'].values():
            for name,item in field['items'].items():
                item['run']=name
                d['meta']['source'][name]=digest(name)
        old=copy.deepcopy(d)
        for task in TASKS:
            primary=Episode(d,task)
            menus=[Episode(view(d,x),task) for x in ('m2','m3')]
            cap=Episode(view(d,'cap'),task)
            self.assertEqual(cap.budget,3)
            self.assertEqual(cap.ids['B'],(1,2))
            self.assertEqual(set(cap.ids.values()),set(itertools.product([1,3,5],range(1,5))))
            for m in menus:
                self.assertNotEqual(m.ids,primary.ids)
                self.assertEqual(set(m.ids.values()),set(primary.ids.values()))
                for k,p in m.ids.items():
                    old_id=next(i for i,v in primary.ids.items() if v==p)
                    self.assertEqual(m.score[k],primary.score[old_id])
            self.assertNotEqual(menus[0].ids,menus[1].ids)
        self.assertEqual(d,old)

    def test_paired_direction(self):
        tags=dict(tag='v8a',task='docs',stratum='joint',engine='v',band='primary',effort='high',
                  mode='adaptive',oracle=5,est_credits=3,total=500,auto_kept=4,best_seen=4)
        a=dict(tags,method=MODELS[0],kept=2)
        b=dict(tags,method=MODELS[1],kept=4)
        c=dict(b,effort='max',kept=0)
        d=dict(b,mode='batch',auto_kept=3)
        x,y=contrasts([a,b,c,d])
        self.assertEqual({v['family']:v['diff'] for v in x},dict(model=2,intensity=-4,feedback=1))
        self.assertEqual(y,contrasts([d,c,b,a])[1])

if __name__=='__main__':unittest.main()
