import unittest,tempfile,os
from pathlib import Path
from unittest.mock import patch
from mh2 import host_loop as loop
from mh2.host_pack import ordering
from mh2.host_design import menu,BASELINE,NAMES
from mh2.agency import Session
from mh2.episode import suggest,rng
from mh2.arc_audit import official_input

class HostCases(unittest.TestCase):
    def test_schedules(self):
        pts=menu()
        self.assertEqual(len(pts),36)
        rows=[{'kind':kind,'group':g} for _ in range(4) for kind,g in [('P',1),('P',0),('S',0)]]
        for c,pt in pts.items():
            parts=ordering(rows,pt)
            self.assertEqual(len(parts),12//pt['cap'])
            seq=sum(parts,[])
            self.assertEqual(sorted(seq),list(range(12)))
            if pt['policy']=='urgent':self.assertTrue(all(rows[i]['kind']=='S' for i in seq[:4]))
            if pt['policy']=='group':self.assertEqual([rows[i]['group'] for i in seq if rows[i]['kind']=='P'],[0]*4+[1]*4)
            if pt['policy']=='fifo':self.assertEqual(seq,list(range(12)))
    def context(self):
        spec=dict(tag='host17')
        with patch.object(loop,'read',return_value=spec),patch.object(loop,'specification',return_value=spec):
            ep=loop.Context(dict(S=90,P=100,sigma=.01))
        for i,c in enumerate(['B','C03','C06','C15']):
            pt=dict(cid=c,ok=i in (1,2),G=i,max_tail=1,tag='run')
            with patch.object(loop,'score',return_value=pt):ep.add('run')
        return ep
    def test_blind(self):
        ep=self.context()
        self.assertEqual(ep.best(['C15','C06','C03']),'C06')
        self.assertEqual(ep.best(['C15']),'B')
        self.assertNotIn('"G":2',ep.offer())
        s=Session(ep)
        for i,c in enumerate(['C03','C06','C15','C06']):
            stage,msgs,tools=s.prepare()
            args=dict(id=c)
            if i<3:args.update(expect='up',focus='cache')
            import json
            r=dict(finish='tool_calls',tools=[dict(id='x',function=dict(name=stage,arguments=json.dumps(args)))])
            self.assertTrue(s.advance(r,False)['valid'])
        self.assertTrue(s.done)
        self.assertEqual(s.brief()['proposal'],'C06')
        self.assertEqual(s.brief()['auto'],'C06')
    def test_dedup_and_reversal(self):
        ep=self.context()
        choose=lambda c:dict(action=dict(valid=True,unlocked=[c]),prior=[])
        allx={m:choose('C05') for m in NAMES}
        allx['rule']=choose('C03')
        new=loop.delivery(ep,1,allx,100.)
        self.assertEqual(new['order'],['C05'])
        sub={m:dict(action=dict(proposal='C06' if m=='rule' else 'C03'),prior=['C03','C06','C15']) for m in NAMES}
        locked=loop.confirmations(ep,dict(actions=sub,decided=101.))
        runs=locked['held_order']
        self.assertEqual(len(runs),6)
        self.assertEqual([r[-1] for r in runs[:3]],[r[-1] for r in reversed(runs[3:])])
        self.assertEqual(runs[0][-1],'B')
        self.assertTrue(all(x=='C06' for x in locked['diagnostic_auto'].values()))
if __name__=='__main__':unittest.main()
