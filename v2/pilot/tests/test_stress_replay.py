"""Offline synthetic API journal. No shell, credential or physical measurement."""
from contextlib import chdir
from tempfile import TemporaryDirectory
from unittest.mock import patch
import json,unittest
from mh2 import stress_run as r
from mh2 import stress_audit as audit
from mh2.arc_audit import official_input

class ReplayStress(unittest.TestCase):
    @staticmethod
    def reply(secret,model,level,msgs,limit,tools,timeout,deadline):
        assert secret=='fixture'
        f=tools[0]['function']
        ids=f['parameters']['properties']['id']['enum']
        args=dict(id=ids[0] if f['name']=='measure' else ids[-1])
        if f['name']=='measure':args.update(focus='tradeoff',expect='up')
        obs=dict(utc=r.ts(),status=200,model=model,actual=model,effort=level,max_tokens=limit,seconds=0.,
             finish='tool_calls',tools=[dict(id='q',function=dict(name=f['name'],arguments=json.dumps(args)))])
        obs['input_hash']=official_input(obs,msgs,tools)
        return obs
    def group(self,e,n):
        ep=r.Group(dict(engine=e,limits=dict(sigma=.0009,S=9,P=14),budget=3,menu=r.menu(),token_max=4800))
        ep.score['B']=dict(cid='B',ok=False,G=.12,end=1.,max_tail=1.2)
        ep.rows['B']='t0';ep.visible['B']={'G':.12}
        for i in range(1,n+1):
            a=r.read(r.area(e)/f'round{i}.json')
            for cid in a['order']:
                ep.score[cid]=dict(cid=cid,ok=True,G=.17+i*.01,begin=1.,end=2.,max_tail=.8)
                ep.visible[cid]=dict(cid=cid,G=.17+i*.01)
                ep.rows[cid]=cid
        return ep
    def test_blind_twelve_sessions_four_steps(self):
        with TemporaryDirectory() as t,chdir(t),patch.object(r,'API_STOP',4102444800),patch.object(r,'invoke',side_effect=self.reply) as stub:
            lab=r.area('s');lab.mkdir(parents=True)
            for i in range(1,5):
                ep=self.group('s',i-1)
                actions={a:r.observe(ep,a,i,token='fixture') for a in r.actors(i)}
                self.assertEqual({k:r.observe(ep,k,i,replay=True) for k in r.ACTORS},actions)
                self.assertEqual({k:r.observe(ep,k,i) for k in r.ACTORS},actions)
                result=r.delivery(ep,i,actions,r.stamp())
                r.persist(lab/f'round{i}.json',result)
                if i<4:r.persist(lab/f'round{i}-jobs.json',r.jobs_for(ep,i,result))
            self.assertEqual(stub.call_count,48)
            a=r.confirmation(ep,result)
            self.assertEqual(a['selected']['glm-5.3_high_delayed'],'C03')
            self.assertEqual(a['selected']['glm-5.4_low_adaptive'],'C03')
            r.persist(lab/'design.json',{'engine':'s'})
            r.persist(lab/'base-jobs.json',[list(x) for x in r.base('s')])
            with patch.object(audit,'calibrate',return_value={}),patch.object(audit,'design',return_value={'engine':'s'}),patch.object(audit,'setup',side_effect=self.group),patch.object(audit,'create',side_effect=lambda e,*args:list(args)):
                rs,steps=audit.audit_history('s',4)
                self.assertEqual(len(steps),60)
                self.assertEqual(sum(v.get('delivered')=='submit' for v in steps),9)
                self.assertEqual(sum(v.get('delivered')=='instant' for v in steps),27)
            p=r.journal('s','glm-5.4_high_adaptive',1)
            x=r.lines(p)[0];x['response']['effort']='low';x['digest']=r.digest(x['response'])
            p.write_text(json.dumps(x)+'\n')
            with self.assertRaises(AssertionError):r.observe(ep,'glm-5.4_high_adaptive',1,replay=True)

if __name__=='__main__':unittest.main()
