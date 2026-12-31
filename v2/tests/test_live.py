import copy,unittest,tempfile
from pathlib import Path
from unittest.mock import patch
from mh2.episode import *
from mh2.agent_run import source,restore,episode_of,logfile
from mh2.arc_run import load
from mh2.live import *
from mh2.fixture import fake_bank,fake_call

def setup():
    protocol={'tag':'trial','size':'4','engine':'p','budget':3,'rates':{'shared':0,'distinct':0,'scatter':30},'effort':'high','token_max':4800}
    bank=fake_bank()
    fixture=bank['bank']
    cal={'device':'none','scenarios':{k:{'limits':v['limits'],'sd':v['sd']} for k,v in fixture.items()}}
    e=LiveEpisode(protocol,cal)
    def supply(cid):
        group={k:copy.deepcopy(fixture[k]['items']['p0q0']['summary']) for k in e.components}
        for s in group.values():
            s['G']+=sum(e.ids[cid])%4
        e.record(cid,group)
    supply('B')
    return e,supply

def mock_model(secret,model,effort,messages,*,tools,limit,timeout,deadline):
    params=tools[0]['function']
    stage=params['name']
    choices=params['parameters']['properties']['id']['enum']
    call=(fake_call('measure',id=choices[0],focus='batching',expect='up') if stage=='measure' else
          fake_call('submit',id=choices[-1]))
    data=dict(model=model,effort=effort,status=200,actual=model,max_tokens=limit,**call)
    data['input_hash']=official_input(data,messages,tools)
    return data
class LiveProtocol(unittest.TestCase):
    def test_sequential(self):
        ep,supply=setup()
        self.assertEqual(len(ep.ids),42)
        self.assertEqual(set(ep.score),{'B'})
        with tempfile.TemporaryDirectory() as temp:
            folder=Path(temp)
            for i in range(1,5):
                with patch('mh2.live.invoke',side_effect=mock_model) as mock:
                    decisions={m:choose('simulated',ep,folder,m,i,time.time()+500) for m in NAMES}
                    self.assertEqual(mock.call_count,len(MODELS))
                    self.assertEqual(decisions,{m:choose('simulated',ep,folder,m,i,time.time()+500) for m in NAMES})
                    self.assertEqual(mock.call_count,len(MODELS))
                persist(folder/f'round{i}.json',dict(actions=decisions))
                points={v['action']['unlocked'][0] for v in decisions.values() if v['action']['unlocked']}
                if i<=3:
                    for cid in points-set(ep.rows):supply(cid)
                else:
                    for v in decisions.values():
                        self.assertIn(v['action']['proposal'],['B']+v['prior'])
    def test_invalid_choices(self):
        ep,supply=setup()
        s=Session(ep)
        future=fake_call('submit',id='C32')
        self.assertFalse(s.determine(future)[1]['valid'])
        stage,a=s.determine(fake_call('measure',id='C42',focus='check',expect='up'))
        self.assertFalse(a['valid'])
    def test_refuse_nonmatching_model(self):
        ep,_=setup()
        s=Session(ep)
        with self.assertRaises(AssertionError):
            s.advance(dict(status=200,model='glm-5.4',actual='glm-5.3'))
    def test_output_contract(self):
        ep=episode_of(source('fixture2'),'docs')
        other=episode_of(source('fixture3'),'docs')
        self.assertEqual(ep.offer(),other.offer())
        self.assertNotEqual(Session(ep).prepare()[1],Session(other).prepare()[1])
    def test_single_change_gates(self):
        e,_=setup()
        baseline={k:r['summary'] for k,r in e.rows['B'].items()}
        altered=copy.deepcopy(baseline)
        altered['distinct']['G']*=.94
        altered['shared']['G']*=1.5
        g=group_score(altered,baseline,e.components,e.frame)
        self.assertFalse(g['ok'])
        self.assertEqual(g['keep'],0)
        self.assertGreater(g['delta'],0)
        self.assertIn('distinct.protected_G',g['violations'])
if __name__=='__main__':unittest.main()
