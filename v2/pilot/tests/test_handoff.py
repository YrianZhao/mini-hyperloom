import copy,unittest,tempfile
from pathlib import Path
from unittest.mock import patch
from mh2.fixture import fake_bank
from mh2.episode import Episode
from mh2.agency import Session
from mh2.handoff import build,get_prior,prepare
from mh2.common import digest

def make(tag,engine,size):
    b=fake_bank()
    b['meta'].update(tag=tag,engine=engine,size=size)
    for k,v in b['bank'].items():
        for i,item in enumerate(v['items'].values()):
            item['sha']=digest(k)
            item['packet']=k+'-search-123'
    return b

class Experience(unittest.TestCase):
    def setUp(self):
        self.one=make('priora','v','8');self.two=make('priorb','s','8')
    def test_change(self):
        a,b=Episode(self.one,'shared'),Episode(self.two,'shared')
        x=build(a,b,'transfer')
        self.assertIn('vLLM',x['message'])
        self.assertNotIn('priorb',x['message'])
        self.assertNotIn('priora',x['message'])
        self.assertEqual(b.config[x['mapped']],x['config'])
        b.rows['B']['shared']['summary']['G']=9999909999.
        self.assertEqual(x['message'],build(a,b,'transfer')['message'])
        b.rows['B']['shared']['packet']='shared-test-333'
        with self.assertRaises(AssertionError):build(a,b,'transfer')
    def test_conditions(self):
        a,b=Episode(self.one,'docs'),Episode(self.two,'docs')
        with self.assertRaises(AssertionError):build(a,b,'scale')
        b.rows['B']['shared']['sha']='different'
        with self.assertRaises(AssertionError):build(a,b,'transfer')
        a=Episode(make('small','s','17'),'docs')
        self.assertEqual(build(a,b,'scale')['source'],'small')
    def test_delivery(self):
        with tempfile.TemporaryDirectory() as d:
            def fetch(k):return {'priora':self.one,'priorb':self.two}[k]
            with patch('mh2.handoff.ROOT',Path(d)),patch('mh2.handoff.source',fetch),patch('builtins.print'):
                prepare('priora','priorb','transfer')
                target=Episode(self.two,'docs')
                a=Session(target);b=Session(target,'transfer')
                self.assertEqual(a.prepare()[2],b.prepare()[2])
                prior=get_prior(target,'transfer')
                self.assertEqual(a.dialog[1]['content']+'\n'+prior['message'],b.dialog[1]['content'])
                self.assertEqual(a.dialog[0],b.dialog[0])
if __name__=='__main__':unittest.main()
