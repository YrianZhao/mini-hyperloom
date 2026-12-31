from itertools import product
import unittest
from mh2.fixture import fake_bank,fake_call
from mh2.portfolio import Field,REF,BUSINESS,official_input,seal,replay

def fixture():
    b=fake_bank(4)
    for task in BUSINESS:
        for i,record in enumerate(b['bank'][task]['items'].values()):
            p,q=record['profile']
            s=record['summary']
            s['timely']=80
            s['wall_s']=1+abs(p-(2 if task in BUSINESS[:3] else 3))+.1*abs(q-1)
            s['groups']['S']['p95']=501
            record['decision']={'violations':[]}
    return b

class PortfolioTests(unittest.TestCase):
    def test_size_and_optimum(self):
        bank=fixture()
        a=Field(bank,'shifts');b=Field(bank,'one')
        self.assertEqual(a.size,148225)
        self.assertEqual(b.size,24577)
        aa=a.oracle()
        self.assertEqual(aa['valid'],148225)
        self.assertEqual(aa['best']['codes'],['2111','3111'])
        self.assertEqual(aa['best']['G'],80)
        self.assertEqual(b.oracle()['best']['codes'],['2111','2111'])
        self.assertFalse(b.evaluate(('2111','3111'))['ok'])
        for bad in (None, [],['','0000'],[2111,3111],['0123','0000'],['7013','2012']):
            self.assertFalse(a.evaluate(bad)['ok'])
    def test_tail(self):
        bank=fixture()
        bank['bank']['shared']['items']['p2q1']['summary']['groups']['S']['p95']=550.000001
        f=Field(bank)
        self.assertFalse(f.evaluate(('2111','3111'))['ok'])
        self.assertEqual(f.oracle()['best']['codes'],['2121','3111'])
        self.assertEqual(f.best([('2111','3111')])['codes'],list(REF))
    def test_replay(self):
        f=Field(fixture())
        history=[]
        done=[]
        for i,(a,b) in enumerate([('2101','3111'),('2111','2111'),('2111','3111')]):
            msgs,tools=f.inputs(done)
            x=dict(model='glm-5.4',actual='glm-5.4',effort='high',status=200,max_tokens=4800,
                   **fake_call('check_plan',offline=a,online=b))
            x['input_hash']=official_input(x,msgs,tools)
            history.append(dict(stage=i+1,response=x,task=f.tag+'-shifts',observed=f.answer(x),recorded=i))
            done,bad=replay(f,history,'glm-5.4','high')
            self.assertEqual(bad,0)
        self.assertEqual(seal(f,history,done)['selected'],f.oracle()['best'])
    def test_exhaustive_check(self):
        b=fixture()
        for k in BUSINESS:
            b['bank'][k]['items']={key:x for key,x in b['bank'][k]['items'].items() if x['profile'][0] in (0,2,3)}
        for mode in ('one','shifts'):
            f=Field(b,mode)
            preds=[f.evaluate(p) for p in product(f.codes,repeat=2)]
            allowable=[x for x in preds if x['ok']]
            self.assertEqual(len(allowable),f.size)
            actual=min(allowable,key=lambda x:(-x['G'],tuple(x['codes'])))
            self.assertEqual(f.oracle()['best'],actual)
if __name__=='__main__':unittest.main()
