import unittest,itertools,copy
from mh2.triage import *
from mh2.fixture import fake_bank,fake_call
from mh2.arc_audit import official_input

def six():
    b=fake_bank()
    b['meta'].update(tag='snap4a',reference=[5,4])
    for group in b['bank'].values():
        group['items']={k:r for k,r in group['items'].items() if k in ('p1q1','p2q1','p3q1','p4q1','p5q1','p5q4')}
        for z in group['items'].values():z['decision']={'violations':[]}
    return b

class TestRecovery(unittest.TestCase):
    def test_order(self):
        b=Recovery(six(),'pair')
        b.limit=6000
        b.data={k:[[30+i,1000,int(j==i),1] for j in range(6)] for i,k in enumerate(ALPHABET)}
        self.assertFalse(b.evaluate('ABCDEF')['ok'])
        self.assertFalse(b.evaluate('X')['ok'])
        self.assertTrue(b.evaluate('AAAAAA')['ok'])
        self.assertEqual(b.best(['AAAAAF','FFFFFF'])['codes'],'AAAAAF')
        self.assertEqual(b.oracle()['total'],936)
        # Enumerate independent distinct-letter pairs rather than the same six-way product.
        opts={''.join(code) for p in itertools.combinations(ALPHABET,2) for code in itertools.product(p,repeat=6)}
        self.assertEqual(len(opts),936)
        self.assertEqual(min(opts,key=lambda plan:(-sum(a==c for a,c in zip(ALPHABET,plan)),-sum(ord(x) for x in plan),plan)),b.oracle()['best']['codes'])
        b.data['A'][0][3]=0
        self.assertEqual(b.evaluate('AAAAAA')['reason'],['quality'])
    def test_history(self):
        b=Recovery(six(),'free')
        self.assertLess(b.limit-sum(x[1] for x in b.data[b.old[0]])*1.05,100)
        self.assertEqual(b.oracle()['total'],46656)
        hist=[]
        for i,choice in enumerate(['ABCDEF','XYZ','FFAAAA']):
            done,_=replay(b,hist,MODELS[0],'high')
            msg,tools=b.inputs(done)
            resp=dict(**fake_call('verify_plan',plan=choice),model=MODELS[0],actual=MODELS[0],
                      effort='high',max_tokens=4800,status=200)
            resp['input_hash']=official_input(resp,msg,tools)
            hist.append(dict(task=b.tag+'-'+b.regime,stage=i+1,response=resp,observed=b.answer(resp),recorded='test'))
        done,_=replay(b,hist,MODELS[0],'high')
        proof=seal(b,hist,done)
        self.assertNotEqual(proof['selected']['codes'],'XYZ')
        self.assertEqual(proof['receipt'],digest(hist))

if __name__=='__main__':unittest.main()
