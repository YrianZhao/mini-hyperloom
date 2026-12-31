from mh2.diagnosis import *
from mh2.diagnosis_report import result
from mh2.fixture import fake_call
import unittest

class Questions(unittest.TestCase):
    def make(self):
        train={(j,2):{k:[10+j,100*j,50*j,None] for k in TESTS} for j in range(1,7)}
        unknown={(j,2):{k:[20000+j+i,100*j,50*j,None] for i,k in enumerate(TESTS)} for j in range(1,7)}
        return Mystery('demo',train,unknown,2)
    def action(self,ep,hist,r):
        _,_,msg,tools=ep.play(hist)
        r.update(model=MODELS[0],effort='high',max_tokens=4800)
        r['input_hash']=official_input(r,msg,tools)
        return r
    def test_inputs_and_labels(self):
        x=self.make()
        self.assertEqual(len(x.table),6)
        self.assertEqual(set(x.names),set('ABCDEF'))
        self.assertEqual(x.names,self.make().names)
        self.assertIn(pack(x.hidden[INIT]),pack(x.start()))
        for t in TESTS[1:]:
            self.assertNotIn(pack(x.hidden[t]),pack(x.start()))
        a=self.action(x,[],fake_call('probe',guess=x.truth,test='shared'))
        s,seen,msg,tools=x.play([a])
        self.assertEqual(set(seen),{'steady','shared'})
        self.assertIn(pack(x.hidden['shared']),'\n'.join(r['content'] for r in msg))
        self.assertNotIn(pack(x.hidden['distinct']),'\n'.join(r['content'] for r in msg))
        self.assertNotIn('shared',tools[0]['function']['parameters']['properties']['test']['enum'])
        b=self.action(x,[a],fake_call('probe',guess='A',test='shared'))
        c=self.action(x,[a,b],fake_call('report',guess=x.truth))
        s,seen,msg,tools=x.play([a,b,c])
        self.assertIsNone(s[1]['test'])
        self.assertEqual(len(seen),2)
        self.assertIsNone(msg)
        self.assertEqual(result(x,'control','',s,seen,[])['final'],1)
        b['input_hash']='broken'
        with self.assertRaises(AssertionError):x.play([a,b])
    def test_missing_bad_invalid(self):
        bad=judge(fake_call('probe',guess=['A'],test='x'),'probe',['shared'],list('ABC'))
        self.assertIsNone(bad['guess'])
        partial=judge(fake_call('probe',guess='B',test='x'),'probe',['shared'],list('ABC'))
        self.assertEqual(partial,dict(guess='B',test=None,error='invalid_component'))
        self.assertIsNone(judge(dict(finish='length'),'report',[],['A'])['guess'])
        self.assertEqual(distance([1,2,3,None],[1,2,3,100]),0)
        self.assertEqual(distance([1,2,3,0],[1,2,3,100]),3)
        m=self.make()
        for policy in ('fixed','adaptive'):
            actions,seen=m.control(policy)
            self.assertEqual(len(seen),3)
            self.assertEqual(len(actions),3)
            self.assertEqual(actions[-1]['guess'],ranking(m.table,seen)[0])

if __name__=='__main__':unittest.main()
