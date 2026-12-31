import unittest,json
from fractions import Fraction
from mh2 import wave,wave_audit as report

def case():
    hits={k:[int(d)]*6+[int(k[1])]*6+[int(k[2])]*6+[int(k[3])]*6 for k in wave.LEGAL for d in [k[0]]}
    return dict(engine='s',capacity=3840,waves=['ABCDEF','DEFGHI','FGHIJK','UVWXYZ'],hits=hits)
def reply(a):
    return dict(finish='tool_calls',tools=[dict(id='a',function=dict(name='dispatch',arguments=json.dumps({'id':a})))])
class WaveTests(unittest.TestCase):
    def test_tree(self):
        c=case()
        self.assertEqual(wave.verify_tree(c)['leaves'],888)
        c['hits']['0001'][0]=90
        with self.assertRaises(AssertionError):wave.verify_tree(c)
    def test_hidden_future(self):
        c=case()
        a,b=wave.instruct(c,'0')
        text=str(a)
        self.assertIn('FGHIJK',text)
        self.assertNotIn('UVWXYZ',text)
        c['hits']['0000'][6:]=[999]*18
        self.assertEqual((a,b),wave.instruct(c,'0'))
        self.assertIn('999',str(wave.instruct(c,'00')))
    def test_fallback(self):
        self.assertEqual(wave.choices('621'),['0','1','2','3','6'])
        self.assertTrue(wave.select(reply('1'),'4')['valid'])
        self.assertFalse(wave.select(reply('5'),'4')['valid'])
        self.assertFalse(wave.select(reply(1),'')['valid'])
        self.assertFalse(wave.select(dict(finish='length'),'')['valid'])
        self.assertEqual(wave.select(reply('5'),'4')['digit'],'0')
        self.assertEqual(wave.choices('421'),['0'])
    def test_random_and_upper(self):
        c=case()
        self.assertEqual(sum(report.chance(k) for k in wave.LEGAL),Fraction(1))
        self.assertNotEqual(report.chance('4210'),report.chance('0000'))
        upper=report.upper(c)
        for code in wave.LEGAL:
            cost=[upper[code[:i]]-upper[code[:i+1]] for i in range(4)]
            self.assertTrue(all(v>=0 for v in cost))
            self.assertEqual(sum(cost),upper['']-sum(c['hits'][code]))
    def test_proxy_horizon(self):
        c=case()
        for ahead in (0,1):self.assertIn(report.greedy(c['waves'],3840,ahead),wave.LEGAL)
if __name__=='__main__':unittest.main()
