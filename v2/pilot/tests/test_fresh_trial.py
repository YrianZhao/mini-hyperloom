"""Same-ticket validation under two manual-sharing conditions."""
import unittest
from mh2 import fresh_trial as ft
from mh2 import fresh_pack as fp
from mh2.host_design import BASE
from mh2.common import read

def sample(pass_second=True):
    records={}
    for scenario in fp.CONDITIONS:
        records[scenario,'B']=dict(tag='b',G=.1,wall=90)
        ok=pass_second or scenario=='shared'
        records[scenario,'C']=dict(tag='c',G=.20 if scenario=='shared' else .16,wall=57,ok=ok)
    return records

class NewInputs(unittest.TestCase):
    def test_requires_pass_in_both(self):
        a=ft.assess(sample(False),{'sigma':.01},'C')
        self.assertEqual((a[1],a[2]),(False,0))
        self.assertTrue(a[0][0]['passed'])
        b=ft.assess(sample(),{'sigma':.01},'C')
        self.assertTrue(b[1])
        self.assertAlmostEqual(b[2],.08)
        self.assertFalse(ft.assess(sample(),{'sigma':.04},'C')[1])

    def test_original_controls_and_order(self):
        w,x=fp.paired(BASE/'packets')
        self.assertEqual(w['slot'],'W')
        self.assertEqual({t['slot'] for t in x['shared'] if t['h'] in {r['h'] for r in x['distinct']}},
                         {'U0','U1','U2','U3'})
        for e in 'sv':
            meta,jobs=ft.design(e)
            self.assertEqual(len(meta['selected']),15)
            self.assertEqual([j['cid'] for j in jobs],list(ft.SEQUENCE[e])+list(reversed(ft.SEQUENCE[e])))
            self.assertEqual({j['seed'] for j in jobs},{2701})
            self.assertTrue(all(j['timeout']==480 for j in jobs))
        self.assertEqual(ft.time_estimate('sv')['workers'],14)
        self.assertEqual(ft.time_estimate('sv')['seconds'],3536)

    def test_probe_change_is_separate(self):
        self.assertFalse((BASE/'scale/s/design.json').exists())
        before,after=[read(BASE/f'plans/{tag}.json') for tag in ('host8probe','host8diag')]
        self.assertEqual(dict(before,tag='host8diag',static=.68),after)
        self.assertEqual(before['timeout'],890)
