import unittest
from itertools import product
from mh2.paired_evidence import resample,effects,samples,contrasts,MEASURES,MODELS,LEVELS

class TestPaired(unittest.TestCase):
    def test_exact_bootstrap(self):
        d=samples(4)
        self.assertEqual((len(d),len(set(d))),(256,256))
        self.assertEqual(resample([6]*4,[3]*4,d)['p025'],2)
        exact=resample([1,0],[1,3],samples(2))
        self.assertEqual([exact[k] for k in ('score','equal_group','omit_min','omit_max','p025','p975')],[.25,.5,0,1,0,1])
        with self.assertRaises(AssertionError):resample([1],[1],[(0,)])
    def test_direction(self):
        self.assertEqual(len(list(effects(LEVELS))),27)
        levels=('low','max')
        data={}
        for i,m,l in product(range(3),MODELS,levels):
            cross=(2*i+1) if m==MODELS[2] and l=='max' else 0
            score=35*i+MODELS.index(m)+int(l=='max')+cross
            data[i,m,l]=dict(group=int(i>0),**dict.fromkeys(MEASURES,score))
        rows,detail=contrasts('test',data,levels)
        self.assertEqual(len(detail),2*len(rows))
        row,=[a for a in rows if a['effect']=='interaction' and a['left']==MODELS[2] and a['right']==MODELS[0]]
        self.assertEqual((row['score'],row['equal_group'],row['positive'],row['items']),(3,2.5,2,3))
        d,=[a for a in rows if a['effect']=='level' and a['left']==MODELS[2]]
        self.assertEqual(d['score'],4)
        # A broken unit must not be silently dropped from an otherwise complete design.
        data[0,MODELS[0],'low']['group']=1
        with self.assertRaises(ValueError):contrasts('test',data,levels)
        del data[0,MODELS[0],'low']
        with self.assertRaises(AssertionError):contrasts('test',data,levels)
    def test_seeded_range(self):
        self.assertEqual(samples(6),samples(6))
        self.assertEqual(len(samples(6)),20000)
        self.assertTrue(all(len(x)==6 and 0<=min(x)<=max(x)<6 for x in samples(6)))

    def test_plot_labels(self):
        from collections import Counter
        from xml.etree import ElementTree as ET
        from mh2.effort_plot import render,chart_values,REPORT
        if not (REPORT/'wave_reference.csv').exists():self.skipTest('private evidence required')
        vals,ref=chart_values()
        elem=ET.fromstring(render(vals,ref))
        seen=Counter(x.text for x in elem.iter('{http://www.w3.org/2000/svg}text'))
        want=Counter(f"+{x['gain']:,.2f}" for x in vals)
        want.update(str(x['correct']) for x in vals)
        want.update(str(x['valid']) for x in vals)
        self.assertFalse(want-seen)
        self.assertTrue(any(f"{ref:,.2f}" in label for label in seen))
        self.assertEqual(seen['low'],4)
        self.assertEqual(seen['max'],4)
