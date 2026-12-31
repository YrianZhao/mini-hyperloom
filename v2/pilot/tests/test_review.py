import copy,unittest,tempfile,os
from pathlib import Path
from collections import Counter
from mh2.common import *
from mh2.stage import compact
from mh2.accounting import maximum_overlap,elapsed
from mh2.replay_report import expense,bounded
from mh2.episode import Episode
from mh2.fixture import fake_bank
from mh2.diagnosis import distance as profile_distance
from mh2.chance import expectation
from mh2.sensitivity import schedule
from mh2.client import verify_effective
from mh2.engine import options
from mh2.measure import export,check_receipt

class Accounting(unittest.TestCase):
    def test_union(self):
        intervals=[(80,120),(3,4),(2,5),(4,6),(7,9),(80,120),(80,120),(120,130)]
        self.assertEqual(maximum_overlap(intervals),3)
        self.assertEqual(elapsed(intervals),56)
        self.assertEqual(maximum_overlap([(0,1),(1,2)]),1)
        self.assertEqual(maximum_overlap([]),0)
        self.assertEqual(elapsed([]),0)
    def test_unknown_cost(self):
        self.assertIsNone(expense([{'response':{}}]))
        self.assertIsNone(expense([]))
        x=Episode(fake_bank(),'shared',budget=3)
        a,b,c=bounded(x,x,x.points[:3],[1,None,2],5)
        self.assertEqual(a,1)
        self.assertEqual(b,x.best(x.points[:1]))
    def test_random(self):
        ep=Episode(fake_bank(),'docs')
        e,w=expectation(ep,ep,6)
        self.assertEqual(sum(x['subsets'] for x in w),math.comb(24,6))
        self.assertAlmostEqual(sum(r['probability'] for r in w),1)
        self.assertGreaterEqual(e['hit_probability'],e['retained_probability'])
        self.assertLessEqual(e['gain_expectation'],e['oracle'])
    def test_sensitivity_design(self):
        inputs=[{'id':str(i)} for i in range(82)]
        x=schedule(inputs)
        self.assertEqual(x,schedule(inputs))
        self.assertEqual(Counter(y[2] for y in x),{3600:246,7200:246})
        for i in range(0,492,6):
            self.assertEqual(len(set(y[0] for y in x[i:i+6])),1)
    def test_corrupt(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)
            (p/'batch').write_bytes(b'123')
            write(p/'receipt.json',{'batch':digest(b'123')})
            check_receipt(p)
            (p/'batch').write_bytes(b'124')
            with self.assertRaises(AssertionError):check_receipt(p)
    def test_private_pack_content(self):
        import gzip
        from mh2.review import check_payload
        sample=b'0'*32+b'.'+b'z'*14
        with self.assertRaises(ValueError):check_payload(Path('log.json'),sample)
        with self.assertRaises(ValueError):check_payload(Path('packet.gz'),gzip.compress(sample))
        with self.assertRaises(gzip.BadGzipFile):check_payload(Path('packet.gz'),b'bad')
        check_payload(Path('packet.gz'),gzip.compress(b'normal'))
    def test_strict_file_list(self):
        from mh2.review import compare_reports
        with tempfile.TemporaryDirectory() as tmp:
            a,b=Path(tmp)/'a',Path(tmp)/'b'
            for folder in (a,b):
                folder.mkdir()
                (folder/'score.csv').write_bytes(b'ok')
            self.assertEqual(compare_reports(a,b),1)
            (a/'unreplayed.csv').write_bytes(b'stale')
            with self.assertRaises(ValueError):compare_reports(a,b)
            with self.assertRaises(ValueError):compare_reports(b,a)
            (b/'unreplayed.csv').write_bytes(b'fresh')
            with self.assertRaises(ValueError):compare_reports(a,b)
    def test_compact(self):
        pts=set(compact())
        self.assertEqual(len(pts),16)
        self.assertTrue({(4,2),(1,1),(0,0)}<=pts)
    def test_wrapper(self):
        for e in ['v','s']:
            for p,(seq,pref,cache) in PROFILES.items():
                job=dict(engine=e,size='8',profile=p)
                module,cmd=options(job,31250)
                self.assertIn('127.0.0.1',cmd)
                self.assertIn(str(31250),cmd)
                self.assertFalse(any('key' in k for k in cmd))
                self.assertIn('--enforce-eager' if e=='v' else '--disable-cuda-graph',cmd)
                self.assertIn(str(seq),cmd);self.assertIn(str(pref),cmd)
                rec=dict(seq=seq,prefill=pref,cache=cache,eager=True,fraction=.70,tp=1,
                         maxlen=5120,version=VERSIONS[e],dtype='bfloat16',chunked=True)
                self.assertTrue(verify_effective(job,rec))
                with self.assertRaises(RuntimeError):verify_effective(job,dict(rec,cache=not cache))

if __name__=='__main__':unittest.main()
