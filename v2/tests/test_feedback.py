import copy,itertools,unittest,json
from collections import Counter
from mh2.episode import Episode,pack
from mh2.agency import Session
from mh2.fixture import fake_call,fake_bank
from mh2.chance import probabilities,expectation
from mh2.common import rng

class Feedback(unittest.TestCase):
    def test_timing(self):
        ep=Episode(fake_bank(),'shared',budget=2)
        a,b=Session(ep,'adaptive'),Session(ep,'delayed')
        for i,cid in enumerate(ep.points[:2]):
            r=fake_call('measure',id=cid,focus='tail',expect='down')
            x=a.advance(r,False)
            y=b.advance(r,False)
            self.assertEqual(x['unlocked'],y['unlocked'])
            self.assertEqual(x['feedback'],y['feedback'])
            self.assertEqual(a.dialog[-1]['content'],pack(ep.visible[cid]))
            self.assertEqual(json.loads(b.dialog[-1]['content']),dict(id=cid,pending=True))
            self.assertNotIn(pack(ep.visible[cid]),pack(b.dialog))
            self.assertNotIn(pack(ep.visible[cid]),'\n'.join(m['content'] for m in b.dialog))
        cmd,msgs,tools=b.prepare()
        self.assertEqual(cmd,'submit')
        self.assertEqual(a.prepare()[2],tools)
        for cid in ep.points[:2]:
            self.assertIn(pack(ep.visible[cid]),msgs[-1]['content'])
        self.assertNotIn(pack(ep.visible[ep.points[2]]),msgs[-1]['content'])
        for s in (a,b):
            s.advance(fake_call('submit',id=ep.points[0]),False)
            self.assertTrue(s.done)
        self.assertEqual(a.proposal,b.proposal)

    def test_invalid(self):
        ep=Episode(fake_bank(),'shared',budget=2)
        s=Session(ep,'delayed')
        for _ in range(2):s.advance(fake_call('measure',id='B',focus='client',expect='flat'),False)
        self.assertEqual(s.seen,[])
        self.assertIn('已测结果 []',s.prepare()[1][-1]['content'])
        self.assertEqual(s.prepare()[2][0]['function']['parameters']['properties']['id']['enum'],['B'])

    def test_counting(self):
        # Cross-check the combinatorial formula by full enumeration, including
        # eligibility, exact ties, and no qualified action.
        ep=Episode(fake_bank(),'shared',budget=3)
        ep.points=ep.points[:8]
        r=rng('uniform-check')
        for rep in range(36):
            for p in ['B']+ep.points:
                ep.score[p].update(ok=bool(rep and r.randrange(2)),G=r.choice([1,2,3]),max_tail=r.choice([4,5]))
            for k in range(1,9):
                brute=Counter(ep.best(ids) for ids in itertools.combinations(ep.points,k))
                actual,denom=probabilities(ep,k)
                self.assertEqual(brute,Counter(actual))
                self.assertEqual(sum(brute.values()),denom)

if __name__=='__main__':unittest.main()
