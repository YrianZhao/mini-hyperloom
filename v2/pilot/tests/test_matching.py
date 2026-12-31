import unittest
from mh2.cpu_compare import shared,exposure
from mh2.estimation import matrix
from mh2.cache_budget import tags,order
from collections import Counter

class Matching(unittest.TestCase):
    def test_batch_visibility(self):
        def ticket(label,doc,n,k='P'):
            return dict(ids=[4,5,6]+[doc]*170+[n],slot=label,h='input',kind=k)
        warm=[ticket('W',7,1,'S')]
        a=[ticket('D0',6,0),ticket('D1',6,1),ticket('D2',8,1)]
        b=[ticket('D3',6,2),ticket('U0',3,4,'S'),ticket('D4',8,2)]
        r=exposure([warm,a,b])
        self.assertEqual([q['exposure'] for q in r],['together','together','single','older','urgent','older'])
        self.assertEqual(r[1]['peer_prefix'],173)
        self.assertEqual(r[1]['prior_prefix'],3)
        self.assertEqual(r[2]['prior_prefix'],3)
    def test_exact_prefix(self):
        self.assertEqual(shared([2,1,3],[2,1]),2)
        self.assertEqual(shared([2,1,3],[2,0]),1)
        self.assertEqual(shared([],[]),0)
    def test_scenario(self):
        q=matrix(9)
        self.assertEqual((q['cold_starts'],q['batches'],q['API_calls']),(1302,5376,13743))
        self.assertEqual(q['low']['tokens'],63217800)
        self.assertAlmostEqual(q['high']['serial_h'],319.4317,places=4)
    def test_counterbalance(self):
        self.assertEqual(Counter((x[0],x[-4:]) for x in tags()),{(e,c):2 for e in 'sv' for c in ('3840','5376')})
        self.assertEqual(len(set(order())),48)

if __name__=='__main__':unittest.main()
