from __future__ import annotations
import unittest
from mh2.night_cost import section,aggregate
from mh2.accounting import elapsed,maximum_overlap

class TestAccounting(unittest.TestCase):
    def test_classes(self):
        q={'kind':'actual','catalog':'stress17','split':'test'}
        for tag,group in [('hostxagain-2121-c33','transfer_supplement'),('hostvxrepeat-2121-b','stability_repeat'),
                          ('hostxcheck2-c15','stress')]:
            self.assertEqual(section(tag,q),group)
        self.assertEqual(section('host8probe',dict(q,kind='probe',size='8')),'probe')
        self.assertEqual(section('host8check',dict(q,size='8')),'scale')
    def test_exclude_unstarted(self):
        item=dict(stage='scale',size='8',engine='v',started=1,verified=1,total_s=84,preflight_s=20,cleanup_s=1,worker_s=63)
        skipped=dict(item,started=0,verified=0,total_s=2,preflight_s=1,worker_s=0)
        data=aggregate([skipped,item])[0]
        self.assertEqual([data[k] for k in ('receipts','starts','verified','worker_s','total_s','median_s')],[2,1,1,63,86,84])
        self.assertIsNone(aggregate([skipped])[0]['p95_s'])
    def test_overlap(self):
        seq=[(20,32),(15,24),(30,33),(33,36)]
        self.assertEqual(elapsed(seq),21)
        self.assertEqual(maximum_overlap(seq),2)
