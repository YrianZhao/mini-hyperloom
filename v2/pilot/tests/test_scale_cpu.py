import unittest
from mh2.scale_cpu import direction,ratio
from mh2.cpu_paths import diagram
from mh2.host_design import NAMES
from mh2.stress_design import ACTORS
from pathlib import Path
from tempfile import TemporaryDirectory
from xml.etree import ElementTree as ET

class TransferTests(unittest.TestCase):
    def test_time_forecast(self):
        from mh2.scale_budget import allowance
        self.assertEqual(allowance([800.]*6)['nominal_s'],6040)
        self.assertFalse(allowance([250,891])['one_fits'])
        cap=allowance([180,230,331])
        self.assertGreaterEqual(cap['recommended_s'],990+410)
        with self.assertRaises(AssertionError):allowance([100,0])
        with self.assertRaises(AssertionError):allowance([float('inf')])
    def test_directions(self):
        for values,expected in [
            ([.08,.05],'up'),([-.06,-.05],'down'),([.04,-.04],'flat'),([.06,.04],'unstable'),
            ([.06,-.10],'unstable'),([.1,None],'incomplete'),([.1],'incomplete')]:
            self.assertEqual(direction(values),expected)
    def test_correctness_precondition(self):
        mk=lambda c,w:dict(correct=c,wall=w)
        self.assertAlmostEqual(ratio(mk(12,60),mk(12,40)),.5)
        for a,b in [(11,12),(12,11),(11,11)]:self.assertIsNone(ratio(mk(a,60),mk(b,40)))
    def test_plots_show_every_condition(self):
        with TemporaryDirectory() as t:
            for group,flags in [(NAMES,False),(ACTORS,True)]:
                rows=[]
                for actor in group:
                    rows.extend(dict(actor=actor,step=i,search_gain=.001*i,confirmed_gain=0,
                                   submitted_gain=.009,estimated_credits=6.83) for i in range(1,5))
                path=Path(t)/'drawing.svg'
                diagram(path,'v',flags,rows)
                svg=ET.parse(path)
                labels=[x.text for x in svg.iter('{http://www.w3.org/2000/svg}text')]
                for label in ('0.0010','0.0020','0.0030','0.0090','0','6.83'):self.assertEqual(labels.count(label),len(group))

if __name__=='__main__':unittest.main()
