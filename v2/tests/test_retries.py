import unittest
from unittest.mock import patch
from pools import interruptions,balance

class Retries(unittest.TestCase):
    def evaluate(self,replies):
        path="api/agent/s8a/placeholder.jsonl"
        cell=dict(tag="s8a",phase="batch",model="glm-5.4",effort="high",expected=1)
        def take(p):
            if p.name=="decisions.jsonl":return [dict(pool='B',t=1)]
            return [dict(step=1,response=dict(model="glm-5.4",actual="glm-5.4",utc="2026-12-30T04:01:00+00:00",seconds=100.,input_hash=key,status=s)) for s,key in replies]
        with patch('pools.expected',return_value={path:cell}),patch('pools.lines',side_effect=take):
            return interruptions(strict=True)
    def test_resume(self):
        errors,missing=self.evaluate([(429,"first"),(None,"first"),(200,"first")])
        self.assertEqual(missing,{})
        self.assertEqual([r['resumed_line'] for r in errors],[3,3])
    def test_exhaustion(self):
        errors,missing=self.evaluate([(None,"first")]*3)
        self.assertEqual(len(missing),1)
        self.assertTrue(all(z['disposition']=='exhausted' for z in errors))
    def test_refuse_changed_task_or_fourth_attempt(self):
        with self.assertRaises(AssertionError):self.evaluate([(None,"wrong"),(200,"right")])
        with self.assertRaises(AssertionError):self.evaluate([(None,"x")]*3+[(200,"x")])
        with self.assertRaises(AssertionError):self.evaluate([(None,"x")])
        with self.assertRaises(AssertionError):self.evaluate([(200,"x"),(200,"x")])

class AccountDistribution(unittest.TestCase):
    def setUp(self):
        self.cells={key:dict(tag=tag,expected=1,model='m',mode='adaptive',effort='low')
                    for key,tag in [('A','v8a'),('B','s8a'),('pilot','p4a')]}
        def response(path,ok,earlier):
            return dict(path=path,pool='A' if path=='pilot' else path,valid_response=int(ok),
                  period='earlier' if earlier else 'dual',finish='ok',duplicate_receipt=False,
                  total=1 if ok else None,prompt=1,completion=0,reasoning=0,cached=0,
                  est_credits=0.1 if ok else None,seconds=1)
        self.history=[response('pilot',True,True),response('A',True,True),
                      response('B',False,False),response('B',True,False)]

    def test_fair_with_unequal_attempts(self):
        row,=balance(self.cells,self.history,True)
        self.assertEqual(row['A_success'],row['B_success'])
        self.assertEqual(row['A_earlier_success'],1)
        self.assertEqual(row['A_dual_success'],0)
        self.assertEqual(row['B_dual_success'],1)
        self.assertEqual(row['B_attempts'],2)
        self.assertEqual(row['B_unknown_usage'],1)

    def test_reject_counting_attempts_as_success_or_misrouting(self):
        self.assertEqual(balance(self.cells,self.history[:-1])[0]['B_success'],0)
        with self.assertRaises(AssertionError):balance(self.cells,self.history[:-1],True)
        other=self.history[:-1]+[dict(self.history[-1],pool='A')]
        with self.assertRaises(AssertionError):balance(self.cells,other)
        self.cells['B']['effort']='max'
        with self.assertRaises(AssertionError):balance(self.cells,self.history)
