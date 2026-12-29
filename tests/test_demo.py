import unittest

from mini_hyperloom.demo import in_source, source_diagnostic
from mini_hyperloom.graphs.quality import questions


class SupportAuditTests(unittest.TestCase):
    def test_whole_number_only(self):
        self.assertTrue(in_source("Ticket 00100", "00100"))
        self.assertFalse(in_source("Ticket 00100", "100"))
        self.assertFalse(in_source("Ticket 01000", "0100"))

    def test_distractor_is_not_a_proof(self):
        items = questions("fresh")
        replies = [c["target"] for c in items]
        replies[1] = "88790"
        self.assertTrue(in_source(items[1]["prompt"], replies[1]))
        self.assertNotEqual(items[1]["target"], replies[1])
        row = {"mode": "final", "answers": {"fresh": replies}}
        d = source_diagnostic([row])
        self.assertEqual((d["kept"], d["correct_kept"]), (32, 31))
