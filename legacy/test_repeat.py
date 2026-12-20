"""Offline negative tests for the matched-run audit."""
from pathlib import Path
import unittest,sys
from unittest.mock import patch
sys.path.insert(0,str(Path(__file__).resolve().parent))
import repeat

class Paired(unittest.TestCase):
    def test_transitions_and_bounds(self):
        d=repeat.analyze()
        self.assertEqual(sum(d['grouped_transitions'].values()),32)
        self.assertEqual(d['grouped_transitions']['same'],1)
        self.assertEqual(d['short_order_changes'],20)
        self.assertEqual(d['opposite_with_order_fixed'],[(5,1),(9,2)])
        self.assertEqual(d['hindsight_extra_proportions'],{'old':1/32,'fresh':2/32,'long':1/32})
        self.assertAlmostEqual(d['observed_absolute_contributions_pp'],0.00730595419912)
    def rejection(self,edit):
        load=repeat.load
        def substitute(name):
            d=load(name)
            if name=='checks.json': edit(d)
            return d
        with patch.object(repeat,'load',substitute):
            with self.assertRaises(ValueError): repeat.paired()
    def test_answer(self):
        self.rejection(lambda obj:obj['solves'][0].update(value='-123'))
    def test_digest(self):
        self.rejection(lambda obj:obj['solves'][-1].update(input_digest='f'*64))
    def test_prefix(self):
        def break_digest(obj):
            i=obj['markers'][0]['long_id']
            obj['solves'][96+i]['first_1536_digest']='a'*64
        self.rejection(break_digest)
    def test_marker(self):
        self.rejection(lambda obj:obj['markers'][1].update(first_marker_end_token=1540))
    def test_missing(self):
        self.rejection(lambda obj:obj['solves'].pop())

if __name__=='__main__': unittest.main()
