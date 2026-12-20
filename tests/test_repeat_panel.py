"""Fixed checks on the scope and interpretation of RX34."""
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from analysis import repeat_panel as rx


class RepeatTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with tempfile.TemporaryDirectory() as temp:
            stage = Path(temp)
            cls.card, cls.tests, cls.last = rx.run(stage)
            cls.analysis = json.loads((stage/"rx34_analysis.json").read_bytes())

    def test_matched_counts(self):
        self.assertEqual(self.card["run"]["calls"], 720)
        self.assertEqual([(t["ahead"], t["behind"], t["tied"]) for t in self.tests],
                         [(121, 54, 81), (52, 18, 186), (40, 13, 155)])
        self.assertEqual([(t["blocks"], t["a_hits"], t["b_hits"]) for t in self.tests],
                         [(256, 149, 115), (256, 149, 115), (208, 121, 94)])
        self.assertTrue(all(0 < t["p"] <= t["p_holm"] < 0.05 for t in self.tests))

    def test_different_populations_and_trajectory_changes(self):
        rows = rx.budget_rows(self.analysis)
        self.assertEqual(len(rows), 33)
        for t, panel in [(1536, [(149,115), (121,105), (121,94)]),
                         (4096, [(207,207), (168,173), (168,168)])]:
            self.assertEqual([(r["first_correct"], r["second_correct"])
                              for r in rows if r["budget"] == t], panel)
        for key, count in [("bf_b0_all_pairs", 27), ("bf_bl", 26)]:
            self.assertEqual((self.last[key]["a_only"], self.last[key]["b_only"]), (count, count))

    def test_own_agreement_is_distinct_from_answer_quality(self):
        review = json.loads(rx.SUMMARY.read_bytes())["review"]
        rows = rx.probe_rows(review, self.analysis)
        self.assertEqual([(r["requests"],r["strict_correct"],r["no_integer"]) for r in rows],
                         [(604,582,0), (335,160,16), (105,45,4)])
        self.assertEqual(rows[0]["own_agreement"], 604)
        self.assertEqual(self.analysis["forced"]["late_finishers"]["forced_equals_later_own"], 133)
        self.assertEqual(self.analysis["forced"]["late_finishers"]["n"], 226)

    def test_incomplete_readouts_cannot_enter_probe_table(self):
        with self.assertRaises(ValueError):
            rx.probe_rows({}, {"forced":{"usable":False}})


if __name__ == "__main__":
    unittest.main()
