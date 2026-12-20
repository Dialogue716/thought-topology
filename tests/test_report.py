"""Reproduction checks. No model or receipt files are needed."""
from collections import Counter
import json
from itertools import product
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import reproduce
from analysis import commitment, pooled_sources as pooled
from analysis.scan_commitment import extract, load_vocabulary, locate, scan_bytes, scan_digits


class ExactTests(unittest.TestCase):
    def test_signs_match_enumeration(self):
        for row in ([0,0], [1.0, -0.5, -0.25, 0.5, 0.0], [-2, 4, 1, 1]):
            all_sums = [sum(s*v for s,v in zip(signs,row)) for signs in product((-1,1), repeat=len(row))]
            expected = sum(abs(v) >= abs(sum(row)) for v in all_sums) / len(all_sums)
            self.assertEqual(pooled.sign_flip(row), expected)

    def test_discrete_boundaries(self):
        net = [1,0,1,-1]
        totals = sorted(sum(draw)*100/16 for draw in product(net, repeat=len(net)))
        q = [totals[(len(totals)*k-1)//40] for k in (1,39)]
        self.assertEqual(pooled.discrete_bounds(net, 16), q)

    def test_cutoff_is_later_than_stop_even_when_token_count_matches(self):
        stop, cut = dict(finish="stop", output_tokens=5), dict(finish="length", output_tokens=5)
        rows = [("a", dict(BF=stop,B0=cut)), ("a", dict(BF=cut,B0=cut)), ("b", dict(BF=cut,B0=stop))]
        x = pooled.ending(rows)
        self.assertEqual([x[k] for k in ("earlier","later","tied","sources")], [1,1,1,2])
        self.assertEqual(x["p"], 1)

    def test_tie_rounding(self):
        self.assertEqual(reproduce.fmt(3.125), "3.13")
        self.assertEqual(reproduce.fmt(-9.375), "-9.38")


class RawScanTests(unittest.TestCase):
    def test_first_match_counts_utf8_tokens_and_keeps_stop_in_length(self):
        tokens = [b"\xce", b"\xb1 = ", b"1", b"7", b"\nFINAL = 17", b"<|im_end|>"]
        self.assertEqual(scan_bytes(tokens,17,"stop"), (1,4))

    def test_final_line_excluded_unless_cut_off(self):
        tokens = [b"work\n", b"FINAL = 17"]
        self.assertEqual(scan_bytes(tokens,17,"stop"), (1,None))
        self.assertEqual(scan_bytes(tokens,17,"length"), (0,2))
        self.assertEqual(scan_bytes(tokens + [b"\nFINAL = 17"],17,"stop"), (0,2))

    def test_known_false_negatives(self):
        for suffix in (".", ",", "1", "/2"):
            self.assertEqual(locate("total: 17"+suffix,17,"length"), (0,None))
        self.assertEqual(scan_bytes([b"Total: $\\boxed{", b"17", b"}$"],17,"length"), (0,2))

    def test_digit_alignment_rejects_disagreement_after_match_or_without_match(self):
        self.assertEqual(scan_digits("5 + 2 = 7\nFINAL = 7", [20,1,17,2,22,3,22],7,"stop"), (1,5,4))
        with self.assertRaises(ValueError):
            scan_digits("5 + 2 = 7\nFINAL = 7", [20,1,17,2,22,3,23],7,"stop")
        with self.assertRaises(ValueError):
            scan_digits("3", [19],7,"length")

    def test_vocabulary_and_extraction(self):
        with tempfile.TemporaryDirectory() as folder:
            v = Path(folder)/"tokenizer.json"
            v.write_text(json.dumps({"model":{"vocab":{"a":0, "Ġ":1,"Ċ":2}}}), encoding="utf-8")
            tok = load_vocabulary(v)
            self.assertEqual([tok[i] for i in range(3)], [b"a",b" ",b"\n"])
            v = Path(folder)/"sample.tiktoken"
            v.write_bytes(b"YQ== 0\nIA== 1\nCg== 2\n")
            self.assertEqual(load_vocabulary(v),tok)
        event = dict(family=0, round=0, replicate=0, role="BF")
        response = dict(ids=[1,24,2,24], finish="stop", text="=9\nFINAL = 9")
        receipts = {"i000.json":dict(data=dict(ask=dict(event=event))),
                    "o000.json":dict(data=dict(response=response))}
        gold = [dict(near=True, gb=9)]
        saved = [dict(event, hit=1, output_tokens=4, finish="stop")]
        vocab = {1:b"=",2:b"\nFINAL = ",24:b"9"}
        rows, count = extract(receipts, gold, saved, vocab)
        self.assertEqual(rows[0]["first"],2)
        self.assertEqual(count,2)
        self.assertFalse(set(rows[0]) & {"text","tokens","ids"})
        saved[0]["hit"] = 0
        with self.assertRaises(ValueError):
            extract(receipts, gold, saved, vocab)


class ReproductionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tables, cls.summary = reproduce.calculate()

    def test_amendment_and_counts(self):
        data = json.loads((reproduce.DATA/"ac27.json").read_bytes())
        self.assertEqual(data["collection"]["inference_sessions"], [92,84])
        r = data["events"][91]
        self.assertEqual((r["role"],r["hit"],r["finish"]), ("B0",0,"length"))
        totals = self.tables["table5_resources"][-1]
        self.assertEqual((totals["calls"], totals["input_tokens"], totals["output_tokens"], totals["seconds"]),
                         (792,216527,617622,"22077.84"))

    def test_pool_keeps_both_original_and_expanded_denominators(self):
        r = self.tables["table4_sources"][-1]
        self.assertEqual([r[k] for k in ("n","A","B0","BF","fork","pass","n_full","B0_full","BF_full")],
                         [96,84,57,67,54,60,192,99,112])
        p = self.tables["pooling"][0]
        self.assertAlmostEqual(p["estimate_pp"], 7.291666666667)
        self.assertNotAlmostEqual(p["raw_pp"],p["estimate_pp"])
        self.assertEqual(p["p"], 0.08740234375)

    def test_ac31_exploratory_sensitivity(self):
        primary,secondary,_ = self.tables["ac31_pairs"]
        self.assertEqual((primary["upper_pp"],primary["exact_upper_pp"]), (29.6875,28.125))
        self.assertEqual(secondary["upper_pp"],15.625)
        tails = self.tables["figure2_tails"]
        self.assertEqual(Counter(x["arm"] for x in tails), {"B0":28, "BL":22, "BF":30})
        self.assertEqual([x["median_tail"] for x in self.tables["figure2_outcomes"][:3]], [22.5,32.5,8])
        both = [x for x in self.tables["tail_contrasts"] if not x["excluded"]]
        self.assertEqual([(x["n"],x["median_tail"],x["sum_tail"]) for x in both],
                         [(22,-6,-3648),(25,-2,-2872)])

    def test_match_join_rejects_misalignment(self):
        records,events,tasks = (json.loads((reproduce.DATA/file).read_bytes()) for file in
                              ("commit_records.json","ac31.json","ac27.json"))
        for bad in ({"first":0},{"first":records[0]["L"]+1},{"n":17},{"hit":1-records[0]["hit"]}):
            with self.assertRaises(ValueError):
                commitment.join(events["events"], [dict(records[0],**bad)]+records[1:], tasks["tasks"])

    def test_policy_replay(self):
        head = self.summary["policy"]
        self.assertAlmostEqual(head["head_minus_model_pp"], head["rate_pp"]+head["allocation_pp"])
        self.assertLess(head["movement_bound_pp"], head["threshold_pp"])
        self.assertEqual(head["unequal_rewards"],3)
        self.assertEqual(self.tables["table3_policies"][3]["joint_pct"],"34.3793")


if __name__ == "__main__":
    unittest.main()
