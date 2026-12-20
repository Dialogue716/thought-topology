"""Offline AC28 regression and fault-injection tests. All mutations stay in memory."""
import sys
import unittest
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from protocol28 import schedule
from supplement import load, panel, validate


class AC28(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.result = panel()

    def test_seed_and_order_balance(self):
        jobs, tasks, _ = schedule()
        self.assertEqual(Counter(Counter(j["seed"] for j in jobs).values()), {4: 32})
        for i in range(16):
            a, b = [[j["cell"] for j in jobs if j["family"] == i and j["round"] == f]
                    for f in (0, 1)]
            self.assertEqual(sorted(a), list(range(4)))
            self.assertEqual(a, b[::-1])
        for f in (0, 1):
            for near in (True, False):
                group = [j for j in jobs if j["round"] == f and tasks[j["family"]]["near"] == near]
                pos = Counter((j["cell"], j["slot"]) for j in group)
                adj = Counter((a["cell"], b["cell"]) for a, b in zip(group, group[1:])
                              if a["slot"] != 3)
                self.assertEqual(Counter(pos.values()), {2: 16})
                self.assertEqual(Counter(adj.values()), {2: 12})

    def test_cell_counts(self):
        cells = self.result["cells"]
        self.assertEqual([c["hits"] for c in cells], [14, 16, 14, 17])
        self.assertEqual([c["length"] for c in cells], [18, 16, 17, 14])
        self.assertEqual([c["wrong"] for c in cells], [0, 0, 1, 1])
        self.assertEqual(sum(c["format"] for c in cells), 0)
        self.assertEqual(self.result["wins"], {"1536": dict(BF=3, B0=3, tie=26),
                                               "2048": dict(BF=2, B0=1, tie=29)})

    def test_family_effects(self):
        r = self.result
        self.assertEqual([r["short_gap_pp"], r["long_gap_pp"], r["interaction_pp"]],
                         [0, 3.125, 3.125])
        self.assertEqual(r["interval_pp"], [0, 9.375])
        self.assertEqual(r["leave_one_out_pp"], [0, 100 / 30])
        self.assertEqual([f["family"] for f in r["families"] if f["leave_out_pp"] == 0], [5])

    def test_prefix_accounting(self):
        self.assertEqual(self.result["prefix_matches"], 64)
        for role, hits in [("B0", 2), ("BF", 3)]:
            arm = self.result["arms"][role]
            self.assertEqual([arm[k] for k in ("added", "lost", "late_hit", "trajectory_component")],
                             [hits, 0, hits, 0])

    def test_costs(self):
        c = self.result["costs"]
        self.assertEqual([c[k] for k in ("calls", "input_tokens", "output_tokens",
                                         "max_collection_output", "max_action_output")],
                         [128, 35924, 170219, 229376, 2433])
        self.assertAlmostEqual(c["call_seconds"], 6126.388320279)
        self.assertEqual(c["long_minus_short"]["output_tokens"], 16645)
        self.assertAlmostEqual(c["long_minus_short"]["seconds"], 608.739029555)

    def test_missing_or_duplicate(self):
        data = load()
        data["events"].pop()
        with self.assertRaises(ValueError):
            validate(data)
        data["events"].append(data["events"][0])
        with self.assertRaises(ValueError):
            validate(data)

    def test_protocol_drift(self):
        data = load()
        data["settings"]["sampling"]["top_p"] = 1
        with self.assertRaises(ValueError):
            validate(data)
        for field in ("seed", "cap", "family", "cell", "round", "input_tokens"):
            with self.subTest(field=field):
                data = load()
                data["events"][1][field] += 1
                with self.assertRaises(ValueError):
                    validate(data)

    def test_bad_measurement(self):
        for field, value in [("hit", 1), ("valid", True), ("output_tokens", 1535),
                             ("seconds", float("nan")), ("seconds", -1), ("text", "extra")]:
            with self.subTest(field=field):
                data = load()
                row = next(e for e in data["events"] if e["finish"] == "length")
                row[field] = value
                with self.assertRaises(ValueError):
                    validate(data)

    def test_prefix_consistency(self):
        data = load()
        short = next(e for e in data["events"] if e["cap"] == 1536 and e["hit"])
        long = next(e for e in data["events"] if e["cap"] == 2048 and
                    all(e[k] == short[k] for k in ("family", "round", "role")))
        long["hit"] = 0
        with self.assertRaises(ValueError):
            validate(data)
        # A reported prefix mismatch alone would not exclude an observation.
        long["same_prefix"] = False
        self.assertEqual(len(validate(data)[2]), 128)
        del long["same_prefix"]
        with self.assertRaises(ValueError):
            validate(data)


if __name__ == "__main__":
    unittest.main()
