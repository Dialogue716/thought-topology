"""Synthetic AC31 regression tests. No inference, historical outputs or file writes."""
import json
import random
import sys
import unittest
from itertools import permutations, product
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analysis31 import analyze, bootstrap, load_rows, validate


def fixture():
    # Reverse family order and cycle the six role orders to test key-based pairing.
    rows = []
    orders = list(permutations(("B0", "BL", "BF")))
    for block, (f, r, rep) in enumerate(product(reversed(range(16)), range(2), range(2))):
        correct = {0: {"BF"}, 1: {"B0", "BF"}, 2: {"BL"}, 3: {"BF"} if rep else set(),
                   4: {"B0", "BL", "BF"}}.get(f, set())
        for pos, role in enumerate(orders[block % 6]):
            length = f == 1 and role == "BL"
            valid = not length and not (f == 2 and role == "BF")
            hit = int(role in correct)
            rows.append(dict(index=len(rows), block=block, position=pos, family=f, round=r,
                             replicate=rep, role=role, seed=100 + block, cap=1536,
                             input_tokens={"B0": 100, "BL": 112, "BF": 400}[role],
                             output_tokens=1536 if length else 256, seconds=1.25,
                             finish="length" if length else "stop", valid=valid, hit=hit,
                             value=str(hit) if valid else None))
    return rows


class Analysis31(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.report = analyze(fixture())

    def test_unconditional_differences(self):
        p = self.report["primary"]
        self.assertEqual([p[k] for k in ("left", "right", "n", "left_only", "right_only",
                                         "both", "neither", "ties", "net_hits", "delta_pp")],
                         ["BF", "BL", 64, 10, 4, 4, 46, 50, 6, 9.375])
        self.assertEqual(self.report["secondary"]["BF_minus_B0"]["delta_pp"], 9.375)
        self.assertEqual(self.report["secondary"]["BL_minus_B0"]["delta_pp"], 0)
        self.assertEqual(p["ci95_pp"], [-12.5, 31.25])

    def test_validity_decomposition(self):
        p = self.report["primary"]
        parts = p["by_validity"]
        self.assertEqual(p["validity"]["delta_pp"], 0)
        self.assertEqual({k: (v["n"], v["contribution_pp"]) for k, v in parts.items()},
                         dict(both=(56, 9.375), left_only=(4, 6.25),
                              right_only=(4, -6.25), neither=(0, 0)))
        self.assertEqual(sum(v["contribution_pp"] for v in parts.values()), p["delta_pp"])

    def test_errors_and_costs(self):
        arms = self.report["arms"]
        for k, expected in [("B0", [8, 64, 56, 0, 0]), ("BL", [8, 60, 52, 4, 0]),
                            ("BF", [14, 60, 46, 0, 4])]:
            self.assertEqual([arms[k][x] for x in ("hits", "valid", "wrong", "length", "format")],
                             expected)
        self.assertEqual(arms["BL"]["mean_output_tokens"], 336)
        self.assertEqual(arms["BF"]["mean_input_tokens"], 400)
        self.assertEqual(arms["B0"]["mean_seconds"], 1.25)
        costs = self.report["costs"]
        self.assertEqual([costs[k] for k in ("n", "input_tokens", "output_tokens", "seconds",
                                             "max_output_tokens")],
                         [192, 64 * 612, 192 * 256 + 4 * 1280, 240, 294912])

    def test_three_way(self):
        t = self.report["three_way"]
        self.assertEqual(t["sole_wins"], dict(B0=0, BL=4, BF=6))
        self.assertEqual([t[k] for k in ("ties", "two_hit_ties", "all_hit", "none_hit")],
                         [54, 4, 4, 46])
        self.assertEqual(t["hit_patterns"]["101"], 4)
        self.assertEqual(sum(t["hit_patterns"].values()), 64)

    def test_family_and_replicate_sensitivity(self):
        r = self.report
        self.assertEqual([g["net_hits"] for g in r["families"]], [4, 4, -4, 2] + [0] * 12)
        self.assertEqual(r["leave_one_out_pp"], [200 / 60, 1000 / 60])
        self.assertEqual([g["delta_pp"] for g in r["by_replicate"]], [6.25, 12.5])
        self.assertEqual([g["delta_pp"] for g in r["by_round"]], [9.375, 9.375])

    def test_seed_and_interpolation(self):
        # The upper cut lies 0.025 of the way from 20 to 21 net hits out of 64.
        net = [-1, 0, -3, 2, 3, -2, -3, -3, -4, 2, 4, 0, -4, -1, 4, 4]
        state = random.getstate()
        self.assertEqual(bootstrap(net), [-37.5, 31.2890625])
        self.assertEqual(random.getstate(), state)

    def test_all_invalid_are_misses(self):
        rows = fixture()
        for row in rows:
            row.update(valid=False, hit=0)
            row.pop("value")
        r = analyze(rows)
        self.assertEqual(r["primary"]["ci95_pp"], [0, 0])
        self.assertEqual(r["primary"]["by_validity"]["neither"]["n"], 64)
        self.assertEqual(r["three_way"]["none_hit"], 64)

    def test_json_and_jsonl(self):
        rows = fixture()
        for obj in (rows, {"events": rows}, {"rows": rows, "status": "complete"}):
            self.assertEqual(load_rows(json.dumps(obj)), rows)
        self.assertEqual(load_rows("\n".join(map(json.dumps, rows))), rows)
        with self.assertRaises(ValueError):
            load_rows(json.dumps(dict(status="interrupted", events=rows)))

    def test_incomplete_or_misaligned(self):
        rows = fixture()
        for damaged in (rows[:-1], rows + rows[:1], rows[::-1]):
            with self.assertRaises(ValueError):
                analyze(damaged)
        for field, value in [("index", 0), ("position", 0), ("block", 1), ("family", 0),
                             ("round", 1), ("replicate", 1), ("seed", 101), ("cap", 2048),
                             ("role", "B0"), ("role", "A"), ("family", True)]:
            with self.subTest(field=field), self.assertRaises(ValueError):
                altered = fixture()
                altered[1][field] = value
                validate(altered)
        for field, value in [("seed", 100), ("replicate", 0)]:
            with self.subTest(field=field), self.assertRaises(ValueError):
                altered = fixture()
                for row in altered[3:6]:
                    row[field] = value
                validate(altered)

    def test_bad_grades_or_costs(self):
        for field, value in [("valid", True), ("hit", 1), ("hit", False), ("finish", "error"),
                             ("output_tokens", 1535), ("output_tokens", 1537), ("input_tokens", 0),
                             ("seconds", float("nan")), ("seconds", -1), ("value", "3")]:
            with self.subTest(field=field), self.assertRaises(ValueError):
                altered = fixture()
                row = next(r for r in altered if r["finish"] == "length")
                row[field] = value
                validate(altered)


if __name__ == "__main__":
    unittest.main()
