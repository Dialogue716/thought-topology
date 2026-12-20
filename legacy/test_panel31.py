"""Public table checks independent of the collection environment."""
from collections import Counter
from copy import deepcopy
import hashlib
from pathlib import Path
import random
import sys
import unittest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import analysis31
from dataset import read
import panel31


class TestPublicPanel(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = panel31.load()
        cls.report = analysis31.analyze(cls.rows)
        cls.keys = [str(t["gb"]) for t in read(27)[0]["tasks"]]

    def test_frozen_modules(self):
        for name, digest in (
            ("analysis31.py", "a7197e19ef35e77f33cc41f9144caa0eda55aed2986eb084c169f3788caeff1b"),
            ("scoring.py", "bebd53195928f01b4cbdf7c6b08340e49f3c23a6f4e917fe2f859d5a7a43145b"),
        ):
            self.assertEqual(hashlib.sha256((HERE / name).read_bytes()).hexdigest(), digest)

    def test_strict_envelope(self):
        for raw in ('{"events": [], "events": []}', '{"events": [{"key": 0, "key": 0}]}',
                    '[]', '{"events": [], "extra": "text"}', '{"rows": []}'):
            with self.assertRaises(ValueError):
                panel31.decode(raw)
        for extra in ("text", "ids", "inputs"):
            rows = deepcopy(self.rows)
            rows[0][extra] = ""
            with self.assertRaisesRegex(ValueError, "fields"):
                panel31.check(rows)
        rows = deepcopy(self.rows)
        rows[0].pop("value")
        with self.assertRaisesRegex(ValueError, "fields"):
            panel31.check(rows)

    def test_schedule_enforced_even_when_paired(self):
        rows = deepcopy(self.rows)
        for i in range(3):
            rows[i]["seed"], rows[i+3]["seed"] = rows[i+3]["seed"], rows[i]["seed"]
        analysis31.validate(rows)
        with self.assertRaisesRegex(ValueError, "frozen schedule"):
            panel31.check(rows)

    def test_input_lengths(self):
        for role in ("B0", "BL", "BF"):
            rows = deepcopy(self.rows)
            next(r for r in rows if r["role"] == role)["input_tokens"] += 1
            with self.assertRaisesRegex(ValueError, "length"):
                panel31.check(rows)
        rows = deepcopy(self.rows)
        for row in rows:
            if row["role"] == "BL":
                row["input_tokens"] += 1
        with self.assertRaisesRegex(ValueError, "input totals"):
            panel31.check(rows)

    def test_key_and_value_types(self):
        rows = deepcopy(self.rows)
        first = rows[0]
        key = self.keys[first["family"]]
        for value, hit in [(key, 0), (str(int(key)+1), 1), (int(key), 1)]:
            first.update(value=value, valid=True, hit=hit, finish="stop")
            with self.assertRaisesRegex(ValueError, "terminal vs key"):
                panel31.check(rows)

    def test_outcomes_from_extracted_integers(self):
        # Direct counts ignore the saved hit flags.
        for role, arm in self.report["arms"].items():
            counts = Counter()
            for row in self.rows:
                if row["role"] != role:
                    continue
                if row["finish"] == "length":
                    counts["length"] += 1
                elif row["value"] is None:
                    counts["format"] += 1
                elif row["value"] == self.keys[row["family"]]:
                    counts["hits"] += 1
                else:
                    counts["wrong"] += 1
            self.assertEqual(sum(counts.values()), 64)
            for field in ("hits", "wrong", "format", "length"):
                self.assertEqual(counts[field], arm[field])

    def test_paired_bootstrap_and_leave_one_out(self):
        # Recount from integer values and interpolate sorted ranks directly.
        totals = [0] * 16
        for row in self.rows:
            f = row["family"]
            if row["value"] == self.keys[f]:
                totals[f] += {"BF": 1, "BL": -1, "B0": 0}[row["role"]]
        p = self.report["primary"]
        self.assertEqual(100 * sum(totals) / 64, p["delta_pp"])
        self.assertEqual([100 * (sum(totals) - t) / 60 for t in totals],
                         [g["leave_out_pp"] for g in self.report["families"]])
        rng = random.Random(3101)
        samples = sorted(sum(rng.choice(totals) for _ in range(16)) * 100 / 64
                         for _ in range(10_000))
        for rank, bound in zip((249.975, 9749.025), p["ci95_pp"], strict=True):
            lo = int(rank)
            self.assertAlmostEqual(samples[lo] + (samples[lo+1]-samples[lo]) * (rank-lo), bound)


if __name__ == "__main__":
    unittest.main()
