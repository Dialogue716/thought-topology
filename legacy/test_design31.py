"""Offline AC31 design checks. No private histories or tokenizer needed."""
from collections import Counter, defaultdict
import hashlib
from itertools import combinations, permutations, product
import json
from pathlib import Path
import sys
import unittest


ROOT = Path(__file__).resolve().parent
DATA = ROOT.parent / "data"
sys.path.insert(0, str(ROOT))
import design31
import protocol


ARMS = ("B0", "BL", "BF")
KEYS = set("index family round replicate role cap seed position block".split())
SHA = "ee240f6e6f051acfc69a16893845e85bea3a8231c9a910f067bb1b2a623f2dec"


def panel(n):
    return json.loads((DATA / f"ac{n}.json").read_bytes())


def positions(orders):
    return Counter((role, i) for order in orders for i, role in enumerate(order))


class TestDesign(unittest.TestCase):
    def test_schedule(self):
        events = design31.schedule()
        self.assertEqual(len(events), 192)
        blob = json.dumps(events, sort_keys=True, separators=(",", ":")).encode("ascii")
        self.assertEqual(hashlib.sha256(blob).hexdigest(), SHA)
        old = [e["seed"] for n in range(25, 29) for e in panel(n)["events"]]
        self.assertEqual(len(old), 600)
        units, seeds = set(), set()
        by_rep, by_family = defaultdict(list), defaultdict(set)
        for b in range(64):
            group = events[3*b:3*b+3]
            first = group[0]
            unit = first["family"], first["round"], first["replicate"]
            units.add(unit)
            seed = first["seed"]
            self.assertTrue(0 < seed < 2**31)
            seeds.add(seed)
            order = tuple(e["role"] for e in group)
            self.assertCountEqual(order, ARMS)
            by_rep[unit[2]].append(order)
            by_family[unit[0]].add(order)
            for p, e in enumerate(group):
                self.assertEqual(set(e), KEYS)
                self.assertTrue(all(type(e[k]) is int for k in KEYS - {"role"}))
                self.assertEqual((e["index"], e["block"], e["position"]), (3*b+p, b, p))
                self.assertEqual((e["family"], e["round"], e["replicate"]), unit)
                self.assertEqual((e["seed"], e["cap"]), (seed, 1536))
                self.assertEqual(protocol.spec_for(e)["max_tokens"], 1536)
        self.assertEqual(len(seeds), 64)
        self.assertTrue(seeds.isdisjoint(old))
        self.assertEqual(units, set(product(range(16), range(2), range(2))))
        self.assertEqual({len(v) for v in by_family.values()}, {4})
        for rep in (0, 1):
            self.assertCountEqual(Counter(by_rep[rep]).values(), [5]*4 + [6]*2)
        self.assertCountEqual(positions(by_rep[0]).values(), [10]*3 + [11]*6)
        self.assertCountEqual(positions(by_rep[1]).values(), [10]*4 + [11]*4 + [12])
        pooled = by_rep[0] + by_rep[1]
        self.assertCountEqual(Counter(pooled).values(), [10]*2 + [11]*4)
        self.assertCountEqual(positions(pooled).values(), [21]*6 + [22]*3)
        events[0]["seed"] = -1
        self.assertEqual(design31.schedule()[0]["seed"], design31.schedule()[1]["seed"])
        self.assertGreater(design31.schedule()[0]["seed"], 0)

    def test_balance_optimum(self):
        # After five complete sets per replicate, enumerate all 15 x 15 ways
        # to choose two distinct extra orders for each. Minimize the largest
        # replicate-specific position count subject to both pooled constraints.
        pairs = list(combinations(permutations(ARMS), 2))
        feasible = []
        for a, b in product(pairs, repeat=2):
            if len(set(a+b)) == 4 and len(positions(a+b)) == 9:
                feasible.append(10 + max(max(positions(p).values()) for p in (a, b)))
        self.assertEqual(min(feasible), 12)

    def test_verbatim_and_hidden_fields(self):
        t = dict(A="Task a.", B="Task b.", ga=9999, gb=7777)
        line = "\tFINAL  = -11"
        text = 'some work <|im_end|> "quoted"\n' + line + "\n"
        for arm, quoted in zip(ARMS, (None, line, text), strict=True):
            role = "B0" if arm == "B0" else "BF"
            reference = protocol.user(protocol.visible(t), {"role": role}, quoted)
            self.assertEqual(design31.prompt(t, {"role": arm}, text), reference)
        self.assertEqual(design31.prompt(t, {"role": "B0"}, None),
                         protocol.user(t, {"role": "B0"}))

    def test_malformed(self):
        t = dict(A="Task a.", B="Task b.")
        for arm in ("BL", "BF"):
            for bad in (None, 7, "", " ", "42", "FINAL = +2", "FINAL = 02",
                        "FINAL = -0", "FINAL = 1\nextra", "FINAL = 1\nFINAL = 2",
                        "final = 1\nFINAL = 2", "FINAL = " + "1"*65):
                with self.assertRaises(ValueError):
                    design31.prompt(t, {"role": arm}, bad)
        for task, event in (({}, {"role": "BF"}), (dict(t, A=" "), {"role": "BL"}),
                            (t, {"role": "C"}), (t, {}), (t, None)):
            with self.assertRaises(ValueError):
                design31.prompt(task, event, "FINAL = 2")


if __name__ == "__main__":
    unittest.main(verbosity=2)
