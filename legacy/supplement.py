"""Recompute the AC28 length experiment on the 16 previously observed families.

Scores and token-prefix matches are inputs from the original audit. The public
table omits generated text and token sequences. It supports paired analysis
and consistency checks, without independent regrading or token comparison.
"""
import argparse
import hashlib
import json
import math
import random
import sys
from collections import Counter
from pathlib import Path
from statistics import quantiles

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from protocol import ENGINE, need
from protocol28 import BUDGET, CELLS, SHORT, digest, request, schedule, settings

CHECKSUM = "6c676155f914f5f930290e1aa03ba382649732ae5796cb5346b8ab95a11fa8f9"
SEED, DRAWS = 2801, 10000
KEYS = {"index", "family", "round", "role", "cap", "cell", "seed"}
RESULTS = {"input_tokens", "output_tokens", "finish", "valid", "hit", "seconds"}


def load():
    raw = (ROOT.parent / "data" / "ac28.json").read_bytes()
    need(hashlib.sha256(raw).hexdigest() == CHECKSUM, "AC28 table checksum")
    return json.loads(raw)


def validate(data):
    """Check the released table against the schedule and linked A histories."""
    need(set(data) == {"version", "settings", "events"} and data["version"] == 28,
         "AC28 fields")
    need(digest(data["settings"]) == digest(settings()), "collection settings")
    jobs, tasks, triples = schedule()
    events = data["events"]
    need(type(events) is list and len(events) == len(jobs), "incomplete table")
    table = {}
    for job, row in zip(jobs, events, strict=True):
        long = job["cap"] > SHORT
        expected = KEYS | RESULTS | ({"same_prefix"} if long else set())
        need(set(row) == expected, "unexpected fields")
        need(all(type(row[k]) is type(job[k]) and row[k] == job[k] for k in KEYS),
             "event identity, seed or order")
        i, f, c = row["family"], row["round"], row["cell"]
        old = triples[i, f]
        n, m = row["input_tokens"], row["output_tokens"]
        need(type(n) is int and n == old[row["role"]]["input_tokens"], "input length")
        need(n + row["cap"] <= ENGINE["max_model_len"], "context window")
        need(type(m) is int and 0 < m <= row["cap"] and
             old["A"]["output_tokens"] + m <= BUDGET, "output allowance")
        spec = request(row)
        need(spec == dict(data["settings"]["sampling"], max_tokens=job["cap"],
                          seed=job["seed"]), "sampling parameters")
        sec = row["seconds"]
        need(type(sec) in (int, float) and math.isfinite(sec) and sec > 0, "serial time")
        need(type(row["hit"]) is int and row["hit"] in (0, 1) and
             type(row["valid"]) is bool and row["hit"] <= row["valid"], "binary grade")
        need(row["finish"] == "stop" or (row["finish"] == "length" and
             m == row["cap"] and not row["valid"]), "termination")
        if long:
            need(type(row["same_prefix"]) is bool, "prefix attestation")
        table[i, f, c] = row

    for (i, f, c), long in table.items():
        if c % 2 == 0 or not long["same_prefix"]:
            continue
        short = table[i, f, c - 1]
        if short["finish"] == "stop":
            # The short EOS must also be the last token of the longer run.
            need(all(short[k] == long[k] for k in ("output_tokens", "finish", "hit", "valid")),
                 "matched EOS contradiction")
        else:
            need(long["output_tokens"] > SHORT, "matched cutoff contradiction")
    return tasks, triples, table


def outcome(row):
    if row["finish"] == "length":
        return "length"
    if not row["valid"]:
        return "format"
    return "hit" if row["hit"] else "wrong"


def cell_totals(rows, role, cap):
    counts = Counter(map(outcome, rows))
    n = len(rows)
    need(n == 32, "cell size")
    return dict(role=role, cap=cap, n=n, hits=counts["hit"], hit_pct=100 * counts["hit"] / n,
                natural=n - counts["length"], length=counts["length"],
                wrong=counts["wrong"], format=counts["format"],
                input_tokens=sum(r["input_tokens"] for r in rows),
                output_tokens=sum(r["output_tokens"] for r in rows),
                seconds=math.fsum(r["seconds"] for r in rows))


def bootstrap(net):
    """Resample 16 whole families, keeping both rounds and both arms at each cap."""
    rng = random.Random(SEED)
    samples = [100 * sum(rng.choice(net) for _ in net) / (2 * len(net))
               for _ in range(DRAWS)]
    # Inclusive quantiles interpolate at p * (DRAWS - 1).
    q = quantiles(samples, n=40, method="inclusive")
    return [q[0], q[-1]]


def arm_changes(table, axis):
    changes = Counter()
    for i in range(16):
        for f in (0, 1):
            s, l = table[i, f, axis], table[i, f, axis + 1]
            # M scores the long trajectory if it delivered by the short limit.
            mid = l["hit"] if l["output_tokens"] <= SHORT else 0
            changes["late_hit"] += l["hit"] - mid
            changes["trajectory_component"] += mid - s["hit"]
            changes["added"] += l["hit"] > s["hit"]
            changes["lost"] += l["hit"] < s["hit"]
            changes["prefix_matches"] += l["same_prefix"]
    net = changes["added"] - changes["lost"]
    need(net == changes["late_hit"] + changes["trajectory_component"], "gain identity")
    return dict(changes, gain_pp=100 * net / 32)


def costs(cells, events, triples):
    """Count the new B calls. A was reused. The action budget applies separately."""
    short, long = cells[::2], cells[1::2]
    extra = {k: sum(r[k] for r in long) - sum(r[k] for r in short)
             for k in ("hits", "output_tokens", "seconds")}
    return dict(calls=len(events), input_tokens=sum(r["input_tokens"] for r in events),
                output_tokens=sum(r["output_tokens"] for r in events),
                call_seconds=math.fsum(r["seconds"] for r in events),
                max_collection_output=sum(r["cap"] for r in events),
                action_budget=BUDGET,
                max_action_output=max(r["output_tokens"] +
                                      triples[r["family"], r["round"]]["A"]["output_tokens"]
                                      for r in events),
                long_minus_short=extra)


def panel():
    data = load()
    tasks, triples, table = validate(data)
    events = data["events"]
    cells = [cell_totals([r for r in events if r["cell"] == c], role, cap)
             for c, (role, cap) in enumerate(CELLS)]
    arms = {CELLS[c][0]: arm_changes(table, c) for c in (0, 2)}
    wins = {}
    for c, (_, cap) in enumerate(CELLS[:2]):
        counts = Counter(table[i, f, c + 2]["hit"] - table[i, f, c]["hit"]
                         for i in range(16) for f in (0, 1))
        wins[str(cap)] = dict(BF=counts[1], B0=counts[-1], tie=counts[0])
    families = []
    for i, task in enumerate(tasks):
        hits = [sum(table[i, f, c]["hit"] for f in (0, 1)) for c in range(4)]
        delta = (hits[3] - hits[1]) - (hits[2] - hits[0])
        families.append(dict(family=i, source=task["source"], near=task["near"],
                             hits=hits, net_hits=delta, interaction_pp=50 * delta))
    net = [r["net_hits"] for r in families]
    for r in families:
        r["leave_out_pp"] = 100 * (sum(net) - r["net_hits"]) / 30
    loo = [r["leave_out_pp"] for r in families]
    short = cells[2]["hit_pct"] - cells[0]["hit_pct"]
    long = cells[3]["hit_pct"] - cells[1]["hit_pct"]
    need(long - short == 100 * sum(net) / 32 == arms["BF"]["gain_pp"] - arms["B0"]["gain_pp"],
         "interaction cross-check")
    return dict(scope="AC28 conditional on the recorded A histories, families and seeds",
                settings=data["settings"], cells=cells, wins=wins, arms=arms,
                short_gap_pp=short, long_gap_pp=long, interaction_pp=long - short,
                interval_pp=bootstrap(net), bootstrap=dict(seed=SEED, draws=DRAWS, unit="family"),
                leave_one_out_pp=[min(loo), max(loo)], families=families,
                prefix_matches=sum(a["prefix_matches"] for a in arms.values()),
                costs=costs(cells, events, triples), events=events)


def display(result):
    print(result["scope"])
    print("Arm  Cap  Hits  Cutoffs  Wrong  Format  Output tokens  Serial seconds")
    for c in result["cells"]:
        print("{role:2}  {cap}  {hits:2}/32  {length:6}  {wrong:5}  {format:6}"
              "  {output_tokens:13}  {seconds:14.2f}".format(**c))
    for cap, w in result["wins"].items():
        print(f"{cap}   BF wins {w['BF']}   B0 wins {w['B0']}   ties {w['tie']}")
    print(f"BF minus B0 (pp)   short {result['short_gap_pp']:+.3f}   long {result['long_gap_pp']:+.3f}")
    print(f"Interaction {result['interaction_pp']:+.3f} pp   95% family bootstrap {result['interval_pp']}")
    lo, hi = result["leave_one_out_pp"]
    print(f"Leave-one-family-out range [{lo:.3f}, {hi:.3f}] pp")
    print(f"Recorded prefix matches {result['prefix_matches']}/64")
    for role, a in result["arms"].items():
        print(f"{role}   added {a['added']}   lost {a['lost']}   late hits {a['late_hit']}"
              f"   within-limit change {a['trajectory_component']:+d}")
    cost = result["costs"]
    print("B collection   {input_tokens} input tokens   {output_tokens}/{max_collection_output}"
          " output tokens   {call_seconds:.2f} serial seconds".format(**cost))
    print("Largest observed A + B output   {max_action_output}/{action_budget}".format(**cost))
    print("Long minus short   {hits:+d} hits   {output_tokens:+d} output tokens"
          "   {seconds:+.2f} serial seconds".format(**cost["long_minus_short"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true", help="include all events and family contrasts")
    args = parser.parse_args()
    result = panel()
    if args.json:
        print(json.dumps(result, indent=2, allow_nan=False))
    else:
        display(result)
