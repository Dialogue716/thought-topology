"""Offline AC31 analysis. Read a complete B table and write one JSON report.

Usage: python3 -IB analysis31.py results.json   (or use - for stdin)
Accepts a JSON list, an object containing events or rows, or one row per line.
The caller verifies the schedule and scores against the source material. This
module checks the paired design and grade consistency without regrading text.
All recorded AC27R A outcomes were correct, so each B hit is also a joint hit.
"""
import argparse
import json
import math
import random
import re
import sys
from collections import Counter
from itertools import product
from pathlib import Path
from statistics import quantiles

ROLES = ("B0", "BL", "BF")
CAP, FAMILIES, DRAWS, SEED = 1536, 16, 10_000, 3101
KEYS = tuple(product(range(FAMILIES), range(2), range(2)))
INTEGERS = ("index", "block", "position", "family", "round", "replicate", "seed",
            "cap", "input_tokens", "output_tokens", "hit")


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def validate(rows):
    """Index the 64 complete triples by family, A round and B replicate."""
    require(isinstance(rows, list) and len(rows) == len(KEYS) * 3, "expected 192 calls")
    paired, seeds = {}, set()
    for i, r in enumerate(rows):
        at = f"row {i} "
        require(isinstance(r, dict) and all(type(r.get(k)) is int for k in INTEGERS),
                at + "missing or non-integer field")
        require((r["index"], r["block"], r["position"]) == (i, i // 3, i % 3),
                at + "index, block or position")
        key = r["family"], r["round"], r["replicate"]
        role, seed = r.get("role"), r["seed"]
        require(key in KEYS and role in ROLES, at + "unknown condition")
        if i % 3 == 0:
            require(key not in paired and seed not in seeds, at + "duplicate block or seed")
            block_key, block_seed = key, seed
            paired[key] = {}
            seeds.add(seed)
        require((key, seed) == (block_key, block_seed) and role not in paired[key],
                at + "unpaired triple or repeated role")
        require(r["cap"] == CAP and r["input_tokens"] > 0 and 0 < r["output_tokens"] <= CAP,
                at + "token counts or cap")
        sec = r.get("seconds")
        require(type(sec) in (float, int) and math.isfinite(sec) and sec > 0, at + "duration")
        valid = r.get("valid")
        require(type(valid) is bool and r["hit"] in (0, 1) and r["hit"] <= valid,
                at + "inconsistent grade")
        require(r.get("finish") == "stop" or
                (r.get("finish") == "length" and r["output_tokens"] == CAP and not valid),
                at + "termination")
        if "value" in r:
            v = r["value"]
            require((not valid and v is None) or
                    (valid and type(v) in (int, str) and re.fullmatch(r"0|-?[1-9][0-9]{0,63}", str(v))),
                    at + "terminal value")
        paired[key][role] = r
    require(set(paired) == set(KEYS), "incomplete factorial panel")
    return paired


def outcome(row):
    if row["finish"] == "length":
        return "length"
    if not row["valid"]:
        return "format"
    return "hit" if row["hit"] else "wrong"


def resources(rows):
    n = len(rows)
    inp = sum(r["input_tokens"] for r in rows)
    out = sum(r["output_tokens"] for r in rows)
    sec = math.fsum(r["seconds"] for r in rows)
    return dict(n=n, input_tokens=inp, output_tokens=out, seconds=sec,
                mean_input_tokens=inp / n, mean_output_tokens=out / n, mean_seconds=sec / n)


def arm(rows):
    counts = Counter(map(outcome, rows))
    n, hits, valid = len(rows), counts["hit"], sum(r["valid"] for r in rows)
    require(valid == hits + counts["wrong"], "validity partition")
    return dict(**resources(rows), hits=hits, hit_pct=100 * hits / n, valid=valid,
                valid_pct=100 * valid / n, wrong=counts["wrong"], format=counts["format"],
                length=counts["length"])


def paired_counts(triples, left, right, field):
    table = Counter((t[left][field], t[right][field]) for t in triples)
    a, b = table[1, 0], table[0, 1]
    return dict(left_only=a, right_only=b, both=table[1, 1], neither=table[0, 0],
                ties=table[1, 1] + table[0, 0], delta_pp=100 * (a - b) / len(triples))


def contrast(triples, left, right):
    """Keep all pairs in the denominator, even when one or both grades are invalid."""
    counts = paired_counts(triples, left, right, "hit")
    net = counts["left_only"] - counts["right_only"]
    groups = {}
    for flags, name in [((1, 1), "both"), ((1, 0), "left_only"),
                        ((0, 1), "right_only"), ((0, 0), "neither")]:
        group = [t for t in triples if (t[left]["valid"], t[right]["valid"]) == flags]
        a, b = (sum(t[k]["hit"] for t in group) for k in (left, right))
        groups[name] = dict(n=len(group), left_hits=a, right_hits=b, net_hits=a - b,
                            contribution_pp=100 * (a - b) / len(triples))
    require(sum(g["n"] for g in groups.values()) == len(triples)
            and sum(g["net_hits"] for g in groups.values()) == net, "grade decomposition")
    return dict(left=left, right=right, n=len(triples), net_hits=net, **counts,
                validity=paired_counts(triples, left, right, "valid"), by_validity=groups)


def three_way(triples):
    patterns = Counter("".join(str(t[k]["hit"]) for k in ROLES) for t in triples)
    sole = {k: patterns[p] for k, p in zip(ROLES, ("100", "010", "001"))}
    return dict(order=list(ROLES), hit_patterns={f"{i:03b}": patterns[f"{i:03b}"] for i in range(8)},
                sole_wins=sole, ties=len(triples) - sum(sole.values()),
                two_hit_ties=patterns["110"] + patterns["101"] + patterns["011"],
                all_hit=patterns["111"], none_hit=patterns["000"])


def bootstrap(net):
    """Each draw keeps four matched observations together for every sampled family."""
    require(len(net) == FAMILIES, "expected 16 family totals")
    rng = random.Random(SEED)
    samples = [100 * sum(net[rng.randrange(FAMILIES)] for _ in range(FAMILIES)) / len(KEYS)
               for _ in range(DRAWS)]
    # Inclusive quantiles linearly interpolate at (DRAWS - 1) * p.
    cuts = quantiles(samples, n=40, method="inclusive")
    return [cuts[0], cuts[-1]]


def subgroup(triples):
    hits = {k: sum(t[k]["hit"] for t in triples) for k in ROLES}
    net = hits["BF"] - hits["BL"]
    return dict(n=len(triples), hits=hits, net_hits=net, delta_pp=100 * net / len(triples),
                BF_minus_B0_pp=100 * (hits["BF"] - hits["B0"]) / len(triples),
                BL_minus_B0_pp=100 * (hits["BL"] - hits["B0"]) / len(triples))


def analyze(rows):
    """Compute the unconditional BF minus BL estimate and descriptive checks."""
    paired = validate(rows)
    triples = [paired[key] for key in KEYS]
    arms = {k: arm([t[k] for t in triples]) for k in ROLES}
    primary = contrast(triples, "BF", "BL")
    secondary = {k + "_minus_B0": contrast(triples, k, "B0") for k in ("BF", "BL")}

    def split(axis, value):
        return subgroup([paired[key] for key in KEYS if key[axis] == value])

    families = [dict(family=f, **split(0, f)) for f in range(FAMILIES)]
    net = [g["net_hits"] for g in families]
    require(sum(net) == primary["net_hits"] == arms["BF"]["hits"] - arms["BL"]["hits"]
            == secondary["BF_minus_B0"]["net_hits"] - secondary["BL_minus_B0"]["net_hits"],
            "paired contrast identity")
    primary["ci95_pp"] = bootstrap(net)
    for g in families:
        g["leave_out_pp"] = 100 * (sum(net) - g["net_hits"]) / (len(triples) - g["n"])
    loo = [g["leave_out_pp"] for g in families]
    return dict(scope="AC31 conditional on the 16 AC27R families and recorded A histories. "
                      "All A hits equal one. B misses include invalid and truncated responses.",
                units="Rates in percent. Differences in percentage points. "
                      "Unqualified differences are BF minus BL. Costs cover new B calls only.",
                arms=arms, primary=primary, secondary=secondary, three_way=three_way(triples),
                bootstrap=dict(unit="family", clusters=FAMILIES, draws=DRAWS, seed=SEED,
                               method="paired linear percentile", target="BF minus BL",
                               scope="descriptive resampling of observed families"),
                leave_one_out_pp=[min(loo), max(loo)], families=families,
                by_round=[dict(round=j, **split(1, j)) for j in range(2)],
                by_replicate=[dict(replicate=j, **split(2, j)) for j in range(2)],
                costs=dict(**resources(rows), max_output_tokens=len(rows) * CAP))


def load_rows(text):
    try:
        obj = json.loads(text)
    except json.JSONDecodeError as exc:
        if exc.msg != "Extra data":
            raise
        obj = [json.loads(line) for line in text.splitlines() if line.strip()]
    if isinstance(obj, dict):
        require(obj.get("status", "complete") == "complete", "incomplete panel status")
        keys = set(obj) & {"events", "rows"}
        require(len(keys) == 1, "expected one table of events or rows")
        return obj[keys.pop()]
    return obj


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("path", nargs="?", default="-", help="JSON or JSONL table, default stdin")
    args = cli.parse_args()
    try:
        text = sys.stdin.read() if args.path == "-" else Path(args.path).read_text(encoding="utf-8")
        print(json.dumps(analyze(load_rows(text)), indent=2, allow_nan=False))
    except (OSError, ValueError, OverflowError) as exc:
        cli.error(str(exc))


if __name__ == "__main__":
    main()
