"""Paired, source-weighted analyses of the original calls and follow-ups.

One source means one task design, even when a follow-up adds more samples.
Order matters for finite Monte Carlo runs. Bootstrap vectors follow the first
appearance of each source in the original dispatch, within batch. The printed
source roster instead follows question order. No raw text is required.
"""
import math
import random
from collections import Counter
from statistics import mean, median, stdev

POOL_SEED = 3301
DRAWS = 20_000


def sign_flip(values):
    """Exact two-sided random sign test conditional on source magnitudes.

    Count sign assignments by convolution. This includes ties at the observed
    absolute sum and is equivalent to enumerating each assignment once.
    Inputs here are integers or binary fractions, so sum keys are exact.
    """
    nz = [v for v in values if v]
    observed = abs(sum(nz))
    masses = Counter({0: 1})
    for v in nz:
        nxt = Counter()
        for total, count in masses.items():
            nxt[total + v] += count
            nxt[total - v] += count
        masses = nxt
    return sum(c for total, c in masses.items() if abs(total) >= observed) / 2**len(nz)


def discrete_bounds(net, blocks):
    """Exact 2.5 and 97.5 percentiles for the AC31 family bootstrap in pp.

    Each of len(net) draws picks one family uniformly and retains all blocks.
    Quantiles are left inverses of the discrete CDF. No interpolation.
    """
    n = len(net)
    types = Counter(net)
    masses = Counter({0: 1})
    for _ in range(n):
        nxt = Counter()
        for total, count in masses.items():
            for effect, multiplicity in types.items():
                nxt[total + effect] += count * multiplicity
        masses = nxt
    if sum(masses.values()) != n**n:
        raise ArithmeticError("bootstrap mass")
    def bound(k):
        cumulative = 0
        for total, cnt in sorted(masses.items()):
            cumulative += cnt
            if cumulative * 40 >= k * n**n:
                return 100 * total / blocks
    return [bound(1), bound(39)]


def distribution(samples):
    n = len(samples)
    rng = random.Random(POOL_SEED)
    # All scores are binary fractions. Sums are exact before division.
    draws = sorted(sum(rng.choices(samples, k=n)) / n for _ in range(DRAWS))
    return dict(sources=n, estimate_pp=100 * mean(samples),
                lower_pp=100 * draws[DRAWS//40-1], upper_pp=100 * draws[39*DRAWS//40-1],
                se_pp=100 * stdev(samples) / math.sqrt(n), p=sign_flip(samples),
                positive=sum(v > 0 for v in samples), negative=sum(v < 0 for v in samples),
                zero=samples.count(0))


def source_summary(group, key):
    """Use hits for the displayed totals, paired source rates for inference."""
    n, first, second = {"full": ("n_full", "BF_full", "B0_full"),
                        "original": ("n", "BF", "B0"),
                        "joint": ("n", "pass", "fork")}[key]
    def total(field):
        return sum(r[field] for r in group)
    values = [(r[first] - r[second])/r[n] for r in group]
    return dict(n_per_arm=total(n), left_hits=total(first), right_hits=total(second),
                raw_pp=100*(total(first)-total(second))/total(n), **distribution(values))


def ending(original, complete_only=False):
    """BF beats B0 when it ends first. Two length stops are tied."""
    net = Counter()
    signs, diffs = [], []
    for source, triple in original:
        left, right = triple["BF"], triple["B0"]
        if complete_only and (left["finish"] != "stop" or right["finish"] != "stop"):
            continue
        l, r = (x["output_tokens"] if x["finish"] == "stop" else math.inf
                for x in (left, right))
        sign = int(l < r) - int(r < l)
        net[source] += sign
        signs.append(sign)
        if complete_only:
            diffs.append(l - r)
    return dict(n=len(signs), earlier=signs.count(1), later=signs.count(-1),
                tied=signs.count(0), sources=len(net), earlier_sources=sum(x>0 for x in net.values()),
                later_sources=sum(x<0 for x in net.values()), tied_sources=sum(x==0 for x in net.values()),
                p=sign_flip(net.values()), median_tokens=median(diffs) if diffs else None,
                mean_tokens=mean(diffs) if diffs else None)


def analyze(initial, followups, cap):
    """initial contains (data, probes, triples) in original batch order."""
    source_ids, original, grouped = [], [], {}
    batch_of = {}
    for label, (data, _, triples) in initial.items():
        for task in data["tasks"]:
            s = task["source"]
            if s not in batch_of:
                source_ids.append(s)
            if batch_of.setdefault(s, label) != label:
                raise ValueError("source collision between original batches")
        for (i, _), g in triples.items():
            s = data["tasks"][i]["source"]
            original.append((s, g))
            row = grouped.setdefault(s, Counter())
            row["n"] += 1
            for arm in ("A", "B0", "BF"):
                row[arm] += g[arm]["hit"]
            row["fork"] += g["A"]["hit"] * g["B0"]["hit"]
            row["pass"] += g["A"]["hit"] * g["BF"]["hit"]

    for s, row in grouped.items():
        row.update(n_full=row["n"], B0_full=row["B0"], BF_full=row["BF"])
    holdout = initial["AC27R"][0]["tasks"]
    for events in followups:
        for e in events:
            if e["cap"] == cap and e["role"] in ("B0", "BF"):
                s = holdout[e["family"]]["source"]
                row = grouped[s]
                if e["role"] == "BF":
                    row["n_full"] += 1
                row[e["role"] + "_full"] += e["hit"]

    rows = list(grouped.values())
    pools = {key: source_summary(rows, key) for key in ("full", "original", "joint")}
    pools["without_AC25R"] = source_summary(
        [row for s, row in grouped.items() if batch_of[s] != "AC25R"], "full")
    for batch in initial:
        part = [row for s, row in grouped.items() if batch_of[s] == batch]
        pools[batch] = source_summary(part, "original")
    pools["AC27R_with_followups"] = source_summary(
        [row for s, row in grouped.items() if batch_of[s] == "AC27R"], "full")

    incomplete = [g for _, g in original if g["A"]["finish"] == "length"]
    stop = {"original": ending(original), "both_finished": ending(original, True)}
    summary = dict(uniform_sources=sum(r["BF_full"] == r["B0_full"] and
                         r["B0_full"] in (0, r["n_full"]) for r in rows),
                   a_cutoff=dict(n=len(incomplete),
                       **{role:sum(g[role]["hit"] for g in incomplete) for role in ("B0","BF")}),
                   min_calls=min(row["n_full"] for row in rows),
                   max_calls=max(row["n_full"] for row in rows),
                   pool_seed=POOL_SEED, bootstrap_draws=DRAWS)

    roster = []
    for s in source_ids:
        r = grouped[s]
        gap = 100*(r["BF_full"] - r["B0_full"]) / r["n_full"]
        roster.append(dict(batch=batch_of[s], source=s.replace("_", " "), **r, gap_pp=gap))
    roster.append(dict(batch="Total", source="All sources",
                       **{field:sum(r[field] for r in rows) for field in rows[0]},
                       gap_pp=round(pools["full"]["estimate_pp"],2)))
    return roster, pools, stop, summary
