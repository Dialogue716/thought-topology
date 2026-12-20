"""Join the AC31 first-match index to each score and compute paired tail lengths."""
from collections import Counter
from statistics import mean, median

from .pooled_sources import discrete_bounds, sign_flip

ROLES = ("B0", "BL", "BF")
PAIRS = (("BF", "BL"), ("BF", "B0"), ("BL", "B0"))


def category(hit, finish, first):
    if finish == "stop":
        return "committed correct" if hit else "committed wrong"
    return "not written" if first is None else "written, not committed"


def join(events, records, tasks):
    """Stored positions are 1-based, up to and including the last match token."""
    blocks = {}
    for e, r in zip(events, records, strict=True):
        identity = {k: e[k] for k in ("family", "round", "replicate", "hit", "finish")}
        t, first = tasks[e["family"]], r["first"]
        if first is not None and (type(first) is not int or not 1 <= first <= e["output_tokens"]):
            raise ValueError("invalid first-match position")
        expected = dict(identity, n=e["index"], arm=e["role"], near=t["near"],
                        first=first, L=e["output_tokens"], cat=category(e["hit"], e["finish"], first))
        if r != expected:
            raise ValueError(f"first-match index disagrees with request {e['index']}")
        block = blocks.setdefault(e["block"], {})
        if e["role"] in block:
            raise ValueError("duplicate arm")
        block[e["role"]] = dict(r, source=t["source"], tail=r["L"]-first if first else None)
    if any(set(b) != set(ROLES) for b in blocks.values()):
        raise ValueError("missing arm")
    return blocks


def outcomes(rows):
    """'Not written' is the archived category label for a cutoff with no regex match."""
    matched_hits = [x["tail"] for x in rows if x["hit"] and x["first"]]
    cats = Counter(x["cat"] for x in rows)
    return dict(n=len(rows), correct=cats["committed correct"],
                cutoff_match=cats["written, not committed"], cutoff_no_match=cats["not written"],
                wrong=cats["committed wrong"], matched_hits=len(matched_hits),
                median_tail=median(matched_hits) if matched_hits else None)


def tail_rows(blocks, left, right):
    """Select blocks with two hits and two observed first matches."""
    for block, arms in blocks.items():
        x, y = arms[left], arms[right]
        if x["hit"] and y["hit"] and x["first"] and y["first"]:
            yield dict(contrast=f"{left}-{right}", block=block, source=x["source"],
                       left_request=x["n"], right_request=y["n"],
                       total=x["L"]-y["L"], through_match=x["first"]-y["first"],
                       tail=x["tail"]-y["tail"])


def tail_stats(rows):
    totals = Counter()
    for row in rows:
        if row["total"] != row["tail"] + row["through_match"]:
            raise ArithmeticError("length identity")
        totals[row["source"]] += row["tail"]
    d = [r["tail"] for r in rows]
    return dict(n=len(rows), sources=len(totals), shorter=sum(x<0 for x in d),
                longer=sum(x>0 for x in d), tied=d.count(0), sum_tail=sum(d),
                median_tail=median(d), mean_tail=mean(d),
                mean_through_match=mean(x["through_match"] for x in rows),
                mean_total=mean(x["total"] for x in rows), p=sign_flip(totals.values()))


def paired_lengths(blocks, left, right):
    counts = Counter()
    for arms in blocks.values():
        a, b = arms[left], arms[right]
        if a["finish"] == b["finish"] == "length":
            outcome = "double_cutoff"
        elif a["finish"] == "length":
            outcome = "right_shorter"
        elif b["finish"] == "length":
            outcome = "left_shorter"
        elif a["L"] == b["L"]:
            outcome = "equal"
        else:
            outcome = "left_shorter" if a["L"] < b["L"] else "right_shorter"
        counts[outcome] += 1
    return {k:counts[k] for k in ("left_shorter", "right_shorter", "equal", "double_cutoff")}


def calculate(events, records, tasks, ac31):
    blocks = join(events, records, tasks)
    calls = [dict(e, source=tasks[e["family"]]["source"]) for e in events]
    index = [dict(block=i, seed=events[g["B0"]["n"]]["seed"], source=g["B0"]["source"],
                  a_round=g["B0"]["round"], b_replicate=g["B0"]["replicate"],
                  order="/".join(g), **{r:g[r]["n"] for r in ROLES}) for i, g in blocks.items()]
    tails = [r for g in blocks.values() for r in g.values() if r["hit"] and r["first"]]
    out = {}
    for label, flag in (("all", None), ("near", True), ("far", False)):
        for role in ROLES:
            out[label, role] = outcomes([g[role] for g in blocks.values()
                                         if flag is None or g[role]["near"] == flag])

    pairs, length, paired, contrast = {}, [], [], []
    for left, right in PAIRS:
        pair = f"{left}-{right}"
        length.append(dict(left=left, right=right, **paired_lengths(blocks, left, right)))
        counts = (ac31["primary"] if right == "BL" else ac31["secondary"][left+"_minus_"+right])
        net = [f["hits"][left] - f["hits"][right] for f in ac31["families"]]
        lo, hi = discrete_bounds(net, len(blocks))
        # The primary descriptive interval uses the pre-specified simulation.
        # Secondary intervals and the primary sensitivity use discrete quantiles.
        ci = counts.get("ci95_pp", [lo, hi])
        pairs[pair] = dict(n=len(blocks), left_hits=ac31["arms"][left]["hits"],
                           right_hits=ac31["arms"][right]["hits"],
                           left_only=counts["left_only"], right_only=counts["right_only"],
                           both=counts["both"], neither=counts["neither"],
                           estimate_pp=counts["delta_pp"], lower_pp=ci[0], upper_pp=ci[1],
                           interval="simulation" if "ci95_pp" in counts else "exact",
                           exact_lower_pp=lo, exact_upper_pp=hi, p=sign_flip(net),
                           nonzero_sources=sum(x != 0 for x in net), tied_sources=net.count(0))
        if left != "BF":
            continue
        rows = list(tail_rows(blocks, left, right))
        paired.extend(rows)
        exclusions = [(), ("tree_leaves", "power_residue")]
        if right == "B0":
            exclusions.append(("power_residue",))
        for excluded in exclusions:
            selected = [r for r in rows if r["source"] not in excluded]
            contrast.append(dict(contrast=pair, excluded=" ".join(excluded), **tail_stats(selected)))

    examples = []
    for task in tasks:
        rows = [r for r in records if r["family"] == task["i"]]
        cutoff = [r for r in rows if r["finish"] == "length"]
        found = [r["first"] for r in cutoff if r["first"] is not None]
        examples.append(dict(source=task["source"], answer=task["gb"], calls=len(rows),
                             hits=sum(r["hit"] for r in rows), cutoffs=len(cutoff),
                             matched_cutoffs=len(found),
                             median_first_in_matched_cutoffs=median(found) if found else None))
    after = sum(r["L"]-r["first"] for r in records if r["first"])
    tokens = sum(r["L"] for r in records)
    win = [b for b in blocks.values() if b["BF"]["hit"] and not b["BL"]["hit"]]
    exceptions = [b for b in win if b["BL"]["finish"] == "stop"]
    summary = dict(blocks=len(blocks), call_orders=dict(Counter(x["order"] for x in index)),
                   first_match_tail_tokens=after, output_tokens=tokens,
                   tail_pct=100*after/tokens, cutoffs=sum(r["finish"]=="length" for r in records),
                   cutoffs_with_match=sum(r["cat"]=="written, not committed" for r in records),
                   misses=sum(not r["hit"] for r in records),
                   bf_wins_with_bl_cutoff=len(win)-len(exceptions),
                   bf_wins_with_bl_stop=[dict(source=b["BF"]["source"],
                       **{k:events[b[k]["n"]]["value"] for k in ROLES}) for b in exceptions])
    for c, excluded in (("BF-BL", {"tree_leaves", "power_residue"}), ("BF-B0", {"power_residue"})):
        sub = [r for r in paired if r["contrast"] == c]
        subtotal = sum(r["tail"] for r in sub if r["source"] in excluded)
        total = sum(r["tail"] for r in sub)
        summary[c] = dict(sources=sorted(excluded), subtotal=subtotal, total=total,
                          share_pct=100*subtotal/total)
    return dict(figure1_blocks=index, figure2_outcomes=[dict(group=k[0], arm=k[1], **r)
                                                       for k, r in out.items()],
                figure2_tails=tails, figure3_calls=calls, figure3_lengths=length,
                ac31_pairs=[dict(contrast=k, **v) for k, v in pairs.items()],
                ac31_sources=examples, tail_pairs=paired, tail_contrasts=contrast), summary
