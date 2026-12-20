"""Rebuild Figures 1-4 from the compact AC31 data, the recorded match locations and the RX34 budgets.

From the repository root run python3 -B analysis/render_figures.py.
The commit records store the token at the end of the first matched value.
The scan itself requires raw responses. This script does not read them.

Each page is drawn at its printed width in the report (16 cm text, 7.7 cm
column), so every size below is a printed size in points.
"""

from collections import Counter, defaultdict
import csv
import json
from math import inf, log10
from pathlib import Path
from statistics import median

if __package__:
    from .vector_pdf import Page, text_width
else:
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from vector_pdf import Page, text_width

ARMS = ("B0", "BL", "BF")
NAMES = {"B0": "No first answer", "BL": "Last line only", "BF": "Full first answer"}
COLORS = {"B0": "6E6E6E", "BL": "B4472E", "BF": "1F5A99"}
TINTS = {"B0": "EDEDED", "BL": "F6E3DE", "BF": "DFE8F3"}
INK, GREY, RULE, GUIDE, WHITE = "1A1A1A", "5C5C5C", "8F8F8F", "E3E3E3", "FFFFFF"
TEXT_WIDTH, COLUMN_WIDTH = 455.24, 218.27
LABEL, TICK = 8, 7
EXAMPLE = "weighted_schedule"   # the matched block whose prompts Appendix A.2 prints


def read_data(data_dir):
    def load(name):
        return json.loads((data_dir / name).read_text(encoding="utf-8"))

    tasks = load("ac27.json")["tasks"]
    events = load("ac31.json")["events"]
    matches = load("commit_records.json")
    if len(events) != len(matches) or not events:
        raise ValueError("Missing input records")
    blocks = defaultdict(dict)
    for i, (event, match) in enumerate(zip(events, matches)):
        for key, match_key in (("index", "n"), ("role", "arm"), ("output_tokens", "L"),
                               ("family", "family"), ("finish", "finish"), ("hit", "hit"),
                               ("round", "round"), ("replicate", "replicate")):
            if event[key] != match[match_key]:
                raise ValueError(f"Record {i} does not agree on {key}")
        if i != event["index"] or event["finish"] not in ("stop", "length"):
            raise ValueError(f"Invalid call record {i}")
        key = (event["family"], event["round"], event["replicate"])
        arm = event["role"]
        if arm in blocks[key]:
            raise ValueError(f"Repeated arm in {key}")
        blocks[key][arm] = event
    for key, block in blocks.items():
        if set(block) != set(ARMS) or len({e["seed"] for e in block.values()}) != 1:
            raise ValueError(f"Unmatched block {key}")
    cap, = {event["cap"] for event in events}
    return tasks, events, matches, blocks, cap


def luminance(color):
    def channel(v):
        v /= 255
        return v / 12.92 if v <= 0.03928 else ((v + 0.055) / 1.055) ** 2.4
    r, g, b = (channel(v) for v in bytes.fromhex(color))
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def ink_on(fill):
    """Black or white text, whichever contrasts more with the fill."""
    level = luminance(fill)
    return INK if (level + 0.05) / (luminance(INK) + 0.05) >= 1.05 / (level + 0.05) else WHITE


def marker(page, arm, x, y, r, hollow=False):
    """Circle (B0), square (BL) or triangle (BF)."""
    edge = COLORS[arm] if hollow else None
    fill = WHITE if hollow else COLORS[arm]
    if arm == "B0":
        page.circle(x, y, r, fill, edge, 0.6)
    elif arm == "BL":
        a = 0.86 * r
        page.box(x - a, y - a, 2 * a, 2 * a, fill, edge, 0.6)
    else:
        page.polygon([(x, y - 1.2 * r), (x + 1.08 * r, y + 0.78 * r),
                      (x - 1.08 * r, y + 0.78 * r)], fill, edge, 0.6)


def cross(page, x, y, r, color, width=0.8):
    for d in (-r, r):
        page.line(x - r, y - d, x + r, y + d, color, width)


def legend_row(page, y, arms, size=LABEL, center=None, names=True):
    """One line of condition keys; returns its width."""
    parts = [(arm, f"{arm}  {NAMES[arm]}" if names else arm) for arm in arms]
    width = sum(9 + text_width(t, size) for _, t in parts) + 16 * (len(parts) - 1)
    x = (center - width / 2) if center is not None else 0
    for arm, words in parts:
        marker(page, arm, x + 2.8, y - 2.6, 2.3)
        page.text(x + 9, y, words, size, INK)
        x += 9 + text_width(words, size) + 16
    return width


def panel_label(page, x, y, letter, title):
    page.text(x, y, f"({letter})", LABEL, INK, "Bold")
    page.text(x + text_width(f"({letter}) ", LABEL, "Bold"), y, title, LABEL, INK)


def design(tasks, cap):
    """Figure 1: the three B prompts of one matched block; only the note about A differs."""
    task = next(t for t in tasks if t["source"] == EXAMPLE)
    width = TEXT_WIDTH
    page = Page(width, 83)
    gap = 9
    box_w = (width - 1 - 2 * gap) / 3
    mono, lead = 7, 8.3
    limit = int((box_w - 10) / (0.6 * mono))

    def clip(words):
        if len(words) <= limit:
            return words
        cut = words[: limit - 3].rsplit(" ", 1)[0].rstrip(",;:")
        return cut + " ..."

    shared_top = [clip("Task A " + task["A"]), clip("Task B " + task["B"])]
    shared_end = ["Answer only task B. ...", "FINAL = <answer>"]
    notes = {
        "B0": ["No previous response."],
        "BL": ["Previous response to A (...):", f"\"FINAL = {task['ga']}\""],
        "BF": ["Previous response to A (...):", "\"Convert speed from km/h to m/s:", f" ... FINAL = {task['ga']}\""],
    }
    for k, arm in enumerate(ARMS):
        x0 = 0.5 + k * (box_w + gap)
        page.text(x0, 8, arm, LABEL, COLORS[arm], "Bold")
        page.text(x0 + text_width(arm + "  ", LABEL, "Bold"), 8, NAMES[arm], LABEL, INK)
        top = 13
        page.box(x0, top, box_w, 69, None, RULE, 0.5)
        y = top + 10
        for line in shared_top:
            page.text(x0 + 5, y, line, mono, GREY, "Mono")
            y += lead
        y += 1.6
        note_top = y - lead + 2.0
        page.box(x0 + 2.5, note_top, box_w - 5, 3 * lead + 0.6, TINTS[arm])
        for j in range(3):
            if j < len(notes[arm]):
                page.text(x0 + 5, y, clip(notes[arm][j]), mono, INK, "Mono")
            y += lead
        y += 1.6
        for line in shared_end:
            page.text(x0 + 5, y, line, mono, GREY, "Mono")
            y += lead
    return page


def commitment(matches, n_blocks):
    """Figure 2: (a) outcome of every B response at the cap; (b) output after the first match."""
    width = TEXT_WIDTH
    page = Page(width, 112)
    legend_row(page, 8, ARMS, center=width / 2)

    # (a) dot plot, one row per outcome
    panel_label(page, 0, 24, "a", "Outcome at the 1,536-token cap")
    rows = (("committed correct", "Correct"), ("written, not committed", "Cut off, match"),
            ("not written", "Cut off, no match"), ("committed wrong", "Wrong"))
    counts = {arm: Counter(m["cat"] for m in matches if m["arm"] == arm) for arm in ARMS}
    for arm in ARMS:
        if sum(counts[arm].values()) != n_blocks or set(counts[arm]) - {k for k, _ in rows}:
            raise ValueError("Unrecognized outcome category")
    x0, x1, top = 74, 206, 33
    def xa(v):
        return x0 + 4 + (x1 - x0 - 4) * v / 40
    for j, (key, label) in enumerate(rows):
        y = top + 4 + 12.5 * j
        page.line(x0, y, x1, y, GUIDE, 0.4)
        page.text(x0 - 5, y + 2.6, label, LABEL, INK, align="right")
        for k, arm in enumerate(ARMS):
            marker(page, arm, xa(counts[arm][key]), y + (k - 1) * 2.9, 2.1)
    base = top + 4 + 12.5 * 3 + 7
    page.line(x0, base, x1, base, INK, 0.5)
    for v in (0, 10, 20, 30, 40):
        page.line(xa(v), base, xa(v), base + 2.5, INK, 0.5)
        page.text(xa(v), base + 9.5, v, TICK, INK, align="center")
    page.text((x0 + x1) / 2, base + 19.5, f"Responses (of {n_blocks} per condition)", LABEL, INK, align="center")

    # (b) cumulative share of correct finishes by tokens after the first match
    panel_label(page, 238, 24, "b", "Output after the first match")
    bx0, bx1, by0, by1 = 266, width - 3, 31, base
    low, high = 5, 1500
    def xb(tokens):
        if not low <= tokens <= high:
            raise ValueError(f"Tail outside the plotted range: {tokens}")
        return bx0 + (bx1 - bx0) * log10(tokens / low) / log10(high / low)
    def yb(share):
        return by1 - (by1 - by0) * share
    page.line(bx0, by1, bx1, by1, INK, 0.5)
    page.line(bx0, by0, bx0, by1, INK, 0.5)
    for share, words in ((0, "0"), (0.5, "0.5"), (1, "1")):
        page.line(bx0 - 2.5, yb(share), bx0, yb(share), INK, 0.5)
        page.text(bx0 - 4, yb(share) + 2.4, words, TICK, INK, align="right")
    page.vtext(244.5, (by0 + by1) / 2, "Cumulative share", LABEL, INK)
    page.line(bx0, yb(0.5), bx1, yb(0.5), GUIDE, 0.5, (1.6, 1.6))
    for decade in (1, 10, 100, 1000):
        for k in range(1, 10):
            t = decade * k
            if low <= t <= high:
                page.line(xb(t), by1, xb(t), by1 + (2.5 if k == 1 else 1.3), INK, 0.4)
    for t in (10, 100, 1000):
        page.text(xb(t), by1 + 9.5, f"{t:,}", TICK, INK, align="center")
    page.text((bx0 + bx1) / 2, by1 + 19.5, "Tokens after the first match (log scale)", LABEL, INK, align="center")
    medians = {}
    for arm in ARMS:
        tails = sorted(m["L"] - m["first"] for m in matches
                       if m["arm"] == arm and m["hit"] and m["finish"] == "stop" and m["first"] is not None)
        n = len(tails)
        points = [(xb(low), yb(0))]
        level = 0
        for v, c in sorted(Counter(tails).items()):
            points.append((xb(v), yb(level / n)))
            level += c
            points.append((xb(v), yb(level / n)))
        points.append((xb(high), yb(1)))
        page.polyline(points, COLORS[arm], 1.0)
        medians[arm] = (median(tails), n)
    for arm in ARMS:
        marker(page, arm, xb(medians[arm][0]), yb(0.5), 2.0)
    words = "Medians:  " + ",  ".join(f"{arm} {medians[arm][0]:g}" for arm in ("BF", "B0", "BL"))
    page.text(bx1 - 2, yb(0.12), words, TICK, INK, align="right")
    return page


def budget(rows):
    """Figure 3: correct B answers by token budget in RX34, for the two matched populations."""
    width = COLUMN_WIDTH
    page = Page(width, 124)
    legend_row(page, 8, ARMS, center=width / 2 + 4, names=False)
    by_pop = defaultdict(dict)
    for r in rows:
        key = "all" if r["population"] == "all_pairs" else "common"
        b = int(r["budget"])
        by_pop[key].setdefault(b, {})[r["first_arm"]] = int(r["first_correct"])
        by_pop[key][b][r["second_arm"]] = int(r["second_correct"])
        by_pop[key + "_n"] = int(r["blocks"])
    panels = (("a", "all", ("B0", "BF"), 220, (0, 100, 200), 33),
              ("b", "common", ("B0", "BL", "BF"), 180, (0, 50, 100, 150), 133))
    top, bottom = 26, 98
    for letter, key, arms, ymax, ticks, px0 in panels:
        px1 = px0 + 76
        budgets = sorted(by_pop[key])
        def x(b):
            return px0 + (px1 - px0) * b / 4096
        def y(v):
            return bottom - (bottom - top) * v / ymax
        n = by_pop[key + "_n"]
        title = f"All {n} blocks" if key == "all" else f"{n} blocks with BL"
        panel_label(page, px0 - 13, 20, letter, title)
        page.line(px0, bottom, px1, bottom, INK, 0.5)
        page.line(px0, top, px0, bottom, INK, 0.5)
        for v in ticks:
            page.line(px0 - 2.5, y(v), px0, y(v), INK, 0.5)
            page.text(px0 - 4, y(v) + 2.4, v, TICK, INK, align="right")
        for b, words in ((0, "0"), (1536, "1,536"), (4096, "4,096")):
            page.line(x(b), bottom, x(b), bottom + 2.5, INK, 0.5)
            page.text(x(b), bottom + 9.5, words, TICK, INK, align="center")
        page.line(x(1536), top, x(1536), bottom, RULE, 0.5, (1.6, 1.6))
        for arm in arms:
            pts = [(x(b), y(by_pop[key][b][arm])) for b in budgets]
            page.polyline(pts, COLORS[arm], 0.9)
            for px, py in pts:
                marker(page, arm, px, py, 1.45)
    page.vtext(8, (top + bottom) / 2, "Correct B answers", LABEL, INK)
    page.text(width / 2 + 4, bottom + 19.5, "Token budget", LABEL, INK, align="center")
    return page


def compare_lengths(blocks, left, right):
    """Count the shorter arm, equal natural stops and double cutoffs."""
    def length(row):
        return row["output_tokens"] if row["finish"] == "stop" else inf

    counts = Counter()
    for block in blocks.values():
        a, b = length(block[left]), length(block[right])
        if a != b:
            counts[left if a < b else right] += 1
        else:
            counts["cut" if a == inf else "equal"] += 1
    return counts


def lengths(tasks, events, blocks, cap):
    """Figure 4: every AC31 call by source, and which condition used fewer tokens."""
    width = TEXT_WIDTH
    page = Page(width, 248)
    panel_label(page, 0, 9, "a", "Output tokens per call, by source")
    x = legend_row(page, 21, ARMS, size=TICK, names=False) + 18
    page.text(x, 21, "Filled marker: correct final answer", TICK, INK)
    x += text_width("Filled marker: correct final answer", TICK) + 18
    cross(page, x + 2.2, 18.6, 1.9, INK)
    page.text(x + 7, 21, "wrong final answer", TICK, INK)
    grouped = defaultdict(list)
    for e in events:
        grouped[e["family"]].append(e)
    order = sorted(grouped, key=lambda f: (sum(e["output_tokens"] for e in grouped[f]) / len(grouped[f]), f))
    if len(order) != 16 or any(len(v) != 12 for v in grouped.values()):
        raise ValueError("Unexpected family distribution")
    source = {t["i"]: t["source"] for t in tasks}
    x0, x1, first, pitch = 94, 374, 38, 7.4
    def xt(tokens):
        return x0 + (x1 - x0) * tokens / cap
    cut_x = {arm: x1 + 24 + 16 * k for k, arm in enumerate(ARMS)}
    page.text(cut_x["BL"], 21, "Cut off (of 4)", TICK, INK, align="center")
    for arm in ARMS:
        page.text(cut_x[arm], 29.5, arm, TICK, COLORS[arm], "Bold", align="center")
    last = first + pitch * (len(order) - 1)
    for i, family in enumerate(order):
        y = first + pitch * i
        page.line(x0, y, x1, y, "EFEFEF", 0.4)
        page.text(x0 - 5, y + 2.4, source[family].replace("_", " "), TICK, INK, align="right")
        cuts = Counter()
        for e in sorted(grouped[family], key=lambda e: (ARMS.index(e["role"]), e["round"], e["replicate"])):
            dy = (ARMS.index(e["role"]) - 1) * 2.4
            if e["finish"] == "length":
                if e["output_tokens"] != cap:
                    raise ValueError("A cutoff below the cap")
                cuts[e["role"]] += 1
            elif e["hit"]:
                marker(page, e["role"], xt(e["output_tokens"]), y + dy, 1.3)
            else:
                cross(page, xt(e["output_tokens"]), y + dy, 1.7, COLORS[e["role"]])
        for arm in ARMS:
            page.text(cut_x[arm], y + 2.4, cuts[arm], TICK, COLORS[arm] if cuts[arm] else GREY, align="center")
    axis = last + 6
    page.line(x1, first - 5, x1, axis, RULE, 0.5, (1.6, 1.6))
    page.line(x0, axis, x1, axis, INK, 0.5)
    for t in (0, 400, 800, 1200, cap):
        page.line(xt(t), axis, xt(t), axis + 2.5, INK, 0.5)
        page.text(xt(t), axis + 9.5, f"{t:,}", TICK, INK, align="center")
    page.text((x0 + x1) / 2, axis + 19.5, "Output tokens of calls that stopped by themselves (sources sorted by mean output)",
              LABEL, INK, align="center")

    top = axis + 32
    panel_label(page, 0, top, "b", f"Which condition used fewer tokens ({len(blocks)} matched blocks)")
    bar_x, bar_w = 56, 200
    pairs = (("BF", "BL"), ("BF", "B0"), ("BL", "B0"))
    fills = {"equal": WHITE, "cut": GUIDE}
    for i, (left, right) in enumerate(pairs):
        y = top + 11 + 11 * i
        counts = compare_lengths(blocks, left, right)
        if sum(counts.values()) != len(blocks):
            raise ValueError("Comparison does not cover every block")
        page.text(bar_x - 6, y + 2.4, f"{left} vs. {right}", TICK, INK, align="right")
        x = bar_x
        for key in (left, right, "equal", "cut"):
            n = counts[key]
            if not n:
                continue
            share = bar_w * n / len(blocks)
            fill = COLORS.get(key) or fills[key]
            page.box(x, y - 4.2, share, 8.4, fill, RULE if key == "equal" else WHITE, 0.4)
            if share >= text_width(str(n), TICK) + 3:
                page.text(x + share / 2, y + 2.4, n, TICK, ink_on(fill), align="center")
            x += share
    base = top + 11 + 11 * 2 + 6
    page.line(bar_x, base, bar_x + bar_w, base, INK, 0.5)
    for t in (0, 16, 32, 48, 64):
        page.line(bar_x + bar_w * t / 64, base, bar_x + bar_w * t / 64, base + 2.5, INK, 0.5)
        page.text(bar_x + bar_w * t / 64, base + 9.5, t, TICK, INK, align="center")
    page.text(bar_x + bar_w / 2, base + 19.5, "Matched blocks", LABEL, INK, align="center")
    entries = [(COLORS[a], None, f"{a} shorter") for a in ("BF", "BL", "B0")] + [
        (WHITE, RULE, "Equal length, both finished"), (GUIDE, None, "Both cut off")]
    for j, (fill, stroke, words) in enumerate(entries):
        col, row = divmod(j, 3)
        lx, ly = bar_x + bar_w + 24 + 78 * col, top + 13.4 + 11 * row
        page.box(lx, ly - 5.6, 6, 6, fill, stroke, 0.5)
        page.text(lx + 9, ly, words, TICK, INK)
    return page


def render(data_dir, output_dir):
    tasks, events, matches, blocks, cap = read_data(Path(data_dir))
    output_dir = Path(output_dir)
    output_dir.mkdir(exist_ok=True, parents=True)
    design(tasks, cap).save(output_dir / "design.pdf")
    commitment(matches, len(blocks)).save(output_dir / "commitment.pdf")
    lengths(tasks, events, blocks, cap).save(output_dir / "lengths.pdf")


def render_budget(pairs_csv, output_dir):
    """Figure 3 needs the RX34 budget table, which the repeat analysis writes first."""
    with open(pairs_csv, encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    budget(rows).save(Path(output_dir) / "budget.pdf")


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    render(root / "data", root / "results")
    render_budget(root / "results" / "rx34_budget_pairs.csv", root / "results")
