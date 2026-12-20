"""Recount the TT15 development pilot. Run python3 -IB legacy/pilot.py offline.

These archived NPR-4B grades cover math and algorithms only. Neither task was
hidden. A0 and B0 had no sibling response. *_full saw the sibling's original
response, *_answer its valid final line or a missing-line marker. B_replay
repeated B_full with the same input and seed in reversed batch order. Target
seeds were paired. The output cap was 4096. TT15 failed its quality checks.

A hit is an exact valid final value. A miss is a valid wrong value. A format
failure or length limit scores zero. This recount cannot regrade private text
or verify seeds. It is exploratory and separate from the controller panels.
"""
import hashlib
import json
from itertools import product
from pathlib import Path
from statistics import median

SHA256 = "c19a322cfe093d2a326721021b1e2dbcc853468b6e40def16dcf54792e3a0832"
FAMILIES = ("bounded", "crt", "duel", "jobs", "lattice", "route", "urn")
ARMS = ("A0", "B0", "B_full", "B_answer", "A_full", "B_replay")
VALID = {"hit", "miss"}


def load():
    raw = (Path(__file__).resolve().parent.parent / "data" / "pilot.json").read_bytes()
    if hashlib.sha256(raw).hexdigest() != SHA256:
        raise ValueError("TT15 table checksum")
    rows = json.loads(raw)
    expected = set(product(FAMILIES, (1, 2), ("compatible", "conflict")))
    for r in rows:
        expected.remove((r["family"], r["level"], r["relation"]))
        if any(r[k] not in VALID | {"format", "limit"} for k in ARMS):
            raise ValueError("Invalid grade")
        for name, a, b in (("fork", "A0", "B0"), ("forward", "A0", "B_full"),
                           ("line", "A0", "B_answer"), ("reverse", "B0", "A_full"),
                           ("repeat", "A0", "B_replay")):
            r[name] = "hit" if r[a] == r[b] == "hit" else "zero"
    if expected or any(len({r["layout"] for r in rows if r["family"] == f
                             and r["level"] == l}) != 1 for f, l in product(FAMILIES, (1, 2))):
        raise ValueError("Incomplete roster or layout mismatch")
    return rows


def compare(rows, left, right, examples=False):
    n = len(rows)
    a = sum(r[left] == "hit" for r in rows)
    b = sum(r[right] == "hit" for r in rows)
    both = sum(r[left] == r[right] == "hit" for r in rows)
    print(f"  {left} {a}/{n} vs {right} {b}/{n} ({100*(a-b)/n:+.2f} pp)"
          f" | first only {a-both}, second only {b-both}, both {both}, neither {n-a-b+both}")
    if examples:
        for r in rows:
            if (r[left] == "hit") != (r[right] == "hit"):
                print(f"    {r['family']} L{r['level']} {r['relation']}, display {r['layout']}"
                      f" | {left} {r[left]}, {right} {r[right]}")


def crt_sum(lo, hi, shift):
    """Direct enumeration for the single base with order discordances."""
    return sum(x for x in range(lo, hi+1) if (9*x + shift) % 10 == 0
               and (27*x - 30) % 42 == 0 and (3*x - 2) % 4 == 0)


def main():
    rows = load()
    line = [r for r in rows if r["A0"] in VALID]
    complete = [r for r in line if r["B_full"] in VALID and r["B_answer"] in VALID]
    extra = [r["extra_input_tokens"] for r in line]
    print("TT15 development only. Two related cells per base. No pooling with controller panels.")
    print(f"Valid A final line in {len(line)}/{len(rows)} cells"
          f" ({sum(r['A0']=='hit' for r in line)} correct). Exclude missing-line markers here.")
    print(f"  Full minus line input tokens, median {median(extra)}, range {min(extra)} to {max(extra)}.")
    compare(line, "B_full", "B_answer", examples=True)
    compare(line, "forward", "line")
    print("Both B grades valid, selected after generation. This check conditions on the outcomes.")
    compare(complete, "B_full", "B_answer")
    print("Joint success across all 14 bases. Change the solver order while holding display fixed.")
    compare(rows, "forward", "reverse", examples=True)
    compare(rows, "forward", "fork")
    compare(rows, "reverse", "fork")
    print("CRT L2 reference sums by enumeration. Only the first congruence in A changes sign.")
    print(f"  Compatible A {crt_sum(244,770,6)}, conflict A {crt_sum(244,770,-6)},"
          f" shared B {crt_sum(893,1489,6)}.")
    print("Batch replay keeps the direction A to B. It measures instability.")
    compare(rows, "B_full", "B_replay")
    compare(rows, "forward", "repeat")


if __name__ == "__main__":
    main()
