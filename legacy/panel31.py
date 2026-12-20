"""Validate the public AC31 score table and replay its frozen analysis offline."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import analysis31
import design31
from dataset import DATA, read
from protocol import ENGINE, need

# From the collection plan. The public table cannot reconstruct the quotation.
INPUT_TOTALS = {"B0": 11696, "BL": 12732, "BF": 24228}
MEASUREMENTS = {"input_tokens", "output_tokens", "finish", "seconds", "valid", "value", "hit"}


def unique_object(pairs):
    result = dict(pairs)
    need(len(result) == len(pairs), "duplicate JSON field")
    return result


def decode(blob):
    """Read only the public fields. A private receipt or an incomplete run fails."""
    doc = json.loads(blob, object_pairs_hook=unique_object)
    need(type(doc) is dict and set(doc) == {"events"}, "AC31 expects one events table")
    return doc["events"]


def check(rows):
    """Check the pinned schedule, history links and grades, without model text."""
    paired = analysis31.validate(rows)
    old, _, histories = read(27)
    need(len(histories) == 32 and all(g["A"]["hit"] == 1 for g in histories.values()),
         "joint score requires 32 correct A responses")
    totals = dict.fromkeys(design31.ROLES, 0)
    for row, job in zip(rows, design31.schedule(), strict=True):
        label = f"AC31 row {job['index']} "
        need(set(row) == set(job) | MEASUREMENTS, label + "fields")
        need(all(row[key] == val for key, val in job.items()), label + "frozen schedule")
        f, r, role = row["family"], row["round"], row["role"]
        value = row["value"]
        # validate() has already checked canonical integer syntax and length stops.
        need((type(value) is str if row["valid"] else value is None)
             and row["hit"] == int(value == str(old["tasks"][f]["gb"])), label + "terminal vs key")
        need(type(row["seconds"]) is float, label + "elapsed seconds")
        n = row["input_tokens"]
        need(n + job["cap"] <= ENGINE["max_model_len"], label + "context length")
        if role == "BL":
            need(n == paired[f, r, 0][role]["input_tokens"], label + "line length across seeds")
        else:
            need(n == histories[f, r][role]["input_tokens"], label + "historical input length")
        totals[role] += n
    need(totals == INPUT_TOTALS, "planned AC31 input totals")


def load():
    digests = dict(line.split("  ")[::-1] for line in
                   (DATA / "SHA256SUMS").read_text(encoding="ascii").splitlines())
    blob = (DATA / "ac31.json").read_bytes()
    need(hashlib.sha256(blob).hexdigest() == digests["ac31.json"], "AC31 data checksum")
    rows = decode(blob)
    check(rows)
    return rows


def panel():
    return analysis31.analyze(load())


def display(data):
    print("\nAC31, 64 matched blocks in 16 reused families. Strict joint scores.")
    print("Arm  Hits  Wrong  Format  Length  Input tokens  Output tokens  Serial s")
    for role, a in data["arms"].items():
        print(f"{role:3} {a['hits']:5} {a['wrong']:6} {a['format']:7} {a['length']:7} "
              f"{a['input_tokens']:13,} {a['output_tokens']:14,} {a['seconds']:9.2f}")
    p = data["primary"]
    print("Left - right   Left only  Right only  Both  Neither  Delta (pp)")
    for pair in (p, *data["secondary"].values()):
        print(f"{pair['left']} - {pair['right']} {pair['left_only']:16} {pair['right_only']:11} "
              f"{pair['both']:5} {pair['neither']:8} {pair['delta_pp']:+11.4f}")
    print("BF - BL family bootstrap, 95% (pp)", p["ci95_pp"])
    print("Leave-one-family-out range (pp)", data["leave_one_out_pp"])
    for label, field in (("A round", "by_round"), ("B replicate", "by_replicate")):
        print(f"By {label} (pp)", [g["delta_pp"] for g in data[field]])
    print("BF - BL by validity. Contributions use all 64 blocks.")
    for group, g in p["by_validity"].items():
        print(f"  {group:10} {g['n']:2} blocks, {g['net_hits']:+3} hits, "
              f"{g['contribution_pp']:+8.4f} pp")
    print("AC31 B calls only", {k: data["costs"][k] for k in
                                ("n", "input_tokens", "output_tokens", "seconds")})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    result = panel()
    if args.json:
        print(json.dumps(result, indent=2, allow_nan=False))
    else:
        display(result)
