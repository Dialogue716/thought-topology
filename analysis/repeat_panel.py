"""Rebuild the RX34 panel from the reconciled outputs of two analyses."""
import csv
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
SUMMARY = DATA / "rx34_summary.json"
PLAN = ROOT / "rx" / "rx_plan.json"


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def paired_results(card, analysis):
    """Preserve the full p-values as well as the strings printed in the paper."""
    rows = []
    for test, primary in zip(card["tests"], analysis["primary"], strict=True):
        pair = primary["table"]
        rows.append(dict(id=primary["id"], kind=test["kind"], a=test["a"], b=test["b"],
                         blocks=test["blocks"], sources=test["sources"], ahead=test["ahead"],
                         behind=test["behind"], tied=test["ties"], a_hits=pair["a_hits"],
                         b_hits=pair["b_hits"], p=test["p"], p_holm=test["p_holm"],
                         p_display=test["p_display"], p_holm_display=test["p_holm_display"],
                         verdict=test["verdict"]))
    return rows


def budget_rows(analysis):
    """Keep the full BF/B0 panel distinct from the common three-condition panel."""
    rows = []
    for window in analysis["budget"]:
        for key in ("bf_b0_all_pairs", "bf_b0", "bf_bl"):
            p = window[key]
            population = "all_pairs" if key.endswith("all_pairs") else "common_three_arms"
            rows.append(dict(budget=window["budget"], population=population,
                             first_arm=p["a"], second_arm=p["b"], blocks=p["blocks"],
                             first_correct=p["a_hits"], second_correct=p["b_hits"],
                             first_only=p["a_only"], second_only=p["b_only"],
                             net_hits=p["a_hits"]-p["b_hits"], first_done=p["a_done"],
                             second_done=p["b_done"], first_sooner=p["a_sooner"],
                             second_sooner=p["a_later"], tied=p["tie"],
                             p_correct_unadjusted=p["p_correct"], p_sooner_unadjusted=p["p_sooner"]))
    return rows


def probe_rows(review, analysis):
    """A reproduced own answer can be wrong. Keep agreement and correctness separate."""
    force = analysis["forced"]
    if not force["usable"]:
        raise ValueError("read-outs did not pass the eligibility checks")
    result = []
    for kind in ("own", "base", "cap"):
        probes = [(r, p) for r in review["rows"] for p in r["reads"] if p["kind"] == kind]
        if len(probes) != force["coverage"][kind]["expected"] or any(p["error"] for r,p in probes):
            raise ValueError("probe count or status mismatch")
        result.append(dict(kind=kind, requests=len(probes),
                           strict_correct=sum(p["strict"] == r["key"] for r,p in probes),
                           no_integer=sum(p["strict"] is None for r,p in probes),
                           own_agreement=force["own"]["agree"] if kind=="own" else ""))
    return result


def run(stage):
    """Read compact scores only. Full transcripts are needed for regrading."""
    def invoke(script, *args):
        subprocess.run([sys.executable, "-IB", str(ROOT / script), *map(str, args)],
                       check=True, stdout=subprocess.DEVNULL)
    primary, cross = stage/"rx34_analysis.json", stage/"rx34_cross.json"
    invoke("rx/src/rx_analyze.py", SUMMARY, PLAN, DATA, primary)
    invoke("checks/rx_cross.py", SUMMARY, PLAN, cross)
    with TemporaryDirectory() as tmp:
        cards = Path(tmp)/"card"
        invoke("checks/make_result_card.py", primary, cross, SUMMARY, cards)
        for source in cards.iterdir():
            (stage/source.name).write_bytes(source.read_bytes())
    for name in ("rx34_analysis.json", "rx34_cross.json", "rx34_card.json",
                 "rx34_numbers.tex", "rx34_card.md"):
        path = stage/name
        path.write_bytes(path.read_bytes().replace(b"\r\n", b"\n"))
    analysis = json.loads(primary.read_bytes())
    card = json.loads((stage/"rx34_card.json").read_bytes())
    review = json.loads(SUMMARY.read_bytes())["review"]
    if card["status"] != "complete" or not card["two_programs_agree"] or len(card["tests"]) != 3:
        raise ValueError("incomplete or unreconciled repeat")
    tests = paired_results(card, analysis)
    write_csv(stage/"table2_rx34.csv", tests)
    write_csv(stage/"rx34_budget_pairs.csv", budget_rows(analysis))
    write_csv(stage/"rx34_probes.csv", probe_rows(review, analysis))
    return card, tests, analysis["budget"][-1]
