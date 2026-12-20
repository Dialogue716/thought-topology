"""Rebuild the historical and RX34 analyses from the compact score tables, offline."""
import argparse
import csv
import hashlib
import io
import json
import math
import sys
from collections import Counter
from contextlib import redirect_stdout
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parent
sys.path[:0] = [str(ROOT), str(ROOT/"legacy")]
import ablation
import dataset
import keys271
import panel31
import pilot
import repeat
import report
import supplement
import verify
from protocol import CAP, need
from analysis import commitment, pooled_sources, repeat_panel

DATA = ROOT / "data"
BATCHES = {"AC25R":"Training and development", "AC26":"Calibration",
           "AC27R":"Amended holdout", "AC28":"Budget follow-up",
           "AC31":"Visibility follow-up"}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def ledger(path, prefix=""):
    mapping = {}
    for line in path.read_text(encoding="ascii").splitlines():
        sha, rel = line.split("  ", 1)
        name = rel.removeprefix(prefix)
        need(rel.startswith(prefix) and name == Path(name).name and name not in mapping,
             "manifest filename: " + rel)
        mapping[name] = sha
    return mapping


def check_inputs():
    hashes = ledger(DATA / "SHA256SUMS")
    required = {"ac25.json", "ac26.json", "ac27.json", "ac28.json", "ac31.json",
                "checks.json", "commit_records.json", "pilot.json", "rx34_summary.json"}
    need(required <= set(hashes), "missing input hashes")
    for name, value in hashes.items():
        need(digest(DATA/name) == value, "input changed: " + name)


def fmt(number, places=2):
    """Round ties away from zero for display (e.g. 3.125 -> 3.13)."""
    step = Decimal("1").scaleb(-places)
    rounded = Decimal(str(number)).quantize(step, rounding=ROUND_HALF_UP)
    return str(rounded if rounded else abs(rounded))


def by_name(mapping, field="group"):
    return [{field:k, **r} for k, r in mapping.items()]


def workload(batches, initial):
    batch_rows, time_rows, all_events = [], [], []
    for label, events in batches.items():
        roles = Counter(e["role"] for e in events)
        solvers = [e for e in events if e["role"] != "C"]
        caps = sorted({e.get("cap", CAP) for e in solvers})
        n = (len({t["source"] for t in initial[label][0]["tasks"]}) if label in initial
             else len({e["family"] for e in events}))
        batch_rows.append(dict(batch=label, purpose=BATCHES[label], sources=n,
                               probes=roles["C"], solver_calls=len(solvers),
                               output_cap="/".join(map(str, caps))))
        all_events.extend(events)

    # Sum all unrounded request durations before reporting the grand total.
    for label, events in list(batches.items())+[("Total", all_events)]:
        time_rows.append(dict(batch=label, calls=len(events),
                              input_tokens=sum(e["input_tokens"] for e in events),
                              output_tokens=sum(e["output_tokens"] for e in events),
                              seconds=fmt(math.fsum(e["seconds"] for e in events))))
    summary = dict(roles=dict(Counter(e["role"][0] for e in all_events)),
                   tasks=sum(len(d[0]["tasks"]) for d in initial.values()),
                   distinct_sources=sum(r["sources"] for r in batch_rows if r["batch"] in initial),
                   total=time_rows[-1])
    return batch_rows, time_rows, summary


def policies():
    # Fitting uses only the AC25R training rows. The retained prediction vectors
    # must agree with the paired fits before the holdout contrast is reported.
    refits = ablation.analyze()
    holdout = report.panel(27)
    head = holdout["policies"]["paired_mean"]
    raw = refits["AC27R"]["cells"]["00"]
    rows = []
    for name, key in [("Always fork", "fork"), ("Always pass", "continuation"),
                      ("Model's own choice", "legacy"), ("Decision head", "paired_mean"),
                      ("No offsets (post hoc)", None)]:
        p = holdout["policies"][key] if key else raw
        rows.append(dict(policy=name, fork_rate_pct=fmt(100*p["fork_rate"]),
                         joint_pct=fmt(100*p["joint"],4),
                         same_rate_random_pct=fmt(100*(p["joint"]-p["vs_same_rate"]),4),
                         allocation_pp=fmt(100*p["vs_same_rate"],4)))
    delta = holdout["contrasts"]["paired_mean_minus_legacy"]
    train = refits["AC25_train"]
    digit = {}
    for ver in (27,26):
        d = report.panel(ver)["control_summary"]["digit_diagnostic"]
        digit["AC27R" if ver == 27 else "AC26"] = dict(n=d["n"], reversals=d["count"])
    summary = dict(digits=digit, digit_minimum=holdout["sensitivity"]["threshold"],
                   n_sources=holdout["n_sources"], bootstrap=holdout["bootstrap"],
                   paired_observations=holdout["n_rows"], training_rows=train["states"],
                   unequal_rewards=sum(a!=b for a,b in zip(train["x"], train["y"], strict=True)),
                   predictions_checked=sum(r["saved_checked"] for r in refits.values()),
                   head_minus_model_pp=100*delta["mean"], ci_pp=[100*v for v in delta["ci95"]],
                   threshold_pp=100*holdout["primary_rule"]["threshold"],
                   passed=holdout["primary_rule"]["lower_exceeds_threshold"],
                   rate_pp=100*head["rate_term"], allocation_pp=100*head["allocation"],
                   movement_bound_pp=100*head["abs_vs_legacy_bound"],
                   no_offsets_minus_head_pp=100*raw["vs_original"],
                   no_offsets_rate_pp=100*raw["rate_change"],
                   no_offsets_allocation_pp=100*raw["allocation_change"])
    return rows, summary


def comparisons(pools, stopping, tables, head):
    """Preserve the order of the report, with separate columns for mixed units."""
    data = []
    def add(label, sample, estimate, unit, status, lower=None, upper=None, p=None,
            left=None, right=None, interval=None):
        data.append(dict(comparison=label, sample=sample, left_count=left, right_count=right,
                         estimate=estimate, unit=unit, lower=lower, upper=upper, p=p,
                         analysis=status, interval=interval))

    for key, label in (("full","BF-B0 (B)"), ("original","BF-B0 (B)"), ("joint","Pass-fork (joint)")):
        r = pools[key]
        arm = "full" if key == "full" else "original"
        add(label, f"{arm}, {r['sources']} sources", fmt(r["estimate_pp"]), "pp", "post hoc",
            fmt(r["lower_pp"],1), fmt(r["upper_pp"],1), fmt(r["p"],4), r["left_hits"],
            r["right_hits"], "source bootstrap, ranked draws")
    for i, r in enumerate(tables["ac31_pairs"]):
        add(r["contrast"], f"AC31, {r['n']} blocks", fmt(r["estimate_pp"]), "pp",
            "pre-specified primary" if i == 0 else "pre-specified secondary",
            fmt(r["lower_pp"]), fmt(r["upper_pp"]), fmt(r["p"],4 if i == 0 else 3),
            r["left_hits"], r["right_hits"], r["interval"])
    x = stopping["original"]
    add("BF shorter than B0", f"{x['n']} original triples",
        f"{x['earlier_sources']} vs {x['later_sources']}", "sources", "post hoc", p=fmt(x["p"],4))
    for r in tables["tail_contrasts"]:
        if not r["excluded"]:
            add(r["contrast"]+" tail", f"{r['n']} blocks", r["median_tail"], "median tokens",
                "post hoc", p=fmt(r["p"],4), left=r["shorter"], right=r["longer"])
    lo, hi = head["ci_pp"]
    add("Head-model", f"AC27R, {head['n_sources']} sources", fmt(head["head_minus_model_pp"],4),
        "pp", "pre-specified primary", fmt(lo,3), fmt(hi,4), interval="source bootstrap, linear")
    rates = [f"{r['reversals']}/{r['n']}" for r in head["digits"].values()]
    add("Digit reversal", "AC27R / AC26", ", ".join(rates), "question pairs",
        "pre-specified / post hoc")
    return data


def calculate():
    check_inputs()
    with redirect_stdout(io.StringIO()):
        for v in (25,26,27):
            verify.validate(v)
        need(keys271.main(DATA/"ac27.json") == 0, "holdout key mismatch")
        repeat.paired()  # Reconcile AC27R and AC28 extracted values and prefix digests.

    initial = {key:dataset.read(v) for key,v in (("AC25R",25),("AC26",26),("AC27R",27))}
    extra, events, ac31 = supplement.panel(), panel31.load(), panel31.panel()
    batches = {k:row[0]["events"] for k,row in initial.items()}
    batches.update(AC28=extra["events"], AC31=events)
    first = json.loads((DATA/"commit_records.json").read_bytes())
    tables, search = commitment.calculate(events, first, initial["AC27R"][0]["tasks"], ac31)
    roster, pool, stop, info = pooled_sources.analyze(initial, [extra["events"], events], CAP)
    counts, times, load = workload(batches, initial)
    rates, head = policies()
    tables.update(table1_batches=counts, table2_comparisons=comparisons(pool,stop,tables,head),
                  table3_policies=rates, table4_sources=roster, table5_resources=times,
                  pooling=by_name(pool), stopping=by_name(stop), ac28_caps=extra["cells"])
    # The pilot failed quality checks. Keep it out of all five-batch estimates.
    pilot_rows = pilot.load()
    isolated = dict(n=len(pilot_rows), forward=sum(r["forward"]=="hit" for r in pilot_rows),
                    reverse=sum(r["reverse"]=="hit" for r in pilot_rows),
                    changes=sum((r["B_full"]=="hit")!=(r["B_replay"]=="hit") for r in pilot_rows))
    return tables, dict(workload=load, pooling=info, AC31=search, policy=head,
                        AC31_bootstrap=ac31["bootstrap"], pilot_excluded=isolated)


def normal(obj):
    """Suppress insignificant floating-point differences between math libraries."""
    if isinstance(obj, dict):
        return {k:normal(v) for k,v in obj.items()}
    if isinstance(obj, list):
        return [normal(v) for v in obj]
    return round(obj,10) if isinstance(obj,float) else obj


def write_tables(dest, tables, summary):
    for name, rows in tables.items():
        with (dest/f"{name}.csv").open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(normal(rows))
    blob = json.dumps(normal(summary), ensure_ascii=False, allow_nan=False, indent=2, sort_keys=True)
    (dest/"summary.json").write_bytes((blob+"\n").encode("utf-8"))


def run(output):
    from analysis.render_figures import render, render_budget
    expected = ledger(ROOT/"EXPECTED.sha256", "results/")
    tables, summary = calculate()
    with TemporaryDirectory() as tmp:
        stage = Path(tmp)
        write_tables(stage, tables, summary)
        render(DATA, stage)
        card, tests, last = repeat_panel.run(stage)
        render_budget(stage/"rx34_budget_pairs.csv", stage)
        actual = {p.name:digest(p) for p in stage.iterdir()}
        diff = [k for k in sorted(actual.keys() | expected.keys()) if actual.get(k)!=expected.get(k)]
        need(not diff, "rebuilt file mismatch: " + ", ".join(diff))
        output.mkdir(parents=True, exist_ok=True)
        for name in sorted(actual):
            path = output/name
            need(not path.is_symlink(), "unexpected output symlink")
            path.write_bytes((stage/name).read_bytes())

    time = summary["workload"]["total"]
    print(f"Five batches: {time['calls']} calls, {time['input_tokens']} input tokens, "
          f"{time['output_tokens']} output tokens, {time['seconds']} serial seconds")
    print("Table 2. Score differences in percentage points. Sign-flip p-values are post hoc.")
    for r in tables["table2_comparisons"]:
        print(f"  {r['comparison']:<21} {r['sample']:<22} {r['estimate']} {r['unit']}"
              + (f" [{r['lower']}, {r['upper']}]" if r["lower"] is not None else "")
              + (f" p={r['p']}" if r["p"] is not None else ""))
    print(f"RX34 at {card['read_at_tokens']:,} output tokens, {card['run']['blocks']} fixed-task blocks")
    for test in tests:
        outcome = (f"correct {test['a_hits']} vs {test['b_hits']}" if test['kind']=="correct" else
                   f"finished {card['finished_by_1536'][test['a']]} vs {card['finished_by_1536'][test['b']]}")
        print(f"  {test['id']} {test['kind']} {test['a']} vs {test['b']}, "
              f"ahead/behind/tied {test['ahead']}/{test['behind']}/{test['tied']}, "
              f"{outcome}, Holm p {test['p_holm']:.6g}, {test['verdict']}")
    print(f"RX34 at {last['budget']:,} output tokens on the same trajectories (descriptive)")
    for pair in (last["bf_b0_all_pairs"], last["bf_bl"]):
        print(f"  {pair['a']} vs {pair['b']}, {pair['a_hits']} vs {pair['b_hits']} hits in {pair['blocks']} blocks")
    print(f"Verified {len(actual)} rebuilt outputs against EXPECTED.sha256.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT/"results",
                        help="write validated files here (default: results/)")
    run(parser.parse_args().output)
