"""Fit and evaluate paired AC25 heads with and without a fixed prompt offset.

This post hoc diagnostic uses the historical 1,536-token tables. All six
fits run in memory. No solver inference, network calls or weight files.
"""
import argparse
import json
import math
import sys
from pathlib import Path
from statistics import mean

sys.path.insert(0, str(Path(__file__).resolve().parent))
import head
from dataset import SEEDS, paired_rows, read
from protocol import need, visible

# The two bits indicate use of the legacy prompt log odds at fit and at test.
CELLS = ('11', '10', '01', '00')


def fit_heads():
    data, probes, triples = read(25)
    rows = paired_rows(data, triples, train=True)
    tasks = data['tasks'][:16]
    need(len(rows) == len(tasks) == 16, 'AC25 training size')
    train = []
    for i, (task, row) in enumerate(zip(tasks, rows, strict=True)):
        need(task['split'] == 'train' and (row['i'], row['fold']) == (i, 0), 'training split')
        train.append(dict(visible(task), x=row['x'], y=row['y']))
    offsets = [p['legacy']['z'] for p in probes[:16]]
    fits = {}
    for seed in SEEDS:
        fits[seed, 1] = head.fit(train, 'paired', seed, offsets)
        fits[seed, 0] = head.fit(train, 'paired', seed)
        a, b = fits[seed, 1], fits[seed, 0]
        need(a['initial_weights'] == b['initial_weights'], 'initialization changed')
        need(a['uses_offsets'] and not b['uses_offsets'], 'training offsets')
    return fits


def sigmoid(z):
    t = math.exp(-abs(z))
    return 1 / (1 + t) if z >= 0 else t / (1 + t)


def probabilities(model, tasks, offsets, test_anchor):
    """Cross the evaluation offset with a frozen fit, leaving its flags intact."""
    result = []
    for task, z in zip(tasks, offsets, strict=True):
        a, b = task['A'], task['B']
        h = math.fsum(w * x for w, x in zip(model['weights'], head.features(a, b), strict=True))
        p = sigmoid(h + z if test_anchor else h)
        if test_anchor == model['uses_offsets']:
            direct = head.predict(model, a, b, z if test_anchor else None)
            need(abs(p - direct) < 1e-14, 'matched-condition prediction')
        result.append(p)
    return result


def score(p, x, y):
    """x and y are state means across rounds for fork and pass, respectively."""
    need(len(p) == len(x) == len(y) > 0, 'state alignment')
    need(all(0 <= v <= 1 for col in (p, x, y) for v in col), 'invalid probability')
    q = mean(p)
    joint = mean(t * a + (1 - t) * b for t, a, b in zip(p, x, y))
    matched = q * mean(x) + (1 - q) * mean(y)
    advantage = mean((t - q) * (a - b) for t, a, b in zip(p, x, y))
    need(abs(joint - matched - advantage) < 1e-12, 'rate-matched comparison')
    return dict(joint=joint, fork_rate=q, matched_random=matched, vs_same_rate=advantage)


def panel(v, fits, train=False):
    need(v in (25, 26, 27) and (not train or v == 25), 'panel')
    data, probes, triples = read(v)
    rows = paired_rows(data, triples, train=train)
    start = 16 if v == 25 and not train else 0
    tasks = data['tasks'][:16] if train else data['tasks'][start:]
    offsets = [probes[t['i']]['legacy']['z'] for t in tasks]
    n, rounds = len(tasks), 1 if train else 2
    need([(r['i'], r['fold']) for r in rows] ==
         [(i, f) for i in range(n) for f in range(rounds)], 'state and round order')
    # Within each panel all sources have the same number of states.
    groups = [rows[j:j+rounds] for j in range(0, len(rows), rounds)]
    x = [mean(r['x'] for r in group) for group in groups]
    y = [mean(r['y'] for r in group) for group in groups]
    legacy = score(list(map(sigmoid, offsets)), x, y)
    balanced = (mean(x) + mean(y)) / 2
    cells, errors = {}, []
    for key in CELLS:
        fit_anchor, test_anchor = map(int, key)
        by_seed = {}
        for seed in SEEDS:
            p = probabilities(fits[seed, fit_anchor], tasks, offsets, test_anchor)
            if key == '11' and not train:
                saved = data['predictions'][f'paired_{seed}']
                errors.extend(abs(a - b) for a, b in zip(p, saved, strict=True))
            by_seed[seed] = dict(score(p, x, y), p=p)
        # Average probabilities, never logits or weights.
        p = [mean(group) for group in zip(*(r['p'] for r in by_seed.values()), strict=True)]
        cell = score(p, x, y)
        ref = legacy['joint'] if test_anchor else balanced
        cell.update(by_seed=by_seed, p=p, vs_prompt=cell['joint'] - legacy['joint'],
                    vs_test_reference=cell['joint'] - ref)
        cells[key] = cell
    need(len(errors) == (0 if train else len(SEEDS)*n) and max(errors, default=0) < 2e-10,
         'historical paired predictions')
    old = cells['11']
    for cell in cells.values():
        rate = (cell['fork_rate'] - old['fork_rate']) * (mean(x) - mean(y))
        allocation = cell['vs_same_rate'] - old['vs_same_rate']
        gain = cell['joint'] - old['joint']
        need(abs(gain - rate - allocation) < 1e-12, 'change vs original paired head')
        cell.update(vs_original=gain, rate_change=rate, allocation_change=allocation)
    return dict(states=n, sources=len({t['source'] for t in tasks}), rounds=rounds,
                state_ids=[t['i'] for t in tasks], x=x, y=y, prompt=legacy,
                fork=mean(x), pass_full=mean(y), balanced=balanced, cells=cells,
                saved_checked=len(errors), max_prediction_error=max(errors, default=None))


def analyze():
    fits = fit_heads()
    return dict(AC25_train=panel(25, fits, True), AC25_dev=panel(25, fits),
                AC26=panel(26, fits), AC27R=panel(27, fits))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--json', action='store_true', help='include per-seed results in probability units')
    args = cli.parse_args()
    tables = analyze()
    if args.json:
        print(json.dumps(tables, indent=2, allow_nan=False))
        return
    print('Post hoc paired-head refits on AC25 train. Historical 1,536-token outcomes.')
    print('A 1 adds the prompt log odds. The two bits indicate training and evaluation.')
    print('Matched uses a constant fork probability equal to the mean for that row.')
    for label, table in tables.items():
        print(f"\n{label}   {table['sources']} sources, {table['states']} states")
        print(f"Fixed fork {table['fork']:.4%}   Fixed pass {table['pass_full']:.4%}   "
              f"Equal mix {table['balanced']:.4%}   Prompt {table['prompt']['joint']:.4%}")
        print('Fit/test    Joint %    Fork %   Matched %    vs matched pp   vs 11 pp')
        for code, c in table['cells'].items():
            print(f"{code:>5}   {100*c['joint']:10.4f} {100*c['fork_rate']:9.4f} "
                  f"{100*c['matched_random']:11.4f} {100*c['vs_same_rate']:16.4f} "
                  f"{100*c['vs_original']:10.4f}")
        c = table['cells']['00']
        print(f"00 minus 11 (pp)   rate {100*c['rate_change']:+z.6f}   "
              f"allocation {100*c['allocation_change']:+.6f}   total {100*c['vs_original']:+.6f}")
    print(f"\nVerified {sum(t['saved_checked'] for t in tables.values())} historical probabilities.")


if __name__ == '__main__':
    main()
