"""Offline cap sensitivity for complete, audited AC26 or AC27 compact panels.

Use "python3 -IB legacy/cap_effect27.py data/ac27.json" for a JSON report. This module
never requests generations, refits a model or alters an observed label. Supply
the full compact data file after receipt verification. A sibling SHA256SUMS,
when present, is checked. An interrupted panel is rejected before any estimate.

Interpretation
--------------
Each of 16 pairs i has two rounds t and a single shared A outcome per round.
X = a*b and Y = a*f are joint hits without and with the quote, respectively.
A policy with fork probability p_i has value mean(Y + p_i*(X-Y)). We freeze
both policies at the 1,536-token readings. An actual new decision prompt that
mentions a different cap could change the probabilities and invalidate this
comparison.

For longer caps we allow each eligible length stop to remain a miss or become
a hit. Natural stops (including wrong answers) remain fixed. There is no
assumption about a rescue rate. First we hold the BF response history fixed,
as if it were still given the original A prefix. Then we allow BF to vary
arbitrarily if extending A can change its quotation, even if BF originally
stopped naturally. In that case B0 is still held fixed unless B is extended.
These are logical sensitivity sets, conditional on unchanged outcomes for
all other calls. Neither model hardware nor generation trajectories guarantee
those assumptions. No run at any higher cap is claimed here.

The intervals are coordinatewise sharp in these sets. For each triple we
enumerate all possible (X,Y) with a *shared* a. Each additive objective is
extremized on this set before summing over the 32 triples. A separate dynamic
program computes attainable total scores and the hindsight gain from choosing
one fixed action per pair across both rounds. Endpoints for different metrics
need not come from the same assignment. Fractions can take discrete values
only. These are neither confidence intervals nor expected gains. No selection
or hypothesis testing should be based on them. Different positive cap
increments share the same logical bounds because the observed data provide
no duration-to-success information after censoring. The bounds allow any
binary result without inspecting partial text. A particular prefix might
need more tokens than the increment to deliver a valid final answer. This
further restriction cannot be assessed from a compact table.
"""
import argparse
from collections import Counter
import hashlib
from itertools import product
import json
import math
from pathlib import Path
from statistics import mean

CAP = 1536
N = 16
ROLES = ('A', 'B0', 'BF')
CELLS = {'legacy', 'd0_first', 'd0_last', 'd1_first', 'd1_last'}
SEEDS = (94391, 196613, 541349)
SCENARIOS = {
    'observed': ((), False),
    'A_only_fixed_quote': (('A',), False),
    'B_only': (('B0', 'BF'), False),
    'both_fixed_quote': (ROLES, False),
    'A_only_changed_quote': (('A',), True),
    'both_changed_quote': (ROLES, True),
}


def require(ok, why):
    if not ok:
        raise ValueError(why)


def finite(v):
    return type(v) in (int, float) and math.isfinite(v)


def sigmoid(z):
    t = math.exp(-abs(z))
    return 1/(1+t) if z >= 0 else t/(1+t)


def seed(v, e):
    args = ['AC'+str(v), 'sample', e['i'], e['fold'], e['role'][0], e.get('cell')]
    return int(hashlib.sha256(json.dumps(args, separators=(',', ':')).encode()).hexdigest()[:8], 16) & 0x7fffffff


def parse(d):
    """Return pair-major rows and probabilities after validating both rounds."""
    v, tasks, events = d['version'], d['tasks'], d['events']
    require(v in (26, 27) and type(v) is int, 'supported panels are AC26 and AC27')
    require(d.get('status') in (None, 'complete') and len(tasks) == N and len(events) == 176,
            'incomplete panel: need 80 decision records and 96 solver records')
    require([t['i'] for t in tasks] == list(range(N)), 'task order')
    require(all(isinstance(t['source'], str) and t['source'] for t in tasks)
            and set(Counter(t['source'] for t in tasks).values()) == {2 if v == 26 else 1},
            'family grouping')
    legacy = [None]*N
    cells = [set() for _ in range(N)]
    for j, e in enumerate(events):
        i = e['i']
        require(type(i) is int and 0 <= i < N and type(e['index']) is int and e['index'] == j
                and type(e['fold']) is int and type(e['seed']) is int and e['role'] in ('C', *ROLES)
                and e['seed'] == seed(v, e), 'call identity or seed')
        require(type(e['input_tokens']) is int and 0 < e['input_tokens'] <= 20480-CAP
                and type(e['output_tokens']) is int and 0 < e['output_tokens'] <= CAP
                and finite(e['seconds']) and e['seconds'] >= 0, 'invalid cost fields')
        if j < 80:
            k = e['cell']
            require(e['role'] == 'C' and k in CELLS and k not in cells[i]
                    and e['fold'] == -1 and e['output_tokens'] == 1 and finite(e['z'])
                    and e['fork'] in (0, 1), 'decision reading')
            cells[i].add(k)
            if k == 'legacy':
                legacy[i] = sigmoid(e['z'])
        else:
            require(e['role'] in ROLES and e['fold'] == (j-80)//48 and e.get('cell') is None
                    and e['finish'] in ('length', 'stop') and type(e['valid']) is bool
                    and type(e['hit']) is int and e['hit'] in (0, 1)
                    and (not e['hit'] or e['valid'])
                    and (e['finish'] != 'length' or (e['output_tokens'] == CAP and not e['valid'])),
                    'solver score or stop condition')
    require(all(s == CELLS for s in cells), 'missing decision')
    require(len({e['seed'] for e in events}) == 144, 'unexpected seed collision')
    triples = {}
    for j in range(80, 176, 3):
        a, u, w = events[j:j+3]
        key = a['i'], a['fold']
        require(key not in triples and (u['i'], u['fold']) == (w['i'], w['fold']) == key
                and a['role'] == 'A' and {u['role'], w['role']} == {'B0', 'BF'}
                and a['seed'] != u['seed'] == w['seed'], 'mismatched triple')
        triples[key] = {e['role']: e for e in (a, u, w)}
    require(set(triples) == set(product(range(N), range(2))), 'missing paired observation')
    for i in range(N):
        require({triples[i, f]['B0']['index'] < triples[i, f]['BF']['index'] for f in (0, 1)}
                == {True, False}, 'B order reversal')
    heads = [d['predictions'][f'paired_{s}'] for s in SEEDS]
    require(all(len(h) == N and all(finite(t) and 0 <= t <= 1 for t in h) for h in heads),
            'paired head probabilities')
    return [triples[key] for key in sorted(triples)], [mean(v) for v in zip(*heads)], legacy


def possibilities(row, extend, changed_quote):
    """Cartesian over the three responses, with exactly one A used by both arms."""
    change_f = changed_quote and 'A' in extend and row['A']['finish'] == 'length'
    possible = []
    for k in ROLES:
        free = k in extend and row[k]['finish'] == 'length'
        possible.append((0, 1) if free or (k == 'BF' and change_f) else (row[k]['hit'],))
    return {(a*b, a*f) for a, b, f in product(*possible)}


def policy_values(x, y, p, q):
    return (x, y, x-y, y+p*(x-y), y+q*(x-y), (p-q)*(x-y))


def span(items, scale=1):
    values = list(items)
    return [min(values)*scale, max(values)*scale]


def aggregate(choices, paired, legacy):
    """Compute endpoints by linearity, then exact non-additive hindsight bounds."""
    n = len(choices)
    require(n == 2*len(paired) == 2*len(legacy) and n > 0, 'two paired rounds required')
    bounds = []
    for j, vals in enumerate(choices):
        vectors = [policy_values(x, y, paired[j//2], legacy[j//2]) for x, y in vals]
        bounds.append([span(col) for col in zip(*vectors)])
    names = ('fork_hits', 'pass_hits', 'fork_minus_pass_pp', 'paired_percent', 'legacy_percent',
             'paired_minus_legacy_pp')
    out = {}
    for k, name in enumerate(names):
        extremes = zip(*(b[k] for b in bounds))
        out[name] = [sum(v) if k < 2 else math.fsum(v)*100/n for v in extremes]
    # Within a pair, the winning fixed action depends on the sum over both rounds.
    # The hindsight selector gains min(sum D_positive, sum |D_negative|) successes
    # over the better constant, where D is that sum per pair. Track both margins.
    margins = {(0, 0)}
    totals = {(0, 0)}
    for j in range(0, n, 2):
        pair = {(x+u, y+v) for (x, y), (u, v) in product(choices[j], choices[j+1])}
        deltas = {x-y for x, y in pair}
        margins = {(a+max(g, 0), b+max(-g, 0)) for (a, b), g in product(margins, deltas)}
        totals = {(a+x, b+y) for (a, b), (x, y) in product(totals, pair)}
    out['hindsight_extra_over_best_constant_pp'] = span((min(m) for m in margins), 100/n)
    out['best_constant_hits'] = span(max(t) for t in totals)
    out['attainable_hit_totals_by_fork_hits'] = {
        str(x): sorted(y for u, y in totals if u == x) for x in sorted({u for u, v in totals})}
    return out


def cost(rows, caps, rate):
    """Budget stress cases, conditional on retaining the 1,536-token prefixes.

    The larger-cap full rerun reservation is a token allowance. It is distinct
    from extending only old clipped streams. In the fixed-quote extension the
    upper increment is (# length stops)*(new cap - original cap). BF execution
    could change if an A quotation changes. The second output envelope replaces
    all such BF lengths by the new cap when computing the upper increment.
    Times extrapolate seconds/token observed on clipped calls by role, falling
    back to all calls of that role if none were clipped. They are engineering
    proxies only. Additional input, A re-quoting, setup, batching, cold starts,
    re-running prefixes, probe changes and provider billing are outside them.
    """
    by_role = {}
    for k in ROLES:
        calls = [t[k] for t in rows]
        clips = [e for e in calls if e['finish'] == 'length']
        pool = clips or calls
        by_role[k] = dict(calls=len(calls), hits=sum(e['hit'] for e in calls), length=len(clips),
                          natural_errors=sum(e['finish']=='stop' and not e['hit'] for e in calls),
                          output_tokens=sum(e['output_tokens'] for e in calls),
                          input_tokens=sum(e['input_tokens'] for e in calls),
                          elapsed_s=math.fsum(e['seconds'] for e in calls),
                          proxy_s_per_token=math.fsum(e['seconds'] for e in pool) /
                          sum(e['output_tokens'] for e in pool))
    estimates = {}
    for new in caps:
        require(type(new) is int and CAP < new <= 20480, 'cap outside supported stress range')
        delta = new-CAP
        extra = {k: delta*by_role[k]['length'] for k in ROLES}
        seconds = math.fsum(extra[k]*by_role[k]['proxy_s_per_token'] for k in ROLES)
        quote_extra = sum(new-row['BF']['output_tokens'] for row in rows
                          if row['A']['finish']=='length' and row['BF']['finish']=='stop')
        estimates[str(new)] = dict(
            solution_cap_per_deployed_pair=2*new,
            full_collection_output_limit=len(rows)*3*new,
            full_collection_limit_increment=len(rows)*3*delta,
            old_input_lengths_fit_context=all(t[k]['input_tokens']+new<=20480 for t in rows for k in ROLES),
            max_extra_output_fixed_quote_by_role=extra,
            max_extra_output_fixed_quote=sum(extra.values()),
            max_extra_output_if_quote_changes=sum(extra.values())+quote_extra,
            fixed_quote_increment_linear_s=seconds,
            fixed_quote_increment_linear_cu=seconds*rate/3600)
    return dict(role=by_role, rate_assumption_cu_per_hour=rate, longer_caps=estimates,
                interpretation='Output stress scenarios. Linear incremental time and CU assume continuation of existing clipped prefixes. Excludes setup, rerunning prefixes, input changes, probes and environment changes. No provider quote.')


def analyze(d, caps=(2048, 3072, 4096), rate=2.73):
    rows, p, q = parse(d)
    require(finite(rate) and rate > 0, 'invalid hourly rate')
    env = {}
    for key, (extend, changed) in SCENARIOS.items():
        choices = [possibilities(t, extend, changed) for t in rows]
        env[key] = aggregate(choices, p, q)
    observed = {k:v[0] for k,v in env.pop('observed').items() if isinstance(v, list)}
    require(all(abs(t) <= 100*mean(abs(x-y) for x,y in zip(p,q))+1e-10
                for v in env.values() for t in v['paired_minus_legacy_pp']), 'policy bound')
    # Setting every clipped score to 1 maximizes both action totals with the
    # quotation held fixed. It need not maximize either signed contrast.
    rescue_all = []
    for row in rows:
        a,b,f = [int(row[k]['finish']=='length' or row[k]['hit']) for k in ROLES]
        rescue_all.append({(a*b,a*f)})
    optimistic = aggregate(rescue_all,p,q)
    patterns = Counter(''.join('L' if row[k]['finish']=='length' else str(row[k]['hit'])
                               for k in ROLES) for row in rows)
    return dict(panel=d['version'], status='post_hoc_sensitivity_on_complete_table',
                n_pairs=N, rounds=2, denominator=len(rows), observed_cap=CAP,
                units='Hits out of 32. Percentage points (pp) for differences. Percent for values.',
                interpretation='Conditional sharp bounds with fixed policies. Unmeasured at longer caps. No sampling intervals.',
                fixed_quote='Eligible length stops are free binary outcomes. Every other score stays fixed.',
                changed_quote='Also free BF when extending a length-limited A can change the quotation.',
                pattern_order='A, B0, BF. L means length stop, 0 natural failure, 1 natural success.',
                patterns=dict(sorted(patterns.items())), observed=observed,
                absolute_policy_bound_pp=100*mean(abs(x-y) for x,y in zip(p,q)),
                sensitivity=env,
                if_all_clips_succeed_fixed_quote={k:v[0] for k,v in optimistic.items() if isinstance(v, list)},
                output_cost=cost(rows, caps, rate))


def read(path):
    path = Path(path)
    raw = path.read_bytes()
    checksums = path.with_name('SHA256SUMS')
    if checksums.is_file():
        hashes = dict(line.split('  ', 1)[::-1] for line in checksums.read_text().splitlines())
        require(hashes.get(path.name) == hashlib.sha256(raw).hexdigest(), 'input checksum')
    return json.loads(raw)


def main():
    parser = argparse.ArgumentParser(description='Post hoc sensitivity on a complete AC26 or AC27 compact table.')
    parser.add_argument('path', type=Path)
    parser.add_argument('--caps', nargs='+', type=int, default=[2048, 3072, 4096])
    parser.add_argument('--cu-rate', type=float, default=2.73)
    args = parser.parse_args()
    try:
        result=analyze(read(args.path),args.caps,args.cu_rate)
    except (ValueError, KeyError, IndexError, TypeError, OSError, OverflowError) as e:
        parser.error(str(e))
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
