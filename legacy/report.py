"""Reproduce score-level results using saved probabilities. No estimation of model parameters."""
import argparse
import json
import math
import random
import sys
from pathlib import Path
from statistics import mean
from collections import defaultdict
sys.path.insert(0, str(Path(__file__).resolve().parent))
from dataset import read, paired_rows, SEEDS
from protocol import need, CELLS
from head import features
import metrics27 as m

FIELDS = ('input_tokens','output_tokens','seconds')
NEUTRAL = [k for k in CELLS if k != 'legacy']


def policies(d, probes, start):
    """Use only pre-solution fields. The six learned output vectors are archived."""
    n = len(probes) - start
    texts = [(t['A'], t['B']) for t in d['tasks'][start:]]
    z = [{k:r['z'] for k,r in t.items()} for t in probes[start:]]
    p = dict(legacy=[m._prob(t['legacy']) for t in z], fork=[1.]*n,
             continuation=[0.]*n, balanced=[.5]*n)
    if d['version'] != 25:
        p['neutral'] = [m._prob(mean(t[k] for k in NEUTRAL)) for t in z]
        p['uniform_one'] = [mean(m._prob(t[k]) for k in NEUTRAL) for t in z]
    p['cost'] = [float(min(a,b)/(a+b) >= .4) for a,b in
                 ((len(a.split()),len(b.split())) for a,b in texts)]
    for k, j in [('lexical',3),('bigram',5)]:
        p[k] = [float(features(a,b)[j] < 0) for a,b in texts]
    need(set(d['predictions']) == {f'{k}_{s}' for k in ('paired','outcome') for s in SEEDS}, 'six heads')
    for k, v in d['predictions'].items():
        need(len(v) == n and all(0 <= x <= 1 for x in v), 'probability vector')
        p[k] = v
    for k in ['paired','outcome']:
        p[k+'_mean'] = [mean(v) for v in zip(*(p[f'{k}_{s}'] for s in SEEDS), strict=True)]
    return p, [dict(semantic_log_odds=t) for t in z]


def empirical(rows):
    counts = [r['x'] - r['y'] for r in rows]
    return dict(n=len(rows), families=len({r['source'] for r in rows}),
                correct={k:sum(r[k] for r in rows) for k in ('a','b','f','x','y')},
                fork_only=counts.count(1), continuation_only=counts.count(-1),
                both=sum(r['x']*r['y'] for r in rows), neither=sum(not (r['x'] or r['y']) for r in rows),
                b_changes=sum(r['b'] != r['f'] for r in rows),
                b_changes_blocked_by_A=sum(not r['a'] and r['b']!=r['f'] for r in rows))


def probe_summary(probes, controls):
    out = {}
    for k in probes[0]:
        signs = [c[k]['z'] for c in probes]
        out[k] = dict(expected_fork=mean(map(m._prob, signs)), sampled_forks=sum(c[k]['fork'] for c in probes),
                      n=len(probes), ties=signs.count(0), hard_forks=sum(x >= 0 for x in signs))
    if len(probes[0]) == 1:
        return out
    x = m.sensitivity(controls)
    raw = [c[k]['z'] * CELLS[k][0] for c in probes for k in NEUTRAL]
    x['raw_draws_1'] = sum(c[k]['fork'] if CELLS[k][0]==1 else 1-c[k]['fork']
                          for c in probes for k in NEUTRAL)
    x['raw_prob_1'] = mean(map(m._prob, raw))
    x['raw_strict_preference_1'] = sum(t>0 for t in raw)
    x['raw_ties'] = raw.count(0)
    x['n_neutral_probes'] = len(raw)
    for pos in ('first','last'):
        x['change_when_'+pos] = mean(m._prob(c['d1_'+pos]['z'])-m._prob(c['d0_'+pos]['z']) for c in probes)
    out['digit_diagnostic'] = x
    return out


def clustered(values, rows):
    # Secondary descriptive analysis on the two development panels.
    groups = defaultdict(list)
    for i,v in enumerate(values):
        groups[rows[2*i]['source']].append(v)
    need(all(len(v)==2 for v in groups.values()), 'expected two states per development source')
    vec = [mean(g) for g in groups.values()]
    rng, n = random.Random(m.SEED), len(vec)
    samples = sorted(math.fsum(vec[rng.randrange(n)] for _ in range(n))/n for _ in range(m.REPS))
    return dict(mean=mean(vec),ci95=[m._quantile(samples,q) for q in (.025,.975)],by_source=vec)


def development(rows,p):
    """Earlier panels use pairs of states within a source. Preserve both when resampling."""
    n = len(rows)//2
    df = [[r['x']-r['y'] for r in rows[f::2]] for f in (0,1)]
    d = [mean(pair) for pair in zip(*df, strict=True)]
    base = mean(r['y'] for r in rows)
    def diff(i,j):
        return [(a-b)*t for a,b,t in zip(p[i],p[j],d,strict=True)]
    contrasts = {i+'_minus_'+j:clustered(diff(i,j),rows) for i,j in
                 [('paired_mean','legacy'),('paired_mean','fork'),
                  ('paired_mean','continuation'),('fork','continuation')]}
    results = {}
    for k,w in p.items():
        rate = mean(w)
        joint = base + mean(a*b for a,b in zip(w,d))
        gain = mean(diff(k,'legacy'))
        shift = (rate-mean(p['legacy']))*mean(d)
        # The locked AC27 reference routine divides by 16. Rescale for AC25's eight states.
        same = [m._same_count(df[f],df[1-f],w)*m.N/n for f in (0,1)]
        ref = [mean((int(t>0)-v)*e for t,v,e in zip(df[f],w,df[1-f])) for f in (0,1)]
        results[k] = dict(joint=joint,fork_rate=rate,vs_legacy=gain,vs_best_constant=joint-base-max(mean(d),0),
                          vs_same_rate=mean((a-rate)*b for a,b in zip(w,d)),rate_term=shift,allocation=gain-shift,
                          abs_vs_legacy_bound=mean(abs(a-b) for a,b in zip(w,p['legacy'])),
                          same_count_crossfit_gain=mean(same),reference_minus_policy=mean(ref))
    return dict(policies=results,contrasts=contrasts,
                bootstrap=dict(seed=m.SEED,draws=m.REPS,unit='source_with_all_variants_and_folds',
                               scope='secondary_descriptive'),
                joint=dict(hindsight_extra=(mean(map(abs,d))-abs(mean(d)))/2))


def total(events):
    return dict(n=len(events),**{k:sum(x[k] for x in events) for k in FIELDS})


def costs(d, probes, triples, start, p):
    """Observed data collection versus expected serial cost per routed state."""
    controls = probes[start:]
    solvers = [e for e in d['events'] if e['role']!='C']
    obs = {role:total([e for e in d['events'] if e['role']==role]) for role in ('C','A','B0','BF')}
    one = {}
    for k,w in p.items():
        # Text-only heuristics and fixed mixtures have zero model probes.
        if k in ('neutral','uniform_one'):
            weights = {a:(1 if k=='neutral' else .25) for a in NEUTRAL}
        elif k=='legacy' or k.startswith(('paired_','outcome_')):
            weights = {'legacy':1}
        else:
            weights = {}
        components = dict(probe_calls=sum(weights.values()))
        for field in FIELDS:
            c = mean(sum(t[a][field]*v for a,v in weights.items()) for t in controls)
            s = mean(t['A'][field]+w[i-start]*t['B0'][field]+(1-w[i-start])*t['BF'][field]
                     for (i,_),t in triples.items() if i>=start)
            components[field] = dict(control=c,solver=s,total=c+s)
        one[k] = components
    return dict(collection=total(d['events']),by_role=obs,solvers=total(solvers),
                length_limited=total([e for e in solvers if e['finish']=='length']),
                per_evaluation_pair=one)


def panel(v):
    d,probes,tri = read(v)
    start = 16 if v==25 else 0
    rows = paired_rows(d,tri)
    p,c = policies(d,probes,start)
    if v == 27:
        result = m.score(rows,p,c)
        result['collection'] = d['collection']
        primary = result['contrasts']['paired_mean_minus_legacy']
        result['primary_rule'] = dict(threshold=.01,lower_exceeds_threshold=primary['ci95'][0]>.01)
    else:
        result = development(rows,p)
    result['evaluation_counts'] = empirical(rows)
    result['paired_rows'] = rows
    result['control_summary'] = probe_summary(probes[start:],c)
    result['costs'] = costs(d,probes,tri,start,p)
    if v == 25:
        result['training_counts'] = empirical(paired_rows(d,tri,train=True))
        result['training_probes'] = probe_summary(probes[:start],None)
    return result


def short(v,r):
    a = r['evaluation_counts']
    c = r['costs']['collection']
    print(f"AC{v} | {a['families']} sources, {a['n']} evaluation pairs, {c['n']} total calls")
    if v==27:print('AMENDED holdout. Two inference sessions, 92 + 84 calls. No repeats or refitting.')
    if v==25:
        print('Training counts',r['training_counts'])
    print('Evaluation counts',a['correct'],'| B changes masked by A',a['b_changes_blocked_by_A'])
    print('Collection totals', c)
    print(f"{'policy':<17} {'fork %':>8} {'joint %':>9} {'vs legacy pp':>14} {'bound pp':>10} {'serial s':>9}")
    for name,q in r['policies'].items():
        sec = r['costs']['per_evaluation_pair'][name]['seconds']['total']
        print(f"{name:<17} {100*q['fork_rate']:8.3f} {100*q['joint']:9.4f} {100*q['vs_legacy']:14.5f} "
              f"{100*q['abs_vs_legacy_bound']:10.5f} {sec:9.3f}")
    b = r['contrasts']['paired_mean_minus_legacy']
    print('Paired minus legacy, pp (95%% source bootstrap) %.6f [%.6f, %.6f]'%
          tuple(100*x for x in [b['mean'],*b['ci95']]))
    if v != 25:
        s = r['control_summary']['digit_diagnostic']
        print('Digit reversals at both positions',s['count'],'of 16 | mean change %.4f pp'%
              (100*s['probability_change']))
    if v==27:
        print('AC27 lower endpoint exceeds 1 pp:',r['primary_rule']['lower_exceeds_threshold'])
    print()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--json',action='store_true',help='print all metrics and decomposition fields')
    parser.add_argument('--panel',type=int,choices=[25,26,27],help='restrict output to one panel')
    args = parser.parse_args()
    panels = {v:panel(v) for v in ([args.panel] if args.panel else (25,26,27))}
    if args.json:
        print(json.dumps(panels,indent=2,allow_nan=False))
    else:
        for v,r in panels.items():
            short(v,r)

if __name__=='__main__':
    main()
