"""Audit a complete clean AC26/AC27 panel using the Python standard library.

    python3 -IB legacy/length_audit27.py data/ac26.json

The input is the compact export AFTER the upstream receipt and token checks.
The compact data cannot verify EOS IDs or re-parse raw answers. Output lengths
include the terminal EOS for natural stops. Keeping the last token preserves
the score. Cutting even that one token leaves a length failure under TT19.

No sampling, re-fitting or recomputation of quotations. Reducing A holds the
original BF prompt fixed, even where the shorter A would change it. This is
a mechanical score diagnostic, not a replay of an alternative generation.
"""
import argparse
from collections import Counter
import hashlib
import itertools
import json
import math
from pathlib import Path

CAPS = (512, 768, 1024, 1280, 1536)
CAP = CAPS[-1]
ROLES = ('A', 'B0', 'BF')
CELLS = {'legacy', 'd0_first', 'd0_last', 'd1_first', 'd1_last'}
STATES = ('hit', 'format', 'wrong', 'length', 'cut_stop')
ARMS = ('fork', 'pass')
JOINT = ('neither', 'fork', 'pass', 'both')


def check(condition, problem):
    if not condition:
        raise ValueError(problem)


def finite(x):
    return type(x) in (float, int) and math.isfinite(x)


def seed(v, e):
    fields = ['AC'+str(v), 'sample', e['i'], e['fold'], e['role'][0], e.get('cell')]
    return int(hashlib.sha256(json.dumps(fields, separators=(',', ':')).encode()).hexdigest()[:8], 16) & 0x7fffffff


def validate(data):
    """Reconstruct all 32 triples without using any pre-aggregated scores."""
    check(isinstance(data, dict) and data.get('status', 'complete') == 'complete', 'panel not complete')
    v, tasks, events = data['version'], data['tasks'], data['events']
    check(type(v) is int and v in (26, 27) and isinstance(tasks, list) and len(tasks) == 16
          and isinstance(events, list) and len(events) == 176, 'need 16 tasks, 80 controls and 96 solutions')
    for i, t in enumerate(tasks):
        check(type(t['i']) is int and t['i'] == i and type(t['near']) is bool
              and all(isinstance(t[k], str) and t[k].strip() for k in ('source', 'A', 'B'))
              and all(type(t[k]) in (int, str) and str(t[k]).strip() for k in ('ga', 'gb')), 'task fields')
        check(v != 26 or type(t['lexical_high']) is bool, 'AC26 lexical flag')
    check(set(Counter(t['source'] for t in tasks).values()) == {2 if v == 26 else 1}, 'source multiplicities')
    for name, s in itertools.product(('paired', 'outcome'), (94391, 196613, 541349)):
        p = data['predictions'][f'{name}_{s}']
        check(isinstance(p, list) and len(p) == 16 and all(finite(x) and 0 <= x <= 1 for x in p), 'predictions')
    controls = set()
    for j, e in enumerate(events):
        check(all(type(e[k]) is int for k in ('i', 'index', 'fold', 'seed', 'input_tokens', 'output_tokens'))
              and e['index'] == j and 0 <= e['i'] < 16 and 0 < e['input_tokens'] <= 20480-CAP
              and finite(e['seconds']) and e['seconds'] >= 0 and e['role'] in ('C', *ROLES)
              and e['seed'] == seed(v, e), 'invalid event metadata')
        if j < 80:
            check(e['role'] == 'C' and e['fold'] == -1 and e['output_tokens'] == 1 and finite(e['z'])
                  and type(e['fork']) is int and e['fork'] in (0, 1), 'invalid control')
            controls.add((e['i'], e['cell']))
        else:
            check(e['role'] in ROLES and e.get('cell') is None and e['fold'] == (j-80)//48
                  and 0 < e['output_tokens'] <= CAP and e['finish'] in ('length', 'stop')
                  and type(e['hit']) is int and e['hit'] in (0, 1) and type(e['valid']) is bool
                  and (e['valid'] or not e['hit'])
                  and (e['finish'] == 'stop' or (e['output_tokens'] == CAP and not e['valid'])),
                  'inconsistent solver record')
    check(controls == set(itertools.product(range(16), CELLS)), 'control roster')
    check(len({e['seed'] for e in events}) == 144, 'seed collisions')
    rows = {}
    for j in range(80, 176, 3):
        a, u, w = events[j:j+3]
        key = a['i'], a['fold']
        check(key not in rows and key == (u['i'], u['fold']) == (w['i'], w['fold'])
              and a['role'] == 'A' and {u['role'], w['role']} == {'B0', 'BF'}
              and u['seed'] == w['seed'] != a['seed'], 'triple mismatch')
        rows[key] = {e['role']:e for e in (a, u, w)}
    check(set(rows) == set(itertools.product(range(16), range(2))), 'missing pair or round')
    for i in range(16):
        check(len({rows[i,f]['B0']['index'] < rows[i,f]['BF']['index'] for f in range(2)}) == 2,
              'B order did not reverse')
    return rows


def state(e, cap):
    if e['finish'] == 'length':
        return 'length'
    if e['output_tokens'] > cap:
        return 'cut_stop'
    return 'hit' if e['hit'] else ('wrong' if e['valid'] else 'format')


def joint(a, b, f):
    return JOINT[(b == 'hit') + 2*(f == 'hit')] if a == 'hit' else 'neither'


def by_role(events, cap):
    counts = Counter(state(e, cap) for e in events)
    return dict(**{k: counts[k] for k in STATES},
                retained_stop=sum(counts[k] for k in ('hit', 'wrong', 'format')),
                eos_at_cap=sum(e['finish'] == 'stop' and e['output_tokens'] == cap for e in events),
                length_total=counts['length']+counts['cut_stop'],
                lost_hits=sum(e['hit'] for e in events if e['output_tokens'] > cap),
                output_tokens=sum(min(cap, e['output_tokens']) for e in events))


def summary(cases):
    cells = Counter(c['joint'] for c in cases)
    wins = {k:Counter() for k in ARMS}
    masked = {k:Counter() for k in ARMS}
    for c in cases:
        a, b, f = c['states']
        winner = joint('hit', b, f)
        if winner in ARMS:
            if a == 'hit':
                wins[winner][f if winner == 'fork' else b] += 1
            else:
                masked[winner][a] += 1
    return dict(n=len(cases), cells={k: cells[k] for k in JOINT},
                fork_hits=cells['both']+cells['fork'], pass_hits=cells['both']+cells['pass'],
                fork_minus_pass=cells['fork']-cells['pass'],
                joint_wins_by_losing_B_reason=wins, B_wins_masked_by_A_reason=masked)


def scenario(data, rows, a_cap, b_cap):
    caps = dict(A=a_cap, B0=b_cap, BF=b_cap)
    roles = {r:by_role([row[r] for row in rows.values()], caps[r]) for r in ROLES}
    transitions, movement, changes = Counter(), Counter(), Counter()
    changed_pairs = []
    ties, repeated, one_round, reversals = [], [], [], []
    cases = []
    for i in range(16):
        pair = []
        for f in range(2):
            row = rows[i,f]
            statuses = [state(row[k], caps[k]) for k in ROLES]
            before = joint(*(state(row[k], CAP) for k in ROLES))
            after = joint(*statuses)
            movement[before+'->'+after] += 1
            pair.append(dict(i=i, source=data['tasks'][i]['source'], fold=f,
                             states=statuses, joint=after, baseline_joint=before))
        c, d = pair
        u, w = c['joint'], d['joint']
        transitions[u+'->'+w] += 1
        if u in ARMS and w in ARMS:
            (repeated if u == w else reversals).append(i)
        elif u in ARMS or w in ARMS:
            one_round.append(i)
        else:
            ties.append(i)
        delta = {k:s+'->'+t for k, s, t in zip(ROLES, c['states'], d['states'])
                 if (s == 'hit') != (t == 'hit')}
        changes.update(k+' '+v for k, v in delta.items())
        if u != w:
            changed_pairs.append(dict(i=i, source=c['source'], transition=u+'->'+w, role_hit_changes=delta))
        cases.extend(pair)
    return dict(caps=caps, roles=roles, pooled=summary(cases),
                by_round=[summary(cases[f::2]) for f in range(2)],
                A_outputs_shortened_with_frozen_BF=sum(r['A']['output_tokens'] > a_cap for r in rows.values()),
                joint_baseline_to_cap=movement,
                rounds=dict(joint_transitions=transitions, role_hit_changes=changes, joint_changes=changed_pairs,
                            tied_both=ties, repeated_winner=repeated, single_winner_round=one_round,
                            opposite_winners=reversals),
                cases=cases)


def analyze(data):
    rows = validate(data)
    return dict(panel=data['version'], observed_cap=CAP, n_pairs=16, rounds=2,
                interpretation='Mechanical strict scoring of recorded paths only. Prompts and original BF quotations frozen. '
                'No new generations, predictions of longer-cap effects, or causal claims.',
                legend=dict(states='A, B0, BF. hit, format and wrong are retained natural stops. '
                            'length was already capped at 1536. cut_stop loses its original EOS under a smaller cap.',
                            boundary='A stop count includes EOS. Equality retains the stop. A recorded length never scores.',
                            joint='fork only = A and B0, pass only = A and BF. both and neither are ties.',
                            rounds='State indices. A change from a tie to one winner is not a reversal. '
                            'role_hit_changes can count several responses per state.',
                            units='Counts of triples unless otherwise labelled. Output tokens exclude controls.'),
                all_roles={str(t):scenario(data, rows, t, t) for t in CAPS},
                B_only={str(t):scenario(data, rows, CAP, t) for t in CAPS})


def read(path):
    raw = path.read_bytes()
    manifest = path.with_name('SHA256SUMS')
    if manifest.is_file():
        hashes = [s.split('  ', 1)[0] for s in manifest.read_text().splitlines() if s.endswith('  '+path.name)]
        check(hashes == [hashlib.sha256(raw).hexdigest()], 'panel checksum')
    return json.loads(raw)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('path', type=Path)
    try:
        result = analyze(read(cli.parse_args().path))
    except (ValueError, KeyError, AttributeError, TypeError, IndexError, OSError, OverflowError) as exc:
        cli.error(str(exc))
    print(json.dumps(result, ensure_ascii=False, allow_nan=False))


if __name__ == '__main__':
    main()
