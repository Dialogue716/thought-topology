"""RX34 v3.2 analysis. The frozen statistical procedures use only the standard library.
This distribution accepts the archived plan and its three-condition projection.

Usage:
  python rx_analyze.py <RX34 summary json | receipts json | sealed folder> <rx_plan.json> <data dir with ac25.json ... ac31.json> [out.json]

Primary (fixed in rx_plan.json): exact sign tests over the new matched blocks, read at 1,536 output tokens, adjusted
by Holm's step-down procedure at 0.05. Everything else printed here is secondary and labelled so. A forced read-out
whose request failed is counted as failed; it is never counted as a wrong answer.
"""
import collections
import hashlib
import itertools
import json
import math
import random
import re
import sys
from pathlib import Path

BASE, ALPHA = 1536, 0.05


def sign_p(a, b):
    n = a + b
    if n == 0:
        return 1.0
    k = min(a, b)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


def holm(ps):
    order = sorted(range(len(ps)), key=lambda k: ps[k])
    adj, running = [0.0] * len(ps), 0.0
    for rank, k in enumerate(order):
        running = max(running, min(1.0, (len(ps) - rank) * ps[k]))
        adj[k] = running
    return adj


PLAN_SHA = '7d8bb473682d325b6cb9546e3632ac3779b53cc52a128ef3851f95d750fc1e13'
SCHEDULE_SHA = '3861d746805c5c9ada56f04a8f43406fbdeb818ff21a57c1e94938e04567ed77'
HISTORY = {
    25: '061a1bd4e244d57bebddbe3800d58df9b1d61d4595bb7d9dfbb0c6c312db6873',
    26: '500854c5556d64f59a42421c841e9b6a6ad9e04cbdfaeacda2c5664418877a9d',
    27: '6a5c4376faa2d7dc4c22ea1542b2d7f8115c703368c64bb0e5a78d0d0e536861',
    28: '6c676155f914f5f930290e1aa03ba382649732ae5796cb5346b8ab95a11fa8f9',
    31: 'dc33d4652fa18a12b174f73e186dc2550dc0d0734c1f043834052f74c0c845ae',
}

def require(ok, msg):
    if not ok:
        raise ValueError('RX34 HOLD: ' + msg)


def unique_pairs(pairs):
    obj = dict(pairs)
    require(len(obj) == len(pairs), 'duplicate JSON key')
    return obj


def digest(x):
    return hashlib.sha256(json.dumps(x, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(',', ':')).encode()).hexdigest()


def read_json(path, expected=None):
    raw = Path(path).read_bytes()
    if expected is not None:
        require(hashlib.sha256(raw).hexdigest() == expected, 'unexpected file: ' + str(path))
    return json.loads(raw, object_pairs_hook=unique_pairs)


def check_envelope(envelope, review):
    require(type(envelope['complete']) is bool, 'invalid completion flag')
    require(not envelope['complete'] or (review['sampling_complete'] is True
            and review['force_complete'] is True and not review.get('stopped')), 'false completion flag')
    if 'run_id' in envelope:
        require(envelope['run_id']==review['run_id'], 'envelope session mismatch')


def load_review(path):
    """Accept a v3 summary or the final receipt set. No stale review fallback."""
    p = Path(path)
    if p.is_dir():
        files = list(p.glob('*.json')) + list(p.glob('[RF]_[0-9][0-9][0-9]/*.json'))
        require(len({f.name for f in files}) == len(files), 'duplicate receipt name')
        d = {f.name: read_json(f) for f in files}
    else:
        d = read_json(p)
    if 'review' in d:
        review = d['review']
        require(digest(review) == d.get('review_sha256'), 'summary review mismatch')
        check_envelope(d, review)
        for field in ('run_id', 'cap', 'arms'):
            require(d['session'][field] == review[field], 'summary session ' + field)
        if p.name.endswith('_summary.json'):
            sibling = p.with_name(p.name[:-len('_summary.json')] + '_receipts.json')
            if sibling.exists():
                require(load_review(sibling) == review and read_json(sibling)['complete.json']['root'] == d['receipt_root'],
                        'summary does not match its receipt set')
        return review
    require('review.json' in d and 'complete.json' in d, 'use v3 summary, receipts or sealed folder')
    review = d['review.json']
    seal = d['complete.json']
    check_envelope(seal, review)
    inv = seal['inventory']
    require(digest(inv) == seal['root'] and set(d) == set(inv) | {'complete.json'}, 'receipt inventory mismatch')
    require('pre.json' in inv and 'run.json' in inv and 'load_1.json' in inv, 'incomplete session metadata')
    require(all(d['run.json'][k] == review[k] for k in ('run_id','arms','cap')), 'run metadata mismatch')
    session_ids = {v['session']['session_id'] for k,v in d.items() if k.startswith('load_')}
    require(len(session_ids) == 1, 'mixed runtime sessions')
    if 'pre.json' in d:
        pre = d['pre.json']
        require('pre.json' in inv and all(pre[k] == review[k] for k in ('plan','cap','arms')), 'preflight mismatch')
        if 'run_id' in pre:
            require(pre['run_id'] == review['run_id'], 'preflight run mismatch')
    require('review.json' in inv and all(k in d and digest(d[k]) == v for k, v in inv.items()), 'receipt inventory mismatch')
    expected = {'R_o%03d.json' % r['index'] for r in review['rows']}
    require(expected == {k for k in d if k.startswith('R_o')} and expected <= inv.keys(), 'summary/receipt index mismatch')
    requests = {name.replace('R_o','R_i') for name in expected}
    probes = {'F_n%03d.json' % r['index'] for r in review['rows'] if 'reads' in r}
    require(requests == {k for k in d if k.startswith('R_i')} and requests <= inv.keys(), 'intent mismatch')
    require(probes == {k for k in d if k.startswith('F_n')} and probes <= inv.keys(), 'read-out index mismatch')
    require({k.replace('F_n','F_i') for k in probes} == {k for k in d if k.startswith('F_i')}, 'probe intent mismatch')
    for r in review['rows']:
        i = r['index']
        for prefix, suffix in [('R_i','R_o')] + ([('F_i','F_n')] if 'reads' in r else []):
            intent, answer = (d[t+'%03d.json'%i] for t in (prefix,suffix))
            require(intent['run_id'] == answer['run_id'] == review['run_id'] and
                    intent['session_id'] == answer['session_id'] and intent['session_id'] in session_ids and
                    digest(intent) == answer['intent_sha256'], 'request identity mismatch')
            if prefix=='F_i':
                require(intent['response_sha256'] == digest(d['R_o%03d.json'%i]), 'probe origin')
        ask = d['R_i%03d.json' % i]['ask']
        out = d['R_o%03d.json' % i]
        require(all(ask['event'][key] == r[key] for key in ('index','block','role','seed','i','fold','source','panel','round'))
                and ask['spec']['seed']==r['seed'] and ask['spec']['max_tokens']==review['cap'], 'request mismatch')
        require(out['key'] == r['key'] and out['response']['finish'] == r['finish']
                and len(out['response']['ids']) == r['tokens']
                and all(out['score'][key] == r[key] for key in ('correct','valid','value')), 'response mismatch')
        raw = d.get('F_n%03d.json' % i, {}).get('reads', [])
        require([(x['kind'], x['w'], (x.get('read') or {}).get('strict'), 'error' in x) for x in raw] ==
                [(x['kind'], x['w'], x['strict'], x['error']) for x in r.get('reads', [])], 'read-out receipt mismatch')
    return review


def integer(s):
    return isinstance(s, str) and re.fullmatch(r'(?:0|-?[1-9][0-9]{0,63})', s) is not None


def validate(review, plan, keys):
    """Require a contiguous prefix, including immutable role, source and seed assignment."""
    require(review.get('format') == 'RX34-v3' and review.get('tag') == 'RX34' and review.get('run_id'), 'incorrect release')
    require(review['plan'] in (PLAN_SHA, SCHEDULE_SHA), 'wrong plan digest')
    require(type(review['cap']) is int and review['cap'] in (BASE,4096) and review['arms'] == plan['arms']['RXGO'], 'cap or arms')
    require(review['ac25_available'] is True and review['bl']['enabled'] is True and not review['bl']['skipped'], 'scope changed')
    events, rows = plan['events'], review['rows']
    require(isinstance(rows, list) and len(rows) <= len(events) == review['planned'] == review['in_scope'] == 720, 'scope size')
    for key in ('sampling_complete','force_complete'):
        require(type(review[key]) is bool, key + ' flag')
    require(not review['sampling_complete'] or len(rows) == len(events), 'false completion')
    grouped = collections.defaultdict(dict)
    for i, (e, r) in enumerate(zip(events, rows)):
        for field in ('index', 'block', 'role', 'round', 'panel', 'i', 'fold', 'source', 'seed'):
            require(type(r[field]) is type(e[field]) and r[field] == e[field], 'row %d: %s' % (i,field))
        require(r['key'] == keys[e['panel'],e['i']], 'answer key at %d' % i)
        require(type(r['tokens']) is int and 0 < r['tokens'] <= review['cap'] and r['finish'] in ('stop','length')
                and (r['finish'] != 'length' or r['tokens'] == review['cap']), 'response length at %d' % i)
        require(type(r['valid']) is bool and type(r['correct']) is bool and
                ((r['finish'] == 'stop' and integer(r['value'])) if r['valid'] else r['value'] is None)
                and r['correct'] == (r['valid'] and r['value'] == r['key']), 'score at %d' % i)
        require(type(r['seconds']) in (float,int) and math.isfinite(r['seconds']) and r['seconds'] >= 0, 'duration at %d' % i)
        grouped[r['block']][r['role']] = r
    if 0 < len(rows) < len(events) and rows[-1]['block'] == events[len(rows)]['block']:
        grouped.pop(rows[-1]['block'])
    return list(grouped.values())


def check_probes(rows, cap, full, force_complete):
    """Expected index sets prevent a handful of observed checks from satisfying the gate."""
    expected = {'own': set(), 'base': set(), 'cap': set()}
    good, failed, seen, issues = [], [], set(), []
    for r in rows:
        i = r['index']
        if r['valid'] and r['finish'] == 'stop':
            expected['own'].add(i)
        if not finished(r, BASE):
            expected['base'].add(i)
        if cap > BASE and r['finish'] == 'length':
            expected['cap'].add(i)
        for x in r.get('reads', []):
            k = x.get('kind')
            if k not in expected or i not in expected[k] or (i,k) in seen:
                issues.append([i,k,'unexpected or duplicate'])
                continue
            seen.add((i,k))
            if x.get('error') is not False:
                failed.append((r,x))
                continue
            w = x.get('w')
            if not (type(w) is int and (0 <= w < r['tokens'] if k == 'own' else w == (BASE if k == 'base' else cap) - 16)
                    and 'strict' in x and (x['strict'] is None or integer(x['strict']))):
                issues.append([i,k,'invalid read-out'])
                continue
            good.append((r,x))
    coverage = {}
    for k, want in expected.items():
        coverage[k] = dict(expected=len(want), missing=sorted(i for i in want if (i,k) not in seen),
                           failed=[r['index'] for r,x in failed if x['kind']==k],
                           obtained=sum(x['kind']==k for r,x in good))
    own = [(r,x) for r,x in good if x['kind']=='own']
    agree = sum(x['strict'] == r['value'] for r,x in own)
    own_ok = (bool(own) and len(own) == len(expected['own']) and 10*agree >= 9*len(own)
              and not any(k=='own' for _,k,_ in issues))
    clean = not issues and not failed and all(not c['missing'] for c in coverage.values())
    result = dict(requests=sum(len(r.get('reads',[])) for r in rows), failed=len(failed),
                  own=dict(n=len(own), agree=agree, expected=len(expected['own']), meets_gate=own_ok),
                  usable=bool(full and force_complete and own_ok and clean),
                  coverage=coverage, issues=issues, force_complete=force_complete)
    return result, good


def finished(r, t):
    return r['finish'] == 'stop' and r['tokens'] <= t


def hit(r, t):
    return int(finished(r, t) and r['correct'])


def ttf(r, t):
    return r['tokens'] if finished(r, t) else t + 1


def contrast(blocks, t, a, b):
    g2 = [g for g in blocks if a in g and b in g]
    d = dict(a=a, b=b, blocks=len(g2), a_hits=sum(hit(g[a], t) for g in g2), b_hits=sum(hit(g[b], t) for g in g2),
             a_done=sum(finished(g[a], t) for g in g2), b_done=sum(finished(g[b], t) for g in g2),
             a_only=sum(hit(g[a], t) > hit(g[b], t) for g in g2), b_only=sum(hit(g[a], t) < hit(g[b], t) for g in g2),
             a_sooner=sum(ttf(g[a], t) < ttf(g[b], t) for g in g2), a_later=sum(ttf(g[a], t) > ttf(g[b], t) for g in g2))
    d['tie'] = d['blocks'] - d['a_sooner'] - d['a_later']
    d['p_correct'], d['p_sooner'] = sign_p(d['a_only'], d['b_only']), sign_p(d['a_sooner'], d['a_later'])
    return d


def source_level(diffs, draws=20000, seed=3401):
    """diffs: {source: [difference per block]}. Equal weight per source. Bootstrap interval and sign-flip test over sources."""
    means = [sum(v) / len(v) for v in (diffs[k] for k in sorted(diffs)) if v]
    k = len(means)
    if k == 0:
        return None
    est = sum(means) / k
    rng = random.Random(seed)
    boot = sorted(sum(rng.choice(means) for _ in range(k)) / k for _ in range(draws))
    nz = [m for m in means if abs(m) > 1e-12]
    obs = abs(sum(nz))
    if len(nz) <= 20:
        count = sum(abs(sum(s * m for s, m in zip(signs, nz))) >= obs - 1e-12 for signs in itertools.product((1, -1), repeat=len(nz)))
        p, how = count / 2 ** len(nz), 'exact'
    else:
        r2, n = random.Random(seed + 1), 200000
        p, how = (1 + sum(abs(sum(m if r2.random() < .5 else -m for m in nz)) >= obs - 1e-12 for _ in range(n))) / (n + 1), 'Monte Carlo, 200,000 draws'
    return dict(sources=k, estimate_pp=100 * est, low_pp=100 * boot[int(.025 * draws)], high_pp=100 * boot[int(.975 * draws) - 1],
                positive=sum(m > 1e-12 for m in means), negative=sum(m < -1e-12 for m in means), zero=k - len(nz), p=p, p_method=how)


def old_outcomes(D):
    """Earlier matched outcomes at cap 1,536. BF/B0: the 96 original triples, AC28 at 1,536 and AC31. BF/BL and BL/B0: AC31 only."""
    out, near = {k: collections.defaultdict(list) for k in (('BF', 'B0'), ('BF', 'BL'), ('BL', 'B0'))}, {}
    for v in (25, 26, 27):
        d = D[v]
        first = 24 if v == 25 else 80
        for t in d['tasks']:
            near[v, t['i']] = t.get('near')
        for j in range(first, first + 96, 3):
            g = {e['role']: e for e in d['events'][j:j + 3]}
            out['BF', 'B0'][d['tasks'][g['A']['i']]['source']].append(g['BF']['hit'] - g['B0']['hit'])
    fam = [t['source'] for t in D[27]['tasks']]
    g28, g31 = collections.defaultdict(dict), collections.defaultdict(dict)
    for e in D[28]['events']:
        if e['cap'] == 1536:
            g28[e['family'], e['round']][e['role']] = e
    for e in D[31]['events']:
        g31[e['family'], e['round'], e['replicate']][e['role']] = e
    for k, g in g28.items():
        if 'B0' in g and 'BF' in g:
            out['BF', 'B0'][fam[k[0]]].append(g['BF']['hit'] - g['B0']['hit'])
    for k, g in g31.items():
        for a, b in out:
            if a in g and b in g:
                out[a, b][fam[k[0]]].append(g[a]['hit'] - g[b]['hit'])
    return out, near


def verdict(ahead, behind, p_adjusted):
    if ahead > behind and p_adjusted < ALPHA:
        return 'replicated on these tasks'
    if ahead > behind:
        return 'same direction, not significant'
    return 'not replicated'


def show(x, indent='    '):
    return ('%s%-2s vs %-2s: blocks %3d | correct %3d vs %3d | only %s %2d, only %s %2d (p %.3g) | sooner %3d, later %3d, tie %3d (p %.3g)'
            % (indent, x['a'], x['b'], x['blocks'], x['a_hits'], x['b_hits'], x['a'], x['a_only'], x['b'], x['b_only'], x['p_correct'],
               x['a_sooner'], x['a_later'], x['tie'], x['p_sooner']))


def main():
    if len(sys.argv) not in (4,5):
        raise SystemExit(__doc__)
    schedule = Path(sys.argv[2]).read_bytes()
    require(hashlib.sha256(schedule).hexdigest() in (PLAN_SHA, SCHEDULE_SHA), 'unexpected plan')
    plan = json.loads(schedule, object_pairs_hook=unique_pairs)
    review = load_review(sys.argv[1])
    hist = {v:read_json(Path(sys.argv[3]) / ('ac%d.json' % v), sha) for v, sha in HISTORY.items()}
    keys = {(v,t['i']):str(t['gb']) for v in (25,26,27) for t in hist[v]['tasks']}
    blocks = validate(review, plan, keys)
    cap, rows, arms = review['cap'], review['rows'], review['arms']
    old, near = old_outcomes(hist)
    full = review['sampling_complete'] and len(blocks)==256 and not review.get('stopped')
    force, good = check_probes(rows, cap, full, review['force_complete'])
    first = lambda g: next(iter(g.values()))
    line = '-' * 110
    out = dict(cap=cap, arms=arms, calls=len(rows), blocks=len(blocks), stopped=review.get('stopped'), plan_sha256=review.get('plan'),
               calls_by_condition=dict(collections.Counter(r['role'] for r in rows)), sources=len({r['source'] for r in rows}),
               bl=review.get('bl'), run_id=review['run_id'], sampling_complete=full,
               descriptive_only=not full, excluded_calls=len(rows)-sum(map(len,blocks)),
               forced=force, interpretation='Fixed tasks. Conditional on independent fair non-tied directions under each null. '
               'Earlier stopping is a distinct endpoint. Source-weighted effects are descriptive. '
               'Budget curves censor the same trajectories and do not establish a mechanism.')
    out['blocks_by_round'] = dict(collections.Counter(first(g)['round'] for g in blocks))
    out['blocks_by_collection'] = dict(collections.Counter('AC%d' % first(g)['panel'] for g in blocks))
    out['source_count_by_pair'] = {a+'-'+b:len({g[a]['source'] for g in blocks if a in g and b in g})
                                   for a,b in (('BF','B0'), ('BF','BL'), ('BL','B0'))}
    out['history_sha256'] = HISTORY
    out['review_sha256'] = digest(review)
    out['notes'] = ['No discordant pairs gives p=1 and supplies no information about equivalence.',
                    'Earlier records informed allocation. Only new blocks enter the primary tests.',
                    'The first round covers all planned states only when complete. Later rounds oversample 15 sources.',
                    'BL omits states without a valid final line, including the entire paint source.',
                    'Source intervals and sign flips summarize these sources. They do not establish population transfer.']
    print('RX34 analysis | cap used %d | conditions %s | calls %d %s | blocks %d | sources %d | sampling stop: %s'
          % (cap, '/'.join(arms), len(rows), dict(sorted(out['calls_by_condition'].items())), len(blocks), out['sources'],
             review.get('stopped') or ('all planned calls done' if full else 'incomplete')))
    print(out['interpretation'])
    for note in out['notes']:
        print(note)
    print('Full sampling validation:', full, '| excluded unpaired calls:', out['excluded_calls'])
    if not full:
        print('INCOMPLETE: descriptive only. No replication decision. Elapsed-time stopping can select on length.')
    print('blocks by round:', dict(sorted(collections.Counter(first(g)['round'] for g in blocks).items())),
          '| by collection:', dict(sorted(collections.Counter('AC%d' % first(g)['panel'] for g in blocks).items())))
    tok, sec = sum(r['tokens'] for r in rows), sum(r['seconds'] for r in rows)
    print('output tokens %d in %.0f s of generation = %.1f tokens/s' % (tok, sec, tok / sec if sec else float('nan')))

    print(line + '\nPRIMARY (pre-specified; read at 1,536 output tokens; Holm step-down at %.2f over the three planned tests)' % ALPHA)
    tests = []
    for number, (kind, a, b) in enumerate(plan['primary'], 1):
        x = contrast(blocks, BASE, a, b)
        if full:
            ahead, behind, p = (x['a_sooner'], x['a_later'], x['p_sooner']) if kind == 'sooner' else (x['a_only'], x['b_only'], x['p_correct'])
            tests.append(dict(id='P%d'%number, kind=kind, a=a, b=b, informative=bool(ahead+behind), blocks=x['blocks'], ahead=ahead, behind=behind, p=p, table=x))
        else:
            print('  %s, %s vs %s: incomplete, no verdict' % (kind, a, b))
    for t, adj in zip(tests, holm([t['p'] for t in tests])):
        t['p_holm'], t['verdict'] = adj, verdict(t['ahead'], t['behind'], adj)
        what = 'finishes sooner' if t['kind'] == 'sooner' else 'correct answer '
        print('  %s, %s vs %s: %s ahead in %d blocks, behind in %d (of %d) | exact sign test p = %.3g, Holm-adjusted p = %.3g | %s'
              % (what, t['a'], t['b'], t['a'], t['ahead'], t['behind'], t['blocks'], t['p'], t['p_holm'], t['verdict']))
    out['primary'] = tests
    if not full:
        out['whole_block_counts'] = []
        for kind, a, b in plan['primary']:
            x = contrast(blocks, BASE, a, b)
            ahead, behind = (x['a_sooner'], x['a_later']) if kind == 'sooner' else (x['a_only'], x['b_only'])
            out['whole_block_counts'].append(dict(kind=kind, a=a, b=b, blocks=x['blocks'],
                sources=out['source_count_by_pair'][a+'-'+b], ahead=ahead, behind=behind,
                a_hits=x['a_hits'], b_hits=x['b_hits']))
        out.update(estimate={}, budget=[], tables={}, secondary={},
                   predictions={'P5': {'eligible': False}})
        if len(sys.argv) > 4:
            with Path(sys.argv[4]).open('x', encoding='utf-8') as dest:
                json.dump(out, dest, indent=1, sort_keys=True, allow_nan=False)
        return
    for a, b in (('BF', 'B0'), ('BF', 'BL')):
        x = contrast(blocks, BASE, a, b)
        if x['blocks']:
            print('     success in the %d blocks with both: %s %d (%.1f%%), %s %d (%.1f%%) | finished within 1,536: %d, %d'
                  % (x['blocks'], a, x['a_hits'], 100 * x['a_hits'] / x['blocks'], b, x['b_hits'], 100 * x['b_hits'] / x['blocks'], x['a_done'], x['b_done']))

    print(line + '\nESTIMATES (descriptive, additional BL pooling is secondary, sources weighted equally; 95% bootstrap interval over sources; sign-flip test over sources)')
    out['estimate'] = {}
    for a, b in (('BF', 'B0'), ('BF', 'BL'), ('BL', 'B0')):
        new = collections.defaultdict(list)
        for g in blocks:
            if a in g and b in g:
                new[g[a]['source']].append(hit(g[a], BASE) - hit(g[b], BASE))
        if not new:
            continue
        both = {s: list(new.get(s, [])) + list(old[a, b].get(s, [])) for s in sorted(set(new) | set(old[a, b]))}
        res = dict(new=source_level(new), earlier=source_level(old[a, b]), together=source_level(both))
        out['estimate']['%s-%s' % (a, b)] = res
        for label, s in (('new blocks', res['new']), ('earlier data, for reference', res['earlier']), ('earlier and new together', res['together'])):
            if s:
                print('  %s - %s, %-28s %+6.2f pp [%+6.2f, %+6.2f] | %2d sources: %2d positive, %2d negative, %2d zero | p = %.3g (%s)'
                      % (a, b, label + ':', s['estimate_pp'], s['low_pp'], s['high_pp'], s['sources'], s['positive'], s['negative'], s['zero'], s['p'], s['p_method']))

    print(line + '\nSECONDARY')
    out['secondary'] = {}
    out['secondary']['BF-BL'] = contrast(blocks, BASE, 'BF', 'BL')
    x = contrast(blocks, BASE, 'BL', 'B0')
    if x['blocks']:
        out['secondary']['BL-B0'] = x
        print('  last line only against no first answer, at 1,536:')
        print(show(x))
    out['tables'] = {}
    for title, key in (('by collection', lambda g: 'AC%d' % first(g)['panel']),
                       ('near and far task pairs', lambda g: {True: 'near', False: 'far'}.get(near.get((first(g)['panel'], first(g)['i'])), 'unmarked')),
                       ('first round (all sources once) and later rounds (the 15 varying sources)', lambda g: 'round 0' if first(g)['round'] == 0 else 'rounds 1-4')):
        print('  %s, at 1,536:' % title)
        for label in sorted({key(g) for g in blocks}):
            sub = [g for g in blocks if key(g) == label]
            for a, b in (('BF', 'B0'), ('BF', 'BL')):
                x = contrast(sub, BASE, a, b)
                if x['blocks']:
                    out['tables']['%s | %s | %s-%s' % (title, label, a, b)] = x
                    print(show(x, '    %-10s ' % label))

    print('  success by output budget (the same calls read as if cut at each budget):')
    print('    budget | finished B0, BL, BF | correct B0, BL, BF | BF vs B0: only BF, only B0, sign p | BF vs BL: only BF, only BL, sign p')
    common = [g for g in blocks if all(a in g for a in arms)]
    out['budget'] = []
    for t in [t for t in plan['grid'] if t <= cap]:
        per = {role: dict(n=sum(role in g for g in common), done=sum(finished(g[role], t) for g in common if role in g),
                          hits=sum(hit(g[role], t) for g in common if role in g)) for role in ('B0', 'BL', 'BF')}
        x, y = contrast(common, t, 'BF', 'B0'), contrast(common, t, 'BF', 'BL')
        out['budget'].append(dict(budget=t, per=per, bf_b0=x, bf_bl=y, bf_b0_all_pairs=contrast(blocks,t,'BF','B0')))
        print('    %6d | %3d, %3d, %3d | %3d, %3d, %3d | %3d, %3d, %.3g | %3d, %3d, %.3g'
              % (t, per['B0']['done'], per['BL']['done'], per['BF']['done'], per['B0']['hits'], per['BL']['hits'], per['BF']['hits'],
                 x['a_only'], x['b_only'], x['p_correct'], y['a_only'], y['b_only'], y['p_correct']))
    print('    (common support, calls per condition: B0 %d, BL %d, BF %d)' % tuple(sum(role in g for g in common) for role in ('B0', 'BL', 'BF')))

    print('  own agreement: %(agree)d / %(n)d successful read-outs, %(expected)d expected' % force['own'])
    print('  forced read-outs: %s' % ('eligible secondary intervention' if force['usable'] else 'WITHHELD: incomplete or failed quality gate.'))
    if force['usable']:
        base = [(r, x) for r, x in good if x['kind'] == 'base']
        for role in arms:
            sub = [(r, x) for r, x in base if r['role'] == role]
            out['forced']['base_' + role] = dict(n=len(sub), correct=sum(x['strict'] == r['key'] for r, x in sub), no_integer=sum(x['strict'] is None for r, x in sub))
            print('    at 1,520 tokens, %s answers not finished by 1,536: %d read, %d give the right value, %d give no clean integer'
                  % (role, len(sub), out['forced']['base_' + role]['correct'], out['forced']['base_' + role]['no_integer']))
        fb = {r['index']: x for r, x in base}
        known = lambda r: finished(r, BASE) or r['index'] in fb
        forced_hit = lambda r: hit(r, BASE) or int(r['index'] in fb and fb[r['index']]['strict'] == r['key'])
        out['forced']['made_to_answer'] = {}
        for a, b in (('BF', 'B0'), ('BF', 'BL')):
            have = [g for g in blocks if a in g and b in g and known(g[a]) and known(g[b])]
            if have:
                x, y = sum(forced_hit(g[a]) > forced_hit(g[b]) for g in have), sum(forced_hit(g[a]) < forced_hit(g[b]) for g in have)
                out['forced']['made_to_answer']['%s-%s' % (a, b)] = dict(blocks=len(have), a=sum(forced_hit(g[a]) for g in have),
                                                                         b=sum(forced_hit(g[b]) for g in have), a_only=x, b_only=y, p=sign_p(x, y))
                print('    if every answer is made to answer at 1,536 (own answer if finished, forced read-out if not), %s vs %s: %d vs %d of %d blocks | only %s %d, only %s %d | sign p = %.3g'
                      % (a, b, sum(forced_hit(g[a]) for g in have), sum(forced_hit(g[b]) for g in have), len(have), a, x, b, y, sign_p(x, y)))
        late = [(r, x) for r, x in base if r['finish'] == 'stop' and r['valid']]
        if late:
            same = sum(x['strict'] == r['value'] for r, x in late)
            out['forced']['late_finishers'] = dict(n=len(late), forced_equals_later_own=same, later_correct=sum(r['correct'] for r, x in late),
                                                   forced_correct=sum(x['strict'] == r['key'] for r, x in late))
            print('    answers that finished later than 1,536: the forced value at 1,520 equals the value they later gave in %d of %d (later correct %d, forced correct %d)'
                  % (same, len(late), out['forced']['late_finishers']['later_correct'], out['forced']['late_finishers']['forced_correct']))
        for role in arms:
            sub = [(r, x) for r, x in good if x['kind'] == 'cap' and r['role'] == role]
            if sub:
                out['forced']['cap_' + role] = dict(n=len(sub), correct=sum(x['strict'] == r['key'] for r, x in sub))
                print('    at %d tokens, %s answers still unfinished at %d: %d read, %d give the right value' % (cap - 16, role, cap, len(sub), out['forced']['cap_' + role]['correct']))

    out['predictions'] = {'P%d'%i: test['verdict'] if test else 'withheld'
                          for i, test in enumerate(tests or [None]*3, 1)}
    out['predictions']['P4'] = dict(secondary=True, table=out['secondary'].get('BL-B0'),
                                    interpretation='A small contrast cannot certify equivalence.')
    out['predictions']['P5'] = dict(eligible=full and cap==4096, secondary=True, differences={},
                                    interpretation='Paired net hits at two budgets. No causal verdict.')
    if full and cap==4096:
        for field in ('bf_b0_all_pairs','bf_b0','bf_bl'):
            lo, hi = (next(t[field] for t in out['budget'] if t['budget']==n) for n in (BASE,cap))
            gap1, gap2 = (x['a_hits'] - x['b_hits'] for x in (lo,hi))
            out['predictions']['P5']['differences'][field] = dict(
                blocks=lo['blocks'], net_1536=gap1, net_4096=gap2,
                ratio=gap2/gap1 if gap1>0 else None,
                sooner_4096=hi['a_sooner'], later_4096=hi['a_later'])
    out['predictions']['P6'] = dict(own_gate=force['own']['meets_gate'] and full, usable=force['usable'])
    if not full:
        print('Partial coverage. Do not report a confirmatory verdict.')
    print(line + '\nFOR THE REPORT (numbers above; wording to be revised by the author)')
    for t in tests:
        e = out['estimate'].get('%s-%s' % (t['a'], t['b']), {}).get('new')
        print('  Table 2 row | RX34 fresh seeds, %s vs %s, %s | %d blocks, %d sources | %d vs %d, sign p = %.3g (Holm %.3g) | source-level %s | pre-specified | %s'
              % (t['a'], t['b'], 'finishes sooner' if t['kind'] == 'sooner' else 'correct', t['blocks'], e['sources'] if e else 0, t['ahead'], t['behind'], t['p'], t['p_holm'],
                 '%+.1f pp [%+.1f, %+.1f]' % (e['estimate_pp'], e['low_pp'], e['high_pp']) if e and t['kind'] == 'correct' else 'n/a', t['verdict']))
    print('  Scope sentence: RX34 reuses stored states. The three-arm curve restricts to BL-eligible blocks. No generalization to fresh tasks is tested.')
    if len(sys.argv) > 4:
        with Path(sys.argv[4]).open('x', encoding='utf-8') as dest:
            json.dump(out, dest, indent=1, sort_keys=True, allow_nan=False)
        print('written', sys.argv[4])


if __name__ == '__main__':
    try:
        main()
    except (OSError, KeyError, ValueError, TypeError, IndexError, AttributeError, OverflowError) as exc:
        raise SystemExit('RX34 analysis stopped: %s' % exc) from None
