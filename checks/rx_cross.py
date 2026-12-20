"""Independent cross-check of the three pre-specified RX34 tests (standard library only).

Usage: python3 -I -B rx_cross.py <RX34 summary or receipts json> <rx_plan.json> [out.json]

Reads the per-call rows of an RX34 v3.2 result with the v3 receipt schema, rebuilds the matched blocks from the frozen plan, reads every
outcome at 1,536 output tokens and recomputes the three planned exact sign tests with Holm's step-down adjustment.
It shares no code with rx_analyze.py. Agreement of the two is the check. This script decides nothing itself.
"""
import collections
import json
import sys
from fractions import Fraction
from math import comb
from pathlib import Path

BASE, ALPHA = 1536, Fraction(5, 100)
PLAN_SHA = '7d8bb473682d325b6cb9546e3632ac3779b53cc52a128ef3851f95d750fc1e13'


SCHEDULE_SHA = '3861d746805c5c9ada56f04a8f43406fbdeb818ff21a57c1e94938e04567ed77'


def rows_of(path):
    d = json.loads(Path(path).read_bytes())
    if 'review' in d:                      # summary envelope
        return d['review'], bool(d.get('complete'))
    if 'review.json' in d:                 # receipts
        return d['review.json'], bool(d['complete.json'].get('complete'))
    raise SystemExit('not an RX34 v3 summary or receipt file')


def two_sided_sign(a, b):
    """Exact two-sided sign test: P(X <= min) + P(X >= max) for X ~ Binomial(a + b, 1/2), capped at 1."""
    n = a + b
    if n == 0:
        return Fraction(1)
    lo, hi = min(a, b), max(a, b)
    tail = sum(comb(n, k) for k in range(0, lo + 1)) + sum(comb(n, k) for k in range(hi, n + 1))
    return min(Fraction(1), Fraction(tail, 2 ** n))


def holm(ps):
    order = sorted(range(len(ps)), key=lambda k: ps[k])
    out, running = [None] * len(ps), Fraction(0)
    for rank, k in enumerate(order):
        running = max(running, min(Fraction(1), (len(ps) - rank) * ps[k]))
        out[k] = running
    return out


def main():
    import hashlib
    review, complete_flag = rows_of(sys.argv[1])
    plan_bytes = Path(sys.argv[2]).read_bytes()
    if hashlib.sha256(plan_bytes).hexdigest() not in (PLAN_SHA, SCHEDULE_SHA):
        raise SystemExit('plan file is not the frozen plan')
    plan = json.loads(plan_bytes)
    if review['plan'] not in (PLAN_SHA, SCHEDULE_SHA) or review['arms'] != plan['arms']['RXGO']:
        raise SystemExit('incorrect review binding')
    events, rows = plan['events'], review['rows']
    if len(rows) > len(events):
        raise SystemExit('more rows than planned calls')
    for e, r in zip(events, rows):         # the result must be a prefix of the plan, call for call
        for f in ('index', 'block', 'role', 'round', 'panel', 'i', 'fold', 'source', 'seed'):
            if r[f] != e[f]:
                raise SystemExit('row %d does not match the plan in %s' % (e['index'], f))
    blocks = collections.defaultdict(dict)
    for r in rows:
        blocks[r['block']][r['role']] = r
    planned = collections.Counter(e['block'] for e in events)
    whole = {b: g for b, g in blocks.items() if len(g) == planned[b]}          # only blocks with all their calls
    all_done = len(rows) == len(events) == 720 and len(whole) == 256 and not review.get('stopped') and review['sampling_complete'] is True

    done = lambda r: r['finish'] == 'stop' and r['tokens'] <= BASE
    hit = lambda r: int(done(r) and bool(r['correct']))
    ttf = lambda r: r['tokens'] if done(r) else BASE + 1

    def pair(a, b):
        g2 = [g for g in whole.values() if a in g and b in g]
        return dict(blocks=len(g2), sources=len({g[a]['source'] for g in g2}),
                    a_hits=sum(hit(g[a]) for g in g2), b_hits=sum(hit(g[b]) for g in g2),
                    a_only=sum(hit(g[a]) > hit(g[b]) for g in g2), b_only=sum(hit(g[a]) < hit(g[b]) for g in g2),
                    a_sooner=sum(ttf(g[a]) < ttf(g[b]) for g in g2), a_later=sum(ttf(g[a]) > ttf(g[b]) for g in g2))

    tests = []
    for kind, a, b in (('sooner', 'BF', 'B0'), ('correct', 'BF', 'B0'), ('correct', 'BF', 'BL')):
        x = pair(a, b)
        ahead, behind = (x['a_sooner'], x['a_later']) if kind == 'sooner' else (x['a_only'], x['b_only'])
        tests.append(dict(kind=kind, a=a, b=b, blocks=x['blocks'], sources=x['sources'], ahead=ahead, behind=behind,
                          a_hits=x['a_hits'], b_hits=x['b_hits'], p=two_sided_sign(ahead, behind)))
    if [tuple(t) for t in plan['primary']] != [(t['kind'], t['a'], t['b']) for t in tests]:
        raise SystemExit('the plan lists different primary tests')
    for t, adj in zip(tests, holm([t['p'] for t in tests])):
        t['p_holm'] = adj
        t['verdict'] = ('replicated on these tasks' if t['ahead'] > t['behind'] and adj < ALPHA else
                        'same direction, not significant' if t['ahead'] > t['behind'] else 'not replicated')
    # Only the matched, fully committed blocks contribute to outcome counts.
    usable_rows = [r for r in rows if r['block'] in whole]
    tok, sec = sum(r['tokens'] for r in rows), sum(r['seconds'] for r in rows)
    out = dict(cap=review['cap'], calls=len(rows), whole_blocks=len(whole), all_planned_calls_done=all_done,
               complete_flag_in_file=complete_flag, stopped=review.get('stopped'), run_id=review.get('run_id'),
               calls_by_condition={k:sum(r['role'] == k for r in usable_rows) for k in ('B0', 'BL', 'BF')},
               hits_at_1536={k: sum(hit(r) for r in usable_rows if r['role'] == k) for k in ('B0', 'BL', 'BF')},
               finished_by_1536={k: sum(done(r) for r in usable_rows if r['role'] == k) for k in ('B0', 'BL', 'BF')},
               cut_off_at_cap={k: sum(r['finish'] == 'length' for r in usable_rows if r['role'] == k) for k in ('B0', 'BL', 'BF')},
               output_tokens=tok, generation_seconds=round(sec, 1), tokens_per_second=round(tok / sec, 2) if sec else None,
               primary=[dict(t, p=float(t['p']), p_holm=float(t['p_holm'])) for t in tests] if all_done else None,
               descriptive_if_incomplete=None if all_done else [
                   {k: v for k,v in t.items() if k not in ('p', 'p_holm', 'verdict')} for t in tests])
    review_bytes = json.dumps(review, ensure_ascii=False, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()
    out['review_sha256'] = hashlib.sha256(review_bytes).hexdigest()
    print('RX34 cross-check | cap %d | calls %d | whole blocks %d | all planned calls done: %s | stop note: %s'
          % (out['cap'], out['calls'], out['whole_blocks'], all_done, out['stopped']))
    print('hits at 1,536 by condition:', out['hits_at_1536'], '| finished by 1,536:', out['finished_by_1536'],
          '| calls by condition:', out['calls_by_condition'])
    print('output tokens %d in %.0f s = %s tokens/s' % (tok, sec, out['tokens_per_second']))
    label = 'PRIMARY' if all_done else 'INCOMPLETE RUN, DESCRIPTIVE ONLY (no verdict applies)'
    print(label)
    for t in tests:
        if not all_done:
            print('  %s %s vs %s: ahead %d, behind %d of %d blocks' %
                  (t['kind'], t['a'], t['b'], t['ahead'], t['behind'], t['blocks']))
            continue
        print('  %-7s %s vs %s: ahead %d, behind %d of %d blocks (%d sources) | hits %d vs %d | p = %.4g | Holm p = %.4g%s'
              % (t['kind'], t['a'], t['b'], t['ahead'], t['behind'], t['blocks'], t['sources'], t['a_hits'], t['b_hits'],
                 float(t['p']), float(t['p_holm']), ' | ' + t['verdict'] if all_done else ''))
    if len(sys.argv) > 3:
        with Path(sys.argv[3]).open('x', encoding='utf-8') as target:
            json.dump(out, target, indent=1, ensure_ascii=False)


if __name__ == '__main__':
    main()
