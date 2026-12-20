"""Build the RX34 result card: one small file that every RX34 number in the report, the video and the README is read from.

Usage (standard-library Python 3.10+, run after the real collection has ended):

  python3 -I -B make_result_card.py <analysis.json from rx_analyze.py> <cross.json from rx_cross.py> <RX34 summary json> <output folder>

It writes, into a folder that must not exist yet:
  rx34_card.json     the card
  rx34_numbers.tex   the same values as LaTeX macros (\\RXoneAhead, \\RXoneHolm, ...)
  rx34_card.md       the same values as a short table for a README or a message

Rules it enforces:
  * the two programs (rx_analyze.py and the independent rx_cross.py) must agree on every primary count, p-value,
    Holm-adjusted p-value and verdict, or no card is written;
  * when the collection is incomplete the card carries counts only: no p-value, no verdict, and the macros for them
    expand to a visible "n/a" so a pre-written sentence cannot silently claim a result;
  * nothing is rounded here except for display strings, and every display string is stored next to its exact value.
"""
import hashlib
from math import isclose
import re
import json
import sys
from pathlib import Path

PLAN_SHA = '7d8bb473682d325b6cb9546e3632ac3779b53cc52a128ef3851f95d750fc1e13'
NAMES = ('one', 'two', 'three')          # test 1: BF sooner than B0; test 2: BF vs B0 correct; test 3: BF vs BL correct
EXPECT = [('sooner', 'BF', 'B0'), ('correct', 'BF', 'B0'), ('correct', 'BF', 'BL')]


def fail(msg):
    raise SystemExit('RESULT CARD NOT WRITTEN: ' + msg)


def show_p(p):
    """Four decimals with a leading zero; very small values as an inequality."""
    if p is None:
        return 'n/a'
    return '<0.0001' if p < 0.0001 else '%.4f' % p


def verify_inputs(analysis, cross, summary):
    """Bind all counts to one sealed review. A projected replay cannot become a study card."""
    review = summary['review']
    session = summary['session']
    run_id = review['run_id']
    if not re.fullmatch(r'[a-f0-9]{32}', run_id) or any(
            obj.get('run_id') != run_id for obj in (analysis, cross, summary, session)):
        fail('different or invalid run IDs')
    if any(value != PLAN_SHA for value in (analysis['plan_sha256'], review['plan'], session['plan'])):
        fail('this is not an original collection')
    if review['arms'] != ['B0', 'BL', 'BF'] or session['arms'] != review['arms']:
        fail('unexpected conditions')
    if not re.fullmatch(r'[A-Za-z0-9 -]+', session['gpu']):
        fail('invalid device string')
    raw = json.dumps(review, ensure_ascii=False, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()
    digest = hashlib.sha256(raw).hexdigest()
    if digest != analysis['review_sha256'] or digest != summary['review_sha256']:
        fail('review checksum mismatch')
    if cross.get('review_sha256') != digest:
        fail('cross-check is not bound to the same review')
    if any(obj['cap'] != review['cap'] for obj in (analysis, cross, session)):
        fail('cap mismatch')
    if analysis['calls'] != cross['calls'] or cross['calls'] != len(review['rows']) or not review['rows']:
        fail('sampling count mismatch or no sampling receipts')
    if analysis['blocks'] != cross['whole_blocks']:
        fail('matched-block count mismatch')
    if analysis['stopped'] != review.get('stopped') or cross['stopped'] != analysis['stopped']:
        fail('stopping mismatch')
    full = analysis['sampling_complete'] is True and analysis['descriptive_only'] is False
    if full != (review['sampling_complete'] is True and not review.get('stopped')):
        fail('sampling completion mismatch')
    if summary['complete'] != (full and review['force_complete']) or summary['complete'] != cross['complete_flag_in_file']:
        fail('export completion mismatch')
    if analysis['forced']['force_complete'] != review['force_complete']:
        fail('probe completion mismatch')
    if analysis['forced']['usable'] and not (full and review['force_complete']):
        fail('ineligible forced read-outs')
    if full and analysis['calls_by_condition'] != cross['calls_by_condition']:
        fail('condition sizes disagree')
    if full != bool(cross['all_planned_calls_done']):
        fail('the two programs disagree on whether all planned calls were made')
    first = analysis['primary'] if full else analysis['whole_block_counts']
    second = cross['primary'] if full else cross['descriptive_if_incomplete']
    if not full and (analysis['primary'] or cross['primary']):
        fail('incomplete sampling must withhold all tests')
    for group in (first, second):
        if [(t['kind'], t['a'], t['b']) for t in group] != EXPECT:
            fail('unexpected tests, number or order')
    for one, two in zip(first, second):
        table = one['table'] if full else one
        sources = analysis['source_count_by_pair'][one['a'] + '-' + one['b']]
        if two['sources'] != sources or any(table[k] != two[k] for k in ('a_hits', 'b_hits')):
            fail('source or hit count mismatch')
        if any(one[k] != two[k] for k in ('blocks', 'ahead', 'behind')):
            fail('paired outcome counts disagree')
        # Floats and exact rational arithmetic can round a Holm product one unit apart.
        if full and (one['verdict'] != two['verdict'] or
                     not all(isclose(one[k], two[k], rel_tol=1e-14) for k in ('p', 'p_holm'))):
            fail('the two programs disagree on the test or its interpretation')


def main():
    if len(sys.argv) != 5:
        raise SystemExit(__doc__)
    analysis = json.loads(Path(sys.argv[1]).read_bytes())
    cross = json.loads(Path(sys.argv[2]).read_bytes())
    summary_raw = Path(sys.argv[3]).read_bytes()
    summary = json.loads(summary_raw)
    out = Path(sys.argv[4])
    if out.exists():
        fail('output folder already exists: %s' % out)

    verify_inputs(analysis, cross, summary)
    review, session = summary['review'], summary['session']
    full = bool(analysis['sampling_complete']) and not analysis['descriptive_only']
    reads_complete = bool(review.get('force_complete'))
    status = ('complete' if full and reads_complete else
              'sampling_complete_reads_incomplete' if full else 'incomplete')

    tests = []
    if full:
        for g, c in zip(analysis['primary'], cross['primary']):
            tests.append(dict(kind=g['kind'], a=g['a'], b=g['b'], blocks=g['blocks'], sources=c['sources'], ahead=g['ahead'],
                              behind=g['behind'], ties=g['blocks'] - g['ahead'] - g['behind'], p=g['p'], p_holm=g['p_holm'],
                              p_display=show_p(g['p']), p_holm_display=show_p(g['p_holm']), verdict=g['verdict']))
    else:
        for c in cross['descriptive_if_incomplete']:
            tests.append(dict(kind=c['kind'], a=c['a'], b=c['b'], blocks=c['blocks'], sources=c['sources'], ahead=c['ahead'],
                              behind=c['behind'], ties=c['blocks'] - c['ahead'] - c['behind'], p=None, p_holm=None,
                              p_display='n/a', p_holm_display='n/a', verdict='no verdict: collection incomplete'))

    est = {}
    for key in ('BF-B0', 'BF-BL', 'BL-B0'):
        e = (analysis.get('estimate') or {}).get(key, {}).get('new') if full else None
        est[key] = None if not e else dict(sources=e['sources'], estimate_pp=e['estimate_pp'], low_pp=e['low_pp'], high_pp=e['high_pp'],
                                           p=e['p'], p_method=e['p_method'], display='%+.1f pp [%+.1f, %+.1f]' % (e['estimate_pp'], e['low_pp'], e['high_pp']),
                                           label='descriptive; sources weighted equally; bootstrap over sources')

    card = dict(
        card_version=1, status=status,
        run=dict(run_id=analysis['run_id'], gpu=session.get('gpu'), gpu_kind=session.get('gpu_kind'), cap=analysis['cap'],
                 started_sgt=session.get('started_sgt'), calls=analysis['calls'], planned_calls=720, blocks=analysis['blocks'],
                 planned_blocks=256, sources=analysis['sources'], stopped=analysis.get('stopped'),
                 output_tokens=cross['output_tokens'], generation_seconds=cross['generation_seconds'],
                 tokens_per_second=cross['tokens_per_second'], plan_sha256=PLAN_SHA, review_sha256=analysis['review_sha256'],
                 summary_file_sha256=hashlib.sha256(summary_raw).hexdigest(), receipt_root=summary.get('receipt_root')),
        read_at_tokens=1536, calls_by_condition=cross['calls_by_condition'], hits_at_1536=cross['hits_at_1536'],
        finished_by_1536=cross['finished_by_1536'], cut_off_at_cap=cross['cut_off_at_cap'],
        primary_tests_prespecified=full, tests=tests, estimates_new_blocks=est,
        forced_readouts=dict(usable=bool((analysis.get('forced') or {}).get('usable')), complete=reads_complete),
        two_programs_agree=True,
        how_to_cite_in_text=('Exact two-sided sign tests over matched blocks, read at 1,536 output tokens, Holm step-down at 0.05 over the '
                             'three tests; fixed in rx_plan.json before any RX34 call.' if full else
                             'Collection incomplete: counts over whole blocks only; no test, no verdict.'))

    out.mkdir(parents=True, exist_ok=False)
    (out / 'rx34_card.json').write_text(json.dumps(card, indent=1, ensure_ascii=False))

    m = []
    def macro(name, value):
        m.append('\\newcommand{\\RX%s}{%s}' % (name, str(value).replace('%', '\\%').replace('_', '\\_')))
    macro('status', status); macro('gpu', card['run']['gpu'] or 'n/a'); macro('cap', '{:,}'.format(card['run']['cap']))
    macro('calls', card['run']['calls']); macro('blocks', card['run']['blocks']); macro('sources', card['run']['sources'])
    macro('tokens', '{:,}'.format(card['run']['output_tokens']))
    for k in ('B0', 'BL', 'BF'):
        macro('hits' + {'B0': 'Bzero', 'BL': 'BL', 'BF': 'BF'}[k], card['hits_at_1536'][k])
        macro('calls' + {'B0': 'Bzero', 'BL': 'BL', 'BF': 'BF'}[k], card['calls_by_condition'][k])
    for n, t in zip(NAMES, tests):
        macro(n + 'Ahead', t['ahead']); macro(n + 'Behind', t['behind']); macro(n + 'Ties', t['ties']); macro(n + 'Blocks', t['blocks'])
        macro(n + 'Sources', t['sources']); macro(n + 'P', t['p_display']); macro(n + 'Holm', t['p_holm_display']); macro(n + 'Verdict', t['verdict'])
    for key, tag in (('BF-B0', 'estBFBzero'), ('BF-BL', 'estBFBL'), ('BL-B0', 'estBLBzero')):
        macro(tag, est[key]['display'] if est[key] else 'n/a')
    (out / 'rx34_numbers.tex').write_text('% Generated by make_result_card.py. Do not edit by hand.\n' + '\n'.join(m) + '\n')

    lines = ['# RX34 result card', '', 'Status: **%s**. GPU %s, output cap %s, %d of 720 calls, %d of 256 whole blocks, %d sources.'
             % (status, card['run']['gpu'], '{:,}'.format(card['run']['cap']), card['run']['calls'], card['run']['blocks'], card['run']['sources']), '',
             'Correct at 1,536 tokens: B0 %d of %d, BL %d of %d, BF %d of %d.' % tuple(
                 x for k in ('B0', 'BL', 'BF') for x in (card['hits_at_1536'][k], card['calls_by_condition'][k])), '',
             '| Test | Blocks | Ahead | Behind | Ties | Sign-test p | Holm p | Verdict |', '|---|---:|---:|---:|---:|---:|---:|---|']
    label = {('sooner', 'BF', 'B0'): 'BF finishes sooner than B0', ('correct', 'BF', 'B0'): 'BF correct vs B0', ('correct', 'BF', 'BL'): 'BF correct vs BL'}
    for t in tests:
        lines.append('| %s | %d | %d | %d | %d | %s | %s | %s |' % (label[t['kind'], t['a'], t['b']], t['blocks'], t['ahead'], t['behind'], t['ties'],
                                                                 t['p_display'], t['p_holm_display'], t['verdict']))
    lines += ['', card['how_to_cite_in_text'], '']
    (out / 'rx34_card.md').write_text('\n'.join(lines))
    print('result card written to %s | status %s | the two programs agree' % (out, status))


if __name__ == '__main__':
    main()
