"""Verify one sealed pair of RX34 v3.2 exports and run the two independent analyzers offline.

Use only local copies after the collector has terminated and its runtime has been released.
This tool cannot observe a remote runtime or certify that release. Never use an active ledger.
"""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
import re
import subprocess
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path[:0] = [str(HERE / 'src'), str(ROOT / 'legacy')]
import rx_analyze as analyzer
import rx_core as core
import rx_cell as cell
import rx_worker as worker
import protocol

PREFIX = 'COMP4901B_RX34R32'
ORIGINAL_BASE = '764c5c1d2978bc54baef4c60a5c2400d6f13255d3b0e9dbdcb5b8ac469877e8b'
ORIGINAL_RX = '621e381ec9ddbeca7e4becc277323b8055c091165a7374b4fa0a92665aff5430'
EXPECTED_EVENTS = '4e8edd13aed420cf254b6a92f9be902dfd8596173a7932b33c10d752d83b1c3c'


def need(ok, message):
    if not ok:
        raise ValueError(message)


def verify_plan(path):
    """Verify the release schedule, independently of the packaging-only projection."""
    data = path.read_bytes()
    need(sha256(data).hexdigest() in (analyzer.PLAN_SHA, analyzer.SCHEDULE_SHA), 'unknown plan')
    plan = json.loads(data, object_pairs_hook=analyzer.unique_pairs)
    need(analyzer.digest(plan['events']) == EXPECTED_EVENTS, 'changed event list')
    projection = dict(plan, arms={'RXGO': plan['arms']['RXGO']})
    need(analyzer.digest(projection) == analyzer.SCHEDULE_SHA, 'plan projection mismatch')
    return plan


def discover(folder):
    """Require exactly one COMPLETE or PARTIAL pair and no local evidence of a hold."""
    need(folder.is_dir(), 'missing directory of sealed exports')
    need(not (folder / 'ACTIVE').exists() and not (folder / PREFIX / 'ACTIVE').exists()
         and not list(folder.glob(PREFIX + '_HOLD*')), 'active lock or incident marker')
    receipts = list(folder.glob(PREFIX + '*_receipts.json'))
    summaries = list(folder.glob(PREFIX + '*_summary.json'))
    need(len(receipts) == len(summaries) == 1, 'expected exactly one export pair')
    r, s = receipts[0], summaries[0]
    need(all(p.is_file() and not p.is_symlink() for p in (r, s)), 'expected regular files')
    stem = r.name.removesuffix('_receipts.json')
    need(stem == s.name.removesuffix('_summary.json')
         and re.fullmatch(PREFIX + r'(?:_partial_[0-9a-f]{32})?', stem), 'different export stems')
    return r, s


def verify_replacement(session):
    """Bind a local pair to the actual replacement policy before parsing any scores."""
    need(session.get('release') == '3.2' and session.get('gpu_kind') == 'A100'
         and session.get('replacement_of') == cell.RX_PREVIOUS
         and session.get('run_id') != cell.RX_PREVIOUS
         and session.get('excluded_hold_sha256') == cell.RX_HOLD_SHA
         and session.get('replacement_rule') ==
         'one full replay of frozen plan, prior 255 excluded; no pooled claims',
         'unexpected replacement metadata')


def verify_pair(receipts, summary, plan):
    envelope = analyzer.read_json(summary)
    session = envelope['session']
    need(session['plan'] == analyzer.PLAN_SHA and session['payload_ac31'] == ORIGINAL_BASE
         and session['payload_rx34'] == ORIGINAL_RX, 'unexpected collector or plan')
    need(re.fullmatch(r'[0-9a-f]{32}', session['run_id']) and session['format'] == core.FORMAT,
         'run metadata')
    verify_replacement(session)
    stem = PREFIX if envelope['complete'] else PREFIX + '_partial_' + session['run_id']
    need(receipts.name == stem + '_receipts.json' and summary.name == stem + '_summary.json',
         'completion status and filenames differ')
    # Loading the summary in the same directory invokes the analyzer's receipt inventory checks.
    review = analyzer.load_review(summary)
    records = analyzer.read_json(receipts)
    seal = records['complete.json']
    need(seal['complete'] == envelope['complete'] and seal['root'] == envelope['receipt_root']
         and analyzer.digest(records['review.json']) == envelope['review_sha256'], 'envelope differs')
    public_run = {k:v for k,v in session.items() if k not in ('supervisor', 'session_id')}
    need(public_run == records['run.json'], 'configuration differs')
    for name, row in records.items():
        if not name.startswith('load_'):
            continue
        env = row['env']
        need(row['session'] == dict(session, env_sha256=analyzer.digest(env))
             and row['env_sha256'] == records['pre.json']['env_sha256'] == analyzer.digest(env),
             'runtime identity differs')
        need(env['device'] == session['gpu'] and env['revision'] == protocol.REVISION
             and env['python'] == session['base_python'] and row['configuration'] == protocol.ENGINE,
             'unexpected model, device or engine')
    need(session['arms'] == plan['arms']['RXGO'] and session['cap'] == plan['caps'][session['gpu_kind']],
         'device cap or scope changed')
    # Reapply the strict answer parser to every archived completion and check the read-out text.
    count, probes = worker.record_count(records, plan['events'], session)
    need(count == len(review['rows']) and count > 0, 'empty export or count mismatch')
    need(review['sampling_complete'] == (count == len(plan['events'])), 'sampling flag differs')
    force_ok = probes == count == len(plan['events'])
    asks = []
    for row in review['rows']:
        n = row['index']
        request, completion, intent, probe = worker.names(n)
        answer = records[completion]
        ask = records[request]['ask']
        asks.append(ask)
        need(ask['spec'] == dict(protocol.spec_for(ask['event']), max_tokens=session['cap']),
             'sampling settings changed')
        need(round(answer['elapsed'], 6) == row['seconds'], 'duration differs')
        if probe in records:
            kinds = core.probe_kinds(row['finish'], row['valid'], row['tokens'], session['cap'])
            reads = records[probe]['reads']
            need([r['kind'] for r in reads] == records[intent]['kinds'] == kinds, 'probe kinds differ')
            for read in reads:
                if 'error' in read:
                    force_ok = False
                else:
                    ids = answer['response']['ids']
                    if read['kind'] == 'own':
                        cut = core.natural_cut(ids)
                        suffix = core.NATURAL
                    else:
                        limit = core.BASE if read['kind'] == 'base' else session['cap']
                        cut = limit - core.RESERVE
                        suffix = core.SUFFIX
                    need(read['w'] == cut, 'wrong read-out position')
                    if 'inputs' in ask:
                        need(core.dig(ask['inputs']) == ask['inputs_sha'] and
                             core.dig(ask['inputs'] + ids[:cut] + suffix) == read['inputs_sha'],
                             'read-out input mismatch')
                    worker.validate_response(read, core.FORCED_SPEC['max_tokens'])
                    need(read['read'] == core.read_forced(read['text']), 'read-out parse mismatch')
    if review['sampling_complete']:
        need(analyzer.digest(asks) == records['pre.json']['asks_sha256'], 'sampling request digest')
    need(review['force_complete'] == force_ok, 'read-out status differs')
    return envelope


def public_copy(envelope):
    """Remove runtime-local process and session fields from a complete summary for later review."""
    need(envelope['complete'] is True, 'only a complete summary is eligible for redistribution')
    keys = ('run_id', 'format', 'plan', 'cap', 'arms', 'gpu', 'gpu_kind', 'started_sgt', 'base_python')
    return dict(session={k:envelope['session'][k] for k in keys}, **{
        k:envelope[k] for k in ('review', 'complete', 'review_sha256', 'receipt_root', 'run_id')})


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('exports', type=Path, help='Local folder with one sealed pair of JSON files')
    cli.add_argument('output', type=Path, help='New private folder outside the repository and exports')
    cli.add_argument('--plan', type=Path, default=HERE / 'rx_plan.json',
                     help='Original frozen plan or the distribution copy')
    opts = cli.parse_args()
    folder, out = opts.exports.resolve(), opts.output.resolve()
    need(not out.exists() and not out.is_relative_to(ROOT) and not out.is_relative_to(folder),
         'choose a new output folder outside the repository and export folder')
    plan = verify_plan(opts.plan)
    receipts, summary = discover(folder)
    inputs = {p:sha256(p.read_bytes()).hexdigest() for p in (receipts, summary, opts.plan)}
    envelope = verify_pair(receipts, summary, plan)
    out.mkdir(mode=0o700, exist_ok=False)
    primary, cross = out / 'analysis.json', out / 'cross.json'
    def run(script, *args):
        subprocess.run([sys.executable, '-I', '-B', str(script), *map(str,args)], check=True)
    run(HERE / 'src/rx_analyze.py', receipts, opts.plan, ROOT / 'data', primary)
    run(ROOT / 'checks/rx_cross.py', summary, opts.plan, cross)
    need(all(sha256(p.read_bytes()).hexdigest() == checksum for p, checksum in inputs.items()),
         'export or plan changed during analysis')
    run(ROOT / 'checks/make_result_card.py', primary, cross, summary, out / 'card')
    if envelope['complete']:
        candidate = out / 'public_candidate'
        candidate.mkdir()
        (candidate / summary.name).write_bytes(core.raw(public_copy(envelope)))
    paths = sorted(p for p in out.rglob('*') if p.is_file())
    with (out / 'SHA256SUMS').open('x', encoding='utf-8') as log:
        for p in paths:
            log.write(f'{sha256(p.read_bytes()).hexdigest()}  {p.relative_to(out).as_posix()}\n')


if __name__ == '__main__':
    try:
        main()
    except (OSError, ValueError, IndexError, KeyError, TypeError, subprocess.CalledProcessError) as exc:
        raise SystemExit(f'RX34 post-run verification stopped: {exc}') from None
