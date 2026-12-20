"""Optional, read-only comparison with the original five private collections.

Supply a directory containing the ac25/ files and ac26.json, ac27.json,
ac28.json, ac31.json. Only aggregate counts are emitted. No tokenizer, model or
online service is used. The input and output token sequences are compared with
the ledgers and compact data, not re-tokenized from text.
"""
import argparse
from collections import Counter
from hashlib import sha256
import json
import math
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
import dataset
import head
import panel31
import protocol as p
import protocol_files
import refit
import regenerate
import repeat
import report
import scoring
import supplement

# SHA-256 of the compact, sorted JSON completion records. Each references
# its full inventory. These bind the checks to the retained exports.
SEALS = {
    25: 'c426a17b6a752bc8ae928a00b32e434fb14b63b8a186ff60da73d196c5efafe5',
    26: '36fe3634dd3981350f7977d3db5e6a2009f6dc5c025efe3815e48f7abbc84a03',
    27: '509a07bcf0123e63931b125ac4b599ce536fc06ccf79156d4702e33dee494930',
    28: '90e92db52acb2aaba9c1c9629c5c5e20903de608890e96f622aba8898993317b',
    31: '7aa94aa76b0470085b5dbd4f3e967ff31a5e12d03312e077b7fde5a3e3d7832f',
}
DEFAULTS = dict(detokenize=True, frequency_penalty=0.0, min_p=0.0, min_tokens=0,
                presence_penalty=0.0, top_k=0)


class Mismatch(Exception):
    """All messages are fixed check names, never fields read from the ledger."""


def check(value, label):
    if not value:
        raise Mismatch(label)


def encode(obj):
    return json.dumps(obj, sort_keys=True, separators=(',', ':'), ensure_ascii=False,
                      allow_nan=False).encode('utf-8')


def digest(obj):
    return sha256(encode(obj)).hexdigest()


def unique(pairs):
    out = dict(pairs)
    check(len(out) == len(pairs), 'duplicate field')
    return out


def load(path):
    raw = path.read_bytes()
    obj = json.loads(raw, object_pairs_hook=unique)
    check(encode(obj) == raw, 'noncanonical export')
    return obj


def ledger(root, stage, count):
    order = ['run', 'ready', 'load']
    if stage in (28, 31):
        order.append('pre')
    for j in range(count):
        if stage == 25 and j == 24:
            order.append('base')
        if stage == 25 and j == 72:
            order.extend(['signal', 'lock'])
        if stage in (26, 27) and j == 80:
            order.append('lock')
        if stage == 27 and j == 92:
            order.extend(['runR', 'readyR', 'loadR', 'preR'])
        order.extend([f'i{j:03d}', f'o{j:03d}'])
    if stage == 27:
        order.append('utfR')
    order.append('review')
    names = [k + '.json' for k in order]
    if stage == 25:
        log = {k: load(root / 'ac25' / k) for k in names + ['complete.json']}
    else:
        log = load(root / f'ac{stage}.json')
    final = log['complete.json']
    check(set(log) == set(names) | {'complete.json'} and final['calls'] == count and
          not final['solver_update'] and not final['confirmation'], 'inventory scope')
    check(digest(final) == SEALS[stage], 'completion seal')
    inv = {name: digest(log[name]) for name in names}
    check(inv == final['inventory'] and digest(inv) == final['root'] and
          inv['review.json'] == final['tail'], 'inventory digest')
    for prev, curr in zip(names, names[1:]):
        ref = 'setup' if curr in ('load.json', 'loadR.json') else 'parent'
        check(log[curr][ref] == inv[prev], 'chain link')
    if stage != 25:
        check(digest(log['review.json']['data']) == final['review_hash'], 'review digest')
    if stage == 27:
        check(final['amended'] and log['runR.json']['count'] == log['utfR.json']['data']['count'] == 176
              and log['preR.json']['data']['count'] == 92, 'amended session')
    if stage in (28, 31):
        intents = [log[f'i{j:03d}.json']['data'] for j in range(count)]
        frozen = log['pre.json']['data']
        check(log['run.json']['source'] == regenerate.PARENT_SHA256 and
              log['run.json']['parent'] == SEALS[27], 'parent export')
        check(digest(intents) == frozen['intents'] and
              digest([i['ask']['event'] for i in intents]) == frozen['schedule'] ==
              log['run.json']['plan'], 'frozen intent and dispatch')
    return log


def runtime(log, stats):
    direct = dict(line.split('==') for line in (ROOT / 'requirements-gpu.txt').read_text().splitlines()
                  if line and not line.startswith('#'))
    pins = (ROOT / 'pins.txt').read_text().splitlines()
    for suffix in (['', 'R'] if 'loadR.json' in log else ['']):
        ready, loaded = log[f'ready{suffix}.json'], log[f'load{suffix}.json']
        marker, env = ready['marker'], loaded['env']
        check(ready['freeze'] == pins and env['packages'] == direct, 'environment pins')
        check(marker['complete'] and marker['repo'] == p.MODEL and
              marker['revision'] == env['revision'] == p.REVISION and
              {k: v['sha256'] for k, v in marker['files'].items()} == regenerate.ASSETS,
              'model and tokenizer assets')
        check(digest(marker) == env['model'] and digest(env) == loaded['env_sha256'] and
              env['backend'] == 'vllm' and env['device'] == 'NVIDIA L4' and
              env['python'] == '3.12.3' and env['cuda'] == '12.8', 'runtime')
        check(loaded['eos'] == p.EOS and loaded['v1'] and not loaded['multiprocess'] and
              loaded['configuration'] == p.ENGINE, 'engine flags')
        stats['environment_records'] += 1
        stats['pinned_version_checks'] += len(pins)
        stats['asset_digest_checks'] += len(regenerate.ASSETS)


def probe(stage, log, event, ask, r, row):
    cell, index = event['cell'], event['index']
    sign = p.CELLS[cell][0]
    log0, log1 = r['lp']
    check(max(log0, log1) <= 0 and abs(math.exp(log0) + math.exp(log1) - 1) < 1e-5,
          'digit distribution')
    check(r['ids'] in ([15], [16]) and r['text'] == str(r['ids'][0] - 15) and
          r['finish'] == 'length', 'digit response')
    z, fork = sign * (log1 - log0), int(r['ids'][0] == (16 if sign == 1 else 15))
    check(z == row['z'] and fork == row['fork'], 'control score')
    review = log['review.json']['data']
    if stage == 25:
        label = review['all_labels'][index]
        check(label == dict(event=ask['event'], action=fork, logit=z), 'initial control')
    else:
        record = log['lock.json']['data']['records'][index]
        check(record == dict(event=ask['event'], lp=r['lp'], text=r['text'], sha=ask['message_sha']),
              'control lock')
        label = review['controls'][event['i']]
        check(label['semantic_log_odds'][cell] == z and label['sampled_fork'][cell] == fork,
              'reviewed control')


def solver(stage, log, e, ask, r, row, task, labels):
    role, j = e['role'], e['index']
    ids = r['ids']
    check(r['lp'] is None and r['finish'] == row['finish'] and
          ((r['finish'] == 'stop' and ids[-1] == p.EOS and p.EOS not in ids[:-1]) or
           (r['finish'] == 'length' and len(ids) == ask['spec']['max_tokens'] and p.EOS not in ids)),
          'terminal reason')
    truth = str(task['ga' if role == 'A' else 'gb'])
    grade = scoring.strict_score(r['text'], truth, r['finish'], role)
    check(grade['valid'] == row['valid'] and int(grade['correct']) == row['hit'], 'strict score')
    review = log['review.json']['data']
    if stage == 25:
        score = dict(cross=grade['cross'], cut=grade['truncated'], hit=int(grade['correct']),
                     usable=grade['usable'], valid=grade['valid'])
        check(review['all_labels'][j] == dict(event=ask['event'], score=score), 'initial grade')
    if stage in (26, 27):
        check(review['grades'][j-80] == dict(i=e['i'], fold=e['fold'], role=role, hit=row['hit'],
                                          valid=row['valid'], cut=grade['truncated']), 'grade ledger')
    if stage in (27, 28):
        saved = labels[stage, j]
        check(saved['value'] == grade['value'] and digest(r['inputs']) == saved['input_digest'] and
              digest(ids) == saved['token_digest'] and digest(ids[:1536]) == saved['first_1536_digest'],
              'terminal value and token digests')
    if stage in (28, 31):
        utf = review['utf'][j]
        check(utf['index'] == j and utf['token_count'] == len(ids) and
              utf['text_bytes'] == len(r['text'].encode()) and utf['last_id'] == ids[-1],
              'saved text and token sizes')
    if stage == 31:
        check(grade['value'] == row['value'] and review['rows'][j] == row, 'AC31 terminal extraction')
    return grade


def compare_models(stage, log, stats):
    review = log['review.json']['data']
    lock = log['lock.json']['data']
    if stage == 25:
        d, probes, tri = dataset.read(25)
        train = dataset.paired_rows(d, tri, train=True)
        dev = [dict(x, i=x['i']+16) for x in dataset.paired_rows(d, tri)]
        check(train == log['signal.json']['data']['table'] and dev == review['table'] and
              review['lock'] == digest(lock), 'train and development split')
        offsets = [c['legacy']['z'] for c in probes[:16]]
        for seed in dataset.SEEDS:
            views = refit.training_views(d['tasks'][:16], train, d['masks'], seed)
            for mode, rows in views.items():
                model = head.fit(rows, mode, seed, offsets=offsets)
                check(model == lock['models'][f'{mode}_{seed}'], 'fitted head')
                stats['head_records_reconstructed'] += 1
        historical = review['eval']['overall']['policies']
    else:
        check(digest(lock['records']) == lock['seal'] == review['control_seal'] ==
              log['complete.json']['control_seal'], 'fixed controls')
        historical = review['policies']
    replay = report.panel(stage)['policies']
    for key, old in historical.items():
        policy = replay['legacy' if key == 'npr' else key]
        check(abs(policy['fork_rate'] - old['fork_rate']) < 1e-12 and
              abs(policy['joint'] - old['success' if stage == 25 else 'joint']) < 1e-12,
              'policy comparison')
        if stage != 25:
            for field, ref in [('vs_legacy', 'delta'), ('allocation', 'allocation'), ('rate_term', 'rate_term')]:
                check(abs(policy[field] - old['vs_legacy'][ref]) < 1e-12, 'policy decomposition')
        stats['policy_comparisons'] += 1


def check_stage(root, stage, labels, old_inputs):
    stats = Counter()
    jobs = regenerate.plan(str(stage), reuse=stage in (28, 31))
    log = ledger(root, stage, len(jobs))
    stats['sealed_records'] = len(log)
    runtime(log, stats)
    events = repeat.load(f'ac{stage}.json')['events']
    histories = regenerate.load_parent(root / 'ac27.json') if stage in (28, 31) else {}
    caps = {}
    for (job, task), row in zip(jobs, events, strict=True):
        i, role = job['index'], job['role']
        intent = log[f'i{i:03d}.json']['data']
        ask = intent['ask']
        out = log[f'o{i:03d}.json']['data']
        r, original = out['response'], ask['event']
        key, msg, spec = regenerate.request(job, task, histories)
        check(original['index'] == i == row['index'] and original['seed'] == job['seed'] == row['seed']
              and all(job[k] == row[k] for k in set(row) & set(job))
              and all(job.get(k) == v for k, v in original.items() if k != 'user_sha256'),
              'schedule or seed')
        check(sha256(msg.encode()).hexdigest() == ask['message_sha'] and
              sha256(p.render(msg).encode()).hexdigest() == ask['rendered'] and
              original.get('user_sha256') in (None, ask['message_sha']), 'prompt render')
        check(intent['defaults'] == DEFAULTS and ask['spec'] == r['spec'] == spec, 'sampling')
        check(ask['inputs'] == r['inputs'] and len(r['inputs']) == row['input_tokens'] and
              len(r['inputs']) + spec['max_tokens'] <= p.ENGINE['max_model_len'] and
              0 < len(r['ids']) == row['output_tokens'] <= spec['max_tokens'] and
              all(type(x) is int and x >= 0 for x in r['inputs'] + r['ids']), 'token accounting')
        check(out['stop'] is None and 0 < out['elapsed'] == row['seconds'] and
              math.isfinite(out['elapsed']), 'elapsed time and stop flag')
        stats['requests'] += 1
        stats['user_and_rendered_prompt_pairs'] += 1
        stats['sampling_and_seed_checks'] += 1
        stats['length_and_time_checks'] += 1
        stats['input_tokens'] += len(r['inputs'])
        stats['output_tokens'] += len(r['ids'])
        if role == 'C':
            probe(stage, log, job, ask, r, row)
            stats['probes_rescored'] += 1
            continue
        grade = solver(stage, log, job, ask, r, row, task, labels)
        stats['answers_rescored'] += 1
        if role == 'A':
            histories[key] = dict(index=i, text=r['text'], tokens=len(r['ids']),
                                  valid=grade['valid'], hit=int(grade['correct']))
        if stage == 27 and role.startswith('B'):
            old_inputs[key, role] = r['inputs']
        if stage in (28, 31) and role != 'BL':
            check(old_inputs[key, role] == r['inputs'], 'cross-stage input identity')
            stats['reused_inputs_verified'] += 1
        if stage == 28:
            caps[key, role, job['cap']] = r['ids']
    if stage in (25, 26, 27):
        compare_models(stage, log, stats)
    elif stage == 28:
        for row in events:
            if row['cap'] == 2048:
                key, role = (27, row['family'], row['round']), row['role']
                check(row['same_prefix'] and caps[key, role, 2048][:1536] == caps[key, role, 1536],
                      'paired output prefix')
                stats['prefix_pairs'] += 1
        archived = log['review.json']['data']['analysis']
        current = supplement.panel()
        for field, original in [('short_gap_pp', 'short_pass_minus_fork_pp'),
                                ('long_gap_pp', 'long_pass_minus_fork_pp'),
                                ('interaction_pp', 'interaction_pp'), ('interval_pp', 'interval_pp'),
                                ('prefix_matches', 'prefix_matches')]:
            check(current[field] == archived[original], 'cap analysis')
    else:
        check(panel31.panel() == log['review.json']['data']['analysis'], 'AC31 analysis')
    stats['request_seconds'] = math.fsum(e['seconds'] for e in events)
    return stats


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('directory', type=Path)
    root = cli.parse_args().directory
    rows, totals, old_inputs = {}, Counter(), {}
    step = 'public input validation'
    try:
        protocol_files.verify()
        labels = {(r['panel'], r['index']): r for r in repeat.load('checks.json')['solves']}
        for stage in regenerate.PANELS['all']:
            step = f'AC{stage}'
            stats = check_stage(root, stage, labels, old_inputs)
            totals.update(stats)
            rows['AC27R' if stage == 27 else step] = dict(stats)
    except Mismatch as exc:
        sys.exit(f'Failed at {step}: {exc}')
    except Exception as exc:
        # Errors may contain private paths and response text. Never echo them.
        sys.exit(f'Failed at {step} ({type(exc).__name__})')
    for counts in [*rows.values(), totals]:
        counts['request_seconds'] = round(counts['request_seconds'], 6)
    print(json.dumps(dict(panels=rows, totals=dict(totals)), sort_keys=True, indent=2))


if __name__ == '__main__':
    main()
