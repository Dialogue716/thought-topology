"""Plan a fresh replication. Only --run loads a local model or creates output.

Five stages, serial requests. Panels 28 and 31 normally collect fresh AC27R
histories first. Only an exact historical export can replace that parent.
"""
import argparse
from collections import Counter
import hashlib
from importlib import metadata
import json
import math
import os
from pathlib import Path
import sys
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from dataset import read
import protocol as p
from protocol import need
import protocol28
import design31
from scoring import strict_score

PANELS = {'all': (25, 26, 27, 28, 31), '25': (25,), '26': (26,), '27': (27,),
          '28': (27, 28), '31': (27, 31)}
PARENT_SHA256 = '1ac7af7ca154fe3d8d963c5c066e001acb5980e5d3da97d69e078595be173d8c'

# SHA-256 of each public model asset at protocol.REVISION.
ASSETS = {
    'added_tokens.json': '377f9f2fe33c2b00c72e809790ea714b3b69b7fd3b2138739b070bb266ef08aa',
    'chat_template.jinja': '40c21f34cf67d8c760ef72f8ad3ae5afad514299d4b06e91dd9a8d705af7b541',
    'config.json': '1eaba1cc9187c196166c5e4bea4f118fb20e81e62f77acaff1608d7497e0aee4',
    'generation_config.json': '431c20b9a6b93a1e8bbb1f4725aa052fbbe2409e34335f0ff3b241ec4754a229',
    'merges.txt': '8831e4f1a044471340f7c0a83d7bd71306a5b867e95fd870f74d0c5308a904d5',
    'model-00001-of-00004.safetensors': 'ec28e8ec57f91e81706107686f9d073669aaea3794d38fdce956f799551f9089',
    'model-00002-of-00004.safetensors': '805d6f2d53c6dc5a400456fdc8fd91b63a65bb331dce9486460b597f6a023b2e',
    'model-00003-of-00004.safetensors': '6350e907ecdbdcff15c9be4cb4370939b155b8f4f5533dd8b148b80d3adfb89c',
    'model-00004-of-00004.safetensors': '6b2b540436b3e32386022f80e01294aee85a0bda321e4f9f635fabea89167068',
    'model.safetensors.index.json': '40bcb6cef4e035638f822e8d611724d443f4a2f6c3a674b57b3be15805e3728c',
    'special_tokens_map.json': 'd69174d52e516f8b424c81dc40802b62aee46e61088c8ce723b4331d9d7594ca',
    'tokenizer.json': '2622ade3008b8c240c43108ba5972470c13162a8abaf393295d34250d78d6a81',
    'tokenizer_config.json': 'a1af0439b6e197d330ba753e36e534a935ad4916ddce9f1eda89d3b03d1dda98',
    'vocab.json': 'ca10d7e9fb3ed18575dd1e277a2579c16d108e32f27439684afa0e10b1440910',
}


def load_parent(path):
    """Load only the A histories after verifying the exact AC27R export."""
    raw = path.read_bytes()
    need(hashlib.sha256(raw).hexdigest() == PARENT_SHA256, 'wrong AC27R receipt file')
    log = json.loads(raw)
    data, _, triples = read(27)
    histories = {}
    for (i, fold), group in triples.items():
        event = group['A']
        j = event['index']
        r = log[f'o{j:03}.json']['data']['response']
        grade = strict_score(r['text'], str(data['tasks'][i]['ga']), r['finish'], 'A')
        need(grade['correct'] and event['hit'] == 1 and len(r['ids']) == event['output_tokens'],
             'AC27R history check failed')
        histories[27, i, fold] = dict(index=j, text=r['text'], tokens=len(r['ids']),
                                      hit=1, valid=True)
    need(len(histories) == 32, 'missing AC27R history')
    return histories


def plan(selection, reuse=False):
    """Use historical order and seeds. Strip all observed outcomes from events."""
    jobs = []
    need(not reuse or selection in ('28', '31'), 'parent only valid for AC28 and AC31')
    for panel in PANELS[selection]:
        if panel == 27 and reuse:
            continue
        if panel == 31:
            old, _, triples = read(27)
            for e in design31.schedule():
                i, fold = e['family'], e['round']
                source = triples[i, fold]['A']['index']
                jobs.append((dict(e, panel=31, i=i, fold=fold, source_A_index=source), old['tasks'][i]))
        elif panel == 28:
            events, tasks, _ = protocol28.schedule()
            for e in events:
                jobs.append((dict(e, panel=28, i=e['family'], fold=e['round']), tasks[e['family']]))
        else:
            data, _, _ = read(panel)
            for e in data['events']:
                event = {k: e[k] for k in ('index', 'role', 'seed', 'i', 'fold', 'cell') if k in e}
                jobs.append((dict(event, panel=panel), data['tasks'][e['i']]))
    return jobs


def request(event, task, histories):
    """BF receives the full response. BL receives the terminal line only."""
    panel, role = event['panel'], event['role']
    key = (27 if panel in (28, 31) else panel, event['i'], event['fold'])
    a = histories.get(key)
    if role in ('B0', 'BL', 'BF'):
        need(a is not None, 'missing A')
    if panel == 31:
        need(a['index'] == event['source_A_index'] and a['valid'], 'AC31 requires a valid A line')
        return key, design31.prompt(task, event, a['text']), p.spec_for(event)
    if panel == 28:
        need(a['index'] == event['source_A_index'], 'mismatched A')
        spec = protocol28.request(event)
        # The historical long limit was 2048 for every A. Fresh histories may be longer.
        spec['max_tokens'] = min(event['cap'], protocol28.BUDGET - a['tokens'])
        need(spec['max_tokens'] >= p.CAP, 'unexpected A length')
    else:
        spec = p.spec_for(event)
    message = p.user(task, event, a['text'] if role == 'BF' else None)
    return key, message, spec


def dry_run(jobs, parent=None):
    """Validate every dependency and exercise prompt construction without a tokenizer."""
    history, counts = dict(parent or {}), Counter()
    maximum = 0
    for e, task in jobs:
        key, message, spec = request(e, task, history)
        need(p.render(message).count('<|im_start|>') == 2, 'prompt boundaries')
        if e['role'] == 'A':
            need(key not in history, 'duplicate A')
            history[key] = dict(index=e['index'], text='dry run <A>\nFINAL = 1', tokens=1, valid=True)
        maximum += spec['max_tokens']
        counts[e['panel'], e['role']] += 1
    for panel in sorted({k for k, _ in counts}):
        print(f"AC{panel}   " + '   '.join(f"{r} {counts[panel, r]}" for r in ('C', 'A', 'B0', 'BL', 'BF')))
    print(f"{len(jobs)} requests, at most {maximum:,} generated tokens including probes.")


def check_model(folder):
    need(folder.is_dir(), 'expected a local model directory')
    for name, expected in ASSETS.items():
        with (folder / name).open('rb') as stream:
            need(hashlib.file_digest(stream, 'sha256').hexdigest() == expected, f'wrong asset {name}')
    # Avoid extra weights, adapters, scripts and competing configuration files.
    extras = {q.name for q in folder.iterdir()} - ASSETS.keys()
    need(extras <= {'.cache', '.gitattributes', 'README.md', 'LICENSE', 'TT_REVISION.json'},
         'use a dedicated snapshot directory containing only the listed assets and documentation')


def load_engine(folder):
    # Set these before importing the optional dependencies. No model download or remote code.
    os.environ.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', HF_HUB_DISABLE_TELEMETRY='1',
                      HF_HUB_DISABLE_IMPLICIT_TOKEN='1', VLLM_NO_USAGE_STATS='1', DO_NOT_TRACK='1',
                      VLLM_USE_V1='1', VLLM_ENABLE_V1_MULTIPROCESSING='0')
    pins = (HERE.parent / 'requirements-gpu.txt').read_text().splitlines()
    for line in pins:
        if line and not line.startswith('#'):
            name, version = line.split('==')
            need(metadata.version(name).split('+')[0] == version, f'expected {line}')
    import torch
    from vllm import LLM, SamplingParams
    from vllm.config import LogprobsMode
    need(torch.cuda.device_count() == 1 and torch.cuda.is_bf16_supported(including_emulation=False),
         'select one GPU with native BF16 support')
    defaults = SamplingParams(**p.spec_for(dict(role='B0', seed=1)))
    need(defaults.min_p == defaults.min_tokens == defaults.presence_penalty ==
         defaults.frequency_penalty == 0 and defaults.top_k in (0, -1) and defaults.detokenize,
         'unexpected sampling defaults')
    mode = LogprobsMode.PROCESSED_LOGPROBS
    need(mode.value == p.ENGINE['logprobs_mode'], 'log probability mode')
    llm = LLM(model=str(folder), tokenizer=str(folder), trust_remote_code=False,
              load_format='safetensors', **dict(p.ENGINE, logprobs_mode=mode))
    cfg = llm.llm_engine.vllm_config
    need(cfg.model_config.logprobs_mode is mode and not cfg.cache_config.enable_prefix_caching
         and cfg.model_config.max_model_len == p.ENGINE['max_model_len']
         and cfg.scheduler_config.max_num_seqs == p.ENGINE['max_num_seqs'], 'engine drift')
    tok = llm.get_tokenizer()
    need(tok.eos_token_id == p.EOS and
         hashlib.sha256(tok.chat_template.encode()).hexdigest() == ASSETS['chat_template.jinja'],
         'tokenizer or template mismatch')
    for digit in (0, 1):
        need(tok.encode(str(digit), add_special_tokens=False) == [15 + digit], 'digit token')
    return llm, tok, SamplingParams


def generate(engine, message, spec):
    llm, tok, params = engine
    messages = [dict(role='user', content=message)]
    options = dict(add_generation_prompt=True, enable_thinking=False)
    rendered = tok.apply_chat_template(messages, tokenize=False, **options)
    need(rendered == p.render(message), 'chat template mismatch')
    ids = list(tok.encode(rendered, add_special_tokens=False, truncation=False))
    need(ids and ids == list(tok.apply_chat_template(messages, tokenize=True, **options)),
         'tokenization mismatch')
    need(len(ids) + spec['max_tokens'] <= p.ENGINE['max_model_len'], 'context overflow')
    sampling = params(**spec)
    need(all(getattr(sampling, k) == v for k, v in spec.items()), 'sampling drift')
    start = time.monotonic()
    result, = llm.generate([dict(prompt_token_ids=ids.copy())], [sampling], use_tqdm=False)
    elapsed = time.monotonic() - start
    need(list(result.prompt_token_ids) == ids, 'changed prompt IDs')
    out, = result.outputs
    tokens = list(out.token_ids)
    need(type(out.text) is str and 1 <= len(tokens) <= spec['max_tokens'], 'incomplete output')
    need(all(type(t) is int and t >= 0 for t in tokens), 'invalid token')
    record = dict(inputs=ids, ids=tokens, text=out.text, finish=out.finish_reason, seconds=elapsed)
    if 'allowed_token_ids' in spec:
        need(tokens[0] in (15, 16) and out.text == str(tokens[0]-15)
             and out.finish_reason == 'length', 'invalid probe')
        step, = out.logprobs
        lp = [float(step[t].logprob) for t in (15, 16)]
        need(all(math.isfinite(q) and q <= 0 for q in lp)
             and abs(sum(map(math.exp, lp)) - 1) < 1e-5, 'invalid processed digit probabilities')
        record['logprobs_0_1'] = lp
    else:
        need((out.finish_reason == 'stop' and tokens[-1] == p.EOS and p.EOS not in tokens[:-1])
             or (out.finish_reason == 'length' and len(tokens) == spec['max_tokens']
                 and p.EOS not in tokens), 'inconsistent solver termination')
    return record


def collect(jobs, engine, parent=None):
    histories = dict(parent or {})
    for e, task in jobs:
        # Never substitute the key, resample an A, or silently drop a BL block.
        if e['panel'] == 31 and e['index'] == 0:
            for job, question in jobs:
                if job['panel'] == 31:
                    request(job, question, histories)
        key, message, spec = request(e, task, histories)
        r = generate(engine, message, spec)
        role = e['role']
        if role == 'C':
            sign = p.CELLS[e['cell']][0]
            log0, log1 = r['logprobs_0_1']
            r.update(z=sign * (log1 - log0), fork=int(r['ids'][0] == (16 if sign == 1 else 15)))
        else:
            gold = task['ga' if role == 'A' else 'gb']
            grade = strict_score(r['text'], str(gold), r['finish'], role)
            r.update(valid=grade['valid'], value=grade['value'], hit=int(grade['correct']))
            if role == 'A':
                histories[key] = dict(index=e['index'], text=r['text'], tokens=len(r['ids']),
                                      hit=r['hit'], valid=r['valid'])
            else:
                r['joint_hit'] = histories[key]['hit'] * r['hit']
        yield dict(event=e, spec=spec, **r)


def new_directory(path, model):
    need(path.is_absolute() and path.name not in ('', '..') and not path.is_symlink(),
         'use a new absolute output directory')
    dest = path.parent.resolve(strict=True) / path.name
    need(not dest.is_relative_to(HERE.parent) and not dest.is_relative_to(model)
         and not any((d / '.git').exists() for d in dest.parents),
         'keep private generations outside the code, model and version-controlled directories')
    dest.mkdir(mode=0o700, exist_ok=False)
    return dest


def run(jobs, folder, destination, parent=None):
    check_model(folder)
    out = new_directory(destination, folder)
    engine = load_engine(folder)
    adjusted = completed = 0
    outcomes = {}
    with (out / 'requests.jsonl').open('x', encoding='utf-8') as stream:
        for row in collect(jobs, engine, parent):
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n')
            stream.flush()
            os.fsync(stream.fileno())
            e = row['event']
            if e['panel'] == 28 and row['spec']['max_tokens'] != e['cap']:
                adjusted += 1
            label = f"AC{e['panel']}/{e['role']}/{row['spec']['max_tokens']}"
            counts = outcomes.setdefault(label, Counter())
            counts['calls'] += 1
            for field in ('valid', 'hit', 'joint_hit', 'fork'):
                if field in row:
                    counts[field] += int(row[field])
            completed += 1
            print(f"Recorded {completed}/{len(jobs)}", flush=True)
    need(completed == len(jobs), 'incomplete generation')
    summary = dict(scope='fresh replication', calls=completed, model=p.MODEL, revision=p.REVISION,
                   panels=sorted({e['panel'] for e, _ in jobs}), engine=p.ENGINE,
                   reduced_long_caps=adjusted, outcomes=outcomes,
                   historical_parent_sha256=PARENT_SHA256 if parent is not None else None)
    with (out / 'complete.json').open('x', encoding='utf-8') as stream:
        json.dump(summary, stream, indent=2, allow_nan=False)
    print(f'Completed. Long-arm requests with a reduced cap: {adjusted}.')


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--panel', choices=PANELS, default='all', help='28 and 31 include fresh panel 27 by default')
    cli.add_argument('--parent-ac27r', type=Path, metavar='FILE',
                     help='with panel 28 or 31, reuse the exact optional AC27R receipt export')
    cli.add_argument('--run', action='store_true', help='explicitly enable local GPU inference')
    cli.add_argument('--model-dir', type=Path, help='verified local NPR-4B snapshot')
    cli.add_argument('--output', type=Path, help='new absolute private directory outside this project')
    args = cli.parse_args()
    if args.run and (not args.model_dir or not args.output):
        cli.error('--run requires --model-dir and --output')
    if args.parent_ac27r and args.panel not in ('28', '31'):
        cli.error('--parent-ac27r requires --panel 28 or --panel 31')
    parent = load_parent(args.parent_ac27r) if args.parent_ac27r else None
    jobs = plan(args.panel, reuse=parent is not None)
    dry_run(jobs, parent)
    if not args.run:
        print('Dry run only. No model loaded or files written.')
        return
    run(jobs, args.model_dir.resolve(strict=True), args.output, parent)


if __name__ == '__main__':
    main()
