"""RX34 GPU worker: a fresh-seed repeat of the three conditions for task B on the recorded states.

B0: no first answer shown. BL: only the last line of the first answer shown. BF: the full first answer shown.
Stages (each record is saved as it is made; anything already saved is skipped):
  R   the planned blocks: one call per condition, all with the same new seed
  F   forced read-outs on the new answers (at the answer's own final line; at 1,520 tokens; at the end of a long cap)
No recorded call is repeated with its recorded seed. The B0 and BF prompts are the token IDs stored in the earlier
records, so they are the same prompts by construction. The BL prompt is built by the project's own design31.prompt
and is used only if, for all 32 AC27R states, it equals the BL prompt stored in AC31. Engine settings, model files,
tokenizer and sampling settings are those of AC31; only the seed and, on an A100, the output cap differ. Outcomes at
the project's cap of 1,536 are read by cutting the output at 1,536 tokens.
"""
import datetime
import json
import math
import os
import platform
import sys
import time
from pathlib import Path

import rx_core as c

ROOT = Path(__file__).resolve().parent
W = Path(os.environ.get('RX_W', '/content/tt34_rx'))
DRIVE = Path(os.environ.get('RX_DRIVE', '/content/drive/MyDrive'))
D = DRIVE / 'COMP4901B_RX34R32'
LOCAL = W / 'study'
ENV = '2e4fc2e21a6ec4e433bbe5d654f0e1b93223b9ec40fc8c55f5efde6beec1a4b1'        # AC31 runtime digest (one L4)
TEMPLATE = '40c21f34cf67d8c760ef72f8ad3ae5afad514299d4b06e91dd9a8d705af7b541'   # chat template
TOKENIZER = '2622ade3008b8c240c43108ba5972470c13162a8abaf393295d34250d78d6a81'  # tokenizer.json
F_GRACE = 45 * 60                       # the forced read-outs may run this long after the sampling time limit


def now():
    return datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat(timespec='seconds')


def status(text):
    print('RXLIVE', now(), text, flush=True)


class Stop(Exception):
    pass


import rx_store as store
from rx_store import Ledger


def load_parent(spec):
    blob = store.read(DRIVE / spec['name'])
    c.need(c.sha(blob) == spec['sha256'], 'parent changed: ' + spec['name'])
    return json.loads(blob)


def load_ac25(spec, names, first):
    """AC25R is kept on Drive as one file per call. Each file is checked against the folder's own sealed inventory.

    names are needed for B0 and BF; first are the stored first answers, needed only for BL."""
    folder = DRIVE / spec['folder']

    def read(name, inventory):
        data = store.read(folder / name)
        c.need(c.sha(data) == inventory[name], 'AC25R file differs: ' + name)
        return json.loads(data)

    blob = store.read(folder / 'complete.json')
    c.need(c.sha(blob) == spec['complete_sha256'], 'AC25R complete.json')
    seal = json.loads(blob)
    inventory = seal['inventory']
    c.need(seal['root'] == spec['root'], 'AC25R inventory')
    return {k: read(k, inventory) for k in names + first}


def guard(cfg, timed=True, force=False):
    if cfg.get('supervisor'):
        c.need(os.getppid() == cfg['supervisor'] and os.path.ismount('/content/drive'), 'supervisor / mount lost')
        c.need(store.read(D/'ACTIVE') == cfg['session_id'].encode(), 'writer lost ownership')
    if store.present(D / 'STOP'):
        raise Stop('STOP file found')
    if time.time() >= cfg['deadline'] + F_GRACE:
        raise Stop('read-out deadline')
    if timed and not force and time.time() >= cfg['deadline']:
        raise Stop('sampling deadline')


def validate_response(r, cap):
    ids = r['ids']
    c.need(isinstance(r['text'], str) and isinstance(ids, list) and 0 < len(ids) <= cap and
           all(type(x) is int and 0 <= x < 151936 for x in ids), 'output IDs/text')
    c.need((r['finish'] == 'length' and len(ids) == cap and c.EOS not in ids) or
           (r['finish'] == 'stop' and ids[-1] == c.EOS and c.EOS not in ids[:-1]), 'EOS / cap mismatch')


def one(llm, params, ids):
    """One request alone, as in AC25-AC31."""
    t = time.monotonic()
    (out,) = llm.generate([dict(prompt_token_ids=list(ids))], [params], use_tqdm=False)
    elapsed = time.monotonic() - t
    (a,) = out.outputs
    c.need(list(out.prompt_token_ids) == list(ids) and elapsed > 0 and math.isfinite(elapsed), 'echo or clock')
    return dict(ids=list(a.token_ids), text=a.text, finish=a.finish_reason, stop=a.stop_reason), elapsed


def parents():
    import dataset
    panels = {}
    for v in (25, 26, 27):
        data, _, tri = dataset.read(v)
        panels[v] = dict(tasks=data['tasks'], tri=tri)
    recs = {27: load_parent(c.PARENT27), 26: load_parent(c.PARENT26)}
    names25 = sorted({'i%03d.json' % g[role]['index'] for g in panels[25]['tri'].values() for role in ('B0', 'BF')})
    first25 = sorted({'o%03d.json' % g['A']['index'] for g in panels[25]['tri'].values()})
    recs[25] = load_ac25(c.PARENT25, names25, first25)

    recs[31] = load_parent(c.PARENT31)
    return panels, recs


def prepare(tok, events, cap):
    import design31
    import protocol
    panels, recs = parents()
    def ask_of(v, i, fold, role):
        ev = panels[v]['tri'][i, fold][role]
        ask = recs[v]['i%03d.json' % ev['index']]['data']['ask']
        e = ask['event']
        c.need((e['i'], e['fold'], e['role'], e['seed'], e['index']) == (i, fold, role, ev['seed'], ev['index']) and
               ask['spec']['seed'] == ev['seed'] and ask['spec']['max_tokens'] == c.BASE and
               len(ask['inputs']) == ev['input_tokens'], 'parent record does not match the data table')
        return ask

    def build_bl(v, i, fold):
        """The last-line prompt, built by the project's own function from the stored first answer."""
        g = panels[v]['tri'][i, fold]
        a_text = recs[v]['o%03d.json' % g['A']['index']]['data']['response']['text']
        msg = design31.prompt(panels[v]['tasks'][i], {'role': 'BL'}, a_text)
        s = tok.apply_chat_template([dict(role='user', content=msg)], tokenize=False, add_generation_prompt=True, enable_thinking=False)
        ids = list(tok.encode(s, add_special_tokens=False, truncation=False))
        c.need(s == protocol.render(msg) and ids, 'BL render')
        c.need(ids == list(tok.apply_chat_template([dict(role='user', content=msg)], tokenize=True,
               add_generation_prompt=True, enable_thinking=False)), 'BL chat IDs')
        return ids, c.sha(msg.encode())

    for seq, literal in [(c.SUFFIX, '\n\nFINAL = '), (c.NATURAL, 'FINAL = ')]:
        c.need(tok.decode(seq, skip_special_tokens=False, clean_up_tokenization_spaces=False) == literal, 'probe suffix')
    bl_ids = {}
    asks, keys, ids_by_state = [], [], {}
    for e in events:
        v, i, fold, role = e['panel'], e['i'], e['fold'], e['role']
        state = (v, i, fold)
        keys.append(str(panels[v]['tasks'][i]['gb']))
        old = ask_of(v, i, fold, 'B0' if role == 'BL' else role)
        spec = dict(protocol.spec_for(e), max_tokens=cap)
        c.need(old['spec'] == protocol.spec_for(old['event']) and e['seed'] != old['spec']['seed'], 'parent spec')
        if state + (role,) not in ids_by_state:
            if role == 'BL':
                bl_ids[state] = build_bl(*state)
                ids = bl_ids[state][0]
            else:
                ids = old['inputs']
                ai = panels[v]['tri'][i,fold]['A']['index']
                history = recs[v]['o%03d.json' % ai]['data']['response']['text'] if role == 'BF' else None
                msg = protocol.user(panels[v]['tasks'][i], {'role':role}, history)
                rendered = protocol.render(msg)
                c.need(old['message_sha'] == c.sha(msg.encode()) and old['rendered'] == c.sha(rendered.encode()),
                       'parent message or template digest')
                c.need(list(tok.encode(rendered, add_special_tokens=False, truncation=False)) == ids, 'stored render drift')
            c.need(ids and all(type(x) is int and 0 <= x < 151936 for x in ids)
                   and len(ids) + cap <= 20480, 'input tokens / context')
            ids_by_state[state + (role,)] = ids
        ids = ids_by_state[state + (role,)]
        ask = dict(event=e, inputs_sha=c.dig(ids), input_tokens=len(ids), spec=spec)
        if role == 'BL':
            ask.update(inputs=ids, message_sha=bl_ids[state][1])
        else:
            ask.update(parent=dict(panel=v, index=old['event']['index'], seed=old['event']['seed']))
        asks.append((ask, ids))
    c.need(len(bl_ids) == 84 and len(ids_by_state) == 276, 'state count')
    matched = {}
    for n in range(192):
        old = recs[31]['i%03d.json' % n]['data']['ask']
        e = old['event']
        if e['role'] == 'BL':
            k = (27, e['family'], e['round'])
            c.need(old['inputs'] == bl_ids[k][0], 'AC31 BL replica %d' % n)
            matched[k] = matched.get(k, 0) + 1
    c.need(len(matched) == 32 and set(matched.values()) == {2}, 'AC31 BL replicas')
    return asks, keys


def score(r, key, role):
    import scoring
    sc = scoring.strict_score(r['text'], key, r['finish'], role)
    return dict(valid=bool(sc['valid']), value=sc['value'], correct=bool(sc['correct']))


def names(n):
    return tuple('%s%03d.json' % (p, n) for p in ('R_i', 'R_o', 'F_i', 'F_n'))


def record_count(records, events, cfg):
    """Require one contiguous prefix and atomic block ownership. No redispatch of unknown requests."""
    mystery = store.pending(records)
    c.need(not mystery, 'uncertain dispatch: ' + repr(mystery))
    count = sum(k.startswith('R_o') for k in records)
    nf = sum(k.startswith('F_n') for k in records)
    c.need(nf <= count <= len(events), 'impossible counts')
    expected = {p + '%03d.json' % n for p, size in [('R_i', count), ('R_o', count), ('F_i', nf), ('F_n', nf)] for n in range(size)}
    c.need({k for k in records if k.startswith(('R_', 'F_'))} == expected, 'non-prefix / orphan')
    sessions = {}
    for n in range(count):
        a, b, fi, fn = names(n)
        x, y = records[a], records[b]
        e = events[n]
        c.need(x['ask']['event'] == e and x['ask']['spec']['max_tokens'] == cfg['cap'] and
               x['ask']['spec']['seed'] == e['seed'], 'request binding')
        for first, second in [(a,b)] + ([(fi,fn)] if n < nf else []):
            i, o = records[first], records[second]
            c.need(o['intent_sha256'] == c.dig(i) and i['run_id'] == o['run_id'] == cfg['run_id']
                   and i['session_id'] == o['session_id'] == cfg['session_id'], 'run / session mismatch')
        c.need(sessions.setdefault(e['block'], x['session_id']) == x['session_id'], 'mixed session block')
        validate_response(y['response'], cfg['cap'])
        c.need(score(y['response'], y['key'], e['role']) == y['score'], 'score drift')
        if n < nf:
            c.need(records[fi]['response_sha256'] == c.dig(y), 'probe source')
    if count < len(events) and events[count]['block'] in sessions:
        c.need(sessions[events[count]['block']] == cfg['session_id'], 'open block in prior session')
    return count, nf


def make_review(records, events, cfg, stopped=None, f_note=None):
    count, nf = record_count(records, events, cfg)
    pre = records['pre.json']
    cap = cfg['cap']
    c.need(pre['plan'] == c.PLAN_SHA and pre['format'] == c.FORMAT and
           all(pre[k] == cfg[k] for k in ('run_id','cap','arms','gpu','gpu_kind','deadline','hard_stop')), 'preflight mismatch')
    rows = []
    force_ok = nf == count == len(events)
    for n, e in enumerate(events[:count]):
        a, b, fi, fn = names(n)
        r = records[b]
        row = dict(e, tokens=len(r['response']['ids']), finish=r['response']['finish'],
                   **r['score'], key=r['key'], seconds=round(r['elapsed'], 6))
        if fn in records:
            need = c.probe_kinds(row['finish'], row['valid'], row['tokens'], cap)
            reads = records[fn]['reads']
            c.need([x['kind'] for x in reads] == records[fi]['kinds'] == need, 'probe coverage mismatch')
            row['reads'] = []
            for x in reads:
                if 'error' in x:
                    force_ok = False
                else:
                    validate_response(x, c.FORCED_SPEC['max_tokens'])
                    c.need(x['read'] == c.read_forced(x['text']), 'probe parse mismatch')
                row['reads'].append(dict(kind=x['kind'], w=x['w'], strict=x.get('read',{}).get('strict'),
                                         lenient=x.get('read',{}).get('lenient'), error='error' in x))
        rows.append(row)
    if count == len(events):
        c.need(c.dig([records[names(n)[0]]['ask'] for n in range(count)]) == pre['asks_sha256'], 'request set')
    result = dict(format=c.FORMAT, run_id=cfg['run_id'], tag=c.TAG, plan=c.PLAN_SHA, cap=cap, arms=cfg['arms'],
                  bl=pre['bl'], ac25_available=True, planned=len(events), in_scope=len(events), rows=rows,
                  sampling_complete=count == len(events), force_complete=force_ok, stopped=stopped, forced_note=f_note)
    return result


def params(factory, spec):
    obj = factory(**spec)
    c.need(all(getattr(obj,k) == v for k,v in spec.items()), 'sampling settings drift')
    if hasattr(obj,'min_tokens'):
        c.need(obj.min_tokens == 0 and obj.detokenize and obj.top_k in (0,-1) and obj.min_p == 0
               and obj.presence_penalty == obj.frequency_penalty == 0, 'sampling defaults')
    return obj


def run(tok, llm, SamplingParams, cfg):
    plan = c.read_plan(ROOT/'rx_plan.json')
    events = plan['events']
    led = Ledger(LOCAL, D, cfg)
    records = store.reconcile(LOCAL, D, cfg)
    c.need('review.json' not in records and 'complete.json' not in records, 'already sealed')
    cap = cfg['cap']
    c.need(cfg['arms'] == c.ARMS['RXGO'] and cap == c.CAPS[cfg['gpu_kind']] and
           cfg['hard_stop'] == cfg['deadline'] + 3900, 'scope or deadline')
    count, nf = record_count(records, events, cfg)
    asks, keys = prepare(tok, events, cap)
    pre = {k: cfg[k] for k in ('run_id','gpu','gpu_kind','cap','arms','deadline','hard_stop','env_sha256')}
    pre.update(format=c.FORMAT, plan=c.PLAN_SHA, asks_sha256=c.dig([x[0] for x in asks]),
               bl=dict(enabled=True, skipped=[], states=84, calibration_states=32, calibration_inputs=64))
    binding = dict(run_id=cfg['run_id'], session_id=cfg['session_id'])

    def commit(name, **fields):
        c.need(name not in records, 'duplicate ' + name)
        obj = dict(fields, **binding)
        digest = led.put(name, obj)
        records[name] = obj
        if cfg.get('supervisor') and name.startswith(('R_o','F_n')):
            print('RXCOMMIT', name, flush=True)
        return digest

    if 'pre.json' in records:
        c.need(pre == records['pre.json'], 'preflight has changed')
    else:
        c.need(not count, 'missing preflight')
        led.put('pre.json', pre)
        records['pre.json'] = pre
    for n in range(count):
        a, b, _, _ = names(n)
        c.need(records[a]['ask'] == asks[n][0] and records[b]['key'] == keys[n], 'saved request mismatch')
    params(SamplingParams,c.FORCED_SPEC)
    params(SamplingParams,asks[0][0]['spec'])
    status('READY %s | cap %d | BL 32/32 states, 64/64 records | 720 planned | %d saved' %
           (cfg['gpu_kind'],cap,count))
    stopped = f_note = None
    try:
        for n in range(count,len(events)):
            e = events[n]
            guard(cfg, timed=e['pos']==0)
            a, b, _, _ = names(n)
            ask, ids = asks[n]
            p = params(SamplingParams, ask['spec'])
            # The first durable intent opens the block. Do not split it on a soft deadline during the write.
            digest = commit(a, ask=ask, sgt=now())
            guard(cfg, timed=False)
            start = now()
            r, elapsed = one(llm,p,ids)
            validate_response(r,cap)
            if cfg.get('supervisor'):
                decoded = tok.decode(r['ids'], skip_special_tokens=False, clean_up_tokenization_spaces=False)
                suffixes = ('', '<|im_end|>') if r['finish']=='stop' else ('','\ufffd',' \ufffd')
                c.need(any(decoded == r['text']+z for z in suffixes), 'unexpected token/text drift')
            commit(b, response=r, key=keys[n], score=score(r,keys[n],e['role']), elapsed=elapsed,
                   start=start, end=now(), intent_sha256=digest)
            count += 1
            if count % 10 == 0 or count in (1,3,276):
                status('R %d/720 | round %d | %.1f min remaining' %
                       (count,e['round'],max(0,cfg['deadline']-time.time())/60))
    except Stop as exc:
        stopped = str(exc)
        status(stopped)
        if store.pending(records):
            raise ValueError('STOP before dispatch with a committed intent') from exc

    failures = 0
    try:
        for n in range(nf,count):
            guard(cfg,force=True)
            _, b, fi, fn = names(n)
            answer = records[b]
            ids, r = asks[n][1], answer['response']
            out = r['ids']
            kinds = c.probe_kinds(r['finish'],answer['score']['valid'],len(out),cap)
            digest = commit(fi, response_sha256=c.dig(answer), kinds=kinds, sgt=now())
            reads = []
            for kind in kinds:
                w = None
                try:
                    if f_note:
                        raise Stop(f_note)
                    guard(cfg, force=True)
                    if kind == 'own':
                        w = c.natural_cut(out)
                        x = ids + out[:w] + c.NATURAL
                    else:
                        w = (c.BASE if kind == 'base' else cap) - c.RESERVE
                        x = c.forced_input(ids,out,w)
                    c.need(len(x)+c.FORCED_SPEC['max_tokens'] <= 20480, 'probe context')
                    q, seconds = one(llm, params(SamplingParams,c.FORCED_SPEC), x)
                    validate_response(q,c.FORCED_SPEC['max_tokens'])
                    failures = 0
                    reads.append(dict(q,kind=kind,w=w,read=c.read_forced(q['text']),elapsed=seconds,inputs_sha=c.dig(x)))
                except Stop as exc:
                    f_note = str(exc)
                    reads.append(dict(error=f_note,kind=kind,w=w))
                except (ValueError,RuntimeError,TypeError,IndexError) as exc:
                    reads.append(dict(error=type(exc).__name__,kind=kind,w=w))
                    if w is not None:
                        failures += 1
                    if failures >= 3:
                        f_note = 'three consecutive probe failures'
                    status('F failed %d %s %s' % (n,kind,type(exc).__name__))
            commit(fn, reads=reads, sgt=now(), intent_sha256=digest)
            if (n+1)%32 == 0 or n+1 in (1, 8, count):
                status('F %d/%d' % (n+1,count))
            if f_note:
                break
    except Stop as exc:
        f_note = str(exc)
    review = make_review(records,events,cfg,stopped,f_note)
    return review, led, review['sampling_complete'] and review['force_complete'] and not stopped


def main():
    sys.path.insert(0, str(ROOT))
    import rx_pf
    pf = rx_pf.pf                                             # preflight with the GPU check that also accepts an A100
    c.need(os.path.ismount('/content/drive') and D.is_dir() and LOCAL.is_dir(), 'Drive or folders missing')
    c.need(os.environ.get('TT_WORKSPACE') == str(W) and Path(sys.executable).parent == W / 'venv/bin', 'wrong workspace')
    cfg = json.loads((W / 'session.json').read_bytes())
    c.need(cfg.get('supervisor') == os.getppid(), 'lost supervisor')
    c.need(cfg['gpu_kind']=='A100' and cfg['deadline'] <= 1797729805.2541502, 'GPU or deadline')
    store.check_idle(W)
    os.environ.update(VLLM_USE_V1='1', VLLM_ENABLE_V1_MULTIPROCESSING='0', HF_HUB_OFFLINE='1',
                      VLLM_NO_USAGE_STATS='1', HF_HUB_DISABLE_TELEMETRY='1', HF_HUB_DISABLE_IMPLICIT_TOKEN='1')
    folder = W / 'models' / 'NPR-4B'
    rec = json.loads((folder / 'TT_REVISION.json').read_bytes())
    guard(cfg)
    c.need(store.read(LOCAL/'run.json') == store.read(D/'run.json') == c.raw({k:v for k,v in cfg.items()
           if k not in ('supervisor','session_id')}), 'session configuration changed')
    pf.host(W, True)
    hw = pf.hardware('bfloat16')                              # one L4 or one A100, BF16, pinned package versions
    pf.verify_files(folder, rec)                              # every model and tokenizer file against its hash
    kind = c.gpu_kind(hw['device'], hw['capability'])
    c.need(kind is not None and c.CAPS[kind] == cfg['cap'], 'GPU type changed since the notebook cell checked it')
    env = dict(backend='vllm', python=platform.python_version(), device=hw['device'], cuda=hw['cuda'],
               packages=hw['packages'], model=c.dig(rec), revision=rec['revision'])
    c.need(hw['device'] == cfg['gpu'] and platform.python_version() == cfg['base_python'], 'runtime changed')
    c.need(c.dig(dict(env, device='NVIDIA L4', python='3.12.3')) == ENV, 'AC31 runtime drift')
    cfg['env_sha256'] = c.dig(env)
    same_env = cfg['env_sha256'] == ENV
    status('GPU %s | runtime digest %s | same as AC31 (one L4): %s' % (hw['device'], c.dig(env), same_env))
    c.need(c.sha((folder / 'tokenizer.json').read_bytes()) == TOKENIZER, 'tokenizer file')
    from vllm import LLM, SamplingParams, envs
    from vllm.config import LogprobsMode
    c.need(envs.VLLM_USE_V1 and not envs.VLLM_ENABLE_V1_MULTIPROCESSING, 'wrong V1 mode')
    kwargs = dict(dtype='bfloat16', generation_config='vllm', max_model_len=20480, max_num_seqs=4, enable_prefix_caching=False,
                  seed=43971, tensor_parallel_size=1, gpu_memory_utilization=.90, enforce_eager=False,
                  logprobs_mode='processed_logprobs')
    llm = LLM(model=str(folder), **dict(kwargs, logprobs_mode=LogprobsMode.PROCESSED_LOGPROBS))
    try:
        vc = llm.llm_engine.vllm_config
        settings = (vc.cache_config.enable_prefix_caching, vc.scheduler_config.max_num_seqs, vc.model_config.max_model_len)
        mode = vc.model_config.logprobs_mode
        c.need(settings == (False, 4, 20480) and mode is LogprobsMode.PROCESSED_LOGPROBS and
               mode.value == 'processed_logprobs', 'engine configuration')
        tok = llm.get_tokenizer()
        c.need(tok.eos_token_id == c.EOS and c.sha(tok.chat_template.encode()) == TEMPLATE, 'tokenizer')
        led = Ledger(LOCAL, D, cfg)
        k = len([x for x in led.names() if x.startswith('load_')]) + 1
        led.put('load_%d.json' % k, dict(sgt=now(), env=env, env_sha256=c.dig(env), same_env_as_ac31=same_env, gpu_kind=kind,
                                         configuration=kwargs, eos=tok.eos_token_id, session=cfg))
        review, led, complete = run(tok, llm, SamplingParams, cfg)
        store.save(W/'worker_done.json', c.raw(dict(complete=complete, stopped=review['stopped'],
                   forced_note=review['forced_note'], review_sha256=c.dig(review), run_id=cfg['run_id'])))
        status('worker saved %d calls | all stages complete=%s' % (len(review['rows']),complete))
    finally:
        import torch.distributed as dist
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == '__main__':
    main()
