"""Read the public exercise tables and reconstruct paired binary outcomes."""
import hashlib
import json
import math
from pathlib import Path
from protocol import CELLS, CAP, need, user

DATA = Path(__file__).resolve().parent.parent / 'data'
SEEDS = (94391, 196613, 541349)


def read(v):
    need(v in (25, 26, 27), 'unknown panel')
    path = DATA / f'ac{v}.json'
    hashes = {name: h for h, name in (x.split('  ') for x in (DATA / 'SHA256SUMS').read_text().splitlines())}
    raw = path.read_bytes()
    need(hashlib.sha256(raw).hexdigest() == hashes[path.name], 'data checksum')
    d = json.loads(raw)
    tasks, events = d['tasks'], d['events']
    if v==27:
        a=d['collection']
        need(a['scope']=='AC27R_AMENDED' and a['confirmation'] is False and a['inference_sessions']==[92,84]
             and a['first_session_last_index']==91 and a['prior_response_unchanged'] and a['repeat_requests']==0,
             'amendment')
        e=events[91]
        need(e['role']=='B0' and e['finish']=='length' and not e['hit'] and e['output_tokens']==1536,
             'retained interruption')
    n, c = (24, 24) if v == 25 else (16, 80)
    need(d['version'] == v and len(tasks) == n and len(events) == c + 96, 'panel shape')
    need([t['i'] for t in tasks] == list(range(n)), 'state order')
    need([e['index'] for e in events] == list(range(c+96)), 'event order')
    need(len({e['seed'] for e in events}) == c + 64, 'unexpected seed collision')
    for e in events:
        need(0 <= e['i'] < n and 0 < e['input_tokens'] <= 20480-CAP and
             math.isfinite(e['seconds']) and e['seconds'] >= 0, 'request fields')
        if e['role'] != 'BF':
            user(tasks[e['i']], e)  # BF requires A text, deliberately excluded.
    probes = [{} for _ in tasks]
    for e in events[:c]:
        i, cell = e['i'], e['cell']
        need(e['role'] == 'C' and e['fold'] == -1 and cell not in probes[i] and
             e['output_tokens'] == 1 and math.isfinite(e['z']) and e['fork'] in (0, 1), 'probe')
        probes[i][cell] = e
    cells = {'legacy'} if v == 25 else set(CELLS)
    need(all(set(p) == cells for p in probes), 'missing control condition')
    triples = {}
    for j in range(c, c+96, 3):
        a, u, w = events[j:j+3]
        key = a['i'], a['fold']
        need(key not in triples and a['role'] == 'A' and {u['role'], w['role']} == {'B0', 'BF'}
             and a['seed'] != u['seed'] == w['seed'], 'paired order or seeds')
        for e in (a, u, w):
            need((e['i'], e['fold']) == key and e['hit'] in (0, 1) and
                 e['finish'] in ('stop', 'length') and 0 < e['output_tokens'] <= CAP and
                 (e['finish'] != 'length' or (e['output_tokens'] == CAP and not e['valid'])) and
                 (not e['hit'] or e['valid']), 'strict score inconsistency')
        triples[key] = {e['role']: e for e in (a, u, w)}
    expected = {(i,f) for i in range(n) for f in range(1 if v == 25 and i < 16 else 2)}
    need(set(triples) == expected, 'missing or extra pair')
    if v != 25:
        for i in range(n):
            need((triples[i,0]['B0']['index'] < triples[i,0]['BF']['index']) !=
                 (triples[i,1]['B0']['index'] < triples[i,1]['BF']['index']), 'B order reversal')
    if v == 25:
        need([t['split'] for t in tasks] == ['train']*16 + ['dev']*8, 'AC25 split')
        for seed in SEEDS:
            mask = d['masks'][str(seed)]
            need(len(mask) == 16 and all(x in (0, 1) for x in mask), 'action mask')
    return d, probes, triples


def paired_rows(d, triples, train=False):
    """Index rows locally on each evaluation panel. AC25 dev state 0 is original 16."""
    begin = 0 if train or d['version'] != 25 else 16
    end = 16 if train else len(d['tasks'])
    rows = []
    for (i,f), obs in sorted(triples.items()):
        if begin <= i < end:
            a,b,h = (obs[k]['hit'] for k in ('A','B0','BF'))
            rows.append(dict(i=i-begin, source=d['tasks'][i]['source'], fold=f,
                             a=a, b=b, f=h, x=a*b, y=a*h))
    return rows
