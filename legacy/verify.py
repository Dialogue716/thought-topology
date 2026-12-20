"""Check public tables, deterministic seeds, metrics and cost accounting. No fitting."""
import argparse
import json
import sys
import hashlib
from pathlib import Path
from statistics import mean
sys.path.insert(0,str(Path(__file__).resolve().parent))
from dataset import read, SEEDS
from report import panel, policies
from protocol import need, user, render, spec_for


def seed(*parts):
    encoded = json.dumps(parts, separators=(',',':')).encode()
    return int(hashlib.sha256(encoded).hexdigest()[:8],16) & 0x7fffffff


def validate(v):
    d, c, tri = read(v)
    start = 16 if v==25 else 0
    if v==25:
        for s in SEEDS:
            expected = [seed('AC25_PILOT','mask',s,i)%2 for i in range(16)]
            need(d['masks'][str(s)]==expected,'mask derivation')
    for e in d['events']:
        key = e['i'],e['fold'],e['role'][0]
        if v==25:
            expected = seed('AC25_PILOT','dispatch',*key)
        else:
            expected = seed('AC'+str(v),'sample',*key,e.get('cell'))
        need(expected==e['seed'] and spec_for(e)['seed']==expected,'request seed')
        if e['role']!='BF':
            msg = render(user(d['tasks'][e['i']],e))
            need(msg.count('<|im_start|>')==2 and msg.count('<|im_end|>')==1,'rendered prompt')
    r = panel(v)
    p,_ = policies(d,c,start)
    for k,w in p.items():
        q = r['policies'][k]
        values = []
        for (i,f),g in tri.items():
            if i >= start:
                a,b,h = (g[z]['hit'] for z in ('A','B0','BF'))
                values.append(a*(w[i-start]*b+(1-w[i-start])*h))
        need(abs(mean(values)-q['joint'])<1e-12,'direct joint score')
        need(abs(q['vs_legacy'])<=q['abs_vs_legacy_bound']+1e-12,'attainable bound')
        need(abs(q['rate_term']+q['allocation']-q['vs_legacy'])<1e-12,'allocation')
    for field in ('n','input_tokens','output_tokens','seconds'):
        need(abs(sum(v[field] for v in r['costs']['by_role'].values())-
                 r['costs']['collection'][field])<1e-8,'cost total')
    if v==27:
        need(r['sensitivity']['count']==r['control_summary']['digit_diagnostic']['count'],'digit condition')
    print(f"AC{v} verified {len(d['events'])} calls, {len(tri)} pairs and {len(p)} policies.")


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--panel',type=int,choices=[25,26,27])
    panel_id=cli.parse_args().panel
    for v in ([panel_id] if panel_id else [25,26,27]):
        validate(v)
