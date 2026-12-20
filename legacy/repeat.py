"""Post hoc matched comparison of the two short runs, never a pooled estimate.
P=only Pass correct, F=only Fork correct, +=both, -=neither. Round numbers
start at one in displays. The collected seed and session can change together.
"""
import sys, json, hashlib, re, argparse
from collections import Counter
from pathlib import Path
from statistics import mean
sys.path.insert(0, str(Path(__file__).resolve().parent))
from dataset import DATA, read
from protocol import need
from report import total, policies

def load(name):
    hashes = {n:h for h,n in (x.split('  ') for x in (DATA/'SHA256SUMS').read_text().splitlines())}
    raw = (DATA/name).read_bytes()
    need(hashlib.sha256(raw).hexdigest()==hashes[name],'data digest '+name)
    return json.loads(raw)

def paired():
    old,probes,tri = read(27)
    extra = load('ac28.json')['events']
    checks = load('checks.json')
    labels = {(x['panel'],x['index']):x for x in checks['solves']}
    need(len(labels)==len(checks['solves'])==96+128,'solve counts')
    cells = {}
    for panel,events in [(27,old['events']),(28,extra)]:
        for e in events:
            if e['role']=='C': continue
            f,t = (e['i'],e['fold']) if panel==27 else (e['family'],e['round'])
            role = e['role']
            rec = labels[panel,e['index']]
            val = rec['value']
            gold = str(old['tasks'][f]['g'+role[0].lower()])
            need((val is not None)==e['valid'] and (val==gold)==e['hit'],'terminal integer vs key')
            for col in ('input_digest','token_digest','first_1536_digest'):
                need(re.fullmatch('[a-f0-9]{64}',rec[col]) is not None,'digest format')
            if role=='A':
                need(panel==27 and e['hit']==1,'shared A')
                continue
            key = (f,t,role,0 if panel==27 else e['cap'])
            need(key not in cells,'duplicate')
            cells[key] = {**rec, **e}
    need(len(cells)==192,'B arms')
    changed = []
    rows = []
    for f in range(16):
        for t in (0,1):
            for arm in ('B0','BF'):
                o,s,l = (cells[f,t,arm,k] for k in (0,1536,2048))
                need(o['input_digest']==s['input_digest']==l['input_digest'],'prompt identity')
                need(o['seed']!=s['seed']==l['seed'],'old and fresh B seeds')
                need(s['token_digest']==l['first_1536_digest'],'short prefix')
                if s['finish']=='stop':
                    need(s['token_digest']==l['token_digest'],'natural stop')
                if l['hit']!=s['hit']:
                    need(l['hit']==1 and s['finish']=='length','late hit')
                    changed.append((f,t+1,arm,s['index'],l['index'],l['output_tokens']))
            def code(k):
                pair = tuple(cells[f,t,a,k]['hit'] for a in ('B0','BF'))
                return {(0,0):'-',(1,1):'+',(1,0):'F',(0,1):'P'}[pair]
            rows.append(dict(family=f,round=t+1,old=code(0),fresh=code(1536),long=code(2048)))
    keys = ('family','round','role','short_id','long_id','long_tokens')
    need(changed==[tuple(m[k] for k in keys) for m in checks['markers']],'case attribution')
    need(all(0<m['first_marker_end_token']<=1536<m['long_final_word_end_token']<=m['long_tokens']
             for m in checks['markers']),'marker locations')
    return old,probes,extra,rows,checks['markers']

def analyze():
    old,probes,extra,rows,markers=paired()
    winner = {'P':1,'F':-1,'+':0,'-':0}
    trans = Counter(r['old']+r['fresh'] for r in rows)
    def label(a,b):
        if a==0: return 'new' if b else 'tied_in_both'
        return 'became_tie' if b==0 else ('same' if a*b>0 else 'opposite')
    old_first={(e['i'],e['fold']):e['index'] for e in old['events'] if e['role']=='B0'}
    old_second={(e['i'],e['fold']):e['index'] for e in old['events'] if e['role']=='BF'}
    fresh={(e['family'],e['round'],e['role']):e['index'] for e in extra if e['cap']==1536}
    for r in rows:
        i,j = r['family'],r['round']-1
        r['old_fork_first'] = old_first[i,j]<old_second[i,j]
        r['fresh_fork_first'] = fresh[i,j,'B0']<fresh[i,j,'BF']
        r['order_changed'] = r['old_fork_first'] != r['fresh_fork_first']
    order_flips=sum(r['order_changed'] for r in rows)
    reversals_kept_order=[(r['family'],r['round']) for r in rows
                    if winner[r['old']]*winner[r['fresh']]==-1 and not r['order_changed']]
    need(order_flips==20 and reversals_kept_order==[(5,1),(9,2)],'order changes')
    changes = Counter(label(winner[r['old']],winner[r['fresh']]) for r in rows)
    groups = {}
    for part in ('old','fresh','long'):
        groups[part]=[sum(winner[r[part]] for r in rows if r['family']==f) for f in range(16)]
    old_to_fresh = {f:label(a,b) for f,(a,b) in enumerate(zip(groups['old'],groups['fresh'],strict=True))}
    need(changes==dict(same=1,opposite=3,became_tie=2,new=2,tied_in_both=24),'history changes')
    need([k for k,v in old_to_fresh.items() if v=='opposite']==[5,9] and
         'same' not in old_to_fresh.values(),'family reversals')
    # Given two outcomes per family, compare one best retrospective choice
    # per family with the best fixed arm. Denominators keep both rounds.
    hindsight={k:(sum(map(abs,g))-abs(sum(g)))/64 for k,g in groups.items()}
    p,_=policies(old,probes,0)
    delta=[a-b for a,b in zip(p['paired_mean'],p['legacy'],strict=True)]
    movement = sum(abs(v) for v in delta)/16
    useful = mean(abs(x*d/2) for x,d in zip(delta,groups['old'],strict=True))
    totals = total([e for i in (25,26,27) for e in read(i)[0]['events']]+extra)
    need((totals['n'],totals['input_tokens'],totals['output_tokens'])==(600,167871,383741),'costs')
    return dict(legend={'P':'only Pass','F':'only Fork','+':'both correct','-':'neither correct'},
        counts_by_stage={k:dict(Counter(r[k] for r in rows)) for k in groups},
        transition_old_fresh=dict(trans),grouped_transitions=dict(changes),
        family_pass_minus_fork_hits=groups,family_transition=old_to_fresh,
        hindsight_extra_proportions=hindsight,
        protocol_bound_pp=movement*100,observed_absolute_contributions_pp=100*useful,
        short_order_changes=order_flips,opposite_with_order_fixed=reversals_kept_order,
        rows=rows,markers=markers,collection=totals)

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--json',action='store_true')
    a=parser.parse_args()
    res=analyze()
    if a.json:
        print(json.dumps(res,indent=2,allow_nan=False))
    else:
        print('Same A history. AC27R short to AC28 fresh short. Post hoc, no pooling.')
        print('P pass only, F fork only, + both correct, - neither correct')
        print('ID     old   fresh  long    (two rounds in order)')
        for f in range(16):
            letters=[''.join(r[k] for r in res['rows'] if r['family']==f) for k in ('old','fresh','long')]
            print('%02d      %s     %s     %s'%(f,*letters))
        for k in ('grouped_transitions','short_order_changes','opposite_with_order_fixed','hindsight_extra_proportions','collection'):print(k,res[k])
        print('Checked 224 extracted terminal values and 64 sets of input and prefix digests.')
