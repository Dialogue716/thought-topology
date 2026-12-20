"""Supplementary AC27R checks on the released table. All values conditional.
No inference, refitting, network calls, edits to historical scores, or simulation.
Run with CPython 3.12. Frequencies and percentage points are distinguished.
"""
import math,sys,json
from itertools import combinations
from pathlib import Path
from collections import Counter
from statistics import mean
from fractions import Fraction as F
sys.path.insert(0,str(Path(__file__).resolve().parent))
from dataset import read,paired_rows
from report import policies
from protocol import need

def exact(contrib):
    """All size-16 count vectors, combining all zero entries in one class."""
    n=len(contrib)
    v=[x for x in contrib if x]
    zeros=n-len(v)
    need(len(v)==5 and n==16, 'this check uses the observed five active families')
    cases=[]
    for markers in combinations(range(n+len(v)),len(v)):
        points=(-1,)+markers+(n+len(v),)
        h=[b-a-1 for a,b in zip(points,points[1:])]
        weight=math.factorial(n)//math.prod(math.factorial(i) for i in h)*zeros**h[-1]
        cases.append((100*math.fsum(q*x for q,x in zip(h,v))/n,weight))
    need(sum(k for _,k in cases)==n**n,'bootstrap mass')
    cases.sort()
    def quantile(numer):
        partial=0
        for score,w in cases:
            partial+=w
            if 40*partial>=numer*n**n:return score
    return dict(combinations=len(cases),total_draws=n**n,all_ties_probability=(zeros/n)**n,
            exact_cdf_percentiles_pp=[quantile(1),quantile(39)],
            caveat='Independent diagnostic, not a replacement for the locked 10000 draws with linear interpolation.')

def analyze():
    d,c,t=read(27)
    prob,_=policies(d,c,0);p=prob['paired_mean'];q=prob['legacy']
    rows=paired_rows(d,t)
    delta=[a-b for a,b in zip(p,q)]
    signs=[r['x']-r['y'] for r in rows]
    m=[mean(signs[i:i+2]) for i in range(0,32,2)]
    contrib=[a*b for a,b in zip(delta,m)]
    primary=mean(contrib)*100
    cells=Counter();parts=Counter()
    def mark(v):
        return 'limit' if v['finish']=='length' else 'hit' if v['hit'] else 'wrong'
    for r in rows:
        u=t[r['i'],r['fold']]
        need(u['A']['hit']==1,'A hit')
        k=mark(u['B0'])+' / '+mark(u['BF'])
        cells[k]+=1
        seg='length' if 'limit' in k else 'both_natural'
        parts[seg]+=100*delta[r['i']]*(r['x']-r['y'])/32
        need(len({int(l['index']>=92) for l in u.values()})==1,'split triplet')
    need(math.isclose(sum(parts.values()),primary,abs_tol=1e-12),'decomposition')
    lengths=[u['A']['output_tokens'] for u in t.values()]
    dynamic={}
    for limit in (2048,2560,3072):
        upper=[min(limit,3072-v) for v in lengths]
        extra={b:sum(min(limit,3072-u['A']['output_tokens'])-1536 for u in t.values()
                if u[b]['finish']=='length') for b in ('B0','BF')}
        need(max(a+b for a,b in zip(lengths,upper))<=3072,'output limit')
        dynamic[str(limit)]=dict(range=[min(upper),max(upper)],mean_cap=mean(upper),
            max_increment_if_only_clipped_streams_extend=extra)
    # Swing in the comparison from a single flipped length failure, keeping
    # the A score, all other outcomes, and both probability vectors unchanged.
    flips=[(primary+100*delta[r['i']]*(1 if role=='B0' else -1)/32,r['i'],r['fold'],role)
           for r in rows for role in ('B0','BF') if t[r['i'],r['fold']][role]['finish']=='length']
    return dict(scope='Post hoc conditional audit. No observed outcomes above the original limit.',
        primary_pp=primary,allocation_absolute_pp=100*mean(map(abs,delta)),
        total_absolute_movement_on_zero_margin_families_fraction=sum(abs(a) for a,b in zip(delta,m) if not b)/sum(map(abs,delta)),
        useful_absolute_movement_on_this_table_pp=100*mean(map(abs,contrib)),contribution_pp=parts,
        per_family=[dict(i=i,source=x['source'],probability_change_pp=100*delta[i],average_margin=m[i],
                    contribution_pp=100*contrib[i]/16) for i,x in enumerate(d['tasks'])],
        deterministic_threshold_switch_count=sum((x>.5)!=(y>.5) for x,y in zip(p,q)),
        exact_resampling=exact(contrib),B0_by_BF=dict(cells),
        single_recovery_primary_extremes_pp_id_round_role=[min(flips),max(flips)],
        first_response_length=[min(lengths),mean(lengths),max(lengths)],
        unused_A_budget_transfer=dynamic,
        formula='B cap = min(limit, 3072 - observed A tokens). Limit 3072 transfers all remaining capacity. Probes separate.',
        relative_recovery='If x of the four B0-only length stops recover and y,z of the 16 shared clips recover for B0,BF, respectively, new Pass minus Fork hits = 4 - x - y + z. Assumes all natural outcomes stay fixed.')
if __name__=='__main__':print(json.dumps(analyze(),indent=2,allow_nan=False))
