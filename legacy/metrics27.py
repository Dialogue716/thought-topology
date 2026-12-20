"""Frozen 16-source study. Offline evaluation only. All effects are probability differences."""
from functools import lru_cache
import random
import math

N = 16
SEED = 2701
REPS = 10000
IDS = range(N)


def need(ok, msg):
    if not ok:
        raise ValueError('metrics27: ' + msg)


def mean(v):
    return math.fsum(v) / N


@lru_cache(maxsize=1)
def _draws():
    rng = random.Random(SEED)
    return tuple(tuple(rng.randrange(N) for _ in IDS) for _ in range(REPS))


def _quantile(a, p):
    q = (len(a)-1) * p
    lo = int(q)
    return a[lo] + (q-lo) * (a[math.ceil(q)]-a[lo])


@lru_cache(maxsize=96)
def _interval(vector):
    if min(vector) == max(vector):
        return (vector[0], vector[0])
    a = sorted(math.fsum(vector[j] for j in draw)/N for draw in _draws())
    return (_quantile(a, .025), _quantile(a, .975))


def _contrast(vector):
    return dict(mean=mean(vector), ci95=list(_interval(tuple(vector))), by_source=vector)


def _prob(z):
    q = math.exp(-abs(z))
    return 1/(1+q) if z >= 0 else q/(1+q)


def sensitivity(controls):
    need(isinstance(controls, (list, tuple)) and len(controls)==N,'controls')
    bits, diffs = [], []
    for c in controls:
        need(isinstance(c, dict) and isinstance(c.get('semantic_log_odds'),dict),'log odds')
        h = c['semantic_log_odds']
        for k in ('d1_first','d0_first','d1_last','d0_last'):
            need(type(h.get(k)) in (float,int) and math.isfinite(h[k]),'nonfinite or missing log odds')
        pairs = [(h['d1_'+pos], h['d0_'+pos]) for pos in ('first','last')]
        bits.append(int(all(a > 0 > b for a,b in pairs)))
        diffs.append(math.fsum(_prob(a)-_prob(b) for a,b in pairs)/2)
    return dict(R_i=bits, count=sum(bits), n=N, rate=mean(bits), threshold=13,
                at_least_13=sum(bits)>=13, scope='finite_roster_only_no_population_claim',
                tie_counts_as_failure=True, probability_change=mean(diffs), change_i=diffs)


def _same_count(train, test, p):
    # K ~ sum Bernoulli(p_i). Conditional on the same K, rank training-fold d;
    # a tied boundary gets uniform sampling. Average over K, no independent
    # second count. The unconditional policy score equals sum(p_i * d_i) / N.
    mass = [1.]
    for v in p:
        mass = [a*(1-v)+b*v for a,b in zip(mass+[0.], [0.]+mass)]
    slopes = []
    for sign in (1,0,-1):
        g = [b for a,b in zip(train,test) if a==sign]
        if g:
            slopes.extend([sum(g)/len(g)]*len(g))
    return (math.fsum(v*math.fsum(slopes[:k]) for k,v in enumerate(mass)) -
            math.fsum(x*y for x,y in zip(p,test)))/N


def score(rows, policies, controls):
    need(isinstance(rows,(list,tuple)) and len(rows) in (N,2*N),'row count')
    folds = len(rows)//N
    source = {}
    for j,r in enumerate(rows):
        need(isinstance(r,dict) and r.keys() >= {'i','fold','source','a','b','f','x','y'},'fields')
        i,f = divmod(j,folds)
        need(type(r['i']) is int and type(r['fold']) is int and (r['i'],r['fold'])==(i,f),'order')
        s = r['source']
        need(type(s) is str and s and s.strip()==s and source.setdefault(i,s)==s,'source')
        need(all(type(r[k]) is int and r[k] in (0,1) for k in ('a','b','f','x','y')),'bits')
        need(r['x']==r['a']*r['b'] and r['y']==r['a']*r['f'],'joint labels')
    need(len(set(source.values()))==N,'distinct sources')
    need(isinstance(policies,dict) and policies.keys() >= {'fork','continuation','paired_mean','legacy'},'policies')
    for name,p in policies.items():
        need(type(name) is str and isinstance(p,(list,tuple)) and len(p)==N and
             all(type(v) in (float,int) and 0<=v<=1 for v in p),'policy')
    need(all(x==1 for x in policies['fork']) and all(x==0 for x in policies['continuation']),'constants')
    x = [sum(r['x'] for r in rows[i*folds:(i+1)*folds])/folds for i in IDS]
    y = [sum(r['y'] for r in rows[i*folds:(i+1)*folds])/folds for i in IDS]
    d = [a-b for a,b in zip(x,y)]
    delta = [r['x']-r['y'] for r in rows]
    df = [delta[f::folds] for f in range(folds)]
    rates = {k:mean(p) for k,p in policies.items()}
    def diff(k,j):
        return [(a-b)*t for a,b,t in zip(policies[k],policies[j],d)]
    contrasts = {k+'_minus_'+j:_contrast(diff(k,j)) for k,j in
                 [('paired_mean','legacy'),('paired_mean','fork'),
                  ('paired_mean','continuation'),('fork','continuation')]}
    result = {}
    for k,p in policies.items():
        gain = mean(diff(k,'legacy'))
        shift = (rates[k]-rates['legacy'])*mean(d)
        joint = mean(y)+mean(q*t for q,t in zip(p,d))
        z = dict(joint=joint, fork_rate=rates[k], vs_legacy=gain, vs_fork=mean(diff(k,'fork')),
                 vs_continuation=mean(diff(k,'continuation')), vs_best_constant=joint-max(mean(x),mean(y)),
                 vs_same_rate=mean((q-rates[k])*t for q,t in zip(p,d)),
                 rate_term=shift, allocation=gain-shift,
                 abs_vs_legacy_bound=mean(abs(q-v) for q,v in zip(p,policies['legacy'])))
        if folds==2:
            ref = [mean((int(a>0)-q)*b for a,b,q in zip(df[f],df[1-f],p)) for f in (0,1)]
            same = [_same_count(df[f],df[1-f],p) for f in (0,1)]
            z.update(reference_minus_policy=sum(ref)/2, reference_by_select_fold=ref,
                     same_count_crossfit_gain=sum(same)/2, same_count_by_select_fold=same)
        result[k]=z
    rep = None
    if folds==2:
        grid = [[sum((x0,x1)==(a,b) for x0,x1 in zip(*df)) for b in (-1,0,1)] for a in (-1,0,1)]
        rep=dict(sign_grid_minus_zero_plus=grid,both_zero=grid[1][1],
                 repeated_positive=grid[2][2],repeated_negative=grid[0][0],
                 reversed=grid[0][2]+grid[2][0],one_nonzero=sum(abs(v)==.5 for v in d),
                 reference_tie='continue', same_count='same K, independent Bernoulli policy, uniform boundary ties')
    return dict(n_sources=N, n_folds=folds, n_rows=len(rows), sources=[source[i] for i in IDS],
                joint=dict(fork=mean(x),continuation=mean(y),delta=mean(d),
                           positive=delta.count(1),negative=delta.count(-1),ties=delta.count(0),
                           both=sum(r['x']*r['y'] for r in rows),
                           neither=sum(1-max(r['x'],r['y']) for r in rows),
                           blocked_B_changes=sum(not r['a'] and r['b']!=r['f'] for r in rows),
                           by_source=d,by_fold=df,
                           hindsight_extra=(mean(map(abs,d))-abs(mean(d)))/2),
                sensitivity=sensitivity(controls),policies=result,replication=rep,
                bootstrap=dict(seed=SEED,draws=REPS,unit='source_with_all_folds',method='linear_percentile',
                               scope='descriptive_cluster_resampling_conditioned_on_frozen_policies'),
                contrasts=contrasts)
