"""Post hoc analytic checks. CPU only. No fitting and no API access.
Exact rational inequalities use the released feature and log-odds floats as
fixed constants. They concern the real-arithmetic optimizer specification.
This is not a bit-level proof of Python/libm or accelerator arithmetic.
"""
from pathlib import Path
from fractions import Fraction as Q
from math import isqrt,exp,log,tanh,fsum
import sys,hashlib,json
sys.path.insert(0,str(Path(__file__).resolve().parent))
import head
from dataset import read,paired_rows,SEEDS

def require(ok,msg):
    if not ok:raise ValueError(msg)
def dot(u,v):
    return sum(a*b for a,b in zip(u,v,strict=True))
def sqrt_upper(x):
    require(x>=0,'negative radicand')
    a=10**12
    return Q(isqrt(x.numerator*a*a//x.denominator)+1,a)
def negexp(x):
    """Enclose exp(-x) by inverting the positive Taylor polynomial and
    a geometric bound on the sum starting with the first omitted term."""
    require(0<x<8,'Taylor range')
    v=s=Q(1)
    for k in range(1,31):
        v=v*x/k
        s+=v
    tail=v*x/31/(1-x/32)
    return 1/(s+tail),1/s
def slope(x):
    lo,hi=negexp(x)
    # t/(1+t)^2 increases on 0<t<1.
    return lo/(1+lo)**2,hi/(1+hi)**2
def scale(k,iv):
    return min(k*iv[0],k*iv[1]),max(k*iv[0],k*iv[1])
def add(intervals):
    l=u=Q(0)
    for a,b in intervals:l+=a;u+=b
    return l,u
def features(t):
    return tuple(map(Q,head.features(t['A'],t['B'])))
def sig(z):
    return 1/(1+exp(-z))

def data():
    require(hashlib.sha256(Path(head.__file__).read_bytes()).hexdigest()=='c8da79b872ff3f72fe34fdd6e91dfefc719043556323f1f6901a7fd1f0d119fe','learner source')
    inputs=[]
    for v,check in [(25,'061a1bd4e244d57bebddbe3800d58df9b1d61d4595bb7d9dfbb0c6c312db6873'),
                    (27,'6a5c4376faa2d7dc4c22ea1542b2d7f8115c703368c64bb0e5a78d0d0e536861')]:
        h=Path(__file__).resolve().parent.parent/'data'/('ac%d.json'%v)
        require(hashlib.sha256(h.read_bytes()).hexdigest()==check,'unexpected table')
        inputs.append(read(v))
    return inputs

def run():
    (train,ctr,tr),(test,cte,te)=data()
    active=[]
    for r in paired_rows(train,tr,True):
        j=r['i'];d=r['x']-r['y']
        if not d:continue
        vec=features(train['tasks'][j]);z=Q(ctr[j]['legacy']['z'])
        active.append((j,d,z,vec))
    require([(i,d) for i,d,_,_ in active]==[(4,-1),(10,1),(13,-1)],'paired supervision')
    R=Q(1,5);eta=Q(4,5);lam=Q(1,25);a=1-lam*eta
    require((head.LEARNING_RATE,head.SHRINK,head.STEPS)==(.8,.04,96),'parameters')
    # G = data gradient only. Bound ||G(0)|| and Lip(G) uniformly.
    g0=[add(scale(Q(d,16)*v[k],slope(z)) for i,d,z,v in active) for k in range(6)]
    n0=sqrt_upper(sum(max(abs(l),abs(h))**2 for l,h in g0))
    lip=Q(0);box=[]
    for i,d,z,v in active:
        xx=dot(v,v);w=R*sqrt_upper(xx)
        require(z>w,'positive logit on ball')
        lip+=xx*negexp(z-w)[1]/16
        box.append((d,v,(slope(z+w)[0],slope(z-w)[1])))
    require(lip<Q(15,1000) and n0<Q(44,10000),'data derivative bounds')
    contraction=a+eta*lip
    radius_next=contraction*R+eta*n0
    require(6*Q(1,100)**2<R**2 and radius_next<R and contraction<1,'invariance')
    # Each projected data term has a fixed interval; no iterate is evaluated.
    rows=paired_rows(test,te)
    details=[];all_mov=[];use_mov=[];zero=[];actual=[];directions=[]
    for j,t in enumerate(test['tasks']):
        m=Q(sum(r['x']-r['y'] for r in rows if r['i']==j),2)
        u=features(t)
        bounds=add(scale(d*dot(v,u)/16,iv) for d,v,iv in box)
        H=sum(map(abs,u))/100
        rho=a**96
        k96=(bounds[0]*(1-rho)/lam-H*rho,bounds[1]*(1-rho)/lam+H*rho)
        future=(min(k96[0],bounds[0]/lam), max(k96[1],bounds[1]/lam))
        z=cte[j]['legacy']['z'];q=sig(z)
        for seed in SEEDS:
            p=test['predictions']['paired_'+str(seed)][j]
            h=log(p/(1-p))-z
            require(float(future[0])-1e-8<=h<=float(future[1])+1e-8,'reference residual')
            all_mov.append(tanh(abs(h)/4));use_mov.append(tanh(abs(h)/4)*abs(float(m)))
            zero.append((sig(h)-.5)*float(m));actual.append((p-q)*float(m))
            if m:directions.append(h*m<0)
        if not m:continue
        require(scale(m,future)[1]<0,'unproven sign')
        details.append(dict(id=j,source=t['source'],margin=float(m),
            projected_gradient_interval=list(map(float,bounds)),
            residual_interval_k_ge_96=list(map(float,future))))
    require(len(directions)==15 and all(directions),'saved signs')
    pp=lambda v:100*fsum(v)/len(v)
    return dict(scope='Post hoc. Same AC25 paired problem, step size, L2, feature map and AC27R outcomes. Real arithmetic with recorded feature floats and offsets.',
        effective_training_rows=[i for i,*_ in active],total_training_rows=16,
        anchored_zero_residual_intercept=list(map(float,g0[0])),
        unanchored_zero_residual_intercept=sum(d for i,d,z,v in active)/64,
        radius=float(R),gradient_norm_at_origin_upper=float(n0),
        data_gradient_Lipschitz_upper=float(lip),update_Lipschitz_upper=float(contraction),
        image_radius_upper=float(radius_next),contributing_sources=details,
        all_legal_initializations_all_steps_ge_96_adverse_on_five=True,
        frozen_residual_diagnostics=dict(saved_residual_adverse=15,distinct_families_with_margin=5,
            observed_gain_pp=pp(actual),zero_common_anchor_gain_pp=pp(zero),
            any_common_anchor_abs_bound_pp=pp(all_mov),
            any_common_anchor_abs_bound_given_outcomes_pp=pp(use_mov)))
if __name__=='__main__':print(json.dumps(run(),indent=2,allow_nan=False))
