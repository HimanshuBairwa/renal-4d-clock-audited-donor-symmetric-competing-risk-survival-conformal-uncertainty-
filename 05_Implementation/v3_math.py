"""Shared math on prediction operators and recipient-block uncertainty. No persistence."""
import math
import numpy as np
from scipy.stats import binomtest

SEED=27181


def fraction(i,j,theta,kappa,t0):
    i,j,theta,kappa,t0=np.broadcast_arrays(*[np.asarray(v,float) for v in (i,j,theta,kappa,t0)])
    if not all(np.isfinite(v).all() for v in (i,j,theta,kappa,t0)) or np.any(j<i) or np.any(i<0) or np.any(t0<=0) or np.any(theta<0) or np.any(kappa<0): raise ValueError('invalid forward clock')
    return -np.expm1(-theta*(j-i)-kappa*np.log1p((j-i)/(i+t0)))


def _check_path(p,a,f):
    p,a=np.asarray(p,float),np.asarray(a,float)
    if p.shape!=a.shape or p.ndim!=1 or not np.isfinite(p+a).all() or np.any(p<0) or np.any(a<0) or not 0<=f<=1 or not np.allclose([p.sum(),a.sum()],1,atol=1e-10,rtol=0): raise ValueError('invalid simplex/segment')
    return p,a


def arc(p,a,f):
    p,a=_check_path(p,a,f);x,u=np.sqrt(p),np.sqrt(a);angle=2*np.arcsin(np.clip(np.linalg.norm(x-u)/2,0,1))
    if angle<1e-14:return p.copy()
    v=(np.sin((1-f)*angle)*x+np.sin(f*angle)*u)/np.sin(angle);q=v*v;return q/q.sum()


def power_path(p,a,f,gamma):
    p,a=_check_path(p,a,f)
    if not np.isfinite(gamma) or gamma<0:raise ValueError('unsupported power coefficient')
    if f==0:return p.copy()
    if f==1:return a.copy()
    if gamma==0:
        if np.any(p==0) or np.any(a==0):raise ValueError('exponential limit requires interior compositions')
        l=(1-f)*np.log(p)+f*np.log(a);q=np.exp(l-l.max())
    else:q=((1-f)*p**gamma+f*a**gamma)**(1/gamma)
    return q/q.sum()


def conformal_radius(scores,alpha):
    s=np.asarray(scores,float)
    if s.ndim!=1 or not len(s) or not np.isfinite(s).all() or (s<0).any() or not 0<alpha<1:raise ValueError('invalid calibration scores')
    k=math.ceil((len(s)+1)*(1-alpha));return float(np.partition(s,k-1)[k-1]) if k<=len(s) else float('inf')


def mean_ci(values,*,seed=SEED,b=10000):
    """Conditional paired/marginal recipient percentile CI. Chunk draws to bound RAM."""
    v=np.asarray(values,float)
    if v.ndim!=1 or not np.isfinite(v).all() or not len(v):raise ValueError('invalid recipient summary')
    if len(v)<2:return {'n':len(v),'mean':None,'ci95':None}
    rng=np.random.default_rng(seed);draw=[];chunk=max(1,min(400,300000//len(v)))
    for j in range(0,b,chunk): draw.extend(v[rng.integers(len(v),size=(min(chunk,b-j),len(v)))].mean(1))
    return {'n':len(v),'mean':v.mean(),'ci95':np.quantile(draw,[.025,.975]).tolist()}


def coverage_stats(covered):
    c=np.asarray(covered,bool)
    if not len(c):return {'people':0,'covered':0,'coverage':None,'exact_ci95':None}
    n=len(c);k=int(c.sum());ci=binomtest(k,n).proportion_ci(.95,method='exact');return {'people':n,'covered':k,'coverage':k/n,'exact_ci95':[ci.low,ci.high]}


def reduction(e,group):
    _,code=np.unique(group,return_inverse=True);return np.bincount(code,weights=e)/np.bincount(code)
