"""Order statistics for censor/shift-weighted empirical distributions, including a test atom."""
import numpy as np
from v3_math import mean_ci,coverage_stats,SEED

class WeightedRank:
    def __init__(self,scores,weights):
        s,w=np.asarray(scores,float),np.asarray(weights,float)
        if s.ndim!=1 or s.shape!=w.shape or not np.isfinite(s+w).all() or (w<0).any():raise ValueError('invalid weighted scores')
        ok=w>0;s,w=s[ok],w[ok];order=np.argsort(s,kind='stable');self.s=s[order];self.w=np.cumsum(w[order]);self.total=float(self.w[-1]) if len(w) else 0.
    def get(self,alpha,test_weight):
        t=np.asarray(test_weight,float)
        if not 0<alpha<1 or np.isnan(t).any() or (t<0).any():raise ValueError('invalid test atom')
        ix=np.searchsorted(self.w,(1-alpha)*(self.total+t),side='left');return np.r_[self.s,np.inf][ix]

class CensorKM:
    def __init__(self,t,c):
        self.v,i,n=np.unique(t,return_inverse=True,return_counts=True);risk=np.cumsum(n[::-1])[::-1];self.g=np.r_[1.,np.cumprod(1-np.bincount(i,weights=np.asarray(c)==0,minlength=len(n))/risk)];self.last=self.v[-1]
    def left(self,t):return self.g[np.searchsorted(self.v,t,side='left')]


def binary_scores(p,y,known):return np.where(known,np.where(y==1,1-p,p),np.maximum(p,1-p))


def set_evaluation(p,rad,y,known):
    zero=p<=rad;one=1-p<=rad;empty=~(one|zero);zero|=empty&(p<=.5);one|=empty&(p>.5);hit=np.where(y==1,one,zero);lo=np.where(known,hit,one&zero);hi=np.where(known,hit,one|zero)
    return {'people':len(p),'coverage_lower':coverage_stats(lo),'coverage_upper':coverage_stats(hi),'mean_set_size':mean_ci(one.astype(float)+zero,b=2000),'empty_before_enlargement':int(empty.sum()),'singleton_fraction':float((one^zero).mean())}
