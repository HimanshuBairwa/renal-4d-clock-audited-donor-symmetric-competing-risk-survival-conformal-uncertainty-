"""Paired fixed-prediction patient bootstrap. No recipient-level values are exported."""
import gc
import numpy as np
from v3_math import SEED


class Score:
    def __init__(self,p,y,w):
        self.p,self.y,self.w=map(lambda a:np.asarray(a,float),(p,y,w))
        if not(self.y.shape==self.p.shape==self.w.shape and self.p.ndim==1 and np.isfinite(self.p+self.y+self.w).all() and ((0<=self.p)&(self.p<=1)).all() and np.isin(self.y,[0,1]).all() and (self.w>=0).all()):raise ValueError('invalid score inputs')
        self.rank=np.unique(self.p,return_inverse=True)[1];self.bin=np.minimum((10*self.p).astype(int),9)
    def calc(self,m):
        p,y,w=self.p,self.y,self.w*m
        pos=np.bincount(self.rank,weights=w*y);neg=np.bincount(self.rank,weights=w*(1-y));den=pos.sum()*neg.sum()
        auc=np.dot(pos,np.cumsum(neg)-.5*neg)/den if den else np.nan
        obs=np.dot(w,y)/w.sum();pred=np.dot(m,p)/m.sum()
        return dict(auc=auc,brier=np.dot(w,(p-y)**2)/m.sum(),ece=np.abs(np.bincount(self.bin,weights=w*(p-y),minlength=10)).sum()/w.sum(),predicted=pred,observed=obs,drift=pred-obs,relative_drift=pred/obs-1 if obs else np.nan)


def scored(p,y,w,m):return Score(p,y,w).calc(np.asarray(m,float))


def comparison(pred,y,w,groups,ref,B,stratify):
    names=list(pred);y=np.asarray(y);ids,code=np.unique(groups,return_inverse=True);n=len(ids);ones=np.ones(len(y));models=[Score(pred[k],y,w) for k in names];theta=[m.calc(ones) for m in models];keys=list(theta[0]);v=np.array([[t[k] for k in keys] for t in theta]);rep=np.empty((B,*v.shape));rng=np.random.default_rng(SEED)
    if stratify:
        if n!=len(y):raise ValueError('class stratification needs one row per patient')
        strata=[code[y==k] for k in [0,1]]
    else:strata=[np.arange(n)]
    for b in range(B):
        count=np.zeros(n,int)
        for ii in strata:count+=np.bincount(ii[rng.integers(len(ii),size=len(ii))],minlength=n)
        m=count[code];rep[b]=[[z[k] for k in keys] for z in (model.calc(m) for model in models)]
    def pack(point,draw):
        a=draw[np.isfinite(draw)];return {'estimate':float(point) if np.isfinite(point) else None,'ci95':np.quantile(a,[.025,.975]).tolist() if len(a) else None,'defined_draws':len(a)}
    j=names.index(ref);out={name:{k:pack(v[i,c],rep[:,i,c]) for c,k in enumerate(keys)} for i,name in enumerate(names)};diff={name:{k:pack(v[i,c]-v[j,c],rep[:,i,c]-rep[:,j,c]) for c,k in enumerate(keys)} for i,name in enumerate(names) if i!=j};del rep,models;gc.collect()
    return {'people':n,'rows':len(y),'known':int(np.sum(np.asarray(w)>0)),'events':int(np.sum((y==1)&(np.asarray(w)>0))),'models':out,'reference':ref,'paired_difference':diff,'draws':B}
