"""Fold-local clinical design, competing hazards, and comparable independent risks."""
import gc
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from calibration import ipcw,evaluate
from cohort_audit import group_splits as folds
from v3_math import SEED

class Design:
    def __init__(self,d,num,cat):
        self.num=list(num);self.cat=list(cat);a=d[self.num].to_numpy(float);self.median=np.array([np.median(c[np.isfinite(c)]) if np.isfinite(c).any() else 0. for c in a.T]);b=np.where(np.isfinite(a),a,self.median);self.mean=b.mean(0);self.sd=b.std(0);self.sd[self.sd<1e-12]=1
        self.categories={k:tuple(sorted(d[k].fillna('').astype(str).value_counts().nlargest(8).index)) for k in cat}
    def transform(self,d):
        a=d[self.num].to_numpy(float);ok=np.isfinite(a);parts=[(np.where(ok,a,self.median)-self.mean)/self.sd,(~ok).astype(float)]
        for k in self.cat:
            v=d[k].fillna('').astype(str).to_numpy();names=self.categories[k];parts.extend((v==s)[:,None] for s in names);parts.append((~np.isin(v,names))[:,None])
        return np.ascontiguousarray(np.column_stack(parts),dtype=float)


def integrate(h):
    h=np.asarray(h,float)
    if h.ndim!=3 or h.shape[2]!=3 or not np.isfinite(h).all() or (h<0).any() or not np.allclose(h.sum(2),1,rtol=0,atol=1e-10):raise ValueError('invalid conditional probability simplex')
    s=np.cumprod(h[:,:,0],axis=1);prev=np.c_[np.ones(len(h)),s[:,:-1]];return np.cumsum(prev*h[:,:,1],axis=1),np.cumsum(prev*h[:,:,2],axis=1),s


def truth(d,h,ref):return ipcw(d.time,d.event,h,ref.time,ref.event)


def _period(x,k,K):return np.c_[x,np.broadcast_to(np.eye(K)[k],(len(x),K))]

class Model:
    def __init__(self,d,num,cat,H,C,kind):
        self.design=Design(d,num,cat);self.H=tuple(H);self.kind=kind;x=self.design.transform(d);t=d.time.to_numpy(float);c=d.event.to_numpy(int)
        if kind=='raw':
            self.models=[]
            for h in H:
                y,w=truth(d,h,d);m=LogisticRegression(C=C,max_iter=500,tol=1e-7);m.fit(x[w>0],y[w>0],sample_weight=w[w>0]);self.models.append(m)
        elif kind=='coupled':
            xx=[];yy=[];ww=[]
            for k,(l,h) in enumerate(zip((0,*H[:-1]),H)):
                take=t>l;rem=t[take]-l;cause=c[take];_,w=ipcw(rem,cause,h-l,rem,cause);use=w>0;xx.append(_period(x[take][use],k,len(H)));yy.append(np.where(rem[use]<=h-l,cause[use],0));ww.append(w[use])
            X=np.vstack(xx);y=np.concatenate(yy);w=np.concatenate(ww);del xx,yy,ww;gc.collect();self.model=LogisticRegression(C=C,max_iter=500,tol=1e-7).fit(X,y,sample_weight=w);del X,y,w
        else:raise ValueError(kind)
        del x;gc.collect()
    def from_x(self,x):
        if self.kind=='raw':return np.column_stack([m.predict_proba(x)[:,1] for m in self.models])
        h=np.zeros((len(x),len(self.H),3))
        for k in range(len(self.H)):h[:,k,self.model.classes_]=self.model.predict_proba(_period(x,k,len(self.H)))
        return integrate(h)[0]
    def predict(self,d):return self.from_x(self.design.transform(d))


def choose(d,num,cat,H,kind,seed):
    loss=np.zeros(2)
    for tr,va in folds(d.pt,3,seed):
        a,b=d.iloc[tr],d.iloc[va];yw=[truth(b,h,a) for h in H]
        for k,C in enumerate((.1,1.)):
            m=Model(a,num,cat,H,C,kind);p=m.predict(b);loss[k]+=sum(np.sum(w*(y-p[:,i])**2) for i,(y,w) in enumerate(yw));del m,p
        del a,b;gc.collect()
    C=(.1,1.)[np.argmin(loss)];return Model(d,num,cat,H,C,kind),C


def metrics(p,y,w):
    z=evaluate(p,y,w);return {k:z[k] for k in ('n','events','auc_ipcw','brier_ipcw','ece_10_fixed_weighted','slope','citl_offset','mean_pred','weighted_observed')}|{'relative_calibration_drift':z['mean_pred']/z['weighted_observed']-1 if z['weighted_observed'] else None}
