"""Competing piecewise-exponential cause-specific hazards. Rates per person-year."""
import numpy as np
from sklearn.linear_model import PoissonRegressor
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler


def integrate_rates(failure,death,widths):
    a,b,w=np.asarray(failure,float),np.asarray(death,float),np.asarray(widths,float)
    if a.ndim!=2 or a.shape!=b.shape or a.shape[1]!=len(w) or not np.isfinite(a+b).all() or not np.isfinite(w).all() or np.any(w<=0) or np.any(a<0) or np.any(b<0):raise ValueError('invalid rate or interval')
    total=a+b;mass=-np.expm1(-total*w);prev=np.exp(-np.cumsum(np.c_[np.zeros(len(a)),(total*w)[:,:-1]],axis=1));f=(prev*mass*np.divide(a,total,out=np.zeros_like(a),where=total>0)).sum(1);d=(prev*mass*np.divide(b,total,out=np.zeros_like(b),where=total>0)).sum(1);out=np.c_[f,d,np.exp(-(total*w).sum(1))];assert np.allclose(out.sum(1),1,atol=1e-9);return out


def expand_exposure(time,cause,cuts):
    t,c,b=np.asarray(time,float),np.asarray(cause,int),np.asarray(cuts,float);start=np.r_[0.,b[:-1]]
    if len(t)!=len(c) or not np.isfinite(t).all() or np.any(t<=0) or np.any(np.diff(np.r_[0,b])<=0) or not np.isin(c,[0,1,2]).all():raise ValueError('invalid follow-up')
    e=np.maximum(0,np.minimum(t[:,None],b)-start);i,k=np.where(e>0);event=np.where(t[i]<=b[k],c[i],0);return i,k,e[i,k]/365.,event


class HazardModel:
    def __init__(self,cuts=(90,180,270,365),penalty=.003):self.cuts=np.array(cuts,float);self.penalty=penalty
    def _transform(self,x,fit):
        a=np.asarray(x,float)
        if fit:
            self.imp=SimpleImputer(strategy='median',add_indicator=True,keep_empty_features=True);z=self.imp.fit_transform(a);self.lo,self.hi=np.quantile(z,[.005,.995],axis=0);self.sc=StandardScaler().fit(np.clip(z,self.lo,self.hi))
        else:z=self.imp.transform(a)
        return np.clip(self.sc.transform(np.clip(z,self.lo,self.hi)),-8,8)
    def fit(self,x,t,c):
        z=self._transform(x,True);i,k,e,y=expand_exposure(t,c,self.cuts);a=np.c_[z[i],np.eye(len(self.cuts))[k,1:]];self.models=[]
        for typ in [1,2]:
            if not np.any(y==typ):raise ValueError('no training events for requested cause')
            self.models.append(PoissonRegressor(alpha=self.penalty,max_iter=350,tol=1e-8).fit(a,(y==typ)/e,sample_weight=e))
        return self
    def predict(self,x):
        z=self._transform(x,False);base=np.eye(len(self.cuts))[:,1:];rates=[]
        for mdl in self.models:
            eta=mdl.intercept_+z@mdl.coef_[:z.shape[1]];rates.append(np.exp(eta[:,None]+(base@mdl.coef_[z.shape[1]:])[None,:]))
        return integrate_rates(*rates,np.diff(np.r_[0,self.cuts])/365.)
