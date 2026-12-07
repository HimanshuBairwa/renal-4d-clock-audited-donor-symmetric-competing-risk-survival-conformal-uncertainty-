"""Censor-aware fixed-horizon scoring and development-only calibration."""
import numpy as np
from scipy.special import logit,expit
from scipy.optimize import brentq
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score,average_precision_score


def ipcw(time,cause,horizon,ref_time,ref_cause):
    t,c=np.asarray(time,float),np.asarray(cause,int);rt,rc=np.asarray(ref_time,float),np.asarray(ref_cause,int)
    if np.any(t<=0) or np.any(rt<=0) or not np.isin(c,[0,1,2]).all() or not np.isin(rc,[0,1,2]).all() or horizon<=0:raise ValueError('invalid outcome/time')
    v,inv,ct=np.unique(rt,return_inverse=True,return_counts=True); cens=np.bincount(inv,weights=rc==0,minlength=len(v));risk=np.cumsum(ct[::-1])[::-1];after=np.r_[1.,np.cumprod(1-cens/risk)]
    # Administrative censoring exactly at horizon establishes known horizon status: use G(h-).
    when=np.minimum(t,horizon);g=after[np.searchsorted(v,when,side='left')];known=(t>=horizon)|(c!=0)
    if np.any(g[known]<=0):raise ValueError('censor survival unsupported at requested horizon')
    w=np.zeros(len(t));w[known]=1/g[known];return ((c==1)&(t<=horizon)).astype(int),w


def lgt(p):return logit(np.clip(np.asarray(p,float),1e-7,1-1e-7))


def fit_calibrator(p,y,w,method):
    p,y,w=map(np.asarray,(p,y,w));m=w>0
    if len(np.unique(y[m]))<2:raise ValueError('insufficient calibration classes')
    if method=='platt':
        model=LogisticRegression(C=1e6,solver='lbfgs',tol=1e-10,max_iter=400).fit(lgt(p[m])[:,None],y[m],sample_weight=w[m]);return lambda v:model.predict_proba(lgt(v)[:,None])[:,1]
    if method=='isotonic':
        model=IsotonicRegression(out_of_bounds='clip',y_min=0,y_max=1).fit(p[m],y[m],sample_weight=w[m]);return model.predict
    if method=='raw':return lambda v:np.asarray(v,float)
    raise ValueError(method)


def evaluate(p,y,w):
    p,y,w=map(np.asarray,(p,y,w));m=w>0;x=lgt(p[m]);v=p[m];z=y[m];wt=w[m];bins=np.minimum((v*10).astype(int),9);ece=0.;table=[]
    for b in np.unique(bins):
        k=bins==b;pred=np.average(v[k],weights=wt[k]);obs=np.average(z[k],weights=wt[k]);ece+=wt[k].sum()*abs(pred-obs)
        if k.sum()>=11:table.append([int(b),int(k.sum()),float(pred),float(obs)])
    model=LogisticRegression(C=1e6,tol=1e-10,max_iter=400).fit(x[:,None],z,sample_weight=wt);citl=brentq(lambda a:np.dot(wt,expit(a+x)-z),-45,45)
    return {'n':len(p),'n_known':int(m.sum()),'events':int(z.sum()),'brier_ipcw':float(np.dot(w,(p-y)**2)/len(p)),'ece_10_fixed_weighted':float(ece/wt.sum()),'slope':float(model.coef_[0,0]),'joint_intercept':float(model.intercept_[0]),'citl_offset':citl,'mean_pred':float(p.mean()),'weighted_observed':float(np.average(z,weights=wt)),'auc_ipcw':float(roc_auc_score(z,v,sample_weight=wt)),'ap_ipcw':float(average_precision_score(z,v,sample_weight=wt)),'reliability_bins':table}
