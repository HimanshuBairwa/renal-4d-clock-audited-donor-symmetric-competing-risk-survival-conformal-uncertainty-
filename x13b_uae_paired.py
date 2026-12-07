"""Paired person-bootstrap of the UAE 60-month IPCW-Brier difference v7-vs-v6ridge."""
import json, sys
sys.path.insert(0, r"C:/Users/kamle/OneDrive/Desktop/BTP PROJECT/05_Implementation")
import numpy as np
from v5_frontier.sources import load_uae
from v6_pan_optn.contracts import assign_folds, fold_split
from v6_pan_optn.experiments import _risk_fold, Scale, horizon_metrics
import sklearn.metrics as M

ROOT=r"C:/Users/kamle/OneDrive/Desktop/BTP PROJECT"
legacy=json.load(open(ROOT + "/06_Experiments/Unified/v6_a100/protocol.json"))
data=load_uae(); x,t,d=data.x,data.time,data.cause
g=np.unique(data.groups,return_inverse=True)[1]
f=assign_folds(g,np.zeros(len(g)),legacy['seed'],legacy['folds'])
k=legacy['uae_knots']
pred7=np.array(json.load(open(r"C:/Users/kamle/btp_phase1_sandbox/sims/x13_uae_rows.json"))['pred7'])
yv=np.array(json.load(open(r"C:/Users/kamle/btp_phase1_sandbox/sims/x13_uae_rows.json"))['yv'])
wv=np.array(json.load(open(r"C:/Users/kamle/btp_phase1_sandbox/sims/x13_uae_rows.json"))['wv'])
pr=np.full(len(g),np.nan); pb=np.full(len(g),np.nan)
for fold in range(legacy['folds']):
    proper,cal,test=fold_split(f,fold,legacy['folds'])
    base=_risk_fold({'x':x,'group':g,'fold':f,'time':t,'cause':d,'binary':np.empty((len(g),0)),
                     'lab':np.empty((len(g),0)),'pair':np.full(len(g),-1)},
                    proper,test,x,Scale.fit(x[proper]),f,t,d,[24,60],legacy,None,k)
    b=base[60]
    # b rows aligned to observed-cause rows of 'test'
    obs=test[d[test]>=0]
    pr[obs]=b[:,2]; pb[obs]=b[:,3]
keep=(yv>=0)&(wv>0)
def ipcw(y,p,w): return float(w@((y-p)**2)/len(y))
d7=d_ridge=None
rows=keep.nonzero()[0]
def metric(idx,p): 
    yy,pp,ww=yv[idx],p[idx],wv[idx]
    # replicate horizon_metrics ipcw_brier denominator convention: weight@delta/len(y) with y=full-length subset here
    return float(ww@((yy-pp)**2)/len(yy))
print('v7',metric(rows,pred7),'ridge',metric(rows,pr),'boost',metric(rows,pb))
groups=[np.flatnonzero((yv>=0)&(wv>0)&(g==i)) for i in np.unique(g)]
groups=[q for q in groups if len(q)]
rng=np.random.default_rng(1729+240)
dv7r,dv7b=[],[]
for _ in range(3999):
    draw=rng.integers(len(groups),size=len(groups)); idx=np.concatenate([groups[i] for i in draw])
    keep_local=(yv[idx]>=0)&(wv[idx]>0); idx=idx[keep_local]
    if len(np.unique(yv[idx]))<2: continue
    dv7r.append(metric(np.arange(len(idx)),pred7[idx])-metric(np.arange(len(idx)),pr[idx]))
    dv7b.append(metric(np.arange(len(idx)),pred7[idx])-metric(np.arange(len(idx)),pb[idx]))
q=lambda a: (float(np.quantile(a,.025)),float(np.quantile(a,.975)))
print('delta ipcw_brier v7-ridge CI',q(dv7r),'mean',float(np.mean(dv7r)))
print('delta ipcw_brier v7-boost CI',q(dv7b),'mean',float(np.mean(dv7b)))
# AUC paired
idx0=np.flatnonzero(keep); y0=yv[idx0]
print('auc v7',M.roc_auc_score(y0,pred7[idx0]),'ridge',M.roc_auc_score(y0,pr[idx0]))
json.dump(dict(delta_ridge_ci=q(dv7r),delta_boost_ci=q(dv7b)),open(r"C:/Users/kamle/btp_phase1_sandbox/sims/x13b_uae_paired.json","w"))
