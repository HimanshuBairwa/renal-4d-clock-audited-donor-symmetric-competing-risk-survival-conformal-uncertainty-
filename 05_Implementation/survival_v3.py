"""Couple interval hazards structurally; compare against *the same* raw and projected binary fits."""
import numpy as np
from public_benchmarks import fit_horizon,exact_shap
from public_sources import uae_data
from calibration import ipcw,fit_calibrator,evaluate
from cohort_audit import group_splits
from v3_math import SEED,mean_ci

HORIZONS=(24,48,60)
COLS=['AgeBaseline','Gender','HistoryDiabetes','eGFRBaseline','sBPBaseline','BMIBaseline']


def cumulative_risk(h):
    h=np.asarray(h,float)
    if h.ndim!=2 or not np.isfinite(h).all() or np.any(h<0) or np.any(h>1):raise ValueError('invalid discrete hazards')
    return 1-np.cumprod(1-h,axis=1)


def design(x,k):return np.c_[x,np.broadcast_to(np.eye(len(HORIZONS))[k],(len(x),len(HORIZONS)))]


def period_data(x,t,c):
    """IPCW conditional on being at risk at the left endpoint. Retain censored rows with zero weight."""
    x,t,c=np.asarray(x,float),np.asarray(t,float),np.asarray(c,int);xx=[];yy=[];ww=[]
    for k,(l,r) in enumerate(zip((0,*HORIZONS[:-1]),HORIZONS)):
        ix=t>l;rem=t[ix]-l
        if not ix.any():raise ValueError('no training risk set')
        y,w=ipcw(rem,c[ix],r-l,rem,c[ix]);xx.append(design(x[ix],k));yy.append(y);ww.append(w)
    return np.vstack(xx),np.concatenate(yy),np.concatenate(ww)


def run():
    from pathlib import Path
    import json
    d,digest=uae_data();ok=d.TimeToEventMonths.astype(float)>0;x=d.loc[ok,COLS].to_numpy(float);t=d.loc[ok,'TimeToEventMonths'].to_numpy(float);c=d.loc[ok,'EventCKD35'].to_numpy(int);who=d.loc[ok,'StudyID'].to_numpy();n=len(t)
    if len(np.unique(who))!=n or not np.isin(c,[0,1]).all():raise ValueError('unexpected units/causes')
    ref=json.loads((Path(__file__).resolve().parents[1]/'06_Experiments/Unified/results/uae.json').read_bytes())['results'];out={}
    for kind in ('ElasticNet','HistGB'):
        preds=np.full((n,3,3),np.nan);phi=np.full((n,len(COLS),3,3),np.nan);weights=np.zeros((n,3));yy=np.zeros((n,3),int);err=0.;calrisk=[]
        for fold,(tr,te) in enumerate(group_splits(who,5,SEED)):
            inner=list(group_splits(who[tr],3,SEED+fold+1));bg=np.random.default_rng(SEED+fold).choice(tr,12,replace=False);ind=[];cals=[]
            for j,h in enumerate(HORIZONS):
                oof=np.full(len(tr),np.nan);yt=np.zeros(len(tr),int);ww=np.zeros(len(tr))
                for a,b in inner:
                    A,B=tr[a],tr[b];y0,w0=ipcw(t[A],c[A],h,t[A],c[A]);mod=fit_horizon(x[A],y0,w0,kind,SEED+fold);oof[b]=mod.predict_proba(x[B])[:,1];yt[b],ww[b]=ipcw(t[B],c[B],h,t[A],c[A])
                cals.append(fit_calibrator(oof,yt,ww,'platt'));y0,w0=ipcw(t[tr],c[tr],h,t[tr],c[tr]);ind.append(fit_horizon(x[tr],y0,w0,kind,SEED+fold));yy[te,j],weights[te,j]=ipcw(t[te],c[te],h,t[tr],c[tr])
            xx,labels,w=period_data(x[tr],t[tr],c[tr]);hm=fit_horizon(xx,labels,w,kind,SEED+fold)
            def risk(a):
                raw=np.column_stack([cal(m.predict_proba(a)[:,1]) for cal,m in zip(cals,ind)]);haz=np.column_stack([hm.predict_proba(design(a,k))[:,1] for k in range(3)])
                return np.c_[raw,np.maximum.accumulate(raw,axis=1),cumulative_risk(haz)]
            pp=risk(x[te]);preds[te]=pp.reshape(-1,3,3)
            # Exact finite-background Shapley for final SURVIVAL S=1-F. Signs for F are reversed.
            vals,base=exact_shap(lambda a:1-risk(a),x[te],x[bg]);phi[te]=vals.reshape(-1,len(COLS),3,3);err=max(err,abs(base+vals.sum(1)-(1-pp)).max())
        if not np.isfinite(phi).all() or not np.isfinite(preds).all():raise ValueError('incomplete held-out outputs')
        crossings=(np.diff(preds,axis=2)<0).any(2).sum(0);assert crossings[1]==0 and crossings[2]==0
        if crossings[0]!=ref['monotonic_projection_needed_person_count'][kind]:raise ArithmeticError('uncoupled comparator crossing count changed')
        by_h={}
        for j,h in enumerate(HORIZONS):
            p=preds[:,:,j];v=phi[:,:,:,j];y=yy[:,j];w=weights[:,j];scores={name:evaluate(p[:,k],y,w) for k,name in enumerate(('raw','cummax','coupled'))};old=ref['horizons'][str(h)]['models'][kind]
            for field in ('brier_ipcw','auc_ipcw'):np.testing.assert_allclose(scores['cummax'][field],old[field],atol=1e-9,rtol=0)
            scores.update(coupled_minus_projected_Brier=mean_ci(w*((p[:,2]-y)**2-(p[:,1]-y)**2)),projected_minus_raw_Brier=mean_ci(w*((p[:,1]-y)**2-(p[:,0]-y)**2)),
                          projection_probability_increase=mean_ci(p[:,1]-p[:,0]),projection_survival_SHAP_L1=mean_ci(abs(v[:,:,1]-v[:,:,0]).sum(1)),coupled_vs_projected_survival_SHAP_L1=mean_ci(abs(v[:,:,2]-v[:,:,1]).sum(1)),
                          mean_abs_survival_shapley={name:dict(zip(COLS,abs(v[:,:,k]).mean(0))) for k,name in enumerate(('raw','cummax','coupled'))},mean_signed_coupled_risk_shapley=dict(zip(COLS,-v[:,:,2].mean(0))))
            by_h[str(h)]=scores
        out[kind]={'crossings':dict(zip(('raw','cummax','coupled'),map(int,crossings))),'horizons':by_h,'max_survival_efficiency_error':err}
    return {'people':n,'input_people':len(d),'sha256':digest,'models':out,'horizons_months':HORIZONS,'seed':SEED,'estimand':'Native CKD progression, not graft failure. Three interval indicators plus the six original baseline features; shared conditional hazard model with training-risk-set IPCW for censoring and no post-hoc projection or horizon calibration. Baseline comparison refit with identical five patient folds, three inner calibration folds, 12-person development backgrounds. Raw versus cummax isolates projection alone; coupled versus cummax changes the fit. Paired Brier and SHAP differences use 10000 recipient bootstraps conditional on OOF predictions.'}
