"""Supplementary analyses: rare events, cause ties, finite-domain aliasing and calibration."""
import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from cohort_audit import load,join_typing,group_splits
from landmark_builder import build,CLOCK,PHYS,HLA
from calibration import ipcw,fit_calibrator,evaluate
from competing_risk_cif import HazardModel


def aj(t,c,h):
    t,c=np.asarray(t,float),np.asarray(c,int);v,inv,n=np.unique(t,return_inverse=True,return_counts=True);risk=np.cumsum(n[::-1])[::-1];a=np.bincount(inv,weights=c==1,minlength=len(v))/risk;b=np.bincount(inv,weights=c==2,minlength=len(v))/risk;use=v<=h;a,b=a[use],b[use];s=np.cumprod(1-a-b);prev=np.r_[1.,s][:-1];return np.array([np.dot(prev,a),np.dot(prev,b),s[-1] if len(s) else 1.])


def cluster_delta(x,pt,seed):
    codes=pd.factorize(pt,sort=True)[0];d=np.bincount(codes,weights=x);n=np.bincount(codes);r=np.random.default_rng(seed);v=[]
    for k in range(50):
        ix=r.integers(len(n),size=(40,len(n)));v.extend(d[ix].sum(1)/n[ix].sum(1))
    return {'episode_mean':float(x.mean()),'patient_cluster_2000_CI':np.quantile(v,[.025,.975]).tolist()}


def near_alias(dev,test,seed):
    a=dev.dropna(subset=['creat']).sort_values(['pt','s']).drop_duplicates('pt');b=test.dropna(subset=['creat']).sort_values(['pt','s']).drop_duplicates('pt');y,w=ipcw(a.duration,a.cause,365,a.duration,a.cause);ok=w>0;t=np.log(a.creat.to_numpy())[ok];y=y[ok];w=w[ok];rng=np.random.default_rng(seed);val=np.log(b.creat.to_numpy()[rng.choice(len(b),256,replace=False)]);mu,sd=t.mean(),t.std()
    def pair(z):v=(z-mu)/sd;return np.c_[v,np.round(v,3)]
    X,V=pair(t),pair(val);diff=(X[:,0]-X[:,1]).std();assert diff>0
    def rotation(v):return np.c_[v.mean(1),(v[:,0]-v[:,1])/diff]
    U,Q=rotation(X),rotation(V);models={'logistic_weak_in_midpoint_difference_basis':[],'ridge_weak_raw':[],'ridge_regularized_raw':[]};scores={k:[] for k in models};err=0.
    for _ in range(32):
        k=rng.integers(len(y),size=len(y));lr=LogisticRegression(C=1e6,tol=1e-10,max_iter=400).fit(U[k],y[k],sample_weight=w[k]);a,b=lr.coef_[0];co=np.array([a/2+b/diff,a/2-b/diff]);p=lr.predict_proba(Q)[:,1];err=max(err,np.max(np.abs(p-expit(lr.intercept_[0]+V@co))));name='logistic_weak_in_midpoint_difference_basis';models[name].append(co);scores[name].append(p)
        xx=X[k];ww=w[k]/w[k].sum();yy=y[k];bar=ww@xx;ym=ww@yy;x0=xx-bar;gram=x0.T@(ww[:,None]*x0);rhs=x0.T@(ww*(yy-ym));
        for alpha,name in [(1e-12,'ridge_weak_raw'),(.01,'ridge_regularized_raw')]:
            co=np.linalg.solve(gram+alpha*np.eye(2),rhs);models[name].append(co);scores[name].append(ym+(V-bar)@co)
    return {'scope':'Real outcome training. Second feature is same observed log-creatinine rounded to 3 decimals on the development-standardized scale. Ridge on weighted squared loss (scores not probabilities); logistic fit using well-conditioned midpoint/difference coordinates, then exactly back-transformed. Deliberately weak regularization is a stress condition, not a selected clinical model.','training_people_known':len(y),'reference_test_people':len(V),'bootstrap':32,'feature_correlation':float(np.corrcoef(X.T)[0,1]),'logit_reparameterization_probability_error':float(err),'models':{k:{'coefficient_SD_in_original_basis':np.std(m,axis=0).tolist(),'SD_sum_of_coefficients':float(np.std(np.sum(m,axis=1))),'median_within_case_SD_of_output':float(np.median(np.std(scores[k],axis=0)))} for k,m in models.items()}}


def tx90_gate(headers):
    """Fail closed on a new release: an apparent date needs dictionary/grain verification."""
    fields={f:set(cols) for f,cols in headers.items()}
    if not all('TRR_ID_CODE' in v for v in fields.values()): raise ValueError('episode key mapping required')
    candidates={'TX_DATE','TX_DT','REC_TX_DT','TRANSPLANT_DATE','TRANSPLANT_DT','TFL_TX_DT'}
    if any(candidates & v for v in fields.values()): raise ValueError('verify index transplant date mapping before fitting')
    return {'status':'not_estimable_missing_index_transplant_date','model_fit':False,
            'landmark':'Index transplant + 90 days; subsequent 365 days, death first.',
            'reason':'No date of the transplant initiating the thoracic episode in the supplied follow-up or additional HLA headers. RETXDATE is a subsequent retransplant endpoint, not TX. FOL_CD is not an exact elapsed-day clock. Form/status/validation dates cannot anchor TX+90.',
            'heldout_episodes':None,'heldout_failures':None,'heldout_ties_by365':None,'heldout_tie_rate':None,'HLA_Brier_delta':None,'adequate_power':None,
            'required':'Authorized same-release thoracic transplant episode table supplying verified TRR_ID_CODE to index transplant date and release dictionary. No identifiers or dates in chat.',
            'kidney':'[KIDPAN NOT SUPPLIED IN THIS SESSION]'}


def tx90():
    import csv,hashlib,io,zipfile
    from pathlib import PurePosixPath
    from cohort_audit import ZIP,SHA
    with ZIP.open('rb') as f: digest=hashlib.file_digest(f,'sha256').hexdigest()
    if digest!=SHA: raise ValueError('different STAR release; mapping review required')
    with zipfile.ZipFile(ZIP) as z:
        members={PurePosixPath(n).name:n for n in z.namelist()}; headers={}
        for f in ['THORACIC_FOLLOWUP_DATA.csv','THORACIC_ADDTL_HLA.csv']:
            with z.open(members[f]) as fp: headers[f]=next(csv.reader(io.TextIOWrapper(fp,encoding='utf-8-sig')))
        if 'THORACIC_DATA.csv' in members: raise ValueError('additional candidate transplant table needs mapping')
    return {**tx90_gate(headers),'archive_sha256':digest,'header_audit':{k:{'columns':len(v),'ordered_header_sha256':hashlib.sha256(','.join(v).encode()).hexdigest(), 'relevant_fields':[s for s in v if s in ('TRR_ID_CODE','PX_STAT_DATE','RETXDATE','VAL_DT_TRF','FOL_CD','GRF_FAIL_DATE')]} for k,v in headers.items()},
            'candidate_thoracic_transplant_table_present':False,'analysis':'Source eligibility audit only. No person-level rows read for TX+90. The original first-available+365 analysis and its tie estimates cannot be transferred to this landmark.'}


def evaluate_tx90_from_verified_origins(visits, typing, transplant_day, seed):
    """Optional in-memory analysis ONLY after an independently verified same-episode origin is supplied.
    Uses the original availability, primary and tie-sensitive endpoints, matched folds and IPCW conventions.
    This path is not run or claimed as a fitted result in the gated release.
    """
    if transplant_day is None:
        raise ValueError('verified transplant origin required; first-available is not a TX clock')
    q,flow=build(visits,transplant_day=transplant_day)
    return tx90_landmark_comparison(join_typing(q,typing),flow,seed)


def tx90_heldout_metrics(p,y,w):
    """A one-class test set lacks a finite calibration offset/AUC, not a Brier loss."""
    p,y,w=map(np.asarray,(p,y,w));known=w>0;z=y[known];wt=w[known]
    if len(np.unique(z))==2: return evaluate(p,y,w)
    result={'n':len(p),'n_known':int(known.sum()),'events':int(z.sum()),'mean_pred':float(p.mean()),
            'weighted_observed':None,'brier_ipcw':None,'citl_offset':None,'slope':None,'joint_intercept':None,
            'auc_ipcw':None,'ap_ipcw':None,'ece_10_fixed_weighted':None,'reliability_bins':[]}
    if not len(z): return {**result,'status':'no known horizon labels'}
    pp=p[known];codes=np.minimum((pp*10).astype(int),9);ece=0.
    for b in np.unique(codes):
        k=codes==b;mean=np.average(pp[k],weights=wt[k]);obs=np.average(z[k],weights=wt[k]);ece+=wt[k].sum()*abs(mean-obs)
        if k.sum()>=11: result['reliability_bins'].append([int(b),int(k.sum()),float(mean),float(obs)])
    result.update(status='only one observed outcome class; two-class metrics not estimable',weighted_observed=float(np.average(z,weights=wt)),
                  brier_ipcw=float(np.dot(w,(p-y)**2)/len(p)),ece_10_fixed_weighted=float(ece/wt.sum()),ap_ipcw=1. if np.all(z==1) else None)
    return result


def tx90_landmark_comparison(q,flow,seed):
    """Preserve measured denominators even if development fits or test metrics lack support."""
    info={'flow':flow,'heldout_episodes':None,'heldout_failures':None,'heldout_ties_by365':None,'heldout_tie_rate':None,
          'model_fit':False,'calibration':None,'HLA_Brier_delta':None,'adequate_power':None}
    if q.pt.nunique()<5: return {**info,'status':'insufficient recipients for specified five-way split'}
    tr,te=next(group_splits(q.pt,5,seed));dev,test=q.iloc[tr],q.iloc[te]
    t,c=test.duration.to_numpy(),test.cause.to_numpy();ties=test.tie.to_numpy() & (c==2) & test.end.eq(test.death).to_numpy();alt=c.copy();alt[ties]=1
    changed=ties & (t<=365);info.update(heldout_episodes=len(test),heldout_failures=int(((c==1)&(t<=365)).sum()),heldout_ties_by365=int(changed.sum()),heldout_tie_rate=float(changed.mean()))
    inner=list(group_splits(dev.pt,3,seed+1))
    for a,_ in inner:
        d=dev.iloc[a]
        if not {1,2}<=set(d.loc[d.duration<=365,'cause']): return {**info,'status':'cause-specific training events absent in a development fold'}
    yy=np.zeros(len(dev),int);ww=np.zeros(len(dev))
    try:
        y,w=ipcw(t,c,365,dev.duration,dev.cause);ay,aw=ipcw(t,alt,365,dev.duration,dev.cause)
        for a,b in inner:
            d,e=dev.iloc[a],dev.iloc[b];yy[b],ww[b]=ipcw(e.duration,e.cause,365,d.duration,d.cause)
    except ValueError as err:
        if str(err)!='censor survival unsupported at requested horizon': raise
        return {**info,'status':str(err)}
    np.testing.assert_allclose(w,aw)
    if len(np.unique(yy[ww>0]))<2: return {**info,'status':'insufficient development calibration classes'}
    summary={};loss={}
    for name,cols in [('clock_physiology',CLOCK+PHYS),('plus_initial_HLA_as_if_available',CLOCK+PHYS+HLA)]:
        raw=np.full(len(dev),np.nan)
        for a,b in inner:
            d,e=dev.iloc[a],dev.iloc[b];model=HazardModel().fit(d[cols],d.duration,d.cause);raw[b]=model.predict(e[cols])[:,0]
        cal=fit_calibrator(raw,yy,ww,'platt');model=HazardModel().fit(dev[cols],dev.duration,dev.cause);p=cal(model.predict(test[cols])[:,0]);loss[name]=w*(y-p)**2
        summary[name]={'primary':tx90_heldout_metrics(p,y,w),'failure_first_frozen':tx90_heldout_metrics(p,ay,aw)}
    return {**info,'model_fit':True,'calibration':summary,'status':'verified-origin sensitivity',
            'HLA_Brier_delta':cluster_delta(loss['plus_initial_HLA_as_if_available']-loss['clock_physiology'],test.pt,seed+2) if np.any(w>0) else None}


def run(seed=27181):
    v,h,_=load();q,_=build(v);del v;q=join_typing(q,h);tr,te=next(group_splits(q.pt,5,seed));dev=q.iloc[tr];test=q.iloc[te];t=test.duration.to_numpy();c=test.cause.to_numpy();alt=c.copy();ties=test.tie.to_numpy()&(c==2)&test.end.eq(test.death).to_numpy();alt[ties]=1
    y,w=ipcw(t,c,365,dev.duration,dev.cause);ay,aw=ipcw(t,alt,365,dev.duration,dev.cause);np.testing.assert_allclose(w,aw);aj_dev=aj(dev.duration,dev.cause,365);base=np.full(len(test),aj_dev[0]);out={};pred={};edges=None
    for name,cols in [('physiology',PHYS),('clock_physiology',CLOCK+PHYS),('joint_HLA_conditional',CLOCK+PHYS+HLA)]:
        oof=np.zeros(len(dev));yy=np.zeros(len(dev),int);ww=np.zeros(len(dev))
        for a,b in group_splits(dev.pt,3,seed+1):
            d,e=dev.iloc[a],dev.iloc[b];m=HazardModel().fit(d[cols],d.duration,d.cause);oof[b]=m.predict(e[cols])[:,0];yy[b],ww[b]=ipcw(e.duration,e.cause,365,d.duration,d.cause)
        cal=fit_calibrator(oof,yy,ww,'platt');model=HazardModel().fit(dev[cols],dev.duration,dev.cause);p=cal(model.predict(test[cols])[:,0]);pred[name]=p
        if name=='physiology':edges=np.unique(np.quantile(cal(oof),np.arange(.1,1,.1)))
        out[name]={'death_first_primary':evaluate(p,y,w),'failure_first_same_frozen_predictions':evaluate(p,ay,aw)}
    idx=np.searchsorted(edges,pred['physiology'],side='right');bins=[]
    for k in np.unique(idx):
        sel=idx==k
        if sel.sum()<11:continue
        bins.append({'n':int(sel.sum()),'mean_prediction':float(np.mean(pred['physiology'][sel])),'primary_observed':float(np.average(y[sel],weights=w[sel])),'failure_first_observed':float(np.average(ay[sel],weights=w[sel]))})
    loss=lambda p:w*(p-y)**2
    return {'scope':'Same 365-day endpoint, patients and split as thoracic.json. Sensitivity only: ties counted as failure vs death while holding predictions frozen; not newly trained/validated failure-first model. Fold-local censoring and validation weights as in primary analysis.','train_AJ_failure_death_survival':aj_dev.tolist(),'test_AJ_primary':aj(t,c,365).tolist(),'test_AJ_failure_first':aj(t,alt,365).tolist(),'test_eligible':len(t),'test_verified_primary_failure':int(y.sum()),'test_failure_if_failure_first':int(ay.sum()),'test_ties_changed_by365':int((y!=ay).sum()),'AJ_train_constant_test_Brier':float(loss(base).mean()),'calibration_sensitivity':out,'heldout_probability_bins':bins,'paired_Brier_deltas':{'physiology_minus_training_AJ':cluster_delta(loss(pred['physiology'])-loss(base),test.pt,seed+1),'initial_HLA_minus_clock_physiology':cluster_delta(loss(pred['joint_HLA_conditional'])-loss(pred['clock_physiology']),test.pt,seed+2)},'near_collinear_real_proxy_stress':near_alias(dev,test,seed+7)}
