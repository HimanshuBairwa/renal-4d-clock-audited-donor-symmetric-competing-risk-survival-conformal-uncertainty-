"""One held-out thoracic cohort; endpoint completions, predictive ambiguity, and lab intervals are different sets."""
import math
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from cohort_audit import load,join_typing,group_splits
from landmark_builder import build,future_targets,observed_gap_stress,CLOCK,PHYS,HLA
from dual_regime_forecaster import forecast_columns
from competing_risk_cif import HazardModel
from calibration import ipcw,fit_calibrator,evaluate
from thoracic_sensitivity import cluster_delta
from v3_math import SEED,mean_ci,reduction,coverage_stats,conformal_radius


def completion_band(failure,tie,censor,q,eps):
    """eps=1: unrestricted binary completions. Otherwise perturb remaining cumulative subhazard.
    q is a reference residual-horizon cause-1 CIF, NOT a score inferred from the held-out label.
    """
    fail,tie,cen=[np.asarray(a,bool) for a in (failure,tie,censor)];q=np.asarray(q,float)
    if q.ndim!=1 or any(a.shape!=q.shape for a in (fail,tie,cen)) or np.any((fail&tie)|(fail&cen)|(tie&cen)) or not np.isfinite(q).all() or np.any((q<0)|(q>1)) or not 0<=eps<=1:raise ValueError('invalid cause/censor partition or budget')
    lo=fail.astype(float);hi=(fail|tie).astype(float)
    if eps==1:hi[cen]=1.
    elif eps==0:lo[cen]=hi[cen]=q[cen]
    else:
        lo[cen]=np.maximum(0,1-(1-q[cen])/(1-eps));hi[cen]=1-(1-q[cen])*(1-eps)
    return lo,hi


def remaining_cif(t,c,at,h):
    """Development Aalen--Johansen under marginal independent censoring. Condition past censor time."""
    t,c,at=np.asarray(t,float),np.asarray(c,int),np.asarray(at,float)
    if not len(t) or not np.isfinite(t).all() or np.any(t<=0) or not np.isin(c,[0,1,2]).all() or np.any((at<0)|(at>=h)):raise ValueError('invalid remaining horizon')
    v,inv,n=np.unique(t,return_inverse=True,return_counts=True);Y=np.cumsum(n[::-1])[::-1];h1=np.bincount(inv,weights=c==1,minlength=len(v))/Y;h2=np.bincount(inv,weights=c==2,minlength=len(v))/Y
    s=np.r_[1.,np.cumprod(1-h1-h2)];F=np.r_[0.,np.cumsum(s[:-1]*h1)];q=np.searchsorted(v,at,side='right');end=np.searchsorted(v,h,side='right')
    if np.any(s[q]<=0) or np.max(t)<h:raise ValueError('training follow-up does not support residual CIF')
    ans=(F[end]-F[q])/s[q]
    if np.any((ans< -1e-12)|(ans>1+1e-12)):raise ArithmeticError('invalid conditional CIF')
    return np.clip(ans,0,1)


def _hazfit(d,cols):return HazardModel().fit(d[cols],d.duration,d.cause)


def calibrated_candidates(dev,test):
    """Extra grouped nesting for measuring calibrated development performance, never on test labels."""
    splits=list(group_splits(dev.pt,3,SEED+1));out={};dev_scores={};prep={};models={}
    for name,cols in [('clock_phys',CLOCK+PHYS),('plus_HLA',CLOCK+PHYS+HLA)]:
        raw=np.full(len(dev),np.nan);cross=np.zeros(len(dev));y=np.zeros(len(dev),int);w=np.zeros(len(dev))
        for k,(a,b) in enumerate(splits):
            d,e=dev.iloc[a],dev.iloc[b];inner_raw=np.full(len(d),np.nan);iy=np.zeros(len(d),int);iw=np.zeros(len(d))
            for u,v in group_splits(d.pt,2,SEED+97+k):
                A,B=d.iloc[u],d.iloc[v];mdl=_hazfit(A,cols);inner_raw[v]=mdl.predict(B[cols])[:,0];iy[v],iw[v]=ipcw(B.duration,B.cause,365,A.duration,A.cause)
            nested_cal=fit_calibrator(inner_raw,iy,iw,'platt');mdl=_hazfit(d,cols);raw[b]=mdl.predict(e[cols])[:,0];cross[b]=nested_cal(raw[b]);y[b],w[b]=ipcw(e.duration,e.cause,365,d.duration,d.cause)
        cal=fit_calibrator(raw,y,w,'platt');mdl=_hazfit(dev,cols);out[name]=cal(mdl.predict(test[cols])[:,0]);models[name]=(mdl,cal,cols)
        dev_scores[name]=float(np.mean(w*(cross-y)**2));prep[name]=cross
    return out,dev_scores,prep,models


def id_analysis(q):
    from pathlib import Path
    import json
    tr,te=next(group_splits(q.pt,5,SEED));dev,test=q.iloc[tr],q.iloc[te];t=test.duration.to_numpy(float);c=test.cause.to_numpy(int);n=len(test);pt=test.pt.to_numpy()
    fail=(c==1)&(t<=365);tie=test.tie.to_numpy(bool)&(c==2)&test.end.eq(test.death).to_numpy()&(t<=365);cen=(t<365)&(c==0);known=~(tie|cen)
    y,w=ipcw(t,c,365,dev.duration,dev.cause);ref=np.zeros(n);ref[cen]=remaining_cif(dev.duration,dev.cause,t[cen],365);mar=(fail+ref).mean();ipcw_est=np.mean(w*y)
    preds,scores,prep,models=calibrated_candidates(dev,test);diagn={k:evaluate(p,y,w) for k,p in preds.items()};base=Path(__file__).resolve().parents[1]/'06_Experiments/Unified/results';old=json.loads((base/'thoracic.json').read_bytes())['results'];old_s=json.loads((base/'thoracic_sensitivity.json').read_bytes())['results']
    if n!=old['outer_test_episodes'] or int(tie.sum())!=old_s['test_ties_changed_by365'] or int(fail.sum())!=old_s['test_verified_primary_failure']:raise ValueError('frozen split/adjudication changed')
    for key,orig in [('clock_phys','clock_physiology'),('plus_HLA','joint_initial_HLA_as_if_available')]:np.testing.assert_allclose(diagn[key]['brier_ipcw'],old['cif'][orig]['platt']['brier_ipcw'],atol=1e-10,rtol=0)
    eps_model=.00001;active=[k for k in scores if scores[k]<=min(scores.values())+eps_model];stack=np.array([preds[k] for k in active]);width=np.ptp(stack,axis=0);budgets={}
    for eps in (0.,.05,.10,1.):
        lo,hi=completion_band(fail,tie,cen,ref,eps);L,U=lo.mean(),hi.mean();assert L-1e-14<=mar<=U+1e-14
        arms={}
        for key,p in preds.items():
            cuts=np.unique(np.quantile(prep[key],[.2,.4,.6,.8]));bins=np.searchsorted(cuts,p,side='right');rs=[];weighted=0
            for b in np.unique(bins):
                take=bins==b;bl,bu,pb=lo[take].mean(),hi[take].mean(),p[take].mean();inside=bl<=pb<=bu
                rs.append({'n':int(take.sum()),'mean_pred':pb,'lower':bl,'upper':bu,'compatible':bool(inside)});weighted+=take.sum()*int(inside)
            arms[key]={'mean_pred':p.mean(),'mean_inside':bool(L<=p.mean()<=U),'stratum_weighted_containment':weighted/n,'strata':rs,
                       'episode_completion_compatibility_not_probability_coverage':float(np.mean((p>=lo)&(p<=hi)))}
        budgets[str(eps)]={'lower':L,'upper':U,'mean_width':float(np.mean(hi-lo)),'tie_width_contribution':tie.mean(),'censor_width_contribution':float(np.sum((hi-lo)[cen])/n),
                           'width_sampling_ci95':cluster_delta(hi-lo,pt,SEED+22)['patient_cluster_2000_CI'],'reference_inside':bool(L-1e-14<=mar<=U+1e-14),'ipcw_estimate_inside':bool(L<=ipcw_est<=U),'models':arms,'fraction_model_means_inside':np.mean([v['mean_inside'] for v in arms.values()])}
    sub=(test.RT_DON_RETYP.eq('Y')&test.complete_pair.eq(True)).fillna(False).to_numpy(bool);mdl,cal,cols=models['plus_HLA'];xt=test.loc[sub,cols].to_numpy(float,copy=True);xt[:,[cols.index(k) for k in HLA]]=test.loc[sub,['rt_A','rt_B','rt_DR']].to_numpy(float);alt=cal(mdl.predict(xt)[:,0]);delta=abs(preds['plus_HLA'][sub]-alt)
    ext=np.vstack([stack[:,sub],alt]) if 'plus_HLA' in active else stack[:,sub];extended=np.ptp(ext,axis=0)
    return {'episodes':n,'people':test.pt.nunique(),'strict_failures':int(fail.sum()),'unresolved_ties':int(tie.sum()),'early_censors':int(cen.sum()),'known_negative':int((known&~fail).sum()),'ipcw_test_estimate':ipcw_est,'MAR_completed_sample_mean_death_first':mar,
            'budgets':budgets,'calibrated_performance':diagn,'model_set':{'development_nested_oof_Brier':scores,'epsilon_Brier':eps_model,'active':active,'heldout_prediction_width':cluster_delta(width,pt,SEED+23)},
            'historically_retyped_complete':{'episodes':int(sub.sum()),'observed_HLA_abs_shift':cluster_delta(delta,pt[sub],SEED+24),'union_width':extended.mean(),'extra_width_over_selected_models':cluster_delta(extended-width[sub],pt[sub],SEED+25)},
            'interpretation':'eps=1 sharp finite-cohort realized-label Manski count bounds; eps<1 bounds expected completions under declared residual cumulative subdistribution hazard shift relative to training AJ conditional on surviving each censor time. eps=0 fixes censor model, NOT tie order. Individual numerical containment against realized-completion bounds is not a test of probability calibration; report the cohort mean and development-quantile stratum compatibility separately. Finite-model and retyping spans are on predictions, NOT components to add to endpoint bounds.'}


def _years(d):return (d.planned_h+d.creat_age).to_numpy(float)


def _point_model(d):
    h=_years(d)
    if np.any(h<=0):raise ValueError('future query must follow last creatinine')
    m=HistGradientBoostingRegressor(loss='absolute_error',max_iter=90,max_leaf_nodes=15,min_samples_leaf=65,learning_rate=.07,early_stopping=False,random_state=SEED)
    return m.fit(d[forecast_columns()],(d.target-d.creat).to_numpy()/h,sample_weight=h)


def _point(m,d):return np.maximum(0,d.creat.to_numpy()+_years(d)*m.predict(d[forecast_columns()]))


def lab_intervals(frame,fixed):
    tr,te=next(group_splits(frame.pt,5,SEED));dev,test=frame.iloc[tr],frame.iloc[te];a,b=next(group_splits(dev.pt,4,SEED+19));proper,cal=dev.iloc[a],dev.iloc[b]
    # Fit scale against honest out-of-person errors IN proper training. Neither calibration nor test sets train either regressor.
    oof=np.full(len(proper),np.nan)
    for u,v in group_splits(proper.pt,3,SEED+20):oof[v]=_point(_point_model(proper.iloc[u]),proper.iloc[v])
    rate=abs(proper.target.to_numpy()-oof)/_years(proper);floor=max(1e-12,float(np.quantile(rate[rate>0],.05))) if np.any(rate>0) else 1e-12
    unc=HistGradientBoostingRegressor(loss='absolute_error',max_iter=60,max_leaf_nodes=7,min_samples_leaf=65,learning_rate=.07,early_stopping=False,random_state=SEED).fit(proper[forecast_columns()],np.log1p(rate));model=_point_model(proper)
    def scores(d):
        p=_point(model,d);s=_years(d)*np.maximum(floor,np.expm1(unc.predict(d[forecast_columns()])));return p,s
    pc,sc=scores(cal);pt,st=scores(test);ans={}
    for key in (['365','730'] if fixed else ['observed_gap']):
        cm=np.isclose(cal.planned_h,float(key)/365) if fixed else np.ones(len(cal),bool);tm=np.isclose(test.planned_h,float(key)/365) if fixed else np.ones(len(test),bool)
        zc=abs(cal.target.to_numpy()[cm]-pc[cm]);cg=cal.pt.to_numpy()[cm];g=test.pt.to_numpy()[tm];y=test.target.to_numpy()[tm];mu=pt[tm];records={};widths={};covs={}
        for name,cs,ts in [('fixed_width',np.ones(cm.sum()),np.ones(tm.sum())),('local_rate_times_elapsed',sc[cm],st[tm])]:
            cmax=pd.Series(zc/cs).groupby(cg,sort=True).max().to_numpy();rad=conformal_radius(cmax,.1);lo=np.maximum(0.,mu-rad*ts);hi=mu+rad*ts;hit=(lo<=y)&(y<=hi);length=hi-lo;person_hit=reduction(hit.astype(float),g);wp=reduction(length,g)
            covs[name]=person_hit;widths[name]=wp;records[name]={'calibration_people':len(cmax),'rank':math.ceil((len(cmax)+1)*.9),'calibration_quantile':rad,'simultaneous_person_coverage':coverage_stats(person_hit==1),'patient_macro_coverage':mean_ci(person_hit,b=2000),'patient_macro_width':mean_ci(wp,b=2000),'test_rows':len(y)}
        ans[key]={**records,'scaled_minus_fixed_coverage':mean_ci(covs['local_rate_times_elapsed']-covs['fixed_width'],b=2000),'scaled_minus_fixed_width':mean_ci(widths['local_rate_times_elapsed']-widths['fixed_width'],b=2000)}
    return {'proper_people':proper.pt.nunique(),'cal_people_all':cal.pt.nunique(),'test_people_all':test.pt.nunique(),'targets':ans}


def run():
    v,h,a=load();land,flow=build(v);cols=list(dict.fromkeys(['pt','target',*forecast_columns()]));fixed=future_targets(v,land)[cols];gap=observed_gap_stress(v)[cols];del v
    q=join_typing(land,h);del land,h;ident=id_analysis(q);del q
    return {'source_sha256':a['sha256'],'landmark_episodes':flow['landmarks'],'identification':ident,'lab_intervals':{'fixed':lab_intervals(fixed,True),'observed':lab_intervals(gap,False)},'seed':SEED,
            'scope':'THORACIC cross-organ stress only. First available functioning follow-up +365d. [KIDPAN NOT SUPPLIED]. No TX-date or renal outcomes inferred. Split conformal uses a proper-training point model and a separately estimated proper-training scale, patient maxima in calibration, positive-support truncation. Test patient-macro coverage/width and their paired differences have 2000 patient bootstrap intervals conditional on fits. Exact intervals for all-episodes-covered use independent test recipients. Conditional on a measured target and query, not visit-schedule prediction.'}
