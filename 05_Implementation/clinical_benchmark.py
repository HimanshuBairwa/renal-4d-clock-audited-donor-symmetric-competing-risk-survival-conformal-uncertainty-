"""Single prespecified outer GroupKFold split; cross-fit development calibration inside it."""
from itertools import product
import numpy as np
from cohort_audit import load,join_typing,group_splits
from landmark_builder import build,future_targets,observed_gap_stress,CLOCK,PHYS,HLA
from competing_risk_cif import HazardModel
from calibration import ipcw,fit_calibrator,evaluate
from dual_regime_forecaster import run as forecasts
from polytope_xai import proxy_benchmark


def retyping(model,cal,df,cols):
    sub=df.loc[df.RT_DON_RETYP.eq('Y')&df.complete_pair.eq(True)].copy()
    if not len(sub):return {'n':0,'status':'not estimable'}
    x=sub[cols].to_numpy(float);hx=[cols.index(k) for k in HLA];p0=cal(model.predict(x)[:,0]);alt=x.copy();alt[:,hx]=sub[['rt_A','rt_B','rt_DR']].to_numpy();p1=cal(model.predict(alt)[:,0]);delta=np.abs(p0-p1);disc=sub.discrepant.to_numpy(bool)
    low=p0.copy();high=p0.copy()
    # Finite mismatch-state superset. This is a worst-case priority, not a fitted probability of retyping.
    for scenario in product(range(3),repeat=3):
        cand=x.copy();cand[:,hx]=scenario;p=cal(model.predict(cand)[:,0]);low=np.minimum(low,p);high=np.maximum(high,p)
    assert np.all((p1>=low-1e-9)&(p1<=high+1e-9));priority=np.maximum(p0-low,high-p0);order=np.argsort(-priority,kind='stable');oracle=np.argsort(-delta,kind='stable')
    def summ(v):return {'n':len(v),'mean_abs':float(v.mean()),'median_abs':float(np.median(v)),'q95_abs':float(np.quantile(v,.95))} if len(v) else {'n':0}
    budgets={}
    for f in [.1,.25,.5]:
        k=max(1,int(np.ceil(len(sub)*f)));sel=order[:k];budgets[str(f)]={'n_selected':k,'mean_abs_in_selected':float(delta[sel].mean()),'capture_fraction_of_total_abs':float(delta[sel].sum()/delta.sum()) if delta.sum()>0 else None,'random_expected_capture':k/len(sub),'oracle_capture':float(delta[oracle[:k]].sum()/delta.sum()) if delta.sum()>0 else None}
    return {'scope':'Test-only Y with all A/B/DR recipient + initial/retyped pairs complete under code whitelist. Undated retrospective sensitivity, not a treatment effect, true eplet distance or clinical ordering policy. Ranking never reads retyped values; selection evaluation conditional on historical retesting.','all':summ(delta),'discrepant_only':summ(delta[disc]),'mean_feasible_risk_width':float(np.mean(high-low)),'budget':budgets}


def run(seed=27181):
    v,h,a=load();l,flow=build(v);ff=future_targets(v,l);forecast=forecasts(ff,seed);gap=forecasts(observed_gap_stress(v),seed,fixed=False);del v; q=join_typing(l,h);tr,te=next(group_splits(q.pt,5,seed));dev=q.iloc[tr];test=q.iloc[te];y_test,w_test=ipcw(test.duration,test.cause,365,dev.duration,dev.cause);results={};rt=None;folds=list(group_splits(dev.pt,3,seed+1));raw_test={}
    for name,cols in [('clock',CLOCK),('physiology',PHYS),('clock_physiology',CLOCK+PHYS),('joint_initial_HLA_as_if_available',CLOCK+PHYS+HLA)]:
        y=np.zeros(len(dev),int);w=np.zeros(len(dev));oof=np.full(len(dev),np.nan)
        for train,valid in folds:
            aa,bb=dev.iloc[train],dev.iloc[valid];m=HazardModel().fit(aa[cols],aa.duration,aa.cause);oof[valid]=m.predict(bb[cols])[:,0];y[valid],w[valid]=ipcw(bb.duration,bb.cause,365,aa.duration,aa.cause)
        assert np.isfinite(oof).all();final=HazardModel().fit(dev[cols],dev.duration,dev.cause);raw=final.predict(test[cols]);raw_test[name]=raw[:,0];rr={}
        for method in ['raw','platt','isotonic']:
            cal=fit_calibrator(oof,y,w,method);rr[method]=evaluate(cal(raw[:,0]),y_test,w_test)
            if name.startswith('joint') and method=='platt':rt=retyping(final,cal,test,cols)
        results[name]=rr
    proxy=proxy_benchmark(dev,test,seed+8)
    return {'release_audit':a,'cohort_flow':flow,'seed':seed,'endpoint':'Reported thoracic graft-failure or retransplant by 365 days strictly before reported death. Origin=first validated alive/functioning status form; landmark=origin+365d, not TX anniversary. Only histories validated by landmark. Undated HLA in separate as-if-baseline comparison.','outer_train_episodes':len(dev),'outer_test_episodes':len(test),'outer_train_people':dev.pt.nunique(),'outer_test_people':test.pt.nunique(),'patient_overlap':len(set(dev.pt)&set(test.pt)),'horizon_test_competing_deaths':int(((test.cause==2)&(test.duration<=365)).sum()),'test_same_day_terminal_ties_by365':int((test.tie&(test.duration<=365)).sum()),'forecast':forecast,'observed_gap_forecast':gap,'cif':results,'retyping':rt,'proxies':proxy}
