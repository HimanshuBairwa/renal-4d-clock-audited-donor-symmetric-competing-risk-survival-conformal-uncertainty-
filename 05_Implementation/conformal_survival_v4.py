"""Split-conformal lower times on a truncated grid. Estimated censor weights are not an oracle."""
import gc
import numpy as np
import pandas as pd
from hazard_v4 import choose,folds
from renal_data_v4 import cohort,H
from transport_v4 import first_patient
from bounds_v4 import WeightedRank,CensorKM
from public_sources import uae_data
from public_benchmarks import exact_shap
from survival_v3 import COLS,HORIZONS
from v3_math import SEED,mean_ci


def grid_quantile(p,grid,alpha):
    p=np.asarray(p,float);h=np.r_[0.,np.asarray(grid,float)];n=len(p)
    if p.ndim!=2 or p.shape[1]!=len(h)-1 or not np.isfinite(p).all() or (p<0).any() or (p>1).any() or (np.diff(h)<=0).any() or not 0<alpha<1:raise ValueError('invalid risk grid')
    hit=p>=alpha;k=hit.argmax(1)+1;prev=np.c_[np.zeros(n),p];i=np.arange(n);a,b=prev[i,k-1],prev[i,k];f=np.divide(alpha-a,b-a,out=np.zeros(n),where=b>a);return np.where(hit.any(1),h[k-1]+np.diff(h)[k-1]*f,h[-1])


def coverage_flags(t,c,L,H,subdistribution):
    t,c,L=np.asarray(t),np.asarray(c),np.asarray(L);known_survival=t>=L
    if subdistribution:known_survival=known_survival|(c==2)
    return known_survival,known_survival|((c==0)&(t<L))


def safeguard(a,b):return np.minimum(a,b)


def perturb(x,cols,name,floor):
    if name not in ('creat','bmi','BMIBaseline','sBPBaseline') or name not in cols:raise ValueError('not a permitted sensitivity variable')
    a=np.asarray(x,float).copy();k=cols.index(name);v=a[:,k];alt=v*.9 if name=='creat' else v-(10 if name=='sBPBaseline' else 2);a[:,k]=np.minimum(v,np.maximum(floor,alt));return a


def lower_times(pc,pt,cal,h,alpha,km,cc,tc):
    q=grid_quantile(pc,h,alpha);z=grid_quantile(pt,h,alpha);H=h[-1];t=cal.time.to_numpy();c=cal.event.to_numpy();v=np.minimum(t,H);obs=(t>=H)|(c!=0);complete=np.where(c==2,H,v);basic=WeightedRank(q-v,np.ones(len(v))).get(alpha,1.);base=np.clip(z-basic,0,H);weighted=np.zeros(len(z));unsup=0
    for j,m in enumerate(km):
        choose_=(cc==j)&obs;select=tc==j
        if not select.any():continue
        if m is None or m.last<H or m.left(H)<=0 or not choose_.any():unsup+=int(select.sum());continue
        gc_=m.left(v[choose_]);assert (gc_>0).all();delta=WeightedRank(q[choose_]-complete[choose_],1/gc_).get(alpha,1/m.left(H));weighted[select]=np.clip(z[select]-delta,0,H)
    return {'uncalibrated':z,'conservative':base,'estimated_IPCW':weighted,'safeguarded':safeguard(base,weighted)},unsup


def analyze(d,cols,h,unit,sub):
    n=len(d);t=d.time.to_numpy();c=d.event.to_numpy();records={};exps={};choice={};cross={};unsupported={};example_budget=(52,51,51,51,51)
    for f,(tr,te) in enumerate(folds(d.pt,5,SEED)):
        dev,test=d.iloc[tr],d.iloc[te];a,b=next(folds(dev.pt,4,SEED+f+13));proper,cal=dev.iloc[a],dev.iloc[b];rng=np.random.default_rng(SEED+f);sample=rng.choice(len(test),min(len(test),example_budget[f]),replace=False);x=test.iloc[sample][cols].to_numpy(float);bg=proper.iloc[rng.choice(len(proper),8,replace=False)][cols].to_numpy(float)
        for kind in ('raw','coupled'):
            m,C=choose(proper,cols,[],h,kind,SEED+f+23);choice.setdefault(kind,[]).append(C);pr,pc,pt=[m.predict(z) for z in (proper,cal,test)];cross[kind]=cross.get(kind,0)+int(np.any(np.diff(pt,axis=1)<-1e-12,axis=1).sum());cuts=np.quantile(pr[:,-1],[1/3,2/3]);tc,cc,rc=[np.searchsorted(cuts,v[:,-1],side='right') for v in (pt,pc,pr)];km=[CensorKM(proper.time[rc==j],proper.event[rc==j]) if np.any(rc==j) else None for j in range(3)]
            for alpha in (.2,.1):
                bounds,bad=lower_times(pc,pt,cal,h,alpha,km,cc,tc);coverage=str(int(round(100*(1-alpha))));unsupported.setdefault(kind,{}).setdefault(coverage,[]).append(bad)
                for method,L in bounds.items():
                    key=(kind,coverage,method);low,up=coverage_flags(t[te],c[te],L,h[-1],sub);alive,_=coverage_flags(t[te],c[te],L,h[-1],False);ww=np.zeros(len(te));support=np.ones(len(te),bool);known=(t[te]>=L)|(c[te]!=0)
                    for j,cm in enumerate(km):
                        ix=tc==j
                        if not ix.any():continue
                        if cm is None:support[ix]=False;continue
                        at=np.minimum(t[te][ix],L[ix]);G=cm.left(at);support[ix]=(at<=cm.last)&(G>0);ww[ix]=np.divide(known[ix],G,out=np.zeros(len(at)),where=G>0)
                    records.setdefault(key,[]).append((te,np.column_stack([L,low,up,alive,ww*low,ww,support])))
            def S(z):return 1-m.predict(pd.DataFrame(z,columns=cols))
            phi,base=exact_shap(S,x,bg);sx=S(x);err=np.max(np.abs(base+phi.sum(1)-sx));E=exps.setdefault(kind,{'phi':[],'pert':{},'efficiency':[]});E['efficiency'].append(err);E['phi'].append(phi)
            for k in [v for v in cols if v in ('creat','bmi','sBPBaseline','BMIBaseline')]:
                valid=np.isfinite(x[:,cols.index(k)]);floor=np.nanquantile(proper[k].to_numpy(float),.01);p=perturb(x[valid],cols,k,floor);E['pert'].setdefault(k,[]).append(S(p)-sx[valid] if valid.any() else np.empty((0,len(h))))
            del m,pr,pc,pt;gc.collect()
    out={};explain={}
    for (kind,cov,method),parts in records.items():
        idx=np.concatenate([z[0] for z in parts]);assert np.array_equal(np.sort(idx),np.arange(n));z=np.concatenate([z[1] for z in parts]);ok=z[:,6].astype(bool);w=z[ok,5];hitw=z[ok,4];avg=w.mean() if len(w) else 0;mu=hitw.sum()/w.sum() if avg else None
        # Paired ratios use the same resampled people in numerator and denominator.
        rr=[];rng=np.random.default_rng(SEED)
        if avg:
            for _ in range(500):
                j=rng.integers(len(w),size=len(w));den=w[j].sum()
                if den:rr.append(hitw[j].sum()/den)
        out.setdefault(kind,{}).setdefault(cov,{})[method]={'mean_lower_time':mean_ci(z[:,0],b=500),'informative_fraction':mean_ci((z[:,0]>0).astype(float),b=500),'attainable_coverage_low':mean_ci(z[:,1],b=500),'attainable_coverage_high':mean_ci(z[:,2],b=500),'alive_eventfree_observable_low':mean_ci(z[:,3],b=500),'IPCW_coverage_supported':{'estimate':mu,'ci95':np.quantile(rr,[.025,.975]).tolist() if rr else None},'unsupported_evaluation_people':int((~ok).sum())}
    for kind,E in exps.items():
        p=np.concatenate(E['phi']);curves={k:{str(b):{'signed':mean_ci(p[:,j,l],b=500),'absolute':mean_ci(np.abs(p[:,j,l]),b=500)} for l,b in enumerate(h)} for j,k in enumerate(cols)};pert={}
        for k,arrays in E['pert'].items():
            dif=np.concatenate(arrays);pert[k]={str(b):mean_ci(dif[:,j],b=500) if len(dif) else None for j,b in enumerate(h)}
        explain[kind]={'explained_people':len(p),'max_efficiency_error':max(E['efficiency']),'survival_SHAP':curves,'perturbation_delta_survival':pert}
    return {'people':n,'time_unit':unit,'horizons':h,'choices_C':choice,'crossing_people':cross,'bounds':out,'explanations':explain,'unsupported_weighted_calibration':unsupported}


def run():
    data,sha=uae_data();n=len(data);d=data.loc[data.TimeToEventMonths.astype(float)>0].copy();d['pt']=d.StudyID;d['time']=d.TimeToEventMonths.astype(float);d['event']=d.EventCKD35.astype(int);assert d.pt.is_unique;uae=analyze(d,COLS,HORIZONS,'months',False);uae.update(source_sha256=sha,source_people=n);del d,data;gc.collect()
    q,flow,_=cohort();d=first_patient(q);del q;gc.collect();renal=analyze(d,['creat','slope','bmi','n_forms','report_age','history_years'],H,'days',True);renal.update(source_sha256=flow['source_sha256']);del d;gc.collect();return {'seed':SEED,'cohorts':{'UAE':uae,'thoracic':renal},'coverage':'Under recipient exchangeability the conservative score uses a lower proxy for the true time; the safeguarded bound is never larger. Estimated stratum-specific IPCW alone is NOT an exact finite-sample guarantee. ESRD target is first pre-competing recorded event; survival of that subdistribution is not being alive and ESRD-free. Positive biomarker perturbations are not therapeutic actions. [KIDPAN NOT SUPPLIED]'}
