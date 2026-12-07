"""Recorded renal replacement therapy after a thoracic follow-up landmark. No causal CNI claim."""
import gc
import numpy as np
from sklearn.linear_model import LogisticRegression
from landmark_builder import CLOCK,HLA
from renal_data_v4 import cohort,CATS,H
from hazard_v4 import Design,choose,truth,folds
from metrics_v4 import comparison
from transport_v4 import direction,source_only
from v3_math import SEED,mean_ci,reduction

BASIC=CLOCK+['creat'];RICH=BASIC+['slope','n_creat','creat_age','creat_max','creat_sd','bmi','ef','fev'];COMMON=[v for v in RICH if v not in ('ef','fev')]


def observed_types(d,h):
    t=d.time.to_numpy();c=d.event.to_numpy();return np.select([(c==1)&(t<=h),d.renal_tie.to_numpy()&(t<=h),(c==0)&(t<h)],[0,2,3],default=1)


def gamma_band(prob,gamma):
    a=np.asarray(prob,float)
    if a.ndim!=2 or a.shape[1]!=4 or (a<0).any() or not np.allclose(a.sum(1),1,atol=1e-10,rtol=0) or not gamma>=1:raise ValueError('invalid type probabilities or Gamma')
    e,n,t,c=a.T
    if np.isinf(gamma):return e,1-n
    low=np.divide(e,e+gamma*n,out=np.zeros(len(e)),where=e+n>0);hi=np.divide(gamma*e,gamma*e+n,out=np.ones(len(e)),where=e+n>0)
    return e+c*low,e+t+c*hi


def benchmark(q):
    arms={'basic':(BASIC,[]),'rich':(RICH,CATS),'rich_HLA_as_if':(RICH+HLA,CATS)};n=len(q);pred={k:np.full((n,len(H)),np.nan) for k in arms};types=np.zeros((n,len(H),4));y=np.zeros((n,len(H)),int);w=y.astype(float);choices={k:[] for k in arms}
    for f,(tr,te) in enumerate(folds(q.pt,5,SEED)):
        a,b=q.iloc[tr],q.iloc[te];design=Design(a,RICH,CATS);xa,xb=design.transform(a),design.transform(b)
        for j,h in enumerate(H):
            y[te,j],w[te,j]=truth(b,h,a);target=observed_types(a,h);fit=LogisticRegression(C=.1,max_iter=500,tol=1e-7).fit(xa,target);v=np.zeros((len(te),4));v[:,fit.classes_]=fit.predict_proba(xb);types[te,j]=v
        del design,xa,xb,fit;gc.collect()
        for name,(num,cat) in arms.items():
            m,C=choose(a,num,cat,H,'coupled',SEED+f+1);pred[name][te]=m.predict(b);choices[name].append(C);del m;gc.collect()
        del a,b;gc.collect()
    horizons={}
    for j,h in enumerate(H):
        vals={k:p[:,j] for k,p in pred.items()};result=comparison(vals,y[:,j],w[:,j],q.pt,'basic',500,False);ty=observed_types(q,h);bands={};marg=np.bincount(ty,minlength=4)/n
        for g in [1,2,5,np.inf]:
            lo,hi=gamma_band(types[:,j],g);p=vals['rich'];bands['unrestricted' if np.isinf(g) else str(g)]={'episode_mean_low':lo.mean(),'episode_mean_high':hi.mean(),'patient_macro_width':mean_ci(reduction(hi-lo,q.pt),b=500),'estimated_band_contains_model_fraction':np.mean((lo<=p)&(p<=hi))}
        result.update(sharp_empirical_marginal=[marg[0],1-marg[1]],observed_type_counts=np.bincount(ty,minlength=4),conditional_sensitivity=bands);horizons[str(h)]=result
    for p in pred.values():
        if (np.diff(p,axis=1)<-1e-12).any():raise ArithmeticError('crossed coupled CIF')
    del pred,types;gc.collect();return {'horizons':horizons,'chosen_C':choices,'outer_folds':5,'inner_folds':3}


def run():
    from lab_v4 import analyze
    q,flow,labs=cohort(with_labs=True);fixed,gap=labs;del labs
    result={'seed':SEED,'flow':flow,'risk':benchmark(q),'transport':{}}
    for a,b in [('EF_only','FEV_only'),('FEV_only','EF_only')]:result['transport'][a+'->'+b]=direction(q,a,b,COMMON,[c for c in CATS if c!='CORART'],H);gc.collect()
    del q;gc.collect();result['creatinine']=analyze(fixed,True);del fixed;gc.collect();result['creatinine'].update(analyze(gap,False));del gap;gc.collect()
    result['scope']='First validated alive/functioning thoracic report +365 d. First subsequently recorded Y on chronic dialysis or renal transplant before competing death/thoracic graft loss. Missing baseline flags are not verified ESRD absence. Not an exposure-attributable effect. EF/FEV phenotypes are not verified organ labels. Conditional Gamma sensitivity is model based; not individual probability coverage. [KIDPAN NOT SUPPLIED]';return result
