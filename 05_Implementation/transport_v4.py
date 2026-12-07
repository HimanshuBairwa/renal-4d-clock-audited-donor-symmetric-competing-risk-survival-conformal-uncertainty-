"""Source-to-target transport between measurement phenotypes (not verified organ labels)."""
import gc
import numpy as np
import pandas as pd
from scipy.special import expit
from scipy.optimize import minimize_scalar
from sklearn.linear_model import LogisticRegression
from calibration import lgt,fit_calibrator
from hazard_v4 import Model,Design,truth,folds
from bounds_v4 import WeightedRank,binary_scores,set_evaluation
from metrics_v4 import comparison
from v3_math import SEED


def source_only(source,target):return ~pd.Index(source).isin(pd.Index(target).unique())


def temperature(p,y,w):
    z=lgt(p);y,w=np.asarray(y,float),np.asarray(w,float)
    if len(np.unique(y[w>0]))!=2:raise ValueError('insufficient target calibration classes')
    fit=minimize_scalar(lambda k:np.dot(w,np.logaddexp(0,k*z)-y*k*z)/w.sum(),bounds=(.05,20),method='bounded');assert fit.success
    return lambda v:expit(fit.x*lgt(v))


def first_patient(d):return d.sort_values(['s','key'],kind='stable').drop_duplicates('pt').reset_index(drop=True)


def direction(d,src,tgt,num,cat,H):
    target=first_patient(d.loc[d.phenotype==tgt]);s=d.loc[d.phenotype==src];ok=source_only(s.pt,target.pt);shared=s.loc[~ok,'pt'].nunique();s=first_patient(s.loc[ok]);a,b=next(folds(s.pt,4,SEED));sp,sc=s.iloc[a],s.iloc[b]
    m=Model(sp,num,cat,H,.1,'coupled');sp_design=Design(sp,num,cat);psc=m.predict(sc)[:,-1];py,sw=truth(sc,H[-1],sp);sk=(sw>0)&~(sc.renal_tie.to_numpy()&(sc.time.to_numpy()<=H[-1]));pscore=binary_scores(psc,py,sk)
    names=['zero_shot','temperature','Platt','target_native'];pred={k:np.full(len(target),np.nan) for k in names};rad={k:np.full(len(target),np.nan) for k in ['weighted_source','target_Mondrian']};y=np.zeros(len(target),int);wt=np.zeros(len(target));ess=[];hist=[];insert=sp_design.transform(sp)
    for f,(tr,te) in enumerate(folds(target.pt,5,SEED)):
        dev,test=target.iloc[tr],target.iloc[te];a,b=next(folds(dev.pt,3,SEED+f+1));ad,cal=dev.iloc[a],dev.iloc[b];pa=m.predict(ad)[:,-1];pc=m.predict(cal)[:,-1];pt=m.predict(test)[:,-1];ya,wa=truth(ad,H[-1],ad);yc,wc=truth(cal,H[-1],ad);y[te],wt[te]=truth(test,H[-1],ad)
        temp=temperature(pa,ya,wa);platt=fit_calibrator(pa,ya,wa,'platt');pred['zero_shot'][te]=pt;pred['Platt'][te]=platt(pt);pred['temperature'][te]=temp(pt)
        native=Model(ad,num,cat,H,.1,'coupled');pred['target_native'][te]=native.predict(test)[:,-1];del native
        xx=np.vstack([insert,sp_design.transform(ad)]);lab=np.r_[np.zeros(len(sp)),np.ones(len(ad))];dom=LogisticRegression(C=.1,max_iter=500).fit(xx,lab);del xx,lab
        def ratio(d0):return np.clip(np.exp(np.clip(dom.decision_function(sp_design.transform(d0)),-40,40))*len(sp)/len(ad),.1,10.)
        weights=ratio(sc);ess.append(weights.sum()**2/np.sum(weights**2));rad['weighted_source'][te]=WeightedRank(pscore,weights).get(.1,ratio(test));cut=float(np.median(platt(pa)));cp=platt(pc);tp=pred['Platt'][te];known=(wc>0)&~(cal.renal_tie.to_numpy()&(cal.time.to_numpy()<=H[-1]));scores=binary_scores(cp,yc,known)
        for side in (False,True):
            ii=(cp>cut)==side;jj=(tp>cut)==side;r=WeightedRank(scores[ii],np.ones(ii.sum())).get(.1,1.);rad['target_Mondrian'][te[jj]]=r;hist.append(int(ii.sum()))
        del ad,cal,dom;gc.collect()
    known=(wt>0)&~(target.renal_tie.to_numpy()&(target.time.to_numpy()<=H[-1]));out=comparison(pred,y,wt,target.pt,'zero_shot',500,False);out.update(source_people=len(s),shared_people_removed=shared,target_adapt_cal_split='2:1 within non-test target patients',source_weight_ESS_range=[min(ess),max(ess)],mondrian_calibration_counts=hist,sets={k:set_evaluation(pred['zero_shot' if k=='weighted_source' else 'Platt'],r,y,known) for k,r in rad.items()});del insert,sp,sc,s,target;gc.collect();return out
