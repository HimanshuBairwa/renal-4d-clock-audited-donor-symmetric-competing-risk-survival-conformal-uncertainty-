"""Separate horizon-specific diffusion and conformalized quantile regression for creatinine."""
import gc
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor as HGB
from clinical_v3 import _point_model,_point,_years
from cohort_audit import group_splits
from dual_regime_forecaster import forecast_columns
from v3_math import SEED,conformal_radius,coverage_stats,mean_ci,reduction

SPLITS=((.05,.05),(.03,.07),(.07,.03));CQR=tuple((q,l) for q in (.05,.10) for l in (7,15))


def rank(score,group,a):return conformal_radius(pd.Series(np.maximum(0,score)).groupby(np.asarray(group),sort=True).max().to_numpy(),a)


def tails(y,mu,s,g,a,b):return rank((mu-y)/s,g,a),rank((y-mu)/s,g,b)


def cqr_bounds(a,b,r):return np.maximum(0,np.minimum(a,b)-np.maximum(r,0)),np.maximum(0,np.maximum(a,b)+np.maximum(r,0))


def oof_point(d):
    o=np.full(len(d),np.nan)
    for a,b in group_splits(d.pt,3,SEED+20):
        m=_point_model(d.iloc[a]);o[b]=_point(m,d.iloc[b]);del m
    assert np.isfinite(o).all();return o


def scale(d,o,expo):
    h=_years(d)**expo;e=np.abs(d.target.to_numpy()-o)/h;pos=e[e>0];floor=max(1e-12,float(np.quantile(pos,.05))) if len(pos) else 1e-12
    fit=HGB(loss='absolute_error',max_iter=60,max_leaf_nodes=7,min_samples_leaf=65,learning_rate=.07,early_stopping=False,random_state=SEED).fit(d[forecast_columns()],np.log1p(e))
    return lambda z:(_years(z)**expo)*np.maximum(floor,np.expm1(fit.predict(z[forecast_columns()])))


def cqfit(d,q,leaves):
    cols=forecast_columns();models=[HGB(loss='quantile',quantile=u,max_iter=60,max_leaf_nodes=leaves,min_samples_leaf=65,learning_rate=.07,early_stopping=False,random_state=SEED).fit(d[cols],d.target) for u in (q,1-q)]
    return lambda z:cqr_bounds(*(m.predict(z[cols]) for m in models),0.)


def interval_score(y,l,u):return u-l+20*(np.maximum(l-y,0)+np.maximum(y-u,0))


def tune(d):
    # No final calibration patient participates here. Point errors for provisional scales
    # are cross-fitted again inside each training portion, not recycled from a larger fit.
    sl=np.zeros(len(SPLITS));cl=np.zeros(len(CQR))
    for a,b in group_splits(d.pt,3,SEED+22):
        t,v=d.iloc[a],d.iloc[b];o=oof_point(t);sm=scale(t,o,.5);st,sv=sm(t),sm(v);m=_point_model(t);mu=_point(m,v);y=v.target.to_numpy()
        for i,(al,ar) in enumerate(SPLITS):
            l,u=tails(t.target.to_numpy(),o,st,t.pt,al,ar);sl[i]+=reduction(interval_score(y,np.maximum(0,mu-l*sv),mu+u*sv),v.pt).sum()
        for i,(q,n) in enumerate(CQR):
            f=cqfit(t,q,n);l,u=f(v);cl[i]+=reduction(interval_score(y,l,u),v.pt).sum();del f
        del m,sm,o,st,sv,t,v;gc.collect()
    return SPLITS[int(np.argmin(sl))],CQR[int(np.argmin(cl))]


def analyze(frame,fixed):
    tr,te=next(group_splits(frame.pt,5,SEED));dev,test=frame.iloc[tr],frame.iloc[te];a,b=next(group_splits(dev.pt,4,SEED+19));proper,cal=dev.iloc[a],dev.iloc[b];o=oof_point(proper);point=_point_model(proper);base=scale(proper,o,1);pc,pt=_point(point,cal),_point(point,test);bc,bt=base(cal),base(test);del base,point;gc.collect();out={}
    for name in (['365','730'] if fixed else ['observed_gap']):
        def mask(d):return np.isclose(d.planned_h,float(name)/365) if fixed else np.ones(len(d),bool)
        pm,cm,tm=mask(proper),mask(cal),mask(test);d,c,t=proper.loc[pm],cal.loc[cm],test.loc[tm];yc=c.target.to_numpy();mc=pc[cm];y=t.target.to_numpy();mu=pt[tm];g=t.pt.to_numpy();e=np.abs(yc-mc);(al,ar),(q,leaves)=tune(d);f=scale(d,o[pm],.5);sc,st=f(c),f(t);del f;intervals={}
        for method,cs,ts in [('Fixed',np.ones(len(c)),np.ones(len(t))),('v3_local',bc[cm],bt[tm]),('diffusion',sc,st)]:
            r=rank(e/cs,c.pt,.1);intervals[method]=(np.maximum(0,mu-r*ts),mu+r*ts)
        lo,hi=tails(yc,mc,sc,c.pt,al,ar);intervals['asymmetric']=(np.maximum(0,mu-lo*st),mu+hi*st);fq=cqfit(d,q,leaves);l,u=fq(c);r=rank(np.maximum(l-yc,yc-u),c.pt,.1);intervals['CQR']=cqr_bounds(*fq(t),r);del fq
        ans={};width={};cov={}
        for k,(l,u) in intervals.items():
            hit=(l<=y)&(y<=u);width[k]=reduction(u-l,g);cov[k]=reduction(hit,g);ans[k]={'width':mean_ci(width[k],b=2000),'coverage':mean_ci(cov[k],b=2000),'simultaneous':coverage_stats(cov[k]==1)}
        paired={ref:{k:{'width':mean_ci(width[k]-width[ref],b=2000),'coverage':mean_ci(cov[k]-cov[ref],b=2000)} for k in ans if k!=ref} for ref in ['Fixed','v3_local']}
        out[name]={'methods':ans,'paired':paired,'proper_people_query':d.pt.nunique(),'cal_people':c.pt.nunique(),'test_people':t.pt.nunique(),'test_rows':len(t),'tail_alpha':[al,ar],'cqr_lower_quantile':q,'cqr_leaves':leaves};del d,c,t,intervals,sc,st;gc.collect()
    return out
