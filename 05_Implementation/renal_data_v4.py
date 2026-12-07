"""Derive a recorded renal endpoint from the thoracic release, never export forms or keys."""
import gc,zipfile
from pathlib import PurePosixPath
import numpy as np
import pandas as pd
from cohort_audit import ZIP,load,join_typing,_days
from landmark_builder import build,observed_gap_stress,future_targets
from dual_regime_forecaster import forecast_columns

CATS='DIAB DIAB_INSULIN_DEP IMMUNO_MAINT_MED ACUTE_REJ_EPI TRT_REJ HOSP_INF CORART'.split()
H=(365,1095,1825)


def flag_state(dial,rtx):
    a,b=np.asarray(dial),np.asarray(rtx);return (a=='Y')|(b=='Y'),(a=='N')&(b=='N')


def classify_forms(day,avail,s,end,yes):
    valid=np.isfinite(day)&np.isfinite(avail)&(avail>=day);return valid&(day<=s)&(avail<=s)&yes,valid&(day>s)&(day<=end)&yes


def adjudicate(s,end,tr_cause,first):
    s,end,orig,first=map(np.asarray,(s,end,tr_cause,first));comp=orig!=0;tie=comp&np.isfinite(first)&(first==end);es=np.isfinite(first)&((first<end)|((first==end)&~comp));t=np.where(es,first,end)-s
    if (t<=0).any():raise ValueError('non-forward renal clock')
    return t,np.where(es,1,np.where(comp,2,0)),tie


def phenotype(ef,fev):
    e,f=np.isfinite(ef),np.isfinite(fev);return np.select([e&~f,f&~e,e&f],['EF_only','FEV_only','both'],default='neither')


def cohort(with_labs=False):
    # The validated legacy core loader is released BEFORE streaming additional fields.
    v,h,source=load();q,flow=build(v);labs=None
    if with_labs:
        cs=list(dict.fromkeys(['pt','target',*forecast_columns()]));fixed=future_targets(v,q)[cs];gap=observed_gap_stress(v)[cs];labs=(fixed,gap);del fixed,gap
    del v;gc.collect();q=join_typing(q,h);del h;gc.collect();n=len(q);key=pd.Series(np.arange(n),index=q.key);index=q.s.to_numpy();end=q.end.to_numpy();prior=np.zeros(n,bool);negative=prior.copy();late=prior.copy();future=np.full(n,np.inf);last_assessment=index.copy();history=[]
    cols=['TRR_ID_CODE','TRR_FOL_ID_CODE','PX_STAT_DATE','VAL_DT_TRF','MEASUREMENT_DATE','CHRONIC_DIAL','RENAL_TX','CREAT',*CATS]
    with zipfile.ZipFile(ZIP) as z:
        member=next(k for k in z.namelist() if PurePosixPath(k).name=='THORACIC_FOLLOWUP_DATA.csv')
        with z.open(member) as f:
            for d in pd.read_csv(f,usecols=cols,keep_default_na=False,dtype=str,chunksize=25000):
                mapped=d.TRR_ID_CODE.map(key);d=d.loc[mapped.notna()].copy();ix=mapped.dropna().to_numpy(int);day=_days(d.PX_STAT_DATE,'%m/%d/%Y');val=_days(d.VAL_DT_TRF,'%d%b%Y:%H:%M:%S.%f');meas=_days(d.MEASUREMENT_DATE,'%m/%d/%Y');avail=np.fmax(np.maximum(day,val),meas);avail[~np.isfinite(day+val)]=np.nan
                yes,no=flag_state(d.CHRONIC_DIAL,d.RENAL_TX);pre,post=classify_forms(day,avail,index[ix],end[ix],np.ones(len(ix),bool));prior[ix[pre&yes]]=True;negative[ix[pre&no]]=True;late[ix[(day<=index[ix])&(avail>index[ix])&yes]]=True;np.minimum.at(future,ix[post&yes],day[post&yes]);np.maximum.at(last_assessment,ix[post&(yes|no)],day[post&(yes|no)])
                p=d.loc[pre,['TRR_FOL_ID_CODE','CREAT',*CATS]].copy();p['ix']=ix[pre];p['day']=day[pre];p['avail']=avail[pre];p['CREAT']=pd.to_numeric(p.CREAT,errors='coerce');p['CREAT']=p.CREAT.where((p.CREAT>0)&np.isfinite(p.CREAT));history.append(p);del d,p,mapped,day,val,meas,avail;gc.collect()
    hp=pd.concat(history,ignore_index=True);del history;gc.collect();hp=hp.sort_values(['ix','day','avail','TRR_FOL_ID_CODE']).drop_duplicates(['ix','day'],keep='last');g=hp.groupby('ix').CREAT;stats=g.agg(['max','std']);last=hp.drop_duplicates('ix',keep='last').set_index('ix');q['creat_max']=stats['max'].reindex(q.index);q['creat_sd']=stats['std'].reindex(q.index)
    for k in CATS:q[k]=last[k].reindex(q.index).fillna('').astype('category')
    del hp,g,last,stats;gc.collect();q['time'],q['event'],q['renal_tie']=adjudicate(index,end,q.cause,future);q['joint_negative']=negative;q['assessed_to']=last_assessment-index;q['phenotype']=phenotype(q.ef,q.fev);q=q.loc[~prior].reset_index(drop=True);ev=q.event==1
    flow={'source_sha256':source['sha256'],'thoracic_landmarks':n,'prior_positive_excluded':int(prior.sum()),'eligible_episodes':len(q),'people':q.pt.nunique(),'baseline_joint_negative':int(q.joint_negative.sum()),'without_joint_negative':int((~q.joint_negative).sum()),'late_reported_preindex_positive_not_used_for_eligibility':int((late&~prior).sum()),'ever_primary':int(ev.sum()),'ever_primary_people':q.loc[ev,'pt'].nunique(),'phenotypes':q.phenotype.value_counts().to_dict(),'horizons':{}}
    for h in H:
        case=ev&(q.time<=h);comp=(q.event==2)&(q.time<=h);ties=q.renal_tie&(q.time<=h);strict=q.joint_negative
        flow['horizons'][str(h)]={'primary_events':int(case.sum()),'competing':int(comp.sum()),'same_day_ties':int(ties.sum()),'if_ties_ESRD_first':int(case.sum()+ties.sum()),'early_censored':int(((q.event==0)&(q.time<h)).sum()),'documented_negative_events':int((strict&case).sum()),'insufficient_explicit_followup_by_horizon':int((~case&~comp&(q.assessed_to<h)).sum())}
    del key,index,end,prior,negative,late,future,last_assessment;gc.collect();return q,flow,labs
