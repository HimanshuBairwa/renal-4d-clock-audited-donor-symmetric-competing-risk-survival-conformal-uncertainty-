"""One landmark per graft; clinical features only from validated reports as of index."""
import numpy as np
import pandas as pd

CLOCK=['n_forms','history_years','report_age','last_gap','lag']
PHYS=['creat','slope','creat_age','n_creat','bmi','ef','fev','dial']
HLA=['mm_A','mm_B','mm_DR']


def as_of(visits,landmarks):
    cut=visits.key.map(landmarks);mask=visits.avail.le(cut)&visits.status_day.le(cut)&visits.avail.ge(visits.status_day)
    return visits.loc[mask].copy()


def build(v, *, transplant_day=None):
    # Default is the frozen first-available +365d analysis. Optional same-episode TX
    # origins must be verified in the same absolute day units as status_day.
    use=v.status_day.notna()
    if transplant_day is not None:
        if not isinstance(transplant_day,pd.Series) or not transplant_day.index.is_unique or transplant_day.index.hasnans:
            raise ValueError('one verified transplant day per episode required')
        tx=v.key.map(transplant_day); use &= np.isfinite(tx) & v.status_day.ge(tx)
    valid=v.loc[use].copy();last=valid.groupby('key').status_day.max()
    fail=valid[['fail_day','retx_day']].min(axis=1);fail=fail.where(fail<=valid.key.map(last)).groupby(valid.key).min()
    death=valid.status_day.where(valid.PX_STAT.eq('D')).groupby(valid.key).min();first_N=valid.status_day.where(valid.GRF_STAT.eq('N')).groupby(valid.key).min()
    first=valid.loc[valid.PX_STAT.eq('A')&valid.GRF_STAT.eq('Y')].groupby('key').avail.min().dropna()
    s=first+365. if transplant_day is None else transplant_day.reindex(first.index)+90.
    q=pd.DataFrame({'s':s,'last':last,'failure':fail,'death':death,'first_N':first_N}).loc[s.index].copy()
    q['tie']=q.failure.notna()&q.failure.eq(q.death);q['unresolved_N']=q.first_N.notna()&(q.failure.isna()|q.first_N.lt(q.failure))
    # Do not select survivors based on ambiguous reports AFTER the landmark. Censor at last prior supported status.
    bad=q.first_N.where(q.unresolved_N);before=valid.status_day.lt(valid.key.map(bad))&valid.GRF_STAT.eq('Y');last_y=valid.loc[before].groupby('key').status_day.max();q.loc[q.unresolved_N,'last']=last_y.reindex(q.index[q.unresolved_N]).fillna(-1.)
    q['end']=q[['last','failure','death']].min(axis=1);q['cause']=np.select([q.death.eq(q.end),q.failure.eq(q.end)],[2,1],default=0);q['duration']=q.end-q.s
    flow={'episodes_with_origin':len(q),'same_day_cause_ties':int(q.tie.sum()),'tie_policy':'death first: target is reported graft loss strictly before death on the calendar-day scale','undated_or_discordant_nonfunction':int(q.unresolved_N.sum()),'not_observed_beyond_index':int((q.duration<=0).sum())}
    q=q.loc[q.duration.gt(0)].copy();pre=as_of(valid,q.s);pre.sort_values(['key','status_day','avail','form'],inplace=True);pre=pre.drop_duplicates(['key','status_day'],keep='last')
    g=pre.groupby('key',sort=False);pre['last_gap']=g.status_day.diff();lastrow=pre.drop_duplicates('key',keep='last').set_index('key');lastrow=lastrow.loc[lastrow.PX_STAT.eq('A')&lastrow.GRF_STAT.eq('Y')]
    q=q.loc[q.index.intersection(lastrow.index)].copy();q['pt']=lastrow.pt;q['n_forms']=g.size();q['history_years']=(q.s-g.status_day.min())/365;q['report_age']=(q.s-lastrow.status_day)/365;q['last_gap']=lastrow.last_gap/365;q['lag']=lastrow.lag/365
    for k in ['bmi','ef','fev','dial']:q[k]=lastrow[k]
    labs=pre[pre.creat.notna()].copy();lg=labs.groupby('key',sort=False);labs['slope']=lg.creat.diff()/lg.status_day.diff()*365;latest=labs.drop_duplicates('key',keep='last').set_index('key');q['creat']=latest.creat;q['slope']=latest.slope;q['creat_age']=(q.s-latest.status_day)/365;q['n_creat']=lg.size();q['n_creat']=q.n_creat.fillna(0)
    assert (q.report_age>=0).all() and (q.duration>0).all() and not q.index.duplicated().any();flow.update(landmarks=len(q),people=q.pt.nunique(),graft_by365=int(((q.cause==1)&(q.duration<=365)).sum()),death_by365=int(((q.cause==2)&(q.duration<=365)).sum()),early_censor=int(((q.cause==0)&(q.duration<365)).sum()))
    return q.rename_axis('key').reset_index(),flow


def future_targets(v,land,horizons=((365,90),(730,120))):
    # Masked lab target; actual future interval is used ONLY to choose/describe the observation, never as input.
    q=land[land.creat.notna()].copy().set_index('key');v=v.loc[v.creat.notna()&v.status_day.notna()&v.avail.notna(),['key','status_day','avail','form','creat']].copy();v['s']=v.key.map(q.s);v['gap']=v.status_day-v.s;v['end']=v.key.map(q.end);v=v.loc[(v.gap>0)&(v.status_day<=v.end)];parts=[]
    for h,tol in horizons:
        w=v.loc[(v.gap-h).abs()<=tol].copy();w['dist']=(w.gap-h).abs();w=w.sort_values(['key','dist','status_day','avail','form']).drop_duplicates('key').set_index('key');a=q.loc[w.index].copy();a['target']=w.creat;a['observed_gap']=w.gap;a['planned_h']=h/365.;parts.append(a)
    return pd.concat(parts).rename_axis('key').reset_index()


def observed_gap_stress(visits):
    """One last observed form target per episode; query date supplied, no contemporaneous form or target features."""
    v=visits.loc[visits.status_day.notna()&visits.avail.notna()].copy()
    terminal=v[['fail_day','retx_day']].min(axis=1);terminal=np.fmin(terminal,v.status_day.where(v.PX_STAT.eq('D')));end=pd.Series(terminal,index=v.index).groupby(v.key).min();v=v.loc[v.key.map(end).isna()|v.status_day.lt(v.key.map(end))].copy()
    labs=v.loc[v.creat.notna()].sort_values(['key','status_day','avail','form']);target=labs.drop_duplicates('key',keep='last').set_index('key');pre=as_of(v,target.status_day-1).sort_values(['key','status_day','avail','form']).drop_duplicates(['key','status_day'],keep='last');g=pre.groupby('key');pre['last_gap']=g.status_day.diff()/365;last=pre.drop_duplicates('key',keep='last').set_index('key');x=last[['pt','bmi','ef','fev','dial','last_gap']].copy();x['n_forms']=g.size();x['history_years']=(last.status_day-g.status_day.min())/365;x['lag']=last.lag/365;x['report_age']=(target.status_day-last.status_day)/365
    a=pre.loc[pre.creat.notna()].copy();lg=a.groupby('key');a['slope']=lg.creat.diff()/lg.status_day.diff()*365;prev=a.drop_duplicates('key',keep='last').set_index('key');x['slope']=prev.slope;x['creat']=prev.creat;x['n_creat']=lg.size();x['creat_age']=0.;x['target']=target.creat;x['planned_h']=(target.status_day-prev.status_day)/365;x['observed_gap']=365*x.planned_h
    return x.loc[x.n_creat.ge(2)&x.history_years.ge(.5)&x.planned_h.between(1/365,5)].rename_axis('key').reset_index()
