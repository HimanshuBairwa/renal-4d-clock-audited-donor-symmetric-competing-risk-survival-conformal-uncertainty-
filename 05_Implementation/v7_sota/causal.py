from collections import Counter

import numpy as np
from sklearn.metrics import roc_auc_score

from v5_frontier.clinical_pilot import RateFit
from v6_pan_optn.contracts import fold_split, number
from v6_pan_optn.experiments import Scale, _binary_probability, cni_association, horizon_metrics
from v6_pan_optn.registry_inputs import clock_days
from v6_pan_optn.star_data import BASE, opaque_key, project

from .clocks import clock_gate
from .events import cause_payoff, daily_cif, day_records
from .sensitivity import binary_dvds, hajek_extrema, manski_use
from .sets import component_mean
from .survival import cause_scores, rates_to_daily


def composite_record(origin, baseline, death, visits, horizon, doubling):
    if not np.isfinite(origin) or not np.isfinite(baseline) or baseline<=0 or horizon<=0 or doubling<=1:
        raise ValueError('defined composite requires a verified pre-index baseline and fixed horizon')
    events, last = [], origin
    if np.isfinite(death) and origin<death<=origin+horizon:
        events.append((death,3))
    limit = death if np.isfinite(death) else np.inf
    for report, renal, lab_day, scr in visits:
        if origin<report<=min(origin+horizon,limit) and renal==1:
            events.append((report,1))
        if origin<lab_day<=min(origin+horizon,limit) and np.isfinite(scr) and scr>=doubling*baseline:
            events.append((lab_day,2))
        if renal==0 and np.isfinite(scr) and scr<doubling*baseline and origin<min(lab_day,report)<=min(limit,max(lab_day,report)):
            last = max(last,min(report,lab_day))
    if not events:
        return last-origin,0
    first = min(d for d,k in events)
    codes = {k for d,k in events if d==first}
    return first-origin,(next(iter(codes)) if len(codes)==1 else 4)


def cni_masks(reported,tac,csa,mtor,bela):
    return (reported & ((tac==1) ^ (csa==1)) & (mtor!=1) & (bela!=1),
            (tac!=1) & (csa!=1), reported & (tac==0) & (csa==0))


def cni_lab_date(measured,day,ready,measured_missing,*,visit_proxy):
    event = np.where(visit_proxy & measured_missing,day,measured)
    ok = np.isfinite(ready) & np.isfinite(day) & np.isfinite(event) & (day<=ready) & (event<=ready)
    return np.where(ok,event,np.nan)


def cni_measured_missing(export,th,forms):
    from v6_pan_optn.contracts import dates
    from v6_pan_optn.star_data import CHUNKS

    count = len(forms['episode'])
    start = 0
    missing = np.empty(count,bool)
    for frame in export.frames('THORACIC_FOLLOWUP_DATA.csv',['TRR_ID_CODE','PX_STAT_DATE','MEASUREMENT_DATE'],CHUNKS):
        stop = start+len(frame)
        sl = slice(start,stop)
        if (stop>count or not np.array_equal(opaque_key(frame.TRR_ID_CODE),th['uid'][forms['episode'][sl]])
                or not np.array_equal(dates(frame.PX_STAT_DATE),forms['day'][sl],equal_nan=True)):
            raise ValueError('measurement projection disagrees with locked follow-up ordering')
        missing[sl] = frame.MEASUREMENT_DATE.str.strip().isin(['','.']).to_numpy()
        start = stop
    if start!=count:
        raise ValueError('measurement projection has a different form count')
    return missing


_CONTROL_RANGES = {'AGE_DON':(0,110), 'BMI_DON_CALC':(8,100)}
_CONTROL_SOURCES = ('THORACIC_DATA','DECEASED_DONOR_DATA')


def cni_sources(export,th,registry):
    from .registry_inputs import _clock_fields
    from v6_pan_optn.star_data import numeric_key

    rules = {k:dict(v) for k,v in registry.get('donor_control_clocks',{}).items()}
    rule = registry['baseline_control_clock']
    selected = None
    if rule is not None:
        selected = (rule.get('source','THORACIC_DATA'),rule['value'])
        if not rule['exclusion'].strip():
            raise ValueError('the selected donor control needs an exclusion argument')
        rules.setdefault(selected[0],{})[selected[1]] = rule
    if not set(rules)<=set(_CONTROL_SOURCES) or any(not set(v)<=set(_CONTROL_RANGES) for v in rules.values()):
        raise ValueError('unknown donor control field or source')

    data, death = {}, None
    for table in _CONTROL_SOURCES:
        header = export.header(table+'.csv')
        is_thoracic = table=='THORACIC_DATA'
        spec = rules.get(table,{})
        fields = [name for name in _CONTROL_RANGES if name in header]
        if not set(spec)<=set(fields):
            raise ValueError('documented donor control field absent from registry source')
        clocks = {name:_clock_fields(r,header) for name,r in spec.items()}
        cols = ['DONOR_ID',*fields,*(c for pair in clocks.values() for c in pair)]
        if is_thoracic:
            cols += ['TRR_ID_CODE','DATA_TRANSPLANT','PSTATUS','PTIME']

        def parse(f):
            if is_thoracic:
                f = f[f.DATA_TRANSPLANT.eq('Y')]
            out = {name:number(f[name],*(spec[name].get('range',_CONTROL_RANGES[name]) if name in spec else _CONTROL_RANGES[name]))
                   for name in fields}
            out['donor'] = numeric_key(f.DONOR_ID)
            if is_thoracic:
                out.update(episode=opaque_key(f.TRR_ID_CODE),
                           death_gap=np.where(f.PSTATUS.eq('1'),number(f.PTIME,0,100_000),np.nan))
            for c in {c for pair in clocks.values() for c in pair}:
                out['clock_'+c] = clock_days(f[c])
            return out

        raw = project(export,table,list(dict.fromkeys(cols)),parse)
        if is_thoracic:
            if not np.array_equal(raw['episode'],th['uid']) or not np.array_equal(raw['donor'],th['donor']):
                raise ValueError('CNI source deviates from locked transplant or donor linkage')
            death = th['tx']+raw['death_gap']
            position = np.arange(len(death))
            linked = np.ones(len(death),bool)
        else:
            import pandas as pd

            keys, first, counts = np.unique(raw['donor'],return_index=True,return_counts=True)
            unique = (keys>0)&(counts==1)
            ix = pd.Index(keys[unique]).get_indexer(th['donor'])
            linked = ix>=0
            position = np.zeros(len(linked),int)
            position[linked] = first[unique][ix[linked]]
        data[table] = {}
        for name in _CONTROL_RANGES:
            vals = np.full(len(linked),np.nan,'f4')
            if name in fields:
                vals[linked] = raw[name][position[linked]]
            time = None
            if name in clocks:
                time = np.full((2,len(linked)),np.nan)
                for dest,c in zip(time,clocks[name]):
                    dest[linked] = raw['clock_'+c][position[linked]]
            data[table][name] = (name in fields,linked,vals,time)
    return death,data,selected


def primary_cni_inputs(export,th,forms,groups,folds,registry,*,visit_proxy=False,admission_only=False,sources=None):
    opts = registry['cni']
    death, raw_controls, selected = cni_sources(export,th,registry) if sources is None else sources
    e,day,ready = (forms[k] for k in ('episode','day','ready'))
    clocked = np.isfinite(ready) & np.isfinite(day) & (day<=ready)
    mono,none,explicit = cni_masks(*(forms[k] for k in ('reported','tac','csa','mtor','bela')))
    survivor = (groups[e]>=0)&forms['alive']&clocked&(~np.isfinite(death[e]) | (death[e]>ready))
    sick = survivor & mono
    strict_flag = (((forms['tac']==1)&(forms['csa']==0))|((forms['tac']==0)&(forms['csa']==1)))
    strict_flag &= (forms['mtor']==0)&(forms['bela']==0)
    h, age, ratio = opts['horizon_days'],opts['baseline_max_age_days'],opts['doubling_ratio']
    lab_day = cni_lab_date(forms['measured'],day,ready,forms['measured_missing'],visit_proxy=visit_proxy)
    valid_labs = np.isfinite(lab_day)&np.isfinite(forms['scr'])
    order = np.flatnonzero(clocked)
    order = order[np.lexsort((day[order],ready[order],e[order]))]
    breaks = np.flatnonzero(e[order[1:]]!=e[order[:-1]])+1
    kept, missing, prevalent, incident, incident_zero = [], [], [], [], []
    annual_450, annual_540 = [], []
    x, outcomes = [], []
    for block in np.split(order,breaks):
        if not len(block) or not sick[block].any():
            continue
        ep = e[block[0]]
        if not admission_only:
            labs = np.where(valid_labs[block],forms['scr'][block],np.nan)
            visits = list(zip(day[block],forms['report'][block],lab_day[block],labs))
        for j in block[sick[block]]:
            t = ready[j]
            earlier = block[ready[block]<t]
            valid_earlier = earlier[valid_labs[earlier]]
            if len(valid_earlier):
                min_age = float(t - lab_day[valid_earlier].max())
                if min_age <= 450.:
                    annual_450.append(j)
                if min_age <= 540.:
                    annual_540.append(j)
            ix = earlier[valid_labs[earlier]&(lab_day[earlier]>=t-age)]
            if not len(ix):
                missing.append(j)
                continue
            if (forms['report'][earlier]==1).any() or (forms['report'][block[ready[block]==t]]==1).any():
                prevalent.append(j)
                continue
            kept.append(j)
            b = earlier[ready[earlier]>=t-opts['incident_lookback_days']]
            if len(b) and np.all(none[earlier]):
                incident.append(j)
                if np.all(explicit[b]):
                    incident_zero.append(j)
            if not admission_only:
                prev = ix[np.argmax(lab_day[ix])]
                s = forms['scr'][prev]
                outcomes.append(composite_record(t,s,death[ep],visits,h,ratio))
                year = np.int64(t).astype('datetime64[D]').astype('datetime64[Y]').astype(int)+1970
                x.append([th['age'][ep],th['female'][ep],year,th['organ'][ep]==1,th['organ'][ep]==2,
                          s,th['bmi'][ep],t-th['tx'][ep],th['vad'][ep],th['dial'][ep],len(ix)])
    take = np.asarray(kept,int)
    row = e[take]
    arm = (forms['tac'][take]==1).astype('i1')
    inc = np.isin(take,incident)
    inc_zero = np.isin(take,incident_zero)

    def census(indices):
        s = e[np.asarray(indices,int)]
        return {'forms':len(s),'episodes':int(np.unique(s).size),'components':int(np.unique(groups[s]).size)}

    steps = dict(reported_exclusive=np.flatnonzero(mono),candidate=np.flatnonzero(sick),
                 explicit_zero_candidate=np.flatnonzero(survivor & strict_flag),no_pre_index_baseline=missing,
                 prevalent_renal_event=prevalent,admitted=take,incident_no_recorded_prior=incident,
                 incident_explicit_zero=incident_zero,
                 prior_baseline_within_450d=annual_450,prior_baseline_within_540d=annual_540)
    support = {}
    year = ready[take].astype('datetime64[D]').astype('datetime64[Y]').astype(int)+1970
    for label, strata in (('fold',folds[row]),('organ',th['organ'][row]),
                          ('era',np.digitize(year,registry['era_breaks']))):
        support[label] = {str(int(k)):{name:census(take[(strata==k)&(arm==a)]) for a,name in enumerate(('csa','tac'))}
                          for k in np.unique(strata)}
    control = np.full(len(take),np.nan)
    timing = {}
    for table, fields in raw_controls.items():
        timing[table] = {}
        for name,(present,linked,values,times) in fields.items():
            nonmissing = np.isfinite(values[row])
            verified = (None if times is None else nonmissing & clock_gate(times[0,row],times[1,row],ready[take]))
            timing[table][name] = {'column_present':present,'linked':int(linked[row].sum()),
                                   'nonmissing':int(nonmissing.sum()),
                                   'clock_eligible':None if verified is None else int(verified.sum()),
                                   'recorded_incident_eligible':None if verified is None else int((verified&inc).sum()),
                                   'explicit_zero_incident_eligible':None if verified is None else int((verified&inc_zero).sum())}
            if selected==(table,name) and verified is not None:
                good = verified & inc_zero
                control[good] = values[row[good]]
    audit = {'clock':'recorded_visit_date_sensitivity' if visit_proxy else 'measured_date',
             'admission':{k:census(v) for k,v in steps.items()},'overlap_before_fit':support,
             'admitted_arms':{name:census(take[arm==a]) for a,name in enumerate(('csa','tac'))},
             'donor_controls':timing,'candidate_verified_survivor_on_one_cni':int(sick.sum()),
             'admitted_index_survivors':len(row),'strict_baseline_control_available':int(np.isfinite(control).sum())}
    if admission_only:
        return None,audit
    observed = np.asarray(outcomes,float).reshape(-1,2)
    audit['no_verified_positive_followup'] = int(np.sum((observed[:,0]==0)&(observed[:,1]==0)))
    return {'x':np.asarray(x,'f4').reshape(-1,11),'group':groups[row],'fold':folds[row],
            'time':observed[:,0],'cause':observed[:,1].astype('i1'),'arm':arm,'baseline_control':control,
            'incident_control_eligible':inc_zero & np.isfinite(control),
            'control_name':None if selected is None else selected[1]},audit


def _sensitivity(scores,groups,gammas,seed,draws):
    comp = component_mean(np.stack(scores,axis=1),groups)
    centers = comp.mean(0)
    rng = np.random.default_rng(seed)
    runs = np.stack([np.mean(comp[rng.integers(len(comp),size=len(comp))],axis=0) for _ in range(draws)])
    radius = float(np.quantile(np.max(abs(runs-centers),axis=(1,2)),.95))
    result, tip = [],None
    for gamma,(lo,hi) in zip(gammas,centers):
        ordered = lo<=hi+1e-12
        result.append({'gamma':gamma,'lower':float(lo),'upper':float(hi),'ordered':bool(ordered),
                       'component_bootstrap_outer_band':[float(lo-radius),float(hi+radius)] if ordered else None})
        if ordered and lo<=0<=hi and tip is None:
            tip = gamma
    return {'curve':result,'grid_tipping_point':tip,'components':len(comp),
            'uncertainty':'descriptive fixed-fit component bootstrap; no finite-sample nuisance guarantee'}


def _policy_bounds(policy,reference,outcome,arm,e,mass,gamma):
    delta = np.asarray(policy)-np.asarray(reference)
    values = np.zeros(2)
    for a, p in enumerate((1-e,e)):
        choose = (arm==a)&(mass>0)
        if not choose.any():
            return None
        sign = 1 if a==1 else -1
        values += hajek_extrema(sign*delta[choose]*outcome[choose],p[choose],gamma,mass[choose])
    return values


CNI_CAUSES = ('chronic_dialysis_or_renal_tx','recorded_scr_doubling','death','same_day_unordered')


def cni_renal_categories(cause):
    status = np.asarray(cause)
    if not np.isin(status, [-1,0,1,2,3,4]).all():
        raise ValueError('unknown recorded CNI first-event category')
    # A terminal event without an earlier recorded renal event does not establish normal kidney function.
    category = np.take([-1,0,1,1,2,3],status.astype(int)+1)
    return category,np.where(status>=0,(status>0).astype(float),np.nan)


def _predict_cni(models,x,data,rows,opts,floor):
    h,k = opts['horizon_days'], opts['knots']
    z = np.empty((len(x),2))
    cause = np.empty((len(x),2,4))
    phi = np.full(len(x),np.nan)
    weight = np.zeros(len(x))
    r = day_records(data['time'][rows],data['cause'][rows],h)
    _, y = cni_renal_categories(r.cause)
    for arm,(event,censor) in enumerate(models):
        for start in range(0,len(x),256):
            end = min(start+256,len(x))
            take = slice(start,end)
            eta,cr = rates_to_daily(event.predict(x[take])),censor.predict(x[take])[:,:,0]
            R = type(r)(r.stop[take],r.last_complete[take],r.cause[take],r.upper[take])
            from .events import daily_cif
            _,cif = daily_cif(eta,k,[h])
            cause[take,arm,:4] = cif[:,0,:4]
            s,p,_,w,_ = cause_scores(eta,cr,R,k,h,(1,2,3,4),floor)
            z[take,arm] = np.clip(s,0.,1.)
            own = data['arm'][rows[take]]==arm
            phi[start+np.flatnonzero(own)] = p[own]
            weight[start+np.flatnonzero(own)] = w[own]
    return z,phi,weight,y,cause


def _incident_control_fold(data, proper, test, *, lo, hi):
    """Falsification on the linked and clock-verified incident subset, with its own nuisance fits."""
    from sklearn.linear_model import Ridge

    if 'incident_control_eligible' not in data:
        return None
    x, a, y = data['x'], data['arm'], data['baseline_control']
    eligible = data['incident_control_eligible'] & np.isfinite(y)
    p, t = (ix[eligible[ix]] for ix in (proper, test))
    if set(a[p]) != {0, 1} or set(a[t]) != {0, 1}:
        return None
    scale = Scale.fit(x[p])
    zp, zt = scale.transform(x[p]), scale.transform(x[t])
    ep, et = np.split(_binary_probability(zp, a[p], np.r_[zp, zt]), [len(p)])
    fit = (ep >= lo) & (ep <= hi)
    ev = (et >= lo) & (et <= hi)
    if set(a[p][fit]) != {0, 1} or set(a[t][ev]) != {0, 1}:
        return None
    mu = []
    for arm in (0, 1):
        use = fit & (a[p] == arm)
        mu.append(Ridge(alpha=4.).fit(zp[use], y[p[use]]).predict(zt[ev]))
    t, e = t[ev], et[ev]
    m0, m1 = mu
    score = m1-m0 + a[t]*(y[t]-m1)/e - (1-a[t])*(y[t]-m0)/(1-e)
    return t, score


def cni_study(data,secondary,legacy,registry,survival):
    opts = registry['cni']
    descriptive = cni_association(secondary,legacy) if secondary is not None else {'status':'blocked','reason':'no matched next-recorded-SCr intervals'}
    descriptive['target'] = 'next recorded SCr change in supported alive/captured visit intervals; joint assignment/capture assumptions; not causal post-death SCr'
    x,a,f,g = (data[k] for k in ('x','arm','fold','group'))
    primary = {'status':'blocked','reason':'insufficient held-out assignment and complete-day support',
               'all_admitted_index_survivors':len(x),'horizon_days':opts['horizon_days']}
    scores, policies, falsify = [],[],[]
    folds = Counter()
    lo,hi = legacy['cni_overlap_trim']
    for fold in range(legacy['folds']):
        p,cal,test = fold_split(f,fold,legacy['folds'])
        if not len(test) or not len(cal) or len(np.unique(a[p]))!=2:
            continue
        sc = Scale.fit(x[p]); e = _binary_probability(sc.transform(x[p]),a[p],sc.transform(x[np.r_[cal,test]]))
        models = []
        for arm in (0,1):
            i = p[a[p]==arm]
            if len(i)<legacy['cni_min_capture_per_arm'] or not (data['cause'][i]>0).any():
                break
            models.append(tuple(RateFit(x[i],data['time'][i],data['cause'][i],opts['knots'],codes,lam) for codes,lam in
                                [((1,2,3,4),survival['rate_penalties'][0]),((0,),survival['rate_penalties'][1])]))
        if len(models)!=2:
            continue
        rows = np.r_[cal,test]
        mean,phi,wt,y,cifs = _predict_cni(models,x[rows],data,rows,opts,survival['censor_floor'])
        has = (e>=lo)&(e<=hi)&np.isfinite(phi)
        pick,ev = has[:len(cal)],has[len(cal):]
        if not ev.any():
            continue
        ii, jj = np.flatnonzero(pick), len(cal)+np.flatnonzero(ev)
        margin = [None,*opts['policy_risk_margins']]
        reference = float(opts['reference_policy']=='tac')
        candidates = [np.full(len(rows),reference) if m is None else (mean[:,0]-mean[:,1]>m).astype(float) for m in margin]
        val = [_policy_bounds(c[ii],reference,y[ii],a[rows[ii]],e[ii],wt[ii],opts['policy_gamma']) for c in candidates]
        j = int(np.argmin([v[1] if v is not None else np.inf for v in val]))
        folds['policy_margin_'+str(margin[j])] += 1
        policies.append(np.c_[candidates[j][jj],a[rows[jj]],e[jj],wt[jj],y[jj]])
        scores.append((g[rows[jj]],phi[jj],a[rows[jj]],e[jj],mean[jj],wt[jj],cifs[jj],rows[jj]))
        falsification = _incident_control_fold(data, p, test, lo=lo, hi=hi)
        if falsification is not None and data.get('control_name') in _CONTROL_RANGES:
            subjects, score = falsification
            falsify.append((g[subjects], score))
    if scores:
        group,phi,arm,e,means,weight,cif,rows = [np.concatenate(chunks) for chunks in zip(*scores)]
        if set(arm)=={0,1}:
            values = []
            for gamma in opts['gamma_grid']:
                v = binary_dvds(phi,arm,e,means,gamma)
                values.append(np.c_[v[:,1,0]-v[:,0,1],v[:,1,1]-v[:,0,0]])
            policy,pa,pe,pw,py = np.concatenate(policies).T
            scope = ('repeated-landmark prevalent-regime association of recorded exclusive CNI; '
                     'composite includes renal events and death, not a sustained-regimen effect')
            primary = dict(primary,status='measured',scope=scope,supported_index_survivors=len(rows),
                           dvds=_sensitivity(values,group,opts['gamma_grid'],legacy['seed'],legacy['bootstraps']),
                           policy={'reference':opts['reference_policy'],'fitted_margin_folds':dict(folds),
                                   'regret_by_gamma':{str(gamma):None if (v:=_policy_bounds(policy,float(opts['reference_policy']=='tac'),py,pa,pe,pw,gamma)) is None
                                                      else v.tolist() for gamma in opts['gamma_grid']},
                                   'scope':'arm-normalized worst-case regret on overlap with fitted censor weights, not deployment safety'})
            primary.pop('reason')
            arm = arm.astype(int)
            obs = day_records(data['time'][rows],data['cause'][rows],opts['horizon_days'])
            categories, composite = cni_renal_categories(obs.cause)
            own_cif = cif[np.arange(len(rows)),arm]
            primary['composite_ipcw_365'] = horizon_metrics(np.nan_to_num(composite,nan=-1),own_cif.sum(1).clip(0.,1.),weight)
            primary['renal_first_event_categories'] = {'0':'verified event-free','1':'renal first event',
                '2':'recorded death without an earlier documented renal event','3':'unadjudicated same-day first events'}
            if np.any((categories==-1)&(weight>0.)):
                raise AssertionError('unresolved CNI status was assigned positive ascertainment weight')
            primary['cause_specific_ipcw'] = {name:horizon_metrics(np.nan_to_num(cause_payoff(obs,k),nan=-1),
                             own_cif[:,k-1],weight) for k,name in enumerate(CNI_CAUSES,1)}
    neg = {'status':'blocked','reason':'no documented strictly pre-index immutable donor control in both incident arms on support'}
    controls = {name:dict(neg) for name in _CONTROL_RANGES}
    if falsify:
        gg,dd = [np.concatenate(q) for q in zip(*falsify)]
        units = component_mean(dd,gg)
        rng = np.random.default_rng(legacy['seed'])
        draws = [rng.choice(units,len(units)).mean() for _ in range(legacy['bootstraps'])]
        ci = np.quantile(draws,[.025,.975]).tolist() if len(units)>1 else None
        neg = {'status':'measured','components':len(units),'adjusted_difference':float(units.mean()),'ci95':ci,
               'null_not_excluded':None if ci is None else ci[0]<=0.<=ci[1],
               'scope':'falsification on observed incident treatment and documented baseline control only; a null does not establish exchangeability'}
        if data.get('control_name') in controls:
            controls[data['control_name']] = neg
    return {'status':primary['status'],'primary_365_day_composite':primary,'secondary_next_recorded_scr':descriptive,
            'negative_control':neg,'prespecified_donor_controls':controls}


def recovery_study(study,legacy,opts):
    from .registry_inputs import admitted_blocks

    x = admitted_blocks('recovery',study)['donor']
    a, labels, g, f = study['binary'][:,0],study['binary'][:,1],study['group'],study['fold']
    y = np.where((a==1)&(labels>=0),labels,np.nan)
    kept = []
    lo,hi = legacy['recovery_overlap_trim']
    for fold in range(legacy['folds']):
        p,_,test = fold_split(f,fold,legacy['folds'])
        arm = p[a[p]==1]; known = arm[np.isfinite(y[arm])]
        if len(np.unique(a[p]))!=2 or len(known)<legacy['cni_min_capture_per_arm'] or not len(test):
            continue
        s = Scale.fit(x[p]); z,zt = s.transform(x[p]),s.transform(x[test])
        e = _binary_probability(z,a[p],zt)
        q = _binary_probability(s.transform(x[arm]),np.isfinite(y[arm]),zt)
        m = _binary_probability(s.transform(x[known]),y[known],zt)
        ok = (e>=lo)&(e<=hi)&(q>=lo)
        kept.append(np.c_[g[test][ok],a[test][ok],y[test][ok],e[ok],q[ok],m[ok]])
    result = {'status':'blocked','reason':'no supported measured use under recovery','manski_sample':manski_use(a,y)}
    if not kept or not any(len(k) for k in kept):
        return result
    group,arm,y,e,cap,mu = np.concatenate(kept).T
    if not np.isfinite(y).any() or set(arm)!={0,1}:
        return result
    # Within recovered candidates, model measurement capture before applying assignment sensitivity.
    phi = mu+np.where(np.isfinite(y),y-mu,0.)/cap
    candidates = [binary_dvds(phi,arm,e,np.c_[mu,mu],gamma)[:,1] for gamma in opts['gamma_grid']]
    out = _sensitivity(candidates,group,opts['gamma_grid'],legacy['seed'],legacy['bootstraps'])
    descriptive_reference = float(np.nanmean(y))
    out['observed_recovered_use_reference'] = descriptive_reference
    out['grid_tipping_point'] = next((r['gamma'] for r in out['curve'] if r['ordered'] and r['lower']<=descriptive_reference<=r['upper']),None)
    out['tipping_target'] = 'containment of the supported observed recovered-use rate, not a treatment-effect null'
    return {'status':'measured','manski_sample':result['manski_sample'],'dvds_overlap_hypothetical_use_mean':out,
            'overlap_candidates':len(group),'recovery_auc':float(roc_auc_score(arm,e)),
            'scope':'hypothetical use if recovered on supported overlap; no use outcome for non-recovery; modeled capture within recovery, not an ATE'}
