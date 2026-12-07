from collections import Counter
from dataclasses import dataclass
from hashlib import sha256
import json

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import roc_auc_score

from .contracts import assign_folds, fold_split
from .maths import CensorKM, component_max, component_rank, coverage_bounds, cqr_interval, cqr_score, horizon_status, trajectory


@dataclass(frozen=True)
class Scale:
    median: np.ndarray
    scale: np.ndarray

    @classmethod
    def fit(cls, x):
        obs = np.isfinite(x).any(0)
        middle = np.zeros(x.shape[1], 'f4')
        middle[obs] = np.nanmedian(x[:,obs],axis=0)
        filled = np.where(np.isfinite(x),x,middle)
        sd = filled.std(0,dtype=np.float64)
        return cls(middle,np.where(sd>1e-8,sd,1.).astype('f4'))

    def transform(self, x, donor_columns=0):
        seen = np.isfinite(x)
        z = np.clip((np.where(seen,x,self.median)-self.median)/self.scale,-12,12)
        d = donor_columns
        return np.concatenate((z[...,:d],~seen[...,:d],z[...,d:],~seen[...,d:]),axis=-1).astype('f4')


def horizon_metrics(y, p, w):
    keep = (y>=0)&(w>0)
    if not np.isfinite(p).all() or (w[y<0]!=0).any() or not np.isin(y,[-1,0,1]).all():
        raise ValueError('invalid held-out probabilities or missing labels have positive weight')
    obs_y, prob, weight = y[keep],p[keep],w[keep]
    delta = (obs_y-prob)**2
    total = weight.sum()
    return {'n':len(y),'cases':int((obs_y==1).sum()),'controls':int((obs_y==0).sum()),'unknown':int((y<0).sum()),
            'auc':float(roc_auc_score(obs_y,prob,sample_weight=weight)) if len(np.unique(obs_y))==2 else None,
            'ipcw_brier':float(weight@delta/len(y)) if total else None,
            'hajek_brier':float(weight@delta/total) if total else None,
            'effective_support':float(total**2/(weight@weight)) if total else 0.}


def _boosting_inputs(x,eval_x):
    keep = np.isfinite(x).any(0)
    if keep.any():
        return x[:,keep],eval_x[:,keep]
    return np.zeros((len(x),1)),np.zeros((len(eval_x),1))


def _class_models(x,z,y,weights,test_x,test_z):
    base = LogisticRegression(C=.3,max_iter=600).fit(z,y,sample_weight=weights)
    x,test_x = _boosting_inputs(x,test_x)
    nonlinear = HistGradientBoostingClassifier(max_iter=90,max_leaf_nodes=15,min_samples_leaf=25,l2_regularization=4.,
                                              early_stopping=False).fit(x,y,sample_weight=weights)
    return base.predict_proba(test_z)[:,1],nonlinear.predict_proba(test_x)[:,1]


def _lab_estimator(x,y,eval_x,config):
    x,eval_x = _boosting_inputs(x,eval_x)
    q = []
    for tau in (.05,.50,.95):
        model = HistGradientBoostingRegressor(loss='quantile',quantile=tau,max_iter=75,max_leaf_nodes=12,
                                             min_samples_leaf=25,l2_regularization=4.,early_stopping=False).fit(x,y)
        q.append(model.predict(eval_x))
    return np.sort(np.column_stack(q),axis=1)


def _lab_bands(q_cal,q_test,y_cal,g_cal,config):
    lo,hi = config['lab_support_mg_dl']
    low_limit,upper_limit = config['lab_scale_limits']
    r0 = component_rank(np.abs(y_cal-q_cal[:,1]),g_cal,config['alpha'])
    fixed = cqr_interval(q_test[:,1],q_test[:,1],np.ones(len(q_test)),r0,(lo,hi))
    def scale(q):
        return np.clip(np.sqrt(q[:,2]-q[:,0]+.1),low_limit,upper_limit)
    r1 = component_rank(cqr_score(q_cal[:,0],q_cal[:,2],y_cal,scale(q_cal)),g_cal,config['alpha'])
    cqr = cqr_interval(q_test[:,0],q_test[:,2],scale(q_test),r1,(lo,hi))
    return fixed,cqr,r0,r1


def _lab_metrics(y,g,lo,hi):
    observe = np.isfinite(y)
    if not observe.any():
        return {'status':'blocked','reason':'no observed samples'}
    y,g,lo,hi = (a[observe] for a in (y,g,lo,hi))
    miss = (y<lo)|(y>hi)
    lo_last,hi_last = (float(np.min(lo)),float(np.max(hi)))
    return {'n':len(y),'covered':int((~miss).sum()),'coverage':float(np.mean(~miss)),
            'n_components':int(len(np.unique(g))),'covered_components':int((component_max(miss.astype(float),g)==0).sum()),
            'width_mg_dl':float((hi-lo).mean()),'min_lower':lo_last,'max_upper':hi_last}


def _record_lab(buffer,key,i,y,g,one,two):
    new = np.column_stack((y,g,one[0],one[1],two[0],two[1]))
    buffer.setdefault(key,[]).append(new)


def _paired_lab(buffer,config):
    out = {}
    for k,rows in buffer.items():
        z = np.concatenate(rows)
        y,g,l0,u0,l1,u1 = z.T
        u,inv,n = np.unique(g,return_inverse=True,return_counts=True)
        group_delta = np.bincount(inv,weights=(u1-l1)-(u0-l0))/n
        rng = np.random.default_rng(config['seed']+len(u))
        diffs = [rng.choice(group_delta,len(group_delta)).mean() for _ in range(config['bootstraps'])]
        out[k] = {'fixed':_lab_metrics(y,g,l0,u0),'cqr':_lab_metrics(y,g,l1,u1),
                  'component_macro_width_delta_ci95':[float(a) for a in np.quantile(diffs,[.025,.975])]}
    return out


def _risk_fold(study, proper, test, x, z, folds, t, d, horizons, config, rates, knots):
    ok = d[proper]>=0
    observed = proper[ok]
    if not len(observed) or not len(test):
        return {}
    km = CensorKM.fit(t[observed],d[observed])
    out = {}
    for h in horizons:
        if km.at(h)<config['censor_min_support']:
            continue
        ya,wa = horizon_status(t[observed],d[observed],h,km)
        yb, wb = horizon_status(t[test],d[test],h,km)
        known = ya>=0
        if len(np.unique(ya[known]))!=2:
            continue
        tr = observed[known]
        a,b = _class_models(x[tr],z.transform(x[tr]),ya[known],wa[known],x[test],z.transform(x[test]))
        cols = [yb,wb,a,b]
        if rates is not None:
            _,cif = trajectory(rates,knots,[h])
            cols.append(cif[:,0,0])
        out[h] = np.column_stack(cols)
    return out


def _pair_accuracy(pair,y,prob):
    j = np.flatnonzero(pair>=0)
    j = j[np.argsort(pair[j],kind='stable')]
    if len(j)%2 or not np.array_equal(pair[j[::2]],pair[j[1::2]]):
        raise ValueError('discordant pair evaluation received separated mates')
    a,b = j[::2],j[1::2]
    ok = np.isfinite(prob[a])&np.isfinite(prob[b])&(y[a]>=0)&(y[b]>=0)&(y[a]!=y[b])
    diff = (prob[a[ok]]-prob[b[ok]])*(y[a[ok]]-y[b[ok]])
    return {'discordant_pairs':len(diff),'accuracy':float(np.mean((diff>0)+.5*(diff==0))) if len(diff) else None}


def _collect_metrics(study,template,store,arms,config):
    lab,risk,bin_,notes = store
    n = len(study['group'])
    out = dict(template,lab_intervals=_paired_lab(lab,config),risk={},binary={},support_notes=dict(notes))
    for h,blocks in risk.items():
        x = np.concatenate(blocks)
        v = {name:horizon_metrics(x[:,0],x[:,i],x[:,1]) for i,name in enumerate(arms,2)}
        out['risk'][str(h)] = dict(v,folds=len(blocks))
    for j,blocks in bin_.items():
        i = np.concatenate([a for a,_ in blocks])
        p = np.concatenate([a for _,a in blocks])
        y = study['binary'][:,j]
        v = {}
        for k,name in enumerate(arms):
            v[name] = horizon_metrics(y[i],p[:,k],np.ones(len(i)))
            if (study['pair']>=0).any():
                full = np.full(n,np.nan)
                full[i] = p[:,k]
                v[name]['mate_evaluation'] = _pair_accuracy(study['pair'],y,full)
        out['binary'][f'endpoint{j+1}'] = v
    return out


def _seed_mean(seed_runs):
    all_metrics = [r['metrics'] for r in seed_runs]
    def mean(values):
        v = [x for x in values if x is not None]
        return float(np.mean(v)) if v else None
    out = {}
    for section in ('risk','binary','lab_intervals'):
        arm = 'cqr' if section=='lab_intervals' else 'neural'
        fields = ('width_mg_dl','coverage') if arm=='cqr' else ('auc','ipcw_brier','hajek_brier')
        out[section] = {endpoint:{k:mean([m[section][endpoint][arm].get(k) for m in all_metrics]) for k in fields}
                        for endpoint in all_metrics[0][section]}
    return out


def _sequence_support(study,proper,required):
    if 'seq_offsets' not in study:
        if required:
            raise ValueError('required thoracic sequence arrays are absent')
        return None,(0,0)
    count = np.diff(study['seq_offsets'])
    obs = np.isin(np.arange(len(count)),proper)
    keep = np.repeat(obs,count)
    if required and not keep.any():
        raise ValueError('no eligible sequence tokens in a proper-training fold')
    return keep,(int(keep.sum()),int(np.sum(obs&(count>0))))


def evaluate(study,config,knots,horizons,*,gpu=None,require_history=False):
    x,g,f,t,d,yb,yl = [study[s] for s in ('x','group','fold','time','cause','binary','lab')]
    template = {'status':'measured','n':len(g),'components':int(len(np.unique(g))),'labelled_survival':int((d>=0).sum()),
                'source_events':int((d==1).sum()),'competing_events':int((d==2).sum()),'fold_sizes':np.bincount(f,minlength=config['folds']).tolist()}
    def store():
        return {},{},{},Counter()
    base = store()
    if gpu is None:
        seeds = ()
    else:
        folder,provenance,device,bf16,seeds,n_donor,ncauses = gpu
    neural = {s:store() for s in seeds}
    if neural:
        neural['ensemble'] = store()
    for fold in range(config['folds']):
        proper,cal,test = fold_split(f,fold,config['folds'])
        if min(len(proper),len(cal),len(test))==0:
            raise ValueError('empty proper, calibration or test fold')
        train_tokens,seq_counts = _sequence_support(study,proper,require_history)
        if train_tokens is not None:
            base[3][f'fold{fold+1}_proper_sequence_tokens'],base[3][f'fold{fold+1}_proper_sequence_cases'] = seq_counts
        scaler = Scale.fit(x[proper])
        known = d[test]>=0
        tt = test[known]
        risks = _risk_fold(study,proper,tt,x,scaler,f,t,d,horizons,config,None,knots)
        for h,value in risks.items():
            base[1].setdefault(h,[]).append(value)
        binaries = {}
        for j in range(yb.shape[1]):
            r,u = proper[yb[proper,j]>=0],yb[test,j]>=0
            if len(np.unique(yb[r,j]))<2 or not u.any():
                base[3]['binary_fold_no_class_support'] += 1
                continue
            hits = test[u]
            a,b = _class_models(x[r],scaler.transform(x[r]),yb[r,j],np.ones(len(r)),x[hits],scaler.transform(x[hits]))
            base[2].setdefault(j,[]).append((hits,np.c_[a,b]))
            binaries[j] = (u,hits)
        lab = {}
        for j in range(yl.shape[1]):
            yp,ya,ye = yl[proper,j],yl[cal,j],yl[test,j]
            a,b,c = np.isfinite(yp),np.isfinite(ya),np.isfinite(ye)
            if a.sum()<30 or not c.any():
                base[3]['lab_fold_no_observation_support'] += 1
                continue
            eval_x = np.concatenate((x[cal[b]],x[test[c]]))
            q = _lab_estimator(x[proper[a]],yp[a],eval_x,config)
            fixed,hs,_,r1 = _lab_bands(q[:b.sum()],q[b.sum():],ya[b],g[cal[b]],config)
            name = f'lab{j+1}'
            _record_lab(base[0],name,test[c],ye[c],g[test[c]],fixed,hs)
            base[3]['full_support_calibration_ranks'] += int(not np.isfinite(r1))
            lab[j] = (ya[b],g[cal[b]],ye[c],g[test[c]],b,c,fixed)
        if not seeds:
            continue
        from .torch_engine import fit_predict
        if not np.isin(d[proper],np.arange(-1,ncauses+1)).all():
            raise ValueError('proper-training cause outside the locked endpoint definition')
        hist = Scale.fit(study['seq_values'][train_tokens]) if seq_counts[0] else None
        predict = np.r_[cal,test]
        preds = {}
        timepoints = list(risks)
        for seed in seeds:
            part = sha256(json.dumps([provenance,seed,fold,knots,ncauses],sort_keys=True).encode()+proper.astype('<i8').tobytes()).hexdigest()
            rates,p,q = fit_predict(study,proper,predict,scaler,knots,ncauses,n_donor,config['torch'],seed,
                                    folder/f'{seed}-{fold}.pt',part,device,bf16,history_scaler=hist)
            cif = trajectory(rates[len(cal):][known],knots,timepoints)[1][...,0] if timepoints else np.empty((len(tt),0))
            preds[seed] = (cif,p[len(cal):],q)
            del rates
        preds['ensemble'] = tuple(np.mean([preds[s][j] for s in seeds],axis=0) for j in range(3))
        for arm,(cif,p,q) in preds.items():
            ls,rs,bs,notes = neural[arm]
            for j,h in enumerate(timepoints):
                rs.setdefault(h,[]).append(np.c_[risks[h][:,:2],cif[:,j]])
            for j,(valid,i) in binaries.items():
                bs.setdefault(j,[]).append((i,p[valid,j:j+1]))
            for j,(yc,gc,yt,gt,ic,it,fixed) in lab.items():
                qc,qt = q[:len(cal),j][ic],q[len(cal):,j][it]
                _,interval,_,rank = _lab_bands(qc,qt,yc,gc,config)
                _record_lab(ls,f'lab{j+1}',test[it],yt,gt,fixed,interval)
                notes['full_support_calibration_ranks'] += int(not np.isfinite(rank))
            for k,v in base[3].items():
                if k.endswith('support'):
                    notes[k] = v
    comparators = _collect_metrics(study,template,base,('ridge','boost'),config)
    if not seeds:
        return comparators
    seed_runs = [{'seed':s,'metrics':_collect_metrics(study,template,neural[s],('neural',),config)} for s in seeds]
    return {'status':'measured','n':len(g),'components':template['components'],'comparators':comparators,
            'seed_runs':seed_runs,'seed_mean':_seed_mean(seed_runs),
            'ensemble':_collect_metrics(study,template,neural['ensemble'],('neural',),config)}


def uae_benchmark(data,config):
    from v5_frontier.clinical_pilot import RateFit, censor_cap, censor_survival, risk_time
    from v5_frontier.conformal import augmented_failure
    g = np.unique(data.groups,return_inverse=True)[1]
    t,d,x = data.time,data.cause,data.x
    k = config['uae_knots']
    f = assign_folds(g,np.zeros(len(g)),config['seed'],config['folds'])
    model = {'x':x,'group':g,'fold':f,'time':t,'cause':d,'binary':np.empty((len(g),0)),
             'lab':np.empty((len(g),0)),'pair':np.full(len(g),-1)}
    out = evaluate(model,config,k,[24,60])
    out.update(source_sha256=data.digest, unit='months', source_people=data.audit['source_people'] if hasattr(data,'audit') else len(g)+6)
    by = {name:np.zeros(len(g)) for name in ('proxy','augmented')}
    chosen = Counter()
    for fold in range(config['folds']):
        p,a,b = fold_split(f,fold,config['folds'])
        fm = RateFit(x[p],t[p],d[p],k,(1,),.03)
        cm = RateFit(x[p],t[p],d[p],k,(0,),.08)
        r0,r1 = (fm.predict(x[i]) for i in (a,b))
        c0,c1 = (cm.predict(x[i])[:,:,0] for i in (a,b))
        alpha = config['alpha']
        r_a,r_test = risk_time(r0,k,alpha),risk_time(r1,k,alpha)
        radius = component_rank(r_a-np.minimum(t[a],k[-1]),g[a],alpha)
        by['proxy'][b] = np.clip(r_test-radius,0,k[-1])
        cap_a,cap_b = (censor_cap(c,k,config['censor_min_support']) for c in (c0,c1))
        fmax = 0.
        for scale in (.25,.5,1.,1.5,2.,3.):
            candidate = np.minimum(scale*r_a,cap_a)
            if np.mean(augmented_failure(r0,c0,k,t[a],d[a],candidate,1))>alpha:
                break
            fmax=scale
        chosen[str(fmax)] += 1
        by['augmented'][b] = np.minimum(fmax*r_test,cap_b)
    out['lower_time'] = {name:{'mean_months':float(q.mean()),'coverage_bounds':list(coverage_bounds(t,d,q)),
                              'informative':int((q>0).sum())} for name,q in by.items()}
    out['lower_time']['augmented_factor_counts'] = dict(chosen)
    return out


def thoracic_transfer(study,config):
    x,g,f,domain,lab = [study[k] for k in ('x','group','fold','stratum','lab')]
    x = x[:,:-4]
    out = []
    folds = Counter()
    for fold in range(config['folds']):
        proper,cal,test = fold_split(f,fold,config['folds'])
        observed = np.isfinite(lab[:,0])
        src = proper[observed[proper]&(domain[proper]==1)]
        aa = cal[observed[cal]&(domain[cal]==1)]
        ab = cal[observed[cal]&(domain[cal]==2)]
        ev = test[observed[test]&(domain[test]==2)]
        if len(src)<30 or not len(ev):
            continue
        q = _lab_estimator(x[src],lab[src,0],x[np.r_[aa,ab,ev]],config)
        qa,qb,qt = np.split(q,[len(aa),len(aa)+len(ab)])
        _,one,_,r1 = _lab_bands(qa,qt,lab[aa,0],g[aa],config)
        _,two,_,r2 = _lab_bands(qb,qt,lab[ab,0],g[ab],config)
        out.append(np.column_stack([lab[ev,0],g[ev],*one,*two]))
        folds['evaluated']+=1
        folds['target_full_support']+=int(not np.isfinite(r2))
        folds['source_full_support']+=int(not np.isfinite(r1))
    if not out:
        return {'status':'blocked','reason':'no class-supported source folds with observed FEV-only targets'}
    y,g,l0,u0,l1,u1 = np.concatenate(out).T
    return {'status':'measured','folds':dict(folds),'source_calibrated':_lab_metrics(y,g,l0,u0),
            'target_calibrated':_lab_metrics(y,g,l1,u1),'scope':'recorded day-730 lab transfer, not random treatment or arbitrary-shift validity'}


def augmented_arm(y,arm,p,q,m):
    y,arm,p,q,m = map(np.asarray,(y,arm,p,q,m))
    if np.any(p<=0) or np.any(q<=0):
        raise ValueError('augmentation needs positive assignment and recording probabilities')
    residual = np.where(arm&np.isfinite(y),y-m,0.)
    return m + residual/(p*q)


def manski_binary(outcome):
    y = np.asarray(outcome,float)
    if not len(y) or not np.isin(y[np.isfinite(y)],[0,1]).all():
        raise ValueError('expected nonempty binary or missing outcome')
    return float(np.mean(y==1)),float(np.mean(y!=0))


def _binary_probability(x,y,x_test):
    vals = np.unique(y)
    if len(vals)==1:
        return np.full(len(x_test),float(vals[0]))
    return LogisticRegression(C=.3,max_iter=600).fit(x,y).predict_proba(x_test)[:,1]


def cni_association(study,config):
    x,f,y,a = study['x'],study['fold'],study['lab'][:,0],study['binary'][:,0]
    lo,hi = config['cni_overlap_trim']
    era = np.digitize(x[:,2],config['cni_era_breaks'])
    measured = np.isfinite(y)
    minimum = config['cni_min_capture_per_arm']
    keep_scores = []
    for fold in range(config['folds']):
        proper,_,test = fold_split(f,fold,config['folds'])
        if any(((a[proper]==j)&measured[proper]).sum()<minimum for j in (0,1)):
            continue
        z = Scale.fit(x[proper])
        z0,z1 = z.transform(x[proper]),z.transform(x[test])
        p = _binary_probability(z0,a[proper],z1)
        q,m = [],[]
        for j in (0,1):
            arm = a[proper]==j
            obs = arm&measured[proper]
            q.append(_binary_probability(z0[arm],measured[proper][arm],z1))
            m.append(np.clip(Ridge(alpha=4.).fit(z0[obs],y[proper][obs]).predict(z1),-25.,25.))
        ok = (p>=lo)&(p<=hi)&(np.minimum(*q)>=config['cni_capture_floor'])
        i = test[ok]
        keep_scores.append(np.column_stack([a[i],y[i],p[ok],q[0][ok],q[1][ok],m[0][ok],m[1][ok],era[i]]))
    if not keep_scores or not any(len(v) for v in keep_scores):
        return {'status':'blocked','reason':'no held-out exposure and measurement overlap'}
    a1,y1,p,q0,q1,m0,m1,e1 = np.concatenate(keep_scores).T

    def compare(part):
        arms = {}
        for j,name,prob,q,m in ((0,'csa',1-p,q0,m0),(1,'tac',p,q1,m1)):
            target = part&(a1==j)
            use = target&np.isfinite(y1)
            w = 1./(prob[use]*q[use])
            if len(w)<minimum:
                return None
            mu = augmented_arm(y1[part],a1[part]==j,prob[part],q[part],m[part])
            arms[name] = {'eligible_intervals':int(target.sum()),'lab_observed':len(w),'effective_support':float(w.sum()**2/(w@w)),
                          'ipw_mean_next_scr_change':float(np.average(y1[use],weights=w)),
                          'aiptw_mean_next_scr_change':float(mu.mean())}
        return {'arms':arms,'adjusted_tac_minus_csa':arms['tac']['aiptw_mean_next_scr_change']-arms['csa']['aiptw_mean_next_scr_change']}

    pooled = compare(np.ones(len(a1),bool))
    if pooled is None:
        return {'status':'blocked','reason':'too few measured labs in one arm after overlap restriction'}
    return {'status':'measured','n_candidate_intervals':len(a),'n_overlap_intervals':len(a1),
            'era_comparisons':{str(int(k)):compare(e1==k) for k in np.unique(e1)},**pooled,
            'scope':'cross-fitted AIPTW next-visit association with treatment, capture and outcome nuisances; not a sustained-regimen effect'}


def recovery_model(study,config):
    x,f,labels = (study[k] for k in ('x','fold','binary'))
    a = labels[:,0]
    y = np.where((a==1)&(labels[:,1]>=0),labels[:,1],np.nan)
    complete = np.isfinite(x).all(1)
    p,q = np.full(len(a),np.nan),np.full(len(a),np.nan)
    for fold in range(config['folds']):
        fit,_,ev = fold_split(f,fold,config['folds'])
        tr,te = fit[complete[fit]],ev[complete[ev]]
        if not len(te) or len(np.unique(a[tr]))<2:
            continue
        recovered = a[tr]==1
        scal = Scale.fit(x[tr])
        z0,z1 = scal.transform(x[tr]),scal.transform(x[te])
        p[te] = _binary_probability(z0,a[tr],z1)
        q[te] = _binary_probability(z0[recovered],np.isfinite(y[tr][recovered]),z1)
    known = np.isfinite(p)
    lo,hi = config['recovery_overlap_trim']
    support = known&(p>=lo)&(p<=hi)&(q>=lo)
    obs = support&np.isfinite(y)
    lower,upper = manski_binary(y)
    out = {'n':len(a),'n_common_complete':int(complete.sum()),'n_scored':int(known.sum()),
           'n_overlap':int(support.sum()),'n_observed_overlap':int(obs.sum()),
           'lower':lower,'upper':upper,'recovery_auc':None,'ipw_overlap_use':None,'effective_support':None,
           'ipw_sensitivity_lower':None,'ipw_sensitivity_upper':None}
    if len(np.unique(a[known]))==2:
        out['recovery_auc'] = float(roc_auc_score(a[known],p[known]))
    if obs.any():
        w = 1./(p[obs]*q[obs])
        mu = float(np.average(y[obs],weights=w))
        outside = y[~support]
        out.update(ipw_overlap_use=mu,effective_support=float(w.sum()**2/(w@w)),
                   ipw_sensitivity_lower=float((mu*support.sum()+(outside==1).sum())/len(y)),
                   ipw_sensitivity_upper=float((mu*support.sum()+(outside!=0).sum())/len(y)))
    return out
