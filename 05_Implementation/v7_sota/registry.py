from collections import Counter, defaultdict
from copy import deepcopy
from dataclasses import dataclass, replace
from hashlib import sha256
from itertools import combinations
from math import comb
import gc
from pathlib import Path

import numpy as np
from scipy.special import expit

from v5_frontier.clinical_pilot import RateFit
from v6_pan_optn.contracts import fold_split
from v6_pan_optn.experiments import (Scale, _class_models, _lab_bands, _lab_estimator, _pair_accuracy, _risk_fold,
                                    horizon_metrics, recovery_model, thoracic_transfer)
from v6_pan_optn.maths import CensorKM, horizon_status
from v8_renal.ablation import ARMS, arm_config, arm_families, paired_arms
from v8_renal.lanes import FoldLock, RENAL_TRAIN, approved_private_root, unsynced_path
from v8_renal.paired import merge_auc_runs, paired_component_delta, sorted_auc_runs

from .causal import cni_study, recovery_study
from .events import day_records, daily_cif
from .registry_inputs import admitted_blocks, feature_view
from .release import FAMILIES, ROOT
from .sensitivity import nephron_falsification
from .sets import component_max, component_mean, cqr, gaussian_mixture
from .survival import censor_grid, rates_to_daily, restricted_distribution, summary, survival_calibration, survival_candidates, survival_evaluate
from .training import (PreparedScoringInput, fit_joint, horizon_categories, joint_model_spec, load_scoring_model,
                       mate_category, predict, prepare_scoring_input, training_identity)


def _intervals(q, a, y, g, ncal, alpha, support):
    cal, te = np.isfinite(y[:ncal]), np.isfinite(y[ncal:])
    _,b = np.split(a,[ncal])
    q0,q1 = np.split(q,[ncal])
    logged = a.ndim==2
    y0,supp = (np.log1p(y),np.log1p(support)) if logged else (y,support)
    result = [cqr(q0[cal][:,[0,2]],y0[:ncal][cal],g[:ncal][cal],a[:ncal][cal],q1[te][:,[0,2]],b[te],alpha,supp,signed)
              for signed in (False,True)]
    if not logged:
        return result
    start = np.expm1(q1[te,2])-np.expm1(q1[te,0])
    out = []
    for r in result:
        raw = np.expm1(np.minimum(r.raw,700.))
        bounds = np.expm1(np.minimum(r.bounds,700.))
        shift = raw[:,1]-raw[:,0]-start if np.isfinite(r.rank) else np.full(len(start),np.inf)
        out.append(replace(r,bounds=bounds,raw=raw,shift=shift,initial_width=start))
    return out


@dataclass(frozen=True)
class CscBands:
    bounds: np.ndarray
    tier: np.ndarray
    fallback_tiers: tuple[int, ...]
    width_multiplier: float | None


def csc_cqr(q_cal, y_cal, cal_group, cal_scale, cal_axis, q_test, test_scale, test_axis, proper_axis,
            alpha, support, *, min_components, tier_quantiles):
    """Mondrian component-max CQR on a proper-only covariate tier map."""
    q_cal, y_cal, cal_group, cal_scale, cal_axis, q_test, test_scale, test_axis, proper_axis = map(
        np.asarray, (q_cal, y_cal, cal_group, cal_scale, cal_axis, q_test, test_scale, test_axis, proper_axis))
    if (cal_axis.shape != y_cal.shape or test_axis.shape != (len(q_test),) or proper_axis.ndim != 1
            or min_components < 1 or not all(0. < q < 1. for q in tier_quantiles)):
        raise ValueError('invalid disjoint tier calibration inputs')
    good = proper_axis[np.isfinite(proper_axis)]
    cuts = np.unique(np.quantile(good, tier_quantiles)) if len(good) else np.empty(0)
    cuts = cuts[cuts < good.max()] if len(good) else cuts

    def tier(values):
        return np.where(np.isfinite(values), np.searchsorted(cuts, values, side='left'), -1)

    ci, ti = tier(cal_axis), tier(test_axis)
    pooled = cqr(q_cal, y_cal, cal_group, cal_scale, q_test, test_scale, alpha, support, False).bounds
    bounds = pooled.copy()
    fallback = []
    for j in np.unique(ti):
        a, b = ci == j, ti == j
        if not len(cuts) or j < 0 or np.unique(cal_group[a]).size < min_components:
            fallback.append(int(j))
            continue
        bands = cqr(q_cal[a], y_cal[a], cal_group[a], cal_scale[a], q_test[b], test_scale[b], alpha, support, False)
        if not np.isfinite(bands.rank):
            fallback.append(int(j))
        else:
            bounds[b] = bands.bounds
    pw = np.maximum(0., pooled[:, 1]-pooled[:, 0]).sum()
    cw = np.maximum(0., bounds[:, 1]-bounds[:, 0]).sum()
    return CscBands(bounds, ti, tuple(fallback), float(cw / pw) if pw > 0. else None)


def _coverage_width(y,g,bounds):
    w = np.maximum(0,bounds[:,1]-bounds[:,0])
    hit = (bounds[:,0]<=y)&(y<=bounds[:,1])
    return {'observations':len(y),'components':len(np.unique(g)), 'width_mg_dl':float(w.mean()), 'coverage':float(hit.mean()),
            'component_macro_width_mg_dl':float(component_mean(w,g).mean()),
            'simultaneous_coverage':float(np.mean(component_max(~hit,g)==0)), 'empty':int(np.sum(bounds[:,0]>bounds[:,1]))}


def _lab_fit(q,scale,study,p,cal,test,legacy,lab,bases):
    ncal = len(cal)
    y = study['lab'][np.r_[cal,test],lab]
    te = np.isfinite(y[ncal:])
    if not te.any():
        return None
    # Each evaluation call covers one laboratory endpoint; only rows with observed labs define scored components!
    g_cal = study['group'][cal]
    g_te = study['group'][test]
    supp = legacy['lab_support_mg_dl']
    c0,c1 = _intervals(q[:,lab],scale[:,lab],y,np.r_[g_cal,g_te],ncal,legacy['alpha'],supp)
    result = {'g':g_te[te],'y':y[ncal:][te],'v7_excess':c0,'v7_signed':c1}
    if bases is not None:
        result.update(v6_fixed=bases[0],v6_cqr=bases[1])
    return result


def _lab_reference(study,p,cal,test,legacy,j):
    all_y = study['lab'][:,j]
    a,b,c = (i[np.isfinite(all_y[i])] for i in (p,cal,test))
    if len(a)<30 or not len(c):
        return None
    q = _lab_estimator(study['x'][a],all_y[a],study['x'][np.r_[b,c]],legacy)
    fixed,band,*_ = _lab_bands(q[:len(b)],q[len(b):],all_y[b],study['group'][b],legacy)
    return np.column_stack(fixed),np.column_stack(band)


def _mixture(pred):
    if 'quantiles' in pred[0]:
        q = np.mean([p['quantiles'] for p in pred],axis=0,dtype=float)
        # First-order Jacobian scale from mg/dL dispersion sqrt(expm1(q_hi)-expm1(q_lo)+0.1) into log1p(SCr) space!
        mg_span = np.maximum(np.expm1(q[..., 2]) - np.expm1(q[..., 0]), .05)
        mg_scale = np.clip(np.sqrt(mg_span + .10), .10, 4.)
        scale = np.stack((.85 * mg_scale / np.exp(q[..., 0]), mg_scale / np.exp(q[..., 2])), axis=-1)
        return q, scale**2
    return gaussian_mixture(np.stack([p['mean'] for p in pred]),np.stack([p['sigma'] for p in pred]),[.05,.5,.95])


def _state_predictions(pred,knots,horizons,begin=0):
    a = pred.get('member_eta')
    if a is None:
        survival,cif = daily_cif(pred['eta'][begin:],knots,horizons)
    else:
        survival,cif = daily_cif(a[begin:],knots,horizons)
        survival,cif = survival.mean(1),cif.mean(1)
    return np.concatenate((survival[...,None],cif),axis=-1)


def _risk_predictions(pred,knots,horizons,begin=0):
    return _state_predictions(pred,knots,horizons,begin)[...,1:]


def _multiclass_scores(state,y,w):
    keep = (y>=0)&(w>0)
    if state.ndim!=2 or len(state)!=len(y) or not np.allclose(state.sum(1),1.,atol=1e-12,rtol=0.):
        raise ValueError('invalid competing-event state simplex')
    score = np.zeros((len(y),2))
    actual = state[keep,y[keep].astype(int)]
    score[keep,0] = -w[keep]*np.log(np.maximum(actual,np.finfo(float).tiny))
    score[keep,1] = w[keep]*(np.square(state[keep]).sum(1)+1.-2.*actual)
    return score


def _strict_static(family,study):
    return np.column_stack(tuple(admitted_blocks(family,study).values()))


def _documentation_ablation(family,s,p,test,legacy,knots,horizons):
    raw = _strict_static(family,s)
    class Identity:
        @staticmethod
        def transform(x):
            return x

    output = {}
    for view in ('masks','values','combined'):
        x = feature_view(raw,p,view)
        known = test[s['cause'][test]>=0]
        risk = _risk_fold(s,p,known,x,Identity(),s['fold'],s['time'],s['cause'],horizons,legacy,None,knots)
        record = {'risk':{str(h):{k:horizon_metrics(v[:,0],v[:,j],v[:,1]) for k,j in (('ridge',2),('boost',3))}
                          for h,v in risk.items()},'binary':{}}
        for j,b in enumerate(s['binary'].T):
            a,i = p[b[p]>=0],test[b[test]>=0]
            if len(i) and len(np.unique(b[a]))==2:
                pr = _class_models(x[a],x[a],b[a],np.ones(len(a)),x[i],x[i])
                record['binary'][str(j+1)] = {k:horizon_metrics(b[i],z,np.ones(len(i))) for k,z in zip(('ridge','boost'),pr)}
        output[view] = record
    return output


def _guard_development(studies,fit,valid,calibration,outer):
    train,check = ({int(g) for k,s in studies.items() for g in s['group'][indices[k]]}
                   for indices in (fit,valid))
    cal,test = set(calibration),set(outer)
    if train&check or cal&test or (train|check)&(cal|test):
        raise ValueError('a component overlaps development, calibration or outer scoring')


def renal_config(cfg, arm, device):
    out = arm_config(cfg,arm)
    r, t, lock = out['registry'], out['torch'], out['renal_4d']
    r.update(selection_variants=lock['selection_variants'], ablation_stages=lock['ablation_stages'],
             inner_variants=list(dict.fromkeys((*lock['ablation_stages'].values(), *lock['diagnostic_variants']))),
             inner_repeats=lock['inner_repeats'], diagnostic_repeats_cpu=lock['diagnostic_repeats_cpu'])
    t['architecture'].update(spline_knots=lock['spline_knots'],spline_bin_edges=r['daily_knots'])
    if device=='cpu':
        t['microbatch'] = lock['microbatch_cpu']
    return out


def _trial_config(cfg,name):
    out = deepcopy(cfg)
    opt = out['torch']
    cand_map = out['registry'].get('candidate_changes', {})
    # Derived controls inherit the full recipe and apply only their declared delta so an ablation isolates one factor.
    # clock_sensitivity shares the exact 'full' architecture/schedule for an apples-to-apples clock comparison.
    derived = ('no_history','no_dependence','balanced','masks_only','values_only','clock_sensitivity')
    lookup = 'full' if name in derived else name
    changes = cand_map.get(lookup, {})
    if name in derived:
        changes = dict(changes, **cand_map.get(name, {}))
    opt['architecture'].update(changes.get('architecture',{}))
    if 'physiology' in changes:
        opt['architecture']['physiology'] = bool(changes['physiology'])
    opt['architecture']['log_quantiles'] = True
    opt.update({k:v for k,v in changes.items() if k not in ('architecture', 'physiology')})
    if 'ablation_arm' in out['registry']:
        lock = out['renal_4d']
        opt['task_priorities'] = cfg['torch']['task_priorities']
        opt.update(crnll_aux=lock['gamma_aux'],rank_aux=lock['rank_aux'])
        opt['architecture']['nephron'] = bool(opt['architecture'].get('physiology'))
        if name == out['registry']['ablation_stages']['A0']:
            opt['architecture'].update(wide=True,rezero=False,ple=False,kind='linear')
    if name in ('shared_core','feature_parity'):
        opt['architecture']['kind'] = 'linear'
    if name=='shared_core':
        opt['feature_parity'] = False
    if name in ('shared_core','feature_parity','periodic','conditional_pair'):
        opt['pair_cif'] = opt['pair_lab'] = 0.
        if name!='conditional_pair':
            opt['pair'] = 0.
    if name in ('shared_core','feature_parity','periodic','no_dependence'):
        opt['hsic'] = opt['dcor'] = 0.
    return out


def _selection_loss(record,spec):
    """One supported renal endpoint loss; None means the endpoint is unavailable, any partial residue raises."""
    if not isinstance(record, dict) or not record:
        raise ValueError('renal selection record is missing from a declared fit')
    if record.get('primary_support') is False:
        return None
    metric = spec['metric']
    if metric == 'hajek_brier':
        risk = record.get('ipcw_risk', {})
        if not risk:
            value = None
        elif str(spec['horizon']) not in risk:
            raise ValueError('requested renal selection horizon is absent from risk outputs')
        else:
            value = risk[str(spec['horizon'])].get('hajek_brier')
    elif metric == 'binary_brier':
        table = record.get('binary_briers')
        if table is None:
            table = {'0': record.get('binary_brier')}
        value = table.get(str(spec['column']))
    else:
        raise ValueError('unknown renal selection metric')
    if value is None:
        if record.get('proper_rows', 0) and record.get('validation_rows', 0):
            raise ValueError('renal selection endpoint is missing on a supported validation fold')
        return None
    return float(value)


def _select_trial(folds,registry):
    choices = registry.get('selection_variants',[])
    if not choices:
        return 'full',{'selection_status':'no_registered_choice','objective':'unregistered equal-family fallback'}
    targets = registry.get('selection_targets') or {}
    if not targets:
        raise ValueError('renal-first selection requires registered selection targets')
    names = tuple(targets)
    weights = np.array([float(targets[n]['weight']) for n in names])
    if (weights < 0).any() or weights.sum() <= 0:
        raise ValueError('renal endpoint weights must be nonnegative with a positive total')
    weights = weights / weights.sum()
    units = []
    for trial in folds:
        # Every registered rotation must carry every required renal endpoint before any score is inspected.
        if not all(f in trial and all(isinstance(trial[f].get(c), dict) and trial[f].get(c) for c in choices)
                   for f in names):
            return 'full',{'selection_status':'insufficient_primary_support','objective':'weighted renal Hajek/binary Brier',
                           'weights':dict(zip(names,weights.tolist()))}
        per_family = np.array([[_selection_loss(trial[f].get(c,{}),targets[f]) for f in names] for c in choices], float)
        if not np.isfinite(per_family).all():
            continue
        units.append(per_family @ weights)
    if not units:
        return 'full',{'selection_status':'insufficient_primary_support','objective':'weighted renal Hajek/binary Brier',
                       'weights':dict(zip(names,weights.tolist()))}
    loss = np.asarray(units,float)
    means = loss.mean(0)
    best = int(np.argmin(means))
    delta = loss-loss[:,best,None]
    se = delta.std(0,ddof=1)/len(loss)**.5 if len(loss)>1 else np.zeros(len(choices))
    fraction = float(registry.get('selection_paired_se_fraction',.5))
    admitted = np.flatnonzero(means-means[best]<=fraction*se+1e-14)
    selected = int(admitted[0])
    diagnostics = {}
    for c_ref in (choices[0],'full'):
        if c_ref in choices:
            column = choices.index(c_ref)
            diag = []
            for trial in folds:
                scores = {}
                for f in FAMILIES:
                    record = trial.get(f,{}).get(c_ref,{})
                    risk = record.get('ipcw_risk',{})
                    if risk and '365' in risk:
                        scores[f] = {'hajek_brier': risk['365'].get('hajek_brier'), 'auc': risk['365'].get('auc')}
                    elif record.get('binary_brier') is not None:
                        scores[f] = {'binary_brier': record.get('binary_brier')}
                if scores:
                    diag.append(scores)
            diagnostics[c_ref] = diag
    return choices[selected],{'selection_status':'measured','objective':'weighted renal Hajek/binary Brier',
                              'weights':dict(zip(names,weights.tolist())),
                              'rotation_scores':dict(zip(choices,means.tolist())),
                              'per_rotation':loss.tolist(),'paired_se_fraction':fraction,
                              'diagnostics_equal_family':diagnostics}


@dataclass(frozen=True)
class TrialRecord:
    metrics: dict
    components: np.ndarray | None
    three_state_loss: np.ndarray | None


def _select_renal_trials(records,opts):
    arm = opts['ablation_arm']
    stages = opts['ablation_stages']
    baseline = stages['A0']
    selected = {(r,v,n):record for (r,role,a,v,n),record in records.items()
                if role=='selection' and a==arm and n in RENAL_TRAIN}
    rotations = sorted({r for r,_,_ in selected})
    def incomplete():
        return baseline,{'selection_status':'insufficient_primary_support','fallback':baseline}
    keys = [(r,v,n) for r in rotations for v in stages.values() for n in RENAL_TRAIN]
    if not rotations or not all(k in selected for k in keys):
        return incomplete()
    if any(_selection_loss(selected[r,v,n].metrics,opts['selection_targets'][n]) is None for r,v,n in keys):
        return incomplete()
    screen = {}
    for stage in ('A1','A2','A3'):
        paired, groups = [], []
        for r in rotations:
            for n in ('kidney','living'):
                a = selected[r,baseline,n]
                b = selected[r,stages[stage],n]
                if a.three_state_loss is None or b.three_state_loss is None:
                    return incomplete()
                if not np.array_equal(a.components,b.components) or a.three_state_loss.shape!=b.three_state_loss.shape:
                    raise ValueError('selection variant changed the three-state denominator')
                paired.append(((b.three_state_loss-a.three_state_loss)/len(b.three_state_loss))*opts['selection_targets'][n]['weight']/9.)
                groups.append(a.components)
        _, inv = np.unique(np.concatenate(groups),return_inverse=True)
        contributions = np.bincount(inv,weights=np.concatenate(paired))/len(rotations)
        delta = float(contributions.sum())
        se = float(np.sqrt(len(contributions))*contributions.std(ddof=1)) if len(contributions)>1 else 0.
        screen[stage] = {'delta':delta,'paired_se':se,'eligible':delta<=opts['selection_paired_se_fraction']*se+1e-14}
    stage_lookup = {name:key for key,name in stages.items()}
    choices = [v for v in opts['selection_variants'] if screen[stage_lookup[v]]['eligible']]
    if not choices:
        return baseline,{'selection_status':'fallback_to_A0','multinomial_screen':screen}
    folds = [{n:{v:selected[r,v,n].metrics for v in choices} for n in RENAL_TRAIN} for r in rotations]
    winner,note = _select_trial(folds,dict(opts,selection_variants=choices))
    return winner,dict(note,multinomial_screen=screen,role='renal validation; interval calibration excluded')


def _capture_poisson_screen(state, *, name, stages, model, inp, study, proper, rows, prediction, chunk, knots, seed, guard):
    from .poisson_screen import fit_tree_offsets

    if name == stages['A0']:
        x = admitted_blocks('kidney', study)
        compat = np.column_stack((x['compat'], x['residual_compat']))
        fit = predict(model, inp, 'kidney', proper, chunk, False)['blocks'].astype(float)
        ev = prediction['blocks'].astype(float)
        tree = fit_tree_offsets(compat[proper], fit, study['time'][proper], study['cause'][proper],
                                compat[rows], ev, knots, seed=seed)
        state.update(wide=ev.sum(1), tree=tree, rows=rows.copy())
    if name == stages['A3'] and 'wide' in state:
        import torch

        if not np.array_equal(state['rows'], rows):
            raise ValueError('Poisson offset diagnostic validation tickets changed between variants')
        gate = model.interaction_gate
        with torch.no_grad():
            saved = gate.clone()
            try:
                gate.zero_()
                wide = predict(model, inp, 'kidney', rows, chunk, False)
            finally:
                gate.copy_(saved)
        def member_blocks(p):
            return (p['member_blocks'] if 'member_blocks' in p else p['blocks'][:, :, None]).astype(float)
        state['neural'] = (member_blocks(prediction)[:, 1:3]-member_blocks(wide)[:, 1:3]).sum(1)
    if guard is not None:
        guard(force=True)


def _fit_variation(studies,train,valid,cfg,legacy,seed,device,bf16,*,rotation=0,guard=None):
    out,picks = defaultdict(dict),{}
    opts = cfg['registry']
    arm = opts.get('ablation_arm')
    all_scores = {}
    offset_state = {} if opts.get('phase2c_poisson_diagnostic') and arm is not None and device == 'cpu' and not bf16 else None
    epochs = opts['lab_inner_epochs']
    scope = opts['min_scored_for_strata']
    rng = np.random.default_rng(seed)
    renal_names = [n for n in studies if n in RENAL_TRAIN or arm is None]
    groups = np.unique(np.concatenate([studies[n]['group'][train[n]] for n in renal_names]))
    sample = rng.permutation(groups)[:opts['inner_component_budget']]
    aux = [n for n in studies if n not in renal_names]
    if aux:
        extra = np.unique(np.concatenate([studies[n]['group'][train[n]] for n in aux]))
        extra = np.setdiff1d(extra,groups)
        aux_sample = np.r_[sample, np.random.default_rng([seed,117]).permutation(extra)[:opts['inner_component_budget']]]
    train = {n:i[np.isin(studies[n]['group'][i],sample if n in renal_names else aux_sample)] for n,i in train.items()}
    active = {n:s for n,s in studies.items() if len(train[n])}
    g_cal = np.unique(np.concatenate([studies[n]['group'][valid[n]] for n in renal_names]))
    cal_groups = rng.permutation(g_cal)[:len(g_cal)//2]
    clock = {n:dict(s,**s['clock_sensitivity']) if 'clock_sensitivity' in s else s for n,s in active.items()}
    horizons = opts['horizons']
    matched = {}
    censor_km = {}
    for n,s in active.items():
        if n not in renal_names:
            continue
        p,i = train[n],valid[n]
        t,d = s['time'],s['cause']
        ev = i[d[i]>=0]
        if not len(ev):
            continue
        x = _strict_static(n,s)
        base = _risk_fold(s,p,ev,x,Scale.fit(x[p]),s['fold'],t,d,horizons,legacy,None,opts['daily_knots'])
        if base:
            matched[n] = base
            if arm is not None:
                known = p[d[p]>=0]
                censor_km[n] = CensorKM.fit(t[known],d[known])
                if n=='kidney' and 365 in base:
                    lock = cfg['renal_4d']
                    stress = admitted_blocks(n,s,physiology=True,nephron=True)['residual_compat'][ev,-2]
                    year = s['recipient'][ev,5]
                    era = np.where(np.isfinite(year),year>=opts['era_breaks'][0],-1)
                    yy,ww,rr = base[365][:,:3].T
                    out[n]['nephron_falsification'] = nephron_falsification(stress,yy-rr,ww,s['group'][ev],era,
                        min_components=opts['min_scored_for_strata'], n_boot=lock['bootstrap_draws'], seed=seed)
            out[n]['same_feature_ridge'] = {'proper_rows':len(p),'validation_rows':len(i),
                'ipcw_risk':{str(h):horizon_metrics(v[:,0],v[:,2],v[:,1]) for h,v in base.items()}}
        out[n]['documentation_views'] = _documentation_ablation(n,s,p,i,legacy,opts['daily_knots'],horizons)
    variants = list(opts['inner_variants'])
    if opts['clinical_clock_sensitivity'] and 'clock_sensitivity' not in variants:
        variants.append('clock_sensitivity')
    selection_set = list(opts['ablation_stages'].values()) if arm is not None else list(opts.get('selection_variants', ()))
    missing = [v for v in selection_set if v not in variants]
    if missing:
        raise ValueError('selection variants must be registered inner variants')
    fits = [(name,'selection') for name in selection_set]
    fits += [(name,'diagnostic') for name in variants if name not in selection_set]
    # A matched short-budget 'full' control always accompanies the ablations; distinct from the finalist full.
    if arm is None and 'full' in selection_set:
        fits.append(('full','diagnostic'))
    # Diagnostic ablations run on one registered CPU rotation unless the caller requests an explicit episode plan.
    limit = opts.get('diagnostic_episode_limit') if isinstance(opts.get('diagnostic_episode_limit'),int) else (
        None if bf16 else int(opts.get('diagnostic_repeats_cpu',1)))
    choices = defaultdict(dict)
    for name,role in fits:
        if role=='diagnostic' and limit is not None and limit <= 0:
            continue
        opts0 = _trial_config(cfg,name)
        mode = opts0['torch']
        base_steps = mode.get('inner_steps',0)
        finalist_steps = mode.get('finalist_inner_steps', base_steps)
        # Honor small test/synthetic budgets when inner_steps < 32 while giving full production finalists adequate steps!
        if role=='selection':
            use_steps = finalist_steps if base_steps >= 32 else base_steps
        else:
            use_steps = base_steps if base_steps < 32 else min(finalist_steps, base_steps)
        mode['logical_steps'] = (cfg['renal_4d']['torch_budget_cpu'] if arm is not None else use_steps) if not bf16 else 0
        variant = clock if name=='clock_sensitivity' else active
        families = [{n:s} for n,s in variant.items()] if name=='single_family' else [variant]
        for family in families:
            hist = 'recorded' if (name=='clock_sensitivity' or mode['architecture'].get('recorded_history')) else name!='no_history'
            if arm is not None and name==opts['ablation_stages']['A0']:
                hist = False
            args = ({'guard':guard} if guard is not None else {})
            model,inp,receipt = fit_joint(family,train,opts0,device,bf16,seed,epochs,None,None,hist,**args)
            for n,s in family.items():
                if n not in renal_names:
                    continue
                i0 = valid[n]
                if not len(i0) or (name=='clock_sensitivity' and 'clock_sensitivity' not in s):
                    continue
                # Calibration rows must lead (the frozen interval lane splits [cal|te] positionally),
                # and every downstream diagnostic uses the same reordered arrays.
                mask0 = np.isin(s['group'][i0],cal_groups)
                order = np.r_[np.flatnonzero(mask0), np.flatnonzero(~mask0)]
                i = i0[order]
                cal_mask = mask0[order]
                p = predict(model,inp,n,i,mode['microbatch'],bf16)
                if offset_state is not None and n == 'kidney' and role == 'selection' and name in (
                        opts['ablation_stages']['A0'], opts['ablation_stages']['A3']):
                    _capture_poisson_screen(offset_state, name=name, stages=opts['ablation_stages'], model=model,
                                            inp=inp, study=s, proper=train[n], rows=i, prediction=p,
                                            chunk=mode['microbatch'], knots=opts['daily_knots'], seed=seed, guard=guard)
                y = s['lab'][i]
                b = s['binary'][i]
                q,var = _mixture([p])
                m = np.isfinite(y)
                known = b>=0
                briers = {}
                for j in range(b.shape[1]):
                    okj = known[:,j]
                    briers[str(j)] = (float(np.square(b[okj,j]-p['binary'][okj,j]).mean())
                                      if okj.any() else None)
                metrics = {'proper_rows':len(train[n]),'validation_rows':len(i),'successful_steps':receipt.get('successful_steps'),
                           'episode_role':role,
                           'binary_brier':briers.get('0'),
                           'binary_briers':briers,
                           'lab_mae_mg_dl':float(abs(y-p['mean'][:,:y.shape[1]])[m].mean()) if m.any() else None}
                three_state = components = None
                if n in matched:
                    base = matched[n]
                    state = _state_predictions(p,opts['daily_knots'],horizons)
                    back = np.argsort(order)
                    ok_obs = s['cause'][i0]>=0
                    risk0 = state[back][ok_obs,:,1]
                    metrics['ipcw_risk'] = {str(h):horizon_metrics(base[h][:,0],risk0[:,j],base[h][:,1])
                                            for j,h in enumerate(horizons) if h in base}
                    if arm is not None and 365 in base and n in ('kidney','living'):
                        ix = i0[ok_obs]
                        cat,w = horizon_categories(s['time'][ix],s['cause'][ix],365,censor_km[n])
                        if (w>0).any():
                            components = s['group'][ix]
                            three_state = _multiclass_scores(state[back][ok_obs,horizons.index(365)],cat,w)[:,0]
                if arm is not None:
                    support = (briers.get('1') is not None if n=='recovery' else three_state is not None)
                    metrics['primary_support'] = bool(support)
                    all_scores[rotation,role,arm,name,n] = TrialRecord(metrics,components,three_state)
                if role=='selection':
                    choices[n][name] = metrics
                out[n][name] = metrics
                if name!='full' or (arm is None and role=='selection' and 'full' in selection_set):
                    continue
                for j in range(y.shape[1]):
                    ya,yt = y[cal_mask,j],y[~cal_mask,j]
                    ok = np.isfinite(yt)
                    key = n,j
                    picks[key] = False
                    if not ok.any() or np.isfinite(ya).sum()<scope or not cal_mask.any():
                        continue
                    both = _intervals(q[:,j],np.sqrt(var[:,j]),y[:,j],s['group'][i],int(cal_mask.sum()),legacy['alpha'],legacy['lab_support_mg_dl'])
                    metrics0,metrics1 = [_coverage_width(yt[ok],s['group'][i][~cal_mask][ok],v.bounds) for v in both]
                    picks[key] = (metrics1['simultaneous_coverage']>=1-legacy['alpha'] and
                                  metrics1['component_macro_width_mg_dl']<=metrics0['component_macro_width_mg_dl'])
            del model, inp
            if arm is not None:
                gc.collect()
                if guard is not None:
                    guard(force=True)
    if offset_state is not None:
        from .poisson_screen import screen_grid

        if {'wide', 'neural'} <= offset_state.keys() and 'kidney' in censor_km:
            rows = offset_state['rows']
            kidney = studies['kidney']
            record = screen_grid(offset_state['wide'], offset_state['tree'], offset_state['neural'],
                                 kidney['time'][rows], kidney['cause'][rows], horizons, opts['daily_knots'],
                                 censor_km['kidney'], censor_floor=cfg['survival']['censor_floor'])
            record['registered_evidence'] = {tag: out['kidney'][variant].get('ipcw_risk')
                                             for tag, variant in opts['ablation_stages'].items()
                                             if variant in out['kidney']}
        else:
            record = {'status': 'blocked', 'reason': 'missing matched A0–A3 inner support', 'promotion': False}
        out['kidney']['poisson_offset_diagnostic'] = record
    out['_selection_choice'] = choices
    if arm is not None:
        out['_renal_trials'] = all_scores
    return out,picks


def _csc_lab_fold(quantiles,variance,labs,groups,cal_size,proper_axis,opts,support):
    a = np.isfinite(labs[:cal_size])
    b = np.isfinite(labs[cal_size:])
    q0,q1 = quantiles[:cal_size],quantiles[cal_size:]
    v0,v1 = np.sqrt(variance[:cal_size]),np.sqrt(variance[cal_size:])
    r = csc_cqr(q0[a][:,[0,2]],np.log1p(labs[:cal_size][a]),groups[:cal_size][a],v0[a],q0[a,1],
                q1[b][:,[0,2]],v1[b],q1[b,1],proper_axis,opts['csc_alpha'],np.log1p(support),
                min_components=opts['csc_min_components'],tier_quantiles=opts['csc_tier_quantiles'])
    return replace(r,bounds=np.expm1(r.bounds))


def _lab_summaries(buffer,legacy):
    result = {}
    for name,blocks in buffer.items():
        y,g = (np.concatenate([b[k] for b in blocks]) for k in ('y','g'))
        methods = {}
        for k in ('v6_fixed','v6_cqr','v7_excess','v7_signed','v7_development_selected'):
            selected = [b for b in blocks if k in b]
            if not selected:
                continue
            val = [b[k] for b in selected]
            bounds = np.concatenate([a if isinstance(a,np.ndarray) else a.bounds for a in val])
            yy,gg = (np.concatenate([b[j] for b in selected]) for j in ('y','g'))
            metrics = _coverage_width(yy,gg,bounds)
            if k.startswith('v7'):
                shift = np.concatenate([v.shift for v in val]);finite = np.isfinite(shift)
                metrics.update(starting_band_mg_dl=float(np.concatenate([v.initial_width for v in val]).mean()),
                               signed_calibration_shift_mg_dl=float(shift[finite].mean()) if finite.any() else None,
                               clipping_fraction=float(np.concatenate([v.clipped for v in val]).mean()),
                               infinite_rank_folds=sum(not np.isfinite(v.rank) for v in val))
                pairs = [b for b in selected if 'v6_fixed' in b]
                if pairs:
                    widths = lambda b: np.maximum(0,b[:,1]-b[:,0])
                    delta = np.concatenate([widths(b[k].bounds)-widths(b['v6_fixed']) for b in pairs])
                    d = component_mean(delta,np.concatenate([b['g'] for b in pairs]))
                    rng = np.random.default_rng(legacy['seed'])
                    draws = [rng.choice(d,len(d)).mean() for _ in range(legacy['bootstraps'])]
                    metrics.update(difference_vs_fixed_mg_dl=float(d.mean()),difference_vs_fixed_ci95=np.quantile(draws,[.025,.975]).tolist())
            methods[k] = metrics
        csc = [b for b in blocks if 'csc' in b]
        if csc:
            z = np.concatenate([b['csc'].bounds for b in csc])
            pooled = np.concatenate([b['v7_excess'].bounds for b in csc])
            tiers = np.concatenate([b['csc'].tier for b in csc])
            cy,cg = (np.concatenate([b[k] for b in csc]) for k in ('y','g'))
            score = _coverage_width(cy,cg,z)
            by_tier = {str(j):_coverage_width(cy[tiers==j],cg[tiers==j],z[tiers==j]) for j in np.unique(tiers)}
            pw = _coverage_width(cy,cg,pooled)['width_mg_dl']
            score.update(tiers=by_tier, worst_tier_coverage=min(r['simultaneous_coverage'] for r in by_tier.values()),
                         width_multiplier_vs_pooled=score['width_mg_dl']/pw if pw else None,
                         fallback_folds=sum(bool(b['csc'].fallback_tiers) for b in csc),
                         scope='empirical predicted-SCr tier CQR; no individual coverage claim')
            methods['csc_mondrian'] = score
        result[name] = {'metrics':methods,'observed_labs':len(y),'scored_components':len(np.unique(g))}
    return result


def _censor_rate_chunks(x, study, p, cal, test, cfg):
    s = cfg['survival']
    knots = cfg['registry']['daily_knots']
    d, t = study['cause'], study['time']
    known = p[d[p] >= 0]
    if not len(known) or not len(cal) or not len(test):
        return None
    fit = RateFit(x[known], t[known], d[known], knots, (0,), s['rate_penalties'][1])
    # Match the original BLAS call shapes, including the boundary between cal/test.
    block = s['score_block']
    return np.concatenate([fit.predict(x[ix[a:a+block]])[:, :, 0]
                           for ix in (cal, test) for a in range(0, len(ix), block)])


def _bands(study,cal,test,all_pred,cfg,legacy,h,censor_rates):
    s = cfg['survival']
    knots = cfg['registry']['daily_knots']
    d,t = study['cause'],study['time']
    if censor_rates is None:
        return None
    cut = len(cal)
    pieces = []
    for ix,off in ((cal,0),(test,cut)):
        cal_scores = []
        cal_caps = []
        for a in range(0,len(ix),s['score_block']):
            ids = ix[a:a+s['score_block']]
            span = slice(off+a,off+a+len(ids))
            eta = [z for r in all_pred for z in (r['member_eta'][span].swapaxes(0,1) if 'member_eta' in r else [r['eta'][span]])]
            mass = np.mean([restricted_distribution(z,knots,h)[0] for z in eta],axis=0)
            g = censor_grid(censor_rates[span],knots,h)
            record = day_records(t[ids],d[ids],h)
            if off==0:
                cal_scores.append(survival_candidates(record,mass,g,s))
                cal_caps.append(mass[:,-1])
            else:
                lanes,unsup = survival_evaluate(record,mass,g,rank,factors,s)
                pieces.append({'lanes':lanes,'unsupported':unsup,'selected_factors':factors,
                               'infinite_rank':bool(np.any(~np.isfinite(rank))),'horizon':h})
        if off==0:
            w = np.concatenate([a for a,_ in cal_scores])
            z = {lane:np.concatenate([a[lane] for _,a in cal_scores]) for lane in cal_scores[0][1]}
            caps = np.concatenate(cal_caps)
            q_m = s.get('mondrian_quantile')
            m_cut = float(np.quantile(caps, q_m)) if q_m is not None else None
            rank,factors = survival_calibration(w,z,study['group'][cal],s,legacy['alpha'],
                                                cal_survival_cap=caps,mondrian_cutoff=m_cut)
    # A fold may stream through many blocks; calibration is counted once.
    first = pieces[0]
    out = {'lanes':{lane:{key:np.concatenate([p['lanes'][lane][key] for p in pieces]) for key in first['lanes'][lane]}
                    for lane in first['lanes']},'unsupported':sum(p['unsupported'] for p in pieces),
           'selected_factors':first['selected_factors'],'infinite_rank':first['infinite_rank'],'horizon':h}
    return out


ATTRIBUTION_BLOCKS = ('donor','recipient','compatibility')


def _shapley_blocks(blocks,background,evaluate,prediction,*,proper_bias=False):
    z,ref = np.asarray(blocks,float),np.asarray(background,float)
    index = (0,1,2)
    p = {index:np.asarray(prediction,float)}
    # The spline task intercept is mathematically common to the whole fold. Use
    # its proper reference for the counterfactuals, not row-level float32
    # projections that vary with the shape of the inference tail block.
    bias = np.broadcast_to(ref[3], z[:,3].shape) if proper_bias else z[:,3]
    for k in range(3):
        for keep in combinations(index,k):
            score = sum(z[:,i] if i in keep else ref[i] for i in index)+bias
            p[keep] = evaluate(score)
    phi = np.zeros((len(z),3))
    for i in index:
        for k in range(3):
            for allies in combinations([j for j in index if j!=i],k):
                phi[:,i] += (p[tuple(sorted((*allies,i)))]-p[allies])/(3*comb(2,k))
    return phi,p[()]


def shapley_logit_blocks(blocks,background,knots,horizon,prediction):
    return _shapley_blocks(blocks,background,lambda z:daily_cif(z,knots,[horizon])[1][:,0,0],prediction)


def attribution_moments(phi,p,*,max_abs_error=None):
    p = np.asarray(p,float)
    mean = p.mean()
    centered = p-mean
    variance = centered@centered/len(p)
    allocation = (phi-phi.mean(0)).T@centered/len(p)
    within = (np.isclose(allocation.sum(),variance,rtol=1e-5,atol=1e-12) if max_abs_error is None
              else abs(allocation.sum()-variance) <= max_abs_error)
    if not within:
        raise AssertionError('three-block covariance allocation must sum to within-reference variance')
    return len(p),mean,variance,allocation,np.abs(phi).mean(0)


def attribution_summary(fold_moments,minimum):
    rows = sum(a[0] for a in fold_moments)
    if rows<minimum:
        return {'status':'blocked','reason':'insufficient held-out support','rows':rows}
    n,mean,var,cov,absolute = zip(*fold_moments)
    within = float(np.average(var,weights=n))
    between = float(np.average(np.square(np.asarray(mean)-np.average(mean,weights=n)),weights=n))
    return {'status':'measured','rows':rows,'scored_folds':len(n),'variance_within_fold':within,
            'variance_between_folds':between,'prediction_variance':within+between,
            'variance_allocation':dict(zip(ATTRIBUTION_BLOCKS,np.average(cov,axis=0,weights=n).tolist())),
            'mean_absolute_shapley':dict(zip(ATTRIBUTION_BLOCKS,np.average(absolute,axis=0,weights=n).tolist()))}


def _endpoint_attribution(study,name,te,cal,pred,refs,knots,horizons):
    count = len(cal)
    logits = [v['eta'][count:] for v in pred]
    for h in horizons:
        if not logits[0].shape[-1]:
            break
        values = [_risk_predictions(v,knots,[h],count)[:,0,0] for v in pred]
        parts = []
        for v,ref,p in zip(pred,refs,values):
            def evaluate(z):
                return daily_cif(rates_to_daily(np.exp(z)) if 'spline_rates' in v else z,knots,[h])[1]
            if 'member_blocks' in v:
                parts.append(_shapley_blocks(v['member_blocks'][count:], ref['member_blocks'],
                                             lambda z:evaluate(z).mean(1)[:,0,0], p, proper_bias='spline_rates' in v))
            else:
                parts.append(_shapley_blocks(v['blocks'][count:], ref['blocks'],
                                             lambda z:evaluate(z)[:,0,0], p, proper_bias='spline_rates' in v))
        yield f'cause1_cif_{h}d',parts,np.mean(values,axis=0),study['cause'][te]>=0
    for j in range(study['lab'].shape[1]):
        values = [v['mean'][count:,j] for v in pred]
        def _lab_eval(v_dict):
            if 'quantiles' not in v_dict:
                return lambda z:25.*expit(z)
            if v_dict.get('wide_log_quantiles') is not None and len(v_dict['wide_log_quantiles']) and v_dict['wide_log_quantiles'][0]:
                return lambda z:np.expm1(np.clip(z, -2., 4.))
            return np.exp
        parts = [_shapley_blocks(v['lab_blocks'][count:,:,j],ref['lab_blocks'][:,j],_lab_eval(v),p)
                 for v,ref,p in zip(pred,refs,values)]
        yield f'scr_lab{j+1}_mg_dl',parts,np.mean(values,axis=0,dtype=float),np.isfinite(study['lab'][te,j])
    if name=='kidney' and study['binary'].shape[1]:
        values = [v['binary'][count:,0] for v in pred]
        parts = [_shapley_blocks(v['binary_blocks'][count:,:,0],ref['binary_blocks'][:,0],expit,p)
                 for v,ref,p in zip(pred,refs,values)]
        yield 'dgf_probability',parts,np.mean(values,axis=0,dtype=float),study['binary'][te,0]>=0


def _record_attribution(store,endpoints,era,donor_status,*,strict_risk=False):
    eras = {'all':np.ones(len(era),bool),'<2017':era==0,'2017–2023':era==1,'>2023':era==2,'unknown':era<0}
    statuses = {'all':np.ones(len(era),bool),'living':donor_status==1,'deceased':donor_status==0,'unknown':donor_status<0}
    for name,parts,pred,known in endpoints:
        phi,base = (np.mean(p,axis=0) for p in zip(*parts))
        value = phi.sum(1)+base
        if not np.allclose(value,pred,atol=5e-6,rtol=0.):
            raise AssertionError('architecture attribution did not reconstruct the ensemble prediction')
        if not np.allclose(base,base[0],atol=1e-12,rtol=0.):
            raise AssertionError('predictive variance needs one reference baseline per fold and endpoint')
        for period,e in eras.items():
            for donor,d in statuses.items():
                entries = store[name,period,donor]
                use = e&d&known
                if use.any():
                    if strict_risk and name.startswith('cause1_cif_'):
                        entries.append(attribution_moments(phi[use], pred[use], max_abs_error=5.56e-17))
                    else:
                        entries.append(attribution_moments(phi[use], value[use]))


def _mate_report(study,test,all_pred,risk,knots,h,floor,km):
    pair,t,d,y = (study[k] for k in ('pair','time','cause','lab'))
    take = np.flatnonzero(pair[test]>=0)
    take = take[np.argsort(pair[test[take]],kind='stable')]
    if len(take)%2 or not np.array_equal(pair[test[take[::2]]],pair[test[take[1::2]]]):
        raise AssertionError('held-out mate denominator changed')
    nll,delta,sc,gap = [],[],[],[]
    if take.size:
        for v in all_pred:
            terms = v.get('member_blocks',v['blocks'])[:,0]
            gap.append(float(np.max(abs(terms[take[::2]]-terms[take[1::2]]))))
    for i,j in take.reshape(-1,2):
        rows = test[[i,j]]
        time,cause = t[rows],d[rows]
        dd,a,b = mate_category(time,cause,h)
        if a>=0:
            k = np.searchsorted(knots[1:-1],dd,side='right')
            logits = []
            for v in all_pred:
                if 'spline_rates' in v:
                    eta = v.get('member_eta')
                    z = eta[[i,j],:,k] if eta is not None else v['eta'][[i,j],k][:,None,:]
                    logits.append(np.pad(z,((0,0),(0,0),(1,0))).astype(float))
                else:
                    logits.append(v['relative'][[i,j],k][:,None,:].astype(float))
            pair_logits = np.concatenate(logits,axis=1)
            logodds = pair_logits[0,:,a]-pair_logits[0,:,b]-pair_logits[1,:,a]+pair_logits[1,:,b]
            nll.append(-float(np.logaddexp.reduce(-np.logaddexp(0,-logodds))-np.log(len(logodds))))
        if km is not None and km.at(h)>=floor and (cause>=0).all():
            status,w = horizon_status(time,cause,h,km)
            target = (status==1)*w
            diff = risk[i]-risk[j]
            delta.append((float(diff),float((diff-(target[0]-target[1]))**2)))
        if y.shape[1] and np.isfinite(y[rows,0]).all():
            expected = np.mean([v['mean'][i,0]-v['mean'][j,0] for v in all_pred])
            sc.append(abs(expected-(y[rows[0],0]-y[rows[1],0])))
    return {'conditional_nll':nll,'cif_pairs':delta,'paired_first_lab_absolute_error':sc,'donor_log_rate_gap':gap}


def _safe_metrics(a):
    return horizon_metrics(a[:,0],a[:,1],a[:,2]) if len(a) else None


def _source_proper(study,indices,reserved):
    return indices[~np.isin(study['group'][indices],reserved)]


def _transfer_config(cfg,steps):
    best_cand = 'sota_tabm' if 'sota_tabm' in cfg['registry'].get('candidate_changes', {}) else 'full'
    trial = _trial_config(cfg, best_cand)
    trial['torch']['logical_steps'] = int(steps)
    return trial


def _evaluate_transfer(study,legacy,cfg,work,source,conf,device,bf16,seeds):
    out = defaultdict(list)
    phases = Counter()
    legacy_ref = thoracic_transfer(study,legacy)
    steps = cfg['torch']['transfer_steps']
    trial = _transfer_config(cfg,steps)
    f,lab,phen,g = (study[k] for k in ('fold','lab','stratum','group'))
    for fold in range(legacy['folds']):
        p,cal,test = fold_split(f,fold,legacy['folds'])
        y = lab[:,0]
        pt = p[phen[p]==2]
        p = _source_proper(study,p[phen[p]==1],g[pt])
        ca = cal[(phen[cal]==1)&np.isfinite(y[cal])]
        cb = cal[(phen[cal]==2)&np.isfinite(y[cal])]
        te = test[(phen[test]==2)&np.isfinite(y[test])]
        if np.isfinite(y[p]).sum()<30 or not len(te):
            continue
        use = np.r_[ca,cb,te]
        predictions = defaultdict(list)
        for seed in seeds:
            key = training_identity(source,conf,fold,seed,'ef-only')
            s = {'thoracic365':study}
            model,inp,note = fit_joint(s,{'thoracic365':p},trial,device,bf16,seed,cfg['torch']['pilot_epochs'],
                                      work/f'transfer-{fold}-{seed}.pt',key,True)
            predictions['source'].append(predict(model,inp,'thoracic365',use,cfg['torch']['microbatch'],bf16))
            phases['source_successful_steps'] += note['successful_steps']
            if np.isfinite(y[pt]).sum()>=30 and len(cb):
                trunk = {k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
                del model,inp
                for lane,pre in (('target_only',None),('adapted',trunk)):
                    model,inp,note = fit_joint(s,{'thoracic365':pt},trial,device,bf16,seed,cfg['torch']['pilot_epochs'],
                                              None,None,True,pretrained=pre)
                    predictions[lane].append(predict(model,inp,'thoracic365',use,cfg['torch']['microbatch'],bf16))
                    phases[lane+'_successful_steps'] += note['successful_steps']
                    del model,inp
        cuts = (('source_calibrated','source',np.arange(len(ca))),('target_calibrated','source',len(ca)+np.arange(len(cb))),
                ('target_only','target_only',len(ca)+np.arange(len(cb))),('adapted','adapted',len(ca)+np.arange(len(cb))))
        for lane,kind,i in cuts:
            if not predictions[kind]:
                continue
            quantiles,var = _mixture(predictions[kind])
            idx = np.r_[i,np.arange(len(ca)+len(cb),len(use))]
            z = use[idx]
            v,v_sign = _intervals(quantiles[idx,0],np.sqrt(var[idx,0]),y[z],g[z],len(i),legacy['alpha'],legacy['lab_support_mg_dl'])
            # Use signed CQR when calibration sample is adequate (>=40) so over-wide initial bounds tighten legitimately
            use_v = v_sign if len(i) >= 40 else v
            out[lane].append((y[te],g[te],use_v.bounds))
            phases[lane+'_infinite_rank'] += int(not np.isfinite(use_v.rank))
    return ({'status':'measured','scope':'EF-only versus target-proper adaptation; held-out FEV-only recipient SCr',
             'v6_comparator':legacy_ref,'fold_notes':dict(phases),
             **{k:_coverage_width(*(np.concatenate(z) for z in zip(*a))) for k,a in out.items()}}
            if out else {'status':'blocked','reason':'insufficient group-isolated EF/FEV lab support','v6_comparator':legacy_ref})


def _renal_transfer(studies,legacy,cfg,device,bf16,seed,*,guard=None):
    target = {k:studies[k] for k in ('thoracic90','thoracic365')}
    source = {k:studies[k] for k in ('kidney','living')}
    strict = 'ablation_arm' in cfg['registry']
    if strict:
        def lab_only(s,labs):
            return dict(s,lab=labs,binary=s['binary'][:,:0],cause=np.full_like(s['cause'],-1),pair=np.full_like(s['pair'],-1))
        source = {k:lab_only(s,s['lab'] if k=='kidney' else s['lab'][:,1:]) for k,s in source.items()}
        target = {k:lab_only(s,s['lab'][:,:1]) for k,s in target.items()}
    reserved = np.unique(np.concatenate([s['group'] for s in target.values()]))
    steps = cfg['renal_4d']['torch_budget_cpu'] if strict and device=='cpu' else cfg['torch']['transfer_steps']
    trial = _transfer_config(cfg,steps)
    if strict:
        trial['registry'].pop('ablation_arm')
        trial['torch']['task_priorities'] = None
    compute_control = deepcopy(trial)
    compute_control['torch']['logical_steps'] = 2*steps
    hz,k = cfg['registry']['horizons'],cfg['registry']['daily_knots']
    out = defaultdict(list)
    for f in range(legacy['folds']):
        sp = {n:_source_proper(s,fold_split(s['fold'],f,legacy['folds'])[0],reserved) for n,s in source.items()}
        active = {n:s for n,s in source.items() if len(sp[n])}
        if not active:
            continue
        args = {'guard':guard} if guard is not None else {}
        net,inputs,receipt = fit_joint(active,sp,trial,device,bf16,seed+f,1,None,None,False,**args)
        backbone = {n:p.detach().cpu().clone() for n,p in net.state_dict().items()}
        del net,inputs
        for n,s in target.items():
            p,ca,te = fold_split(s['fold'],f,legacy['folds'])
            if not min(len(p),len(ca),len(te)):
                continue
            d,t = s['cause'],s['time']
            a,b = p[d[p]>=0],te[d[te]>=0]
            if strict:
                y = s['lab'][:,0]
                if np.isfinite(y[p]).sum()<30 or not np.isfinite(y[te]).any():
                    continue
                km = None
            else:
                if not len(a) or not len(b):
                    continue
                km = CensorKM.fit(t[a],d[a])
            fits = [('target_only_same_updates',trial,None),('renal_pretrained',trial,backbone)]
            if not strict or device!='cpu':
                fits.insert(1,('target_only_same_total',compute_control,None))
            for lane,option,pre in fits:
                net,inp,note = fit_joint({n:s},{n:p},option,device,bf16,seed+f,1,None,None,True,pretrained=pre,**args)
                v = predict(net,inp,n,np.r_[ca,te],cfg['torch']['microbatch'],bf16)
                scores = {}
                if km is not None:
                    risk = _risk_predictions(v,k,hz,len(ca))[d[te]>=0,:,0]
                    scores = {str(h):horizon_metrics(y,risk[:,j],w) for j,h in enumerate(hz)
                              if km.at(h)>=cfg['survival']['censor_floor'] for y,w in [horizon_status(t[b],d[b],h,km)]}
                q,a0 = _mixture([v]); labs = {}
                for j,y in enumerate(s['lab'].T):
                    z = y[np.r_[ca,te]]
                    known = np.isfinite(y[te])
                    if known.any():
                        v0,v1 = _intervals(q[:,j],np.sqrt(a0[:,j]),z,s['group'][np.r_[ca,te]],len(ca),legacy['alpha'],legacy['lab_support_mg_dl'])
                        use_v = v1 if np.isfinite(y[ca]).sum() >= 60 else v0
                        labs[str(j+1)] = _coverage_width(y[te][known],s['group'][te][known],use_v.bounds)
                out[n].append({'fold':f,'lane':lane,'target_steps':note['successful_steps'],
                               'source_steps':receipt['successful_steps'] if pre is not None else 0,'risk':scores,'lab':labs})
                del net,inp
    return dict(out)


_SCORE_FIELDS = ('fold', 'group', 'time', 'cause', 'recipient', 'donor_status', 'stratum', 'pair', 'lab', 'binary')


def _score_alignment(study):
    """Bind positions (including mates with equal group IDs) and outcome support across reopening."""
    digest = sha256()
    for name in _SCORE_FIELDS:
        data = np.ascontiguousarray(study[name])
        digest.update(repr((name, data.shape, data.dtype.str)).encode())
        digest.update(memoryview(data.ravel()).cast('B'))
    return digest.hexdigest()


def _plain_fold_data(value):
    if isinstance(value, dict):
        return {_plain_fold_data(k): _plain_fold_data(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return tuple(_plain_fold_data(v) for v in value)
    if isinstance(value, np.generic):
        return value.item()
    return value


def _fold_references(name, study, p, cal, test, cfg, legacy, arm):
    """Fit all matched nuisance models on proper rows; retain only cal/test outputs."""
    opt = cfg['registry']
    x = _strict_static(name, study) if arm is not None else study['x']
    baseline = dict(study, x=x)
    scaler = Scale.fit(x[p])
    t, d, yb = (study[k] for k in ('time', 'cause', 'binary'))
    risk, km, rates = {}, None, None
    if name != 'recovery':
        known = p[d[p] >= 0]
        use = test[d[test] >= 0]
        if len(known):
            fit = CensorKM.fit(t[known], d[known])
            km = (fit.time, fit.after)
        k0 = 'kidney' if name == 'living' else 'thoracic' if name.startswith('thoracic') else name
        risk = _risk_fold(baseline, p, use, x, scaler, study['fold'], t, d, opt['horizons'], legacy, None, legacy[k0+'_knots'])
        if opt['horizons']:
            censor_x = x if arm is not None else _strict_static(name, study)
            rates = _censor_rate_chunks(censor_x, study, p, cal, test, cfg)
    binary = {}
    for j in range(yb.shape[1]):
        train = p[yb[p, j] >= 0]
        ev = yb[test, j] >= 0
        if not ev.any() or len(np.unique(yb[train, j])) < 2:
            continue
        z = x[test[ev]]
        ridge, boost = _class_models(x[train], scaler.transform(x[train]), yb[train, j], np.ones(len(train)), z, scaler.transform(z))
        binary[j] = np.c_[yb[test[ev], j], ridge, boost, test[ev]]
    return {'risk': risk, 'binary': binary, 'km': km, 'censor_rates': rates,
            'lab': tuple(_lab_reference(baseline, p, cal, test, legacy, j) for j in range(study['lab'].shape[1]))}


def fit_fold(studies, legacy, cfg, work, conf, source, device, bf16, seeds, fold, *, arm=None, guard=None, defer_score=False):
    """Fit the locked finalist and save joint-{fold}-{seed}.pt under work/checkpoints-v7.

    The default returns in-memory predictions for score_fold. Deferred mode retains only
    portable reference predictions, learned-input transforms applied to [cal | test],
    and checkpoint metadata. It never runs the finalist network on calibration/test rows.
    """
    ckpt = unsynced_path(work/'checkpoints-v7', ROOT, private_root=work) if arm is not None else work/'checkpoints-v7'
    checkpoints = {seed: ckpt/f'joint-{fold}-{seed}.pt' for seed in seeds}
    if arm is not None:
        for seed, path in checkpoints.items():
            checked = unsynced_path(path, ROOT, private_root=ckpt)
            if checked.exists() and (not checked.is_file() or checked.stat().st_nlink != 1):
                raise ValueError('linked checkpoint or non-regular checkpoint is not allowed')
            checkpoints[seed] = checked
    opt = cfg['registry']
    joined = {n: studies[n] for n in FAMILIES if arm is None or n in arm_families(arm)}
    renal_scoring = tuple(joined) if arm is None else RENAL_TRAIN
    nfold = legacy['folds']
    by = {n: fold_split(s['fold'], fold, nfold) for n, s in joined.items()}
    proper = {n: i[0] for n, i in by.items()}
    if any(min(map(len, i)) == 0 for i in by.values()):
        raise ValueError('joint study has an empty locked proper, calibration or test fold')
    cal_groups = np.concatenate([s['group'][by[n][1]] for n, s in joined.items()])
    test_groups = np.concatenate([s['group'][by[n][2]] for n, s in joined.items()])
    trials, pick_folds = [], []
    for repeat in range(opt.get('inner_repeats', 1)):
        vfold = (fold+2+repeat) % nfold
        val = {n: i[joined[n]['fold'][i] == vfold] for n, i in proper.items()}
        fit_rows = {n: i[joined[n]['fold'][i] != vfold] for n, i in proper.items()}
        _guard_development(joined, fit_rows, val, cal_groups, test_groups)
        args = {'rotation': repeat, 'guard': guard} if arm is not None else {}
        ab, picks = _fit_variation(joined, fit_rows, val, cfg, legacy, seeds[0]+fold+repeat, device, bf16, **args)
        trials.append(ab)
        pick_folds.append(picks)
    if arm is not None:
        selected, scores = _select_renal_trials({k: v for a in trials for k, v in a['_renal_trials'].items()}, opt)
    else:
        selected, scores = _select_trial([t.get('_selection_choice', {}) for t in trials], opt)
    final_cfg = _trial_config(cfg, selected)
    final_cfg['torch']['logical_steps'] = ((cfg['renal_4d']['torch_budget_cpu'] if arm is not None else
                                            cfg['torch'].get('pilot_steps', 0)) if not bf16 else 0)
    picks = {k: sum(p.get(k, False) for p in pick_folds) >= max(1, (len(pick_folds)+1)//2)
             for k in set().union(*pick_folds)}
    ablations = defaultdict(lambda: defaultdict(list))
    for n in joined:
        for rec in trials:
            ablations[n]['development_folds'].append({k: v for k, v in rec.get(n, {}).items() if k != 'clock_sensitivity'})
        rec = trials[0].get(n, {})
        if 'clock_sensitivity' in rec:
            ablations[n]['clock_folds'].append({'outer_fold': fold, 'strict': rec['full'], 'date_proxy': rec['clock_sensitivity']})
        ablations[n]['selection'].append({'outer_fold': fold, 'selected': selected, 'proper_brier_scores': scores})
    if arm is not None:
        for a in trials:
            a.pop('_renal_trials')
    pred, reference, stats = {n: [] for n in renal_scoring}, {n: [] for n in renal_scoring}, defaultdict(lambda: defaultdict(list))
    prepared, provenance = {}, {}
    ckpt.mkdir(exist_ok=True)
    chunk = cfg['torch']['microbatch']
    for seed in seeds:
        key = training_identity(source, conf, fold, seed, {'device': device, 'bf16': bf16, 'candidate': selected, 'arm': arm})
        provenance[seed] = key
        epochs = cfg['torch']['a100_epochs'] if bf16 else cfg['torch']['pilot_epochs']
        hist_mode = 'recorded' if final_cfg['torch']['architecture'].get('recorded_history') else (selected != 'no_history')
        if arm is not None and selected == opt['ablation_stages']['A0']:
            hist_mode = False
        args = {'guard': guard} if guard is not None else {}
        net, inp, check = fit_joint(joined, proper, final_cfg, device, bf16, seed, epochs, checkpoints[seed], key, hist_mode, **args)
        if defer_score and not prepared:
            model_spec = joint_model_spec(inp, final_cfg, device)
            for n in renal_scoring:
                _, ca, te = by[n]
                prepared[n] = prepare_scoring_input(inp, n, np.r_[ca, te], chunk, guard=guard)
        for n in renal_scoring:
            p, ca, te = by[n]
            if not defer_score:
                pred[n].append(predict(net, inp, n, np.r_[ca, te], chunk, bf16))
            ref_rows = np.random.default_rng([legacy['seed'], fold]).permutation(p)[:opt['shapley_reference_rows']]
            values = predict(net, inp, n, ref_rows, chunk, bf16)
            ref_entry = {k: values[k].mean(0, dtype=float) for k in ('blocks', 'binary_blocks', 'lab_blocks', 'member_blocks') if k in values}
            if 'wide_log_quantiles' in values:
                ref_entry['wide_log_quantiles'] = values['wide_log_quantiles'][:1]
            if arm is not None:
                ref_entry['proper_lab_axis'] = values['quantiles'][:, :, 1]
            reference[n].append(ref_entry)
            stats[n]['fit_receipts'].append({'fold': fold, 'seed': seed, **check})
        del net, inp
    if defer_score:
        matched = {}
        for n in renal_scoring:
            if guard is not None:
                guard(force=True)
            matched[n] = _fold_references(n, joined[n], *by[n], cfg, legacy, arm)
        if guard is not None:
            guard(force=True)
        return _plain_fold_data({'fold': fold, 'seeds': tuple(seeds), 'selected': selected,
            'by': {n: by[n] for n in renal_scoring}, 'renal_scoring': renal_scoring,
            'reference': reference, 'stats': stats, 'ablations': ablations, 'picks': picks, 'arm': arm,
            'model_spec': model_spec, 'device': device, 'bf16': bf16, 'chunk': chunk, 'provenance': provenance,
            'prepared': prepared, 'matched': matched, 'alignment': {n: _score_alignment(joined[n]) for n in renal_scoring},
            'clock_families': tuple(n for n in renal_scoring if 'clock_sensitivity' in joined[n])})
    return {'fold': fold, 'seeds': tuple(seeds), 'selected': selected, 'by': by, 'joined': joined,
            'renal_scoring': renal_scoring, 'pred': pred, 'reference': reference, 'stats': stats,
            'ablations': ablations, 'picks': picks}


def score_saved_fold(studies, legacy, cfg, fitted, checkpoint_dir, *, arm, guard=None):
    """Score one deferred fold with the matching final weights, never refitting.

    For ablation arms the caller needs only renal study views with the fields in
    _SCORE_FIELDS, in locked order. Static features and history are fit artifacts.
    """
    names = RENAL_TRAIN if arm is not None else tuple(n for n in FAMILIES if n in studies)
    if fitted['arm'] != arm or fitted['renal_scoring'] != names:
        raise ValueError('fitted arm or score family alignment changed')
    for n in names:
        if not all(np.array_equal(a, b) for a, b in zip(fold_split(studies[n]['fold'], fitted['fold'], legacy['folds']),
                                                      fitted['by'][n], strict=True)) or _score_alignment(studies[n]) != fitted['alignment'][n]:
            raise ValueError(f'{n} score row or role alignment changed')
    directory = Path(checkpoint_dir)
    if arm is not None:
        directory = unsynced_path(directory, ROOT, must_exist=True)
    models = []
    receipts = fitted['stats'][names[0]]['fit_receipts']
    for seed, receipt in zip(fitted['seeds'], receipts, strict=True):
        if guard is not None:
            guard(force=True)
        path = directory/f"joint-{fitted['fold']}-{seed}.pt"
        if arm is not None:
            path = unsynced_path(path, ROOT, private_root=directory, must_exist=True)
        models.append(load_scoring_model(path, fitted['model_spec'], fitted['device'], fitted['provenance'][seed], receipt['epochs']))

    def predictions(n):
        inputs = PreparedScoringInput(n, fitted['prepared'][n], cfg['registry']['daily_knots'])
        _, cal, test = fitted['by'][n]
        rows = np.arange(len(cal)+len(test))
        return [predict(model, inputs, n, rows, fitted['chunk'], fitted['bf16']) for model in models]

    return _score_fold(studies, legacy, cfg, fitted, predictions, arm=arm, guard=guard)


def score_fold(studies, legacy, cfg, fitted, *, arm=None):
    """Compatibility scorer for a fold fitted with in-memory predictions."""
    return _score_fold(fitted['joined'], legacy, cfg, fitted, fitted['pred'].__getitem__, arm=arm)


def _score_fold(studies, legacy, cfg, fitted, predictions, *, arm, guard=None):
    """Shared scientific scorer: risk, binary, lab, bands, mates and attribution."""
    opt = cfg['registry']
    by, renal_scoring = fitted['by'], fitted['renal_scoring']
    reference = fitted['reference']
    stats = defaultdict(lambda: defaultdict(list))
    for n, metrics in fitted['stats'].items():
        stats[n].update({k: list(v) for k, v in metrics.items()})
    picks, ablations, seeds = fitted['picks'], fitted['ablations'], fitted['seeds']
    knots, horizons = opt['daily_knots'], opt['horizons']
    models = defaultdict(lambda: defaultdict(list))
    bands, lab, matched_risk, matched_binary, neural_binary = (defaultdict(lambda: defaultdict(list)) for _ in range(5))
    inner = defaultdict(Counter)
    attribution = defaultdict(lambda: defaultdict(list))
    multiclass = defaultdict(list)
    paired_groups = defaultdict(list)
    for n in renal_scoring:
        if guard is not None:
            guard(force=True)
        p, ca, te = by[n]
        s = studies[n]
        matched = (_fold_references(n, s, p, ca, te, cfg, legacy, arm) if 'matched' not in fitted else fitted['matched'][n])
        t, d, yr = s['time'], s['cause'], s['recipient'][:, 5]
        ps = predictions(n)
        q, var = _mixture(ps)
        groups = s['group'][te]
        e = np.digitize(yr[te], opt['era_breaks'])
        e = np.where(np.isfinite(yr[te]), e, -1)
        _record_attribution(attribution[n], _endpoint_attribution(s, n, te, ca, ps, reference[n], knots, horizons),
                            e, s['donor_status'][te], strict_risk=arm is not None)
        if n != 'recovery':
            use = te[d[te] >= 0]
            km = CensorKM(*matched['km']) if matched['km'] is not None else None
            base = matched['risk']
            state = [_state_predictions(v, knots, horizons, len(ca)) for v in ps]
            test_cif = [v[:, :, 1] for v in state]
            ens = np.mean(test_cif, axis=0)
            ens_state = np.mean(state, axis=0) if arm is not None else None
            for j, h in enumerate(horizons):
                if h not in base or km is None:
                    continue
                y, w = horizon_status(t[use], d[use], h, km)
                ok = d[te] >= 0
                if not np.array_equal(base[h][:, :2], np.c_[y, w]):
                    raise AssertionError('risk comparator support changed')
                matched_risk[n][h].append(base[h])
                row = np.c_[y, ens[ok, j], w, e[ok], s['recipient'][te[ok], 1], s['stratum'][te[ok]]]
                models[n][h].append(row)
                if arm is not None:
                    cat, ws = horizon_categories(t[use], d[use], h, km)
                    if not np.array_equal(w, ws):
                        raise AssertionError('multinomial censor weights changed')
                    mc = _multiclass_scores(ens_state[ok, j], cat, w)
                    multiclass[n, h].append((len(cat), mc.sum(0), int((w > 0).sum())))
                    paired_groups[n, h].append(s['group'][use])
                for seed, v in zip(seeds, test_cif):
                    models[n][h, seed].append(np.c_[y, v[ok, j], w])
            for h in horizons:
                r = _bands(s, ca, te, ps, cfg, legacy, h, matched['censor_rates'])
                if r is not None:
                    bands[n][h].append((r, groups))
            h = horizons[0]
            if n == 'kidney':
                report = _mate_report(s, te, [{k: x[len(ca):] for k, x in v.items()} for v in ps], ens[:, 0], knots, h,
                                      cfg['survival']['censor_floor'], km)
                for key, values in report.items():
                    stats[n][key].extend(values)
        yb = s['binary']
        for j, base in matched['binary'].items():
            ev = yb[te, j] >= 0
            matched_binary[n][j].append(base)
            for lab_name, v in [('ensemble', np.mean([r['binary'][len(ca):, j] for r in ps], axis=0)),
                                *((str(seed), r['binary'][len(ca):, j]) for seed, r in zip(seeds, ps))]:
                neural_binary[n][j, lab_name].append(np.c_[yb[te[ev], j], v[ev], te[ev]])
        for j, baseline in enumerate(matched['lab']):
            selected = picks.get((n, j), False)
            key = f'lab{j+1}'
            inner[n][f'{key}_signed_folds'] += int(selected)
            b = _lab_fit(q, np.sqrt(var), s, p, ca, te, legacy, j, baseline)
            if b is None:
                continue
            b['v7_development_selected'] = b['v7_signed' if selected else 'v7_excess']
            if arm is not None:
                ix = np.r_[ca, te]
                proper_axis = np.mean([z['proper_lab_axis'][:, j] for z in reference[n]], axis=0)
                b['csc'] = _csc_lab_fold(q[:, j], var[:, j], s['lab'][ix, j], s['group'][ix], len(ca), proper_axis,
                                         cfg['renal_4d'], legacy['lab_support_mg_dl'])
            lab[n]['ensemble', key].append(b)
            if len(seeds) > 1:
                for seed, v in zip(seeds, ps):
                    qi, vi = _mixture([v])
                    b = _lab_fit(qi, np.sqrt(vi), s, p, ca, te, legacy, j, baseline)
                    b['v7_development_selected'] = b['v7_signed' if selected else 'v7_excess']
                    lab[n][str(seed), key].append(b)
    shard = {'fold': fitted['fold'], 'seeds': seeds, 'models': {n: {h: rows for h, rows in blocks.items()} for n, blocks in models.items()},
             'bands': bands, 'lab': lab, 'matched_risk': matched_risk, 'matched_binary': matched_binary,
             'neural_binary': neural_binary, 'inner': inner, 'attribution': attribution,
             'stats': stats, 'ablations': ablations, 'multiclass': multiclass, 'paired_groups': paired_groups}
    if arm is not None:
        shard['clock_families'] = (fitted['clock_families'] if 'clock_families' in fitted else
                                   tuple(n for n in renal_scoring if 'clock_sensitivity' in studies[n]))
    if guard is not None:
        guard(force=True)
    return shard


def _merged_fold_metrics(parts, *, renal, pooled=None):
    rows = np.concatenate(parts) if pooled is None else pooled
    if not renal:
        return _safe_metrics(rows)
    if not len(rows):
        return None
    y, p, w = rows.T
    # Keep the frozen pooled denominators and Brier arithmetic; only ranking uses
    # foldwise sorted runs. Derive the runs from the retained science rows instead
    # of serializing a duplicate copy for each method and subgroup.
    if not np.isfinite(p).all():
        raise ValueError('invalid held-out probabilities')
    auc = merge_auc_runs(sorted_auc_runs(*part.T) for part in parts)
    keep = (y >= 0) & (w > 0)
    obs_y, weight = y[keep], w[keep]
    delta = (obs_y-p[keep])**2
    total = weight.sum()
    return {'n': len(y), 'cases': int((obs_y == 1).sum()), 'controls': int((obs_y == 0).sum()),
            'unknown': int((y < 0).sum()), 'auc': auc,
            'ipcw_brier': float(weight@delta/len(y)) if total else None,
            'hajek_brier': float(weight@delta/total) if total else None,
            'effective_support': float(total**2/(weight@weight)) if total else 0.}


def merge_fold_scores(studies, legacy, cfg, shards, *, arm=None, paired=None):
    """Merge per-fold score shards into the receipt records; no model access and no refit."""
    opt = cfg['registry']
    renal_scoring = FAMILIES if arm is None else RENAL_TRAIN
    def metrics(parts, pooled=None):
        return _merged_fold_metrics(parts, renal=arm is not None, pooled=pooled)
    seeds = tuple(shards[0]['seeds'])
    matched_risk = defaultdict(lambda: defaultdict(list))
    matched_binary = defaultdict(lambda: defaultdict(list))
    neural_binary = defaultdict(lambda: defaultdict(list))
    multiclass = defaultdict(list)
    paired_groups = defaultdict(list)
    models = defaultdict(lambda: defaultdict(list))
    lab = defaultdict(lambda: defaultdict(list))
    bands = defaultdict(lambda: defaultdict(list))
    inner = defaultdict(Counter)
    stats = defaultdict(lambda: defaultdict(list))
    attribution = defaultdict(lambda: defaultdict(list))
    ablations = defaultdict(lambda: defaultdict(list))
    for shard in shards:
        for n in renal_scoring:
            for h, blocks in shard['matched_risk'].get(n, {}).items():
                matched_risk[n][h].extend(blocks)
            for j, blocks in shard['matched_binary'].get(n, {}).items():
                matched_binary[n][j].extend(blocks)
            for key, blocks in shard['neural_binary'].get(n, {}).items():
                neural_binary[n][key].extend(blocks)
            for key, blocks in shard['lab'].get(n, {}).items():
                lab[n][key].extend(blocks)
            for h, blocks in shard['bands'].get(n, {}).items():
                bands[n][h].extend(blocks)
            inner[n].update(shard['inner'].get(n, {}))
            for key, values in shard['stats'].get(n, {}).items():
                stats[n][key].extend(values)
            for (endpoint, era, donor), moments in shard['attribution'].get(n, {}).items():
                attribution[n][endpoint, era, donor].extend(moments)
            for key, values in shard['ablations'].get(n, {}).items():
                ablations[n][key].extend(values)
            for h, rows in shard['models'].get(n, {}).items():
                models[n][h].extend(rows)
        for key, blocks in shard['multiclass'].items():
            multiclass[key].extend(blocks)
        for key, blocks in shard['paired_groups'].items():
            paired_groups[key].extend(blocks)
    records = {}
    for n in renal_scoring:
        s = studies[n]
        out = {'status': 'measured', 'n': len(s['group']), 'components': len(np.unique(s['group'])),
               'fit_receipts': stats[n]['fit_receipts'], 'development_ablation': ablations[n]['development_folds'],
               'development_calibration_choice': dict(inner[n]), 'risk': {}, 'binary': {}, 'lab_intervals': {}, 'subgroups': {}}
        for h, blocks in matched_risk[n].items():
            a = np.concatenate(blocks)
            b = np.concatenate(models[n][h])
            seed_score = {str(seed): metrics(models[n][h, seed]) for seed in seeds}
            m = {k: [z[k] for z in seed_score.values() if z[k] is not None] for k in ('auc', 'ipcw_brier', 'hajek_brier')}
            out['risk'][str(h)] = {'ridge': metrics([v[:, [0, 2, 1]] for v in blocks], a[:, [0, 2, 1]]),
                                   'boost': metrics([v[:, [0, 3, 1]] for v in blocks], a[:, [0, 3, 1]]),
                                   'ensemble': metrics([v[:, :3] for v in models[n][h]], b[:, :3]), 'seeds': seed_score,
                                   'seed_mean': {k: float(np.mean(v)) if v else None for k, v in m.items()}}
            if arm is not None:
                total, mc, count = zip(*multiclass[n, h])
                sums = np.sum(mc, axis=0)/sum(total)
                out['risk'][str(h)]['multinomial_ipcw'] = {'log_loss': float(sums[0]), 'brier': float(sums[1]),
                    'resolved_with_support': sum(count), 'denominator': sum(total)}
                if h == 365:
                    groups_h = np.concatenate(paired_groups[n, h])
                    if paired is not None:
                        paired[n] = (b[:, 1], a[:, 0], a[:, 1], groups_h)
                    else:
                        lock = cfg['renal_4d']
                        out['risk'][str(h)]['paired'] = {tag: paired_component_delta(b[:, 1], a[:, col], a[:, 0], a[:, 1], groups_h,
                            n_boot=lock['bootstrap_draws'], seed=legacy['seed']+lock['bootstrap_seed_offset'])
                            for tag, col in (('ridge', 2), ('boost', 3))}
            subgroup = {}
            for col, kind in ((3, 'era'), (4, 'female'), (5, 'reporting_phenotype')):
                if col == 5 and not n.startswith('thoracic'):
                    continue
                subgroup[kind] = {str(int(g)): metrics([v[v[:, col] == g, :3] for v in models[n][h]], b[b[:, col] == g, :3])
                                  for g in np.unique(b[:, col][np.isfinite(b[:, col])]) if (b[:, col] == g).sum() >= opt['min_scored_for_strata']}
            out['subgroups'][str(h)] = subgroup
        for j, blocks in matched_binary[n].items():
            parts = {tag: [b[:, [0, i, 3]] for b in blocks] for tag, i in [('ridge', 1), ('boost', 2)]}
            parts.update({tag: v for (col, tag), v in neural_binary[n].items() if col == j})
            values = {tag: np.concatenate(v) for tag, v in parts.items()}
            binary = {}
            for tag, val in values.items():
                if arm is None:
                    binary[tag] = horizon_metrics(val[:, 0], val[:, 1], np.ones(len(val)))
                else:
                    binary[tag] = metrics([np.c_[b[:, :2], np.ones(len(b))] for b in parts[tag]])
                if n == 'kidney':
                    full = np.full(len(s['group']), np.nan)
                    full[val[:, 2].astype(int)] = val[:, 1]
                    binary[tag]['pair_accuracy'] = _pair_accuracy(s['pair'], s['binary'][:, j], full)
                out['binary'][f'endpoint{j+1}'] = binary
            if paired is not None and n == 'recovery' and j == 1:
                b = values['ensemble']
                paired[n] = (b[:, 1], b[:, 0], np.ones(len(b)), s['group'][b[:, 2].astype(int)])
        for tag in ('ensemble', *(str(seed) for seed in seeds if len(seeds) > 1)):
            r = _lab_summaries({key: b for (lane, key), b in lab[n].items() if lane == tag}, legacy)
            if r:
                out['lab_intervals'][tag] = r
        out['lab_capture'] = {f'lab{i+1}': {'observed': int(np.isfinite(y).sum()), 'eligible': len(y)} for i, y in enumerate(s['lab'].T)}
        if n == 'living':
            out['lab_target_map'] = {'lab1': 'donor SCr', 'lab2': 'recipient SCr'}
        out['survival'] = {str(h): summary(list(v), np.concatenate(g), legacy['bootstraps'], legacy['seed'])
                           for h, folds_ in bands[n].items() if folds_ for v, g in [zip(*folds_)]}
        out['architecture_selection'] = ablations[n]['selection']
        by_endpoint = defaultdict(lambda: defaultdict(dict))
        for (endpoint, era, donor), moments in attribution[n].items():
            by_endpoint[endpoint][era][donor] = attribution_summary(moments, opt['min_scored_for_strata'])
        if by_endpoint:
            out['predictive_attribution'] = {'scope': 'three prediction blocks; observed-label or survival-eligible rows; not preventability',
                                             'within_fold_reference': 'frozen proper rows separately for each seed',
                                             'endpoints': {k: dict(v) for k, v in by_endpoint.items()}}
        has_clock = ('clock_sensitivity' in s if arm is None else
                     any(n in shard.get('clock_families', ()) for shard in shards))
        if opt['clinical_clock_sensitivity'] and has_clock:
            clock_rows = ablations[n]['clock_folds']
            out['clinical_clock_sensitivity'] = {'status': 'measured' if clock_rows else 'blocked',
                'scope': 'inner development, matched rows/folds/seed; event timestamps are not clinical availability',
                'folds': clock_rows}
        if n == 'kidney':
            mat = np.asarray(stats[n]['cif_pairs'])
            out['mates'] = {k: {'pairs': len(v), 'mean': np.mean(v).item() if v else None} for k in ('conditional_nll', 'paired_first_lab_absolute_error')
                            if (v := stats[n][k]) is not None}
            out['mates']['cif_difference'] = {'pairs': len(mat), 'mean_signed_risk_difference': float(mat[:, 0].mean()) if len(mat) else None,
                                               'ipcw_difference_mse': float(mat[:, 1].mean()) if len(mat) else None}
            out['mates']['max_absolute_donor_term_gap'] = max(stats[n]['donor_log_rate_gap'], default=None)
        records[n] = out
    return records


def kidney_clock_sensitivity(strict, date_proxy, legacy, cfg, *, guard):
    """Recorded-date sensitivity on the matched ridge and boosted comparators only."""
    scope = 'non-primary; specimen date is not proof of clinical availability'
    if set(date_proxy) != {'compat', 'residual_compat'}:
        raise ValueError('clock proxy must not change outcomes, roles, or the donor input')
    alt = dict(strict, **date_proxy)
    options = cfg['registry']
    raw = [_strict_static('kidney', s) for s in (strict, alt)]
    t, d, fold = (strict[k] for k in ('time', 'cause', 'fold'))
    pairs = defaultdict(list)
    for f in range(legacy['folds']):
        guard(force=True)
        p, _, te = fold_split(fold, f, legacy['folds'])
        te = te[d[te] >= 0]
        if not len(p) or not len(te):
            continue
        a, b = (_risk_fold(strict, p, te, x, Scale.fit(x[p]), fold, t, d, options['horizons'],
                           legacy, None, legacy['kidney_knots']) for x in raw)
        if a.keys() != b.keys():
            raise ValueError('strict/proxy horizon support changed')
        for h in a:
            if not np.array_equal(a[h][:, :2], b[h][:, :2]):
                raise ValueError('strict/proxy outcome or censoring weights changed')
            pairs[h].append(np.column_stack((a[h], b[h][:, 2:4], strict['group'][te])))
    comparisons = {}
    for h, blocks in pairs.items():
        y, w, ridge_a, boost_a, ridge_b, boost_b, group = np.concatenate(blocks).T
        lock = cfg['renal_4d']
        comparisons[str(h)] = {
            model: paired_component_delta(b, a, y, w, group, n_boot=lock['bootstrap_draws'],
                                          seed=legacy['seed']+lock['bootstrap_seed_offset'])
            for model, a, b in (('ridge', ridge_a, ridge_b), ('boost', boost_a, boost_b))}
    return {'status': 'measured' if comparisons else 'blocked', 'scope': scope, 'paired': comparisons}


def run_renal_eval(studies, legacy, cfg, work, conf, source, records, *, arm, device, bf16, seeds, guard=None):
    """Ancillary strict lanes: CNI composite, recovery sensitivity, isolated recipient-SCr transfer."""
    opt = cfg['registry']
    recovery = studies['recovery']
    records['recovery']['sensitivity'] = recovery_study(recovery, legacy, opt['cni'])
    records['recovery']['v6_comparator'] = recovery_model(recovery, legacy)
    records['thoracic_cni'] = cni_study(studies['cni_primary'], studies.get('cni_secondary'), legacy, opt, cfg['survival'])
    if 'cni_proxy' in studies:
        records['thoracic_cni']['recorded_visit_date_sensitivity'] = cni_study(studies['cni_proxy'], None, legacy, opt, cfg['survival'])
    if guard is not None:
        guard(force=True)
    if arm is not None:
        transfer = _renal_transfer(studies, legacy, cfg, device, bf16, seeds[0], guard=guard)
        records['renal_transfer'] = {'status': 'measured' if transfer else 'blocked',
                                    'scope': 'isolated recipient SCr; primary weights not modified',
                                    **({'target_studies': transfer} if transfer else {'reason': 'insufficient recipient SCr support'})}
    else:
        joined = {n: studies[n] for n in FAMILIES}
        records['thoracic_transfer'] = _evaluate_transfer(joined['thoracic365'], legacy, cfg, work, source, conf, device, bf16, seeds)
        for n, result in _renal_transfer(joined, legacy, cfg, device, bf16, seeds[0]).items():
            records[n]['renal_transfer'] = result
    return records


def registry_studies(studies, legacy, cfg, work, conf, source, device, bf16, seeds, *, guard=None, paired=None):
    """One-arm registry pass: the exact composition of fit, score, merge and renal-eval stages."""
    opt = cfg['registry']
    arm = opt.get('ablation_arm')
    work = Path(work)
    if arm is not None:
        work = unsynced_path(work, ROOT, private_root=approved_private_root(), must_exist=True)
        FoldLock(source['global_graph_sha256'], source['locked_family_folds_sha256']).verify(
            {n: studies[n] for n in FAMILIES}, legacy['folds'])
    shards = []
    for fold in range(legacy['folds']):
        fitted = fit_fold(studies, legacy, cfg, work, conf, source, device, bf16, seeds, fold, arm=arm, guard=guard)
        shards.append(score_fold(studies, legacy, cfg, fitted, arm=arm))
        if arm is not None:
            gc.collect()
            if guard is not None:
                guard(force=True)
    records = merge_fold_scores(studies, legacy, cfg, shards, arm=arm, paired=paired)
    if paired is not None:
        return records
    return run_renal_eval(studies, legacy, cfg, work, conf, source, records, arm=arm, device=device, bf16=bf16, seeds=seeds, guard=guard)


def registry_aux_ablation(studies,legacy,cfg,work,conf,source,device,bf16,seeds,*,guard):
    arm_rows, arm_status = {}, {}
    for arm in ARMS:
        folder = work/arm
        folder.mkdir()
        records = {}
        registry_studies(studies,legacy,renal_config(cfg,arm,device),folder,conf,source,device,bf16,seeds,
                         guard=guard,paired=records)
        arm_rows[arm] = records
        arm_status[arm] = 'measured' if set(records)==set(RENAL_TRAIN) else 'blocked'
        gc.collect()
    if 'blocked' in arm_status.values():
        return {'status':'blocked','arms':arm_status,'reason':'one or more registered renal endpoints lacked common support'}
    lock = cfg['renal_4d']
    comparison = paired_arms(arm_rows,n_boot=lock['bootstrap_draws'],seed=legacy['seed']+lock['bootstrap_seed_offset'])
    return {'status':'measured','arms':arm_status,'contrasts_vs_balanced':comparison,
            'global_graph_sha256':source['global_graph_sha256'],'scope':'retrospective, paired donor-component contrasts'}
