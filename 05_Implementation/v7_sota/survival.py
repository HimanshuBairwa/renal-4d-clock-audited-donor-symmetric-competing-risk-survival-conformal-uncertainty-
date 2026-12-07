from collections import Counter
from decimal import Decimal, ROUND_CEILING

import numpy as np
from scipy.special import logsumexp

from v5_frontier.clinical_pilot import RateFit
from v6_pan_optn.contracts import assign_folds, fold_split
from v6_pan_optn.experiments import Scale, _risk_fold, horizon_metrics, uae_benchmark
from v6_pan_optn.maths import CensorKM, coverage_bounds, horizon_status
from v8_renal.paired import paired_component_delta

from .events import Records, cause_payoff, coarsened_coverage, daily_cif, day_exposure, day_records, dr_cs
from .sets import component_max, component_mean, split_rank


MAX_LOWER_MONTH = 59
UAE_HINGES = np.array([45., 60., 75., 90.])
UAE_HINGE_SCALE = 15.


def uae_clinical_design(x, spec):
    """Six registered covariates plus four eGFR hinges and two centred interactions."""
    a = np.asarray(x, float)
    if a.ndim != 2 or a.shape[1] != 6 or not np.isfinite(a).all():
        raise ValueError('UAE clinical design requires exactly six finite base covariates')
    age, _, diabetes, egfr, sbp, _ = a.T
    hinges = spec.get('hinges', UAE_HINGES.tolist()) if spec else UAE_HINGES.tolist()
    scale = float(spec.get('hinge_scale', UAE_HINGE_SCALE)) if spec else UAE_HINGE_SCALE
    hinges = np.asarray(hinges, float)
    if hinges.shape != (4,) or not np.all(np.diff(hinges) > 0.) or scale <= 0.:
        raise ValueError('UAE hinges must be four increasing strata with a positive scale')
    knots = np.arange(45., 91., 15.)
    if not np.allclose(hinges, knots):
        raise ValueError('UAE hinges must be the prespecified 45/60/75/90 strata')
    return np.column_stack((a, np.maximum(egfr[:, None]-hinges, 0.)/scale,
                            ((age-60.)/10.)*((egfr-60.)/15.), ((sbp-120.)/20.)*diabetes))


def uae_clinical_options(opts):
    """The registered hinge fit uses the v8 event penalty; the control head stays unexpanded."""
    return {'event_l2': opts['rate_penalties'][0], 'censor_l2': opts['rate_penalties'][1],
            'censor_floor': opts['censor_floor'], 'seed': opts['seed'], 'folds': opts['folds']}


def fit_uae_event(proper, legacy, opts):
    """Clinical hinge event model on one proper role; callers keep the unexpanded control head."""
    knots = legacy['uae_knots']
    x = np.asarray(proper['x'], float)
    design = uae_clinical_design(x, {})
    if design.shape[1] != x.shape[1]+6:
        raise ValueError('UAE hinge design must append six columns to the base covariates')
    penalty = opts['rate_penalties'][0]
    model = RateFit(design, proper['time'], proper['cause'], knots, (1,), penalty)
    return {'model': model, 'features': int(design.shape[1]), 'penalty': float(penalty),
            'knots': list(knots), 'proper_rows': int(len(x))}


def uae_risk_estimate(data, legacy, opts, recipe, spec):
    """Preselected 60-month candidate: frozen v8 lane arithmetic with only the event model swapped.

    The v8 calibration/test roles, censoring head, Mondrian cutoff and dr_cs lower bands are reused
    unchanged, so the paired inference and all ten survival lanes stay comparable to the staged v8
    receipt. The rank-safe lower lanes are separate on the registered recipe: as locked in
    ``PROPOSED_LOCK_v8_1.json`` the clinical hinge ``RateFit`` is kept strictly for the 60-month
    point risk, while the rank lane refits a *separate unexpanded six-feature* ``RateFit`` and cuts
    its tiers on that fit's proper-role mass quantile. Hinge-based rank bands stay reportable as a
    transparent extra diagnostic: the v8 ``dr_cs_lower_mondrian`` lane and the
    ``dr_cs_lower_mondrian_rank`` lane are both logged under distinct keys, and no locked gate
    changes.
    """
    if recipe not in {'clinical_hinge_RateFit', 'identity_lean3'}:
        raise ValueError('unknown registered UAE recipe: ' + repr(recipe))
    x, t, d = data.x, data.time, data.cause
    g = np.unique(data.groups, return_inverse=True)[1]
    f = assign_folds(g, np.zeros(len(g)), legacy['seed'], legacy['folds'])
    k, h = legacy['uae_knots'], legacy['uae_knots'][-1]
    event_l2, censor_l2 = opts['rate_penalties']
    use_hinge = recipe == 'clinical_hinge_RateFit'
    bands, groups, pred, target, weights, ridge, at_high_risk, evaluation = ([] for _ in range(8))
    lower_rank = np.full(len(x), -1)
    rank_mondrian = np.full(len(x), -1)
    q_m = opts['uae_mondrian_quantile']
    uae_opts = dict(opts, mondrian_quantile=q_m)
    min_components = int(spec['min_cal_components_per_tier'])
    if not 1 <= min_components <= legacy['folds']*1000:
        raise ValueError('rank tier support minimum must be a positive component count')

    def design(rows):
        return uae_clinical_design(rows, {}) if use_hinge else rows

    for fold in range(legacy['folds']):
        proper, cal, test = fold_split(f, fold, legacy['folds'])
        event = RateFit(design(x[proper]), t[proper], d[proper], k, (1,), event_l2)
        censor = RateFit(x[proper], t[proper], d[proper], k, (0,), censor_l2)
        # Registered rank model: unexpanded six-feature proper RateFit, independent of the hinge head.
        rank_event = RateFit(x[proper], t[proper], d[proper], k, (1,), event_l2)
        rank_prop = uae_restricted_distribution(rank_event.predict(x[proper])[:, :, 0], k)
        rank_cutoff = float(np.quantile(rank_prop[:, -1], q_m))
        prop_mass = uae_restricted_distribution(event.predict(design(x[proper]))[:, :, 0], k)
        cutoff = float(np.quantile(prop_mass[:, -1], q_m))
        ev = np.r_[cal, test]
        rates = event.predict(design(x[ev]))[:, :, 0]
        mass = uae_restricted_distribution(rates, k)
        rank_rates = rank_event.predict(x[ev])[:, :, 0]
        rank_mass = uae_restricted_distribution(rank_rates, k)
        cr = censor.predict(x[ev])[:, :, 0]
        gh = np.exp(-_uae_cumulative_hazard(cr, k, np.arange(h + 1)))
        cal_record, test_record = day_records(t[cal], d[cal], h), day_records(t[test], d[test], h)
        bands.append(survival_fold(cal_record, test_record, g[cal], g[test], mass, gh, uae_opts,
                                   legacy['alpha'], mondrian_cutoff=cutoff))
        risk = predict_uae_risk_at_month(rates[len(cal):], k, float(h))
        km = CensorKM.fit(t[proper], d[proper])
        out, w = horizon_status(t[test], d[test], h, km)
        base = _risk_fold(None, proper, test, x, Scale.fit(x[proper]), f, t, d, [h], legacy, None, k).get(h)
        if base is not None and not np.array_equal(np.c_[out, w], base[:, :2]):
            raise ValueError('UAE candidate and Ridge do not share the same horizon labels and weights')
        pred.append(risk); target.append(out); weights.append(w); groups.append(g[test])
        ridge.append(None if base is None else base[:, 2])
        count = len(np.unique(g[cal][mass[:len(cal), -1] <= cutoff + 1e-12]))
        at_high_risk.append((mass[len(cal):, -1] <= cutoff + 1e-12,
                             min(count, len(np.unique(g[cal][mass[:len(cal), -1] > cutoff + 1e-12])))
                             >= opts['mondrian_min_components']))
        evaluation.append(test)
        rank_args = (cal_record, x[cal], x[test], {'spline_mass': rank_mass})
        rank_spec = {'tier_mass_quantile': q_m, 'max_lower_month': MAX_LOWER_MONTH,
                     'min_cal_components_per_tier': min_components, 'tier_cutoff': rank_cutoff}
        lower_rank[test] = uae_lower_rank(*rank_args, alpha=spec['lower_alpha'],
                                         spec=rank_spec, mondrian=False)['lower']
        rank_mondrian[test] = uae_lower_rank(*rank_args, alpha=spec['lower_alpha'],
                                             spec=rank_spec)['lower']
    y, p, w = map(np.concatenate, (target, pred, weights))
    g_all = np.concatenate(groups)
    paired = ({'status': 'blocked', 'reason': 'Ridge was not supported on every locked fold'}
              if any(r is None for r in ridge) else
              dict(paired_component_delta(p, np.concatenate(ridge), y, w, g_all,
                                          n_boot=spec['bootstrap_draws'], seed=spec['bootstrap_seed']),
                   status='measured'))
    paired['noninferiority_margin'] = opts['uae_noninf_delta']
    paired['brier_gate'] = bool(paired.get('brier_ci95') is not None
                                and paired['brier_ci95'][1] <= opts['uae_noninf_delta'])
    aci = paired.get('auc_ci95')
    paired['auc_gate'] = bool(aci is not None and paired['auc_valid_draws'] >= .95 * paired['draws']
                              and aci[0] >= -opts['uae_auc_margin'])
    high = np.concatenate([mask for mask, _ in at_high_risk])
    lower_mond = np.concatenate([b['lanes']['dr_cs_lower_mondrian']['bounds'][:, 0] for b in bands])
    mondrian = {'supported_folds': int(sum(supported for _, supported in at_high_risk)),
                'high_risk_rows': int(high.sum()),
                'high_risk_cap_only_rows': int((lower_mond[high] == h).sum())}
    mondrian['gate'] = bool(high.any() and mondrian['supported_folds'] == legacy['folds']
                            and mondrian['high_risk_cap_only_rows'] == 0)
    ix = np.concatenate(evaluation)
    rank_lower = lower_rank[ix]
    rank_mond = rank_mondrian[ix]
    if (rank_lower < 0).any() or (rank_mond < 0).any():
        raise ValueError('rank-safe bands did not cover every evaluation row')
    legacy_result = uae_benchmark(data, legacy)
    return {'status': 'measured', 'source_sha256': data.digest, 'unit': 'months', 'horizon': h,
            'people': len(g), 'risk_recipe': recipe,
            'rank_recipe': 'unexpanded_RateFit',
            'v7_ipcw60': horizon_metrics(y, p, w), 'paired_ridge_60': paired,
            'mondrian_high_risk': mondrian, 'matched_v6': legacy_result,
            'rank_lower': {'mean_lower': float(rank_lower.mean()),
                           'mean_band_length': float((h-rank_lower).mean()),
                           'coverage_bounds': list(coverage_bounds(t[ix], d[ix], rank_lower)),
                           'width_one_month': int((rank_lower == MAX_LOWER_MONTH).sum()),
                           'cap_only': int((rank_lower == h).sum())},
            'rank_mondrian_lower': {'mean_lower': float(rank_mond.mean()),
                                    'mean_band_length': float((h-rank_mond).mean()),
                                    'coverage_bounds': list(coverage_bounds(t[ix], d[ix], rank_mond)),
                                    'width_one_month': int((rank_mond == MAX_LOWER_MONTH).sum()),
                                    'cap_only': int((rank_mond == h).sum())},
            'survival': summary(bands, g_all, legacy['bootstraps'], legacy['seed'])}


def uae_ht_brier(y, p, w):
    """Horvitz-Thompson Brier denominator: every target row including zero-weight censored rows."""
    y, p, w = (np.asarray(v, float) for v in (y, p, w))
    if y.shape != p.shape or y.shape != w.shape or y.ndim != 1 or not len(y):
        raise ValueError('HT Brier requires aligned rows')
    if not np.isin(y, [-1, 0, 1]).all() or (w[y < 0] != 0.).any() or (w < 0.).any():
        raise ValueError('weight must be zero for unknown rows and HT needs known labels')
    return float(np.sum(w*(y-p)**2)/len(y))


def continuous_payoff(months, cause, rate_events, rate_censor, knots, lower):
    """Analytic continuous-time payoff for the separated lower-band diagnostic.

    Integrates the fitted event/censor hazards on absolute elapsed months with breakpoints at the
    event knots and at lower-1, where the endpoint payoff 1{ceil(V)>=L} jumps.
    """
    k = np.asarray(knots, float)
    h = k[-1]
    t = np.minimum(np.asarray(months, float), h)
    stay = (months > h) | ((cause == 1) & (months <= h))
    L = np.maximum(0, np.asarray(lower)-1)
    rr = np.asarray(rate_events, float)
    cc = np.asarray(rate_censor, float)

    def cumulative(grid, rates):
        return np.einsum('ij,ij->i', rates, np.clip(grid[:, None]-k[:-1], 0., np.diff(k)))
    initial_c = cumulative(t, cc)
    observed = (np.minimum(np.ceil(months), h) >= lower)
    r_L = cumulative(L, rr)
    stay_mass = np.exp(cumulative(np.minimum(L, t), rr)-r_L)
    out = np.where(stay, observed*np.exp(initial_c), stay_mass*np.exp(initial_c))
    for j in range(len(k)-1):
        start = np.full(len(t), k[j])
        stop = np.minimum(t, k[j+1])
        for a, b, before in ((start, np.minimum(stop, L), True), (np.maximum(start, L), stop, False)):
            width = np.maximum(0., b-a)
            baseline = np.exp(cumulative(np.minimum(a, L), rr)-r_L+cumulative(a, cc))
            slope = (rr[:, j]+cc[:, j]) if before else cc[:, j]
            integral = np.divide(np.expm1(width*slope), slope, out=width.copy(), where=slope != 0.)
            out -= cc[:, j]*baseline*integral
    return out


def continuous_aipc(months, cause, lower, *, horizon, event_rate, censor_rate):
    """Exact continuous-time AIPC score for constant fitted event/censor hazards.

    score_i = Δ Z(V)/Ĝ(τ) + (1−Δ) m̂(τ)/Ĝ(τ) − ∫₀^τ m̂(s) dΛ̂_C(s)/Ĝ(s), with
    m̂(s)=exp(−λ_E·max(L−1−s,0)) the fitted conditional payoff mean and Ĝ(s)=exp(−λ_C s).
    Diagnostic only: used to show the discrete working score is biased under a mismatched clock.
    """
    t = np.asarray(months, float)
    d = np.asarray(cause, int)
    if t.ndim != 1 or d.shape != t.shape or not np.isfinite(t[d >= 0]).all() or (t[d >= 0] < 0.).any():
        raise ValueError('AIPC needs aligned observed times and causes')
    if not 0. < event_rate < 1. or not 0. < censor_rate < 1. or horizon <= 0.:
        raise ValueError('AIPC rates must be interior probabilities per month')
    lam = float(event_rate)
    beta = float(censor_rate)
    cap = np.minimum(t, float(horizon))
    known = d >= 0
    event = (d == 1) & (t <= horizon)
    jump = float(lower)-1.
    payoff = (np.ceil(cap) >= lower) if lower > 0 else np.ones(len(t))
    m_at = np.where(cap < jump, np.exp(-lam*np.maximum(jump-cap, 0.)), 1.)
    g_at = np.exp(-beta*cap)
    # ∫₀^τ β m(s) Ĝ(s)^-1 ds over the two pieces split at the payoff jump J=lower-1.
    a = np.minimum(cap, jump)
    integral = beta*np.exp(-lam*jump)*np.expm1((lam+beta)*a)/(lam+beta)
    integral = integral+np.where(cap > jump, np.exp(beta*cap)-np.exp(beta*jump), 0.)
    direct = np.where(event, payoff/g_at, 0.)
    censored = known & ~event
    aug = np.where(censored, m_at/g_at, 0.)
    corr = np.where(known, integral/g_at, 0.)
    return direct+aug-corr


def rates_to_daily(rates):
    r = np.asarray(rates,float)
    total = r.sum(-1,keepdims=True)
    return np.log(r/total*-np.expm1(-total))+total


def _uae_cumulative_hazard(rates: np.ndarray, knots, months: np.ndarray | float) -> np.ndarray:
    r, k, h = np.asarray(rates, float), np.asarray(knots, float), np.asarray(months, float)
    if (r.ndim != 2 or k.shape != (r.shape[1]+1,) or k[0] != 0. or k[-1] != 60.
            or not np.all(np.isfinite(k)) or not np.all(np.diff(k) > 0.)
            or not np.all(np.isfinite(r) & (r >= 0.)) or not np.all(np.isfinite(h) & (h >= 0.) & (h <= k[-1]))):
        raise ValueError('UAE needs finite rates on its locked 0–60 month clock')
    exposure = np.clip(h[..., None] - k[:-1], 0., np.diff(k))
    return r @ exposure.T


def predict_uae_risk_at_month(rates: np.ndarray, knots, month: float) -> np.ndarray:
    """Continuous event risk at a month, without a STAR day-zero increment."""
    if np.ndim(month) != 0:
        raise ValueError('predict one elapsed month at a time')
    return -np.expm1(-_uae_cumulative_hazard(rates, knots, month))


def uae_restricted_distribution(rates: np.ndarray, knots) -> np.ndarray:
    """Recorded month bins (j-1,j] and the final restricted atom at month 60."""
    hazard = _uae_cumulative_hazard(rates, knots, np.arange(60.))
    increments = np.exp(-hazard[:, :-1]) * -np.expm1(-np.diff(hazard, axis=1))
    return np.column_stack((np.zeros(len(hazard)), increments, np.exp(-hazard[:, -1])))


def censor_grid(rates,knots,horizon):
    return np.exp(-np.asarray(rates,float)@day_exposure(knots,np.arange(1,horizon+2)).T)


def restricted_distribution(eta,knots,horizon):
    survive,cif = daily_cif(eta,knots,np.arange(horizon+1))
    s = np.column_stack((np.ones(len(survive)),survive[:,:-1]))
    mass = np.maximum(0.,s-survive)
    mass[:,-1] = s[:,-1]
    prob = np.maximum(0.,np.diff(cif,axis=1,prepend=np.zeros_like(cif[:,:1])))
    return mass,prob


def _tail_conditional(mass,payoff_mass):
    num = np.cumsum(payoff_mass[:,::-1],axis=1)[:,::-1]
    den = np.cumsum(mass[:,::-1],axis=1)[:,::-1]
    return np.clip(np.divide(num,den,out=np.zeros_like(num),where=den>0.),0.,1.)


def cause_scores(eta,censor,record,knots,horizon,causes,floor):
    m,cif = restricted_distribution(eta,knots,horizon)
    g = censor_grid(censor,knots,horizon)
    y = cause_payoff(record,causes)
    use = g[:,-1]>=floor
    rows = np.arange(len(y))
    payoff = np.full(len(y),np.nan)
    model = cif[:,:,np.array(causes)-1].sum((1,2))
    if use.any():
        conditional = _tail_conditional(m,cif[:,:,np.array(causes)-1].sum(2))
        payoff[use] = dr_cs(record.stop[use],record.last_complete[use],y[use],g[use],conditional[use])
    weight = np.where(use & np.isfinite(y), 1./np.maximum(g[rows,record.stop],floor), 0.)
    return model,payoff,y,weight,use


def _band(center,radius,horizon):
    return np.c_[np.maximum(0,center-radius),np.minimum(horizon+1,center+radius+1)]


def _covered(record,band):
    return coarsened_coverage(record.stop,record.upper,band[:,0],band[:,1])


def _band_score(record,band,mass,g,floor):
    full = (band[:,0]==0)&(band[:,1]==mass.shape[1])
    use = (g[:,-1]>=floor)&~full
    out = np.ones(len(band))
    if use.any():
        d = np.arange(mass.shape[1])[None,:]
        ins = (d>=band[:,0,None])&(d<band[:,1,None])
        u,c = record.stop[use],record.last_complete[use]
        y = np.where(c>=u,ins[use,u],np.nan)
        m = _tail_conditional(mass[use],mass[use]*ins[use])
        out[use] = dr_cs(u,c,y,g[use],m)
    return out


def _centers(mass):
    return np.argmax(np.cumsum(mass,axis=1)>=.5,axis=1)


DR_LANES = ('dr_cs', 'dr_cs_asymmetric', 'dr_cs_lower')


def _grid(lane,opts):
    base = lane[:-len('_mondrian')] if lane.endswith('_mondrian') else lane
    return opts['lower_grid'] if base=='dr_cs_lower' else opts['band_grid']


def _model_band(mass,center,lane,factor,asymmetry):
    base = lane[:-len('_mondrian')] if lane.endswith('_mondrian') else lane
    h = mass.shape[1]-1
    if factor==1.:
        return np.tile([0,h+1],(len(mass),1))
    if base=='dr_cs_lower':
        cdf = np.cumsum(mass,axis=1)
        cdf[:,-1] = 1.
        lower = np.argmax(cdf>=1-factor,axis=1)
        return np.c_[lower,np.full(len(mass),h+1)]
    if base=='dr_cs_quantile':
        cdf = np.cumsum(mass,axis=1)
        cdf[:,-1] = 1.
        return np.c_[np.argmax(cdf>=(1.-factor)/2.,axis=1),np.argmax(cdf>=(1.+factor)/2.,axis=1)+1]
    if base=='dr_cs_asymmetric':
        left,right = np.ceil(h*factor*np.asarray(asymmetry)).astype(int)
        return np.c_[np.maximum(0,center-left),np.minimum(h+1,center+right+1)]
    return _band(center,int(np.ceil(h*factor)),h)


def survival_candidates(record,mass,g,opts):
    h = mass.shape[1]-1
    center = _centers(mass)
    floor = opts['censor_floor']
    unsupported = g[:,-1]<floor
    scores = {}
    lanes = (*DR_LANES,'dr_cs_quantile') if opts.get('quantile_bands') else DR_LANES
    for lane in lanes:
        by_factor = []
        for factor in _grid(lane,opts):
            bounds = _model_band(mass,center,lane,factor,opts['asymmetry'])
            bounds[unsupported] = [0,h+1]
            by_factor.append(_band_score(record,bounds,mass,g,floor))
        scores[lane] = np.column_stack(by_factor)
    worst = np.maximum(abs(record.stop-center),abs(record.upper-center))
    if opts.get('quantile_bands'):
        base = _model_band(mass,center,'dr_cs_quantile',.9,opts['asymmetry'])
        excess = np.maximum.reduce((base[:,0]-record.stop,record.upper+1-base[:,1],np.zeros(len(mass),int)))
        worst = np.c_[worst,excess]
    return worst,scores


def _select_dr_factor(s,cal_groups,grid,alpha):
    means = component_mean(s,cal_groups).mean(0)
    ok = np.flatnonzero(np.minimum.accumulate(means[::-1])[::-1]>=1-alpha-1e-12)
    if not len(ok):
        raise AssertionError('candidate grid must include full restricted support')
    return grid[ok[0]]


def survival_calibration(worst,score,cal_groups,opts,alpha,*,cal_survival_cap=None,mondrian_cutoff=None):
    radius = (tuple(split_rank(v,cal_groups,alpha) for v in worst.T) if worst.ndim==2
              else split_rank(worst,cal_groups,alpha))
    factors = {}
    for lane,s in score.items():
        factors[lane] = _select_dr_factor(s,cal_groups,_grid(lane,opts),alpha)
    if mondrian_cutoff is not None and cal_survival_cap is not None:
        high = cal_survival_cap <= mondrian_cutoff + 1e-12
        low = ~high
        min_strata = opts.get('mondrian_min_components', 8)
        can_split = (len(np.unique(cal_groups[high]))>=min_strata and len(np.unique(cal_groups[low]))>=min_strata)
        for lane,s in score.items():
            mlane = lane + '_mondrian'
            grid = _grid(lane,opts)
            if can_split:
                f_hi = _select_dr_factor(s[high],cal_groups[high],grid,alpha)
                f_lo = _select_dr_factor(s[low],cal_groups[low],grid,alpha)
            else:
                f_hi = f_lo = factors[lane]
            factors[mlane] = (float(mondrian_cutoff), float(f_hi), float(f_lo))
    return radius,factors


def survival_evaluate(record,mass,g,radius,factors,opts):
    h = mass.shape[1]-1
    center = _centers(mass)
    floor = opts['censor_floor']
    full = g[:,-1]<floor
    rr = np.atleast_1d(radius)
    by_lane = {'coarsened':_band(center,int(min(h,rr[0])),h)}
    if len(rr)==2:
        q = _model_band(mass,center,'dr_cs_quantile',.9,opts['asymmetry'])
        step = int(min(h,rr[1]))
        by_lane['coarsened_quantile'] = np.c_[np.maximum(0,q[:,0]-step),np.minimum(h+1,q[:,1]+step)]
    for lane,factor in factors.items():
        if isinstance(factor,tuple):
            cutoff, f_hi, f_lo = factor
            high = mass[:,-1] <= cutoff + 1e-12
            bounds = np.empty((len(mass),2),int)
            if high.any():
                bounds[high] = _model_band(mass[high],center[high],lane,f_hi,opts['asymmetry'])
            if (~high).any():
                bounds[~high] = _model_band(mass[~high],center[~high],lane,f_lo,opts['asymmetry'])
            by_lane[lane] = bounds
        else:
            by_lane[lane] = _model_band(mass,center,lane,factor,opts['asymmetry'])
    result = {}
    for lane,bounds in by_lane.items():
        if lane in factors:
            bounds[full] = [0,h+1]
        certain,possible = _covered(record,bounds)
        result[lane] = {'bounds':bounds,'certain':certain,'possible':possible}
        if lane in factors:
            result[lane]['dr_score'] = _band_score(record,bounds,mass,g,floor)
    return result,int(full.sum())


def survival_fold(cal,test,gcal,gtest,mass,censor,opts,alpha,*,mondrian_cutoff=None):
    n = len(gcal)
    worst,score = survival_candidates(cal,mass[:n],censor[:n],opts)
    q_m = opts.get('mondrian_quantile')
    if mondrian_cutoff is None and q_m is not None:
        mondrian_cutoff = float(np.quantile(mass[:n,-1], q_m))
    radius,factors = survival_calibration(worst,score,gcal,opts,alpha,
                                          cal_survival_cap=mass[:n,-1],mondrian_cutoff=mondrian_cutoff)
    lanes,unsupported = survival_evaluate(test,mass[n:],censor[n:],radius,factors,opts)
    if len(gtest)!=len(test.stop):
        raise ValueError('survival test components do not match records')
    return {'lanes':lanes,'unsupported':unsupported,'selected_factors':factors,
            'infinite_rank':bool(np.any(~np.isfinite(radius))),'horizon':mass.shape[1]-1}


def summary(rows,group,bootstraps,seed):
    done = {}
    for lane in rows[0]['lanes']:
        bounds,yes,maybe = [np.concatenate([f['lanes'][lane][k] for f in rows]) for k in ('bounds','certain','possible')]
        obs = component_mean(np.c_[yes,maybe],group)
        n = len(obs)
        cert = float(np.mean(component_max(~yes,group)==0))
        poss = float(np.mean(component_max(~maybe,group)==0))
        out = {'mean_band_length':float(component_mean(bounds[:,1]-1-bounds[:,0],group).mean()),
               'mean_lower':float(component_mean(bounds[:,0],group).mean()),
               'positive_lower_bounds':int((bounds[:,0]>0).sum()), 'rows':len(bounds), 'components':n,
               'empirical_coverage_bounds':obs.mean(0).tolist(),'simultaneous_coverage_bounds':[cert,poss],
               'cap_only_rows':int((bounds[:,0]==rows[0]['horizon']).sum()),'endpoint_sd':bounds.std(0).tolist()}
        if lane in rows[0]['selected_factors']:
            modeled = component_mean(np.concatenate([f['lanes'][lane]['dr_score'] for f in rows]),group)
            rng = np.random.default_rng(seed)
            draws = [rng.choice(modeled,n).mean() for _ in range(bootstraps)]
            unsupported = sum(f['unsupported'] for f in rows)
            def _fmt_fac(v):
                return f'hi={v[1]:g},lo={v[2]:g}' if isinstance(v,tuple) else str(v)
            out.update(model_assisted_coverage=float(modeled.mean()), component_bootstrap_ci95=np.quantile(draws,[.025,.975]).tolist(),
                       unsupported_full_bands=unsupported, supported_rows=len(bounds)-unsupported,
                       calibration_factors=dict(Counter(_fmt_fac(f['selected_factors'][lane]) for f in rows)))
        else:
            out['full_support_rank_folds'] = sum(f['infinite_rank'] for f in rows)
        done[lane] = out
    return done


def _exact_finite_rank(values, alpha):
    """Split-order statistic k=ceil((m+1)(1-alpha)); +inf (full support) when k>m, never 1.0 imputed."""
    v = np.asarray(values, float)
    if v.ndim != 1 or not len(v) or not 0. < alpha < 1.:
        raise ValueError('exact rank needs a nonempty score bank and an interior alpha')
    k = int((Decimal(v.size+1)*(1-Decimal(str(alpha)))).to_integral_value(rounding=ROUND_CEILING))
    return np.inf if k > v.size else float(np.partition(v, k-1)[k-1])


def _band_reference(mass):
    """First month reaching the registered numerical support quantile."""
    cdf = np.cumsum(mass, axis=1)
    cdf[:, -1] = 1.
    return np.argmax(cdf >= 1.-1e-9, axis=1)


def uae_lower_rank(record_cal, x_cal, x_eval, fit, *, alpha, spec, mondrian=True):
    """Split-rank lower band for the coarsened restricted outcome.

    The Mondrian lane uses a cutoff estimated on proper-fit cap masses only. The pooled
    lane estimates one calibration score rank. L0 is the first month reaching the numerical
    support quantile, capped at 59; L0-a_i upper bounds the complete score L0-U_i.
    The resulting coverage argument is marginal in each exchangeable calibration stratum.
    L=59 is one month wide; L=60 would be cap-only and this lane never emits it.
    """
    if not 0. < alpha < 1.:
        raise ValueError('alpha must lie strictly inside the unit interval')
    max_lower = spec['max_lower_month']
    if max_lower != MAX_LOWER_MONTH:
        raise ValueError('the rank cap must stay at the registered 59 months')
    q = float(spec['tier_mass_quantile'])
    if not 0. < q < 1.:
        raise ValueError('tier mass quantile must be interior')
    x_cal, x_eval = np.asarray(x_cal), np.asarray(x_eval)
    n_cal, n_eval = len(record_cal.stop), len(x_eval)
    if x_cal.ndim != 2 or len(x_cal) != n_cal or x_eval.ndim != 2 or not n_eval:
        raise ValueError('calibration and evaluation rows must align with the observed records')
    if fit is None or 'spline_mass' not in fit:
        raise ValueError('tier support is undefined without proper-fit restricted masses')
    mass = np.asarray(fit['spline_mass'], float)
    if (mass.shape != (n_cal+n_eval, MAX_LOWER_MONTH+2) or not np.isfinite(mass).all()
            or (mass < 0.).any() or not np.allclose(mass.sum(1), 1., rtol=0., atol=1e-12)):
        raise ValueError('expected aligned normalized restricted masses on months 0 to 60')
    cutoff = None
    if mondrian:
        if 'tier_cutoff' not in spec:
            raise ValueError('Mondrian ranks require the proper-fit cutoff')
        cutoff = float(spec['tier_cutoff'])
        if not 0. <= cutoff <= 1.:
            raise ValueError('the proper-fit cutoff must be a probability')
        high = mass[:, -1] <= cutoff+1e-12
        strata = [('low', ~high), ('high', high)]
    else:
        strata = [('pooled', np.ones(len(mass), bool))]
    ell0 = np.minimum(max_lower, _band_reference(mass))
    score = ell0[:n_cal]-record_cal.stop
    lower = np.zeros(n_eval, dtype=int)
    support = np.full(n_eval, 'full', dtype='U6')
    counts = {}
    for label, include in strata:
        cal_use, eval_use = include[:n_cal], include[n_cal:]
        counts['calibration_'+label] = int(cal_use.sum())
        if counts['calibration_'+label] < int(spec['min_cal_components_per_tier']):
            raise ValueError('calibration tier support below the registered minimum')
        rank = _exact_finite_rank(score[cal_use], alpha)
        if np.isfinite(rank):
            lower[eval_use] = np.clip(np.floor(ell0[n_cal:][eval_use]-max(0., rank)), 0, max_lower).astype(int)
            support[eval_use] = label
    return {'lower': lower, 'support': support.tolist(), 'alpha': float(alpha),
            'max_lower_month': max_lower, 'n_eval': n_eval, 'cutoff': cutoff,
            'cap_only': int((lower == max_lower+1).sum()),
            'width_one_month': int((lower == max_lower).sum()), 'tier_scores': counts}


def uae_v7(data,legacy,opts):
    x,t,d = data.x,data.time,data.cause
    g = np.unique(data.groups,return_inverse=True)[1]
    f = assign_folds(g,np.zeros(len(g)),legacy['seed'],legacy['folds'])
    k,h = legacy['uae_knots'],legacy['uae_knots'][-1]
    opts_k = opts['rate_penalties']
    bands, secondary, groups, lower_rows, pred, target, weights, ridge, at_high_risk = ([] for _ in range(9))
    alpha2 = opts.get('uae_secondary_alpha')
    q_m = opts['uae_mondrian_quantile']
    uae_opts = dict(opts, mondrian_quantile=q_m)
    for fold in range(legacy['folds']):
        proper,cal,test = fold_split(f,fold,legacy['folds'])
        event = RateFit(x[proper],t[proper],d[proper],k,(1,),opts_k[0])
        censor = RateFit(x[proper],t[proper],d[proper],k,(0,),opts_k[1])
        prop_mass = uae_restricted_distribution(event.predict(x[proper])[:,:,0], k)
        cutoff = float(np.quantile(prop_mass[:,-1], q_m))
        ev = np.r_[cal,test]
        rates = event.predict(x[ev])[:,:,0]
        mass = uae_restricted_distribution(rates, k)
        cr = censor.predict(x[ev])[:,:,0]
        gh = np.exp(-_uae_cumulative_hazard(cr, k, np.arange(h+1)))
        cal_record,test_record = day_records(t[cal],d[cal],h),day_records(t[test],d[test],h)
        bands.append(survival_fold(cal_record,test_record,g[cal],g[test],mass,gh,uae_opts,legacy['alpha'],mondrian_cutoff=cutoff))
        if alpha2 is not None:
            secondary.append(survival_fold(cal_record,test_record,g[cal],g[test],mass,gh,uae_opts,alpha2,mondrian_cutoff=cutoff))
        groups.append(g[test])
        lower_rows.append(test)
        risk = predict_uae_risk_at_month(rates[len(cal):], k, float(h))
        km = CensorKM.fit(t[proper],d[proper])
        out,w = horizon_status(t[test],d[test],h,km)
        base = _risk_fold(None,proper,test,x,Scale.fit(x[proper]),f,t,d,[h],legacy,None,k).get(h)
        if base is not None and not np.array_equal(np.c_[out,w],base[:,:2]):
            raise ValueError('UAE candidate and Ridge do not share the same horizon labels and weights')
        pred.append(risk); target.append(out); weights.append(w)
        ridge.append(None if base is None else base[:,2])
        count = len(np.unique(g[cal][mass[:len(cal),-1] <= cutoff + 1e-12]))
        at_high_risk.append((mass[len(cal):,-1] <= cutoff + 1e-12,
                             min(count, len(np.unique(g[cal][mass[:len(cal),-1] > cutoff + 1e-12]))) >= opts['mondrian_min_components']))
    legacy_result = uae_benchmark(data,legacy)
    lower = np.concatenate([b['lanes']['dr_cs_lower']['bounds'][:,0] for b in bands])
    mond_key = 'dr_cs_lower_mondrian' if 'dr_cs_lower_mondrian' in bands[0]['lanes'] else 'dr_cs_lower'
    lower_mond = np.concatenate([b['lanes'][mond_key]['bounds'][:,0] for b in bands])
    ix = np.concatenate(lower_rows)
    ref = legacy_result['lower_time']['augmented']
    comparison = {'horizon':h, 'rows':len(ix), 'v6_augmented_mean_lower':ref['mean_months'],
                  'v6_augmented_coverage_bounds':ref['coverage_bounds'], 'v7_mean_lower':float(lower.mean()),
                  'v7_coverage_bounds_under_v6_record_clock':list(coverage_bounds(t[ix],d[ix],lower)),
                  'v7_minus_v6_mean_lower':float(lower.mean()-ref['mean_months']),
                  'v7_mondrian_mean_lower':float(lower_mond.mean()),
                  'v7_mondrian_coverage_bounds_under_v6_record_clock':list(coverage_bounds(t[ix],d[ix],lower_mond))}
    y, p, w = map(np.concatenate, (target, pred, weights))
    g_all = np.concatenate(groups)
    paired = ({'status': 'blocked', 'reason': 'Ridge was not supported on every locked fold'} if any(r is None for r in ridge)
              else dict(paired_component_delta(p, np.concatenate(ridge), y, w, g_all, n_boot=opts['uae_boot'],
                                               seed=legacy['seed']+opts['uae_boot_seed_offset']), status='measured'))
    delta = opts['uae_noninf_delta']
    paired['noninferiority_margin'] = delta
    paired['brier_gate'] = bool(paired.get('brier_ci95') is not None and paired['brier_ci95'][1] <= delta)
    aci = paired.get('auc_ci95')
    paired['auc_gate'] = bool(aci is not None and paired['auc_valid_draws'] >= .95*paired['draws']
                              and aci[0] >= -opts['uae_auc_margin'])
    high = np.concatenate([mask for mask, _ in at_high_risk])
    mondrian = {'supported_folds': sum(supported for _, supported in at_high_risk), 'high_risk_rows': int(high.sum()),
                'high_risk_cap_only_rows': int((lower_mond[high]==h).sum())}
    mondrian['gate'] = bool(high.any() and mondrian['supported_folds'] == legacy['folds'] and
                            mondrian['high_risk_cap_only_rows'] == 0)
    return {'status':'measured','source_sha256':data.digest,'unit':'months','horizon':h,'people':len(g),
            'v7_ipcw60':horizon_metrics(y,p,w), 'paired_ridge_60':paired, 'mondrian_high_risk':mondrian,
            'matched_v6':legacy_result,'one_sided_comparison':comparison,
            'survival':summary(bands,g_all,legacy['bootstraps'],legacy['seed']),
            **({'survival_secondary':{'alpha':alpha2,'lanes':summary(secondary,g_all,
                legacy['bootstraps'],legacy['seed'])}} if secondary else {})}
