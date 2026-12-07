from collections import Counter

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logit
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

from .clinical import curves, exposure, hazard_nll
from .conformal import augmented_failure, mondrian_radii, proxy_lower, split_quantile, weighted_quantile
from .contracts import Scaler, assert_disjoint, proper_calibration
from .protocol import AIPCW_FACTORS, ALPHA, BOOTSTRAPS, CAL_FRACTION, CENSOR_FLOOR, INNER_FOLDS, OUTER_FOLDS, RIDGE


def risk_time(rates, knots, risk):
    a, k = np.asarray(rates), np.asarray(knots)
    if not 0 <= risk <= 1:
        raise ValueError("risk target outside [0, 1]")
    if risk == 0:
        return np.zeros(len(a))
    out = np.full(len(a), k[-1], dtype=float)
    pending = np.ones(len(a), dtype=bool)
    incidence = np.zeros(len(a))
    survival = np.ones(len(a))
    for j, width in enumerate(np.diff(k)):
        r = a[:, j].sum(axis=1)
        share = np.divide(a[:, j, 0], r, out=np.zeros_like(r), where=r > 0)
        weight = survival*share
        inc = weight * (-np.expm1(-r*width))
        hit = pending & (weight > 0.) & (incidence + inc >= risk)
        if hit.any():
            ratio = np.clip((risk-incidence[hit])/weight[hit], 0., np.nextafter(1., 0.))
            out[hit] = k[j] + np.minimum(width, -np.log1p(-ratio)/r[hit])
            pending[hit] = False
        incidence += inc
        survival *= np.exp(-r*width)
    return out


def censor_cap(censor, knots, floor):
    c, k = np.asarray(censor), np.asarray(knots)
    if not 0 < floor <= 1:
        raise ValueError("censor support threshold outside (0, 1]")
    remaining = np.full(len(c), -np.log(floor))
    out = np.full(len(c), k[-1], dtype=float)
    pending = np.ones(len(c), dtype=bool)
    for j, dt in enumerate(np.diff(k)):
        h = c[:, j]*dt
        hit = pending & (c[:, j] > 0.) & (remaining <= h)
        out[hit] = k[j]+np.clip(remaining[hit]/c[hit, j], 0., dt)
        remaining -= h
        pending[hit] = False
    return out


def censor_survival(censor, knots, query):
    return np.exp(-np.sum(censor*exposure(query, np.asarray(knots)), axis=1))


class RateFit:
    def __init__(self, x, time, cause, knots, event_codes, penalty):
        self.scaler = Scaler.fit([x])
        z = self.covariates(x)
        k = np.array(knots)
        n, p = z.shape
        time = np.asarray(time)
        idx = np.minimum(np.searchsorted(k, time, side="right")-1, len(k)-2)
        e = exposure(time, k)
        fits = []
        for label in event_codes:
            events = (cause == label) & (time <= k[-1])
            d = events.astype(float)
            count = np.bincount(idx, weights=d, minlength=e.shape[1])
            prior = np.log((count+.25)/(e.sum(axis=0)+.25*np.diff(k)))

            def cost(v):
                beta, shift = v[:p], v[p:]
                eta = z @ beta
                logbase = prior+shift
                mean_count = np.exp(eta[:, None]+logbase)*e
                val = (mean_count.sum()-d @ eta-count @ logbase)/n
                val += .5*penalty*(beta@beta)+.005*(shift@shift)
                jac = np.r_[z.T @ (mean_count.sum(axis=1)-d)/n + penalty*beta,
                            (mean_count.sum(axis=0)-count)/n+.01*shift]
                return val, jac

            opt = minimize(cost, np.zeros(p+e.shape[1]), method="L-BFGS-B", jac=True,
                           bounds=[(-2., 2.)]*p+[(-6., 6.)]*len(prior),
                           options={"gtol": 1e-7, "ftol": 1e-12, "maxiter": 300})
            if not opt.success or not np.isfinite(opt.x).all():
                raise ArithmeticError("cause-specific hazard fit failed to converge")
            fits.append((opt.x[:p], opt.x[p:]+prior))
        self.fits = fits

    def covariates(self, x):
        return np.clip(self.scaler.transform(x), -5., 5.)

    def predict(self, x):
        z = self.covariates(x)
        return np.stack([np.exp(z @ b[:, None]+a[None, :]) for b, a in self.fits], axis=-1)


def _clipped_outcome(time, cause, horizon):
    return np.minimum(time, horizon), np.where(time <= horizon, cause, 0).astype(int)


def fitted_survival(data, proper, knots, ncauses, seed):
    x, t, d, g = data.x, data.time, data.cause, data.groups
    codes = tuple(range(1, ncauses+1))
    cv = GroupKFold(n_splits=INNER_FOLDS, shuffle=True, random_state=seed)
    reg = (.01, .08)
    objective = np.zeros(len(reg))
    for ai, bi in cv.split(proper, groups=g[proper]):
        a, b = proper[ai], proper[bi]
        tt, cc = _clipped_outcome(t[b], d[b], knots[-1])
        for q, penalty in enumerate(reg):
            fit = RateFit(x[a], t[a], d[a], knots, codes, penalty)
            objective[q] += hazard_nll(fit.predict(x[b]), knots, tt, cc)[0].mean()
    chosen = reg[int(np.argmin(objective))]
    return (RateFit(x[proper], t[proper], d[proper], knots, codes, chosen),
            RateFit(x[proper], t[proper], d[proper], knots, (0,), .08), chosen)


def lower_times(event_cal, censor_cal, event_test, censor_test, knots, time_cal, cause_cal):
    cap_cal = censor_cap(censor_cal, knots, CENSOR_FLOOR)
    cap_test = censor_cap(censor_test, knots, CENSOR_FLOOR)
    raw_cal = risk_time(event_cal, knots, ALPHA)
    raw_test = risk_time(event_test, knots, ALPHA)
    proxy = proxy_lower(raw_cal, time_cal, raw_test, knots[-1], ALPHA)
    estimates = []
    candidate = np.zeros(len(event_test))
    top = 0.
    for f in AIPCW_FACTORS:
        l = np.minimum(cap_cal, f*raw_cal)
        est = float(augmented_failure(event_cal, censor_cal, knots, time_cal, cause_cal, l, 1).mean())
        estimates.append(est)
        if max(estimates) <= ALPHA:
            candidate = np.minimum(cap_test, f*raw_test)
            top = f
    return {"raw": raw_test, "proxy": proxy, "aipcw": candidate}, top


def _lower_metrics(lower, time, cause, g):
    failure = (cause == 1) & (time < lower)
    known = (cause != 0) | (time >= lower)
    covered = known & ~failure
    ok = known & (g >= CENSOR_FLOOR-1e-12)
    w = 1./g[ok]
    return {"mean_lower_time": float(lower.mean()), "positive_fraction": float((lower > 0).mean()),
            "attainable_coverage_low": float(covered.mean()), "attainable_coverage_high": float(1-failure.mean()),
            "supported_known": int(ok.sum()), "effective_support": float(w.sum()**2/(w@w)) if len(w) else 0.,
            "ipcw_coverage_supported": float(np.average(covered[ok], weights=w)) if len(w) else None}


def survival_metrics(t, d, obs_g, risk, estimates, all_g, horizon):
    out = {k: _lower_metrics(l, t, d, all_g[k]) for k, l in estimates.items()}
    known = (t >= horizon) | (d != 0)
    supported = known & (obs_g >= CENSOR_FLOOR-1e-12)
    y = ((t <= horizon) & (d == 1)).astype(int)
    if len(np.unique(y[supported])) == 2:
        w = 1/obs_g[supported]
        out["risk_auc_supported"] = float(roc_auc_score(y[supported], risk[supported], sample_weight=w))
        out["risk_brier_supported"] = float(np.average((y[supported]-risk[supported])**2, weights=w))
    else:
        out["risk_auc_supported"] = out["risk_brier_supported"] = None
    out["risk_supported"] = int(supported.sum())
    return out


def _transform(y, power):
    a = np.log1p(y)
    return a if power == 0 else np.expm1(power*a)/power


def _inverse(z, power):
    z = np.maximum(z, 0.)
    return np.expm1(z if power == 0 else np.log1p(power*z)/power)


def transformed_cdf(y, center, scale, power):
    center, scale = np.asarray(center), np.asarray(scale)
    zero = expit(-center/scale)
    p = (expit((_transform(np.maximum(y, 0.), power)-center)/scale)-zero)/(1-zero)
    return np.clip(p, 0, 1)


def transformed_ppf(p, center, scale, power):
    p, center, scale = np.asarray(p), np.asarray(center), np.asarray(scale)
    f0 = expit(-center/scale)
    q = f0+(1-f0)*p
    z = center+scale*logit(q)
    return np.where(p <= 0., 0., _inverse(z, power))


class LabFit:
    def __init__(self, x, y, groups, seed, powers, baseline):
        if len(y) < INNER_FOLDS or len(np.unique(groups)) < INNER_FOLDS:
            raise ValueError("insufficient observed labs for proper-only inner fit")
        cv = GroupKFold(n_splits=INNER_FOLDS, shuffle=True, random_state=seed)
        folds = list(cv.split(y, groups=groups))
        x = x[:, :6] if baseline else x
        best = np.inf
        for power in powers:
            label = _transform(y, power)
            for penalty in RIDGE:
                oof = np.zeros(len(y))
                for tr, te in folds:
                    scaler = Scaler.fit([x[tr]])
                    fit = Ridge(alpha=penalty).fit(scaler.transform(x[tr]), label[tr])
                    oof[te] = np.maximum(0., fit.predict(scaler.transform(x[te])))
                mae = float(np.abs(_inverse(oof, power)-y).mean())
                if mae < best:
                    best = mae
                    selected = power, penalty, label, oof
        self.power, self.reg, target, oof = selected
        self.scaler = Scaler.fit([x])
        z = self.scaler.transform(x)
        self.center = Ridge(alpha=self.reg).fit(z, target)
        res = np.abs(target-oof)
        self.floor = max(.01, .1*float(np.median(res)))
        self.scale = Ridge(alpha=10.).fit(z, np.log(np.maximum(res, self.floor)))
        self.baseline = baseline

    def predict(self, x):
        x = x[:, :6] if self.baseline else x
        z = self.scaler.transform(x)
        mu = np.maximum(0, self.center.predict(z))
        scale = np.maximum(self.floor, np.exp(np.clip(self.scale.predict(z), -8., 8.)))
        return mu, scale


def baseline_regime(creat):
    x = np.asarray(creat)
    return np.select([x <= 1.2, x <= 2., np.isfinite(x)], [0, 1, 2], default=3)


def _dcp_intervals(pit, calibration_regime, test_regime, ppf):
    score = 2*np.abs(pit-.5)
    pooled = split_quantile(score, ALPHA)
    local = mondrian_radii(score, calibration_regime, test_regime, ALPHA)
    return {k: (ppf(np.maximum(0., (1-r)/2.)), ppf(np.minimum(1., (1+r)/2.)))
            for k, r in (("dcp_pooled", pooled), ("dcp_mondrian", local))}


def lab_intervals(data, proper, cal, test, lab_index, seed):
    x, y, g = data.x, data.labs[:, lab_index], data.groups
    u, c, t = (z[np.isfinite(y[z])] for z in (proper, cal, test))
    if len(u) < INNER_FOLDS or not len(t):
        return None
    fit = LabFit(x[u], y[u], g[u], seed, (1.,), True)
    base_c = fit.predict(x[c])[0]
    base_t = fit.predict(x[t])[0]
    r = split_quantile(np.abs(y[c]-base_c), ALPHA)
    res = {"fixed": (np.maximum(0., base_t-r), base_t+r)}
    f = LabFit(x[u], y[u], g[u], seed, (1.,), False)
    mu, s = f.predict(x[c]); mt, st = f.predict(x[t])
    qr = split_quantile(np.abs(y[c]-mu)/s, ALPHA)
    res["student"] = (np.maximum(0., mt-qr*st), mt+qr*st)
    f = LabFit(x[u], y[u], g[u], seed, (0., .5, 1., 2.), False)
    mu, s = f.predict(x[c]); mt, st = f.predict(x[t])
    pit = transformed_cdf(y[c], mu, s, f.power)
    res.update(_dcp_intervals(pit, baseline_regime(x[c, 0]), baseline_regime(x[t, 0]),
                              lambda u: transformed_ppf(u, mt, st, f.power)))
    return y[t], res, f.power


def lab_metrics(rows, seed):
    if not rows:
        return {"observations": 0, "methods": {}, "selected_powers": {}}
    y = np.concatenate([r[0] for r in rows])
    out, widths = {}, {}
    for method in rows[0][1]:
        low2, up2 = (np.concatenate([r[1][method][i] for r in rows]) for i in (0, 1))
        w = up2-low2
        widths[method] = w
        finite = np.isfinite(w)
        out[method] = {"coverage": float(((y >= low2) & (y <= up2)).mean()), "finite": int(finite.sum()),
                       "mean_width": float(w.mean()) if finite.all() else None,
                       "mean_finite_width": float(w[finite].mean()) if finite.any() else None}
    rng = np.random.default_rng(seed)
    base = widths["fixed"]
    for key, width in widths.items():
        if np.isfinite(width).all() and np.isfinite(base).all():
            diff = width-base
            draw = rng.integers(len(diff), size=(BOOTSTRAPS, len(diff)))
            out[key].update(paired_width_delta=float(diff.mean()),
                            paired_width_ci95=[float(q) for q in np.quantile(diff[draw].mean(axis=1), [.025, .975])])
    return {"observations": len(y), "methods": out, "selected_powers": dict(Counter(f"power:{r[2]:g}" for r in rows))}


def transfer_intervals(data, proper, cal, test, seed, lab_index):
    y = data.labs[:, lab_index]
    x = np.delete(data.x, (2, 3), axis=1)
    g, d = data.groups, data.domains
    out = {}
    for source, target in (("EF_only", "FEV_only"), ("FEV_only", "EF_only")):
        def eligible(ix, domain):
            return ix[(d[ix] == domain) & np.isfinite(y[ix])]

        a, b = eligible(proper, source), eligible(proper, target)
        c, t = eligible(cal, source), eligible(test, target)
        if min(len(a), len(b), len(c), len(t)) < INNER_FOLDS:
            continue
        fit = LabFit(x[a], y[a], g[a], seed, (1.,), False)
        sc = Scaler.fit([x[a], x[b]])
        cls = LogisticRegression(C=1., max_iter=500).fit(sc.transform(x[np.r_[a, b]]), np.r_[np.zeros(len(a)), np.ones(len(b))])

        def odds(ix):
            return np.exp(np.clip(cls.decision_function(sc.transform(x[ix]))+np.log(len(a)/len(b)), -np.log(10.), np.log(10.)))

        cm, cs = fit.predict(x[c]); tm, ts = fit.predict(x[t])
        score = np.abs(y[c]-cm)/cs
        wc, wt = odds(c), odds(t)
        r = np.array([weighted_quantile(score, wc, w, ALPHA) for w in wt])
        r0 = split_quantile(score, ALPHA)
        result = {"unweighted": (np.maximum(0, tm-r0*ts), tm+r0*ts),
                  "estimated_shift": (np.maximum(0, tm-r*ts), tm+r*ts)}
        out[f"{source}_to_{target}"] = y[t], result, float(wc.sum()**2/(wc@wc))
    return out


def clinical_pilot(data, knots, ncauses, seed):
    t, d, g = data.time, data.cause, data.groups
    folds = GroupKFold(n_splits=OUTER_FOLDS, shuffle=True, random_state=seed)
    bounds = {s: np.full(len(t), np.nan) for s in ("raw", "proxy", "aipcw")}
    supports = {s: np.full(len(t), np.nan) for s in bounds}
    risk, grisk = np.full(len(t), np.nan), np.full(len(t), np.nan)
    regs, factors, shifts = Counter(), Counter(), {}
    lab = [[] for _ in range(data.labs.shape[1])]
    for f, (dev, test) in enumerate(folds.split(t, groups=g)):
        proper, cal = proper_calibration(g, dev, seed+f+90, CAL_FRACTION)
        assert_disjoint(g, proper, cal, test)
        evt, cen, reg = fitted_survival(data, proper, knots, ncauses, seed+f)
        ecal, etest = evt.predict(data.x[cal]), evt.predict(data.x[test])
        ccal, ctest = cen.predict(data.x[cal])[..., 0], cen.predict(data.x[test])[..., 0]
        lower, factor = lower_times(ecal, ccal, etest, ctest, knots, t[cal], d[cal])
        for k in bounds:
            bounds[k][test] = lower[k]
            supports[k][test] = censor_survival(ctest, knots, np.minimum(t[test], lower[k]))
        risk[test] = curves(etest, knots, [knots[-1]])[1][:, 0, 0]
        grisk[test] = censor_survival(ctest, knots, np.minimum(t[test], knots[-1]))
        factors[f"factor:{factor:g}"] += 1
        regs[f"ridge:{reg:g}"] += 1
        for li, store in enumerate(lab):
            res = lab_intervals(data, proper, cal, test, li, seed+f)
            if res is not None:
                store.append(res)
        if lab:
            for k, v in transfer_intervals(data, proper, cal, test, seed+f, len(lab)-1).items():
                shifts.setdefault(k, []).append(v)
    out = survival_metrics(t, d, grisk, risk, bounds, supports, knots[-1])
    out.update(selected_factors=dict(factors), selected_regularizers=dict(regs))
    if lab:
        out["creatinine"] = {f"day{day}": lab_metrics(r, seed+i) for i, (day, r) in enumerate(zip((365, 730), lab))}
        out["transfer_730"] = {}
        for k, rows in shifts.items():
            yy = np.concatenate([r[0] for r in rows])
            result = {"observations": len(yy), "mean_calibration_ess": float(np.mean([r[2] for r in rows]))}
            for method in ("unweighted", "estimated_shift"):
                lo, hi = (np.concatenate([r[1][method][i] for r in rows]) for i in (0, 1))
                result[method] = {"coverage": float(np.mean((yy >= lo) & (yy <= hi))),
                                  "finite": int(np.isfinite(hi-lo).sum()),
                                  "mean_width": float(np.mean(hi-lo)) if np.isfinite(hi-lo).all() else None}
            out["transfer_730"][k] = result
    return out
