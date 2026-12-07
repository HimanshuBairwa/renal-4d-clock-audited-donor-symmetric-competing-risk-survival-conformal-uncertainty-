from fractions import Fraction
from math import ceil

import numpy as np

from .clinical import exposure, hazard_inputs


def _alpha(alpha):
    if not 0 < alpha < 1:
        raise ValueError("alpha must be inside (0, 1)")
    return float(alpha)


def split_quantile(scores, alpha):
    a = _alpha(alpha)
    s = np.asarray(scores, dtype=float)
    if s.ndim != 1 or not np.isfinite(s).all():
        raise ValueError("nonconformity scores must be a finite vector")
    rank = ceil((len(s) + 1)*(1-Fraction(str(a))))
    return float(np.partition(s, rank - 1)[rank - 1]) if rank <= len(s) else np.inf


def weighted_quantile(scores, weights, test_weight, alpha):
    a = _alpha(alpha)
    s, w = np.asarray(scores, dtype=float), np.asarray(weights, dtype=float)
    if (s.ndim != 1 or s.shape != w.shape or not np.isfinite(s).all() or not np.isfinite(w).all() or
            (w <= 0).any() or not np.isfinite(test_weight) or test_weight <= 0):
        raise ValueError("weighted rank requires finite scores and positive weights")
    if not len(s):
        return np.inf
    ix = np.argsort(s, kind="stable")
    mass = np.cumsum(w[ix])
    target = (1-a) * (mass[-1]+test_weight)
    rank = np.searchsorted(mass, target, side="left")
    return float(s[ix[rank]]) if rank < len(s) else np.inf


def group_max(scores, groups):
    vals, pos = np.unique(groups, return_inverse=True)
    out = np.full(len(vals), -np.inf)
    np.maximum.at(out, pos, scores)
    return out


def mondrian_radii(scores, calibration_regimes, test_regimes, alpha):
    z, g, t = map(np.asarray, (scores, calibration_regimes, test_regimes))
    return np.array([split_quantile(z[g == b], alpha) for b in t])


def proxy_lower(base_cal, observed_cal, base_test, horizon, alpha):
    q = split_quantile(np.asarray(base_cal) - np.minimum(observed_cal, horizon), alpha)
    return np.clip(np.asarray(base_test) - q, 0., horizon)


def adaptive_oracle(base_cal, cutoff_cal, observed_cal, censor_time, pi_cal,
                    base_test, cutoff_test, pi_test, alpha):
    c, pi, pt, tc = (np.asarray(z, dtype=float) for z in (cutoff_cal, pi_cal, pi_test, cutoff_test))
    if (np.any((pi <= 0) | (pi > 1)) or np.any((pt <= 0) | (pt > 1)) or
            not np.isfinite(censor_time).all()):
        raise ValueError("Type-I adaptive oracle requires observed censoring and positive propensity")
    retain = np.asarray(censor_time) >= c
    s = (np.minimum(base_cal, c) - np.minimum(observed_cal, c))[retain]
    q = np.array([weighted_quantile(s, 1/pi[retain], 1/p, alpha) for p in pt])
    return np.clip(np.minimum(base_test, tc) - q, 0., tc)


def augmented_failure(rates, censor_rates, knots, time, cause, bound, target):
    a, k = hazard_inputs(rates, knots)
    c, t, d, l = map(np.asarray, (censor_rates, time, cause, bound))
    if (c.shape != a.shape[:2] or np.any(c < 0) or not np.isfinite(c).all() or
            t.shape != (len(a),) or d.shape != t.shape or l.shape != t.shape or
            d.dtype.kind not in "iu" or np.any((d < 0) | (d > a.shape[2])) or
            not 1 <= target <= a.shape[2] or not np.isfinite(t).all() or np.any(t < 0) or
            not np.isfinite(l).all() or np.any((l < 0) | (l > k[-1]))):
        raise ValueError("invalid cause, observation, or nuisance for AIPCW")
    h = exposure(l, k)
    e = exposure(np.minimum(l, t), k)
    if (np.sum(c*h, axis=1) > 500).any():
        raise ValueError("censoring support below numeric range")
    cumc = np.c_[np.zeros(len(a)), np.cumsum(c*np.diff(k), axis=1)]
    ib = np.searchsorted(k, t, side="right") - 1
    future = np.zeros(len(a))
    adjust = np.zeros(len(a))
    for b in reversed(range(a.shape[1])):
        r, g, hb, eb = a[:, b].sum(axis=1), c[:, b], h[:, b], e[:, b]
        share = np.divide(a[:, b, target-1], r, out=np.zeros_like(r), where=r > 0)
        diff = future - share
        obs = (d > 0) & (t < l) & (ib == b)
        if obs.any():
            v = share[obs] + diff[obs]*np.exp(-r[obs]*(hb[obs]-eb[obs]))
            adjust[obs] += ((d[obs] == target) - v)*np.exp(cumc[obs, b]+g[obs]*eb[obs])
        active = eb > 0
        if active.any():
            ra, ga, ha, ea = (z[active] for z in (r, g, hb, eb))
            z = ra + ga
            length = np.divide(-np.expm1(-z*ea), z, out=ea.copy(), where=z > 0)
            adjust[active] += ra*diff[active]*np.exp(cumc[active, b]+ga*ea-ra*(ha-ea))*length
        future = future*np.exp(-r*hb) + share*(-np.expm1(-r*hb))
    return future + adjust
