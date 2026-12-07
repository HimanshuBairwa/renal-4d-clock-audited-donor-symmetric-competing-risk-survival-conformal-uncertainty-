from dataclasses import dataclass
import math

import numpy as np


def egfr_2021(scr_mg_dl, age_years, female):
    s, a, f = np.broadcast_arrays(*(np.asarray(v, float) for v in (scr_mg_dl, age_years, female)))
    valid = (s > 0) & np.isfinite(s) & (a >= 18) & np.isfinite(a) & np.isin(f, [0, 1])
    f = f[valid] == 1
    r = s[valid] / np.where(f, .7, .9)
    value = np.full(s.shape, np.nan)
    value[valid] = 142 * np.minimum(r, 1) ** np.where(f, -.241, -.302) * np.maximum(r, 1) ** -1.200 * .9938 ** a[valid] * np.where(f, 1.012, 1.)
    return value


def bsa_m2(height_cm, weight_kg):
    h, w = (np.asarray(v, float) for v in (height_cm, weight_kg))
    return np.sqrt(np.where((h > 0) & (w > 0), h*w/3600, np.nan))


def _time_grid(rates, knots):
    r, k = np.asarray(rates, float), np.asarray(knots, float)
    if (r.ndim != 3 or r.shape[1] == 0 or r.shape[2] == 0 or k.shape != (r.shape[1]+1,)
            or not np.isfinite(k).all() or k[0] != 0 or (np.diff(k) <= 0).any()
            or not np.isfinite(r).all() or (r < 0).any()):
        raise ValueError('invalid nonnegative rates or time knots')
    return r, k


def trajectory(rates, knots, times):
    r, k = _time_grid(rates, knots)
    t = np.atleast_1d(np.asarray(times, float))
    if t.ndim != 1 or not np.isfinite(t).all() or ((t < 0) | (t > k[-1])).any():
        raise ValueError('requested time outside fitted horizon')
    dt = np.clip(t[None, :, None] - k[:-1], 0., np.diff(k))
    total = r.sum(-1)
    risk = total[:, None, :] * dt
    start = np.concatenate((np.zeros_like(risk[:, :, :1]), np.cumsum(risk[:, :, :-1], axis=2)), axis=2)
    fractions = np.divide(r, total[:, :, None], out=np.zeros_like(r), where=total[:, :, None] > 0)
    cif = np.einsum('ntb,nbc->ntc', np.exp(-start) * -np.expm1(-risk), fractions)
    return np.exp(-risk.sum(2)), cif


def competing_nll(rates, knots, days, cause):
    r, k = _time_grid(rates, knots)
    t, d = np.asarray(days, float), np.asarray(cause)
    if (t.shape != (len(r),) or d.shape != t.shape or not np.isfinite(t).all() or (t < 0).any()
            or not np.isin(d, np.arange(r.shape[-1]+1)).all()):
        raise ValueError('invalid event time/cause for likelihood')
    exposure = np.clip(t[:, None] - k[:-1], 0., np.diff(k))
    out = (r.sum(-1) * exposure).sum(-1)
    event = np.flatnonzero((d > 0) & (t <= k[-1]))
    b = np.searchsorted(k[1:-1], t[event], side='right')
    hazards = r[event, b, d[event].astype(int)-1]
    if (hazards <= 0).any():
        raise ValueError('observed cause assigned zero event density')
    out[event] -= np.log(hazards)
    return out


@dataclass(frozen=True)
class CensorKM:
    time: np.ndarray
    after: np.ndarray

    @classmethod
    def fit(cls, days, cause):
        t, d = np.asarray(days, float), np.asarray(cause)
        if t.shape != d.shape or t.ndim != 1 or not len(t) or not np.isfinite(t).all() or (t < 0).any() or (d < 0).any():
            raise ValueError('invalid proper censoring risk set')
        unique, idx, freq = np.unique(t, return_inverse=True, return_counts=True)
        cens = np.bincount(idx, weights=d == 0, minlength=len(unique))
        return cls(unique, np.r_[1., np.cumprod(1 - cens / np.cumsum(freq[::-1])[::-1])])

    def at(self, times, left=False):
        return self.after[np.searchsorted(self.time, times, side='left' if left else 'right')]


def horizon_status(days, cause, horizon, km):
    t, d = np.asarray(days, float), np.asarray(cause)
    event = (d > 0) & (t <= horizon)
    at_risk = t > horizon
    y = np.where(event, (d == 1).astype(np.int8), np.where(at_risk, 0, -1))
    denom = np.where(event, km.at(t, left=True), km.at(horizon))
    known = y >= 0
    if np.any(known & (denom <= 0)):
        raise ValueError('censoring positivity failed at requested horizon')
    return y, np.divide(1., denom, out=np.zeros_like(t), where=known)


def component_max(scores, group):
    a, g = np.asarray(scores, float), np.asarray(group)
    if a.ndim != 1 or g.shape != a.shape or np.isnan(a).any() or (g < 0).any():
        raise ValueError('component scores misaligned or missing')
    labels, inv = np.unique(g, return_inverse=True)
    result = np.full(len(labels), -np.inf)
    np.maximum.at(result, inv, a)
    return result


def component_rank(scores, group, alpha):
    if not 0 < alpha < 1:
        raise ValueError('alpha outside (0,1)')
    s = component_max(scores, group)
    k = math.ceil((1-alpha)*(len(s)+1))
    return float(np.partition(s, k-1)[k-1]) if k <= len(s) else np.inf


def cqr_score(lower, upper, y, scale):
    a, b, y, z = (np.asarray(x, float) for x in (lower, upper, y, scale))
    if not np.isfinite(z).all() or (z <= 0).any() or (a > b).any():
        raise ValueError('invalid CQR scale or crossed quantiles')
    return np.maximum(0., np.maximum(a-y, y-b)) / z


def cqr_interval(lower, upper, scale, radius, support):
    a, b, z = (np.asarray(x, float) for x in (lower, upper, scale))
    if np.isnan(radius).any() or (np.asarray(radius) < 0).any() or (a > b).any() or (z <= 0).any() or not np.isfinite(z).all():
        raise ValueError('invalid CQR radius, scale or crossed quantiles')
    with np.errstate(over='ignore'):
        width = z * radius
    return np.clip(a-width, *support), np.clip(b+width, *support)


def coverage_bounds(days, cause, lower):
    t, d, lo = (np.asarray(v) for v in (days, cause, lower))
    bad = (d == 1) & (t < lo)
    unknown = (d == 0) & (t < lo)
    return float(np.mean(~(bad | unknown))), float(np.mean(~bad))
