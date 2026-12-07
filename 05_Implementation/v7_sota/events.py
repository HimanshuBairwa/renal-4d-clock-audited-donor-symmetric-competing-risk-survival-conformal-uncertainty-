from dataclasses import dataclass

import numpy as np
from scipy.special import logsumexp, softmax


def day_exposure(knots, completed_days):
    starts = np.asarray(knots[:-1], int)
    ends = np.asarray(knots[1:], int).copy()
    ends[-1] += 1
    return np.maximum(0, np.minimum(np.asarray(completed_days)[..., None], ends) - starts)


def daily_cif(eta, knots, horizons):
    z = np.asarray(eta, float)
    h, k = np.asarray(horizons), np.asarray(knots)
    if (z.ndim < 2 or len(k) != z.shape[-2] + 1 or k[0] != 0 or (np.diff(k) <= 0).any()
            or not np.all(k == k.astype(int)) or not np.all(h == h.astype(int))
            or ((h < 0) | (h > k[-1])).any() or not np.isfinite(z).all()):
        raise ValueError('invalid finite cause logits or integer-day grid')
    duration = day_exposure(k, h + 1)
    log_p0 = -np.logaddexp(0., logsumexp(z, axis=-1))
    log_block = log_p0[..., None, :] * duration
    log_before = np.cumsum(np.concatenate((np.zeros_like(log_block[..., :1]), log_block[..., :-1]), axis=-1), axis=-1)
    # Factoring out the conditional cause fractions avoids dividing two underflowing probabilities.
    failure = np.exp(log_before) * -np.expm1(log_block)
    return np.exp(log_block.sum(-1)), failure @ softmax(z, axis=-1)


@dataclass(frozen=True)
class Records:
    stop: np.ndarray
    last_complete: np.ndarray
    cause: np.ndarray
    upper: np.ndarray


def day_records(time, cause, horizon):
    t, d = np.asarray(time, float), np.asarray(cause, int)
    if (t.ndim != 1 or d.shape != t.shape or horizon < 0 or horizon != int(horizon)
            or (d < -1).any() or not np.isfinite(t[d >= 0]).all() or (t[d >= 0] < 0).any()):
        raise ValueError('invalid observed time, cause or horizon')
    end = np.ceil(np.where(d >= 0, np.minimum(t, horizon + 1), 0.)).astype(int)
    event = (d > 0) & (end <= horizon)
    known = event | ((d >= 0) & (end > horizon))
    last = np.where(known, np.minimum(end, horizon), end - 1)
    stop = np.where(known, last, last + 1)
    return Records(stop, last, np.where(event, d, np.where(known, 0, -1)), np.where(known, stop, horizon))


def cause_payoff(records, causes):
    return np.where(records.cause >= 0, np.isin(records.cause, causes).astype(float), np.nan)


def coarsened_coverage(feasible_lo, feasible_hi, lower, upper_exclusive):
    a, b, l, r = map(np.asarray, (feasible_lo, feasible_hi, lower, upper_exclusive))
    if (a > b).any():
        raise ValueError('empty feasible record')
    return (a >= l) & (b < r), (b >= l) & (a < r) & (l < r)


def dr_cs(stop, last_complete, payoff, censor, outcome):
    u, c, y, g, m = map(np.asarray, (stop, last_complete, payoff, censor, outcome))
    known = c >= u
    if (u.ndim != 1 or c.shape != u.shape or y.shape != u.shape or g.ndim != 2 or len(g) != len(u)
            or g.shape != m.shape or np.any((u < 0) | (u >= g.shape[1])) or np.any(c < -1)
            or not np.array_equal(np.isfinite(y), known) or np.any((y[known] < 0) | (y[known] > 1))
            or not np.all((g > 0) & (g <= 1)) or (np.diff(g, axis=1) > 1e-12).any()
            or not np.all((m >= 0) & (m <= 1))):
        raise ValueError('DR-CS requires positive monotone censor survival, bounded payoffs and ordered completed days')
    rows = np.arange(len(u))
    risk = np.arange(g.shape[1])
    previous = np.column_stack((np.ones(len(u)), g[:, :-1]))
    aug = (g / previous - (c[:, None] >= risk)) * m / g
    exposed = (u[:, None] >= risk) & (c[:, None] >= risk - 1)
    return np.where(known, y, 0.) / g[rows, u] + np.sum(np.where(exposed, aug, 0.), axis=1)
