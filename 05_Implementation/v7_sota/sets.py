from dataclasses import dataclass
from decimal import Decimal, ROUND_CEILING

import numpy as np
from scipy.special import ndtr, ndtri


def rank_index(n, tail):
    a = Decimal(str(tail))
    if not 0 < a < 1 or n < 1:
        raise ValueError('rank requires n >= 1 and a tail probability in (0, 1)')
    return int((n * (1 - a)).to_integral_value(rounding=ROUND_CEILING))


def component_max(scores, groups):
    s, g = np.asarray(scores, float), np.asarray(groups)
    if s.ndim != 1 or s.shape != g.shape or np.isnan(s).any():
        raise ValueError('expected aligned scores and components without NaN scores')
    ids, inv = np.unique(g, return_inverse=True)
    out = np.full(len(ids), -np.inf)
    np.maximum.at(out, inv, s)
    return out


def component_mean(values, groups):
    x = np.asarray(values, float)
    g, inv, n = np.unique(groups, return_inverse=True, return_counts=True)
    if x.shape[0] != len(inv):
        raise ValueError('component means require aligned rows')
    out = np.zeros((len(g), *x.shape[1:]))
    np.add.at(out, inv, x)
    return out / n.reshape((-1,) + (1,) * (x.ndim - 1))


def split_rank(scores, groups, alpha):
    s = component_max(scores, groups)
    b = rank_index(len(s) + 1, alpha)
    return float(np.partition(s, b - 1)[b - 1]) if b <= len(s) else np.inf


def tv(a, b):
    return .5 * np.abs(np.asarray(a) - np.asarray(b)).sum(-1)


def _simplex(x):
    return np.isfinite(x).all() and (x >= 0).all() and np.allclose(x.sum(-1), 1., atol=1e-7, rtol=0)


def _within_budget(d, a, score):
    """Same float64 division used to form an omitted score: d / a <= score (no extra tolerance)."""
    return np.asarray(d, float) / np.asarray(a, float) <= np.asarray(score, float)


def _envelope_bound(disp, budget, center_error, scale, score, d):
    """Outward-rounded TV envelope that conservatively contains every d/a <= score member.

    U = (a*R) rounded outward, E = min(1, ((disp + U)(1+gamma)/(1-gamma) + 2*eta) + center_error)
    with every float64 operation rounded outward via np.nextafter.
    """
    up = np.nextafter
    tiny = np.finfo(float).tiny
    u = 2. ** -53
    eta = (d + 2) * tiny
    delta = 4. * (d + 2) * u
    prod = up(np.asarray(scale) * np.asarray(score), np.inf)
    upper = up(up(np.asarray(disp) + prod, np.inf) + 2. * eta, np.inf)
    factor = up(up(1. + delta, np.inf) / up(1. - delta, -np.inf), np.inf)
    return np.minimum(1., up(up(up(upper * factor, np.inf) + eta, np.inf) + np.asarray(center_error), np.inf))


class TVJackknife:
    def __init__(self, center, forecasts, scales, omitted_scores, alpha):
        c, p, a, r = map(lambda x: np.asarray(x, float), (center, forecasts, scales, omitted_scores))
        if (c.ndim != 2 or r.ndim != 1 or p.shape != (len(r), *c.shape) or a.shape != p.shape[:2]
                or not _simplex(c) or not _simplex(p) or not np.isfinite(a).all() or (a <= 0).any()
                or not np.isfinite(r).all() or (r < 0).any()):
            raise ValueError('invalid leave-one-component simplex forecasts, scales, or scores')
        self.center, self.forecasts, self.scores, self.scales = c, p, r, a
        self.rank = rank_index(len(r) + 1, Decimal(str(alpha)) / 2)
        self.required = len(r) - self.rank + 1
        self.displacement = tv(p, c)
        self.calibration = a * r[:, None]
        self.envelopes = np.minimum(1., self.displacement + self.calibration)
        self.radius = (np.partition(self.envelopes, self.rank - 1, axis=0)[self.rank - 1]
                       if self.rank <= len(r) else np.ones(len(c)))

    def contains(self, outcomes):
        y = np.asarray(outcomes, float)
        if y.shape != self.center.shape or not _simplex(y):
            raise ValueError('candidate must provide one composition at every component target')
        included = np.all(_within_budget(tv(self.forecasts, y), self.scales, self.scores[:, None]), axis=1)
        return bool(included.sum() >= self.required)


class TVJackknifeStream:
    def __init__(self, groups, n_models, n_centers, alpha):
        g = np.asarray(groups)
        if g.ndim != 1 or not len(g) or n_models < 1 or n_centers < 1:
            raise ValueError('expected nonempty pairs, refits and centers')
        self._ids, self._group = np.unique(g, return_inverse=True)
        self._n_models, self._n_centers, self._added = n_models, n_centers, 0
        self.rank = rank_index(n_models + 1, Decimal(str(alpha)) / 2)
        self.required = n_models - self.rank + 1
        shape = (n_centers, len(g))
        self._ranks = np.empty((*shape, n_models if self.required else 0))
        self._displacement = np.zeros(shape)
        self._center_error = np.empty(shape)
        self._capped = np.zeros(shape, dtype=np.intp)
        self._calibration = np.zeros(len(g))
        self._seen = np.zeros((n_models,len(g)),bool)
        self._inside = np.ones((n_models,len(self._ids)),bool)

    @property
    def scalar_workspace_bytes(self):
        return sum(x.nbytes for x in (self._ids, self._group, self._ranks, self._displacement,
                                      self._center_error, self._capped, self._calibration, self._seen, self._inside))

    def push(self, m, score, sl, prediction, scale, centers, outcomes):
        if not 0 <= m < self._n_models or not np.isfinite(score) or score < 0:
            raise ValueError('expected a finite nonnegative score and valid omission index')
        seen = self._seen[m]
        start, stop, step = sl.indices(len(seen))
        if step != 1 or stop <= start or seen[sl].any():
            raise ValueError('expected disjoint nonempty contiguous pair slices')
        p, a, c, y = (np.asarray(v, float) for v in (prediction, scale, centers, outcomes))
        if (p.ndim != 2 or not p.shape[1] or p.shape[0] != stop - start or a.shape != (len(p),)
                or c.shape != (self._n_centers, *p.shape) or y.shape != p.shape or not _simplex(p)
                or not np.isfinite(a).all() or (a <= 0).any()):
            raise ValueError('invalid chunk forecasts, scales, centers or outcomes')
        if m == 0:
            if not _simplex(c) or not _simplex(y):
                raise ValueError('centers and outcomes must be closed simplex rows')
            self._center_error[:, sl] = tv(c, y)
        seen[sl] = True
        budget = a * score
        # Per-pair exact membership (tv/a <= score); NOT a[:, None], which would silently broadcast across pairs.
        np.logical_and.at(self._inside[m], self._group[sl], _within_budget(tv(p, y), a, score))
        self._calibration[sl] += budget
        for k, center in enumerate(c):
            e = tv(center, p)
            self._displacement[k, sl] += e
            e += budget
            self._capped[k, sl] += e >= 1.
            if self.required:
                self._ranks[k, sl, m] = np.minimum(1., e)

    def add(self, score, chunks):
        for chunk in chunks:
            self.push(self._added,score,*chunk)
        self._added += 1

    def finish(self):
        if not self._seen.all():
            raise ValueError('incomplete omitted-component refits')
        if self.required:
            self._ranks.partition(self.rank - 1, axis=-1)
            radii = self._ranks[..., self.rank - 1]
        else:
            radii = np.ones_like(self._displacement)
        # Minimize each component's average radius before accessing membership or outcomes.
        chosen = np.array([np.argmin(np.ascontiguousarray(radii[:, self._group == k]).mean(1))
                           for k in range(len(self._ids))])
        at = (chosen[self._group], np.arange(len(self._group)))
        radius = radii[at]
        exact = self._inside.sum(0) >= self.required
        enclosed = (radius == 1.) | (self._center_error[at] <= radius)
        envelope = component_max(~enclosed, self._group) == 0
        return {'rank': self.rank, 'required': self.required, 'center_by_component': chosen,
                'radius': radius, 'exact': exact, 'envelope': envelope,
                'displacement': self._displacement[at] / self._n_models,
                'calibration': self._calibration / self._n_models,
                'capped_leave_one_envelopes': int(self._capped[at].sum()),
                'leave_one_envelopes': self._n_models * len(radius)}


@dataclass(frozen=True)
class CQR:
    bounds: np.ndarray
    raw: np.ndarray
    rank: float
    shift: np.ndarray
    initial_width: np.ndarray
    clipped: np.ndarray
    empty: np.ndarray


def cqr(cal_quantiles, cal_y, cal_group, cal_scale, quantiles, scale, alpha, support, signed):
    qcal, y, a, q, b = map(lambda x: np.asarray(x, float), (cal_quantiles, cal_y, cal_scale, quantiles, scale))
    if a.ndim==1:
        a = np.repeat(a[:,None],2,axis=1)
    if b.ndim==1:
        b = np.repeat(b[:,None],2,axis=1)
    if (y.ndim != 1 or qcal.shape != (len(y), 2) or a.shape != qcal.shape or b.shape != q.shape
            or q.ndim!=2 or q.shape[1]!=2 or not all(np.isfinite(v).all() for v in (qcal, y, a, q, b))
            or (a <= 0).any() or (b <= 0).any() or (qcal[:, 0] > qcal[:, 1]).any()
            or (q[:, 0] > q[:, 1]).any()):
        raise ValueError('CQR requires finite ordered quantiles, observed labs and positive aligned scales')
    lo, hi = support
    if not np.isfinite([lo, hi]).all() or lo >= hi or ((y < lo) | (y > hi)).any():
        raise ValueError('CQR target is outside its declared bounded support')
    score = np.maximum((qcal[:, 0] - y)/a[:,0], (y - qcal[:, 1])/a[:,1])
    rank = split_rank(score if signed else np.maximum(score, 0), cal_group, alpha)
    step = b * rank
    raw = q + step*np.array([-1.,1.])
    bounds = np.column_stack((np.maximum(raw[:, 0], lo), np.minimum(raw[:, 1], hi)))
    return CQR(bounds, raw, rank, step.sum(1), q[:, 1] - q[:, 0], np.any(bounds != raw, axis=1), bounds[:, 0] > bounds[:, 1])


def gaussian_mixture(mean, sigma, levels):
    m, s, p = (np.asarray(x, float) for x in (mean, sigma, levels))
    if (m.ndim < 2 or not m.size or s.shape != m.shape or not np.isfinite(m).all() or not np.isfinite(s).all()
            or (s <= 0).any() or p.ndim != 1 or not np.all((0 < p) & (p < 1))):
        raise ValueError('expected finite seed-by-row distributions and interior quantiles')
    extremes = m[..., None] + s[..., None] * ndtri(p)
    lo, hi = extremes.min(0), extremes.max(0)
    for _ in range(54):
        mid = (lo + hi) / 2
        left = ndtr((mid - m[..., None]) / s[..., None]).mean(0) < p
        lo, hi = np.where(left, mid, lo), np.where(left, hi, mid)
    return (lo + hi) / 2, np.mean(s**2, axis=0) + np.mean((m - m.mean(0))**2, axis=0)
