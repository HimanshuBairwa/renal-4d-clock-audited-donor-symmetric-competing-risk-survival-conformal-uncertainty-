from collections import Counter
from contextlib import contextmanager
from decimal import Decimal
from hashlib import sha256
from time import perf_counter

import numpy as np
from scipy.linalg import solve
from scipy.optimize import minimize
from scipy.special import softmax, xlogy
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

from riemannian_ou import edges
from v6_pan_optn.contracts import assign_folds
from v6_pan_optn.geometry import power_path, tv_anchor
from v6_pan_optn.public import CompositionFit, _average_ci, _forecast_rows, _forecaster, _select_composition

from .sets import TVJackknifeStream, _simplex, component_max, component_mean, rank_index, split_rank, tv


_FROZEN_POWER = (1., .25, 0, False)
_TV_POWER = (2., 1., 0, True)
_TV_ATLAS_MAX_TIMES = 150
_TV_ATLAS_MAX_ENTRIES = 500_000


def tangent_speed(p, v):
    return np.sum(p * (v - np.sum(p*v, axis=-1, keepdims=True))**2, axis=-1)


def _clr(p, delta):
    z = np.log(np.maximum(p, delta))
    z -= z.mean(-1, keepdims=True)
    return z


def _canonical(p, g, t):
    order = np.lexsort((t, g))
    labels = g[order]
    blocks = np.split(order, np.flatnonzero(labels[1:] != labels[:-1]) + 1)
    # Fit and inner split order depend on the trajectories, not group names.
    blocks.sort(key=lambda i: sha256(np.asarray(t[i], '<f8').tobytes() + np.asarray(p[i], '<f8').tobytes()).digest())
    order = np.concatenate(blocks)
    ids = np.repeat(np.arange(len(blocks)), [len(i) for i in blocks])
    return p[order], ids, t[order], np.array([g[i[0]] for i in blocks])


def _pair_indices(g, t):
    if (np.unique(g, return_counts=True)[1] < 2).any():
        raise ValueError('every component must have at least one strictly forward pair')
    return edges(g, t)[0].T


def _prefix_equilibrium(p, g, t):
    out = np.empty_like(p)
    order = np.lexsort((t, g))
    groups = g[order]
    for ids in np.split(order, np.flatnonzero(groups[1:] != groups[:-1]) + 1):
        counts = np.searchsorted(t[ids], t[ids], side='left')
        mass = np.vstack((np.zeros((1, p.shape[1])), np.cumsum(p[ids], axis=0)))
        out[ids] = (mass[counts] + p[ids]) / (counts[:, None] + 1.)
    return out


def _tv_mix_weight(a, b, y, w):
    d = b - a
    good = abs(d) > 1e-14
    if not good.any():
        return 0.
    slopes = abs(d) * w[:, None]
    roots = ((y - a)[good] / d[good]).clip(0., 1.)
    weights = slopes[good]
    order = np.argsort(roots, kind='stable')
    k = np.searchsorted(weights[order].cumsum(), weights.sum() / 2.)
    return float(roots[order[min(k, len(order) - 1)]])


def _simplex_tv_weights(candidates, y, w, l2=1e-4, prior=None):
    """Fit convex simplex mixture weights minimizing smooth Huber-approximated person-macro TV."""
    m = len(candidates)
    if m == 1:
        return np.ones(1)
    # candidates: (M, N, D), y: (N, D), w: (N,)
    c = np.asarray(candidates, float)
    act = (c.max(axis=(0, 1)) > 0) | (y.max(axis=0) > 0)
    if act.any() and not act.all():
        c = np.ascontiguousarray(c[:, :, act])
        y = np.ascontiguousarray(y[:, act])
    w_norm = (w / max(w.sum(), 1e-12))[:, None]
    eps = 1e-4
    if prior is not None:
        u_ref = np.log(np.maximum(np.asarray(prior, float), 1e-4))
        u_ref -= u_ref.mean()
    else:
        u_ref = np.zeros(m)

    def obj(u):
        v = softmax(u)
        pred = np.einsum('m,mnd->nd', v, c)
        diff = pred - y
        ad = np.hypot(diff, eps)
        err = u - u_ref
        loss = .5 * np.sum(w_norm * (ad - eps)) + l2 * float(err @ err)
        g_pred = .5 * w_norm * (diff / ad)
        g_v = np.einsum('mnd,nd->m', c, g_pred)
        return loss, v * (g_v - float(v @ g_v)) + 2. * l2 * err

    res = minimize(obj, u_ref.copy(), jac=True, method='L-BFGS-B', options={'ftol': 1e-10, 'gtol': 1e-7, 'maxiter': 150})
    return softmax(res.x)


def _tv_blend(a, b, theta):
    out = (1. - theta) * np.asarray(a, float) + theta * np.asarray(b, float)
    return out / out.sum(1, keepdims=True)


def _unit_scale(x):
    return np.ones(len(x))


_unit_scale._is_unit = True


class _Rank4Flow:
    """Four integrated log-ratio directions u,b*u,v,b*v over all components (identity at zero lag)."""

    def __init__(self, coeff, lag, center):
        self.coeff, self.lag, self.center = coeff, lag, center
        self.cap = 2.

    @staticmethod
    def basis(t, g):
        """tau = median of person-specific median adjacent lags; c = median visit time."""
        order = np.argsort(t, kind='stable')
        starts = np.r_[0, np.cumsum(np.bincount(g))[:-1]]
        bounds = np.r_[starts, len(order)]
        med = [np.median(t[order[a:b]][1:] - t[order[a:b]][:-1]) for a, b in zip(bounds[:-1], bounds[1:])]
        med = np.asarray(med, float)
        med = med[np.isfinite(med) & (med > 0)]
        tau = float(np.median(med)) if len(med) else 1.
        return tau, float(np.median(t))

    @staticmethod
    def fit(train, opts, ids=None):
        rows = np.arange(len(train.t)) if ids is None else np.flatnonzero(np.isin(train.g, ids))
        who = np.unique(train.g[rows])
        use = train._pair_rows(who)
        tau, center = _Rank4Flow.basis(train.t, np.ascontiguousarray(train.g))
        ridge = float(opts['rank4_ridge'])
        dim = train.p.shape[1]
        gram = ridge * np.eye(4)
        rhs = np.zeros((4, dim))
        log = np.log(np.maximum(train.p, opts['zero_replace']))
        if log.shape[1]:
            log -= log.mean(1, keepdims=True)
        total = float(train.weight[use].sum())
        for sl in np.array_split(use, max(1, (len(use) + 4095) // 4096)):
            if not len(sl):
                continue
            i, j = train.i[sl], train.j[sl]
            lag = train.t[j] - train.t[i]
            B = _Rank4Flow.design(train.t[i], lag, train.t[j], tau, center)
            delta = log[j] - log[i]
            ww = train.weight[sl] / total
            gram += B.T @ (ww[:, None] * B)
            rhs += B.T @ (ww[:, None] * delta)
        return _Rank4Flow(solve(gram, rhs, assume_a='pos'), tau, center)

    @staticmethod
    def design(t0, lag, t1, tau, center):
        b = np.tanh((np.asarray(t0) - center) / tau)
        u = -np.expm1(-np.asarray(lag) / tau)
        v = -np.expm1(-2. * np.asarray(lag) / tau)
        return np.column_stack((u, b * u, v, b * v))

    def identity(self, x, t0, t1):
        return np.asarray(x, float).copy()

    def predict(self, x, t0, t1, cap=None):
        x = np.asarray(x, float)
        cap = float(self.cap if cap is None else cap)
        lag = np.asarray(t1, float) - np.asarray(t0, float)
        if (lag < 0).any():
            raise ValueError('rank-four forecasts cannot travel backwards in time')
        h = self.design(t0, lag, t1, self.lag, self.center) @ self.coeff
        h *= np.minimum(1., cap / np.maximum(np.abs(h).max(1), cap))[:, None]
        v = np.clip(x, 1e-300, None) * np.exp(h)
        return v / v.sum(1, keepdims=True)


def _stabilized_drift_scale(features, loss, group, penalty, *, floor=.20, cap=1., damp=1.):
    _, inv, n = np.unique(group, return_inverse=True, return_counts=True)
    weight = 1. / n[inv]
    weight /= weight.mean()
    scaler = StandardScaler().fit(features, sample_weight=weight)
    y_log = np.log(np.clip(loss, .05, 1.))
    fit = Ridge(alpha=penalty).fit(scaler.transform(features), y_log, sample_weight=weight)
    lo, hi = np.log(floor), np.log(cap)
    if damp < 1.:
        # Damped upper-tail normalized scale used inside _select_scale's fixed-vs-learned comparison
        raw_tr = fit.predict(scaler.transform(features))
        center_tr = float(np.average(raw_tr, weights=weight))
        damped_tr = center_tr + damp * (raw_tr - center_tr)
        ref_q = float(np.quantile(damped_tr, .90))
        return lambda x: np.clip(np.exp(center_tr + damp * (fit.predict(scaler.transform(x)) - center_tr) - ref_q), floor, cap)
    return lambda x: np.exp(np.clip(fit.predict(scaler.transform(x)), lo, hi))


class _Pairs:
    def __init__(self, p, g, t, indices=None, prefix=None):
        self.p = p
        self.i, self.j = _pair_indices(g, t) if indices is None else indices
        self.who, self.start, self.end = g[self.i], t[self.i], t[self.j]
        self.prefix = _prefix_equilibrium(p, g, t) if prefix is None else prefix

    def chunks(self, block):
        for first in range(0, len(self.i), block):
            sl = slice(first, min(first + block, len(self.i)))
            yield sl, self.p[self.i[sl]], self.p[self.j[sl]], self.start[sl], self.end[sl]


def _waterfill_dense(p, w):
    b_sz, k_sz, d_sz = p.shape
    if b_sz * d_sz <= 4096 or (p < 0).any():
        order = np.argsort(p, axis=1, kind='stable')
        y = np.take_along_axis(p, order, axis=1)
        mass = np.take_along_axis(np.broadcast_to(w[..., None], p.shape), order, axis=1)
        z = np.zeros_like(y[:, :1])
        length = np.diff(np.concatenate((z, y, np.ones_like(z)), axis=1), axis=1)
        slope = np.concatenate((z, np.cumsum(mass, axis=1)), axis=1)
        ls, ss = length.reshape(b_sz, -1), slope.reshape(b_sz, -1)
        k = np.argsort(ss, axis=1, kind='stable')
        total = np.cumsum(np.take_along_axis(ls, k, axis=1), axis=1)
        at = np.argmax(total >= 1. - 1e-14, axis=1)
        cutoff = ss[np.arange(b_sz), k[np.arange(b_sz), at]][:, None]
        tol = 16 * np.finfo(float).eps * w.sum(1, keepdims=True)
        before = ss < cutoff - tol
        equal = abs(ss - cutoff) <= tol
        required = 1. - (ls * before).sum(1, keepdims=True)
        eq_len = (ls * equal).sum(1, keepdims=True)
        fill = np.divide(required, eq_len, out=np.zeros_like(required), where=eq_len > 0)
        answer = (length * (before + equal * np.clip(fill, 0., 1.)).reshape(length.shape)).sum(1)
        return answer / answer.sum(1, keepdims=True)
    # Exact O(B * D * K) telescoping-histogram waterfill with AVX-512 uint64 stable bit-packed sort
    p_t = np.ascontiguousarray(p.swapaxes(1, 2))
    if k_sz <= 32:
        u = p_t.view(np.uint64)
        packed = (u & ~np.uint64(0x1F)) | np.arange(k_sz, dtype=np.uint64)[None, None, :]
        packed.sort(axis=-1)
        order = (packed & np.uint64(0x1F)).astype(np.intp)
    else:
        order = np.argsort(p_t, axis=-1, kind='stable')
    y = np.take_along_axis(p_t, order, axis=-1)
    cm = np.take_along_axis(w, order.reshape(b_sz, -1), axis=1).reshape(b_sz, d_sz, k_sz)
    np.cumsum(cm, axis=-1, out=cm)
    w_sum = w.sum(1)
    dy = np.empty_like(y)
    if k_sz > 1:
        dy[:, :, :-1] = y[:, :, 1:] - y[:, :, :-1]
    dy[:, :, -1] = 1. - y[:, :, -1]
    nbins = 256
    b_idx = np.minimum((cm * (nbins / w_sum[:, None, None])).astype(np.int32), nbins - 1)
    flat_bins = (np.arange(b_sz, dtype=np.int32)[:, None, None] * nbins + b_idx).ravel()
    hist = np.bincount(flat_bins, weights=dy.ravel(), minlength=b_sz * nbins).reshape(b_sz, nbins)
    hist[:, 0] += y[:, :, 0].sum(1)
    cum_hist = np.cumsum(hist, axis=1)
    q_star = np.argmax(cum_hist >= 1. - 1e-14, axis=1)
    cutoff = np.zeros(b_sz, float)
    for r in range(b_sz):
        qb = q_star[r]
        prev = cum_hist[r, qb - 1] if qb > 0 else 0.
        m_sub = b_idx[r] == qb
        s_sub = cm[r][m_sub]
        l_sub = dy[r][m_sub]
        if qb == 0:
            s_sub = np.concatenate((np.zeros(d_sz, float), s_sub))
            l_sub = np.concatenate((y[r, :, 0], l_sub))
        ord_s = np.argsort(s_sub, kind='quicksort')
        at = np.argmax(np.cumsum(l_sub[ord_s]) >= 1. - 1e-14 - prev)
        cutoff[r] = s_sub[ord_s[at]]
    tol = 16 * np.finfo(float).eps * w_sum
    has_seg0_lt = 0. < (cutoff - tol)
    cnt_lt = (cm < (cutoff - tol)[:, None, None]).sum(-1)
    y_lt = np.where(has_seg0_lt[:, None],
                    np.where(cnt_lt == k_sz, 1., np.take_along_axis(y, np.minimum(cnt_lt, k_sz - 1)[..., None], axis=-1).squeeze(-1)),
                    0.)
    cnt_le = (cm <= (cutoff + tol)[:, None, None]).sum(-1)
    y_le = np.where(cnt_le == k_sz, 1., np.take_along_axis(y, np.minimum(cnt_le, k_sz - 1)[..., None], axis=-1).squeeze(-1))
    eq_seg = y_le - y_lt
    req = 1. - y_lt.sum(1, keepdims=True)
    eq_tot = eq_seg.sum(1, keepdims=True)
    fill = np.clip(np.divide(req, eq_tot, out=np.zeros_like(req), where=eq_tot > 0), 0., 1.)
    ans = y_lt + fill * eq_seg
    return ans / ans.sum(1, keepdims=True)


def _waterfill_tv(profile, weights):
    p, w = np.asarray(profile, float), np.asarray(weights, float)
    if p.ndim != 3 or w.shape != p.shape[:2] or (w < 0).any() or (w.sum(1) <= 0).any():
        raise ValueError('weighted TV median needs a positive neighbor mass')
    if p.shape[2] <= 128 or (np.abs(p.sum(-1) - 1.) >= 1e-9).any():
        return _waterfill_dense(p, w)
    # Exact coordinate sparsity: on simplex vectors, any coordinate identically 0 across all K neighbors has slope=w_sum on (0,1]
    # and cannot become positive before sum_j max_i p_ij >= 1 is exhausted across active coordinates.
    nz_cols = [np.flatnonzero((p[r] > 0).any(0)) for r in range(len(p))]
    max_act = max((len(c) for c in nz_cols), default=0)
    if max_act == 0 or max_act * 2 >= p.shape[2]:
        return _waterfill_dense(p, w)
    sub = np.zeros((len(p), p.shape[1], max_act), float)
    for r, cols in enumerate(nz_cols):
        sub[r, :, :len(cols)] = p[r, :, cols].T
    ans_sub = _waterfill_dense(sub, w)
    out = np.zeros((len(p), p.shape[2]), float)
    for r, cols in enumerate(nz_cols):
        out[r, cols] = ans_sub[r, :len(cols)]
    bad = np.abs(out.sum(1) - 1.) >= 1e-7
    if bad.any():
        out[bad] = _waterfill_dense(p[bad], w[bad])
    return out / out.sum(1, keepdims=True)


class _FastAtlasBank:
    """Vectorized 21-option v4/v6 ExactAtlas bank with exact O(1) LOO sorting/root subtraction."""

    def __init__(self, p, g, t, max_borrow=0.):
        from simplex_duality_v4 import CLOCKS, GRID, _water

        self.p = np.asarray(p, float)
        self.g = np.asarray(g)
        self.t = np.asarray(t, float)
        self.root = np.sqrt(self.p)
        self.CLOCKS, self.GRID = CLOCKS, GRID
        self.days = np.unique(self.t)
        self.day_map = {float(d): idx for idx, d in enumerate(self.days)}
        d_dim = self.p.shape[1]
        n_days = len(self.days)
        self.full_centers = np.empty((n_days, 3, d_dim), float)
        self.day_sorted = []
        self.day_root_sum = np.empty((n_days, d_dim), float)
        self.day_group_row = []
        for idx, day in enumerate(self.days):
            ii = np.flatnonzero(self.t == day)
            v = self.p[ii]
            r = self.root[ii]
            n = len(v)
            if len(np.unique(self.g[ii])) != n:
                raise ValueError('duplicate patient/day')
            s = np.sort(v, axis=0)
            rsum = r.sum(0)
            med = (s[(n - 1) // 2] + s[n // 2]) * .5
            exact = _water(n, lambda k, s=s: s[k])
            rr = rsum ** 2
            rr /= rr.sum()
            self.full_centers[idx, 0] = med / med.sum() if med.sum() > 0 else rr
            self.full_centers[idx, 1] = exact
            self.full_centers[idx, 2] = rr
            self.day_sorted.append(s)
            self.day_root_sum[idx] = rsum
            self.day_group_row.append({grp: pos for pos, grp in enumerate(self.g[ii])})
        self.day_rows = [np.flatnonzero(self.t == day) for day in self.days]
        self.pairs = {}
        if max_borrow > 0:
            ij, _ = edges(self.g, self.t)
            i, j = ij.T
            for pair in np.unique(np.c_[self.t[i], self.t[j]], axis=0):
                ok = (self.t[i] == pair[0]) & (self.t[j] == pair[1])
                if ok.sum() >= 4:
                    self.pairs[(float(pair[0]), float(pair[1]))] = (self.root[i[ok]], self.root[j[ok]])

    def _apply_path(self, origin, anchor, t0, t1, family, clock_idx):
        from simplex_duality_v4 import huber_path
        from v3_math import fraction

        f = fraction(t0, t1, *self.CLOCKS[clock_idx])
        if family == 'Huber':
            return huber_path(origin, anchor, f[:, None], 1. / origin.shape[1])
        pwr = {'spherical_power': .25, 'exact_power': .65}.get(family, 1.)
        if pwr == 1.:
            return (1. - f)[:, None] * origin + f[:, None] * anchor
        if pwr == .25:
            # Exact SIMD quarter-power geodesic interpolation without libm pow() overhead
            raw = np.square(np.square((1. - f)[:, None] * np.sqrt(np.sqrt(origin)) + f[:, None] * np.sqrt(np.sqrt(anchor))))
            return raw / raw.sum(-1, keepdims=True)
        return power_path(origin, anchor, f, pwr)

    def borrow_targets(self, origin, t0, t1):
        out = {}
        if not self.pairs:
            return out
        root_origin = np.sqrt(origin)
        for lag, (rx, ry) in self.pairs.items():
            mask = (t0 == lag[0]) & (t1 == lag[1])
            if mask.any():
                w = softmax((root_origin[mask] @ rx.T) / .12, axis=1)
                q = np.square(w @ ry)
                out[lag] = (mask, q / q.sum(1, keepdims=True))
        return out

    def base_targets(self, origin, t1):
        base = np.broadcast_to(origin[:, None, :], (len(origin), 3, origin.shape[1])).copy()
        idx = np.searchsorted(self.days, t1)
        hit = idx < len(self.days)
        valid = np.zeros(len(t1), bool)
        valid[hit] = self.days[idx[hit]] == t1[hit]
        if valid.any():
            base[valid] = self.full_centers[idx[valid]]
        return base

    def predict(self, origin, t0, t1, key, borrow=0., *, base=None, borrowed=None):
        origin = np.asarray(origin, float)
        t0, t1 = np.asarray(t0, float), np.asarray(t1, float)
        family, clock_idx = self.GRID[key]
        if family == 'LOCF':
            return origin.copy()
        j = 0 if family == 'normalized_median' else 2 if family == 'spherical_power' else 1
        if base is not None:
            a = base[:, j].copy()
        else:
            a = origin.copy()
            idx = np.searchsorted(self.days, t1)
            hit = (idx < len(self.days))
            valid = np.zeros(len(t1), bool)
            valid[hit] = self.days[idx[hit]] == t1[hit]
            if valid.any():
                a[valid] = self.full_centers[idx[valid], j]
        if borrow > 0 and self.pairs:
            b_map = self.borrow_targets(origin, t0, t1) if borrowed is None else borrowed
            for mask, q_norm in b_map.values():
                a[mask] = (1. - borrow) * a[mask] + borrow * q_norm
        return self._apply_path(origin, a, t0, t1, family, clock_idx)

    def predict_loo(self, origin, t0, t1, key, omit_group):
        from simplex_duality_v4 import _water

        origin = np.asarray(origin, float)
        t0, t1 = np.asarray(t0, float), np.asarray(t1, float)
        family, clock_idx = self.GRID[key]
        if family == 'LOCF':
            return origin.copy()
        j = 0 if family == 'normalized_median' else 2 if family == 'spherical_power' else 1
        a = origin.copy()
        for dest in np.unique(t1):
            d_idx = self.day_map.get(float(dest))
            if d_idx is None:
                continue
            mask = t1 == dest
            gmap = self.day_group_row[d_idx]
            if omit_group not in gmap:
                a[mask] = self.full_centers[d_idx, j]
                continue
            rows = self.day_rows[d_idx]
            n = len(rows)
            if n <= 1:
                continue
            pos = gmap[omit_group]
            row_val = self.p[rows[pos]]
            row_root = self.root[rows[pos]]
            rr = (self.day_root_sum[d_idx] - row_root) ** 2
            rr /= rr.sum()
            if j == 2:
                a[mask] = rr
            else:
                s = self.day_sorted[d_idx]
                N = n - 1
                get = lambda k, rv=row_val, s=s: np.where(rv <= s[k], s[k + 1], s[k])
                if j == 0:
                    med = (get((N - 1) // 2) + get(N // 2)) * .5
                    a[mask] = med / med.sum() if med.sum() > 0 else rr
                else:
                    a[mask] = _water(N, get)
        return self._apply_path(origin, a, t0, t1, family, clock_idx)


class _FastLOCOPower:
    """O(1) leave-one-component-out exact match to _SubsetAtlas(..., _FROZEN_POWER) without scanning rows."""

    def __init__(self, root_chart, g, t, balanced):
        self.days = np.unique(t)
        self.day_sum = np.zeros((len(self.days), root_chart.shape[1]), float)
        self.group_contrib = {}
        day_idx = np.searchsorted(self.days, t)
        weighted = root_chart * balanced[:, None]
        np.add.at(self.day_sum, day_idx, weighted)
        for k, d_i in enumerate(day_idx):
            self.group_contrib[(int(g[k]), int(d_i))] = weighted[k]
        self.day_count = np.bincount(day_idx, minlength=len(self.days))

    def build_omitted(self, omit_id):
        keep_day = []
        centers = []
        omit_id = int(omit_id)
        for d_i, d_val in enumerate(self.days):
            c = self.group_contrib.get((omit_id, d_i))
            rem = self.day_count[d_i] - (1 if c is not None else 0)
            if rem <= 0:
                continue
            vec = self.day_sum[d_i] - c if c is not None else self.day_sum[d_i]
            sq = np.square(vec)
            centers.append(sq / sq.sum())
            keep_day.append(d_val)
        days_arr = np.asarray(keep_day, float)
        cent_arr = np.asarray(centers, float)
        return _PrecomputedPowerAtlas(days_arr, cent_arr, _FROZEN_POWER)


class _PrecomputedPowerAtlas:
    def __init__(self, days, centers, option):
        self.days = days
        self.centers = centers
        self.option = option

    def predict(self, origin, t0, t1):
        rate, power, _, _ = self.option
        idx = np.minimum(np.searchsorted(self.days, t1), len(self.days) - 1)
        target = np.where((self.days[idx] == t1)[:, None], self.centers[idx], origin)
        frac = -np.expm1(-rate * (t1 - t0) / (5. + np.maximum(t0, 0.)))
        return power_path(origin, target, frac, power)


class _TransitionBank:
    """Shared BLAS GEMM / blocked-L1 transition distance matrix across multiple bandwidths."""

    def __init__(self, p, t, i, j, weight, mode, neighbors, zero):
        self.mode, self.neighbors, self.zero = mode, neighbors, zero
        self.origin = self.encode(p[i])
        self.dest = p[j]
        self.weight = weight
        self.lag = np.log1p(t[j] - t[i])
        self.lag_bw = max(.30, float(np.std(self.lag)))
        center = self.origin.mean(0, keepdims=True)
        if mode == 'bray':
            d0 = np.abs(self.origin - center).sum(1)
        else:
            self.orig_sq = np.einsum('ij,ij->i', self.origin, self.origin)
            d0 = np.maximum(0., self.orig_sq + float(np.sum(center ** 2)) - 2. * (self.origin @ center.T)[:, 0])
        self.base_bw = max(1e-8, float(np.median(d0)))

    def encode(self, x):
        if self.mode == 'hellinger':
            return np.sqrt(x)
        if self.mode == 'aitchison':
            return _clr(x, self.zero)
        return x

    def raw_dist(self, x):
        q = self.encode(x)
        if self.mode == 'bray':
            from scipy.spatial.distance import cdist
            return cdist(q, self.origin, metric='cityblock')
        q_sq = np.einsum('ij,ij->i', q, q)[:, None]
        return np.maximum(0., q_sq + self.orig_sq[None, :] - 2. * (q @ self.origin.T))

    def predict_from_dist(self, base_dist, t0, t1, scale):
        bw = self.base_bw * scale
        size = min(len(self.dest), self.neighbors)
        lag_d = abs(np.log1p(t1 - t0)[:, None] - self.lag[None, :]) / self.lag_bw
        d = base_dist / bw + lag_d
        if size < d.shape[1]:
            part = np.argpartition(d, size - 1, axis=1)[:, :size]
            sub = np.take_along_axis(d, part, axis=1)
            order = np.argsort(sub, axis=1, kind='stable')
            pick = np.take_along_axis(part, order, axis=1)
            value = np.take_along_axis(sub, order, axis=1)
        else:
            pick = np.argsort(d, axis=1, kind='stable')
            value = np.take_along_axis(d, pick, axis=1)
        weights = np.exp(-(value - value[:, :1])) * self.weight[pick]
        return _waterfill_tv(self.dest[pick], weights)

    def predict(self, x, t0, t1, scale=1.):
        tile = max(1, min(len(x), 256))
        out = np.empty_like(x)
        for a in range(0, len(x), tile):
            b = min(a + tile, len(x))
            out[a:b] = self.predict_from_dist(self.raw_dist(x[a:b]), t0[a:b], t1[a:b], scale)
        return out


class _TransitionMedian:
    def __init__(self, p, t, i, j, weight, mode, scale, neighbors, zero, bank=None):
        self.bank = _TransitionBank(p, t, i, j, weight, mode, neighbors, zero) if bank is None else bank
        self.scale = scale

    def predict(self, x, t0, t1):
        return self.bank.predict(x, t0, t1, self.scale)


class _LagSimplexMixture:
    """4D lag-adaptive convex simplex trajectory combining Markov persistence, best ExactAtlas,
    Fisher-Rao/CLR continuous velocity, and local Hellinger TV transition median."""

    def __init__(self, weights_by_bin, cuts, experts):
        self.weights_by_bin = weights_by_bin
        self.cuts = cuts
        self.experts = experts

    def _bins(self, lag):
        return np.digitize(lag, self.cuts)

    def predict(self, x, t0, t1, prior=None):
        lag = t1 - t0
        preds = []
        for kind, model in self.experts:
            if kind == 'persistence':
                preds.append(x)
            elif kind == 'prefix':
                preds.append(x if prior is None else prior)
            elif kind == 'blend_sphere':
                m, s = model
                preds.append(_blend(m.coordinates(m.encode(x), t0, t1), s, 'sphere'))
            elif kind == 'blend_clr':
                m, s = model
                preds.append(_blend(m.coordinates(m.encode(x), t0, t1), s, 'clr'))
            else:
                preds.append(model.predict(x, t0, t1))
        stack = np.stack(preds, axis=0)  # (M, N, D)
        b_idx = self._bins(lag)
        w = self.weights_by_bin[b_idx]  # (N, M)
        out = np.einsum('nm,mnd->nd', w, stack)
        return out / out.sum(1, keepdims=True)


class _SubsetAtlas(CompositionFit):
    def __init__(self, values, time, weights, rows, option):
        self.option = option
        exact_tv = option is not None and option[3]
        ordered = rows[np.argsort(time[rows], kind='stable')]
        self.days, starts = np.unique(time[ordered], return_index=True)
        if exact_tv:
            self.centers = np.array([tv_anchor(values[k], weights[k]) for k in np.split(ordered, starts[1:])])
        else:
            v = values[ordered] * weights[ordered, None]
            self.centers = np.square(np.add.reduceat(v, starts, axis=0))
            self.centers /= self.centers.sum(axis=1, keepdims=True)
        self.targets = dict(zip(self.days, self.centers))

    def predict(self, origin, t0, t1):
        rate, power, borrow, _ = self.option
        if borrow:
            return super().predict(origin, t0, t1)
        idx = np.minimum(np.searchsorted(self.days, t1), len(self.days) - 1)
        target = np.where((self.days[idx] == t1)[:, None], self.centers[idx], origin)
        frac = -np.expm1(-rate * (t1 - t0) / (5. + np.maximum(t0, 0.)))
        return power_path(origin, target, frac, power)


class _BoundAtlas:
    def __init__(self, bank, key, borrow):
        self.bank, self.key, self.borrow = bank, key, borrow

    def predict(self, origin, t0, t1, *, base=None, borrowed=None):
        return self.bank.predict(origin, t0, t1, self.key, self.borrow, base=base, borrowed=borrowed)


class _Velocity:
    """Rank-at-most-(basis+3) linear drift, fit without pair-by-feature deltas."""

    def __init__(self, encoded, moments, rows, ids, i, j, w, t, atlas, family, opts):
        self.family = family
        self.delta, self.limit = opts['zero_replace'], opts['max_velocity']
        self.lag = float(np.median(t[j] - t[i]))
        mu = moments[0, ids].mean(0)
        var = np.maximum(0., moments[1, ids].mean(0) - mu ** 2)
        self.keep = np.argsort(-var, kind='stable')[:opts['basis']]
        self.mean, self.scale = mu[self.keep], np.sqrt(np.maximum(var[self.keep], 1e-6))
        factor, f = self.design(encoded[np.ix_(i, self.keep)], t[i], t[j])
        coeff = np.zeros((len(rows), f.shape[1]))
        wf = f * w[:, None]
        weighted = wf / factor[:, None]
        np.add.at(coeff, np.searchsorted(rows, i), -weighted)
        np.add.at(coeff, np.searchsorted(rows, j), weighted)
        gram = f.T @ wf + opts['ridge'] * np.diag(np.r_[0., np.ones(f.shape[1] - 1)])
        self.beta = solve(gram, coeff.T @ encoded[rows], assume_a='pos')
        self.days = atlas.days
        anchors = np.stack(list(atlas.targets.values()))
        self.targets = _clr(anchors, self.delta) if family == 'clr' else np.sqrt(anchors)

    def design(self, z, t0, t1):
        lag = (t1 - t0) / self.lag
        if (lag <= 0).any():
            raise ValueError('all forecasts must be strictly forward within a component')
        return np.minimum(1., np.sqrt(lag)), np.c_[np.ones(len(z)), np.log1p(lag),
                                                  np.log1p(np.maximum(t0, 0) / self.lag),
                                                  np.clip((z - self.mean) / self.scale, -5., 5.)]

    def coordinates(self, z, t0, t1):
        step, design = self.design(z[:, self.keep], t0, t1)
        step = step[:, None]
        velocity = design @ self.beta
        if self.family == 'sphere':
            velocity -= z * np.einsum('ij,ij->i', z, velocity)[:, None]
        speed2 = np.einsum('ij,ij->i', velocity, velocity)
        speed = np.sqrt(speed2 / z.shape[1] if self.family == 'clr' else speed2)
        velocity *= step / np.maximum(1., speed[:, None] / self.limit)
        flow = z + velocity
        end = np.minimum(np.searchsorted(self.days, t1), len(self.days) - 1)
        same = self.days[end] == t1
        anchor = z.copy()
        anchor[same] += step[same] * (self.targets[end[same]] - z[same])
        if self.family == 'sphere':
            np.maximum(flow, 0., out=flow)
            flow /= np.linalg.norm(flow, axis=1, keepdims=True)
            anchor /= np.linalg.norm(anchor, axis=1, keepdims=True)
        return flow, anchor

    def encode(self, x):
        return _clr(x, self.delta) if self.family == 'clr' else np.sqrt(x)


def _blend(coords, shrink, family):
    flow, anchor = coords
    z = (1 - shrink) * flow + shrink * anchor
    if family == 'clr':
        z -= z.max(1, keepdims=True)
        np.exp(z, out=z)
    else:
        np.square(z, out=z)
    return z / z.sum(1, keepdims=True)


def _origin_features(x):
    return np.column_stack((-xlogy(x, x).sum(1), np.log1p((x > 0).sum(1))))


class _Timer:
    def __init__(self):
        self.ledger = Counter()

    @contextmanager
    def __call__(self, key):
        start = perf_counter()
        try:
            yield
        finally:
            self.ledger[key] += perf_counter() - start


class _PersistenceLagProfile:
    """Sorted per-person adjacent-lag persistence summaries used by the omission-local LOCO scale."""

    def __init__(self, train, ids=None):
        self.n_people = len(np.bincount(train.g))
        self.cache = {}
        order = np.argsort(train.t, kind='stable')
        starts = np.r_[0, np.cumsum(np.bincount(train.g))[:-1]]
        bounds = np.r_[starts, len(order)]
        self.tau = np.full(len(starts), np.nan)
        self.lags, self.resid = [], []
        for k in range(len(starts)):
            ids_k = order[bounds[k]:bounds[k + 1]]
            lag = np.diff(train.t[ids_k])
            err = tv(train.p[ids_k[:-1]], train.p[ids_k[1:]]) if len(ids_k) > 1 else np.zeros(0)
            self.lags.append(lag)
            self.resid.append(err)
            if len(lag):
                self.tau[k] = float(np.median(lag))

    def cut(self, ids):
        vals = self.tau[ids]
        vals = vals[np.isfinite(vals)]
        return float(np.median(vals)) if len(vals) else np.inf

    def profile(self, ids, cut, shapes):
        count = np.zeros((len(ids), 2), int)
        raw = np.zeros((len(ids), 2))
        for p, k in enumerate(ids):
            lag, err = self.lags[k], self.resid[k]
            short = lag <= cut
            count[p] = (int(short.sum()), int((~short).sum()))
            if short.any():
                raw[p, 0] = float(err[short].max())
            if (~short).any():
                raw[p, 1] = float(err[~short].max())
        envelope = np.max(raw[:, None, :] / np.stack((shapes[:, 0], shapes[:, 1]), 1)[None], axis=2)
        return count, envelope


def _fit_loco_lag_scale(profile, ids, alpha, opts, min_coverage=0.90, se_fraction=0.5):
    """Omission-symmetric lag-regime scale: every split cutoff uses retained people only.

    Memoized per (sorted retained ids, alpha). For each shape (a_S, a_L) the retained
    envelope is E = max_b raw_gb / a_b scored against q_a = partition(E_a, k-1); the
    held person is inside when E_j(a) <= q_a for every regime it populates, and its
    proxy radius is min(1, a_S q_a).
    """
    ids = np.sort(np.asarray(ids))
    key = (ids.tobytes(), float(alpha), float(min_coverage), float(se_fraction))
    if key in profile.cache:
        return profile.cache[key]
    shapes = np.array([(1., 1.), (np.sqrt(opts['loco_scale_floor']), 1.),
                       (1., np.sqrt(opts['loco_scale_floor'])), (opts['loco_scale_floor'], 1.),
                       (1., opts['loco_scale_floor'])])
    min_n = int(opts['lag_regime_min_people'])
    k_rank = rank_index(len(ids), Decimal(str(alpha)) / 2)
    if k_rank > len(ids) - 1 or len(ids) < max(min_n, 6):
        return _unit_scale, np.inf
    stat = np.empty((len(ids), len(shapes)))
    cover = np.zeros_like(stat)
    for p, omitted in enumerate(ids):
        retained = np.delete(ids, p)
        cut = profile.cut(retained)
        count, envelope = profile.profile(retained, cut, shapes)
        if count[:, 0].sum() < min_n or count[:, 1].sum() < min_n:
            return _unit_scale, cut
        q = np.partition(envelope, k_rank - 1, axis=0)[k_rank - 1]
        stat[p] = np.minimum(1., q * shapes[:, 0])
        # E_j(a) already maxes the held person's normalized residuals across the regimes it
        # populates (a missing regime contributes zero), so membership is the direct comparison.
        _, env_h = profile.profile([omitted], cut, shapes)
        cover[p] = env_h[0] <= q
    radius = stat.mean(0)
    admissible = cover.mean(0) >= min_coverage
    admissible[0] = True
    best = int(np.argmin(np.where(admissible, radius, np.inf)))
    se = (stat - stat[:, best, None]).std(0, ddof=1) / np.sqrt(len(stat))
    window = np.flatnonzero(admissible & (radius <= radius[best] + se_fraction * se + 1e-12))
    choice = int(min(window, key=lambda i: (abs(np.log(shapes[i, 0] / shapes[i, 1])), i)))
    if choice == 0:
        scale = _unit_scale
    else:
        short, long = (float(v) for v in shapes[choice, :2])
        scale = lambda feature, fs=short, fl=long: np.where(feature[:, 1] > 0, fl, fs)
        scale._is_unit = False
    out = (scale, profile.cut(ids))
    profile.cache[key] = out
    return out


def _origin_features(x):
    return np.column_stack((-xlogy(x, x).sum(1), np.log1p((x > 0).sum(1))))


def _features(x, lag, pred):
    entropy, richness = _origin_features(x).T
    return np.column_stack((entropy, np.log1p(lag), richness, np.square(x).sum(1), tv(x, pred)))


def _select_scale(x, loss, g, folds, penalty, floor=.20):
    log_loss = np.log(np.clip(loss, .05, 1.))
    errors = np.empty((len(loss), 2))
    for f in np.unique(folds):
        b = folds == f
        intercept = max(np.log(floor), component_mean(log_loss[~b], g[~b]).mean())
        learned = _stabilized_drift_scale(x[~b], loss[~b], g[~b], penalty, floor=floor)
        errors[b, 0] = (log_loss[b] - intercept) ** 2
        errors[b, 1] = (log_loss[b] - np.log(learned(x[b]))) ** 2
    fixed, learned = component_mean(errors, g).mean(0)
    if learned < fixed:
        return _stabilized_drift_scale(x, loss, g, penalty, floor=floor), 'learned', [float(fixed), float(learned)]
    intercept = max(np.log(floor), component_mean(log_loss, g).mean())
    return float(np.exp(intercept)), 'fixed', [float(fixed), float(learned)]


class _Persistence:
    def predict(self, x, t0, t1):
        return np.asarray(x, float).copy()


def _v7_selector(p, g, t, grid, opts=None):
    """v6 selector with one target-center construction per distinct (borrow, exact_tv) anchor.

    CompositionFit.targets depend only on the training subset and (borrow, exact_tv); the
    per-option (rate, power) merely re-parameterizes predict(). Per inner fold we build the
    canonical fit once per anchor signature and shallow-share its immutable arrays with every
    matching option, preserving v6 _select_composition's fold/option accumulation order for a
    bitwise-identical loss grid. ExactAtlasFit options (2-tuples) are unique-constructed.
    """
    from v6_pan_optn.public import CompositionFit, ExactAtlasFit, _forecast_rows, _macro

    def launch(pa, ga, ta, opt):
        if len(opt) == 2:
            return ExactAtlasFit(pa, ga, ta, *opt)
        return CompositionFit(pa, ga, ta, opt)

    def share(base, opt):
        if len(opt) == 2:
            return base
        fit = object.__new__(CompositionFit)
        fit.option = opt
        fit.days, fit.targets = base.days, base.targets
        fit.p, fit.day, fit.balanced, fit.root = base.p, base.day, base.balanced, base.root
        return fit

    totals = np.zeros(len(grid))
    for a, b in GroupKFold(n_splits=3).split(t, groups=g):
        pa, ga, ta = p[a], g[a], t[a]
        bases = {}
        for j, opt in enumerate(grid):
            key = ('exact', tuple(opt)) if len(opt) == 2 else ('comp', opt[2], opt[3])
            if key not in bases:
                bases[key] = launch(pa, ga, ta, opt)
            fit = bases[key] if len(opt) == 2 else share(bases[key], opt)
            loss, who, *_ = _forecast_rows(fit, p[b], g[b], t[b])
            totals[j] += _macro(loss, who).sum()
    return grid[int(np.argmin(totals))]


class _FittedForecast:
    def __init__(self, models, center_specs, scale, selection, block):
        self.models, self.center_specs, self.scale = models, center_specs, scale
        self.selection, self.block = selection, block

    def point(self, x, t0, t1, spec, prior=None):
        family, shrink = spec
        if family == 'mix_rank4':
            return _tv_blend(self.models['fixed'].predict(x, t0, t1), self.models['rank4'].predict(x, t0, t1), shrink)
        model = self.models[family]
        if family == 'rank4':
            return model.predict(x, t0, t1)
        if family in ('prefix_tv', 'lag_mixture'):
            return model.predict(x, t0, t1, x if prior is None else prior)
        if shrink is None:
            return model.predict(x, t0, t1)
        return _blend(model.coordinates(model.encode(x), t0, t1), shrink, family)

    def predict(self, x, t0, t1, prior=None):
        pred = self.point(x, t0, t1, self.center_specs[0], prior)
        a = (self.scale(_features(x, t1 - t0, pred)) if self.selection['scale'] == 'learned'
             else np.full(len(x), self.scale))
        return pred, a


class _Training:
    # Row transforms and within-component moments can be reused after omitting other components.

    def __init__(self, p, g, t, opts):
        p, g, t = np.asarray(p, float), np.asarray(g), np.asarray(t, float)
        if (p.ndim != 2 or not len(p) or not p.shape[1] or not _simplex(p)
                or g.shape != (len(p),) or t.shape != g.shape or not np.isfinite(t).all()):
            raise ValueError('expected aligned simplex trajectories and finite observation times')
        if len(np.unique(np.column_stack((g, t)), axis=0)) != len(t):
            raise ValueError('duplicate visit times within a component are not allowed')
        self.p, self.g, self.t, self.names = _canonical(p, g, t)
        self.prefix = _prefix_equilibrium(self.p, self.g, self.t)
        self.opts = opts
        self.block = opts.get('pair_block', 256)
        power = opts.get('spherical_power')
        if self.block < 1 or (power is not None and tuple(power) != _FROZEN_POWER):
            raise ValueError('expected a positive pair block and the frozen no-borrow spherical option')
        shrink = tuple(opts['anchor'])
        if not shrink or any(not 0 <= s <= 1 for s in shrink):
            raise ValueError('anchor strengths must be in [0, 1]')
        self.power_option = tuple(power) if power is not None else None
        self.candidates = {'clr': shrink, 'sphere': shrink}
        self.clock_options = opts.get('clock_options', {})
        self.comp_options = opts.get('comp_options', {})
        self.transition_options = opts.get('transition_options', {})
        if self.power_option is not None:
            self.candidates['frozen_power'] = (None,)
        self.ids = np.arange(len(self.names))
        self.i, self.j = _pair_indices(self.g, self.t)
        self.who = self.g[self.i]
        self.weight = 1. / np.bincount(self.who)[self.who]
        self.balanced = 1. / np.bincount(self.g)[self.g]
        self.charts = {'clr': _clr(self.p, opts['zero_replace']), 'sphere': np.sqrt(self.p)}
        self.moments = {key: self._moments(x) for key, x in self.charts.items()}
        self.orig_entropy, self.orig_richness = _origin_features(self.p).T
        self.herfindahl = np.square(self.p).sum(1)
        self.origins = np.column_stack((self.orig_entropy[self.i], np.log1p(self.t[self.j] - self.t[self.i]),
                                        self.orig_richness[self.i], self.herfindahl[self.i]))
        self.fast_loco = _FastLOCOPower(self.charts['sphere'], self.g, self.t, self.balanced)
        self.lag_profile = _PersistenceLagProfile(self)
        self.loco_alpha = None
        self._tv_target_cache = {}

    def _moments(self, x):
        mass = np.bincount(self.i, weights=self.weight, minlength=len(self.g))
        starts = np.r_[0, np.cumsum(np.bincount(self.g))]
        out = np.empty((2, len(self.ids), x.shape[1]))
        for k, (a, b) in enumerate(zip(starts[:-1], starts[1:])):
            out[0, k] = mass[a:b] @ x[a:b]
            out[1, k] = mass[a:b] @ np.square(x[a:b])
        return out

    def _pair_rows(self, ids):
        return np.flatnonzero(np.isin(self.who, ids))

    def pairs(self, ids):
        use = self._pair_rows(ids)
        return _Pairs(self.p, self.g, self.t, (self.i[use], self.j[use]), self.prefix)

    def _get_subset_atlas(self, rows, option):
        key = (rows.tobytes(), tuple(option))
        if key not in self._tv_target_cache:
            values = self.p if option[3] else self.charts['sphere']
            self._tv_target_cache[key] = _SubsetAtlas(values, self.t, self.balanced, rows, option)
        return self._tv_target_cache[key]

    def _models(self, rows, use_tv, advanced=False):
        ids = np.unique(self.g[rows])
        use = self._pair_rows(ids)
        atlas = self._get_subset_atlas(rows, self.power_option) if self.power_option is not None else _SubsetAtlas(
            self.charts['sphere'], self.t, self.balanced, rows, self.power_option)
        models = {key: _Velocity(x, self.moments[key], rows, ids, self.i[use], self.j[use],
                                 self.weight[use], self.t, atlas, key, self.opts) for key, x in self.charts.items()}
        if 'frozen_power' in self.candidates:
            models['frozen_power'] = atlas
        if use_tv:
            models['tv_power'] = self._get_subset_atlas(rows, _TV_POWER)
        if advanced:
            max_b = max((v[1] for v in self.clock_options.values()), default=0.)
            bank = _FastAtlasBank(self.p[rows], self.g[rows], self.t[rows], max_b)
            for name, (key, borrow) in self.clock_options.items():
                models[name] = _BoundAtlas(bank, key, borrow)
            tv_base = models.get('tv_power')
            for name, c_opt in self.comp_options.items():
                if c_opt[3] and c_opt[2] == 0 and tv_base is not None:
                    # Share exact unweighted/balanced TV day targets with _TV_POWER without resolving tv_anchor!
                    cf = object.__new__(CompositionFit)
                    cf.option = c_opt
                    cf.days = tv_base.days
                    cf.targets = tv_base.targets
                    cf.p, cf.day, cf.balanced = self.p[rows], self.t[rows], self.balanced[rows]
                    cf.root = np.sqrt(cf.p)
                    models[name] = cf
                else:
                    models[name] = CompositionFit(self.p[rows], self.g[rows], self.t[rows], c_opt)
            tbanks = {}
            for name, (metric, bw, n) in self.transition_options.items():
                if (metric, n) not in tbanks:
                    tbanks[(metric, n)] = _TransitionBank(self.p, self.t, self.i[use], self.j[use],
                                                          self.weight[use], metric, n, self.opts['zero_replace'])
                models[name] = _TransitionMedian(self.p, self.t, self.i[use], self.j[use], self.weight[use],
                                                 metric, bw, n, self.opts['zero_replace'], bank=tbanks[(metric, n)])
        return models

    def fit_loco_scale(self, ids):
        if len(ids) < 2:
            return _unit_scale
        alpha = .10 if self.loco_alpha is None else self.loco_alpha
        return _fit_loco_lag_scale(self.lag_profile, ids, alpha, self.opts,
                                   min_coverage=1. - alpha,
                                   se_fraction=float(self.opts.get('loco_paired_se_fraction', .5)))[0]

    def _pair_features(self, origin_idx, lag, pred):
        return np.column_stack((self.orig_entropy[origin_idx], np.log1p(lag), self.orig_richness[origin_idx],
                                self.herfindahl[origin_idx], tv(self.p[origin_idx], pred)))

    def fixed_power(self, ids):
        rows = np.flatnonzero(np.isin(self.g, ids))
        atlas = _SubsetAtlas(self.charts['sphere'], self.t, self.balanced, rows, _FROZEN_POWER)
        return _FittedForecast({'frozen_power': atlas}, [('frozen_power', None)], 1., {'scale': 'fixed'}, self.block)

    def _rank4_loss_rows(self, tgt, fixed, rc, theta_grid):
        """Per-pair TV losses and origin drift for persistence, fixed, rank-four and TV mixes."""
        losses, drifts = [], []
        for sl, x, y, t0, t1 in tgt.chunks(self.block):
            q_f = fixed.point(x, t0, t1, fixed.center_specs[0])
            q_v = rc.predict(x, t0, t1)
            preds = [x, q_f, q_v] + [_tv_blend(q_f, q_v, th) for th in theta_grid]
            losses.append(np.stack([tv(q, y) for q in preds]))
            drifts.append(np.stack([tv(x, q) for q in preds]))
        return np.concatenate(losses, axis=1), np.concatenate(drifts, axis=1)

    def _fixed_forecast(self, ids):
        rows = np.flatnonzero(np.isin(self.g, ids))
        atlas = self._get_subset_atlas(rows, _FROZEN_POWER)
        return _FittedForecast({'fixed': atlas}, [('fixed', None)], 1.,
                               {'family': 'fixed', 'anchor': None, 'scale': 'fixed'}, self.block)

    def fit_rank4(self, ids=None, early=None):
        """Rank-four point forecast: proper tau/center, inner GroupKFold tournament (SPEC 10.3)."""
        rows = np.arange(len(self.t)) if ids is None else np.flatnonzero(np.isin(self.g, ids))
        active = np.unique(self.g[rows])
        theta_grid = np.asarray(self.opts['point_tv_mix_grid'], float)
        names = ['persistence', 'fixed', 'rank4'] + [f'mix_{th:g}' for th in theta_grid]
        if len(active) < 2:
            return self._fixed_forecast(active)
        start = perf_counter()
        losses, drifts, pair_ids, folds = [], [], [], []
        n_folds = min(self.opts['inner_folds'], len(active))
        for fold, (a, b) in enumerate(GroupKFold(n_folds).split(rows, groups=self.g[rows])):
            proper = np.unique(self.g[rows[a]])
            held = np.unique(self.g[rows[b]])
            fixed = self._fixed_forecast(proper)
            rc = _Rank4Flow.fit(self, self.opts, proper)
            use = self._pair_rows(held)
            tgt = _Pairs(self.p, self.g, self.t, indices=(self.i[use], self.j[use]), prefix=self.prefix)
            l, d = self._rank4_loss_rows(tgt, fixed, rc, theta_grid)
            losses.append(l)
            drifts.append(d)
            pair_ids.append(use)
            folds.append(np.full(len(use), fold, dtype=int))
        loss = np.concatenate(losses, axis=1)
        drift = np.concatenate(drifts, axis=1)
        pair_ids = np.concatenate(pair_ids)
        fold_of = np.concatenate(folds)
        who = self.g[self.i[pair_ids]]
        srt = np.argsort(pair_ids, kind='stable')
        loss, drift, pair_ids, fold_of, who = loss[:, srt], drift[:, srt], pair_ids[srt], fold_of[srt], who[srt]
        by_person = component_mean(loss.T, who)
        macro = by_person.mean(0)
        admissible = list(np.argsort(macro, kind='stable'))
        early_ok = False
        if early is not None:
            em = (self.t[self.i[pair_ids]] == float(early[0])) & (self.t[self.j[pair_ids]] == float(early[1]))
            early_ok = bool(em.any() and len(np.unique(who[em])) >= int(self.opts['lag_regime_min_people']))
            if early_ok:
                early_macro = component_mean(loss[:, em].T, who[em]).mean(0)
                # F (index 1) stays eligible; every other candidate must not worsen the registered early slice
                admissible = [1] + [k for k in admissible if k != 1 and early_macro[k] <= early_macro[1]]
        base = admissible[0]
        se = (by_person - by_person[:, base:base + 1]).std(0, ddof=1) / np.sqrt(len(by_person))
        window = [k for k in admissible
                  if macro[k] <= macro[base] + float(self.opts['point_paired_se_fraction']) * se[k] + 1e-12]
        choice = min(window, key=lambda k: (0 if k < 3 else 1, float(macro[k]), int(k)))
        selected = names[choice]
        fixed = self._fixed_forecast(active)
        rc = _Rank4Flow.fit(self, self.opts, active)
        rc.cap = float(self.opts['rank4_log_change_cap'])
        models = {'fixed': fixed.models['fixed'], 'rank4': rc, 'persistence': _Persistence()}
        if selected == 'persistence':
            head = ('persistence', None)
        elif selected == 'fixed':
            head = ('fixed', None)
        elif selected == 'rank4':
            head = ('rank4', None)
        else:
            head = ('mix_rank4', float(theta_grid[choice - 3]))
        centers = [head]
        for spec in (('fixed', None), ('persistence', None)):
            if spec not in centers:
                centers.append(spec)
        x_feat = np.column_stack((self.origins[pair_ids], drift[choice]))
        floor = self.opts.get('loco_scale_floor', .32)
        scale, scale_name, scale_objective = _select_scale(x_feat, loss[choice], who, fold_of,
                                                           self.opts['scale_penalty'], floor=floor)
        return _FittedForecast(models, centers, scale,
                               {'family': selected, 'anchor': None, 'scale': scale_name,
                                'forecast_objective': {n: float(macro[i]) for i, n in enumerate(names)},
                                'scale_log_mse': dict(zip(('fixed', 'learned'), scale_objective)),
                                'point_selected': selected, 'point_early': bool(early_ok),
                                'point_macro': [float(v) for v in macro],
                                'point_seconds': perf_counter() - start}, self.block)

    def fit(self, ids=None):
        """Diagnostic-only rich candidate probe (kept for existing fixtures); deployment uses fit_rank4."""
        return self.fit_rank4(ids)

    def _fit_early(self, early=None):
        return self.fit_rank4(None, early=early)


def fit_forecast(p, g, t, opts):
    return _Training(p, g, t, opts).fit()


def forecast_rows(fit, p, g, t):
    """Dense convenience API for standalone fixtures; not used by benchmark."""
    targets = _Pairs(p, g, t)
    pred, loss, scales, outcomes = [], [], [], []
    for sl, x, y, t0, t1 in targets.chunks(fit.block):
        q, a = fit.predict(x, t0, t1, targets.prefix[targets.i[sl]])
        pred.append(q)
        loss.append(tv(q, y))
        scales.append(a)
        outcomes.append(y)
    return (np.concatenate(pred), np.concatenate(loss), targets.who, np.concatenate(scales),
            targets.start, targets.end, np.concatenate(outcomes))


def _score(fit, targets):
    loss, scale = np.empty(len(targets.i)), np.empty(len(targets.i))
    for sl, x, y, t0, t1 in targets.chunks(fit.block):
        p, scale[sl] = fit.predict(x, t0, t1, targets.prefix[targets.i[sl]])
        loss[sl] = tv(p, y)
    return loss, scale


def _coverage(hit, g):
    return component_max(~hit, g) == 0


def _timed(clock, key, fun, *args, **kwargs):
    start = perf_counter()
    out = fun(*args, **kwargs)
    clock[key] += perf_counter() - start
    return out


def _loco(train, full, test, alpha, clock):
    """Exact day-cached leave-one-component-out lane with omission-local lag-profile scales.

    Center banks reuse the full-day center only where the omission has no row; affected days
    are rebuilt with an exact np.add.reduce over retained weighted sqrt(p) in stable order, so
    each omission atlas is bitwise identical to a full `_SubsetAtlas(..., _FROZEN_POWER)` refit.
    """
    block = max(train.block, 256)
    bank_size = train.opts['loco_model_block']
    stream = TVJackknifeStream(test.who, len(train.ids), len(full.center_specs), alpha)
    use_local = bool(train.opts.get('local_loco_scale'))
    reference = TVJackknifeStream(test.who, len(train.ids), len(full.center_specs), alpha) if use_local else None
    chunk_bytes = atlas_bytes = 0
    inv_pow = 1. / _FROZEN_POWER[1]
    fit_elapsed = score_elapsed = 0.

    # ---- omission fits (disjoint loco_fit bucket) ----
    fit_start = perf_counter()
    pair_scale_by_omitted = None
    if use_local and len(train.ids) >= 4:
        pair_scale_by_omitted = [
            _fit_loco_lag_scale(train.lag_profile, train.ids[train.ids != omit], alpha, train.opts,
                                min_coverage=1. - alpha,
                                se_fraction=float(train.opts.get('loco_paired_se_fraction', .5)))[0]
            for omit in train.ids]
    order = np.argsort(train.t, kind='stable')
    root = train.charts['sphere'] * train.balanced[:, None]
    day_of = np.searchsorted(np.unique(train.t), train.t)
    for first in range(0, len(train.ids), bank_size):
        bank = []
        for pos_idx in range(first, min(first + bank_size, len(train.ids))):
            omit = train.ids[pos_idx]
            rows = order[train.g[order] != omit]
            day_k = day_of[rows]
            starts_k = np.r_[0, np.flatnonzero(day_k[1:] != day_k[:-1]) + 1]
            # Single reduceat over the retained rows in stable order is bitwise identical to a
            # retained-only _SubsetAtlas; days that lose every row simply drop out of the atlas.
            centers = np.square(np.add.reduceat(root[rows], starts_k, axis=0))
            centers /= centers.sum(1, keepdims=True)
            atlas = _PrecomputedPowerAtlas(np.unique(train.t)[day_k[starts_k]], centers, _FROZEN_POWER)
            remaining = train.ids[train.ids != omit]
            if pair_scale_by_omitted is not None:
                scale = pair_scale_by_omitted[pos_idx]
            else:
                scale = train.fit_loco_scale(remaining) if reference is not None else None
            use_om = train._pair_rows([omit])
            xo, yo, t0o, t1o = (train.p[train.i[use_om]], train.p[train.j[use_om]],
                                train.t[train.i[use_om]], train.t[train.j[use_om]])
            po = atlas.predict(xo, t0o, t1o)
            erro = tv(po, yo)
            old = float(erro.max())
            is_unit = scale is None or getattr(scale, '_is_unit', False)
            if is_unit:
                new = old
            else:
                ao = scale(np.column_stack((train.orig_entropy[train.i[use_om]], np.log1p(t1o - t0o),
                                            train.orig_richness[train.i[use_om]], train.herfindahl[train.i[use_om]],
                                            tv(xo, po))))
                new = float((erro / ao).max())
            bank.append((omit, old, new, scale, is_unit, atlas.days, centers ** _FROZEN_POWER[1]))
        atlas_bytes = max(atlas_bytes, sum(c_pow.nbytes for *_, c_days, c_pow in bank))

        # ---- outer test scoring (disjoint loco_score bucket): dedupe bitwise-identical anchors ----
        stamp = perf_counter()
        for sl, x, y, ta, tb in test.chunks(block):
            centers = np.empty((len(full.center_specs), *x.shape))
            for k, spec in enumerate(full.center_specs):
                centers[k] = full.point(x, ta, tb, spec, test.prefix[test.i[sl]])
            frac = (-np.expm1(-_FROZEN_POWER[0] * (tb - ta) / (5. + np.maximum(ta, 0.))))[:, None]
            x_pow = x ** _FROZEN_POWER[1]
            q_stack = np.stack([
                np.where((c_days[np.minimum(np.searchsorted(c_days, tb), len(c_days) - 1)] == tb)[:, None],
                         c_pow[np.minimum(np.searchsorted(c_days, tb), len(c_days) - 1)], x_pow)
                for *_, c_days, c_pow in bank])
            flat = q_stack.reshape(-1, q_stack.shape[-1])
            x_flat = np.broadcast_to(x_pow, q_stack.shape).reshape(flat.shape)
            f_flat = np.broadcast_to(frac, q_stack.shape[:2] + (1,)).reshape(-1, 1)
            uniq, inv = np.unique(flat, axis=0, return_inverse=True)
            preds = ((1. - f_flat) * x_flat + f_flat * uniq[inv]) ** inv_pow
            preds /= preds.sum(-1, keepdims=True)
            unit = np.ones(len(x))
            for b, (omit, old, new, scale, is_unit, _, _) in enumerate(bank):
                p = preds.reshape(len(bank), len(x), -1)[b]
                if is_unit:
                    a = unit
                else:
                    feat = np.column_stack((train.orig_entropy[test.i[sl]], np.log1p(tb - ta),
                                            train.orig_richness[test.i[sl]], train.herfindahl[test.i[sl]],
                                            tv(x, p)))
                    a = scale(feat)
                chunk_bytes = max(chunk_bytes, sum(z.nbytes for z in (x, y, ta, tb, p, a, centers, q_stack)))
                stream.push(int(omit), new, sl, p, a, centers, y)
                if reference is not None:
                    reference.push(int(omit), old, sl, p, unit, centers, y)
        score_elapsed += perf_counter() - stamp
        del bank
    fit_elapsed = perf_counter() - fit_start - score_elapsed
    clock['loco_fit_seconds'] += fit_elapsed
    clock['loco_score_seconds'] += score_elapsed
    clock['fit_seconds'] += fit_elapsed
    clock['scoring_seconds'] += score_elapsed
    stamp = perf_counter()
    result = stream.finish()
    size = stream.scalar_workspace_bytes
    if reference is not None:
        result['unit_reference'] = reference.finish()
        size += reference.scalar_workspace_bytes
    clock['loco_score_seconds'] += perf_counter() - stamp
    clock['scoring_seconds'] += perf_counter() - stamp
    result['loco_fit_seconds'] = float(fit_elapsed)
    result['loco_score_seconds'] = float(score_elapsed)
    return result, size, chunk_bytes, atlas_bytes


class _CalibratedLane:
    def __init__(self):
        self.width, self.coverage, self.group_sizes = [], [], []
        self.infinite, self.unit = 0, 0

    def add(self, q, loss, scale, who, group_sizes):
        radius = np.minimum(1., q * scale)
        self.coverage.extend(_coverage((loss <= radius) | (radius == 1.), who))
        self.width.extend(component_mean(radius, who))
        self.group_sizes.append(group_sizes)
        self.infinite += int(not np.isfinite(q))
        self.unit += int(np.count_nonzero(radius == 1.))

    def receipt(self, legacy):
        return {'radius_mean': float(np.mean(self.width)), 'covered': int(np.sum(self.coverage)),
                'components': len(self.width), 'coverage_ci95': _average_ci(np.asarray(self.coverage, float), legacy),
                'infinite_folds': self.infinite, 'unit_radius_pairs': self.unit}


def composition_benchmark(p, group, t, digest, early, legacy, opts):
    from simplex_duality_v4 import GRID, atlas, score_rows, select

    g = np.unique(group, return_inverse=True)[1]
    f = assign_folds(g, np.zeros(len(g)), legacy['seed'], legacy['folds'])
    grid = [tuple(a) for a in legacy['composition_grid']]
    power = tuple(opts['spherical_power'])
    if power not in grid or power != _FROZEN_POWER:
        raise ValueError('spherical_power must be the frozen CompositionFit no-borrow spherical option')
    # Restore ALL 21 v4 GRID options (plus transition borrowing) AND all 4-tuple v6 CompositionFit options!
    clock_options = {f'atlas_{k}_{w:g}': (k, w) for k, (family, _) in enumerate(GRID)
                     for w in ([0.] if family == 'LOCF' else opts['atlas_borrow'])}
    comp_options = {f'comp_{idx}': opt for idx, opt in enumerate(grid) if len(opt) == 4 and opt != power}
    retrieval = {f'tv_{m}_{bw:g}': (m, bw, opts['retrieval_neighbors']) for m in opts['retrieval_modes']
                 for bw in opts['retrieval_bandwidths']}
    opts = dict(opts, spherical_power=grid[grid.index(power)], clock_options=clock_options,
                comp_options=comp_options, transition_options=retrieval)
    if min(opts['pair_block'], opts['loco_model_block']) < 1 or opts['cross_folds'] < 2:
        raise ValueError('expected positive blocks and at least two empirical folds')
    alpha = legacy['alpha']
    hits, center_counts, timing, loco_clock = Counter(), Counter(), Counter(), Counter()
    out, radii, displacement, calibration, ranks, choices = [], [], [], [], [], []
    exact_cover, envelope_cover = [], []
    unit_exact, unit_envelope, unit_width = [], [], []
    workspace = chunk_bytes = atlas_bytes = 0
    split, empirical = _CalibratedLane(), _CalibratedLane()
    wall_start = perf_counter()
    for fold in range(legacy['folds']):
        dev, test_ids = np.flatnonzero(f != fold), np.flatnonzero(f == fold)
        p0, g0, t0 = p[dev], g[dev], t[dev]
        p1, g1, t1 = p[test_ids], g[test_ids], t[test_ids]
        train = _timed(timing, 'point_fit_seconds', _Training, p0, g0, t0, opts)
        train.loco_alpha = alpha
        test = _Pairs(p1, g1, t1)
        full = _timed(timing, 'point_fit_seconds', train._fit_early, early)
        value, all_scale = _timed(timing, 'point_score_seconds', _score, full, test)
        choices.append(full.selection)
        result, buf, payload, cached_atlas = _loco(train, full, test, alpha, loco_clock)
        workspace, chunk_bytes, atlas_bytes = max(workspace, buf), max(chunk_bytes, payload), max(atlas_bytes, cached_atlas)
        if np.any(result['exact'] & ~result['envelope']):
            raise AssertionError('common-center envelope failed to contain exact membership')
        exact_cover.extend(result['exact'])
        envelope_cover.extend(result['envelope'])
        if 'unit_reference' in result:
            u = result['unit_reference']
            unit_exact.extend(u['exact']); unit_envelope.extend(u['envelope'])
            unit_width.extend(component_mean(u['radius'], test.who))
        names = [name for name, _ in full.center_specs]
        center_counts.update(names[i] for i in result['center_by_component'])
        radii.extend(component_mean(result['radius'], test.who))
        displacement.extend(component_mean(result['displacement'], test.who))
        calibration.extend(component_mean(result['calibration'], test.who))
        hits['unit_radius_pairs'] += int(np.count_nonzero(result['radius'] == 1.))
        for k in ('capped_leave_one_envelopes', 'leave_one_envelopes'):
            hits[k] += result[k]
        ranks.append({'rank': result['rank'], 'development_components': len(train.ids),
                      'minimum_memberships': result['required']})

        gd = np.unique(g0)
        ncal = min(len(gd) - 6, max(legacy['composition_calibration_groups'], len(gd) // 2))
        if ncal < 1:
            raise ValueError('insufficient independent groups for composition assessment')
        cg = np.random.default_rng(legacy['seed'] + 101 + fold).permutation(gd)[:ncal]
        ca = np.isin(train.names, cg)
        proper = _timed(timing, 'split_seconds', train.fit, train.ids[~ca])
        held = train.pairs(train.ids[ca])
        r, a = _timed(timing, 'split_seconds', _score, proper, held)
        err, st = _timed(timing, 'point_score_seconds', _score, proper, test)
        split.add(split_rank(r / a, held.who, alpha), err, st, test.who, [ncal])
        del proper

        k = opts['cross_folds']
        if k > len(train.ids):
            raise ValueError('insufficient development components for empirical folds')
        ordered = np.argsort(train.names)
        bags = np.array_split(np.random.default_rng(legacy['seed'] + 201 + fold).permutation(ordered), k)
        scores = np.full(len(train.ids), np.nan)
        for bag in bags:
            cross = _timed(timing, 'empirical_seconds', train.fit, train.ids[~np.isin(train.ids, bag)])
            held = train.pairs(bag)
            r, a = _timed(timing, 'empirical_seconds', _score, cross, held)
            scores[np.sort(bag)] = component_max(r / a, held.who)
            del cross
        q = split_rank(scores, train.ids, alpha)
        empirical.add(q, value, all_scale, test.who, [len(bag) for bag in bags])
        del full, train

        begin = perf_counter()
        base6 = _select_composition(p0, g0, t0, grid)
        v6, ids, a, b, persistence = _forecast_rows(_forecaster(p0, g0, t0, base6), p1, g1, t1)
        selected = select(p0, g0, t0)['selected']
        ref = score_rows(p1, g1, t1, atlas(p0, g0, t0, False)[0], {'selected': selected})
        timing['matched_comparator_seconds'] += perf_counter() - begin
        key = np.column_stack((test.who, test.start, test.end))
        if not (np.array_equal(np.c_[ids, a, b], key) and np.array_equal(ref[['who', 'from', 'to']].to_numpy(), key)):
            raise AssertionError('composition comparator denominator changed')
        out.append(np.c_[value, v6, ref.selected_TV.to_numpy(), persistence, key])
    a = np.concatenate(out)
    if len(radii) != len(np.unique(g)):
        raise AssertionError('some participants had no strictly forward target')
    timing['loco_fit_seconds'] += loco_clock['loco_fit_seconds']
    timing['loco_score_seconds'] += loco_clock['loco_score_seconds']
    # Legacy inclusive annotations equal the sum of their disjoint substage buckets.
    timing['fit_seconds'] = (timing['point_fit_seconds'] + timing['split_seconds']
                             + timing['empirical_seconds'] + timing['loco_fit_seconds'])
    timing['scoring_seconds'] = timing['point_score_seconds'] + timing['loco_score_seconds']
    timing['benchmark_wall_seconds'] = perf_counter() - wall_start
    summary = {'status': 'measured', 'source_sha256': digest, 'people': len(radii), 'profiles': len(p), 'features': p.shape[1],
               'loco': {'radius_mean': float(np.mean(radii)), 'exact_covered': int(np.sum(exact_cover)),
                        'envelope_covered': int(np.sum(envelope_cover)), 'components': len(radii),
                        'exact_coverage_ci95': _average_ci(np.asarray(exact_cover, float), legacy),
                        'envelope_coverage_ci95': _average_ci(np.asarray(envelope_cover, float), legacy),
                        'displacement_mean': float(np.mean(displacement)), 'uncapped_calibration_mean': float(np.mean(calibration)),
                        'center_counts': dict(center_counts), 'unit_radius_pairs': hits['unit_radius_pairs'],
                        'capped_leave_one_envelopes': hits['capped_leave_one_envelopes'],
                        'leave_one_envelopes': hits['leave_one_envelopes'], 'ranks': ranks,
                        'learner': 'fixed no-borrow spherical forecast; omission-local grouped OOF scale' if unit_width else 'frozen no-borrow spherical power path; unit scale',
                        **({'unit_scale_reference': {'radius_mean': float(np.mean(unit_width)), 'exact_covered': int(np.sum(unit_exact)),
                             'envelope_covered': int(np.sum(unit_envelope)), 'components': len(unit_width)}} if unit_width else {}),
                        'scalar_workspace_bytes': workspace, 'max_chunk_bytes': chunk_bytes, 'cached_atlas_bytes': atlas_bytes,
                        'accounted_workspace_upper_bound_bytes': workspace + chunk_bytes + atlas_bytes,
                        'workspace_scope': 'persistent stream arrays + one pair chunk + active atlas bank; excludes common training arrays, NumPy scratch space and process RSS', **loco_clock},
               'split': split.receipt(legacy),
               'cross_conformal': dict(empirical.receipt(legacy), method='balanced_grouped_empirical',
                                       fold_group_sizes=empirical.group_sizes),
               'anchor_strength_by_fold': [c.get('anchor') for c in choices],
               'selection_by_fold': choices,
               'point_selected_by_fold': [c.get('point_selected') for c in choices],
               'timing': dict(timing, scope='legacy fit_seconds/scoring_seconds are inclusive annotations; '
                                            'point_fit/point_score/split/empirical/loco_fit/loco_score are disjoint '
                                            'substage clocks; comparator time separately; excludes loading')}
    slices = {'all_ordered': np.ones(len(a), bool)}
    if early is not None:
        slices['day5_to_day6'] = (a[:, 5] == early[0]) & (a[:, 6] == early[1])
    for name, flag in slices.items():
        b = a[flag]
        if not len(b):
            summary[name] = {'status': 'blocked', 'reason': 'no matched chronological pairs'}
            continue
        values = component_mean(b[:, :4], b[:, 4])
        summary[name] = dict(zip(('v7_tv', 'matched_v6_tv', 'matched_v4_tv', 'persistence_tv'), map(float, values.mean(0))),
                             pairs=len(b), people=len(values), delta_v6_ci95=_average_ci(values[:, 0] - values[:, 1], legacy),
                             delta_v4_ci95=_average_ci(values[:, 0] - values[:, 2], legacy))
    return summary
