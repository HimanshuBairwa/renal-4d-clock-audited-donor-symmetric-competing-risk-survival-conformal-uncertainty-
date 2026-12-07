from collections import Counter
from dataclasses import dataclass
from itertools import combinations

import numpy as np
from sklearn.model_selection import GroupKFold

from .conformal import group_max, split_quantile
from .contracts import proper_calibration
from .geometry import mirror_step, slerp, sphere_log, tv_median
from .protocol import ALPHA, BOOTSTRAPS, COMP_CANDIDATES, COMP_INTERIOR


@dataclass(frozen=True)
class PairIndex:
    left: np.ndarray
    right: np.ndarray
    prev: np.ndarray
    lag: np.ndarray
    prior_lag: np.ndarray

    @classmethod
    def build(cls, groups, time):
        left, right, prior, lag, prior_lag = [], [], [], [], []
        for g in np.unique(groups):
            where = np.flatnonzero(groups == g)
            ii = where[np.argsort(time[where], kind="stable")]
            if len(ii) > 1 and not np.all(np.diff(time[ii]) > 0):
                raise ValueError("ambiguous or nonfinite trajectory clock")
            for j, k in combinations(range(len(ii)), 2):
                left.append(ii[j]); right.append(ii[k]); prior.append(ii[j-1] if j else -1)
                lag.append(time[ii[k]]-time[ii[j]])
                prior_lag.append(time[ii[j]]-time[ii[j-1]] if j else 1.)
        return cls(np.asarray(left, dtype=int), np.asarray(right, dtype=int), np.asarray(prior, dtype=int),
                   np.asarray(lag, dtype=float), np.asarray(prior_lag, dtype=float))


def inside(p, epsilon):
    return (1-epsilon)*p + epsilon/p.shape[-1]


def predict_pairs(p, edges, part, anchor, option, epsilon):
    kind, tau = option
    q = p[edges.left[part]]
    if kind == "persist":
        return q
    lag = edges.lag[part, None]
    gate = -np.expm1(-lag/tau)
    if kind == "linear":
        return (1-gate)*q + gate*anchor
    if kind == "huber":
        prev = edges.prev[part]
        h = np.zeros_like(q)
        ok = prev >= 0
        if ok.any():
            log_prev = np.log(inside(p[prev[ok]], epsilon))
            h[ok] = np.clip(np.log(inside(q[ok], epsilon)) - log_prev, -1., 1.)
        field = h * (.65*gate * np.minimum(lag/edges.prior_lag[part, None], 2.))
        q = mirror_step(inside(q, epsilon), field, 1.)
        gate *= .35
    return np.square(slerp(np.sqrt(q), np.sqrt(anchor), gate))


def _anchor(p, by, t, part):
    ids = [i[np.argmax(t[i])] for group in np.unique(by[part]) if len(i := part[by[part] == group])]
    anchor, _ = tv_median(p[ids], np.ones(len(ids)))
    return anchor


def _edge_subset(edges, groups, people):
    return np.flatnonzero(np.isin(groups[edges.left], people))


def _tv(q, y):
    return .5*np.abs(q-y).sum(axis=1)


def _mean_one_per_group(values, group):
    n, ix = np.unique(group, return_inverse=True)
    return np.bincount(ix, weights=values, minlength=len(n))/np.bincount(ix, minlength=len(n))


def _inner_cv(p, g, t, edges, proper):
    ng = len(np.unique(g[proper]))
    if ng < 2:
        raise ValueError("trajectory tuning needs at least two proper recipients")
    cv = GroupKFold(n_splits=min(3, ng))
    losses = np.zeros(len(COMP_CANDIDATES))
    scale_sum, sq_sum, size = 0., np.zeros(p.shape[1]), 0
    cov_parts = []
    for ai, bi in cv.split(proper, groups=g[proper]):
        anchor = _anchor(p, g, t, proper[ai])
        take = _edge_subset(edges, g, np.unique(g[proper[bi]]))
        if not len(take):
            continue
        tar = p[edges.right[take]]
        people = g[edges.left[take]]
        cov_parts.append((anchor, take))
        for i, option in enumerate(COMP_CANDIDATES):
            pred = predict_pairs(p, edges, take, anchor, option, COMP_INTERIOR)
            losses[i] += _mean_one_per_group(_tv(pred, tar), people).sum()
    if not cov_parts:
        raise ValueError("no proper trajectory pairs for nested validation")
    chosen = COMP_CANDIDATES[int(np.argmin(losses))]
    loglags, scales = [], []
    for anchor, ix in cov_parts:
        q = predict_pairs(p, edges, ix, anchor, chosen, COMP_INTERIOR)
        residual = sphere_log(np.sqrt(q), np.sqrt(p[edges.right[ix]]))
        sq_sum += np.square(residual).sum(axis=0)
        size += len(ix)
        loglags.append(np.log1p(edges.lag[ix]))
        scales.append(np.linalg.norm(residual, axis=1))
    v = sq_sum/size
    floor = max(1e-8, float(v.mean()))
    diag = .60*v + .40*floor
    x = np.concatenate(loglags)
    y = np.log(np.maximum(np.concatenate(scales), 1e-5))
    xm, ym = x.mean(), y.mean()
    slope = ((x-xm) @ (y-ym))/(np.sum((x-xm)**2)+10.)
    return chosen, diag, (float(ym), float(xm), float(slope))


def _scores(p, g, edges, take, q, diag, scale):
    a, mid, b = scale
    s = np.exp(np.clip(a+b*(np.log1p(edges.lag[take])-mid), -8., 2.))
    u = sphere_log(np.sqrt(q), np.sqrt(p[edges.right[take]]))
    direction = np.sqrt(np.sum(u*u/diag, axis=1))/s
    return direction, s


def _mean_ci(delta, seed):
    d = np.asarray(delta)
    if not len(d):
        return None
    rng = np.random.default_rng(seed)
    boot = d[rng.integers(len(d), size=(BOOTSTRAPS, len(d)))].mean(axis=1)
    return [float(x) for x in np.quantile(boot, [.025, .975])]


def composition_lopo(p, groups, time, focus, seed):
    g, t = np.asarray(groups), np.asarray(time)
    edges = PairIndex.build(g, t)
    subjects = np.unique(g[edges.left])
    result, base, contrasts, envelope, tv_radius = [], [], [], [], []
    same, fixed, uninformative = [], [], 0
    wins = Counter()
    for f, person in enumerate(subjects):
        dev = np.flatnonzero(g != person)
        te = _edge_subset(edges, g, [person])
        candidate, _, _ = _inner_cv(p, g, t, edges, dev)
        q = predict_pairs(p, edges, te, _anchor(p, g, t, dev), candidate, COMP_INTERIOR)
        dest = p[edges.right[te]]
        b, c = _tv(p[edges.left[te]], dest), _tv(q, dest)
        base.append(float(b.mean())); result.append(float(c.mean()))
        wins[f"{candidate[0]}:{candidate[1]:g}"] += 1
        if focus is not None:
            selected = (t[edges.left[te]] == focus[0]) & (t[edges.right[te]] == focus[1])
            if selected.any():
                contrasts.append(float((c-b)[selected].mean()))
        with_pairs = np.isin(g[dev], subjects)
        eligible = dev[with_pairs]
        in_dev = np.unique(g[eligible])
        ncal = max(1, min(len(in_dev)-2, max(9, int(.35*len(in_dev)))))
        proper, cal = proper_calibration(g, eligible, seed+f+100, (ncal+.05)/len(in_dev))
        proper = np.r_[proper, dev[~with_pairs]]
        method, diag, scale = _inner_cv(p, g, t, edges, proper)
        anchor = _anchor(p, g, t, proper)
        ci = _edge_subset(edges, g, np.unique(g[cal]))
        qc = predict_pairs(p, edges, ci, anchor, method, COMP_INTERIOR)
        qt = predict_pairs(p, edges, te, anchor, method, COMP_INTERIOR)
        gcal = g[edges.left[ci]]
        s_cal, _ = _scores(p, g, edges, ci, qc, diag, scale)
        s_test, s = _scores(p, g, edges, te, qt, diag, scale)
        rank = split_quantile(group_max(s_cal, gcal), ALPHA)
        rt = split_quantile(group_max(_tv(qc, p[edges.right[ci]]), gcal), ALPHA)
        same.append(bool((s_test <= rank).all()))
        fixed.append(bool((_tv(qt, dest) <= rt).all()))
        uninformative += int(not np.isfinite(rank))
        envelope.append(float(np.sin(np.minimum(np.pi/2, rank*s*np.sqrt(diag.max()))).mean()))
        tv_radius.append(float(min(1., rt)))
    delta = np.asarray(result)-np.asarray(base)
    return {"people": len(subjects), "profiles": len(p), "features": p.shape[1], "pairs": len(edges.left),
            "persistence_tv": float(np.mean(base)), "lopo_tv": float(np.mean(result)),
            "paired_tv_delta": float(delta.mean()), "paired_tv_delta_ci95": _mean_ci(delta, seed+33),
            "selected_counts": dict(wins), "directional_subject_coverage": float(np.mean(same)),
            "isotropic_subject_coverage": float(np.mean(fixed)), "full_simplex_folds": uninformative,
            "directional_tv_envelope": float(np.mean(envelope)), "isotropic_tv_radius": float(np.mean(tv_radius)),
            "focus_people": len(contrasts), "focus_paired_tv_delta": float(np.mean(contrasts)) if contrasts else None,
            "focus_ci95": _mean_ci(contrasts, seed+46)}
